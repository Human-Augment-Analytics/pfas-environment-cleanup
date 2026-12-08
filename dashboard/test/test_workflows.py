"""Frozen workflow admission, recovery, scientific acceptance, and accounting."""

import json
import sqlite3
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from dashboard.core import execution
from dashboard.core.chemistry import (
    calculations,
    engine_results,
    engines,
    interaction,
    pyscf_point,
    starting_pose,
)
from dashboard.core.config import Config
from dashboard.core.jobs import (
    measurements,
    persistence,
    read_models,
    workflow_groups,
    workflow_models,
    workflow_planning,
    workflow_results,
    workflows,
)
from dashboard.core.jobs.tasks import Manager

CANDIDATE = "500"
WATER_DIMER = "6\nDimer\nO 0 0 0\nH 1 0 0\nH 0 1 0\nO 0 0 3\nH 1 0 3\nH 0 1 3\n"
XTB_PRESET = "semiempirical-v1"


@pytest.fixture
def workflow_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Manager]:
    executable = tmp_path / "xtb"
    executable.write_text("#!/bin/sh\nexit 1\n")
    executable.chmod(0o755)
    runtime = tmp_path / "runtimes.toml"
    runtime.write_text(
        f"[local.xtb]\nexecutable = {json.dumps(str(executable))}\n"
        "version = 'fixture'\nsmoke_evidence = 'test'\noperations = ['single_point', 'optimization']\n"
        f"[local.pyscf]\nexecutable = {json.dumps(str(executable))}\n"
        f"version = '{pyscf_point.VERSION}'\nsmoke_evidence = 'test'\n"
        f"[local.crest]\nexecutable = {json.dumps(str(executable))}\n"
        "version = 'fixture'\nsmoke_evidence = 'test'\nbounded_search_smoke_evidence = 'fixture'\n"
    )
    monkeypatch.setenv(engines.RUNTIME_CONFIG_ENV, str(runtime))
    manager = Manager(
        Config(
            artifacts=tmp_path / "artifacts", execution=execution.ExecutionMode.LOCAL
        ),
        {CANDIDATE: {"id": CANDIDATE, "cid": "962", "smiles": "O", "fields": {}}},
    )
    yield manager
    manager.close()


@pytest.fixture
def specification() -> workflow_models.Specification:
    return workflow_models.Specification(
        CANDIDATE,
        [workflow_models.Method(XTB_PRESET)],
        WATER_DIMER,
        [1, 2, 3],
        [4, 5, 6],
        dict.fromkeys(interaction.LEGS, interaction.Spin(0, 1)),
    )


def test_capabilities_report_why_workflow_presets_are_disabled(
    workflow_manager: Manager,
) -> None:
    report = read_models.capabilities(workflow_manager)
    local = report["calculation_catalog"][execution.ExecutionMode.LOCAL]
    slurm = report["calculation_catalog"][execution.ExecutionMode.SLURM]
    presets = report["calculation_presets"]

    assert presets[XTB_PRESET]["availability"]["local"]["available"]
    assert local[engines.Engine.CREST]["bounded_search_status"]["available"]
    assert local[engines.Engine.ORCA]["reason"] == engines.NOT_CONFIGURED
    assert slurm[engines.Engine.XTB]["reason"] == calculations.TARGET_UNAVAILABLE
    assert (
        presets["aqueous-dft-v1"]["availability"]["local"]["reason"]
        == calculations.OPERATION_NOT_IMPLEMENTED
    )


def test_rejects_invalid_fragment_and_spin(
    specification: workflow_models.Specification,
) -> None:
    with pytest.raises(ValueError, match="partition"):
        workflow_planning.geometries(replace(specification, host=[1, 2, 4]))
    spins = {**specification.spins, "host": interaction.Spin(0, 2)}
    with pytest.raises(ValueError, match="electron count"):
        workflow_planning.geometries(replace(specification, spins=spins))
    with pytest.raises(ValueError, match="total charge"):
        workflow_planning.geometries(
            replace(specification, spins={**spins, "guest": interaction.Spin(1, 2)})
        )


def test_runtime_change_invalidates_review(
    workflow_manager: Manager,
    specification: workflow_models.Specification,
) -> None:
    token = workflows.review(workflow_manager, specification)["preview_id"]
    runtime = engines.read_runtime(engines.Engine.XTB, execution.ExecutionMode.LOCAL)
    runtime.executable.write_text("#!/bin/sh\nexit 123\n")
    with pytest.raises(ValueError, match="stale"):
        workflows.submit(workflow_manager, token)
    assert workflow_manager.store.tasks() == []


def test_atomic_admission_and_duplicate(
    workflow_manager: Manager,
    specification: workflow_models.Specification,
) -> None:
    manager = workflow_manager
    token = workflows.review(manager, specification)["preview_id"]
    manager.store.db.execute(
        "CREATE TEMP TRIGGER break_task BEFORE INSERT ON tasks "
        "WHEN (SELECT count(*) FROM tasks)=1 BEGIN SELECT RAISE(ABORT, 'test failure'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="test failure"):
        workflows.submit(manager, token)
    manager.store.db.execute("DROP TRIGGER break_task")
    assert manager.store.tasks() == []
    assert manager.store.workflow(token) is None
    assert manager.store.workflow_submission(token) is None
    assert not any(path.is_dir() for path in manager.config.artifacts.iterdir())
    assert (
        workflows.submit(manager, token)["id"] == workflows.submit(manager, token)["id"]
    )
    assert len(manager.store.tasks()) == len(interaction.LEGS)


def test_retry_keeps_accepted_legs_after_restart(
    workflow_manager: Manager,
    specification: workflow_models.Specification,
) -> None:
    manager = workflow_manager
    token = workflows.review(manager, specification)["preview_id"]
    original = workflows.submit(manager, token)
    legs = original["methods"][0]["legs"]
    host = legs["host"]["task_id"]
    manager.store.update(
        host,
        status="succeeded",
        exit_code=0,
        ended=persistence.now(),
        scientific_result={
            "accepted": True,
            "converged": True,
            "energy": -75.0,
            "energy_units": "hartree",
        },
    )
    manager.cancel_task(legs["guest"]["task_id"])
    manager.store.update(
        legs["complex"]["task_id"], status="running", started=persistence.now()
    )
    manager.close()
    reopened = Manager(manager.config, manager.candidates)
    try:
        before = workflow_results.status(reopened, token)
        assert before["methods"][0]["energy_kcal_mol"] is None
        assert before["methods"][0]["legs"]["complex"]["status"] == "interrupted"
        assert (
            before["methods"][0]["legs"]["complex"]["measurement"]["cpu_hours"] is None
        )
        retry = workflows.retry(reopened, token)["preview_id"]
        updated = workflows.submit(reopened, retry)["methods"][0]["legs"]
        assert updated["host"]["task_id"] == host
        assert len(updated["guest"]["attempt_ids"]) == 2
        assert len(updated["complex"]["attempt_ids"]) == 2
        assert workflows.submit(reopened, retry)["id"] == token
    finally:
        reopened.close()


def test_pf4_reference_is_repeatable() -> None:
    report = interaction.pf4_reference()
    assert report == interaction.pf4_reference()
    assert [round(item["energy_kcal_mol"], 4) for item in report["triplets"]] == [
        -51.4113,
        -64.9268,
    ]
    assert round(report["spread_kcal_mol"], 4) == 13.5155
    assert report["cpu_cost_ratio"] == pytest.approx(3200, rel=0.01)
    assert len({attempt["id"] for attempt in report["attempts"]}) == len(
        report["attempts"]
    )


def test_accounting_uses_allocation_cpu_and_batch_memory() -> None:
    rows = (
        "17|100|00:03:00.500||2026-12-01T09:00:00|2026-12-01T09:00:15\n"
        "17.batch|100|00:00:01|2M||\n17.extern|0||1G||\n"
    )
    assert measurements.parse_sacct("17", rows) == {
        "wall_seconds": 100,
        "wall_scope": measurements.SLURM_JOB_SCOPE,
        "cpu_scope": measurements.SLURM_JOB_SCOPE,
        "cpu_hours": 180.5 / 3600,
        "scheduler_wait_seconds": 15,
        "peak_rss_kib": 2048,
        "memory_scope": measurements.SLURM_BATCH_SCOPE,
    }
    assert measurements.parse_sacct("missing", rows) == {}


def test_rejected_or_nonfinite_energies_cannot_contribute() -> None:
    result = {
        "accepted": True,
        "converged": True,
        "energy": -76,
        "energy_units": "hartree",
    }
    task = {
        "status": execution.TaskStatus.SUCCEEDED,
        "exit_code": 0,
        "scientific_result": result,
    }
    assert interaction.accepted_hartree(task) == -76
    assert interaction.accepted_hartree({**task, "exit_code": 1}) is None
    assert (
        interaction.accepted_hartree(
            {**task, "scientific_result": {**result, "converged": False}}
        )
        is None
    )
    assert (
        interaction.accepted_hartree(
            {**task, "scientific_result": {**result, "energy": float("inf")}}
        )
        is None
    )


def approve_optimizations(manager: Manager, result: dict) -> None:
    for leg in result["preparation"].values():
        task = manager.store.get(leg["task_id"])
        directory = manager.config.artifacts / task["id"]
        source = (directory / engines.SOURCE_FILE).read_text()
        optimized = engine_results.OPTIMIZED_FILES[engines.Engine.XTB]
        (directory / optimized).write_text(source.replace(" 3\n", " 3.1\n"))
        mark_accepted(manager, task["id"], -76, geometry_converged=True)


def mark_accepted(
    manager: Manager, task_id: str, energy: float, **values: bool
) -> None:
    manager.store.update(
        task_id,
        status=execution.TaskStatus.SUCCEEDED,
        exit_code=0,
        ended=persistence.now(),
        scientific_result={
            "accepted": True,
            "converged": True,
            "energy_units": "hartree",
            "energy": energy,
            **values,
        },
    )


def test_relaxed_binding_advances_from_captured_optimizations(
    workflow_manager: Manager,
    specification: workflow_models.Specification,
) -> None:
    manager = workflow_manager
    relaxed = replace(
        specification,
        objective=calculations.Objective.RELAXED_BINDING,
        phase=workflow_models.Phase.PREPARATION,
    )
    preview = workflows.review(manager, relaxed)
    initial = workflows.submit(manager, preview["preview_id"])
    with pytest.raises(ValueError, match="finish"):
        workflows.advance(manager, initial["id"], None, [])
    approve_optimizations(manager, initial)
    manager.close()
    reopened = Manager(manager.config, manager.candidates)
    try:
        approved = workflows.advance(reopened, initial["id"], None, [])
        assert len(approved["legs"]) == 3
        assert "3.1" in approved["legs"][0]["input"]
        energies = workflows.submit(reopened, approved["preview_id"])
        assert energies["parent"] == initial["id"]
        assert energies["objective"] == calculations.Objective.RELAXED_BINDING
        with pytest.raises(ValueError, match="already"):
            workflows.advance(reopened, initial["id"], None, [])
    finally:
        reopened.close()


def test_pose_screen_ranks_and_refines_a_reviewed_subset(
    workflow_manager: Manager,
    specification: workflow_models.Specification,
) -> None:
    manager = workflow_manager
    poses = replace(
        specification,
        objective=calculations.Objective.POSE_SCREEN,
        phase=workflow_models.Phase.PREPARATION,
        placements=[WATER_DIMER.replace("0 0 3", "0 0 4")],
    )
    initial = workflows.submit(manager, workflows.review(manager, poses)["preview_id"])
    assert len(initial["preparation"]) == 2
    approve_optimizations(manager, initial)
    reviewed = workflows.advance(manager, initial["id"], None, [])
    screen = workflows.submit(manager, reviewed["preview_id"])
    for index, methods in enumerate(screen["pose_groups"].values()):
        for name, leg in methods[0]["legs"].items():
            mark_accepted(
                manager, leg["task_id"], -4 - index if name == "complex" else -1
            )
    ranked = workflow_results.status(manager, screen["id"])["ranked_poses"]
    assert [item["pose"] for item in ranked] == ["pose-2", "pose-1"]
    second = workflow_models.Method("molecular-dft-v1")
    with pytest.raises(ValueError, match="subset"):
        workflows.advance(manager, screen["id"], second, ["pose-99"])
    refinement = workflows.advance(manager, screen["id"], second, ["pose-2"])
    assert all(leg["key"].startswith("pose-2/") for leg in refinement["legs"])
    refined = workflows.submit(manager, refinement["preview_id"])
    assert list(refined["pose_groups"]) == ["pose-2"]


def test_bounded_crest_fixed_protocol_and_timeout(
    workflow_manager: Manager,
    specification: workflow_models.Specification,
) -> None:
    search = replace(
        specification,
        methods=[],
        objective=calculations.Objective.CONFORMER_SEARCH,
        phase=workflow_models.Phase.PREPARATION,
    )
    review = workflows.review(workflow_manager, search)
    assert len(review["legs"]) == 1
    assert set(engines.CREST.QUICK_ARGUMENTS) <= set(review["legs"][0]["command"])
    assert (
        review["legs"][0]["resources"]["timeout"]
        == workflow_models.MAX_CONFORMER_SECONDS
    )
    result = workflows.submit(workflow_manager, review["preview_id"])
    assert (
        result["preparation"]["0/complex"]["chemistry"]["operation"]
        == "ensemble_search"
    )


def test_provisional_estimates_require_matching_success_and_scope(
    workflow_manager: Manager,
) -> None:
    store = workflow_manager.store
    descriptor = {"signature": "fixture", "target": execution.ExecutionMode.LOCAL}
    row = {
        **descriptor,
        "accepted": True,
        "wall_seconds": 1,
        "cpu_hours": 2,
        "peak_rss_kib": 3,
        "wall_scope": measurements.PROCESS_SCOPE,
        "cpu_scope": measurements.PROCESS_SCOPE,
        "memory_scope": measurements.PROCESS_SCOPE,
    }
    for index in range(2):
        store.put_measurement(str(index), row)
    store.put_measurement("failed", {**row, "accepted": False})
    store.put_measurement("different", {**row, "signature": "other"})
    assert measurements.estimate(store, descriptor)["status"] == "uncalibrated"
    store.put_measurement(
        "third", {**row, "wall_seconds": 4, "memory_scope": "different"}
    )
    estimate = measurements.estimate(store, descriptor)
    assert estimate["status"] == "provisional"
    assert estimate["wall_seconds"] == {
        "count": 3,
        "minimum": 1,
        "median": 1,
        "maximum": 4,
    }
    assert estimate["peak_rss_kib"] is None


def prepared_specification(
    manager: Manager,
    specification: workflow_models.Specification,
    receipt_id: str,
) -> workflow_models.Specification:
    frames, spins = workflow_planning.geometries(specification)
    provenance = {
        "candidate": specification.candidate,
        "geometry_hashes": {
            leg: interaction.geometry_identity(frame) for leg, frame in frames.items()
        },
    }
    manager.store.set_metadata(
        starting_pose.POSE_RECEIPT_PREFIX + receipt_id,
        {
            "host": specification.host,
            "guest": specification.guest,
            "spins": {leg: asdict(spin) for leg, spin in spins.items()},
            "provenance": provenance,
        },
    )
    return replace(
        specification,
        source=workflow_models.SystemSource.CANDIDATE_TFA,
        provenance={**provenance, "receipt_id": receipt_id},
    )


def test_reviewed_group_receipt_and_atomic_staging(
    workflow_manager: Manager,
    specification: workflow_models.Specification,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = workflow_manager
    candidates = [specification.candidate, "501"]
    manager.candidates[candidates[1]] = {
        **manager.candidates[candidates[0]],
        "id": candidates[1],
    }
    specs = [
        prepared_specification(manager, replace(specification, candidate=id), id)
        for id in candidates
    ]
    token = workflow_groups.review(manager, specs)["preview_id"]
    with monkeypatch.context() as patch:

        def fail_publish(*args: object, **kwargs: object) -> None:
            raise OSError("test transaction failure")

        patch.setattr(manager.store, "publish_workflows", fail_publish)
        with pytest.raises(OSError, match="test transaction failure"):
            workflow_groups.submit(manager, token)
    assert manager.store.tasks() == []
    assert manager.store.workflow_group(token) is None

    receipt = workflow_groups.submit(manager, token)
    assert len(receipt["workflows"]) == len(candidates)
    assert len(manager.store.tasks()) == len(candidates) * len(interaction.LEGS)
    manager.close()
    restarted = Manager(manager.config, manager.candidates, recover=False)
    try:
        assert workflow_groups.submit(restarted, token) == receipt
        assert restarted.store.workflows(candidates[1]) == [receipt["workflows"][1]]
    finally:
        restarted.close()


def test_candidate_receipt_rejects_modified_geometry(
    workflow_manager: Manager,
    specification: workflow_models.Specification,
) -> None:
    explicit = prepared_specification(workflow_manager, specification, "fixture")
    text = WATER_DIMER.replace("O 0 0 3", "O 0 0 4")
    with pytest.raises(ValueError, match="differs from preparation"):
        workflow_planning.plan(workflow_manager, replace(explicit, xyz=text), None)
