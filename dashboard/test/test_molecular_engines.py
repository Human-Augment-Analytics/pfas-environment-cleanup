"""Exercise the shared chemistry queue with bounded, engine-shaped fixtures."""

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from dashboard.core import execution, models
from dashboard.core.chemistry import (
    benchmark,
    engine_results,
    engines,
    pyscf_point,
    xyz,
)
from dashboard.core.chemistry.engine_models import ChemistryRequest, Engine, Operation
from dashboard.core.config import Config
from dashboard.core.jobs.tasks import Manager
from dashboard.core.slurm.export import write_direct_job
from dashboard.core.slurm.scheduler import read_result
from engine_cli import metadata

WATER = "3\nFixed water\nO 0 0 0\nH 0.758602 0 0.504284\nH -0.758602 0 0.504284\n"
PYSCF_MARKER = pyscf_point.RESULT_PREFIX
HARTREE_ENERGY = -75.870108595398747
CANDIDATE = "500"


@pytest.fixture
def molecular_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Manager]:
    driver = tmp_path / "fake orca with spaces"
    driver.write_text(
        "#!/bin/bash\n"
        'test -f "$1" || exit 1\n'
        "echo 'SCF CONVERGED AFTER 8 CYCLES'\n"
        "echo 'FINAL SINGLE POINT ENERGY -76.1'\n"
        "echo 'ORCA TERMINATED NORMALLY'\n"
    )
    driver.chmod(0o755)
    runtime = tmp_path / "engines.toml"
    settings = f"executable = {json.dumps(str(driver))}\nversion = 'test fixture'\nsmoke_evidence = 'fixture'\n"
    runtime.write_text(f"[local.orca]\n{settings}\n[slurm.orca]\n{settings}")
    monkeypatch.setenv(engines.RUNTIME_CONFIG_ENV, str(runtime))
    monkeypatch.setattr(Config, "scheduler_enabled", property(lambda self: True))
    config = Config(artifacts=tmp_path / "attempts with spaces")
    manager = Manager(
        config,
        {CANDIDATE: {"id": CANDIDATE, "cid": "962", "smiles": "O", "fields": {}}},
    )
    yield manager
    manager.close()


def water_request() -> ChemistryRequest:
    return ChemistryRequest(
        engine=Engine.ORCA,
        operation=Operation.SINGLE_POINT,
        xyz=WATER,
        charge=0,
        multiplicity=1,
    )


def task_request(target: str) -> models.TaskRequest:
    return models.TaskRequest(
        kind=execution.TaskKind.CHEMISTRY,
        candidate=CANDIDATE,
        system="candidate",
        processes=1,
        target=target,
        timeout=None,
        expected_hash=None,
        runtime="native",
        memory_gib=4,
        batch_id=None,
        position=None,
        checked_preflight=False,
        expected_pseudos=None,
        input_id=None,
        preview_id=None,
        scheduler=None,
        chemistry=water_request(),
    )


def review(manager: Manager, target: str) -> models.TaskRequest:
    request = task_request(target)
    preview = manager.preview_molecular_action(request)
    request.update(
        preview_id=preview["preview_id"], expected_hash=preview["input_hash"]
    )
    return request


def test_changed_resources_require_new_preview(molecular_manager: Manager) -> None:
    request = review(molecular_manager, "local")
    request["memory_gib"] = 8
    with pytest.raises(ValueError, match="preview again"):
        molecular_manager.queue_request(request)


def test_changed_geometry_requires_new_preview(molecular_manager: Manager) -> None:
    request = review(molecular_manager, "local")
    request["chemistry"] = water_request() | {"xyz": WATER.replace("0.758602", "0.75")}
    with pytest.raises(ValueError, match="preview again"):
        molecular_manager.queue_request(request)


def test_local_molecular_result_and_artifacts(molecular_manager: Manager) -> None:
    manager = molecular_manager
    task = cast(models.TaskRecord, manager.queue_request(review(manager, "local")))
    manager.run(task)
    stored = manager.store.get(task["id"])
    assert stored["status"] == execution.TaskStatus.SUCCEEDED
    assert stored["scientific_result"]["accepted"]
    assert stored["scientific_result"]["energy"] == -76.1
    assert engines.SOURCE_FILE in stored["artifacts"]
    assert "usage" in stored


def test_slurm_direct_molecular_script_quotes_paths(molecular_manager: Manager) -> None:
    manager = molecular_manager
    task = cast(models.TaskRecord, manager.queue_request(review(manager, "slurm")))
    script = write_direct_job(
        [task], manager.config, manager.runtimes, manager.config.artifacts
    )
    subprocess.run(["bash", str(script)], check=True, timeout=5)
    directory = manager.config.artifacts / task["id"]
    result = read_result(task, directory, execution.SlurmState.COMPLETED)
    assert result["scientific_result"]["accepted"]
    assert result["scientific_result"]["energy"] == -76.1


def test_queued_molecular_attempt_can_be_canceled_after_reopen(
    molecular_manager: Manager,
) -> None:
    manager = molecular_manager
    initial = manager.queue_request(review(manager, "local"))
    manager.close()
    reopened = Manager(manager.config, manager.candidates)
    try:
        reopened.cancel_task(initial["id"])
        result = reopened.store.get(initial["id"])
        assert result["status"] == execution.TaskStatus.CANCELED
        assert result["chemistry"]["engine"] == Engine.ORCA
    finally:
        reopened.close()


@pytest.mark.parametrize(("charge", "multiplicity"), ((1, 1), (0, 2), (10, 1)))
def test_invalid_electron_count(charge: int, multiplicity: int) -> None:
    with pytest.raises(ValueError, match="electron count"):
        xyz.validate_spin(xyz.ensemble(WATER)[0], charge, multiplicity)


def test_pyscf_unconverged_energy_is_retained(tmp_path: Path) -> None:
    (tmp_path / execution.INPUT_FILE).write_text(WATER)
    result = engine_results.molecular_output(
        Engine.PYSCF,
        Operation.SINGLE_POINT,
        tmp_path,
        f"[2026-12-02T02:45:21+00:00] {PYSCF_MARKER} 0 {HARTREE_ENERGY}\n",
        "",
    )
    assert result["energy"] == HARTREE_ENERGY
    assert not result["converged"]
    assert not result["accepted"]


def test_pyscf_missing_dependency_is_a_process_failure(tmp_path: Path) -> None:
    water = tmp_path / "water.xyz"
    water.write_text(WATER)
    output = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "dashboard.app.pyscf_point",
            str(water),
            "--charge",
            "0",
            "--multiplicity",
            "1",
            "--threads",
            "1",
        ],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert output.returncode != 0
    assert "No module named 'pyscf'" in output.stderr
    assert PYSCF_MARKER not in output.stdout


def test_literature_report_metrics() -> None:
    import csv

    with benchmark.REFERENCE_CSV.open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert rows[0]["itc_dg_kcal_mol"] == ""
    energies = [benchmark.read_energy(row) for row in rows]
    assert energies[0].reference == pytest.approx(-3.359, abs=0.0005)
    assert benchmark.metrics(energies) == pytest.approx(
        (0.866, 0.953, 0.926), abs=0.0005
    )


@pytest.mark.parametrize(
    ("engine", "stdout", "stderr"),
    [
        (
            Engine.CP2K,
            (
                " *** SCF run converged in 12 steps ***\n"
                " ENERGY| Total FORCE_EVAL ( QS ) energy [a.u.]: -76.1D+00\n"
                " PROGRAM ENDED AT test time\n"
            ),
            "",
        ),
        (
            Engine.XTB,
            (
                " *** convergence criteria satisfied after 8 iterations ***\n"
                " | TOTAL ENERGY -76.1 Eh |\n"
            ),
            "normal termination of xtb\n",
        ),
    ],
)
def test_scalar_parser_requires_energy_convergence_and_termination(
    tmp_path: Path, engine: Engine, stdout: str, stderr: str
) -> None:
    assert engine_results.scalar_output(engine, stdout, stderr) == (-76.1, True, True)
    (tmp_path / engines.SOURCE_FILE).write_text(WATER)
    (tmp_path / engine_results.OPTIMIZED_FILES[engine]).write_text(WATER)
    result = engine_results.molecular_output(
        engine, Operation.OPTIMIZATION, tmp_path, stdout, stderr
    )
    assert result["converged"]
    assert not result["geometry_converged"]
    assert not result["accepted"]


@pytest.mark.parametrize("engine", (Engine.CREST, Engine.CENSO))
def test_ensemble_parser_validates_output_and_atom_order(
    tmp_path: Path, engine: Engine
) -> None:
    (tmp_path / engines.SOURCE_FILE).write_text(WATER)
    name = engine_results.ENSEMBLE_FILES[engine]
    output = tmp_path / name
    geometry = WATER.replace("Fixed water", "-76.1")
    output.write_text(geometry)
    (tmp_path / engine_results.REFINEMENT_REPORT).write_text(
        json.dumps({"data": {"CONF1": {"gtot": -76.1}}})
    )
    result = engine_results.ensemble_output(
        engine, tmp_path, "CREST terminated normally."
    )
    assert result["accepted"]
    assert result["energy"] == -76.1
    output.write_text(geometry.replace("\nO ", "\nN ", 1))
    with pytest.raises(ValueError, match="atom order"):
        engine_results.ensemble_output(engine, tmp_path, "CREST terminated normally.")


def test_censo_ensemble_uses_generated_conformer_names() -> None:
    frames = xyz.ensemble(WATER.replace("Fixed water", "../CONF1 -5.0") + WATER)
    rendered = xyz.ensemble(engines.CENSO.ensemble(frames))
    assert [item.comment for item in rendered] == ["CONF1 -5", "CONF2"]


def configure_preparation_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: Engine,
    **runtime_files: Path,
) -> Path:
    driver = tmp_path / "fixture executable"
    driver.write_text("#!/bin/bash\nexit 0\n")
    driver.chmod(0o755)
    settings = tmp_path / "runtime.toml"
    paths = {"executable": driver, **runtime_files}
    settings.write_text(
        f"[local.{engine}]\nversion = 'fixture'\nsmoke_evidence = 'fixture'\n"
        + "".join(f"{key} = {json.dumps(str(path))}\n" for key, path in paths.items())
    )
    monkeypatch.setenv(engines.RUNTIME_CONFIG_ENV, str(settings))
    return driver


def test_cp2k_prepares_deck_and_data_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    basis, potential = tmp_path / "basis", tmp_path / "potential"
    basis.write_text("fixture basis\n")
    potential.write_text("fixture potential\n")
    driver = configure_preparation_runtime(
        tmp_path, monkeypatch, Engine.CP2K, basis=basis, potential=potential
    )
    request = water_request()
    request.update(engine=Engine.CP2K, operation=Operation.OPTIMIZATION)

    job = engines.prepare(request, "local", 1)

    assert "  RUN_TYPE GEO_OPT\n" in job.text
    assert "    BASIS_SET_FILE_NAME basis.dat\n" in job.text
    assert "    POTENTIAL_FILE_NAME potential.dat\n" in job.text
    assert "      ABC 10 10 10\n" in job.text
    geometry = xyz.ensemble(WATER)[0]
    assert geometry.coordinates in job.text
    assert "      POTENTIAL GTH-PBE-q6\n" in job.text
    assert job.files == {
        "geometry.xyz": geometry.xyz,
        "basis.dat": "fixture basis\n",
        "potential.dat": "fixture potential\n",
        metadata.OBSERVATION_SCRIPT_FILE: metadata.OBSERVATION_SCRIPT,
    }
    assert job.command == [
        "env",
        "--",
        *(f"{name}=1" for name in execution.THREAD_ENV_VARS),
        "bash",
        metadata.OBSERVATION_SCRIPT_FILE,
        metadata.OBSERVATION_FILE,
        str(driver),
        "-i",
        execution.INPUT_FILE,
    ]


def test_censo_prepares_ensemble_and_worker_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "refinement.ini"
    driver = configure_preparation_runtime(
        tmp_path, monkeypatch, Engine.CENSO, config=config
    )
    settings = f"[paths]\norca = {driver}\nxtb = {driver}\n"
    config.write_text(settings)
    request = water_request()
    request.update(
        engine=Engine.CENSO,
        operation=Operation.REFINEMENT,
        xyz=WATER.replace("Fixed water", "../untrusted -76.125") + WATER,
    )

    job = engines.prepare(request, "local", 4)

    source = xyz.ensemble(WATER)[0].xyz
    assert job.text == source.replace("Fixed water", "CONF1 -76.125") + source.replace(
        "Fixed water", "CONF2"
    )
    assert job.files == {
        "censo.ini": settings,
        "geometry.xyz": job.text,
        metadata.OBSERVATION_SCRIPT_FILE: metadata.OBSERVATION_SCRIPT,
    }
    assert job.command == [
        "env",
        "--",
        *(f"{name}=1" for name in execution.THREAD_ENV_VARS),
        "bash",
        metadata.OBSERVATION_SCRIPT_FILE,
        metadata.OBSERVATION_FILE,
        str(driver),
        "-i",
        "geometry.xyz",
        "--refinement",
        "--inprc",
        "censo.ini",
        "--maxcores",
        "4",
        "--omp-min",
        "1",
        "-c",
        "0",
        "-u",
        "0",
    ]


def test_xtb_native_input_survives_both_execution_paths(
    molecular_manager: Manager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = molecular_manager
    driver = tmp_path / "xtb"
    launched = tmp_path / "launched"
    driver.write_text(
        "#!/bin/bash\n"
        'test -f "$1" || exit 1\n'
        f"touch {launched}\n"
        "echo 'convergence criteria satisfied'\n"
        "echo '| TOTAL ENERGY -76.1 Eh'\n"
        "echo 'normal termination of xtb' >&2\n"
    )
    driver.chmod(0o755)
    settings = tmp_path / "xtb.toml"
    entry = (
        f"executable = '{driver}'\nversion = 'fixture'\nsmoke_evidence = 'fixture'\n"
    )
    settings.write_text(f"[local.xtb]\n{entry}[slurm.xtb]\n{entry}")
    monkeypatch.setenv(engines.RUNTIME_CONFIG_ENV, str(settings))

    tasks = []
    for target in ("local", "slurm"):
        request = task_request(target)
        request["chemistry"] = water_request() | {"engine": Engine.XTB}
        preview = manager.preview_molecular_action(request)
        request.update(
            preview_id=preview["preview_id"], expected_hash=preview["input_hash"]
        )
        tasks.append(cast(models.TaskRecord, manager.queue_request(request)))

    local, slurm = tasks
    script = write_direct_job(
        [slurm], manager.config, manager.runtimes, manager.config.artifacts
    )
    assert not launched.exists()
    assert local["input_hash"] == slurm["input_hash"]
    assert local["chemistry"]["file_hashes"] == slurm["chemistry"]["file_hashes"]
    assert local["command"] == slurm["command"]
    manager.run(local)
    assert manager.store.get(local["id"])["scientific_result"]["accepted"]
    subprocess.run(["bash", str(script)], check=True, timeout=5)
    result = read_result(
        slurm, manager.config.artifacts / slurm["id"], execution.SlurmState.COMPLETED
    )
    assert result["scientific_result"]["accepted"]


def test_adapter_prepares_cp2k_without_a_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native input generation declares logical data dependencies only."""
    from dashboard.core.chemistry.engine_adapters import base, cp2k

    monkeypatch.delenv(engines.RUNTIME_CONFIG_ENV, raising=False)
    calculation = base.Calculation.from_request(water_request(), 1)
    spec = cp2k.prepare(calculation)
    assert spec.command.argv() == ("cp2k", "-i", execution.INPUT_FILE)
    assert {dependency.destination for dependency in spec.dependencies} == {
        cp2k.BASIS_FILE,
        cp2k.POTENTIAL_FILE,
    }
    assert "PERIODIC NONE" in spec.input_text


def test_prepared_pyscf_replays_without_dashboard(
    molecular_manager: Manager,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay the archived kernel with an isolated interpreter outside the project."""
    from dashboard.core.chemistry.engine_adapters import pyscf
    from dashboard.core.jobs import reproducibility

    settings = tmp_path / "pyscf.toml"
    settings.write_text(
        f"[local.pyscf]\nexecutable = '{sys.executable}'\n"
        f"version = '{pyscf_point.VERSION}'\nsmoke_evidence = 'fixture'\n"
    )
    monkeypatch.setenv(engines.RUNTIME_CONFIG_ENV, str(settings))
    manager = molecular_manager
    request = task_request("local")
    request["chemistry"] = water_request() | {"engine": Engine.PYSCF}
    preview = manager.preview_molecular_action(request)
    request.update(
        preview_id=preview["preview_id"], expected_hash=preview["input_hash"]
    )
    task = manager.queue_request(request)
    directory = manager.config.artifacts / task["id"]
    manifest = json.loads((directory / reproducibility.MANIFEST_FILE).read_text())
    driver = directory / pyscf.DRIVER_FILE
    assert manifest["input_sha256"][driver.name] == engines.checksum(driver.read_text())
    assert manifest["argv"][-2:] == ["-I", driver.name]
    assert "from dashboard" not in driver.read_text()

    # Completing the input validation and reaching the optional package import
    # in isolated Python proves the runner has no dashboard import dependency.
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(driver)],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    assert "No module named 'pyscf'" in result.stderr
    driver.write_text("raise RuntimeError('must not execute')\n")
    result = subprocess.run(
        ["bash", str(directory / reproducibility.REPLAY_FILE)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    assert result.returncode != 0
    assert f"{driver.name}: FAILED" in result.stdout
    assert "must not execute" not in result.stderr


def test_container_identity_is_archived_and_checked_before_launch(
    molecular_manager: Manager,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate runtime resolution and the replay guard using a fixture launcher."""
    from dashboard.core.jobs import reproducibility

    image = tmp_path / "fixture image.sif"
    image.write_text("reviewed image fixture")
    marker = tmp_path / "launcher-arguments"
    launcher = tmp_path / "fixture apptainer"
    launcher.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > {marker}\n')
    launcher.chmod(0o755)
    config = tmp_path / "container.toml"
    config.write_text(
        f"[local.xtb]\nimage = '{image}'\nlauncher = '{launcher}'\n"
        "executable = '/opt/bin/xtb'\nversion = 'fixture'\nsmoke_evidence = 'fixture'\n"
    )
    monkeypatch.setenv(engines.RUNTIME_CONFIG_ENV, str(config))
    manager = molecular_manager
    request = task_request("local")
    request["chemistry"] = water_request() | {"engine": Engine.XTB}
    request["runtime"] = execution.Runtime.APPTAINER
    preview = manager.preview_molecular_action(request)
    request.update(
        preview_id=preview["preview_id"], expected_hash=preview["input_hash"]
    )
    task = manager.queue_request(request)
    assert not marker.exists()
    directory = manager.config.artifacts / task["id"]
    manifest = json.loads((directory / reproducibility.MANIFEST_FILE).read_text())
    installation = manifest["chemistry"]["runtime_installation"]
    assert installation["image_sha256"] == engines.checksum(image.read_text())
    replay = ["bash", str(directory / reproducibility.REPLAY_FILE)]
    subprocess.run(replay, cwd=tmp_path, check=True, capture_output=True, timeout=5)
    arguments = marker.read_text().splitlines()
    assert (
        ".:/work" in arguments
    )  # Relative bind resolves in the replay calculation directory.
    assert arguments[arguments.index(str(image)) + 1 :][:4] == [
        "bash",
        metadata.OBSERVATION_SCRIPT_FILE,
        metadata.OBSERVATION_FILE,
        "/opt/bin/xtb",
    ]

    marker.unlink()
    image.write_text("changed image")
    result = subprocess.run(
        replay, capture_output=True, text=True, check=False, timeout=5
    )
    assert result.returncode != 0
    assert "container image changed" in result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("operation", [Operation.SINGLE_POINT, Operation.OPTIMIZATION])
@pytest.mark.parametrize("quick", [False, True])
def test_xtb_standalone_bridge_preserves_spec(
    operation: Operation, quick: bool
) -> None:
    from dashboard.core.chemistry.engine_adapters import base, xtb
    from engines.xtb import XTBAdapter

    calculation = base.Calculation.from_request(
        water_request()
        | {"engine": Engine.XTB, "operation": operation, "crest_quick": quick},
        cpus=4,
    )
    spec = xtb.prepare(calculation)
    assert list(spec.command.argv()) == XTBAdapter.get_command(
        input_file=base.SOURCE_FILE,
        cpus=4,
        optimize=operation == Operation.OPTIMIZATION,
    )
    assert spec.environment == base.thread_environment(4)
    assert spec.input_text == calculation.frames[0].xyz
    assert spec.artifacts == (base.InputArtifact(base.SOURCE_FILE, spec.input_text),)
    assert spec.protocol == (xtb.QUICK_PROTOCOL if quick else "GFN2-xTB")


def test_xtb_bridge_rejects_unsupported_inputs() -> None:
    from dataclasses import replace

    from dashboard.core.chemistry.engine_adapters import base, xtb

    calculation = base.Calculation.from_request(water_request(), cpus=1)
    for invalid in (
        replace(calculation, frames=calculation.frames * 2),
        replace(calculation, operation=Operation.ENSEMBLE_SEARCH),
    ):
        with pytest.raises(ValueError, match="one XYZ frame"):
            xtb.prepare(invalid)
