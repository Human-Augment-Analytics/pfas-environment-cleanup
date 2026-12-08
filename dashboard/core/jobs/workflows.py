"""Review and atomically admit molecular workflows in the ordinary task queue."""

import shutil
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

from dashboard.core import execution
from dashboard.core.chemistry import calculations
from dashboard.core.jobs import (
    measurements,
    persistence,
    reproducibility,
    workflow_models,
    workflow_planning,
    workflow_results,
)
from dashboard.core.jobs.workflow_models import (
    Method,
    Phase,
    PlannedLeg,
    Review,
    Specification,
)

if TYPE_CHECKING:
    from dashboard.core.jobs.tasks import Manager

ARTIFACT_PREFIX = "/api/artifacts/"
MAX_WORKFLOW_PREVIEWS = 64


def review(
    manager: "Manager", specification: Specification, workflow_id: str | None = None
) -> dict:
    with manager.guard:
        proposed = workflow_planning.plan(manager, specification, workflow_id)
        token = uuid.uuid4().hex
        if len(manager.workflow_previews) >= MAX_WORKFLOW_PREVIEWS:
            manager.workflow_previews.pop(next(iter(manager.workflow_previews)))
        manager.workflow_previews[token] = proposed
    return describe_review(manager, token, proposed)


def describe_review(manager: "Manager", token: str, review: Review) -> dict:
    legs: list[dict] = [
        {
            "key": leg["key"],
            "label": review_leg_label(leg),
            **leg["preview"],
            "target": leg["request"]["target"],
            "estimate": measurements.estimate(manager.store, leg["descriptor"]),
        }
        for leg in review.legs
    ]
    wall = [leg["estimate"]["wall_seconds"] for leg in legs]
    return {
        "preview_id": token,
        "geometry_hash": review.geometry_hash,
        "system": workflow_results.system_label(review.specification),
        "starting_pose": review.specification.provenance,
        "spins": {
            name: asdict(spin) for name, spin in review.specification.spins.items()
        },
        "energy_methods": [asdict(method) for method in review.specification.methods],
        "legs": legs,
        # The native local queue executes one leg at a time.
        "estimated_compute_seconds": sum(value["median"] for value in wall)
        if all(wall)
        else None,
        "concurrency": 1,
        "scheduler_wait_seconds": None,
    }


def review_leg_label(leg: PlannedLeg) -> str:
    path = leg["key"].split("/")
    prefix = [path[0]] if len(path) == 3 else []
    preset = leg["preview"]["calculation"]["scientific_protocol"]["preset"]
    return " · ".join([*prefix, preset, path[-1]])


def retry(
    manager: "Manager",
    id: str,
    methods: list[Method] | None = None,
    preparation: Method | None = None,
) -> dict:
    specification = workflow_models.stored_specification(
        workflow_models.require_workflow(manager.store, id)
    )
    validate_retry_methods(specification, methods, preparation)
    return review(
        manager,
        replace(
            specification,
            methods=methods or specification.methods,
            preparation=preparation or specification.preparation,
        ),
        id,
    )


def validate_retry_methods(
    specification: Specification,
    methods: list[Method] | None,
    preparation: Method | None,
) -> None:
    def protocol(method: Method) -> tuple[str, str, dict[str, int]]:
        return method.preset, method.target, method.settings

    if methods is not None and list(map(protocol, methods)) != list(
        map(protocol, specification.methods)
    ):
        raise ValueError("Retry may change reservations only")
    if preparation is not None:
        original = workflow_planning.preparation_method(
            specification, workflow_planning.preparation_operation(specification)
        )
        if specification.phase != Phase.PREPARATION or protocol(
            preparation
        ) != protocol(original):
            raise ValueError("Retry may change preparation reservations only")


def advance(
    manager: "Manager", id: str, refinement: Method | None, poses: list[str]
) -> dict:
    with manager.guard:
        parent = workflow_models.require_workflow(manager.store, id)
        if manager.store.workflow_children(id):
            raise ValueError("This workflow already has a submitted follow-up")
        specification = workflow_models.stored_specification(parent)
        if refinement is not None:
            return review_refinement(manager, id, specification, refinement, poses)
        if (
            specification.phase != Phase.PREPARATION
            or specification.objective == calculations.Objective.CONFORMER_SEARCH
        ):
            raise ValueError("No dependent energy phase is available")
        if any(
            manager.store.get(ids[-1])["status"] in execution.ACTIVE_TASK_STATUSES
            for ids in parent["attempts"].values()
        ):
            raise ValueError("Wait for the preparation tasks to finish")
        return review(manager, replace(specification, parent=id, phase=Phase.ENERGY))


def review_refinement(
    manager: "Manager",
    id: str,
    specification: Specification,
    method: Method,
    poses: list[str],
) -> dict:
    if (
        specification.objective != calculations.Objective.POSE_SCREEN
        or specification.phase != Phase.ENERGY
    ):
        raise ValueError("Refinement requires a completed pose screen")
    if method.preset in {screen.preset for screen in specification.methods}:
        raise ValueError("Refinement requires a second method")
    result = workflow_results.status(manager, id)
    if result["elapsed_seconds"] is None:
        raise ValueError("Wait for screening tasks to finish")
    allowed = [
        row["pose"]
        for row in result["ranked_poses"][: workflow_models.MAX_REFINED_POSES]
    ]
    selected = poses or allowed
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(allowed)
    ):
        raise ValueError("Review a subset of the top accepted poses")
    return review(
        manager,
        replace(
            specification,
            parent=id,
            phase=Phase.REFINEMENT,
            methods=[method],
            selected_poses=selected,
        ),
    )


def stage(
    manager: "Manager",
    leg: PlannedLeg,
    directories: list[Path],
    artifacts: dict[str, Path],
) -> dict:
    request, preview = leg["request"], leg["preview"].copy()
    task = manager.new_task(request, preview["resources"], None)
    directory = manager.config.artifacts / task["id"]
    directory.mkdir()
    directories.append(directory)
    inputs = {
        **preview.pop("engine_inputs"),
        execution.INPUT_FILE: preview.pop("input"),
        execution.STDOUT_LOG_FILE: "",
        execution.STDERR_LOG_FILE: "",
    }
    for name, content in inputs.items():
        path = directory / name
        path.write_text(content)
        artifact_id = f"{task['id']}-{name}"
        artifacts[artifact_id] = path
        task["artifacts"][name] = ARTIFACT_PREFIX + artifact_id
    preview.pop("slurm_script", None)
    task.update(preview, measurement_descriptor=leg["descriptor"])
    for name in reproducibility.archive(task, directory):
        artifact_id = f"{task['id']}-{name}"
        artifacts[artifact_id] = directory / name
        task["artifacts"][name] = ARTIFACT_PREFIX + artifact_id
    return task


def stage_workflow(
    manager: "Manager",
    reviewed: Review,
    identifier: str,
    directories: list[Path],
    artifacts: dict[str, Path],
    group_id: str | None = None,
) -> tuple[dict, list[dict]]:
    specification = reviewed.specification
    workflow = (
        workflow_models.require_workflow(manager.store, identifier)
        if reviewed.workflow_id
        else {
            "id": identifier,
            "candidate": specification.candidate,
            "created": persistence.now(),
            "geometry_hash": reviewed.geometry_hash,
            "attempts": {},
            "group_id": group_id,
        }
    )
    workflow.update(specification=asdict(specification), groups=reviewed.groups)
    tasks = [stage(manager, leg, directories, artifacts) for leg in reviewed.legs]
    for leg, task in zip(reviewed.legs, tasks, strict=True):
        workflow["attempts"].setdefault(leg["key"], []).append(task["id"])
    return workflow, tasks


def publish(manager: "Manager", token: str, reviewed: Review) -> str:
    identifier = reviewed.workflow_id or token
    directories: list[Path] = []
    artifacts: dict[str, Path] = {}
    try:
        workflow, tasks = stage_workflow(
            manager, reviewed, identifier, directories, artifacts
        )
        manager.store.publish_workflow(token, workflow, tasks, artifacts)
    except Exception:
        discard_staged(directories)
        raise
    return identifier


def discard_staged(directories: list[Path]) -> None:
    for directory in directories:
        shutil.rmtree(directory, ignore_errors=True)


def submit(manager: "Manager", token: str) -> dict:
    with manager.guard:
        existing = manager.store.workflow_submission(token)
        if existing:
            return workflow_results.status(manager, existing)
        reviewed = manager.workflow_previews.get(token)
        if (
            reviewed is None
            or workflow_planning.plan(
                manager, reviewed.specification, reviewed.workflow_id
            )
            != reviewed
        ):
            raise ValueError("Workflow preview is stale; review inputs again")
        if (
            reviewed.workflow_id is None
            and reviewed.specification.parent
            and manager.store.workflow_children(reviewed.specification.parent)
        ):
            raise ValueError("A follow-up was already submitted; refresh the workflow")
        id = publish(manager, token, reviewed)
        manager.workflow_previews.pop(token)
        manager.wake.set()
        return workflow_results.status(manager, id)
