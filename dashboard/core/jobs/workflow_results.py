"""Read accepted energies, provenance and measurements from workflow records."""

import math
from dataclasses import asdict
from typing import TYPE_CHECKING

from dashboard.core import models
from dashboard.core.chemistry import calculations, interaction
from dashboard.core.jobs import measurements, workflow_models, workflow_planning
from dashboard.core.jobs.workflow_models import Phase, Specification

if TYPE_CHECKING:
    from dashboard.core.jobs.tasks import Manager


def describe_leg(manager: "Manager", ids: list[str]) -> dict:
    task = manager.store.get(ids[-1])
    leg = attempt_details(manager, task)
    leg["attempt_ids"] = ids
    leg["previous_attempts"] = [
        attempt_details(manager, manager.store.get(id)) for id in ids[:-1]
    ]
    return leg


def attempt_details(manager: "Manager", task: models.TaskRecord) -> dict:
    return {
        "task_id": task["id"],
        "status": task["status"],
        "result": task.get("scientific_result"),
        "error": task.get("error"),
        "chemistry": task["chemistry"],
        "runtime_evidence": task.get("runtime_evidence"),
        "settings_hash": task.get("settings_hash"),
        "runtime_signature": task.get("runtime_signature"),
        "measurement": measurements.observe(
            manager.store, task, manager.config.artifacts / task["id"]
        ),
        "energy_eh": interaction.accepted_hartree(task),
        "accepted": measurements.measurement_accepted(task),
        "artifacts": task["artifacts"],
        "created": task["created"],
        "ended": task["ended"],
    }


def method_result(method: dict, legs: dict[str, dict]) -> dict:
    values = {leg: item["energy_eh"] for leg, item in legs.items()}
    protocols = {
        (
            item["chemistry"]["protocol"],
            item["chemistry"]["version"],
            item["settings_hash"],
            item["runtime_signature"],
        )
        for item in legs.values()
    }
    observations = [item["measurement"] or {} for item in legs.values()]
    totals = {
        metric: complete_total(observations, metric)
        for metric in ("wall_seconds", "cpu_hours")
    }
    return {
        **method,
        **totals,
        "legs": legs,
        "energy_kcal_mol": compatible_energy(values, protocols),
    }


def compatible_energy(
    values: dict[str, float | None], protocols: set[tuple]
) -> float | None:
    if len(protocols) != 1 or any(value is None for value in values.values()):
        return None
    energy = interaction.energy_kcal_mol(
        {leg: value for leg, value in values.items() if value is not None}
    )
    return energy if math.isfinite(energy) else None


def complete_total(observations: list[dict], metric: str) -> float | None:
    values = [
        value
        for item in observations
        if isinstance(value := item.get(metric), (int, float))
    ]
    return sum(values) if values and len(values) == len(observations) else None


def method_rows(manager: "Manager", workflow: dict, group: str) -> list[dict]:
    attempts = workflow["attempts"]
    return [
        method_result(
            method,
            {
                leg: describe_leg(
                    manager, attempts[workflow_models.leg_key(group, index, leg)]
                )
                for leg in interaction.LEGS
            },
        )
        for index, method in enumerate(workflow["specification"]["methods"])
    ]


def ranked_poses(groups: dict[str, list[dict]]) -> list[dict]:
    ranking = [
        {"pose": name, "energy_kcal_mol": methods[0]["energy_kcal_mol"]}
        for name, methods in groups.items()
        if methods[0]["energy_kcal_mol"] is not None
    ]
    return sorted(ranking, key=lambda item: item["energy_kcal_mol"])


def status(manager: "Manager", id: str) -> dict:
    with manager.guard:
        workflow = workflow_models.require_workflow(manager.store, id)
        specification = workflow_models.stored_specification(workflow)
        preparation = specification.phase == Phase.PREPARATION
        groups = (
            {}
            if preparation
            else {
                group: method_rows(manager, workflow, group)
                for group in workflow.get("groups", {"": ""})
            }
        )
        steps = (
            {
                key: describe_leg(manager, ids)
                for key, ids in workflow["attempts"].items()
            }
            if preparation
            else {}
        )
        return describe_status(manager, workflow, specification, groups, steps)


def describe_status(
    manager: "Manager",
    workflow: dict,
    specification: Specification,
    groups: dict[str, list[dict]],
    steps: dict[str, dict],
) -> dict:
    methods = groups.get("", [])
    energies = [
        method["energy_kcal_mol"]
        for method in methods
        if method["energy_kcal_mol"] is not None
    ]
    spread = max(energies) - min(energies) if len(energies) > 1 else None
    legs = list(steps.values()) or [
        leg
        for rows in groups.values()
        for method in rows
        for leg in method["legs"].values()
    ]
    ended = [leg["ended"] for leg in legs]
    observations = [
        attempt["measurement"] or {}
        for leg in legs
        for attempt in [*leg["previous_attempts"], leg]
    ]
    return {
        **{key: value for key, value in workflow.items() if key != "specification"},
        "total_wall_seconds": complete_total(observations, "wall_seconds"),
        "total_cpu_hours": complete_total(observations, "cpu_hours"),
        "objective": specification.objective,
        "phase": specification.phase,
        "methods": methods,
        "pose_groups": {name: rows for name, rows in groups.items() if name},
        "ranked_poses": ranked_poses(groups)
        if specification.objective == calculations.Objective.POSE_SCREEN and groups
        else [],
        "preparation": steps,
        "retry_methods": [asdict(method) for method in specification.methods],
        "retry_preparation": asdict(
            workflow_planning.preparation_method(
                specification, workflow_planning.preparation_operation(specification)
            )
        )
        if steps
        else None,
        "followups": manager.store.workflow_children(workflow["id"]),
        "parent": specification.parent,
        "predictive_validation": interaction.PREDICTIVE_VALIDATION,
        "spread_kcal_mol": spread,
        "review_spread": spread is not None
        and spread >= interaction.REVIEW_SPREAD_KCAL_MOL,
        "system": "PF4–β-cyclodextrin"
        if specification.xyz is None
        else f"Candidate {workflow['candidate']} custom complex",
        "elapsed_seconds": measurements.elapsed(workflow["created"], max(ended))
        if ended and all(ended)
        else None,
    }
