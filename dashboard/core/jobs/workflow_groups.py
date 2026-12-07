"""Review and atomically submit a bounded set of frozen workflows."""

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from dashboard.core.jobs import workflow_models, workflow_planning, workflows

if TYPE_CHECKING:
    from dashboard.core.jobs.tasks import Manager

MAX_CANDIDATES = 20
MAX_PENDING_GROUPS = 32


def review(
    manager: "Manager", specifications: list[workflow_models.Specification]
) -> dict:
    candidates = [item.candidate for item in specifications]
    if (
        len(candidates) != len(set(candidates))
        or not 1 <= len(candidates) <= MAX_CANDIDATES
    ):
        raise ValueError(f"Supply between 1 and {MAX_CANDIDATES} distinct candidates")
    methods = specifications[0].methods
    plans = []
    for item in specifications:
        if (
            item.methods != methods
            or item.objective != workflow_models.ENERGY_DEFINITION
            or item.source != workflow_models.SystemSource.CANDIDATE_TFA
        ):
            raise ValueError(
                "Every candidate must share the adsorbate and frozen protocols"
            )
        plan = workflow_planning.plan(manager, item, None)
        if plans and guest_configuration(item) != guest_configuration(
            plans[0].specification
        ):
            raise ValueError("Every candidate must share the same adsorbate")
        plans.append(plan)
    token = uuid4().hex
    with manager.guard:
        previews = manager.workflow_group_previews
        if len(previews) >= MAX_PENDING_GROUPS:
            del previews[next(iter(previews))]
        previews[token] = tuple(plans)
    return {
        "preview_id": token,
        "reviews": [
            {
                "candidate": plan.specification.candidate,
                **workflows.describe_review(manager, token, plan),
            }
            for plan in plans
        ],
    }


def guest_configuration(
    specification: workflow_models.Specification,
) -> tuple[object, object]:
    guest = (specification.provenance or {}).get("components", {}).get("guest", {})
    return guest.get("smiles"), specification.spins.get("guest")


def publish(
    manager: "Manager", token: str, plans: tuple[workflow_models.Review, ...]
) -> list[str]:
    directories: list[Path] = []
    artifacts: dict[str, Path] = {}
    records: list[dict] = []
    tasks: list[dict] = []
    try:
        for plan in plans:
            workflow, attempts = workflows.stage_workflow(
                manager, plan, uuid4().hex, directories, artifacts, group_id=token
            )
            records.append(workflow)
            tasks.extend(attempts)
        manager.store.publish_workflows(token, records, tasks, artifacts, group=True)
    except Exception:
        workflows.discard_staged(directories)
        raise
    return [record["id"] for record in records]


def submit(manager: "Manager", token: str) -> dict:
    with manager.guard:
        identifiers = manager.store.workflow_group(token)
        if identifiers is None:
            plans = manager.workflow_group_previews.get(token)
            if plans is None or any(
                workflow_planning.plan(manager, plan.specification, None) != plan
                for plan in plans
            ):
                raise ValueError("Group preview is stale; review inputs again")
            identifiers = publish(manager, token, plans)
            del manager.workflow_group_previews[token]
            manager.wake.set()
    return {"group_id": token, "workflows": identifiers}
