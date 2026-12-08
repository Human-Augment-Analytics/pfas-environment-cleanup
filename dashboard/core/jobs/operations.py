"""Interface-neutral review, inspection and retry recipes using the existing Manager.

The caller owns Manager's lifetime. No operation starts a worker or opens another
job database. HTTP status codes and terminal formatting belong to the adapters.
"""

import json
from typing import TYPE_CHECKING, TypedDict

from dashboard.core import execution
from dashboard.core.jobs import reproducibility
from dashboard.core.jobs.requests import Action

if TYPE_CHECKING:
    from dashboard.core.jobs.tasks import Manager


def preview_job(*, manager: "Manager", action: Action) -> dict:
    if action.kind == execution.TaskKind.CHEMISTRY:
        return manager.preview_molecular_action(action.task_request())
    return manager.preview(
        action.candidate,
        action.system,
        action.processes,
        action.target,
        action.runtime,
        action.input_id,
        action.kind,
        scheduler=action.scheduler,
        memory_gib=action.memory_gib,
        timeout=action.timeout,
    )


def submit_job(*, manager: "Manager", action: Action) -> dict:
    """Require an exact scientific review token before normal queue admission."""
    if action.kind in execution.CALCULATION_KINDS and not action.preview_id:
        raise ValueError("Preview this calculation and submit its reviewed request")
    return manager.queue(**action.model_dump())


def reviewed_request(*, action: Action, preview: dict) -> dict:
    """Bind a request to a preview, without claiming the user has approved it."""
    return action.model_dump(mode="json") | {
        "preview_id": preview.get("preview_id"),
        "expected_hash": preview.get("input_hash"),
        "expected_pseudos": preview.get("pseudopotentials"),
    }


class Recipe(TypedDict):
    job_id: str
    directory: str
    manifest: dict[str, object] | None
    replay: str | None
    execution_observation: dict[str, object] | None


def get_recipe(*, manager: "Manager", job_id: str) -> Recipe:
    """Inspect archived artifacts only; never execute the replay script."""
    task = manager.store.get(job_id)
    directory = manager.config.artifacts / task["id"]
    manifest = directory / reproducibility.MANIFEST_FILE
    replay = directory / reproducibility.REPLAY_FILE
    return {
        "job_id": task["id"],
        "directory": str(directory),
        "manifest": json.loads(manifest.read_text()) if manifest.is_file() else None,
        "replay": replay.read_text() if replay.is_file() else None,
        "execution_observation": reproducibility.execution_observation(
            directory=directory
        ),
    }


def get_results(*, manager: "Manager", job_id: str) -> dict:
    """Keep scientific acceptance, scheduler state and resource accounting separate."""
    task = manager.store.get(job_id)
    return {
        key: task.get(key)
        for key in (
            "id",
            "status",
            "scientific_result",
            "evidence",
            "ram_estimate",
            "scheduler",
            "resources",
            "usage",
            "artifacts",
            "error",
        )
    }


def retry_request(*, manager: "Manager", job_id: str) -> Action:
    """Create a fresh review request; retries never submit or reuse consumed tokens."""
    task = manager.store.get(job_id)
    if task["status"] in (execution.TaskStatus.QUEUED, execution.TaskStatus.RUNNING):
        raise ValueError(
            "Cancel or finish the active attempt before requesting a retry"
        )
    original = task.get("reviewed_request")
    if original is not None:
        return Action.model_validate(
            {
                key: value
                for key, value in original.items()
                if key in Action.model_fields
                and key not in ("preview_id", "expected_hash", "expected_pseudos")
            }
        )
    if task["kind"] == execution.TaskKind.CHEMISTRY:
        raise ValueError(
            "Historical molecular request is incomplete; supply a new request file. Use replay to inspect the archived recipe"
        )
    values: dict[str, object] = {
        key: task[key] for key in execution.PERSISTED_REQUEST_FIELDS if key in task
    }
    values.pop("batch_id", None)
    values.pop("position", None)
    values.update(
        memory_gib=task["resources"]["memory_bytes"] / execution.GIB,
        scheduler=task.get("scheduler_settings"),
        input_id=task.get("input_id"),
    )
    return Action.model_validate(values)
