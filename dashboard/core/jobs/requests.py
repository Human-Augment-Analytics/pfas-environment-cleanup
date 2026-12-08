"""Shared calculation request schema for Python, HTTP, and request-file clients."""

from typing import cast

from pydantic import BaseModel, StrictInt

from dashboard.core import models
from dashboard.core.chemistry.engine_models import Engine, Operation


class MolecularAction(BaseModel):
    engine: Engine
    operation: Operation
    xyz: str
    charge: StrictInt
    multiplicity: StrictInt
    max_cycles: StrictInt | None = None
    crest_quick: bool = False


class Action(BaseModel):
    chemistry: MolecularAction | None = None
    kind: str
    candidate: str
    system: str = "candidate"
    processes: StrictInt = 1
    target: str = "local"
    timeout: float | None = None
    expected_hash: str | None = None
    input_id: str | None = None
    preview_id: str | None = None
    expected_pseudos: dict[str, str] | None = None
    runtime: str = "native"
    memory_gib: float = 4
    scheduler: models.SchedulerSettings | None = None

    def task_request(self) -> models.TaskRequest:
        return cast(
            models.TaskRequest,
            self.model_dump()
            | {"batch_id": None, "position": None, "checked_preflight": False},
        )
