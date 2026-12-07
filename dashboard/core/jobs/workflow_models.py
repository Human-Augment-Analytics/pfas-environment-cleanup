"""Specifications and persisted identities for molecular workflows."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypedDict

from dashboard.core import execution, models
from dashboard.core.chemistry import calculations, interaction
from dashboard.core.jobs.persistence import Store

ENERGY_DEFINITION = calculations.Objective.FROZEN_INTERACTION
MAX_SEEDED_POSES = 6
MAX_REFINED_POSES = 3
MAX_CONFORMER_SECONDS = 600
COMPLEX_LEG = interaction.LEGS[0]


class SystemSource(StrEnum):
    CANDIDATE_TFA = "candidate_tfa"
    CUSTOM = "custom"
    PF4 = "pf4"


class Phase(StrEnum):
    PREPARATION = "preparation"
    ENERGY = "energy"
    REFINEMENT = "refinement"


@dataclass(frozen=True)
class Method:
    preset: str
    target: str = execution.ExecutionMode.LOCAL
    cpus: int = 1
    memory_gib: float = 4
    timeout: float | None = None
    settings: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Specification:
    candidate: str
    methods: list[Method]
    xyz: str | None = None
    host: list[int] = field(default_factory=list)
    guest: list[int] = field(default_factory=list)
    spins: dict[str, interaction.Spin] = field(default_factory=dict)
    objective: calculations.Objective = ENERGY_DEFINITION
    placements: list[str] = field(default_factory=list)
    parent: str | None = None
    phase: Phase = Phase.ENERGY
    selected_poses: list[str] = field(default_factory=list)
    preparation: Method | None = None
    source: SystemSource | None = None
    provenance: dict | None = None


class PlannedLeg(TypedDict):
    key: str
    request: models.TaskRequest
    preview: dict
    descriptor: dict


@dataclass(frozen=True)
class Review:
    specification: Specification
    workflow_id: str | None
    legs: list[PlannedLeg]
    geometry_hash: str
    retry_parents: dict[str, str]
    groups: dict[str, str]


def leg_key(group: str, method: int, leg: str) -> str:
    return f"{group}/{method}/{leg}" if group else f"{method}/{leg}"


def require_workflow(store: Store, id: str) -> dict:
    workflow = store.workflow(id)
    if workflow is None:
        raise ValueError("Unknown workflow")
    return workflow


def stored_specification(workflow: dict) -> Specification:
    data = workflow["specification"]
    return Specification(
        candidate=data["candidate"],
        source=data.get("source"),
        provenance=data.get("provenance"),
        methods=[Method(**method) for method in data["methods"]],
        xyz=data["xyz"],
        host=data["host"],
        guest=data["guest"],
        spins={leg: interaction.Spin(**spin) for leg, spin in data["spins"].items()},
        objective=calculations.Objective(data.get("objective", ENERGY_DEFINITION)),
        placements=data.get("placements", []),
        parent=data.get("parent"),
        phase=Phase(data.get("phase", Phase.ENERGY)),
        selected_poses=data.get("selected_poses", []),
        preparation=Method(**data["preparation"]) if data.get("preparation") else None,
    )
