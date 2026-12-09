"""Data persisted for molecular calculations independently of QE records."""

from enum import StrEnum
from typing import NotRequired, TypedDict


class Engine(StrEnum):
    ORCA = "orca"
    CP2K = "cp2k"
    XTB = "xtb"
    CREST = "crest"
    CENSO = "censo"
    PYSCF = "pyscf"


class Operation(StrEnum):
    SINGLE_POINT = "single_point"
    OPTIMIZATION = "optimization"
    ENSEMBLE_SEARCH = "ensemble_search"
    REFINEMENT = "refinement"


class ChemistryRequest(TypedDict):
    engine: Engine
    operation: Operation
    xyz: str
    charge: int
    multiplicity: int
    max_cycles: NotRequired[int]
    crest_quick: NotRequired[bool]
    solvation: NotRequired[str]
    solvent: NotRequired[str]
    opt_level: NotRequired[str]
    method: NotRequired[str]
    basis: NotRequired[str]


class ChemistryProtocol(TypedDict):
    engine: Engine
    operation: Operation
    version: str
    protocol: str
    protocol_hash: str
    charge: int
    multiplicity: int
    spin: int
    file_hashes: dict[str, str]
    native_argv: NotRequired[list[str]]
    environment: NotRequired[dict[str, str]]
    runtime_installation: NotRequired[dict[str, object]]


class ScientificResult(TypedDict):
    geometry_converged: NotRequired[bool]
    accepted: bool
    converged: bool | None
    energy: float | None
    energy_units: str
    coordinates: str | None
    reason: str
