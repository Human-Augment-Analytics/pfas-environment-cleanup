"""Versioned protocols and execution capabilities shared by dashboard workflows."""

from dataclasses import asdict, dataclass
from enum import StrEnum

from dashboard.core import execution
from dashboard.core.chemistry import engines, pyscf_point
from dashboard.core.chemistry.engine_models import Engine, Operation


class Objective(StrEnum):
    FROZEN_INTERACTION = "frozen_interaction"
    RELAXED_BINDING = "relaxed_electronic_binding"
    POSE_SCREEN = "binding_pose_screen"
    CONFORMER_SEARCH = "bounded_conformer_search"
    BINDING_FREE_ENERGY = "binding_free_energy"


@dataclass(frozen=True)
class ScientificProtocol:
    preset: str
    settings: dict[str, str | int]
    settings_hash: str
    input_hash: str


@dataclass(frozen=True)
class ExecutionEnvironment:
    target: str
    runtime: str
    runtime_version: str
    smoke_evidence: str | None
    resources: dict


@dataclass(frozen=True)
class Calculation:
    objective: Objective
    engine: str
    operation: str
    scientific_protocol: ScientificProtocol
    execution_environment: ExecutionEnvironment


@dataclass(frozen=True)
class Preset:
    engine: str
    operation: str
    settings: dict[str, str | int]
    frozen_targets: tuple[str, ...] = ()
    implemented: bool = True


XTB_PRESET = "semiempirical-v1"
CREST_PRESET = "conformer-v1"
LOCAL = (execution.ExecutionMode.LOCAL,)
PRESETS = {
    XTB_PRESET: Preset(
        Engine.XTB,
        Operation.SINGLE_POINT,
        {"model": "GFN2-xTB", "solvent": "gas"},
        LOCAL,
    ),
    CREST_PRESET: Preset(
        Engine.CREST,
        Operation.ENSEMBLE_SEARCH,
        engines.CREST_QUICK_SETTINGS,
    ),
    "molecular-dft-v1": Preset(
        Engine.PYSCF,
        Operation.SINGLE_POINT,
        {
            "functional": pyscf_point.FUNCTIONAL,
            "basis": pyscf_point.BASIS,
            "solvent": "gas",
            "max_cycles": pyscf_point.DEFAULT_MAX_CYCLES,
        },
        LOCAL,
    ),
    "higher-accuracy-dft-v1": Preset(
        Engine.ORCA,
        Operation.SINGLE_POINT,
        {"method": "r2SCAN-3c", "scf": "TightSCF", "solvent": "gas"},
    ),
    "aqueous-dft-v1": Preset(
        Engine.ORCA,
        Operation.SINGLE_POINT,
        {"method": "r2SCAN-3c", "solvent": "water", "model": "SMD"},
        implemented=False,
    ),
    "periodic-v1": Preset(
        execution.TaskKind.QE,
        execution.QE_DEFAULT_CALCULATION,
        {"source": "reviewed QE input deck"},
    ),
}


def catalog(adapters: dict, qe_runtimes: dict, target_enabled: bool) -> dict:
    entries = {
        engine: {
            **runtime,
            "implemented_operations": engines.OPERATIONS[engine],
            "available": runtime["available"] and target_enabled,
        }
        for engine, runtime in adapters.items()
    }
    entries[execution.TaskKind.QE] = {
        "implemented_operations": (
            execution.TaskKind.ESTIMATE_RAM,
            execution.TaskKind.QE,
        ),
        "available": target_enabled
        and any(qe_runtimes[runtime]["available"] for runtime in execution.Runtime),
        "runtimes": {runtime: qe_runtimes[runtime] for runtime in execution.Runtime},
    }
    return entries


def presets() -> dict[str, dict]:
    return {name: asdict(preset) for name, preset in PRESETS.items()}
