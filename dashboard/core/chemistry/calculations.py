"""Versioned protocols and execution capabilities shared by dashboard workflows."""

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import NotRequired, TypedDict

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
        engines.CREST.QUICK_SETTINGS,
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


TARGET_UNAVAILABLE = "target_unavailable"
OPERATION_NOT_IMPLEMENTED = "operation_not_implemented"
TARGET_UNAVAILABLE_MESSAGE = "This execution target is unavailable in the dashboard."


class Availability(TypedDict):
    available: bool
    reason: NotRequired[str | None]
    message: NotRequired[str | None]


def operation_status(info: dict, operation: str, target_enabled: bool) -> Availability:
    if not target_enabled:
        return {
            "available": False,
            "reason": TARGET_UNAVAILABLE,
            "message": TARGET_UNAVAILABLE_MESSAGE,
        }
    if not info["available"]:
        return {
            "available": False,
            "reason": info.get("reason"),
            "message": info.get("message"),
        }
    if operation not in info.get("operations", ()):
        return {
            "available": False,
            "reason": engines.VERIFICATION_INCOMPLETE,
            "message": f"Runtime verification for {operation} is incomplete.",
        }
    return {"available": True}


def bounded_search_status(info: dict, target_enabled: bool) -> Availability:
    status = operation_status(info, engines.Operation.ENSEMBLE_SEARCH, target_enabled)
    if status["available"] and not info.get(engines.CREST.QUICK_EVIDENCE_KEY):
        return {
            "available": False,
            "reason": engines.VERIFICATION_INCOMPLETE,
            "message": "A bounded CREST smoke test has not been recorded.",
        }
    return status


def catalog(adapters: dict, qe_runtimes: dict, target_enabled: bool) -> dict:
    entries = {
        engine: {
            **runtime,
            "implemented_operations": engines.ENGINES[engine].operations,
            "available": runtime["available"] and target_enabled,
            **(
                {"reason": TARGET_UNAVAILABLE, "message": TARGET_UNAVAILABLE_MESSAGE}
                if not target_enabled
                else {}
            ),
            "operation_status": {
                operation: operation_status(runtime, operation, target_enabled)
                for operation in engines.ENGINES[engine].operations
            },
        }
        for engine, runtime in adapters.items()
    }
    crest = adapters.get(engines.Engine.CREST)
    if crest is not None:
        entries[engines.Engine.CREST]["bounded_search_status"] = bounded_search_status(
            crest, target_enabled
        )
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


def preset_availability(preset: Preset, target: str, entries: dict) -> Availability:
    runtime = entries.get(preset.engine, {})
    if runtime.get("reason") == TARGET_UNAVAILABLE:
        return {
            "available": False,
            "reason": TARGET_UNAVAILABLE,
            "message": TARGET_UNAVAILABLE_MESSAGE,
        }
    if not preset.implemented or target not in preset.frozen_targets:
        runtime_status = runtime.get("operation_status", {}).get(preset.operation)
        if preset.implemented and runtime_status and not runtime_status["available"]:
            return runtime_status
        return {
            "available": False,
            "reason": OPERATION_NOT_IMPLEMENTED,
            "message": "This preset has no supported frozen workflow on this target.",
        }
    return runtime["operation_status"][preset.operation]


def reported_presets(catalog: dict) -> dict:
    return {
        name: {
            **asdict(preset),
            "availability": {
                target: preset_availability(preset, target, entries)
                for target, entries in catalog.items()
            },
        }
        for name, preset in PRESETS.items()
    }
