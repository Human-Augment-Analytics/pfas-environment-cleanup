"""Resolved scientific input and native calculation specifications."""

from dataclasses import dataclass

from dashboard.core.backends.specs import (
    CommandSpec,
    EnvironmentVariable,
    FileDependency,
)
from dashboard.core.chemistry import xyz
from dashboard.core.chemistry.engine_models import ChemistryRequest, Operation
from engines import xtb

SOURCE_FILE = "geometry.xyz"
SINGLE_CPU = 1


@dataclass(frozen=True)
class Calculation:
    """Validated XYZ frames and scientific settings supplied by orchestration."""

    operation: Operation
    frames: tuple[xyz.Geometry, ...]
    charge: int
    multiplicity: int
    cpus: int
    crest_quick: bool = False
    max_cycles: int | None = None
    solvation: str = "gas"
    solvent: str | None = None
    opt_level: str | None = None
    method: str = "r2SCAN-3c"
    basis: str | None = None

    @classmethod
    def from_request(cls, request: ChemistryRequest, cpus: int) -> "Calculation":
        """Resolve inline XYZ and validate the common charge and spin constraints."""
        frames = tuple(xyz.ensemble(request["xyz"]))
        xyz.validate_spin(frames[0], request["charge"], request["multiplicity"])
        if cpus < SINGLE_CPU:
            raise ValueError("A calculation requires at least one CPU")
        return cls(
            request["operation"],
            frames,
            request["charge"],
            request["multiplicity"],
            cpus,
            request.get("crest_quick", False),
            request.get("max_cycles"),
            solvation=request.get("solvation", "gas"),
            solvent=request.get("solvent"),
            opt_level=request.get("opt_level"),
            method=request.get("method", "r2SCAN-3c"),
            basis=request.get("basis"),
        )


@dataclass(frozen=True)
class InputArtifact:
    """Generated native input content at a calculation-relative path."""

    path: str
    content: str


@dataclass(frozen=True)
class EngineJobSpec:
    """Native inputs and execution requirements independent of any target."""

    command: CommandSpec
    input_text: str
    protocol: str
    artifacts: tuple[InputArtifact, ...]
    environment: tuple[EnvironmentVariable, ...]
    dependencies: tuple[FileDependency, ...] = ()


def thread_environment(threads: int) -> tuple[EnvironmentVariable, ...]:
    """Cap thread pools consistently across native and container runtimes."""
    return tuple(
        EnvironmentVariable(name, value)
        for name, value in xtb.XTBAdapter.get_environment(cpus=threads).items()
    )


def validate(
    calculation: Calculation,
    engine: str,
    operations: tuple[Operation, ...],
    *,
    single_cpu: bool = False,
    ensemble: bool = False,
) -> None:
    """Check scientific operation, CPU and frame restrictions of an adapter."""
    if calculation.operation not in operations:
        raise ValueError(f"{engine} does not support {calculation.operation}")
    if single_cpu and calculation.cpus != SINGLE_CPU:
        raise ValueError(f"{engine.upper()} pilot requires one CPU")
    if not ensemble and len(calculation.frames) != 1:
        raise ValueError(f"{engine} requires one XYZ frame")
