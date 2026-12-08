"""Generate a bounded CENSO refinement with stable conformer identifiers."""

import json
import math
from collections.abc import Sequence
from pathlib import Path

from dashboard.core.backends.specs import (
    CommandSpec,
    EnvironmentVariable,
    FileDependency,
)
from dashboard.core.chemistry import xyz
from dashboard.core.chemistry.engine_adapters import base, output
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult
from engines.core import command_builders

OPERATIONS = (Operation.REFINEMENT,)
PROTOCOL = "CENSO per-run refinement"
CONFIG_FILE = "censo.ini"
MIN_ENSEMBLE_SIZE = 2
MAX_ENSEMBLE_SIZE = 20
DEPENDENCIES = (
    FileDependency("config", CONFIG_FILE, (("paths", "orca"), ("paths", "xtb"))),
)
VERSION_PROBE = CommandSpec(Engine.CENSO, ("--version",))


def ensemble(frames: Sequence[xyz.Geometry]) -> str:
    return "".join(
        f"{len(frame.elements)}\n{conformer_comment(frame, index)}\n{frame.coordinates}\n"
        for index, frame in enumerate(frames, start=1)
    )


def conformer_comment(frame: xyz.Geometry, number: int) -> str:
    # CENSO uses conformer names in working paths. Generate names and keep only
    # a finite, optional numeric energy from the original XYZ comment.
    name = f"CONF{number}"
    for token in frame.comment.split():
        try:
            energy = float(token)
        except ValueError:
            continue
        if math.isfinite(energy):
            return f"{name} {energy:.17g}"
    return name


def command_builder(
    calculation: base.Calculation,
) -> command_builders.CENSOCommandBuilder:
    """Construct from already archived native inputs; staging stays in the queue."""
    return command_builders.CENSOCommandBuilder(
        input_file=Path(base.SOURCE_FILE),
        input_name=base.SOURCE_FILE,
        config_file=Path(CONFIG_FILE),
        charge=calculation.charge,
        multiplicity=calculation.multiplicity,
        cpus=calculation.cpus,
    )


def arguments(calculation: base.Calculation) -> tuple[str, ...]:
    """Use the standalone scientific argv while retaining logical runtime resolution."""
    return tuple(command_builder(calculation).get_command()[1:])


def prepare(calculation: base.Calculation) -> base.EngineJobSpec:
    """Render a canonical XYZ ensemble and declare the required CENSO config."""
    count = len(calculation.frames)
    if not MIN_ENSEMBLE_SIZE <= count <= MAX_ENSEMBLE_SIZE:
        raise ValueError(
            f"CENSO needs a validated ensemble with {MIN_ENSEMBLE_SIZE}–{MAX_ENSEMBLE_SIZE} conformers"
        )
    base.validate(calculation, Engine.CENSO, OPERATIONS, ensemble=True)
    source = ensemble(calculation.frames)
    return base.EngineJobSpec(
        CommandSpec(Engine.CENSO, arguments(calculation)),
        source,
        PROTOCOL,
        (base.InputArtifact(base.SOURCE_FILE, source),),
        tuple(
            EnvironmentVariable(name, value)
            for name, value in command_builder(calculation).get_environment().items()
        ),
        DEPENDENCIES,
    )


ENSEMBLE_FILE = "3_REFINEMENT.xyz"
REFINEMENT_REPORT = "3_REFINEMENT.json"
OUTPUT_FILES = (ENSEMBLE_FILE, REFINEMENT_REPORT)


def refinement_energy(directory: Path, conformer_count: int) -> float | None:
    """Return the best energy when the report covers the entire ensemble."""
    report = json.loads((directory / REFINEMENT_REPORT).read_text())
    conformers = report["data"]
    if len(conformers) != conformer_count:
        return None
    energies = [output.finite_energy(item["gtot"]) for item in conformers.values()]
    if not energies or None in energies:
        return None
    return min(value for value in energies if value is not None)


def parse(
    operation: Operation, artifacts: output.CalculationArtifacts
) -> ScientificResult:
    """Cross-check CENSO's coordinate file against its refinement report."""
    directory = artifacts.directory
    frames = output.read_coordinates(
        directory / ENSEMBLE_FILE, output.source_geometry(directory)
    )
    return output.ensemble_result(
        ENSEMBLE_FILE, refinement_energy(directory, len(frames))
    )
