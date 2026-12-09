"""Render bounded ORCA molecular DFT decks."""

import re
from pathlib import Path

from dashboard.core import execution
from dashboard.core.backends.specs import CommandSpec, EnvironmentVariable
from dashboard.core.chemistry import xyz
from dashboard.core.chemistry.engine_adapters import base, output
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult
from engines.core import command_builders

OPERATIONS = (Operation.SINGLE_POINT, Operation.OPTIMIZATION)
PROTOCOL = "r2SCAN-3c TightSCF"
# The supported installation check runs a small deck. ORCA prints its version
# in that calculation's banner, which is retained in the archived smoke log.
VERSION_PROBE = None


def input_text(calculation: base.Calculation, geometry: xyz.Geometry) -> str:
    mode = "Opt" if calculation.operation == Operation.OPTIMIZATION else "SP"
    keywords = [_keyword(calculation.method), "TightSCF", mode]
    if calculation.basis is not None:
        keywords.append(_keyword(calculation.basis))
    solvation = _solvation(calculation)
    return (
        f"! {' '.join(keywords)}\n"
        + solvation
        + f"* xyz {calculation.charge} {calculation.multiplicity}\n"
        + f"{geometry.coordinates}\n*\n"
    )


def _keyword(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9+*,()._-]+", value):
        raise ValueError(
            "ORCA method, basis and solvent must be single native keywords"
        )
    return value


def _solvation(calculation: base.Calculation) -> str:
    model = calculation.solvation
    if model == "gas":
        if calculation.solvent is not None:
            raise ValueError("Gas phase excludes solvent")
        return ""
    if model not in ("cpcm", "smd") or not calculation.solvent:
        raise ValueError("ORCA solvation requires cpcm or smd and a solvent")
    solvent = _keyword(calculation.solvent)
    if model == "cpcm":
        return f"! CPCM({solvent})\n"
    return f'%cpcm\n  smd true\n  SMDsolvent "{solvent}"\nend\n'


def command_builder(
    calculation: base.Calculation,
) -> command_builders.ORCACommandBuilder:
    """Construct from already archived native inputs; staging stays in the queue."""
    return command_builders.ORCACommandBuilder(
        input_file=Path(execution.INPUT_FILE),
        executable=Engine.ORCA,
        cpus=calculation.cpus,
    )


def arguments(calculation: base.Calculation) -> tuple[str, ...]:
    """Use the standalone scientific argv while retaining logical runtime resolution."""
    return tuple(command_builder(calculation).get_command()[1:])


def prepare(calculation: base.Calculation) -> base.EngineJobSpec:
    """Prepare a single CPU ORCA calculation with its source geometry."""
    base.validate(calculation, Engine.ORCA, OPERATIONS, single_cpu=True)
    frame = calculation.frames[0]
    return base.EngineJobSpec(
        CommandSpec(Engine.ORCA, arguments(calculation)),
        input_text(calculation, frame),
        input_text(calculation, frame).split("* xyz", 1)[0].strip(),
        (base.InputArtifact(base.SOURCE_FILE, frame.xyz),),
        tuple(
            EnvironmentVariable(name, value)
            for name, value in command_builder(calculation).get_environment().items()
        ),
    )


OPTIMIZED_FILE = "input.xyz"
OUTPUT_FILES = (OPTIMIZED_FILE,)
MARKERS = output.OutputMarkers(
    rf"FINAL SINGLE POINT ENERGY\s+{output.NUMBER}",
    "ORCA TERMINATED NORMALLY",
    "SCF CONVERGED AFTER",
    "THE OPTIMIZATION HAS CONVERGED",
    "SCF NOT CONVERGED",
)


def parse(
    operation: Operation, artifacts: output.CalculationArtifacts
) -> ScientificResult:
    """Read native evidence and check the coordinates required by the operation."""
    evidence = output.scalar_evidence(MARKERS, artifacts.stdout, artifacts.stderr)
    return output.scalar_result(
        operation, artifacts, evidence, OPTIMIZED_FILE, MARKERS.optimization
    )
