"""Prepare standalone GFN2-xTB energy and geometry optimization jobs."""

from pathlib import Path

from dashboard.core.backends.specs import CommandSpec, EnvironmentVariable
from dashboard.core.chemistry.engine_adapters import base, output
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult
from engines import xtb as native_xtb
from engines.core import command_builders

OPERATIONS = (Operation.SINGLE_POINT, Operation.OPTIMIZATION)
PROTOCOL = native_xtb.PROTOCOL
QUICK_PROTOCOL = "GFN2-xTB GBSA water quick 1 ps"
VERSION_PROBE = CommandSpec(Engine.XTB, ("--version",))


def prepare(calculation: base.Calculation) -> base.EngineJobSpec:
    """Generate one geometry and its native launch specification."""
    if calculation.operation not in OPERATIONS or len(calculation.frames) != 1:
        raise ValueError(
            "xTB requires one XYZ frame and an energy or optimization operation"
        )
    source = calculation.frames[0].xyz
    builder = command_builders.XTBCommandBuilder(
        input_file=Path(base.SOURCE_FILE),
        input_name=base.SOURCE_FILE,
        charge=calculation.charge,
        multiplicity=calculation.multiplicity,
        cpus=calculation.cpus,
        optimize=calculation.operation == Operation.OPTIMIZATION,
        solvation=calculation.solvation,
        solvent=calculation.solvent,
        opt_level=calculation.opt_level,
    )
    argv = builder.get_command()
    environment = builder.get_environment()
    # Bridge into reviewed runtime specs; resolution and parsing stay in the dashboard.
    return base.EngineJobSpec(
        CommandSpec(argv[0], tuple(argv[1:])),
        source,
        QUICK_PROTOCOL if calculation.crest_quick else PROTOCOL,
        (base.InputArtifact(base.SOURCE_FILE, source),),
        tuple(EnvironmentVariable(name, value) for name, value in environment.items()),
    )


OPTIMIZED_FILE = "xtbopt.xyz"
OUTPUT_FILES = (OPTIMIZED_FILE,)
MARKERS = output.OutputMarkers(
    rf"\| TOTAL ENERGY\s+{output.NUMBER}\s+Eh",
    "normal termination of xtb",
    "convergence criteria satisfied",
    "GEOMETRY OPTIMIZATION CONVERGED",
    "SCC is NOT converged",
)


def parse(
    operation: Operation, artifacts: output.CalculationArtifacts
) -> ScientificResult:
    """Read native evidence and check the coordinates required by the operation."""
    evidence = output.scalar_evidence(MARKERS, artifacts.stdout, artifacts.stderr)
    return output.scalar_result(
        operation, artifacts, evidence, OPTIMIZED_FILE, MARKERS.optimization
    )
