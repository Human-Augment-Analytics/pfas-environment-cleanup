"""Prepare standalone GFN2-xTB energy and geometry optimization jobs."""

from dashboard.core.backends.specs import CommandSpec
from dashboard.core.chemistry.engine_adapters import base, output
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult

OPERATIONS = (Operation.SINGLE_POINT, Operation.OPTIMIZATION)
MODEL = "2"
PROTOCOL = "GFN2-xTB"
QUICK_PROTOCOL = "GFN2-xTB GBSA water quick 1 ps"
VERSION_PROBE = CommandSpec(Engine.XTB, ("--version",))


def arguments(calculation: base.Calculation) -> tuple[str, ...]:
    """Render native flags with the requested xTB thread count."""
    mode = "--opt" if calculation.operation == Operation.OPTIMIZATION else "--sp"
    return (
        base.SOURCE_FILE,
        mode,
        "--gfn",
        MODEL,
        "--parallel",
        str(calculation.cpus),
        *base.charge_spin_arguments(calculation, "--chrg", "--uhf"),
    )


def prepare(calculation: base.Calculation) -> base.EngineJobSpec:
    """Generate one geometry and its native launch specification."""
    if calculation.operation not in OPERATIONS or len(calculation.frames) != 1:
        raise ValueError(
            "xTB requires one XYZ frame and an energy or optimization operation"
        )
    source = calculation.frames[0].xyz
    return base.EngineJobSpec(
        CommandSpec(Engine.XTB, arguments(calculation)),
        source,
        QUICK_PROTOCOL if calculation.crest_quick else PROTOCOL,
        (base.InputArtifact(base.SOURCE_FILE, source),),
        base.thread_environment(calculation.cpus),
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
