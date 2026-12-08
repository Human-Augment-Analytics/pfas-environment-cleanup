"""Prepare GFN2-xTB conformer searches using the native CREST CLI."""

from types import MappingProxyType

from dashboard.core.backends.specs import CommandSpec
from dashboard.core.chemistry.engine_adapters import base, output, xtb
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult

OPERATIONS = (Operation.ENSEMBLE_SEARCH,)
QUICK_PROTOCOL = xtb.QUICK_PROTOCOL
QUICK_SETTINGS = MappingProxyType(
    {"model": xtb.PROTOCOL, "solvent": "GBSA water", "mdlen_ps": 1}
)
QUICK_ARGUMENTS = ("--gbsa", "water", "-quick", "-mdlen", "1.0")
QUICK_EVIDENCE_KEY = "bounded_search_smoke_evidence"
VERSION_PROBE = CommandSpec(Engine.CREST, ("--version",))


def arguments(calculation: base.Calculation) -> tuple[str, ...]:
    """Apply the bounded search flags only for the bounded workflow."""
    quick = QUICK_ARGUMENTS if calculation.crest_quick else ()
    return (
        base.SOURCE_FILE,
        "--gfn2",
        "-T",
        str(calculation.cpus),
        *quick,
        *base.charge_spin_arguments(calculation, "--chrg", "--uhf"),
    )


def prepare(calculation: base.Calculation) -> base.EngineJobSpec:
    """Prepare the single starting geometry and native search parameters."""
    base.validate(calculation, Engine.CREST, OPERATIONS)
    source = calculation.frames[0].xyz
    return base.EngineJobSpec(
        CommandSpec(Engine.CREST, arguments(calculation)),
        source,
        QUICK_PROTOCOL if calculation.crest_quick else xtb.PROTOCOL,
        (base.InputArtifact(base.SOURCE_FILE, source),),
        base.thread_environment(calculation.cpus),
    )


ENSEMBLE_FILE = "crest_conformers.xyz"
OUTPUT_FILES = (ENSEMBLE_FILE, "crest_best.xyz")
TERMINATION = "CREST terminated normally."


def parse(
    operation: Operation, artifacts: output.CalculationArtifacts
) -> ScientificResult:
    """Check CREST termination, atom order and finite conformer energies."""
    directory = artifacts.directory
    frames = output.read_coordinates(
        directory / ENSEMBLE_FILE, output.source_geometry(directory)
    )
    energies = [output.finite_energy(frame.comment.split()[0]) for frame in frames]
    completed = TERMINATION in artifacts.stdout and None not in energies
    energy = (
        min(value for value in energies if value is not None) if completed else None
    )
    return output.ensemble_result(ENSEMBLE_FILE, energy)
