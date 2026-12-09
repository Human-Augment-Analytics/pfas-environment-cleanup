"""Prepare GFN2-xTB conformer searches using the native CREST CLI."""

from pathlib import Path
from types import MappingProxyType

from dashboard.core.backends.specs import CommandSpec, EnvironmentVariable
from dashboard.core.chemistry.engine_adapters import base, output, xtb
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult
from engines.core import command_builders

OPERATIONS = (Operation.ENSEMBLE_SEARCH,)
QUICK_PROTOCOL = xtb.QUICK_PROTOCOL
QUICK_SETTINGS = MappingProxyType(
    {"model": xtb.PROTOCOL, "solvent": "GBSA water", "mdlen_ps": 1}
)
QUICK_ARGUMENTS = command_builders.CRESTCommandBuilder.QUICK_ARGUMENTS
QUICK_EVIDENCE_KEY = "bounded_search_smoke_evidence"
VERSION_PROBE = CommandSpec(Engine.CREST, ("--version",))


def command_builder(
    calculation: base.Calculation,
) -> command_builders.CRESTCommandBuilder:
    """Construct from already archived native inputs; staging stays in the queue."""
    return command_builders.CRESTCommandBuilder(
        input_file=Path(base.SOURCE_FILE),
        input_name=base.SOURCE_FILE,
        charge=calculation.charge,
        multiplicity=calculation.multiplicity,
        cpus=calculation.cpus,
        quick=calculation.crest_quick,
        solvation=calculation.solvation,
        solvent=calculation.solvent,
    )


def arguments(calculation: base.Calculation) -> tuple[str, ...]:
    """Use the standalone scientific argv while retaining logical runtime resolution."""
    return tuple(command_builder(calculation).get_command()[1:])


def prepare(calculation: base.Calculation) -> base.EngineJobSpec:
    """Prepare the single starting geometry and native search parameters."""
    base.validate(calculation, Engine.CREST, OPERATIONS)
    source = calculation.frames[0].xyz
    return base.EngineJobSpec(
        CommandSpec(Engine.CREST, arguments(calculation)),
        source,
        QUICK_PROTOCOL if calculation.crest_quick else xtb.PROTOCOL,
        (base.InputArtifact(base.SOURCE_FILE, source),),
        tuple(
            EnvironmentVariable(name, value)
            for name, value in command_builder(calculation).get_environment().items()
        ),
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
