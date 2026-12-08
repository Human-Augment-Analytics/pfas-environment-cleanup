"""Build isolated Quickstep calculations and declare their data files."""

import math
from pathlib import Path

from dashboard.core import execution
from dashboard.core.backends.specs import (
    CommandSpec,
    EnvironmentVariable,
    FileDependency,
)
from dashboard.core.chemistry import xyz
from dashboard.core.chemistry.engine_adapters import base, output
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult
from engines.core import command_builders

OPERATIONS = (Operation.SINGLE_POINT, Operation.OPTIMIZATION)
BASIS_FILE = "basis.dat"
POTENTIAL_FILE = "potential.dat"
ELEMENTS = {"H": 1, "C": 4, "N": 5, "O": 6, "F": 7}
BASIS = "DZVP-MOLOPT-SR-GTH"
PROJECT = "pilot"
MIN_CELL_ANGSTROM = 10
VACUUM_ANGSTROM = 4
MAX_CELL_ANGSTROM = 48
PROTOCOL = f"PBE/{BASIS}/GTH-PBE"
DEPENDENCIES = (
    FileDependency("basis", BASIS_FILE),
    FileDependency("potential", POTENTIAL_FILE),
)
VERSION_PROBE = CommandSpec(Engine.CP2K, ("--version",))


def input_text(calculation: base.Calculation, geometry: xyz.Geometry) -> str:
    """Keep the nested Quickstep deck together so section boundaries are auditable."""
    run_type = (
        "GEO_OPT" if calculation.operation == Operation.OPTIMIZATION else "ENERGY"
    )

    return f"""&GLOBAL
  PROJECT {PROJECT}
  RUN_TYPE {run_type}
&END GLOBAL
&FORCE_EVAL
  METHOD Quickstep
  &DFT
    BASIS_SET_FILE_NAME {BASIS_FILE}
    POTENTIAL_FILE_NAME {POTENTIAL_FILE}
    CHARGE {calculation.charge}
    MULTIPLICITY {calculation.multiplicity}
    UKS {str(calculation.multiplicity > 1).upper()}
    &SCF
      EPS_SCF 1.0E-7
    &END SCF
    &POISSON
      PERIODIC NONE
      PSOLVER WAVELET
    &END POISSON
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      ABC {cell(geometry)}
      PERIODIC NONE
    &END CELL
    &TOPOLOGY
      &CENTER_COORDINATES
      &END CENTER_COORDINATES
    &END TOPOLOGY
{coordinates(geometry)}
  &END SUBSYS
&END FORCE_EVAL
"""


def coordinates(geometry: xyz.Geometry) -> str:
    elements = sorted(set(geometry.elements))
    if not set(elements) <= ELEMENTS.keys():
        raise ValueError("CP2K pilot basis and potential support H, C, N, O and F")
    kinds = "\n".join(
        f"    &KIND {element}\n"
        f"      BASIS_SET {BASIS}\n"
        f"      POTENTIAL GTH-PBE-q{ELEMENTS[element]}\n"
        "    &END KIND"
        for element in elements
    )
    return f"    &COORD\n{geometry.coordinates}\n    &END COORD\n{kinds}"


def cell(geometry: xyz.Geometry) -> str:
    positions = [
        tuple(map(float, line.split()[1:]))
        for line in geometry.coordinates.splitlines()
    ]
    lengths = []
    for axis in zip(*positions, strict=True):
        extent = max(axis) - min(axis)
        if extent > MAX_CELL_ANGSTROM - 2 * VACUUM_ANGSTROM:
            raise ValueError("Geometry exceeds the CP2K pilot cell size")
        lengths.append(max(MIN_CELL_ANGSTROM, math.ceil(extent) + 2 * VACUUM_ANGSTROM))
    return " ".join(map(str, lengths))


def command_builder(
    calculation: base.Calculation,
) -> command_builders.CP2KCommandBuilder:
    """Construct from already archived native inputs; staging stays in the queue."""
    return command_builders.CP2KCommandBuilder(
        input_file=Path(execution.INPUT_FILE),
        basis_file=Path(BASIS_FILE),
        potential_file=Path(POTENTIAL_FILE),
        executable=Engine.CP2K,
        cpus=calculation.cpus,
    )


def arguments(calculation: base.Calculation) -> tuple[str, ...]:
    """Use the standalone scientific argv while retaining logical runtime resolution."""
    return tuple(command_builder(calculation).get_command()[1:])


def prepare(calculation: base.Calculation) -> base.EngineJobSpec:
    """Generate the nonperiodic deck while leaving data-file resolution to the runtime."""
    base.validate(calculation, Engine.CP2K, OPERATIONS, single_cpu=True)
    frame = calculation.frames[0]
    return base.EngineJobSpec(
        CommandSpec(Engine.CP2K, arguments(calculation)),
        input_text(calculation, frame),
        PROTOCOL,
        (base.InputArtifact(base.SOURCE_FILE, frame.xyz),),
        tuple(
            EnvironmentVariable(name, value)
            for name, value in command_builder(calculation).get_environment().items()
        ),
        DEPENDENCIES,
    )


OPTIMIZED_FILE = f"{PROJECT}-pos-1.xyz"
OUTPUT_FILES = (OPTIMIZED_FILE,)
MARKERS = output.OutputMarkers(
    rf"^\s*ENERGY\|[^\n]*:\s+{output.NUMBER}[ \t]*$",
    "PROGRAM ENDED AT",
    "SCF run converged",
    "GEOMETRY OPTIMIZATION COMPLETED",
    "SCF run NOT converged",
)


def parse(
    operation: Operation, artifacts: output.CalculationArtifacts
) -> ScientificResult:
    """Read native evidence and check the coordinates required by the operation."""
    evidence = output.scalar_evidence(MARKERS, artifacts.stdout, artifacts.stderr)
    return output.scalar_result(
        operation, artifacts, evidence, OPTIMIZED_FILE, MARKERS.optimization
    )
