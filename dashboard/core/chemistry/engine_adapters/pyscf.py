"""Archive the pinned PySCF entry point alongside the reviewed XYZ."""

import re
from pathlib import Path

from dashboard.core import execution
from dashboard.core.backends.specs import CommandSpec, EnvironmentVariable
from dashboard.core.chemistry import pyscf_kernel
from dashboard.core.chemistry.engine_adapters import base, output
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult
from engines.core import command_builders

OPERATIONS = (Operation.SINGLE_POINT,)
PROTOCOL = f"{pyscf_kernel.FUNCTIONAL}/{pyscf_kernel.BASIS}"
REQUIRED_VERSION = pyscf_kernel.VERSION
DRIVER_FILE = "pyscf_calculation.py"
PYTHON = "python"
VERSION_PROBE = CommandSpec(
    PYTHON, ("-I", "-c", "import pyscf; print(pyscf.__version__)")
)


def command_builder(
    calculation: base.Calculation,
) -> command_builders.PySCFCommandBuilder:
    """Construct from already archived native inputs; staging stays in the queue."""
    return command_builders.PySCFCommandBuilder(
        driver=Path(DRIVER_FILE), inputs=(), cpus=calculation.cpus
    )


def arguments(calculation: base.Calculation) -> tuple[str, ...]:
    """Use the standalone scientific argv while retaining logical runtime resolution."""
    return tuple(command_builder(calculation).get_command()[1:])


def driver(calculation: base.Calculation) -> str:
    """Freeze the shared kernel and its reviewed settings into one runnable file."""
    cycles = calculation.max_cycles
    if cycles is None:
        cycles = pyscf_kernel.DEFAULT_MAX_CYCLES
    if type(cycles) is not int or cycles < 0:
        raise ValueError("PySCF requires nonnegative integer SCF cycles")
    source = Path(pyscf_kernel.__file__).read_text()
    # The XYZ has already been validated and its hash is checked before launch.
    return (
        source
        + f"""

if __name__ == "__main__":
    from pathlib import Path

    xyz_lines = Path({execution.INPUT_FILE!r}).read_text().splitlines()
    calculate(
        coordinates="\\n".join(xyz_lines[2:]),
        charge={calculation.charge!r}, multiplicity={calculation.multiplicity!r},
        threads={calculation.cpus!r}, max_cycles={cycles!r},
    )
"""
    )


def prepare(calculation: base.Calculation) -> base.EngineJobSpec:
    """Capture the exact geometry, kernel implementation and fixed settings."""
    base.validate(calculation, Engine.PYSCF, OPERATIONS)
    return base.EngineJobSpec(
        CommandSpec(PYTHON, arguments(calculation)),
        calculation.frames[0].xyz,
        PROTOCOL,
        (base.InputArtifact(DRIVER_FILE, driver(calculation)),),
        tuple(
            EnvironmentVariable(name, value)
            for name, value in command_builder(calculation).get_environment().items()
        ),
    )


OUTPUT_FILES: tuple[str, ...] = ()


def scalar_evidence(stdout: str) -> tuple[float | None, bool, bool]:
    """Read the result line emitted by the archived driver after the SCF call."""
    matches = re.findall(
        rf"^{pyscf_kernel.RESULT_PREFIX} ([01]) {output.NUMBER}$",
        output.clean_stdout(stdout),
        re.MULTILINE,
    )
    if not matches:
        return None, False, False
    converged, energy = matches[-1]
    return output.finite_energy(energy), converged == "1", True


def parse(
    operation: Operation, artifacts: output.CalculationArtifacts
) -> ScientificResult:
    """Check that the archived driver recorded converged, finite energy."""
    return output.scalar_result(operation, artifacts, scalar_evidence(artifacts.stdout))
