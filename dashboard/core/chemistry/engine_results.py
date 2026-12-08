"""Apply engine-specific scientific acceptance to persisted execution outcomes."""

from pathlib import Path

from dashboard.core import execution, models
from dashboard.core.chemistry.engine_adapters import (
    censo,
    cp2k,
    crest,
    orca,
    output,
    pyscf,
    registry,
    xtb,
)
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult

HARTREE = output.HARTREE
REFINEMENT_REPORT = censo.REFINEMENT_REPORT
OPTIMIZED_FILES = {
    Engine.ORCA: orca.OPTIMIZED_FILE,
    Engine.CP2K: cp2k.OPTIMIZED_FILE,
    Engine.XTB: xtb.OPTIMIZED_FILE,
}
ENSEMBLE_FILES = {Engine.CREST: crest.ENSEMBLE_FILE, Engine.CENSO: censo.ENSEMBLE_FILE}
OUTPUT_FILES = (
    *orca.OUTPUT_FILES,
    *cp2k.OUTPUT_FILES,
    *xtb.OUTPUT_FILES,
    *crest.OUTPUT_FILES,
    *censo.OUTPUT_FILES,
)
finite_energy = output.finite_energy
source_geometry = output.source_geometry
read_coordinates = output.read_coordinates
MARKERS = {
    Engine.ORCA: orca.MARKERS,
    Engine.CP2K: cp2k.MARKERS,
    Engine.XTB: xtb.MARKERS,
}


def scalar_output(
    engine: Engine, stdout: str, stderr: str
) -> tuple[float | None, bool, bool]:
    """Read scalar evidence for callers that only need energy and convergence."""
    if engine == Engine.PYSCF:
        return pyscf.scalar_evidence(stdout)
    return output.scalar_evidence(MARKERS[engine], stdout, stderr)


def ensemble_output(engine: Engine, directory: Path, stdout: str) -> ScientificResult:
    """Read the native result of a conformer search or refinement."""
    adapter = registry.ADAPTERS[engine]
    return adapter.parse(
        adapter.operations[0], output.CalculationArtifacts(directory, stdout, "")
    )


def molecular_output(
    engine: Engine, operation: Operation, directory: Path, stdout: str, stderr: str
) -> ScientificResult:
    """Delegate native output interpretation to the registered adapter."""
    return registry.ADAPTERS[engine].parse(
        operation, output.CalculationArtifacts(directory, stdout, stderr)
    )


def read(task: models.TaskRecord, directory: Path, status: str) -> ScientificResult:
    chemistry = task["chemistry"]
    engine = chemistry["engine"]
    try:
        stdout = (directory / execution.STDOUT_LOG_FILE).read_text(errors="replace")
        stderr = (directory / execution.STDERR_LOG_FILE).read_text(errors="replace")
        result = molecular_output(
            engine, chemistry["operation"], directory, stdout, stderr
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
    ) as error:
        result = ScientificResult(
            accepted=False,
            converged=None,
            energy=None,
            energy_units=HARTREE,
            coordinates=None,
            reason=f"Invalid or missing engine evidence: {error}",
        )
    if status != execution.TaskStatus.SUCCEEDED:
        result.update(accepted=False, reason=f"Process outcome was {status}")
    return result
