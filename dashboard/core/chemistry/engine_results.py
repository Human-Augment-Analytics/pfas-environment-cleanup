"""Read molecular engine evidence without conflating it with process status."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from dashboard.core import execution, models
from dashboard.core.chemistry import engines, pyscf_point, xyz
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult

HARTREE = "hartree"
DASHBOARD_LOG_PREFIX = r"^\[\d{4}-\d{2}-\d{2}T[^\]\n]+\] "
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?)"
REFINEMENT_REPORT = "3_REFINEMENT.json"
OPTIMIZED_FILES = {
    Engine.ORCA: "input.xyz",
    Engine.CP2K: f"{engines.CP2K.PROJECT}-pos-1.xyz",
    Engine.XTB: "xtbopt.xyz",
}
ENSEMBLE_FILES = {
    Engine.CREST: "crest_conformers.xyz",
    Engine.CENSO: "3_REFINEMENT.xyz",
}
OUTPUT_FILES = (
    *OPTIMIZED_FILES.values(),
    *ENSEMBLE_FILES.values(),
    "crest_best.xyz",
    REFINEMENT_REPORT,
)


@dataclass(frozen=True)
class OutputMarkers:
    energy: str
    termination: str
    convergence: str
    optimization: str
    failure: str


MARKERS = {
    Engine.ORCA: OutputMarkers(
        rf"FINAL SINGLE POINT ENERGY\s+{NUMBER}",
        "ORCA TERMINATED NORMALLY",
        "SCF CONVERGED AFTER",
        "THE OPTIMIZATION HAS CONVERGED",
        "SCF NOT CONVERGED",
    ),
    Engine.CP2K: OutputMarkers(
        rf"^\s*ENERGY\|[^\n]*:\s+{NUMBER}[ \t]*$",
        "PROGRAM ENDED AT",
        "SCF run converged",
        "GEOMETRY OPTIMIZATION COMPLETED",
        "SCF run NOT converged",
    ),
    Engine.XTB: OutputMarkers(
        rf"\| TOTAL ENERGY\s+{NUMBER}\s+Eh",
        "normal termination of xtb",
        "convergence criteria satisfied",
        "GEOMETRY OPTIMIZATION CONVERGED",
        "SCC is NOT converged",
    ),
}


def finite_energy(value: object) -> float | None:
    if isinstance(value, str):
        value = float(re.sub("[dD]", "e", value))
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        return float(value)
    return None


def source_geometry(directory: Path) -> Path:
    source = directory / engines.SOURCE_FILE
    return source if source.is_file() else directory / execution.INPUT_FILE


def read_coordinates(path: Path, source: Path) -> list[xyz.Geometry]:
    frames = xyz.ensemble(path.read_text())
    if frames[0].elements != xyz.ensemble(source.read_text())[0].elements:
        raise ValueError("Output atom order differs from the submitted geometry")
    return frames


def scalar_output(
    engine: Engine, stdout: str, stderr: str
) -> tuple[float | None, bool, bool]:
    # Native dashboard logs timestamp each line. Direct Slurm logs are raw.
    stdout = re.sub(DASHBOARD_LOG_PREFIX, "", stdout, flags=re.MULTILINE)
    if engine == Engine.PYSCF:
        matches = re.findall(
            rf"^{pyscf_point.RESULT_PREFIX} ([01]) {NUMBER}$", stdout, re.MULTILINE
        )
        if not matches:
            return None, False, False
        converged, energy = matches[-1]
        return finite_energy(energy), converged == "1", True
    markers = MARKERS[engine]
    energies = re.findall(markers.energy, stdout, re.MULTILINE)
    converged = markers.convergence in stdout and markers.failure not in stdout + stderr
    return (
        finite_energy(energies[-1]) if energies else None,
        converged,
        markers.termination in stdout + stderr,
    )


def refinement_energy(directory: Path, conformer_count: int) -> float | None:
    report = json.loads((directory / REFINEMENT_REPORT).read_text())
    conformers = report["data"]
    if len(conformers) != conformer_count:
        return None
    energies = [finite_energy(item["gtot"]) for item in conformers.values()]
    if not energies or None in energies:
        return None
    return min(value for value in energies if value is not None)


def ensemble_output(engine: Engine, directory: Path, stdout: str) -> ScientificResult:
    source = source_geometry(directory)
    name = ENSEMBLE_FILES[engine]
    frames = read_coordinates(directory / name, source)
    if engine == Engine.CREST:
        energies = [finite_energy(frame.comment.split()[0]) for frame in frames]
        completed = "CREST terminated normally." in stdout and None not in energies
        energy = (
            min(value for value in energies if value is not None) if completed else None
        )
    else:
        energy = refinement_energy(directory, len(frames))
        completed = energy is not None
    return ScientificResult(
        accepted=completed,
        converged=None,
        energy=energy,
        energy_units=HARTREE,
        coordinates=name,
        reason="" if completed else "Ensemble completion could not be confirmed",
    )


def molecular_output(
    engine: Engine, operation: Operation, directory: Path, stdout: str, stderr: str
) -> ScientificResult:
    energy, converged, completed = scalar_output(engine, stdout, stderr)
    source = source_geometry(directory)
    coordinates = source
    if operation == Operation.OPTIMIZATION:
        coordinates = directory / OPTIMIZED_FILES[engine]
    optimization_converged = (
        MARKERS[engine].optimization in stdout
        if operation == Operation.OPTIMIZATION
        else None
    )
    accepted = completed and converged and energy is not None and coordinates.is_file()
    accepted = accepted and optimization_converged is not False
    if accepted:
        try:
            read_coordinates(coordinates, source)
        except (OSError, ValueError):
            accepted = False
    result = ScientificResult(
        accepted=accepted,
        converged=converged,
        energy=energy,
        energy_units=HARTREE,
        coordinates=coordinates.name if coordinates.is_file() else None,
        reason=""
        if accepted
        else "Finite energy, convergence, termination and coordinates are required",
    )
    if optimization_converged is not None:
        result["geometry_converged"] = optimization_converged
    return result


def read(task: models.TaskRecord, directory: Path, status: str) -> ScientificResult:
    chemistry = task["chemistry"]
    engine = chemistry["engine"]
    try:
        stdout = (directory / execution.STDOUT_LOG_FILE).read_text(errors="replace")
        stderr = (directory / execution.STDERR_LOG_FILE).read_text(errors="replace")
        if engine in (Engine.CREST, Engine.CENSO):
            result = ensemble_output(engine, directory, stdout)
        else:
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
