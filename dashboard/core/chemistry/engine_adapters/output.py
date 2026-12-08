"""Common native output validation shared by molecular adapters."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from dashboard.core import execution
from dashboard.core.chemistry import xyz
from dashboard.core.chemistry.engine_adapters import base
from dashboard.core.chemistry.engine_models import Operation, ScientificResult

HARTREE = "hartree"
DASHBOARD_LOG_PREFIX = r"^\[\d{4}-\d{2}-\d{2}T[^\]\n]+\] "
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?)"


@dataclass(frozen=True)
class OutputMarkers:
    """Native evidence required for accepting a scalar calculation."""

    energy: str
    termination: str
    convergence: str
    optimization: str
    failure: str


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
    source = directory / base.SOURCE_FILE
    return source if source.is_file() else directory / execution.INPUT_FILE


def read_coordinates(path: Path, source: Path) -> list[xyz.Geometry]:
    frames = xyz.ensemble(path.read_text())
    if frames[0].elements != xyz.ensemble(source.read_text())[0].elements:
        raise ValueError("Output atom order differs from the submitted geometry")
    return frames


def scalar_evidence(
    markers: OutputMarkers, stdout: str, stderr: str
) -> tuple[float | None, bool, bool]:
    """Extract finite energy, electronic convergence and native termination."""
    stdout = clean_stdout(stdout)
    energies = re.findall(markers.energy, stdout, re.MULTILINE)
    converged = markers.convergence in stdout and markers.failure not in stdout + stderr
    return (
        finite_energy(energies[-1]) if energies else None,
        converged,
        markers.termination in stdout + stderr,
    )


def clean_stdout(stdout: str) -> str:
    """Strip local monitor timestamps while preserving raw Slurm output."""
    return re.sub(DASHBOARD_LOG_PREFIX, "", stdout, flags=re.MULTILINE)


@dataclass(frozen=True)
class CalculationArtifacts:
    """Native output streams and the directory containing calculation files."""

    directory: Path
    stdout: str
    stderr: str


def scalar_result(
    operation: Operation,
    artifacts: CalculationArtifacts,
    evidence: tuple[float | None, bool, bool],
    optimized_file: str = "",
    optimization_marker: str = "",
) -> ScientificResult:
    """Check complete scalar evidence and validate coordinates independently."""
    directory = artifacts.directory
    energy, converged, completed = evidence
    source = source_geometry(directory)
    coordinates = source
    if operation == Operation.OPTIMIZATION:
        coordinates = directory / optimized_file
    optimization_converged = (
        optimization_marker in artifacts.stdout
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


def ensemble_result(name: str, energy: float | None) -> ScientificResult:
    """Project ensemble completion into the shared scientific result."""
    return ScientificResult(
        accepted=energy is not None,
        converged=None,
        energy=energy,
        energy_units=HARTREE,
        coordinates=name,
        reason=""
        if energy is not None
        else "Ensemble completion could not be confirmed",
    )
