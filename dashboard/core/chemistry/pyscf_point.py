"""Validate XYZ for the interactive PySCF command-line entry point."""

from pathlib import Path

from dashboard.core.chemistry import pyscf_kernel, xyz

BASIS = pyscf_kernel.BASIS
BASIS_SIZE_PREFIX = pyscf_kernel.BASIS_SIZE_PREFIX
DEFAULT_MAX_CYCLES = pyscf_kernel.DEFAULT_MAX_CYCLES
FUNCTIONAL = pyscf_kernel.FUNCTIONAL
RESULT_PREFIX = pyscf_kernel.RESULT_PREFIX
VERSION = pyscf_kernel.VERSION


def main(
    *, input_path: Path, charge: int, multiplicity: int, threads: int, max_cycles: int
) -> None:
    """Validate the molecular request before running the shared PySCF kernel."""
    geometries = xyz.ensemble(input_path.read_text())
    if len(geometries) != 1 or threads < 1 or max_cycles < 0:
        raise ValueError(
            "Expected one geometry, positive threads and nonnegative SCF cycles"
        )
    geometry = geometries[0]
    xyz.validate_spin(geometry, charge, multiplicity)

    pyscf_kernel.calculate(
        coordinates=geometry.coordinates,
        charge=charge,
        multiplicity=multiplicity,
        threads=threads,
        max_cycles=max_cycles,
    )
