"""One fixed-geometry calculation in the configured PySCF interpreter."""

import importlib
import math
from pathlib import Path

from dashboard.core.chemistry import xyz

VERSION = "2.15.1"
FUNCTIONAL = "pbe"
BASIS = "3-21g"
DEFAULT_MAX_CYCLES = 50
BASIS_SIZE_PREFIX = "PFAS_PYSCF_BASIS_SIZE"
RESULT_PREFIX = "PFAS_PYSCF_RESULT"


def main(
    *, input_path: Path, charge: int, multiplicity: int, threads: int, max_cycles: int
) -> None:
    geometries = xyz.ensemble(input_path.read_text())
    if len(geometries) != 1 or threads < 1 or max_cycles < 0:
        raise ValueError(
            "Expected one geometry, positive threads and nonnegative SCF cycles"
        )
    geometry = geometries[0]
    xyz.validate_spin(geometry, charge, multiplicity)

    # Keep the optional dependency and its thread pool out of the dashboard process.
    pyscf = importlib.import_module("pyscf")
    if pyscf.__version__ != VERSION:
        raise ValueError(f"Expected PySCF {VERSION}, got {pyscf.__version__}")
    pyscf.lib.num_threads(threads)
    spin = multiplicity - 1
    molecule = pyscf.gto.M(
        atom=geometry.coordinates,
        unit="Angstrom",
        charge=charge,
        spin=spin,
        basis=BASIS,
    )
    dft = importlib.import_module("pyscf.dft")
    calculation = dft.RKS(molecule) if spin == 0 else dft.UKS(molecule)
    calculation.xc = FUNCTIONAL
    calculation.max_cycle = max_cycles
    print(f"{BASIS_SIZE_PREFIX} {molecule.nao_nr()}", flush=True)
    energy = calculation.kernel()
    if not math.isfinite(energy):
        raise ValueError("PySCF returned a nonfinite energy")
    print(f"{RESULT_PREFIX} {int(calculation.converged)} {energy:.17g}", flush=True)
