"""Bounded density-fitted PBE pilot, driven by run_dft.sh."""

import sys
from pathlib import Path

from pyscf import dft, gto, lib

FUNCTIONAL = "PBE"
BASIS = "3-21G"
THREADS = 4
MEMORY_MB = 2200
XYZ_HEADER_LINES = 2


def single_point(path: Path, charge: int) -> None:
    lib.num_threads(THREADS)
    coordinates = "\n".join(path.read_text().splitlines()[XYZ_HEADER_LINES:])
    molecule = gto.M(
        atom=coordinates, charge=charge, spin=0, basis=BASIS, max_memory=MEMORY_MB
    )
    calculation = dft.RKS(molecule).density_fit()
    calculation.xc = FUNCTIONAL
    energy = calculation.kernel()
    print(f"PFAS_PYSCF_RESULT {int(calculation.converged)} {energy:.15f}")
    if not calculation.converged:
        raise SystemExit(1)


def main() -> None:
    single_point(Path(sys.argv[1]), int(sys.argv[2]))


if __name__ == "__main__":
    main()
