#!/usr/bin/env bash
set -euo pipefail
repo=$1
charge=$2
runtime=$3
cp "$runtime/share/cp2k/data/BASIS_MOLOPT" basis.dat
cp "$runtime/share/cp2k/data/GTH_POTENTIALS" potential.dat
sha256sum basis.dat potential.dat >> input.sha256
"$repo/.venv/bin/python" - "$charge" <<'PY' > input.in
import sys
from pathlib import Path

from dashboard.core.chemistry import engines, xyz

geometry = xyz.ensemble(Path("geometry.xyz").read_text())[0]
request = {"operation": engines.Operation.SINGLE_POINT, "charge": int(sys.argv[1]), "multiplicity": 1}
deck = engines.cp2k_input(request, geometry)
# Use the same grid settings and box dimensions for all fragments.
deck = deck.replace(f"ABC {engines.cp2k_cell(geometry)}", "ABC 20 20 20")
deck = deck.replace("    &SCF", "    &MGRID\n      CUTOFF 400\n      REL_CUTOFF 60\n    &END MGRID\n    &SCF", 1)
print(deck, end="")
PY
