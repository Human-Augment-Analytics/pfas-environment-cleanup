#!/usr/bin/env bash
# Run inside an allocation with ORCA, xTB, and CENSO on PATH.
set -euo pipefail
ensemble=$(realpath "${1:?completed CREST conformer ensemble}")
run_dir=$(realpath -m "${2:?new output directory}")
orca=$(command -v orca) || { printf "ORCA is required on PATH.\n" >&2; exit 127; }
xtb=$(command -v xtb) || { printf "xTB is required on PATH.\n" >&2; exit 127; }
censo=$(command -v censo) || { printf "CENSO is required on PATH.\n" >&2; exit 127; }
mkdir "$run_dir"
cd "$run_dir"
cp "$ensemble" crest_conformers.xyz
sha256sum crest_conformers.xyz > input.sha256
cat > pilot.ini <<EOF
[paths]
orca = $orca
xtb = $xtb

[general]
evaluate_rrho = False
gas_phase = True

[screening]
prog = orca
func = r2scan-3c
basis = def2-mtzvpp
sm = smd
EOF
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/time -v -o usage.txt timeout -k 10s 600s "$censo" \
  --screening --gas-phase --input crest_conformers.xyz --nconf 2 \
  --charge -1 --unpaired 0 --maxcores 1 --omp-min 1 --inprc pilot.ini \
  > stdout.log 2> stderr.log
