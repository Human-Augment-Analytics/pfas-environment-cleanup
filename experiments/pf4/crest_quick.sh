#!/usr/bin/env bash
set -euo pipefail
geometry=$(realpath "${1:?guest XYZ}")
run_dir=$(realpath -m "${2:?new output directory}")
export PATH="${PF4_RUNTIME_DIR:-/tmp/pfas-ensemble-pilot/bin}:$PATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$run_dir"
cd "$run_dir"
cp "$geometry" geometry.xyz
sha256sum geometry.xyz > input.sha256
/usr/bin/time -v -o usage.txt timeout -k 10s 180s \
  crest geometry.xyz --gfn2 --gbsa water --chrg -1 --uhf 0 -T 4 -quick -mdlen 1.0 \
  > stdout.log 2> stderr.log
