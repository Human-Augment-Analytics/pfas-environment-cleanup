#!/usr/bin/env bash
set -euo pipefail
geometry_dir=$(realpath "${1:?XYZ directory}")
output_dir=$(realpath -m "${2:?output directory}")
runtime_dir=${PF4_RUNTIME_DIR:-/tmp/pfas-ensemble-pilot/bin}
export PATH="$runtime_dir:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for leg in complex host guest; do
  charge=-1
  if [[ $leg == host ]]; then charge=0; fi
  run_dir="$output_dir/xtb/$leg"
  mkdir -p "$run_dir"
  (
    cd "$run_dir"
    cp "$geometry_dir/$leg.xyz" geometry.xyz
    sha256sum geometry.xyz > input.sha256
    /usr/bin/time -v -o usage.txt timeout -k 10s 600s \
      xtb geometry.xyz --sp --gfn 2 --parallel 1 --chrg "$charge" --uhf 0 > stdout.log 2> stderr.log
  ) || printf 'Failed xTB leg: %s\n' "$leg" >&2
done
run_dir="$output_dir/crest/guest"
mkdir -p "$run_dir"
(
  cd "$run_dir"
  cp "$geometry_dir/guest.xyz" geometry.xyz
  /usr/bin/time -v -o usage.txt timeout -k 10s 480s \
    crest geometry.xyz --gfn2 --gbsa water --chrg -1 --uhf 0 -T 1 > stdout.log 2> stderr.log
)
