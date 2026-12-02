#!/usr/bin/env bash
set -euo pipefail
engine=${1:?pyscf, pyscf_df, or cp2k}
geometry_dir=$(realpath "${2:?XYZ directory}")
output_dir=$(realpath -m "${3:?output directory}")
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for leg in guest host complex; do
  charge=-1
  if [[ $leg == host ]]; then charge=0; fi
  run_dir="$output_dir/$engine/$leg"
  mkdir -p "$run_dir"
  (
    cd "$run_dir"
    cp "$geometry_dir/$leg.xyz" geometry.xyz
    sha256sum geometry.xyz > input.sha256
    case "$engine" in
      pyscf)
        python_bin=${PF4_PYSCF_PYTHON:-/tmp/pfas-pyscf-pilot/bin/python}
        command=("$python_bin" -m dashboard.app.pyscf_point geometry.xyz --charge "$charge" --multiplicity 1 --threads 1)
        ;;
      pyscf_df)
        python_bin=${PF4_PYSCF_PYTHON:-/tmp/pfas-pyscf-pilot/bin/python}
        command=("$python_bin" "$repo/experiments/pf4/pyscf_df.py" geometry.xyz "$charge")
        ;;
      cp2k)
        cp2k_root=${PF4_CP2K_ROOT:-/tmp/pfas-cp2k-pilot}
        bash "$repo/experiments/pf4/cp2k_input.sh" "$repo" "$charge" "$cp2k_root"
        command=("$cp2k_root/bin/cp2k.ssmp" -i input.in)
        ;;
      *) exit 2 ;;
    esac
    printf '%q ' "${command[@]}" > command.txt
    /usr/bin/time -v -o usage.txt timeout -k 10s "${PF4_DFT_TIMEOUT:-240}s" "${command[@]}" > stdout.log 2> stderr.log
  ) || printf 'Failed %s leg: %s\n' "$engine" "$leg" >&2
done
