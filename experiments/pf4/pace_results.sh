#!/usr/bin/env bash
set -euo pipefail
readonly guest=7472039 host=7472253 complex=7472254
sacct -j "$guest,$host,$complex" -P \
  --format=JobID,JobName,State,ExitCode,ElapsedRaw,AllocCPUS,TotalCPU,MaxRSS
for run in "guest-$guest" "host-$host" "complex-$complex"; do
  printf '\n=== %s ===\n' "$run"
  if [[ -r "$run/pf4.inp" ]]; then cat "$run/pf4.inp"; fi
  if [[ -r "$run/geometry.xyz" ]]; then sha256sum "$run/geometry.xyz"; fi
  if [[ -r "$run/pf4.out" ]]; then
    grep -E 'SCF CONVERGED AFTER|FINAL SINGLE POINT ENERGY|ORCA TERMINATED NORMALLY' "$run/pf4.out" || true
  fi
  if [[ -r "$run/usage.txt" ]]; then
    grep -E 'User time|System time|Elapsed|Maximum resident|Exit status' "$run/usage.txt" || true
  fi
done
