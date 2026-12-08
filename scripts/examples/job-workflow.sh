#!/bin/bash
# Run against an existing backend and a real, operator-supplied calculation request.
set -euo pipefail
request=${1:?Usage: bash scripts/examples/job-workflow.sh REQUEST.json REVIEW.json}
review=${2:?Supply a persistent review JSON path}
python -m dashboard jobs preview --request "$request" --save-review "$review"
printf '\nInspect the preview above and %s. Type submit to queue it: ' "$review" >&2
read -r answer
if [[ "$answer" != submit ]]; then exit 0; fi
python -m dashboard jobs submit --request "$review" --json > "$review.submission.json"
job_id=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$review.submission.json")
python -m dashboard jobs show "$job_id"
python -m dashboard jobs logs "$job_id"
python -m dashboard jobs results "$job_id" --json
printf '\nInspect again after completion: python -m dashboard jobs results %s --json\n' "$job_id"
