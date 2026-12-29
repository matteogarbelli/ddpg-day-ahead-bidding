#!/usr/bin/env bash
# Train every configuration for seeds 0 to 4, JOBS runs at a time (default 4), then evaluate the runs.
# Usage: [JOBS=n] bash scripts/run_all.sh [config ...]    (default: configs/*.json)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ $# -gt 0 ] || set -- configs/*.json
args=()
runs=()
for config in "$@"; do
  name=$(basename "$config" .json)   # equals the "name" field, which names the run directory
  for seed in 0 1 2 3 4; do
    args+=("$config" "$seed")
    runs+=("runs/${name}_seed${seed}")
  done
done
printf '%s\0' "${args[@]}" | xargs -0 -n 2 -P "${JOBS:-4}" \
  sh -c 'python scripts/train.py --config "$1" --seed "$2" --eval-every 100 > /dev/null' sh
python scripts/evaluate.py "${runs[@]}"
