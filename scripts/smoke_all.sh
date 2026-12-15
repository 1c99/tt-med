#!/usr/bin/env bash
# One cpu_fp32 smoke per model through the real CLI, one after another (host CPU, 4 torch threads).
#   bash scripts/smoke_all.sh [model ...]   # default: the five with a smoke check; logs and results under $SMOKE_DIR
set -u
cd "$(dirname "$0")/.."
D="${SMOKE_DIR:-docs/evidence/smoke}"
mkdir -p "$D"
export OMP_NUM_THREADS=4
export TOTALSEG_WEIGHTS_DIR="${TOTALSEG_WEIGHTS_DIR:-$HOME/.totalsegmentator/nnunet/results}"
models=("$@")
[ ${#models[@]} -eq 0 ] && models=(medsam totalseg rad-dino medgemma nnunet-resenc)
failed=0
for m in "${models[@]}"; do
  .venv/bin/python scripts/smoke.py --model "$m" --out-dir "$D" > "$D/$m.cpu_fp32.log" 2>&1
  rc=$?
  echo $rc > "$D/$m.cpu_fp32.exit"
  [ $rc -eq 0 ] || failed=$((failed + 1))
  tail -1 "$D/$m.cpu_fp32.log"
done
echo "smoke_all: ${#models[@]} run, $failed failed"
[ $failed -eq 0 ]
