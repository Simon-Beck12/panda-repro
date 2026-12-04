#!/usr/bin/env bash
# Tile dropout: experiment A (random) then experiment B (cancer_free). For each: train folds 0-4 (run_folds_drop.sh),
# then fp32 OOF (2 modes x TTA 12, scripts/oof_m2.py, unchanged) only if every fold ended normally.
# B starts only if A ended normally. Prints "PIPELINE EXIT <code>" at the end.
# Usage (inside tmux): bash scripts/run_drop_all.sh
set -u -o pipefail
cd "$(dirname "$0")/.."
rc=0
for kind in random cancer_free; do
  bash scripts/run_folds_drop.sh "$kind" 0 1 2 3 4
  rc=$?
  [ "$rc" -ne 0 ] && break
  echo "$(date +%T) ${kind} OOF: start"
  .venv/bin/python scripts/oof_m2.py --run-fmt "outputs/model2_drop/drop_${kind}_fold{f}_seed1222_ep30" \
      --out "outputs/model2_drop/drop_${kind}_oof.csv" 2>&1 | grep --line-buffered -v -i "userwarning\|original_init"
  rc=$?
  [ "$rc" -ne 0 ] && break
done
echo "$(date +%T) PIPELINE EXIT $rc"
