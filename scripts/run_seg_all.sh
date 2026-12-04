#!/usr/bin/env bash
# final_2 + segmentation auxiliary output: train folds 0-4 (run_folds_seg.sh), then fp32 OOF (2 modes x TTA 12,
# scripts/oof_m2seg.py) only if every fold ended normally. Prints "PIPELINE EXIT <code>" at the end.
# Usage (inside tmux): bash scripts/run_seg_all.sh
set -u -o pipefail
cd "$(dirname "$0")/.."
bash scripts/run_folds_seg.sh 0 1 2 3 4
rc=$?
if [ "$rc" -eq 0 ]; then
  echo "$(date +%T) OOF: start"
  .venv/bin/python scripts/oof_m2seg.py --run-fmt "outputs/model2_seg/seg_fold{f}_seed1222_ep30" \
      --out outputs/model2_seg/seg_oof.csv 2>&1 | grep --line-buffered -v -i "userwarning\|original_init"
  rc=$?
fi
echo "$(date +%T) PIPELINE EXIT $rc"
