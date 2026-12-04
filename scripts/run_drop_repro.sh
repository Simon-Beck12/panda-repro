#!/usr/bin/env bash
# Repeat check of the tile dropout runs: for each kind, fold 0, 1 epoch, seed 1222, twice (tags tissue_a, tissue_b), then
# scripts/compare_runs.py -> outputs/model2_drop/drop_{kind}_tissue_repro_check_fold0_ep1.json.
# (The first check, tags a / b, used all 64 tiles as candidates; it is kept as it was.) Stops at the first error.
# Usage: bash scripts/run_drop_repro.sh
set -eu -o pipefail
cd "$(dirname "$0")/.."
for kind in random cancer_free; do
  for tag in tissue_a tissue_b; do
    .venv/bin/python scripts/train_m2drop.py --drop "$kind" --fold 0 --epochs 1 --tag "$tag" 2>&1 \
        | grep --line-buffered -v -i "userwarning\|original_init" > "data/logs/train_m2drop_${kind}_fold0_ep1_${tag}.log"
  done
  .venv/bin/python scripts/compare_runs.py --a "outputs/model2_drop/drop_${kind}_fold0_seed1222_ep1_tissue_a" \
      --b "outputs/model2_drop/drop_${kind}_fold0_seed1222_ep1_tissue_b" --out "outputs/model2_drop/drop_${kind}_tissue_repro_check_fold0_ep1.json"
done
echo "REPRO DONE"
