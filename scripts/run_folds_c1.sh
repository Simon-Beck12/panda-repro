#!/usr/bin/env bash
# C1: retrain Model 1 (B0) folds with the B1 OOF noise-removal list (gap > 1.6), same scheme as run_folds.sh.
#
# Identical to run_folds.sh except: --remove-list outputs/model2/noise_removed_model1_thresh16.csv and
# --out-root outputs/model1_c1 (+ --wandb, metrics only). Settings (B0, tiles, folds, 20 epochs, fp32, seed 42, batch 3) are unchanged.
# The watchdog gets the training PID ($!) and stops on NaN loss or QWK < 0.70 from epoch 10.
#
# Usage (inside tmux): bash scripts/run_folds_c1.sh 0 1 2 3 4
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
SEED=42
EPOCHS=20
REMOVE=outputs/model2/noise_removed_model1_thresh16.csv
ROOT_OUT=outputs/model1_c1

for f in "$@"; do
  run=${ROOT_OUT}/fold${f}_seed${SEED}_ep${EPOCHS}
  if [ -e "$run" ]; then echo "$(date +%T) $run exists; refusing to overwrite"; exit 2; fi
  echo "$(date +%T) fold $f: start"
  $PY scripts/train.py --fold "$f" --seed "$SEED" --epochs "$EPOCHS" --remove-list "$REMOVE" --out-root "$ROOT_OUT" --wandb \
      > "data/logs/train_c1_fold${f}_seed${SEED}_ep${EPOCHS}.log" 2>&1 &
  pid=$!
  until [ -d "$run" ] || ! kill -0 "$pid" 2>/dev/null; do sleep 1; done
  $PY scripts/watch_train.py --run "$run" --pid "$pid" > "data/logs/watch_c1_fold${f}_seed${SEED}_ep${EPOCHS}.log" 2>&1 &
  wpid=$!
  echo "$(date +%T) fold $f: train pid $pid, watchdog pid $wpid"
  wait "$pid"; rc=$?
  wait "$wpid"
  last=$(tail -n 1 "$run/watch.log" 2>/dev/null)
  echo "$(date +%T) fold $f: train exit $rc | watchdog: $last"
  if [ "$rc" -ne 0 ] || [[ "$last" != *"final check: ok"* ]]; then
    echo "$(date +%T) STOPPED at fold $f; later folds not started"
    exit 1
  fi
done
echo "$(date +%T) ALL DONE: folds $*"
