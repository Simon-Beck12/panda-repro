#!/usr/bin/env bash
# Train final_2 + 48x48 segmentation auxiliary output (train_m2seg.py) folds one after another with the watchdog
# (same scheme and settings as run_folds_f2.sh: final_2 noise list removed, seeded augmentation, wandb group model2_seg).
#
# For each fold: start train_m2.py in the background, pass its PID ($!) to watch_train.py, wait.
# The python interpreter is called directly (not `uv run`) so that $! is the training process itself.
# Watchdog stops: NaN loss, QWK < 0.70 from epoch 10, GPU temperature >= 90 C (checked every 15 s).
# Stops before the next fold if train_m2.py exits non-zero, or the watchdog did not end with "final check: ok".
#
# Logs go through `grep --line-buffered` in a process substitution, so $! is still the python process.
#
# Usage (inside tmux): bash scripts/run_folds_seg.sh 0 1 2 3 4
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
SEED=1222
EPOCHS=30
TEMP_MAX=90
WORKERS=4
REMOVE=outputs/model2/noise_removed_final2_rad13_08_ka15_10.csv
ROOT_OUT=outputs/model2_seg

for f in "$@"; do
  run=${ROOT_OUT}/seg_fold${f}_seed${SEED}_ep${EPOCHS}
  if [ -e "$run" ]; then echo "$(date +%T) $run exists; refusing to overwrite"; exit 2; fi
  echo "$(date +%T) fold $f: start"
  $PY scripts/train_m2seg.py --fold "$f" --seed "$SEED" --epochs "$EPOCHS" --num-workers "$WORKERS" --remove-list "$REMOVE" \
      --out-root "$ROOT_OUT" --wandb --wandb-group model2_seg \
      > >(grep --line-buffered -v -i "userwarning\|original_init" > "data/logs/train_m2seg_fold${f}_ep${EPOCHS}.log") 2>&1 &
  pid=$!
  until [ -d "$run" ] || ! kill -0 "$pid" 2>/dev/null; do sleep 1; done
  $PY scripts/watch_train.py --run "$run" --pid "$pid" --interval 15 --gpu-temp-max "$TEMP_MAX" \
      > "data/logs/watch_m2seg_fold${f}_ep${EPOCHS}.log" 2>&1 &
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
