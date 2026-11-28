#!/usr/bin/env bash
# Train Model 1 folds one after another with the watchdog.
#
# For each fold: start train.py in the background, pass its PID ($!) to watch_train.py, wait.
# The python interpreter is called directly (not `uv run`) so that $! is the training process itself.
# Stops before the next fold if train.py exits non-zero, or the watchdog did not end with "final check: ok"
# (a STOP for NaN loss / QWK < 0.70 from epoch 10, or a failing final check).
#
# Usage (inside tmux): bash scripts/run_folds.sh 1 2 3 4
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
SEED=42
EPOCHS=20

for f in "$@"; do
  run=outputs/model1/fold${f}_seed${SEED}_ep${EPOCHS}
  if [ -e "$run" ]; then echo "$(date +%T) $run exists; refusing to overwrite"; exit 2; fi
  echo "$(date +%T) fold $f: start"
  $PY scripts/train.py --fold "$f" --seed "$SEED" --epochs "$EPOCHS" > "data/logs/train_fold${f}_seed${SEED}_ep${EPOCHS}.log" 2>&1 &
  pid=$!
  until [ -d "$run" ] || ! kill -0 "$pid" 2>/dev/null; do sleep 1; done
  $PY scripts/watch_train.py --run "$run" --pid "$pid" > "data/logs/watch_fold${f}_seed${SEED}_ep${EPOCHS}.log" 2>&1 &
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
