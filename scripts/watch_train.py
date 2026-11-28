"""Watchdog for a running scripts/train.py: stop it on NaN loss or low validation QWK.

Rules (2026-11-28 instruction for fold 0, 20 epochs):
  - any NaN/inf in train.log iteration losses or in log.csv train_loss / val_loss -> stop
  - from epoch 10 on, validation QWK < 0.70 -> stop
Stopping = SIGTERM to the train process. Every check result is appended to <run>/watch.log.

Usage: uv run python scripts/watch_train.py --run outputs/model1/fold0_seed42_ep20 --pid <PID>
"""

import argparse
import math
import os
import re
import signal
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QWK_MIN, QWK_FROM_EPOCH = 0.70, 10


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def check(run: Path):
    """Return a stop reason or None."""
    log = run / "train.log"
    if log.exists():
        for m in re.finditer(r"loss (\S+)", log.read_text()):
            try:
                v = float(m.group(1))
            except ValueError:
                continue
            if not math.isfinite(v):
                return f"non-finite loss in train.log: {m.group(0)}"
    csv = run / "log.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        for c in ("train_loss", "val_loss"):
            if (~df[c].apply(lambda v: math.isfinite(float(v)))).any():
                return f"non-finite {c} in log.csv"
        late = df[df.epoch >= QWK_FROM_EPOCH]
        if len(late) and late.qwk.iloc[-1] < QWK_MIN:
            r = late.iloc[-1]
            return f"epoch {int(r.epoch)} qwk {r.qwk:.4f} < {QWK_MIN}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--interval", type=float, default=30)
    args = ap.parse_args()
    run = ROOT / args.run
    out = open(run / "watch.log", "a")

    def note(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        out.write(line + "\n"); out.flush()

    note(f"watching pid {args.pid}: stop if non-finite loss, or qwk < {QWK_MIN} from epoch {QWK_FROM_EPOCH}")
    while alive(args.pid):
        reason = check(run)
        if reason:
            note(f"STOP: {reason} -> SIGTERM {args.pid}")
            os.kill(args.pid, signal.SIGTERM)
            return
        time.sleep(args.interval)
    note("train process ended; final check: " + (check(run) or "ok"))


if __name__ == "__main__":
    main()
