"""Watchdog for a running scripts/train.py: stop it on NaN loss or low validation QWK.

Rules (2026-11-28 instruction for fold 0, 20 epochs):
  - any NaN/inf in train.log iteration losses or in log.csv train_loss / val_loss -> stop
  - from epoch 10 on, validation QWK < 0.70 -> stop
Optional (2026-11-29, Model 2 final_1): --gpu-temp-max T stops when nvidia-smi GPU temperature >= T (C).
Defaults keep the Model 1 behaviour (no temperature check).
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

import subprocess

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QWK_MIN, QWK_FROM_EPOCH = 0.70, 10


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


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
    ap.add_argument("--gpu-temp-max", type=float, default=None, help="stop if GPU temperature >= this (C)")
    args = ap.parse_args()
    run = ROOT / args.run
    out = open(run / "watch.log", "a")

    def note(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        out.write(line + "\n"); out.flush()

    extra = f", or GPU temp >= {args.gpu_temp_max:g}C" if args.gpu_temp_max else ""
    note(f"watching pid {args.pid}: stop if non-finite loss, or qwk < {QWK_MIN} from epoch {QWK_FROM_EPOCH}{extra}")
    t_max = None
    while alive(args.pid):
        reason = check(run)
        if args.gpu_temp_max:
            t = gpu_temp()
            if t is not None:
                t_max = t if t_max is None else max(t_max, t)
                if t >= args.gpu_temp_max:
                    reason = f"GPU temperature {t:g}C >= {args.gpu_temp_max:g}C"
        if reason:
            note(f"STOP: {reason} -> SIGTERM {args.pid}")
            os.kill(args.pid, signal.SIGTERM)
            return
        time.sleep(args.interval)
    if t_max is not None:
        note(f"max GPU temperature seen: {t_max:g}C")
    note("train process ended; final check: " + (check(run) or "ok"))


if __name__ == "__main__":
    main()
