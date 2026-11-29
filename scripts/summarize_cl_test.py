"""Summarize the channels_last 1-epoch test (final_1 settings, fold 0, deterministic on).

Reads log.csv of: the earlier 1-epoch run, the default-layout rerun, and the channels_last run; writes
outputs/model2/cl_test_summary.csv (refuses to overwrite).
Usage: uv run python scripts/summarize_cl_test.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("기본 레이아웃, 기존 시험", "outputs/model2/final1_fold0_seed1222_ep1"),
        ("기본 레이아웃, 재실행", "data/cl_test/default/final1_fold0_seed1222_ep1"),
        ("channels_last", "data/cl_test/channels_last/final1_fold0_seed1222_ep1")]
COLS = ["epoch_s", "train_s", "val_s", "gpu_img_per_s", "data_wait_pct", "gpu_mem_max_mb", "train_loss", "val_loss",
        "qwk", "qwk_k", "qwk_r"]


def main():
    out = ROOT / "outputs" / "model2" / "cl_test_summary.csv"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    rows = [{"run": n, **pd.read_csv(ROOT / d / "log.csv").iloc[-1][COLS].to_dict()} for n, d in RUNS]
    t = pd.DataFrame(rows)
    base = t.epoch_s.iloc[:2].mean()
    t["speedup_vs_default_mean"] = (base / t.epoch_s).round(3)
    t.to_csv(out, index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
