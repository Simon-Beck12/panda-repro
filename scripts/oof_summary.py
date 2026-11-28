"""Combine fold 0-4 Model 1 runs (20 epochs) into 5-fold OOF and QWK tables.

Outputs (refuse to overwrite): outputs/model1/oof_5fold.csv, qwk_overall.csv, qwk_per_fold.csv
Usage: uv run python scripts/oof_summary.py
"""

from pathlib import Path

from panda_repro.oof import fold_spread, load_oof, summary_tables

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "outputs" / "model1"
    files = {k: out / f"{k}.csv" for k in ("oof_5fold", "qwk_overall", "qwk_per_fold")}
    for p in files.values():
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    oof = load_oof(ROOT)
    overall, per_fold = summary_tables(oof)
    oof.to_csv(files["oof_5fold"], index=False)
    overall.to_csv(files["qwk_overall"], index=False)
    per_fold.to_csv(files["qwk_per_fold"], index=False)
    print(overall.round(4).to_string(index=False))
    print(per_fold.round(4).to_string(index=False))
    print(fold_spread(per_fold).round(4).to_string())


if __name__ == "__main__":
    main()
