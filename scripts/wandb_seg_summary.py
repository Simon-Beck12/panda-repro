"""Record the segmentation auxiliary OOF comparison (scripts/seg_summary.py outputs) as one wandb run in group model2_seg.

Run name model2_seg/oof_summary; skipped if a run with that name already exists. Sends only the QWK tables, the paired
differences and per-fold QWK (no weights, images or slide-level rows).
Usage: uv run python scripts/wandb_seg_summary.py
"""

from pathlib import Path

import pandas as pd
import wandb

ROOT = Path(__file__).resolve().parents[1]
PROJECT, GROUP, NAME = "panda-repro", "model2_seg", "model2_seg/oof_summary"


def main():
    api = wandb.Api(timeout=30)
    if NAME in {r.name for r in api.runs(f"{api.default_entity}/{PROJECT}")}:
        raise SystemExit(f"skip (exists): {NAME}")
    o = ROOT / "outputs" / "model2_seg"
    q, d, f = (pd.read_csv(o / n) for n in ("qwk_table.csv", "diff_table.csv", "qwk_per_fold.csv"))
    wb_dir = ROOT / "data" / "wandb"
    wb_dir.mkdir(parents=True, exist_ok=True)
    run = wandb.init(project=PROJECT, dir=str(wb_dir), name=NAME, group=GROUP, job_type="summary",
                     config={"source": "scripts/seg_summary.py", "oof": "outputs/model2_seg/seg_oof.csv",
                             "baseline": "outputs/model2_final2/final2_oof.csv", "bootstrap": "1000 paired slide resamples, seed 0"})
    for r in q[q.slides == "전체"].itertuples():
        pv = {"전체": "all", "karolinska": "ka", "radboud": "rad"}[r.provider]
        run.summary[f"oof_qwk/{r.key}/{pv}"] = r.qwk
    for r in d[d.slides == "전체"].itertuples():
        pv = {"전체": "all", "karolinska": "ka", "radboud": "rad"}[r.provider]
        run.summary[f"diff/{r.key}/{pv}"] = r.diff
        run.summary[f"diff/{r.key}/{pv}_ci_lo"] = r.ci_lo
        run.summary[f"diff/{r.key}/{pv}_ci_hi"] = r.ci_hi
    run.log({"qwk_table": wandb.Table(dataframe=q), "diff_table": wandb.Table(dataframe=d),
             "qwk_per_fold": wandb.Table(dataframe=f)})
    print(f"{run.name}: {run.url}")
    run.finish()


if __name__ == "__main__":
    main()
