"""Upload finished runs' log.csv (one wandb run per fold) to the wandb project, after training.

Each run: config = the run's config.json (+ uploaded_from, uploaded_after_training), one wandb.log per epoch row
(step = epoch). Runs whose name already exists in the project are skipped, so re-running does not duplicate.
Only metrics and settings are sent; weights and images are not.

Usage: uv run python scripts/wandb_upload_logs.py
"""

import json
from pathlib import Path

import pandas as pd
import wandb

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "panda-repro"
SETS = [  # (group, run-name prefix, run directories)
    ("model1_c0", "model1", [ROOT / "outputs" / "model1" / f"fold{f}_seed42_ep20" for f in range(5)]),
    ("model2_final1", "model2", [ROOT / "outputs" / "model2" / f"final1_fold{f}_seed1222_ep30" for f in range(5)]),
]


def main():
    api = wandb.Api(timeout=30)
    existing = {r.name for r in api.runs(f"{api.default_entity}/{PROJECT}")}
    wb_dir = ROOT / "data" / "wandb"
    wb_dir.mkdir(parents=True, exist_ok=True)
    for group, prefix, dirs in SETS:
        for d in dirs:
            name = f"{prefix}/{d.name}"
            if name in existing:
                print(f"skip (exists): {name}")
                continue
            cfg = json.loads((d / "config.json").read_text())
            cfg |= {"uploaded_from": str(d.relative_to(ROOT)), "uploaded_after_training": True}
            log = pd.read_csv(d / "log.csv")
            run = wandb.init(project=PROJECT, dir=str(wb_dir), name=name, group=group, job_type="upload",
                             config=cfg, reinit="finish_previous")
            for row in log.to_dict("records"):
                run.log(row, step=int(row["epoch"]))
            run.finish()
            print(f"uploaded: {name} ({len(log)} epochs)")


if __name__ == "__main__":
    main()
