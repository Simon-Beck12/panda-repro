"""Kaggle scores of the submissions (a) and (b) -> outputs/kaggle_submit/{scores,score_table}.csv (refuse to overwrite).
Usage: uv run python scripts/kaggle_scores.py"""

import subprocess
from pathlib import Path

from panda_repro.kaggle_scores import parse_submissions, score_table

OUT = Path(__file__).resolve().parents[1] / "outputs" / "kaggle_submit"


def main():
    paths = {n: OUT / f"{n}.csv" for n in ("scores", "score_table")}
    for p in paths.values():
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    text = subprocess.run(["kaggle", "competitions", "submissions", "prostate-cancer-grade-assessment", "-v"],
                          capture_output=True, text=True, check=True).stdout
    s = parse_submissions(text)
    t = score_table(s)
    s.to_csv(paths["scores"], index=False)
    t.round(5).to_csv(paths["score_table"], index=False)
    print(s.to_string(index=False))
    print(t.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
