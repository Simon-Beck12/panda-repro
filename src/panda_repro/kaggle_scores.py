"""Kaggle late submission scores of (a) and (b) next to the reference score. Reads the Kaggle submission list as csv."""

from __future__ import annotations

import io

import pandas as pd

REF = {"name": "비교 기준 (원본 제출 노트북 재현)", "public": 0.894, "private": 0.939}  # 3 decimals only
SUBS = {59197759: "(a) C1 + final_2 (원본 재현)", 59205211: "(b) C0 + final_2 (비교)"}


def parse_submissions(text: str) -> pd.DataFrame:
    """Rows of `kaggle competitions submissions -v` for SUBS, (a) first. Every one must be COMPLETE with both scores."""
    d = pd.read_csv(io.StringIO(text[text.index("ref,"):])).set_index("ref")
    missing = [r for r in SUBS if r not in d.index]
    if missing:
        raise ValueError(f"submissions not found: {missing}")
    d = d.loc[list(SUBS)]
    if not d.status.str.endswith("COMPLETE").all() or d[["publicScore", "privateScore"]].isna().any().any():
        raise ValueError("a submission is not scored")
    return pd.DataFrame({"ref": d.index, "name": list(SUBS.values()), "submitted_utc": d.date.values,
                         "status": d.status.str.split(".").str[-1].values, "public": d.publicScore.values,
                         "private": d.privateScore.values})


def score_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Reference, (a), (b) with the difference to the reference, then (a) - (b)."""
    t = pd.concat([pd.DataFrame([REF]), scores[["name", "public", "private"]]], ignore_index=True)
    for c in ("public", "private"):
        t[f"{c}_minus_ref"] = t[c] - REF[c]
    t.loc[0, ["public_minus_ref", "private_minus_ref"]] = float("nan")
    d = scores[["public", "private"]].iloc[0] - scores[["public", "private"]].iloc[1]
    t.loc[len(t)] = {"name": "(a) − (b)", "public": d.public, "private": d.private}
    return t
