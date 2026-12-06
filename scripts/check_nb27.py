"""Check the key numbers of notebook 27 against the result CSVs, docs/final_summary.md and the executed notebook.

Usage: uv run python scripts/check_nb27.py [--notebook notebooks/27_timeline_summary.ipynb]
Writes outputs/timeline_summary/check_nb27.csv. Exit 1 if any check fails.

Expected values are the ones recorded in the instructions and docs (rounded as recorded).
- csv: the value read by panda_repro.timeline_summary (the notebook's own code), rounded the same way
- doc: the recorded string appears in docs/final_summary.md (the segmentation run came after that document,
       so it is checked against docs/experiment_log.md instead)
- notebook: the recorded string appears in the executed notebook's outputs
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from panda_repro import timeline_summary as ts

ROOT = Path(__file__).resolve().parents[1]

# key in ts.key_numbers -> (recorded string, document that should contain it)
EXPECTED = {
    "C0": ("0.8925", "final_summary"),
    "C1": ("0.8933", "final_summary"),
    "final_1": ("0.9011", "final_summary"),
    "final_2": ("0.8968", "final_summary"),
    "(a)": ("0.9035", "final_summary"),
    "(b)": ("0.9062", "final_summary"),
    "Kaggle (a) public": ("0.89672", "final_summary"),
    "Kaggle (a) private": ("0.93131", "final_summary"),
    "Kaggle (b) public": ("0.89574", "final_summary"),
    "Kaggle (b) private": ("0.92581", "final_summary"),
    "분할 보조": ("0.8991", "experiment_log"),
}


def notebook_text(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            if "text" in o:
                out.append("".join(o["text"]))
            for k in ("text/plain", "text/markdown", "text/html"):
                if k in o.get("data", {}):
                    out.append("".join(o["data"][k]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", type=Path, default=None)
    args = ap.parse_args()
    d = ts.load(ROOT)
    docs = {"final_summary": (ROOT / "docs" / "final_summary.md").read_text(encoding="utf-8"),
            "experiment_log": (ROOT / "docs" / "experiment_log.md").read_text(encoding="utf-8")}
    nb = notebook_text(args.notebook) if args.notebook else None
    rows = []
    for key, (rec, doc) in EXPECTED.items():
        nd = len(rec.split(".")[1])
        val = d["key"][key]
        csv_str = f"{val:.{nd}f}"
        row = {"key": key, "recorded": rec, "csv_value": val, "csv_rounded": csv_str, "csv_ok": csv_str == rec,
               "doc": doc, "doc_ok": rec in docs[doc]}
        if nb is not None:
            row["notebook_ok"] = rec in nb
        rows.append(row)
    t = pd.DataFrame(rows)
    out = ROOT / "outputs" / "timeline_summary"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "check_nb27.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))
    ok_cols = [c for c in t.columns if c.endswith("_ok")]
    bad = t[~t[ok_cols].all(axis=1)]
    if len(bad):
        print(f"MISMATCH {len(bad)}: {list(bad.key)}")
        sys.exit(1)
    print(f"ALL MATCH ({len(t)} numbers, checks: {', '.join(ok_cols)})")


if __name__ == "__main__":
    main()
