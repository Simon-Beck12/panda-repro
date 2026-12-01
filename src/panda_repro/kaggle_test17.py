"""Compare the Kaggle 17-slide test run (T4) with the local run (RTX 5090) and project the run time."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import kaggle_infer as k

SETS = {"c1": "(a) C1 + final_2", "c0": "(b) C0 + final_2"}


def load(d: Path) -> dict:
    d = Path(d)
    out = {"timing": json.loads((d / "kaggle_v1" / "timing.json").read_text())}
    for m in SETS:
        out[m] = {"local": k.read_csv([d / f"local_raw_{m}.csv"]), "kaggle": k.read_csv([d / "kaggle_v1" / f"raw_{m}.csv"])}
        for src in ("local", "kaggle"):
            out[m][f"{src}_final"] = k.combine(out[m][src], m)
        if out[m]["local"]["image_id"] != out[m]["kaggle"]["image_id"]:
            raise ValueError("slides differ")
    return out


def value_table(r: dict) -> pd.DataFrame:
    rows = []
    for m, name in SETS.items():
        a, b = pd.DataFrame(r[m]["local"]).set_index("image_id"), pd.DataFrame(r[m]["kaggle"]).set_index("image_id")
        d = (a - b).abs()
        fa, fb = r[m]["local_final"], r[m]["kaggle_final"]
        rows.append({"submission": name, "n": len(d),
                     "max_diff_model1": d[[c for c in d if c.startswith(m)]].max().max(),
                     "max_diff_final2": d[[c for c in d if c.startswith("f2")]].max().max(),
                     "max_diff_combined": float(np.abs(fa["value"] - fb["value"]).max()),
                     "n_grade_diff": int((fa["isup_grade"] != fb["isup_grade"]).sum()),
                     "min_dist_to_rounding": float(np.abs((fb["value"] % 1) - 0.5).min())})
    return pd.DataFrame(rows)


def time_table(r: dict, n_slides: int = 1000, limit_h: float = 6.0) -> pd.DataFrame:
    """rate = the s/slide printed by the run (17 slides, includes the first batch); fixed = total - rate * n."""
    rows = []
    for m, name in SETS.items():
        t, n = r["timing"][m], r["timing"]["n"]
        rate = float(t["stdout"].split("s/slide")[0].split(",")[-1])
        fixed = t["seconds"] - rate * n
        rows.append({"submission": name, "total_s_17": t["seconds"], "s_per_slide": rate, "fixed_s": fixed,
                     f"h_{n_slides}": (fixed + rate * n_slides) / 3600, f"h_{n_slides}_upper": t["seconds"] / n * n_slides / 3600,
                     "slides_in_limit": int((limit_h * 3600 - fixed) / rate)})
    return pd.DataFrame(rows)


def slide_diff(r: dict, m: str) -> pd.DataFrame:
    a, b = r[m]["local_final"], r[m]["kaggle_final"]
    return pd.DataFrame({"image_id": a["image_id"], "local": a["value"], "kaggle": b["value"],
                         "grade_local": a["isup_grade"], "grade_kaggle": b["isup_grade"]})


def parse_run_log(path) -> dict:
    """Facts printed by a kaggle/submit_* notebook run (stdout of the kernel log)."""
    import re
    txt = "".join(e.get("data", "") for e in json.loads(Path(path).read_text()) if e.get("stream_name") == "stdout")
    m = re.search(r"exit (\d+) ([\d.]+)s\n(\d+)/\d+ slides, \d+s, ([\d.]+) s/slide", txt)
    return {"exit": int(m[1]), "infer_s": float(m[2]), "slides": int(m[3]), "s_per_slide": float(m[4]),
            "is_test": "is_test True" in txt, "submission_ok": "submission.csv ok" in txt}


def submission_table(root: Path) -> pd.DataFrame:
    rows = []
    for k, m in (("a", "c1"), ("b", "c0")):
        d = root / "outputs" / "kaggle_submit" / f"{k}_v1"
        r = parse_run_log(next(d.glob("*.log")))
        ref = root / "outputs" / "kaggle_test17" / "kaggle_v1"
        sub = pd.read_csv(d / "submission.csv")
        fixed = r["infer_s"] - r["s_per_slide"] * r["slides"]
        rows.append({"submission": SETS[m], **r, "rows": len(sub),
                     "raw_same_as_test17": (d / "raw.csv").read_text() == (ref / f"raw_{m}.csv").read_text(),
                     "grades_same_as_test17": sub.equals(pd.read_csv(ref / f"check_{m}.csv")),
                     "h_1000": (fixed + r["s_per_slide"] * 1000) / 3600,
                     "h_1000_upper": r["infer_s"] / r["slides"] * 1000 / 3600})
    return pd.DataFrame(rows)
