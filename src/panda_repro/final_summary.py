"""Number tables of docs/final_summary.md, built from the result csv files, and a check that the document contains them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CV_NAMES = {"C0": "C0 (B0, 원래 라벨)", "C1": "C1 (B0, 440장 제거)", "F1": "final_1 (B1, 원래 라벨)", "F2": "final_2 (B1, 1,287장 제거)",
            "A": "**(a) C1 + final_2** (원본 재현)", "B": "(b) C0 + final_2 (비교)"}
SIGN = lambda v, n=4: f"{v:+.{n}f}".replace("-", "−")


def cv_rows(root: Path) -> pd.DataFrame:
    q = pd.read_csv(root / "outputs/ensemble/qwk_table.csv")
    f1 = pd.read_csv(root / "outputs/model2_final2/qwk_vs_final1.csv").query("slides == '전체'").set_index("provider").qwk_final1
    e = pd.read_csv(root / "outputs/model2_final2/error_table.csv").query("slides == '전체' and provider == '전체' and model == 'final_1'").iloc[0]
    rows = []
    for k, name in CV_NAMES.items():
        if k == "F1":
            rows.append({"key": k, "name": name, "all": f1["전체"], "lo": None, "hi": None, "ka": f1["karolinska"], "ra": f1["radboud"], "err2": e.n_err2 + e.n_err3plus})
            continue
        d = q[q.key == k].set_index("provider")
        a = d.loc["전체"]
        rows.append({"key": k, "name": name, "all": a.qwk, "lo": a.ci_lo, "hi": a.ci_hi, "ka": d.qwk["karolinska"], "ra": d.qwk["radboud"],
                     "err2": a.n_err2plus})
    return pd.DataFrame(rows)


def cv_markdown(root: Path) -> list[str]:
    out = ["| 구성 | 전체 QWK | 95% 구간 | karolinska | radboud | 2등급 이상 오차 |", "|---|---|---|---|---|---|"]
    for r in cv_rows(root).itertuples():
        ci = "계산 안 함" if pd.isna(r.lo) else f"[{r.lo:.4f}, {r.hi:.4f}]"
        out.append(f"| {r.name} | {r.all:.4f} | {ci} | {r.ka:.4f} | {r.ra:.4f} | {int(r.err2)}장 |")
    return out


def kaggle_markdown(root: Path) -> list[str]:
    t = pd.read_csv(root / "outputs/kaggle_submit/score_table.csv")
    out = ["| 구성 | public | 기준 대비 | private | 기준 대비 |", "|---|---|---|---|---|"]
    for i, r in t.iterrows():
        if i == 0:
            out.append(f"| {r['name']} | {r.public:.3f} | – | {r.private:.3f} | – |")
        elif r["name"].startswith("(a) −"):
            out.append(f"| {r['name']} | {SIGN(r.public, 5)} | – | {SIGN(r.private, 5)} | – |")
        else:
            out.append(f"| {r['name']} | {r.public:.5f} | {SIGN(r.public_minus_ref)} | {r.private:.5f} | {SIGN(r.private_minus_ref)} |")
    return out


def check_doc(root: Path) -> pd.DataFrame:
    """Every generated table line must appear verbatim in docs/final_summary.md."""
    lines = set((root / "docs/final_summary.md").read_text().splitlines())
    rows = [(t, s, s in lines) for t, ls in (("CV", cv_markdown(root)), ("Kaggle", kaggle_markdown(root))) for s in ls]
    return pd.DataFrame(rows, columns=["표", "CSV에서 만든 줄", "문서에 있음"])
