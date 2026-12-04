"""Per-center mask statistics of all 10,616 training slides (notebook 22) and their figures and tables.

Read only: data/train.csv, data/exclude.csv, TIFF headers, mask level 2 (never level 0), image level 2 (only for the
12 overlay examples). Reuses review_rad.mask_path / read_level2 / mask_isup / overlay / MASK_MIN_FRAC unchanged.

Mask values (channel 0):
  radboud    : 0 background, 1 stroma, 2 benign epithelium, 3 / 4 / 5 Gleason pattern 3 / 4 / 5
  karolinska : 0 background, 1 benign tissue (stroma + benign epithelium), 2 cancer (no pattern)
Rules:
  tissue_px   : pixels with value >= 1 (values outside the center's rule included)
  cancer_frac : radboud (px_3 + px_4 + px_5) / tissue_px, karolinska px_2 / tissue_px, empty when tissue_px == 0
  mask_isup   : radboud only, review_rad.mask_isup (a pattern counts if >= MASK_MIN_FRAC of the pattern area)
  out of rule : radboud value >= 6, karolinska value >= 3
  negative    : train gleason 'negative' or '0+0', mask gleason 'none'
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile

from panda_repro import review_rad as rr

PROVIDERS = ("radboud", "karolinska")
CANCER = {"radboud": (3, 4, 5), "karolinska": (2,)}
RULE_MAX = {"radboud": 5, "karolinska": 2}
RAD_CLASS = {1: "기질", 2: "양성 상피", 3: "패턴 3", 4: "패턴 4", 5: "패턴 5"}
KAR_CLASS = {1: "양성 조직", 2: "암"}
KAR_TO_OVERLAY = {1: 1, 2: 5}        # karolinska 1 -> grey, 2 -> red of review_rad.MASK_COLORS
PX = [f"px_{k}" for k in range(6)]
COLUMNS = (["image_id", "provider", "isup", "gleason_score", "has_mask", "mask_level_read", "mask_n_levels", "mask_shape",
            "img_shape_l2", "shape_match", "ch1_nonzero", "ch2_nonzero"] + PX
           + ["px_other", "tissue_px", "cancer_frac", "mask_isup", "mask_gleason"])
SEED = 42
COL = {"radboud": "#4C72B0", "karolinska": "#DD8452"}
NAME = {"radboud": "radboud", "karolinska": "karolinska"}


# ---------------------------------------------------------------- one slide
def pixel_stats(mask: np.ndarray, provider: str) -> dict:
    """Pixel counts of an (H, W, C) or (H, W) mask array; values in channel 0."""
    m = mask if mask.ndim == 3 else mask[..., None]
    cnt = np.bincount(m[..., 0].ravel(), minlength=6)
    px = {f"px_{k}": int(cnt[k]) for k in range(6)}
    px["px_other"] = int(cnt[6:].sum())
    tissue = int(cnt[1:].sum())
    cancer = sum(px[f"px_{k}"] for k in CANCER[provider])
    out = {"ch1_nonzero": int(np.count_nonzero(m[..., 1])) if m.shape[2] > 1 else 0,
           "ch2_nonzero": int(np.count_nonzero(m[..., 2])) if m.shape[2] > 2 else 0,
           **px, "tissue_px": tissue, "cancer_frac": cancer / tissue if tissue else np.nan,
           "mask_isup": np.nan, "mask_gleason": None}
    if provider == "radboud":
        out["mask_isup"], out["mask_gleason"] = rr.mask_isup({k: px[f"px_{k}"] for k in (3, 4, 5)})
    return out


def _shape(s) -> str:
    return "x".join(str(v) for v in s)


def slide_stats(root: Path, image_id: str, provider: str, isup: int, gleason: str) -> dict:
    """One output row. The mask is read only at level 2; with fewer than 3 levels it is not read at all."""
    row = dict.fromkeys(COLUMNS)
    row.update(image_id=image_id, provider=provider, isup=isup, gleason_score=gleason)
    with tifffile.TiffFile(root / "data/train_images" / f"{image_id}.tiff") as t:
        img_shape = t.pages[2].shape if len(t.pages) >= 3 else None
    row["img_shape_l2"] = _shape(img_shape) if img_shape else None
    p = rr.mask_path(root, image_id)
    row["has_mask"] = p.exists()
    if not row["has_mask"]:
        return row
    with tifffile.TiffFile(p) as t:
        n = len(t.pages)
    row["mask_n_levels"] = n
    if n < 3:
        return row
    m = rr.read_level2(p)
    row.update(mask_level_read=2, mask_shape=_shape(m.shape),
               shape_match=bool(img_shape is not None and tuple(m.shape[:2]) == tuple(img_shape[:2])),
               **pixel_stats(m, provider))
    return row


# ---------------------------------------------------------------- derived lists (scripts/mask_lists.py)
def out_of_rule_px(s: pd.DataFrame) -> pd.Series:
    kar = s[["px_3", "px_4", "px_5", "px_other"]].sum(axis=1)
    return np.where(s.provider == "karolinska", kar, s.px_other)


def cancer_px(s: pd.DataFrame) -> pd.Series:
    return np.where(s.provider == "radboud", s[["px_3", "px_4", "px_5"]].sum(axis=1), s.px_2)


def is_negative(g) -> bool:
    return str(g) in ("negative", "0+0", "none")


def anomaly_lists(s: pd.DataFrame) -> dict[str, pd.DataFrame]:
    k = s[s.has_mask].copy()
    k["out_of_rule_px"] = out_of_rule_px(k)
    base = ["image_id", "provider", "isup", "gleason_score"]
    return {
        "anomaly_levels": k[k.mask_n_levels != 3][base + ["mask_n_levels"]],
        "anomaly_shape": k[k.shape_match != True][base + ["mask_shape", "img_shape_l2"]],
        "anomaly_channels": k[(k.ch1_nonzero > 0) | (k.ch2_nonzero > 0)][base + ["ch1_nonzero", "ch2_nonzero", "tissue_px"]],
        "anomaly_values": k[k.out_of_rule_px > 0][base + ["out_of_rule_px", "tissue_px"]],
        "empty_masks": k[k.tissue_px == 0][base],
    }


def label_mismatch(s: pd.DataFrame) -> pd.DataFrame:
    k = s[s.has_mask].copy()
    k["cancer_px"] = cancer_px(k)
    k["kind"] = np.where((k.isup == 0) & (k.cancer_px > 0), "isup0_with_cancer",
                         np.where((k.isup >= 1) & (k.cancer_px == 0), "isup1plus_no_cancer", ""))
    return k[k.kind != ""][["image_id", "provider", "isup", "gleason_score", "kind", "cancer_px", "tissue_px", "cancer_frac", "excluded"]]


def pick_examples(s: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """1 slide per (center, ISUP 0..5) among non-empty masks of non-excluded slides."""
    rng = np.random.default_rng(seed)
    ok = s[s.has_mask & (s.tissue_px > 0) & ~s.excluded]
    rows = []
    for p in PROVIDERS:
        for i in range(6):
            c = ok[(ok.provider == p) & (ok.isup == i)].sort_values("image_id")
            rows.append(c.iloc[int(rng.integers(len(c)))])
    return pd.DataFrame(rows)[["image_id", "provider", "isup", "gleason_score", "cancer_frac", "mask_isup", "mask_gleason"]]


def confusion(s: pd.DataFrame) -> pd.DataFrame:
    k = s[(s.provider == "radboud") & s.has_mask]
    return pd.crosstab(k.isup.astype(int), k.mask_isup.astype(int)).reindex(index=range(6), columns=range(6), fill_value=0)


def match_summary(s: pd.DataFrame, name: str) -> dict:
    k = s[(s.provider == "radboud") & s.has_mask]
    d = (k.mask_isup - k.isup).abs()
    return {"set": name, "n": len(k), "match": int((d == 0).sum()), "match_rate": float((d == 0).mean()),
            **{f"diff_{j}": int((d == j).sum()) for j in range(6)}}


def gleason_match(s: pd.DataFrame) -> pd.DataFrame:
    k = s[(s.provider == "radboud") & s.has_mask].copy()
    k["train_g"] = np.where(k.gleason_score.map(is_negative), "음성", k.gleason_score)
    k["mask_g"] = np.where(k.mask_gleason.map(is_negative), "음성", k.mask_gleason)
    k["same"] = k.train_g == k.mask_g
    return k[["image_id", "isup", "mask_isup", "train_g", "mask_g", "same"]]


# ---------------------------------------------------------------- notebook: load and tables
def out_dir(root: Path) -> Path:
    return root / "outputs/mask_eda"


def load_stats_csv(path: Path) -> pd.DataFrame:
    s = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for c in ("has_mask", "excluded"):
        s[c] = s[c].astype(str) == "True"
    s["shape_match"] = s.shape_match.map({"True": True, "False": False, True: True, False: False})
    return s


def load(root: Path) -> dict:
    o = out_dir(root)
    d = {"s": load_stats_csv(o / "mask_stats.csv")}
    for n in ("anomaly_levels", "anomaly_shape", "anomaly_channels", "anomaly_values", "empty_masks", "label_mismatch",
              "examples", "repro_check", "gleason_match", "run_times"):
        d[n] = pd.read_csv(o / f"{n}.csv", keep_default_na=False, na_values=[""])
    d["sub_ids"] = set(pd.read_csv(o / "subset_3768.csv").image_id)
    return d


def presence_table(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in PROVIDERS:
        d = s[s.provider == p]
        rows.append({"센터": p, "슬라이드": len(d), "마스크 있음": int(d.has_mask.sum()), "마스크 없음": int((~d.has_mask).sum()),
                     "빈 마스크 (조직 픽셀 0)": int((d.has_mask & (d.tissue_px == 0)).sum()), "제외 목록 (exclude.csv)": int(d.excluded.sum())})
    t = pd.DataFrame(rows)
    t.loc[len(t)] = ["합계"] + t.iloc[:, 1:].sum().tolist()
    return t.set_index("센터")


def nomask_isup(s: pd.DataFrame) -> pd.DataFrame:
    n = s[~s.has_mask]
    t = pd.crosstab(n.provider, n.isup).reindex(columns=range(6), fill_value=0)
    a = s[s.provider.isin(t.index)]
    t.loc["(참고) 같은 센터 전체"] = pd.crosstab(a.provider, a.isup).reindex(columns=range(6), fill_value=0).sum()
    return t


def anomaly_table(d: dict) -> pd.DataFrame:
    s = d["s"]
    k = s[s.has_mask]
    rows = [("level 수가 3이 아님", d["anomaly_levels"]), ("이미지와 level 2 크기 불일치", d["anomaly_shape"]),
            ("채널 1 또는 2에 0이 아닌 값", d["anomaly_channels"]), ("센터 규칙 밖 값 (radboud ≥ 6, karolinska ≥ 3)", d["anomaly_values"])]
    out = []
    for name, t in rows:
        out.append({"항목": name, **{p: int((t.provider == p).sum()) for p in PROVIDERS}})
    t = pd.DataFrame(out).set_index("항목")
    t.loc["(분모) 마스크 있는 슬라이드"] = [int((k.provider == p).sum()) for p in PROVIDERS]
    return t


def class_frac(s: pd.DataFrame, provider: str) -> pd.DataFrame:
    k = s[(s.provider == provider) & s.has_mask & (s.tissue_px > 0)].copy()
    cls = RAD_CLASS if provider == "radboud" else KAR_CLASS
    for v, name in cls.items():
        k[name] = k[f"px_{v}"] / k.tissue_px
    return k[["image_id", "isup"] + list(cls.values())]


def class_median_table(s: pd.DataFrame, provider: str) -> pd.DataFrame:
    f = class_frac(s, provider)
    t = f.groupby("isup")[f.columns[2:]].median().round(3)
    t.insert(0, "장수", f.groupby("isup").size())
    return t.rename_axis("라벨 ISUP")


def mismatch_table(d: dict) -> pd.DataFrame:
    s, m = d["s"], d["label_mismatch"]
    rows = []
    for p in PROVIDERS:
        k = s[(s.provider == p) & s.has_mask]
        n0, n1 = int((k.isup == 0).sum()), int((k.isup >= 1).sum())
        a = int(((m.provider == p) & (m.kind == "isup0_with_cancer")).sum())
        b = int(((m.provider == p) & (m.kind == "isup1plus_no_cancer")).sum())
        rows.append({"센터": p, "ISUP 0 (마스크 있음)": n0, "ISUP 0인데 암 픽셀 있음": a, "비율 a": f"{a / n0:.1%}",
                     "ISUP ≥ 1 (마스크 있음)": n1, "ISUP ≥ 1인데 암 픽셀 0": b, "비율 b": f"{b / n1:.1%}"})
    return pd.DataFrame(rows).set_index("센터")


def confusion_view(s: pd.DataFrame) -> pd.DataFrame:
    c = confusion(s)
    c.index.name, c.columns.name = "라벨 ISUP", "마스크 ISUP"
    return c


def repro_view(d: dict) -> pd.DataFrame:
    t = d["repro_check"].copy()
    t["match_rate"] = t.match_rate.map(lambda v: f"{v:.1%}")
    return t.rename(columns={"set": "집합", "n": "장수", "match": "일치", "match_rate": "일치율"}).set_index("집합")


def gleason_table(d: dict) -> pd.DataFrame:
    g = d["gleason_match"]
    rows = [{"구분": "전체", "장수": len(g), "일치": int(g.same.sum()), "일치율": f"{g.same.mean():.1%}"}]
    for name, sel in (("ISUP 일치한 슬라이드", g.isup == g.mask_isup), ("ISUP 다른 슬라이드", g.isup != g.mask_isup)):
        x = g[sel]
        rows.append({"구분": name, "장수": len(x), "일치": int(x.same.sum()), "일치율": f"{x.same.mean():.1%}"})
    return pd.DataFrame(rows).set_index("구분")


def gleason_top_pairs(d: dict, n: int = 10) -> pd.DataFrame:
    g = d["gleason_match"]
    x = g[~g.same].groupby(["train_g", "mask_g"]).size().sort_values(ascending=False).head(n)
    return x.rename("장수").reset_index().rename(columns={"train_g": "train.csv", "mask_g": "마스크"})


# ---------------------------------------------------------------- notebook: figures
def plot_presence(s: pd.DataFrame, ax):
    t = presence_table(s).drop("합계")
    have = t["마스크 있음"] - t["빈 마스크 (조직 픽셀 0)"]
    x = np.arange(len(t))
    ax.bar(x, have, color="#4C72B0", label="마스크 있음 (조직 있음)")
    ax.bar(x, t["빈 마스크 (조직 픽셀 0)"], bottom=have, color="#C44E52", label="빈 마스크")
    ax.bar(x, t["마스크 없음"], bottom=t["마스크 있음"], color="#BBBBBB", label="마스크 없음")
    for i, (a, b) in enumerate(zip(t["마스크 있음"], t["마스크 없음"])):
        ax.text(i, a + b, f"없음 {b}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, t.index)
    ax.set_ylabel("슬라이드 수")
    ax.set_title("센터별 마스크 유무")
    ax.legend(fontsize=8, loc="lower right")


def plot_nomask_isup(s: pd.DataFrame, ax):
    n = s[~s.has_mask]
    a = s[s.provider.isin(n.provider.unique())]
    x = np.arange(6)
    pn = n.isup.value_counts(normalize=True).reindex(x, fill_value=0)
    pa = a.isup.value_counts(normalize=True).reindex(x, fill_value=0)
    ax.bar(x - 0.2, pn, 0.4, color="#C44E52", label=f"마스크 없음 ({len(n)}장)")
    ax.bar(x + 0.2, pa, 0.4, color="#BBBBBB", label=f"같은 센터 전체 ({len(a)}장)")
    ax.set_xticks(x)
    ax.set_xlabel("라벨 ISUP")
    ax.set_ylabel("비율")
    ax.set_title("마스크 없는 슬라이드의 ISUP 분포 (" + ", ".join(sorted(n.provider.unique())) + ")")
    ax.legend(fontsize=8)


def plot_anomalies(d: dict, ax):
    t = anomaly_table(d).drop("(분모) 마스크 있는 슬라이드")
    y = np.arange(len(t))
    for j, p in enumerate(PROVIDERS):
        ax.barh(y + (j - 0.5) * 0.38, t[p], 0.38, color=COL[p], label=p)
        for yy, v in zip(y, t[p]):
            ax.text(v, yy + (j - 0.5) * 0.38, f" {v}", va="center", fontsize=8)
    ax.set_yticks(y, t.index, fontsize=8)
    ax.set_xlim(0, max(1, t.values.max()) * 1.15)
    ax.invert_yaxis()
    ax.set_xlabel("슬라이드 수")
    ax.set_title("마스크 파일 이상 항목")
    ax.legend(fontsize=8)


def _box(ax, data, positions, color, width=0.35):
    b = ax.boxplot(data, positions=positions, widths=width, patch_artist=True, showfliers=True,
                   flierprops={"markersize": 1.5, "alpha": 0.3}, medianprops={"color": "black"})
    for patch in b["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.7)


def plot_class_frac(s: pd.DataFrame, provider: str, axes):
    f = class_frac(s, provider)
    cls = list(f.columns[2:])
    for ax, c in zip(axes, cls):
        _box(ax, [f.loc[f.isup == i, c].values for i in range(6)], range(6), COL[provider], 0.6)
        ax.set_title(f"{provider}: {c}", fontsize=10)
        ax.set_xlabel("라벨 ISUP")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("조직 픽셀 중 비율")


def plot_cancer_frac(s: pd.DataFrame, ax):
    k = s[s.has_mask & (s.tissue_px > 0)]
    for j, p in enumerate(PROVIDERS):
        d = k[k.provider == p]
        _box(ax, [d.loc[d.isup == i, "cancer_frac"].values for i in range(6)], np.arange(6) + (j - 0.5) * 0.38, COL[p])
        ax.plot([], [], color=COL[p], lw=8, alpha=0.7, label=p)
    ax.set_xticks(range(6), range(6))
    ax.set_xlabel("라벨 ISUP")
    ax.set_ylabel("cancer_frac (암 픽셀 / 조직 픽셀)")
    ax.set_title("ISUP별 암 비율: 두 센터")
    ax.legend(fontsize=8)


def plot_tissue_px(s: pd.DataFrame, ax):
    k = s[s.has_mask & (s.tissue_px > 0)]
    bins = np.linspace(np.log10(k.tissue_px.min()), np.log10(k.tissue_px.max()), 60)
    for p in PROVIDERS:
        v = np.log10(k.loc[k.provider == p, "tissue_px"])
        ax.hist(v, bins=bins, alpha=0.55, color=COL[p], label=f"{p} (중앙값 {10 ** v.median():,.0f})")
    ax.set_xlabel("log10 조직 픽셀 수 (마스크 level 2, 값 ≥ 1)")
    ax.set_ylabel("슬라이드 수")
    ax.set_title("마스크 조직 픽셀 수 분포")
    ax.legend(fontsize=8)


def plot_mismatch(d: dict, ax):
    t = mismatch_table(d)
    x = np.arange(2)
    for j, p in enumerate(PROVIDERS):
        a = t.loc[p, "ISUP 0인데 암 픽셀 있음"] / t.loc[p, "ISUP 0 (마스크 있음)"]
        b = t.loc[p, "ISUP ≥ 1인데 암 픽셀 0"] / t.loc[p, "ISUP ≥ 1 (마스크 있음)"]
        bars = ax.bar(x + (j - 0.5) * 0.38, [a, b], 0.38, color=COL[p], label=p)
        for bar, n in zip(bars, [t.loc[p, "ISUP 0인데 암 픽셀 있음"], t.loc[p, "ISUP ≥ 1인데 암 픽셀 0"]]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{n}장", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, ["ISUP 0인데 암 픽셀 있음", "ISUP ≥ 1인데 암 픽셀 0"])
    ax.set_ylabel("해당 ISUP 마스크 있는 슬라이드 중 비율")
    ax.set_title("라벨과 마스크가 맞지 않는 슬라이드")
    ax.legend(fontsize=8)


def plot_confusion(c: pd.DataFrame, ax, title: str):
    a = c.values
    rate = a / np.maximum(a.sum(axis=1, keepdims=True), 1)
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{a[i, j]}", ha="center", va="center", fontsize=8, color="white" if rate[i, j] > 0.6 else "black")
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xlabel("마스크 ISUP")
    ax.set_ylabel("라벨 ISUP")
    ax.set_title(title, fontsize=10)


def plot_diff_dist(d: dict, ax):
    t = d["repro_check"].set_index("set")
    x = np.arange(6)
    for j, (name, color) in enumerate(zip(t.index, ["#4C72B0", "#8172B3"])):
        v = t.loc[name, [f"diff_{k}" for k in range(6)]].astype(float) / t.loc[name, "n"]
        ax.bar(x + (j - 0.5) * 0.38, v, 0.38, color=color, label=f"{name} ({int(t.loc[name, 'n']):,}장)")
    ax.set_xticks(x)
    ax.set_xlabel("|마스크 ISUP − 라벨 ISUP|")
    ax.set_ylabel("비율")
    ax.set_title("radboud 마스크 ISUP과 라벨의 차이")
    ax.legend(fontsize=8)


def example_panels(root: Path, image_id: str, provider: str, px: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """(thumbnail, overlay) of level 2, cropped to tissue, each fitted into px x px."""
    img = rr.read_level2(root / "data/train_images" / f"{image_id}.tiff")
    mask = rr.read_level2(rr.mask_path(root, image_id))[..., 0]
    if mask.shape != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    if provider == "karolinska":
        mask = np.select([mask == k for k in KAR_TO_OVERLAY], list(KAR_TO_OVERLAY.values()), 0).astype(np.uint8)
    img, mask = rr.tissue_crop(img, mask)
    return rr._square(img, px), rr._square(rr.overlay(img, mask), px)


def plot_examples(root: Path, ex: pd.DataFrame, provider: str, fig):
    e = ex[ex.provider == provider].sort_values("isup")
    axes = fig.subplots(2, 6)
    for j, r in enumerate(e.itertuples()):
        a, b = example_panels(root, r.image_id, provider, px=320)
        for ax, im in ((axes[0, j], a), (axes[1, j], b)):
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
        g = f", 마스크 {r.mask_gleason}" if provider == "radboud" else ""
        axes[0, j].set_title(f"ISUP {r.isup} ({r.gleason_score}{g})\n{r.image_id[:8]}", fontsize=8)
    axes[0, 0].set_ylabel("level 2 썸네일")
    axes[1, 0].set_ylabel("마스크 겹침")
