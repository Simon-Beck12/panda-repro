"""Notebook 27: timeline and summary of the whole reproduction, read-only.

Reads only existing files: outputs/ CSVs, each fold's log.csv, docs/, git log, and data/ lists and tile PNGs
made in steps 1-2 (tiles, exclude/low-tissue/pen lists, folds). No training, no GPU work.
Every number shown in notebook 27 comes from these files through this module.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import noise

# ---------------------------------------------------------------- names and colors

# Categorical palette, fixed order (dataviz reference palette, light mode).
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#dddddd"

CATS = {"데이터 준비": PAL[0], "Model 1": PAL[1], "Model 2·노이즈 제거": PAL[2],
        "앙상블·Kaggle 제출": PAL[3], "오차 검토": PAL[4], "추가 실험": PAL[6]}

# Runs whose fold log.csv files make the GPU-time table and learning curves.
RUNS = {
    "C0": "outputs/model1/fold{f}_seed42_ep20",
    "C1": "outputs/model1_c1/fold{f}_seed42_ep20",
    "final_1": "outputs/model2/final1_fold{f}_seed1222_ep30",
    "final_2": "outputs/model2_final2/final2_fold{f}_seed1222_ep30",
    "분할 보조": "outputs/model2_seg/seg_fold{f}_seed1222_ep30",
    "드롭아웃 A": "outputs/model2_drop/drop_random_fold{f}_seed1222_ep30",
    "드롭아웃 B": "outputs/model2_drop/drop_cancer_free_fold{f}_seed1222_ep30",
}
CURVE_RUNS = ["C0", "C1", "final_1", "final_2", "분할 보조"]


def name_table(noise_tab: pd.DataFrame) -> pd.DataFrame:
    """Plain-language table of experiment names. Removal counts are read from noise_removal_table.csv."""
    n = noise_tab[noise_tab.group == "전체"].set_index("list").removed
    m1, f2 = int(n["model1"]), int(n["final2"])
    rows = [
        ("C0", "Model 1 (EfficientNet-B0, 타일 36장 모자이크)", "원래 라벨 전체",
         "원본 Model 1을 그대로 재현한 기준", "아니오"),
        ("C1", "Model 1 (B0)", f"노이즈 의심 {m1:,}장을 뺀 라벨",
         "노이즈 슬라이드를 빼면 Model 1이 좋아지나 (원본 제출 구성)", "아니오"),
        ("final_1", "Model 2 (EfficientNet-B1, 타일 64장 모자이크)", "원래 라벨 전체",
         "노이즈 슬라이드를 고르기 위한 OOF 예측용. 제출에는 안 씀", "아니오"),
        ("final_2", "Model 2 (B1)", f"final_1 OOF로 고른 {f2:,}장을 뺀 라벨",
         "원본 제출용 Model 2 재현", "예"),
        ("(a)", "C1 + final_2 원값 0.5:0.5 평균", "–", "원본 제출 구성 재현 (Kaggle 제출 1)", "–"),
        ("(b)", "C0 + final_2 원값 0.5:0.5 평균", "–", "Model 1 노이즈 제거를 뺀 비교 구성 (Kaggle 제출 2)", "–"),
        ("분할 보조", "final_2 + 48×48 암 영역 예측 머리", f"final_2와 같음 ({f2:,}장 제거)",
         "마스크로 암 위치를 함께 배우면 등급 예측이 좋아지나", "예"),
        ("타일 드롭아웃 A", "final_2 + 조직 타일 0~16장 무작위로 흰색 지우기", f"final_2와 같음 ({f2:,}장 제거)",
         "타일 일부가 빠져도 같은 등급을 내도록 배우면 좋아지나", "예"),
        ("타일 드롭아웃 B", "final_2 + 암 없는 조직 타일만 지우기", f"final_2와 같음 ({f2:,}장 제거)",
         "라벨을 바꾸지 않는 지우기만 쓰면 A보다 나은가", "예"),
    ]
    return pd.DataFrame(rows, columns=["이름", "모델", "학습 데이터", "무엇을 보려던 실험인가", "증강 난수 고정"])


# ---------------------------------------------------------------- loading

def _csv(root: Path, rel: str) -> pd.DataFrame:
    return pd.read_csv(root / rel)


def load(root) -> dict:
    root = Path(root)
    d = {
        "log": parse_experiment_log(root / "docs" / "experiment_log.md"),
        "ens_qwk": _csv(root, "outputs/ensemble/qwk_table.csv"),
        "ens_diff": _csv(root, "outputs/ensemble/diff_table.csv"),
        "f1_vs_f2": _csv(root, "outputs/model2_final2/qwk_vs_final1.csv"),
        "seg_qwk": _csv(root, "outputs/model2_seg/qwk_table.csv"),
        "seg_diff": _csv(root, "outputs/model2_seg/diff_table.csv"),
        "drop_qwk": _csv(root, "outputs/model2_drop/compare/qwk_table.csv"),
        "drop_diff": _csv(root, "outputs/model2_drop/compare/diff_table.csv"),
        "kaggle": _csv(root, "outputs/kaggle_submit/score_table.csv"),
        "noise_tab": _csv(root, "outputs/model2/noise_removal_table.csv"),
        "final1_oof": _csv(root, "outputs/model2/final1_oof.csv"),
        "folds": _csv(root, "data/folds.csv"),
        "train": _csv(root, "data/train.csv"),
        "exclude": _csv(root, "data/exclude.csv"),
        "low_tissue": _csv(root, "data/low_tissue.csv"),
        "pen": _csv(root, "data/pen_suspect.csv"),
        "manifest": _csv(root, "data/tiles/manifest.csv"),
        "mask_stats": _csv(root, "outputs/mask_eda/mask_stats.csv"),
        "gleason_match": _csv(root, "outputs/mask_eda/gleason_match.csv"),
        "tile_stats": _csv(root, "outputs/aug_mask_viz/tile_stats.csv"),
        "review": _csv(root, "outputs/review_rad/metrics.csv"),
        "review_boot": _csv(root, "outputs/review_rad/bootstrap_diff.csv"),
        "robust_raw": _csv(root, "outputs/model2_drop/debug/robust_raw.csv"),
        "drop_groups": _csv(root, "outputs/model2_drop/debug/error_by_group.csv"),
        "final_summary": (root / "docs" / "final_summary.md").read_text(encoding="utf-8"),
    }
    d["timeline"] = timeline(d["log"], root)
    d["gpu"] = gpu_hours(root)
    d["curves"] = curves(root)
    d["cv"] = cv_table(d)
    d["forest"] = forest_table(d)
    d["key"] = key_numbers(d)
    return d


# ---------------------------------------------------------------- timeline

def parse_experiment_log(path) -> pd.DataFrame:
    """Rows of the markdown table in docs/experiment_log.md: date, step, numbers, notebook, commit."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not re.match(r"^\| \d{4}-\d{2}-\d{2} \|", line):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        rows.append({"date": parts[0], "step": parts[1], "numbers": "|".join(parts[2:-2]),
                     "notebook": parts[-2], "commit": parts[-1]})
    return pd.DataFrame(rows)


STAGE_BY_MAJOR = {0: "데이터 준비", 1: "데이터 준비", 2: "데이터 준비", 3: "Model 1", 4: "Model 2·노이즈 제거",
                  5: "앙상블·Kaggle 제출", 6: "앙상블·Kaggle 제출", 7: "앙상블·Kaggle 제출",
                  8: "오차 검토", 9: "추가 실험",
                  10: "앙상블·Kaggle 제출"}  # 10 = whole-project summary notebook, grouped with 7 (final summary document)


def stage_category(step: str) -> str:
    """Stage group from the leading step number of an experiment_log row. Unknown numbers raise instead of
    falling back silently, so a new stage cannot be painted with the wrong color."""
    s = step.strip()
    if s.startswith("기록"):
        return "데이터 준비"
    m = re.match(r"^(\d+)", s)
    if not m or int(m.group(1)) not in STAGE_BY_MAJOR:
        raise ValueError(f"no stage group for experiment_log step: {step!r}")
    return STAGE_BY_MAJOR[int(m.group(1))]


def git_time(root, rev: str) -> pd.Timestamp:
    """Author time of a commit in KST, without time zone."""
    out = subprocess.run(["git", "log", "-1", "--format=%aI", rev], cwd=root, capture_output=True, text=True,
                         check=True).stdout.strip()
    return pd.Timestamp(out).tz_convert("Asia/Seoul").tz_localize(None)


def first_commit(root) -> str:
    return subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=root, capture_output=True,
                          text=True, check=True).stdout.split()[0]


def timeline(log: pd.DataFrame, root) -> pd.DataFrame:
    """One bar per log row, rows ordered by commit time: from the previous row's commit time (first row: the first
    commit) to its own commit time. Rows sharing one commit share the same bar span."""
    t = log.copy()
    t["end"] = [git_time(root, c) for c in t.commit]
    t = t.sort_values("end", kind="stable").reset_index(drop=True)  # retroactive rows sit by date, not commit
    t["category"] = t.step.map(stage_category)
    prev, start = git_time(root, first_commit(root)), []
    last_end = None
    for e in t.end:
        if last_end is not None and e != last_end:
            prev = last_end
        start.append(prev)
        last_end = e
    t["start"] = start
    t["hours"] = (t.end - t.start).dt.total_seconds() / 3600
    return t


def gpu_hours(root) -> pd.DataFrame:
    """Sum of epoch_s (train + validation) over every fold's log.csv, per run. OOF prediction time is not included."""
    root = Path(root)
    rows = []
    for name, fmt in RUNS.items():
        epochs, secs, folds, full = 0, 0.0, 0, 0
        for f in range(5):
            p = root / fmt.format(f=f) / "log.csv"
            if not p.exists():
                continue
            lg = pd.read_csv(p)
            target = int(re.search(r"_ep(\d+)", fmt).group(1))
            folds += 1
            full += int(len(lg) >= target)
            epochs += len(lg)
            secs += float(lg.epoch_s.sum())
        rows.append({"실험": name, "fold 수": folds, "끝까지 학습한 fold": full, "epoch 합": epochs,
                     "GPU 시간 (h)": secs / 3600, "epoch당 평균 (s)": secs / max(epochs, 1)})
    return pd.DataFrame(rows)


def plot_timeline(tl: pd.DataFrame, ax):
    y = np.arange(len(tl))[::-1]
    min_w = pd.Timedelta(minutes=40)
    for yi, (_, r) in zip(y, tl.iterrows()):
        w = max(r.end - r.start, min_w)
        ax.barh(yi, w, left=r.end - w if r.end - r.start < min_w else r.start, height=0.7,
                color=CATS[r.category], edgecolor="white", linewidth=1)
    labels = [s if len(s) <= 34 else s[:33] + "…" for s in tl.step]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_ylim(-0.7, len(tl) - 0.3)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))
    ax.grid(axis="x", which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=k) for k, c in CATS.items()], fontsize=8, loc="upper right", frameon=False)
    ax.set_xlabel("날짜 (git 커밋 시각, KST)")
    ax.set_title("단계별 작업 구간: 앞 단계 커밋 ~ 이 단계 커밋 (experiment_log 행 = 막대 1개)", fontsize=10)


# ---------------------------------------------------------------- data preparation

def data_counts(d: dict) -> pd.DataFrame:
    tr, low, pen, f = d["train"], d["low_tissue"], d["pen"], d["folds"]
    sizes = f.groupby("group").size()
    multi = sizes[sizes > 1]
    rows = [
        ("train.csv 슬라이드", len(tr), "대회 학습 데이터"),
        ("제외 (전체 흰색)", len(d["exclude"]), "data/exclude.csv, 학습·평가 모두에서 뺌"),
        ("조직 적음 (mode 0 조직 타일 < 10장, 평균 < 240 기준)", len(low),
         f"data/low_tissue.csv (제외 {int(low.in_exclude.sum())}장 포함), 목록만 두고 학습에는 씀"),
        ("펜 자국 의심", len(pen), "data/pen_suspect.csv, 목록만 두고 학습에는 씀"),
        ("phash 중복 그룹 (2장 이상)", len(multi), "거리 ≤ 6, 같은 그룹은 같은 fold"),
        ("중복 그룹에 든 슬라이드", int(multi.sum()), ""),
        ("가장 큰 중복 그룹 크기", int(sizes.max()), ""),
    ]
    return pd.DataFrame(rows, columns=["항목", "장수", "설명"])


def sample_slides(train: pd.DataFrame, exclude: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """One karolinska and one radboud slide, drawn with seed 42 from slides not excluded and with ISUP >= 1."""
    t = train[~train.image_id.isin(exclude.image_id) & (train.isup_grade >= 1)]
    return pd.concat([t[t.data_provider == p].sample(1, random_state=seed) for p in ("karolinska", "radboud")])


def load_mosaic(root, image_id: str, mode: int, size: int = 384) -> np.ndarray:
    from PIL import Image
    im = Image.open(Path(root) / "data" / "tiles" / f"mode{mode}" / f"{image_id}.png").convert("RGB")
    return np.asarray(im.resize((size, size), Image.BILINEAR))


def plot_mosaics(root, sample: pd.DataFrame, manifest: pd.DataFrame, axes):
    man = manifest.set_index("image_id")
    k = 0
    for _, r in sample.iterrows():
        for mode in (0, 2):
            ax = axes[k]
            ax.imshow(load_mosaic(root, r.image_id, mode))
            n = man.loc[r.image_id, f"n_info240_mode{mode}"]
            ax.set_title(f"{r.data_provider} ISUP {r.isup_grade} ({r.gleason_score}), mode {mode}\n"
                         f"{r.image_id[:8]}, 조직 타일 {min(int(n), 36)}/36 (평균 < 240)", fontsize=9)
            ax.axis("off")
            k += 1


def fold_dist(folds: pd.DataFrame) -> pd.DataFrame:
    """Share (%) of each provider x ISUP cell inside each fold."""
    t = folds.groupby(["fold", "provider", "isup"]).size().unstack(["provider", "isup"]).fillna(0)
    return 100 * t.div(t.sum(axis=1), axis=0)


def plot_fold_dist(fd: pd.DataFrame, folds: pd.DataFrame, ax):
    im = ax.imshow(fd.values, cmap="Blues", aspect="auto", vmin=0)
    ax.set_yticks(range(len(fd)))
    n = folds.groupby("fold").size()
    ax.set_yticklabels([f"fold {f} ({n[f]:,}장)" for f in fd.index], fontsize=8)
    ax.set_xticks(range(fd.shape[1]))
    ax.set_xticklabels([f"{p[:3]}\nISUP {i}" for p, i in fd.columns], fontsize=8)
    for i in range(fd.shape[0]):
        for j in range(fd.shape[1]):
            v = fd.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if v > fd.values.max() * 0.6 else INK)
    ax.set_title("fold별 센터 × ISUP 비율 (%, 행 합 100)", fontsize=10)
    return im


def plot_mask_eda(ms: pd.DataFrame, gm: pd.DataFrame, axes):
    """axes[0]: mask cancer fraction by ISUP and provider. axes[1]: radboud label ISUP vs mask ISUP (row %)."""
    m = ms[ms.has_mask & ~ms.excluded.astype(bool)]
    for j, (pv, c) in enumerate((("karolinska", PAL[0]), ("radboud", PAL[1]))):
        data = [m[(m.provider == pv) & (m.isup == g)].cancer_frac.dropna().values for g in range(6)]
        bp = axes[0].boxplot(data, positions=np.arange(6) + (j - 0.5) * 0.36, widths=0.32, patch_artist=True,
                             showfliers=False, medianprops={"color": INK})
        for b in bp["boxes"]:
            b.set_facecolor(c)
            b.set_edgecolor(c)
        axes[0].plot([], [], color=c, lw=6, label=f"{pv} ({len(m[m.provider == pv]):,}장)")
    axes[0].set_xticks(range(6))
    axes[0].set_xticklabels([f"ISUP {g}" for g in range(6)])
    axes[0].set_ylabel("조직 중 암 픽셀 비율 (마스크, level 2)")
    axes[0].set_title("마스크로 본 암 비율 (상자 = 사분위, 수염 = 1.5 IQR, 이상점 생략)", fontsize=10)
    axes[0].legend(fontsize=8, frameon=False)
    ct = pd.crosstab(gm.isup, gm.mask_isup.astype(int))
    pct = 100 * ct.div(ct.sum(axis=1), axis=0)
    axes[1].imshow(pct.values, cmap="Blues", vmin=0, vmax=100)
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            axes[1].text(j, i, f"{pct.values[i, j]:.0f}\n({ct.values[i, j]})", ha="center", va="center", fontsize=7,
                         color="white" if pct.values[i, j] > 60 else INK)
    axes[1].set_xticks(range(pct.shape[1]))
    axes[1].set_xticklabels([str(c) for c in pct.columns])
    axes[1].set_yticks(range(pct.shape[0]))
    axes[1].set_yticklabels([str(i) for i in pct.index])
    axes[1].set_xlabel("마스크로 계산한 ISUP")
    axes[1].set_ylabel("라벨 ISUP (train.csv)")
    same = (gm.isup == gm.mask_isup).mean()
    axes[1].set_title(f"radboud 라벨 대 마스크 ISUP (행 %, 괄호 장수), 일치 {100 * same:.1f}% / {len(gm):,}장",
                      fontsize=10)


# ---------------------------------------------------------------- training pipeline

def plot_flow(ax, noise_tab: pd.DataFrame):
    n = noise_tab[noise_tab.group == "전체"].set_index("list").removed
    boxes = [
        (0.09, 0.45, "final_1\nB1, 타일 64장\n원래 라벨, 5 fold OOF", CATS["Model 2·노이즈 제거"]),
        (0.32, 0.45, "노이즈 슬라이드 선택\n|라벨 − OOF 예측|\n> 임계값", CATS["Model 2·노이즈 제거"]),
        (0.58, 0.88, "C0: Model 1\nB0, 타일 36장\n원래 라벨", CATS["Model 1"]),
        (0.58, 0.55, f"C1: B0 재학습\n{int(n['model1']):,}장 제거\n(임계 {noise.THRESH_MODEL1})", CATS["Model 1"]),
        (0.58, 0.18, f"final_2: B1 재학습\n{int(n['final2']):,}장 제거\n(센터 × ISUP 임계)", CATS["Model 2·노이즈 제거"]),
        (0.80, 0.50, "원값 0.5:0.5 평균\n(a) C1 + final_2\n(b) C0 + final_2", CATS["앙상블·Kaggle 제출"]),
        (0.955, 0.50, "Kaggle 제출\npublic / private", CATS["앙상블·Kaggle 제출"]),
    ]
    for x, y, txt, c in boxes:
        ax.text(x, y, txt, ha="center", va="center", fontsize=9, color=INK,
                bbox={"boxstyle": "round,pad=0.5", "facecolor": c + "33", "edgecolor": c, "linewidth": 1.5})
    arrows = [((0.165, 0.45), (0.255, 0.45), "-", None), ((0.385, 0.49), (0.52, 0.55), "-", None),
              ((0.385, 0.41), (0.515, 0.20), "-", None), ((0.635, 0.86), (0.75, 0.585), "--", "(b)"),
              ((0.635, 0.55), (0.735, 0.52), "-", "(a)"), ((0.645, 0.20), (0.75, 0.415), "-", "(a), (b)"),
              ((0.865, 0.50), (0.895, 0.50), "-", None)]
    for (x0, y0), (x1, y1), ls, lab in arrows:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.3, "linestyle": ls})
        if lab:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.035, lab, ha="center", fontsize=8, color=INK2)
    ax.text(0.09, 0.22, "모든 모델이 같은 fold 분할\n(phash 중복 그룹 + ISUP × 센터 층화)", ha="center", va="center",
            fontsize=8, color=INK2)
    ax.text(0.32, 0.26, "제거한 슬라이드는\n학습·검증 fold 모두에서 빠짐", ha="center", va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("학습 파이프라인 (원본 1위 해법 구조)", fontsize=11)


def plot_gap(oof: pd.DataFrame, axes, seed: int = 0):
    """|ISUP - final_1 OOF raw| per provider and ISUP, with the Model 1 threshold (1.6) and the final_2 thresholds."""
    d = noise.add_gap(oof)
    rng = np.random.default_rng(seed)
    for ax, pv, th in zip(axes, ("karolinska", "radboud"), (noise.THRESH_KA, noise.THRESH_RAD)):
        s = d[d.provider == pv]
        thr = np.take(th, s.isup)
        rem = s.gap.values > thr
        x = s.isup.values + rng.uniform(-0.32, 0.32, len(s))
        ax.scatter(x[~rem], s.gap.values[~rem], s=3, color=PAL[0], alpha=0.25, linewidths=0, label="남김")
        ax.scatter(x[rem], s.gap.values[rem], s=4, color=PAL[7], alpha=0.6, linewidths=0,
                   label=f"final_2에서 제거 ({rem.sum():,}장)")
        for g in range(6):
            ax.hlines(th[g], g - 0.42, g + 0.42, color=INK, lw=2)
        ax.axhline(noise.THRESH_MODEL1, color=PAL[1], lw=1.5, ls="--",
                   label=f"Model 1 임계 {noise.THRESH_MODEL1} ({(s.gap > noise.THRESH_MODEL1).sum():,}장 초과)")
        ax.plot([], [], color=INK, lw=2, label="final_2 임계 (ISUP별)")
        ax.set_xticks(range(6))
        ax.set_xticklabels([f"ISUP {g}" for g in range(6)])
        ax.set_ylabel("|라벨 − final_1 OOF 원값|")
        ax.set_title(f"{pv} ({len(s):,}장)", fontsize=10)
        ax.legend(fontsize=8, loc="upper left", frameon=False, markerscale=3)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)


def curves(root) -> pd.DataFrame:
    root = Path(root)
    out = []
    for name in RUNS:
        for f in range(5):
            p = root / RUNS[name].format(f=f) / "log.csv"
            if p.exists():
                lg = pd.read_csv(p)
                out.append(lg[["epoch", "train_loss", "val_loss", "qwk"]].assign(run=name, fold=f))
    return pd.concat(out, ignore_index=True)


def plot_curves(cv: pd.DataFrame, axes, runs=CURVE_RUNS):
    """axes: 2 x len(runs). Row 0 validation QWK, row 1 validation loss, one line per fold."""
    for j, name in enumerate(runs):
        c = cv[cv.run == name]
        for f, g in c.groupby("fold"):
            axes[0, j].plot(g.epoch, g.qwk, color=PAL[f], lw=1.5, label=f"fold {f}")
            axes[1, j].plot(g.epoch, g.val_loss, color=PAL[f], lw=1.5)
        last = c[c.epoch == c.epoch.max()]
        axes[0, j].set_title(f"{name}: 마지막 epoch 검증 QWK 평균 {last.qwk.mean():.4f}", fontsize=9)
        axes[1, j].set_xlabel("epoch")
        for i in range(2):
            axes[i, j].grid(color=GRID)
            axes[i, j].set_axisbelow(True)
        axes[0, j].set_ylim(0.75, 0.98)
    lo = np.nanpercentile(cv[cv.run.isin(runs)].val_loss, 1)
    hi = np.nanpercentile(cv[cv.run.isin(runs)].val_loss, 99)
    for j in range(len(runs)):
        axes[1, j].set_ylim(lo * 0.95, hi * 1.05)
    axes[0, 0].set_ylabel("검증 QWK (fold 검증 장)")
    axes[1, 0].set_ylabel("검증 loss")
    axes[0, 0].legend(fontsize=7, frameon=False)


# ---------------------------------------------------------------- experiment results

def cv_table(d: dict) -> pd.DataFrame:
    """5-fold OOF QWK on the same 10,615 slides, per provider, with bootstrap intervals where computed."""
    rows = []
    e = d["ens_qwk"]
    name = {"C0": "C0", "C1": "C1", "F2": "final_2", "A": "(a) C1 + final_2", "B": "(b) C0 + final_2"}
    for _, r in e.iterrows():
        rows.append((name[r.key], r.provider, r.n, r.qwk, r.ci_lo, r.ci_hi, r.n_err2plus, "outputs/ensemble/qwk_table.csv"))
    f1 = d["f1_vs_f2"]
    for _, r in f1[f1.slides == "전체"].iterrows():
        rows.append(("final_1", r.provider, r.n, r.qwk_final1, np.nan, np.nan, np.nan,
                     "outputs/model2_final2/qwk_vs_final1.csv"))
    s = d["seg_qwk"]
    seg_name = {"S": "분할 보조", "AS": "(a') C1 + 분할 보조"}
    for _, r in s[(s.slides == "전체") & s.key.isin(seg_name)].iterrows():
        rows.append((seg_name[r.key], r.provider, r.n, r.qwk, r.ci_lo, r.ci_hi, r.n_err2plus,
                     "outputs/model2_seg/qwk_table.csv"))
    q = d["drop_qwk"]
    for _, r in q[(q.scope == "fold 0-4") & (q.slides == "전체") & (q.key == "A")].iterrows():
        rows.append(("타일 드롭아웃 A", r.provider, r.n, r.qwk, r.ci_lo, r.ci_hi, r.n_err2plus,
                     "outputs/model2_drop/compare/qwk_table.csv"))
    t = pd.DataFrame(rows, columns=["model", "provider", "n", "qwk", "ci_lo", "ci_hi", "n_err2plus", "source"])
    order = ["C0", "C1", "final_1", "final_2", "분할 보조", "타일 드롭아웃 A", "(a) C1 + final_2",
             "(a') C1 + 분할 보조", "(b) C0 + final_2"]
    t["model"] = pd.Categorical(t.model, order, ordered=True)
    return t.sort_values(["provider", "model"]).reset_index(drop=True)


def plot_cv(cv: pd.DataFrame, axes):
    single = {"C0", "C1", "final_1", "final_2", "분할 보조", "타일 드롭아웃 A"}
    order = list(cv.model.cat.categories)
    for ax, pv in zip(axes, ("전체", "karolinska", "radboud")):
        c = cv[cv.provider == pv].set_index("model").reindex(order)
        y = np.arange(len(order))[::-1]
        for yi, (m, r) in zip(y, c.iterrows()):
            col = PAL[0] if m in single else PAL[1]
            if np.isfinite(r.ci_lo):
                ax.hlines(yi, r.ci_lo, r.ci_hi, color=col, lw=2)
            ax.plot(r.qwk, yi, "o", color=col, ms=7, mec="white", mew=1.5)
            ax.text(r.qwk, yi + 0.28, f"{r.qwk:.4f}", ha="center", fontsize=7, color=INK)
        if pv == "전체":
            ax.set_yticks(y)
            ax.set_yticklabels(order, fontsize=8)
        else:
            ax.tick_params(labelleft=False)
        n = int(c.n.dropna().iloc[0])
        ax.set_title(f"{pv} ({n:,}장)", fontsize=10)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.set_xlabel("OOF QWK")
    axes[0].plot([], [], "o", color=PAL[0], label="단일 모델")
    axes[0].plot([], [], "o", color=PAL[1], label="0.5:0.5 평균")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")


def plot_kaggle(k: pd.DataFrame, axes):
    """axes[0]: public, axes[1]: private. Dots = our submissions, dashed line = reference."""
    ref = k.iloc[0]
    subs = k[k.name.str.startswith("(a) C1") | k.name.str.startswith("(b) C0")].reset_index(drop=True)
    for ax, split in zip(axes, ("public", "private")):
        ax.axhline(ref[split], color=INK2, ls="--", lw=1.5)
        ax.text(len(subs) - 0.55, ref[split], f"비교 기준 {ref[split]:.3f}", va="bottom", ha="right", fontsize=8,
                color=INK2)
        for i, r in subs.iterrows():
            ax.plot(i, r[split], "o", color=PAL[i], ms=9, mec="white", mew=1.5)
            ax.text(i + 0.08, r[split], f"{r[split]:.5f} ({sg(r[split] - ref[split])})", va="center", fontsize=8)
        ax.set_xticks(range(len(subs)))
        ax.set_xticklabels(list(subs.name), fontsize=9)
        ax.set_xlim(-0.5, len(subs) - 0.3)
        v = list(subs[split]) + [ref[split]]
        pad = (max(v) - min(v)) * 0.6 + 0.002
        ax.set_ylim(min(v) - pad, max(v) + pad)
        ax.set_ylabel(f"Kaggle {split} QWK")
        ax.set_title(f"{split} (각 1회 제출)", fontsize=10)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)


def column_stats(ts: pd.DataFrame) -> pd.DataFrame:
    """Mean tissue share (1 - background) and mean cancer share per mosaic column, notebook 23 (600-slide sample)."""
    return ts.assign(tissue=1 - ts.bg_frac).groupby(["provider", "col"])[["tissue", "cancer_frac"]].mean().reset_index()


def plot_columns(cs: pd.DataFrame, axes):
    for ax, (col, lab) in zip(axes, (("tissue", "타일 속 조직 비율"), ("cancer_frac", "타일 속 암 비율"))):
        for pv, c in (("karolinska", PAL[0]), ("radboud", PAL[1])):
            s = cs[cs.provider == pv]
            ax.plot(s.col, s[col], "o-", color=c, lw=2, ms=6, label=pv)
            ax.text(s.col.iloc[-1] + 0.15, s[col].iloc[-1], f"{s[col].iloc[-1]:.2f}", fontsize=8, va="center")
            ax.text(s.col.iloc[0] - 0.15, s[col].iloc[0], f"{s[col].iloc[0]:.2f}", fontsize=8, va="center", ha="right")
        ax.set_xticks(range(8))
        ax.set_xlabel("모자이크 열 (0 = 조직이 가장 많은 타일들)")
        ax.set_ylabel(lab + " (평균)")
        ax.set_xlim(-0.8, 7.8)
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_title("Model 2 모자이크 열별 조직 비율 (노트북 23, 600장 표본)", fontsize=10)
    axes[1].set_title("열별 암 비율: 뒤쪽 열일수록 암이 적다", fontsize=10)


def robust_table(raw: pd.DataFrame) -> pd.DataFrame:
    from panda_repro import drop_debug as dg
    r = dg.robust_summary(raw)
    r = r[r.provider == "전체"]
    p = r.pivot_table(index="model", columns="cond", values="qwk", sort=False)
    out = p.sub(p["none"], axis=0).drop(columns="none")
    out.insert(0, "none (QWK)", p["none"])
    return out


def review_rates(m: pd.DataFrame) -> pd.DataFrame:
    """Notebook 20: share of radboud final_2 error slides (|error| >= 2) vs control slides (error 0)."""
    mm = m[m["mask"] == True]  # noqa: E712
    rows = []
    for col, lab in (("low_tissue", "조직 적음"), ("pen_suspect", "펜 의심"), ("blur_low", "흐림 (하위 5%)"),
                     ("in_noise_list", "노이즈 목록에 있음")):
        g = m.groupby("group")[col].mean()
        rows.append((lab, 100 * g["error"], 100 * g["control"]))
    g = mm.assign(s=mm.mask_isup == mm.isup).groupby("group").s.mean()
    rows.append(("마스크 ISUP = 라벨", 100 * g["error"], 100 * g["control"]))
    n = m.group.value_counts()
    return pd.DataFrame(rows, columns=["지표", f"오차 그룹 ({n['error']:,}장) %", f"대조군 ({n['control']:,}장) %"])


def plot_review(rr: pd.DataFrame, ax):
    y = np.arange(len(rr))[::-1]
    e, c = rr.columns[1], rr.columns[2]
    ax.barh(y + 0.18, rr[e], 0.34, color=PAL[7], label=e)
    ax.barh(y - 0.18, rr[c], 0.34, color=PAL[0], label=c)
    for yi, a, b in zip(y, rr[e], rr[c]):
        ax.text(a + 0.8, yi + 0.18, f"{a:.1f}", va="center", fontsize=8)
        ax.text(b + 0.8, yi - 0.18, f"{b:.1f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(rr["지표"])
    ax.set_xlabel("비율 (%)")
    ax.set_xlim(0, 100)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title("radboud final_2 2등급 이상 오차 대 오차 0 대조군 (노트북 20)", fontsize=10)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)


def forest_table(d: dict) -> pd.DataFrame:
    """All paired QWK differences with 95% paired bootstrap intervals in one long table."""
    rows = []
    short = {"(a) C1 + final_2 0.5:0.5": "(a)", "(b) C0 + final_2 0.5:0.5": "(b)",
             "C1 (Model 1, 440장 제거)": "C1", "C0 (Model 1, 원래 라벨)": "C0", "final_2": "final_2"}
    for _, r in d["ens_diff"].iterrows():
        rows.append(("앙상블·노이즈 제거", f"{short.get(r.a, r.a)} − {short.get(r.b, r.b)}", r.provider, r.n,
                     r["diff"], r.ci_lo, r.ci_hi, "10,615장"))
    f = d["f1_vs_f2"]
    for _, r in f[f.slides == "전체"].iterrows():
        rows.append(("앙상블·노이즈 제거", "final_2 − final_1", r.provider, r.n, r["diff"], r.ci_lo, r.ci_hi, "10,615장"))
    s = d["seg_diff"]
    lab = {"S-F2": "분할 보조 − final_2", "AS-A": "(a') − (a)"}
    for _, r in s[(s.slides == "전체") & s.key.isin(lab)].iterrows():
        rows.append(("분할 보조", lab[r.key], r.provider, r.n, r["diff"], r.ci_lo, r.ci_hi, "10,615장"))
    q = d["drop_diff"]
    for _, r in q[q.slides == "전체"].iterrows():
        k = {"A-F2": "드롭아웃 A − final_2", "B-F2": "드롭아웃 B − final_2", "B-A": "드롭아웃 B − A"}[r.key]
        scope = "10,615장" if r.scope == "fold 0-4" else "fold 0-3, 8,493장"
        rows.append(("타일 드롭아웃", k, r.provider, r.n, r["diff"], r.ci_lo, r.ci_hi, scope))
    t = pd.DataFrame(rows, columns=["group", "comparison", "provider", "n", "diff", "ci_lo", "ci_hi", "slides"])
    t["label"] = t.comparison + " (" + t.slides + ")"
    return t


FOREST_ORDER = ["(a) − C1", "(a) − final_2", "(b) − C0", "(b) − final_2", "(a) − (b)", "C1 − C0",
                "final_2 − final_1", "분할 보조 − final_2", "(a') − (a)",
                "드롭아웃 A − final_2", "드롭아웃 B − final_2", "드롭아웃 B − A"]
FOREST_COL = {"앙상블·노이즈 제거": PAL[3], "분할 보조": PAL[2], "타일 드롭아웃": PAL[6]}


def plot_forest(ft: pd.DataFrame, axes):
    labels = []
    for c in FOREST_ORDER:
        labels += sorted(ft[ft.comparison == c].label.unique(), key=lambda s: "fold" in s)
    y = np.arange(len(labels))[::-1]
    pos = dict(zip(labels, y))
    for ax, pv in zip(axes, ("전체", "karolinska", "radboud")):
        s = ft[ft.provider == pv]
        ax.axvline(0, color=INK2, lw=1)
        for _, r in s.iterrows():
            yi = pos[r.label]
            c = FOREST_COL[r.group]
            ax.hlines(yi, r.ci_lo, r.ci_hi, color=c, lw=2)
            ax.plot(r["diff"], yi, "o", color=c, ms=6, mec="white", mew=1.2)
            ax.text(max(r.ci_hi, r["diff"]) + 0.001, yi, sg(r["diff"]), va="center", fontsize=7, color=INK)
        if pv == "전체":
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=8)
        else:
            ax.tick_params(labelleft=False)
        ax.set_ylim(-0.7, len(labels) - 0.3)
        ax.set_title(pv, fontsize=10)
        ax.set_xlabel("QWK 차이 (앞 − 뒤)")
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
    for g, c in FOREST_COL.items():
        axes[-1].plot([], [], "o-", color=c, label=g)
    axes[-1].legend(fontsize=8, frameon=False, loc="lower right")


# ---------------------------------------------------------------- key numbers, conclusion, limits

def key_numbers(d: dict) -> dict:
    cv = d["cv"]
    tot = cv[cv.provider == "전체"].set_index("model").qwk
    k = d["kaggle"].set_index("name")
    a = k.loc[k.index.str.startswith("(a) C1")].iloc[0]
    b = k.loc[k.index.str.startswith("(b) C0")].iloc[0]
    ref = k.iloc[0]
    q = d["drop_qwk"]
    d03 = q[(q.scope == "fold 0-3") & (q.slides == "전체") & (q.provider == "전체")].set_index("key").qwk
    return {
        "C0": tot["C0"], "C1": tot["C1"], "final_1": tot["final_1"], "final_2": tot["final_2"],
        "(a)": tot["(a) C1 + final_2"], "(b)": tot["(b) C0 + final_2"], "분할 보조": tot["분할 보조"],
        "(a')": tot["(a') C1 + 분할 보조"], "드롭아웃 A (5 fold)": tot["타일 드롭아웃 A"],
        "드롭아웃 A (fold 0-3)": d03["A"], "드롭아웃 B (fold 0-3)": d03["B"], "final_2 (fold 0-3)": d03["F2"],
        "Kaggle (a) public": a.public, "Kaggle (a) private": a.private,
        "Kaggle (b) public": b.public, "Kaggle (b) private": b.private,
        "기준 public": ref.public, "기준 private": ref.private,
    }


def sg(x: float, nd: int = 4) -> str:
    """Signed number with the typographic minus used in the docs."""
    return f"{x:+.{nd}f}".replace("-", "−")


def _diff(ft, comp, pv="전체", slides=None):
    s = ft[(ft.comparison == comp) & (ft.provider == pv)]
    if slides:
        s = s[s.slides == slides]
    r = s.iloc[0]
    return f"{sg(r['diff'])} [{sg(r.ci_lo)}, {sg(r.ci_hi)}]"


def conclusion_md(d: dict) -> str:
    k, ft = d["key"], d["forest"]
    gpu = d["gpu"]
    tl = d["timeline"]
    days = (tl.end.max().normalize() - tl.start.min().normalize()).days + 1
    return "\n".join([
        "**결론**",
        f"- 원본 제출 구성을 재현한 (a) C1 + final_2는 Kaggle **public {k['Kaggle (a) public']:.5f} / private "
        f"{k['Kaggle (a) private']:.5f}**로, 비교 기준 {k['기준 public']:.3f} / {k['기준 private']:.3f}보다 "
        f"public은 {sg(k['Kaggle (a) public'] - k['기준 public'])}, private은 {sg(k['Kaggle (a) private'] - k['기준 private'])}이다. "
        "private이 낮은 원인은 확인하지 못했다.",
        f"- CV(5 fold OOF, 10,615장)에서 가장 확실한 효과는 두 모델 0.5:0.5 평균이다: (a) − C1 {_diff(ft, '(a) − C1')}, "
        f"(a) − final_2 {_diff(ft, '(a) − final_2')}. 노이즈 제거(C1 − C0 {_diff(ft, 'C1 − C0')})와 "
        f"(a)·(b) 우열({_diff(ft, '(a) − (b)')})은 구간이 0을 걸쳐 미확인이다.",
        f"- 재현 뒤 추가 실험 두 가지 모두 final_2보다 확실히 좋아지지 않았다: 분할 보조 {_diff(ft, '분할 보조 − final_2')}, "
        f"타일 드롭아웃 A {_diff(ft, '드롭아웃 A − final_2', slides='10,615장')}, "
        f"B {_diff(ft, '드롭아웃 B − final_2')} (fold 0-3).",
        f"- 기간은 git 기준 {days}일, fold 학습 GPU 시간 합은 {gpu['GPU 시간 (h)'].sum():.1f}시간이다(OOF 예측 제외). "
        "모든 실험이 seed 1개라 재학습 흔들림의 크기는 모른다.",
    ])


def limits_md(d: dict) -> str:
    k, ft, nt = d["key"], d["forest"], d["noise_tab"]
    n = nt[nt.group == "전체"].set_index("list")
    fs = d["final_summary"]
    seed_note = "증강 난수를 고정하지 않아" in fs or "증강 난수 미고정" in fs
    q = d["drop_qwk"]
    n03 = int(q[(q.scope == "fold 0-3") & (q.slides == "전체") & (q.provider == "전체")].n.iloc[0])
    return "\n".join([
        "## 6. 확인 못 한 것과 한계 (docs/final_summary.md 5절과 맞춤)",
        f"- **private 점수 차이의 원인:** (a) private {k['Kaggle (a) private']:.5f}는 기준 {k['기준 private']:.3f}보다 "
        f"{sg(k['Kaggle (a) private'] - k['기준 private'])} 낮다. 원본과 다른 점(사전학습 가중치, 노이즈 목록 크기, "
        "Cutout 방식, 증강 일부, 난수 고정 등) 중 무엇이 얼마나 영향을 줬는지 나눠 재지 않았다. 테스트 라벨이 없어 구간도 계산할 수 없다.",
        f"- **노이즈 제거 효과:** C1 − C0 {_diff(ft, 'C1 − C0')}로 미확인이다. 노이즈 목록({int(n.loc['model1', 'removed']):,}장, "
        f"{int(n.loc['final2', 'removed']):,}장)은 final_1의 OOF로 골랐으므로 final_1·C1·final_2의 OOF는 서로 독립이 아니다. "
        "남긴 장만으로 매긴 점수에는 선택 편향이 있다.",
        "- **seed 1개:** 모든 실험을 한 번씩만 학습했다. C0·C1·final_1은 증강 난수도 고정하지 않았다"
        + ("(final_summary와 일치)" if seed_note else "") + ". 그래서 위의 미확인 차이들이 재학습 흔들림보다 큰지 판단할 수 없다.",
        f"- **(a)·(b) 우열:** CV는 (b)가 높고({_diff(ft, '(a) − (b)')}), Kaggle은 public·private 모두 (a)가 높다"
        f"({sg(k['Kaggle (a) public'] - k['Kaggle (b) public'], 5)} / {sg(k['Kaggle (a) private'] - k['Kaggle (b) private'], 5)}). 방향이 반대라 우열 미확인.",
        "- **추가 실험의 범위:** 분할 보조와 타일 드롭아웃은 final_2 하나에만 붙여 봤고 Kaggle에는 내지 않았다. "
        f"드롭아웃 B는 fold 4를 끝내지 않아 fold 0-3({n03:,}장)만 비교했다.",
        "- **오차 검토:** radboud 오차 그룹은 노이즈 목록에 든 비율이 높다(노트북 20). 블라인드 평가 결과는 outputs/에 없어 이 노트북에서 읽지 않았고, 오차가 라벨 오류 때문인지는 미확인이다.",
        "- **pytest 간헐 실패:** 노트북 17 때 한 번 실패가 났고 테스트 이름과 원인은 미확인이다. 이후 반복 실행에서는 다시 나타나지 않았다.",
    ])
