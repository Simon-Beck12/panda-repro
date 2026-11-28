"""Helpers for notebook 07 (Model 1 settings, Dataset throughput, 1-epoch smoke run). Visualization only."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from panda_repro.cache import open_cache
from panda_repro.dataset import load_index, to_model_input, train_transform
from panda_repro.report import project_root, shrink

ROOT = project_root()
OUT = ROOT / "outputs"
GPU_AMP_IMG_S = 73.3  # docs/gpu_check.json (fp16 AMP, batch 4) for reference


def config_table() -> pd.DataFrame:
    """The comparison table of docs/model1_train_config.md as a DataFrame."""
    lines = (ROOT / "docs" / "model1_train_config.md").read_text().splitlines()
    rows = [l for l in lines if l.startswith("|")]
    split = lambda r: [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))]
    head = split(rows[0])
    body = [[re.sub(r"\*\*|`", "", c) for c in split(r)] for r in rows[2:]]
    return pd.DataFrame(body, columns=head)


def diff_counts(t: pd.DataFrame) -> pd.Series:
    return t["차이"].str.extract(r"^(같음|동등|승인됨|확정 차이|필수 차이[^:]*|–)")[0].fillna("기타").value_counts()


def load_bench():
    """Dataset throughput before (float32 items) and after (uint8 items + GPU mixup), plus diagnoses."""
    before = pd.read_csv(OUT / "bench_dataset.csv").assign(Dataset="float32 출력 (이전)")
    after = pd.read_csv(OUT / "bench_dataset_uint8.csv").assign(Dataset="uint8 출력 + GPU mixup")
    bench = pd.concat([before, after], ignore_index=True)
    diag = pd.read_csv(OUT / "diag_dataset.csv")
    ipc = pd.read_csv(OUT / "diag_dataset_ipc.csv")
    return bench, diag, ipc


def bench_table(bench) -> pd.DataFrame:
    t = bench.pivot_table(index="workers", columns="Dataset", values="img_per_s")
    t["배수"] = (t["uint8 출력 + GPU mixup"] / t["float32 출력 (이전)"]).round(2)
    return t


def plot_bench(bench, ax, gpu_line: float | None = None):
    t = bench.pivot_table(index="workers", columns="Dataset", values="img_per_s")
    x = np.arange(len(t.index)); w = 0.38
    for k, (col, c) in enumerate(zip(["float32 출력 (이전)", "uint8 출력 + GPU mixup"], ["#DD8452", "#4C72B0"])):
        ax.bar(x + (k - 0.5) * w, t[col], w, color=c, label=col)
        for xi, v in zip(x, t[col]):
            ax.text(xi + (k - 0.5) * w, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    if gpu_line:
        ax.axhline(gpu_line, color="red", ls="--", lw=1.2, label=f"fp32 GPU 처리량 (대기 제외) {gpu_line:.1f} img/s")
    ax.set_xticks(x); ax.set_xticklabels([f"{w_} workers" for w_ in t.index])
    ax.set_ylabel("img/s"); ax.set_title("Dataset 처리량 (memmap + 전처리 + 증강 + mixup, 배치 3)")
    ax.legend(fontsize=8)


def gpu_compare(log) -> pd.DataFrame:
    """1-2 GPU check (AMP) next to the fp32 smoke-run throughput."""
    info = json.loads((ROOT / "docs" / "gpu_check.json").read_text())
    r = log.iloc[-1]
    return pd.DataFrame([
        ("1-2 GPU 확인", "timm efficientnet_b0 (무작위 초기화)", "AMP fp16 + GradScaler, channels_last", 4,
         info["train_img_per_s"]["4"], "합성 입력, 데이터 로딩 없음"),
        ("1-2 GPU 확인", "timm efficientnet_b0 (무작위 초기화)", "AMP fp16 + GradScaler, channels_last", 1,
         info["train_img_per_s"]["1"], "합성 입력, 데이터 로딩 없음"),
        ("07 1 epoch", "tf_efficientnet_b0.aa_in1k + Linear", "fp32, model.eval() 학습", 3,
         r.gpu_img_per_s, "Dataset 대기 시간을 뺀 값"),
        ("07 1 epoch", "tf_efficientnet_b0.aa_in1k + Linear", "fp32, model.eval() 학습", 3,
         r.train_img_per_s, "Dataset 대기 포함 실제 학습 속도"),
    ], columns=["측정", "모델", "정밀도", "배치", "img/s", "비고"])


def show_augment(plt, k: int = 0, n_aug: int = 3, seed: int = 0):
    """Raw mosaic, model input before augmentation (BGR, inverted) and n_aug augmented samples."""
    idx = load_index(ROOT / "data" / "cache")
    r = idx.iloc[k]
    raw = np.asarray(open_cache(ROOT / "data" / "cache", 0)[int(r.row)])
    inp = to_model_input(raw)
    tf = train_transform()
    np.random.seed(seed)
    import random
    random.seed(seed)
    augs = [tf(image=inp)["image"] for _ in range(n_aug)]
    fig, ax = plt.subplots(1, 2 + n_aug, figsize=(4 * (2 + n_aug), 4.6))
    panels = [(raw, f"캐시 원본 (RGB)\n{r.image_id[:8]} ISUP {r.isup}"),
              (inp[..., ::-1], "모델 입력: BGR, 255 − x\n(보기 위해 채널만 RGB로)")]
    panels += [(a[..., ::-1], f"증강 예시 {i + 1}\n(반전된 상태, 채널만 RGB로)") for i, a in enumerate(augs)]
    for a, (img, title) in zip(ax, panels):
        a.imshow(shrink(img, 512)[0]); a.set_title(title, fontsize=9); a.axis("off")
    plt.tight_layout(); plt.show()


def load_run(name: str):
    d = OUT / "model1" / name
    return (json.loads((d / "config.json").read_text()), pd.read_csv(d / "log.csv"),
            pd.read_csv(d / "oof.csv"), pd.read_csv(d / "gpu.csv"))


def plot_gpu(gpu, ax):
    ax.plot(gpu.t_s / 60, gpu.util_pct, lw=0.8, color="#4C72B0")
    ax.set_xlabel("시간 (분)"); ax.set_ylabel("GPU 사용률 (%)"); ax.set_ylim(0, 105)
    ax2 = ax.twinx()
    ax2.plot(gpu.t_s / 60, gpu.mem_mb / 1024, lw=0.8, color="#DD8452")
    ax2.set_ylabel("GPU 메모리 (GiB)", color="#DD8452")
    ax.set_title(f"1 epoch 동안 GPU 사용률 (평균 {gpu.util_pct.mean():.0f}%)")


def confusion(oof) -> pd.DataFrame:
    t = pd.crosstab(oof.isup, oof.pred, rownames=["정답 ISUP"], colnames=["예측"])
    return t.reindex(index=range(6), columns=range(6), fill_value=0)


def plot_confusion(oof, ax):
    t = confusion(oof)
    ax.imshow(t.values, cmap="Blues")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, int(t.values[i, j]), ha="center", va="center", fontsize=8,
                    color="w" if t.values[i, j] > t.values.max() / 2 else "k")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xlabel("예측 ISUP"); ax.set_ylabel("정답 ISUP"); ax.set_title("검증 fold 0 혼동 행렬 (1 epoch)")
