import sys

import build_nb as b

RUN = "fold0_seed42_ep1"
S = b.SETUP + f"\nfrom panda_repro import eda_train as e\nRUN = '{RUN}'"

b.NB["07"] = [
    ("md", b.header_md(
        "07. Model 1 (B0) 학습 코드: Dataset 처리량과 1 epoch 시험",
        "원본 Model 1 설정으로 학습 코드를 쓰고, Dataset 처리량과 fold 0 1 epoch 시험 결과를 기록한다. 5 fold 전체 학습은 아직 하지 않는다.",
        ["1~2단계: docs/model1_train_config.md에 원본 설정 표, 원본과 다를 수밖에 없는 항목 3개 → 멈춤 → 사용자가 대체안 승인",
         "대체안: 원래 라벨(노이즈 제거 전), timm tf_efficientnet_b0.aa_in1k(사용자 결정), 원본 npz 대신 mode 0 캐시",
         "3단계: src/panda_repro/dataset.py (excluded 행 제외, 테스트 추가). 테두리가 생기는 증강은 border_mode=cv2.BORDER_REFLECT_101",
         "4단계: num_workers 4·8·12에서 Dataset 처리량(img/s) → 약 40에서 늘지 않음 → 진단: OpenCV 경합 아님, float32 전송이 병목",
         "사용자 승인: Dataset을 uint8 출력으로, mixup은 두 이미지·λ를 넘겨 GPU에서 float32로 섞은 뒤 /255 (원본 순서와 수치 차 ≤ 1e-6 테스트)",
         "1-2의 73 img/s가 fp32인지 AMP인지 확인, Dataset 대기 비율 20% 초과 시 2 epoch 이상 금지",
         "5~6단계: scripts/train.py (fold, seed, epoch 인자, outputs/에 epoch 로그·OOF), fold 0 1 epoch: 시간, GPU 사용률, QWK"])),
    ("code", S),
    ("md", "## 1. 원본 Model 1 설정과 우리 구현\n`docs/model1_train_config.md`의 표를 그대로 읽었다. "
           "'확정 차이' 3개는 원본대로 할 수 없어서 사용자가 대체안을 정한 항목이다."),
    ("code", "t = e.config_table()\ndisplay(e.diff_counts(t).rename('항목 수').to_frame())\n"
             "with pd.option_context('display.max_colwidth', 90):\n    display(t[['항목', '원본 Model 1', '우리 구현(계획)', '차이']])"),
    ("md", "## 2. 입력 데이터\n`data/cache/index.csv`에서 `excluded=True` 1행을 뺀 10,615행을 쓴다. fold 0이 검증, 나머지가 학습이다."),
    ("code", "cfg, log, oof, gpu = e.load_run(RUN)\n"
             "print({k: cfg[k] for k in ['n_train', 'n_valid', 'labels', 'model', 'batch_size', 'num_workers', 'precision', 'train_mode']})\n"
             "display(pd.crosstab(oof.provider, oof.isup, margins=True))"),
    ("md", "### 그림 1: 전처리와 증강 전후\n왼쪽부터 캐시 원본, 모델 입력(BGR로 바꾸고 255 − x로 반전해 배경이 검정), 학습 증강 예시 3개다. "
           "회전·이동으로 생기는 테두리는 검정 채움이 아니라 반사(REFLECT_101)로 채운다. 검은 정사각형들은 Cutout(36개, 128px)이다."),
    ("code", "e.show_augment(plt)"),
    ("md", "## 3. Dataset 처리량\n학습 Dataset(memmap 읽기 → BGR·반전 → 증강 → mixup 30%)을 DataLoader(배치 3)로 읽은 속도다. "
           "설정마다 캐시 파일의 페이지 캐시를 비우고 시작했다. 처음 버전(워커가 float32 텐서를 넘김)은 워커를 늘려도 약 40 img/s에 머물렀다."),
    ("md", "### 진단 1: OpenCV 스레드 경합인가\n워커마다 OpenCV 기본 스레드(전체 코어)와 1스레드를 비교했다. 차이가 없어서 경합이 원인이 아니다."),
    ("code", "bench, diag, ipc = e.load_bench()\ndisplay(diag)"),
    ("md", "### 진단 2: 워커 → 메인 프로세스 전송인가\n같은 처리를 하고 uint8(7MB/장)로 넘기면 float32(28MB/장)보다 64% 빨랐다. 그래서 워커는 uint8을 넘기고, "
           "`/255`와 mixup은 GPU에서 float32로 하도록 바꿨다(원본 순서와 수치 차이 ≤ 1e-6을 `tests/test_dataset.py`로 확인)."),
    ("code", "display(ipc)"),
    ("md", "### 그림 2: 바꾸기 전후 Dataset 처리량\n빨간 선은 1 epoch 시험에서 잰 fp32 GPU 처리량(Dataset 대기 시간 제외)이다. 막대가 선보다 높으면 Dataset이 학습을 늦추지 않는다."),
    ("code", "display(e.bench_table(bench))\nfig, ax = plt.subplots(figsize=(9, 4))\ne.plot_bench(bench, ax, gpu_line=float(log.gpu_img_per_s.iloc[-1]))\nplt.tight_layout(); plt.show()"),
    ("md", "### GPU 처리량: 1-2의 73 img/s(AMP)와 이번 fp32\n1-2의 73.3 img/s는 AMP fp16 + channels_last, 배치 4, 합성 입력으로 잰 값이다. 원본 Model 1은 fp32로 학습했으므로 이번에는 fp32로 잰다."),
    ("code", "display(e.gpu_compare(log))"),
    ("md", "## 4. fold 0 1 epoch 시험 결과\n`uv run python scripts/train.py --fold 0 --seed 42 --epochs 1` → `outputs/model1/fold0_seed42_ep1/`. "
           "epoch 1의 lr은 warmup 시작값 1e-5이므로, QWK는 학습 코드가 도는지 확인하는 용도다."),
    ("code", "display(log.T)\nr = log.iloc[-1]\nprint(f'Dataset 대기 비율 {r.data_wait_pct:.1f}% (기준 20%)')"),
    ("md", "### 그림 3: 1 epoch 동안 GPU 사용률과 메모리"),
    ("code", "fig, ax = plt.subplots(figsize=(10, 3.8))\ne.plot_gpu(gpu, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 4: 검증 fold 0 혼동 행렬"),
    ("code", "fig, ax = plt.subplots(figsize=(5, 4.5))\ne.plot_confusion(oof, ax)\nplt.tight_layout(); plt.show()\n"
             "display(oof.pred.value_counts().sort_index().rename('예측 수').to_frame().T)"),
    ("md", "## 5. 결과 숫자\n(아래 셀에서 계산)"),
    ("code", "r = log.iloc[-1]\nres = pd.DataFrame([\n"
             "    ('Dataset 처리량 4 / 8 / 12 workers, 이전 → uint8 (img/s)', ' / '.join(f'{a:.1f} → {b:.1f}' for a, b in e.bench_table(bench).iloc[:, :2].values)),\n"
             "    ('1 epoch 시간 (학습 + 검증)', f\"{r.epoch_s:.0f}초 ({r.train_s:.0f} + {r.val_s:.0f})\"),\n"
             "    ('학습 처리량 (대기 포함) / fp32 GPU 처리량 (대기 제외)', f\"{r.train_img_per_s:.1f} / {r.gpu_img_per_s:.1f} img/s\"),\n"
             "    ('Dataset 대기 비율 (학습)', f\"{r.data_wait_pct:.1f}%\"),\n"
             "    ('GPU 사용률 평균 / 메모리 최대', f\"{r.gpu_util_mean:.0f}% / {r.gpu_mem_max_mb / 1024:.1f} GiB\"),\n"
             "    ('검증 QWK 전체 / karolinska / radboud', f\"{r.qwk:.4f} / {r.qwk_k:.4f} / {r.qwk_r:.4f}\"),\n"
             "    ('검증 정확도', f\"{r.acc:.1f}%\"),\n"
             "], columns=['항목', '값'])\ndisplay(res)"),
    ("md", "## 6. 예상과 다른 점, 다음 확인할 것\n**예상과 다른 점**\n- 처음 Dataset(워커가 float32를 넘김)은 워커를 4→12로 늘려도 약 40 img/s였다. OpenCV 경합이 아니라 워커→메인 전송량이 병목이었고, uint8 출력으로 바꿔 82.6~106.9 img/s가 됐다.\n- fp32 학습은 34.4 img/s로, 1-2의 AMP 73.3 img/s의 절반 이하다. 이제 Dataset(약 107 img/s)이 아니라 GPU가 속도를 정한다(Dataset 대기 0.4%, GPU 사용률 평균 98%).\n- mixup을 GPU에서 float32로 섞으므로, 원본(섞은 뒤 uint8로 자름)과 픽셀값이 최대 1/255(약 0.0039) 다를 수 있다. 사용자 지시에 따른 차이다.\n- epoch 1은 warmup lr 1e-5라서 예측이 가운데로 몰린다(ISUP 0과 5 예측이 각각 32개, 22개). QWK 0.620은 코드가 학습되는지 확인하는 값이다.\n\n**다음 확인할 것**\n- 원본 설정(20 epoch, fp32)으로 fold 하나는 약 88분(263초 × 20), 5 fold는 약 7.3시간 걸린다고 추정한다. 1시간이 넘으므로 승인 후 시작한다.\n- 노이즈 제거 라벨을 만들 B1(Model 2 구조) 5-fold 학습을 언제 할지"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
