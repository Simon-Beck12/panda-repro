import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_fold as e\ncfg, log, oof, gpu, watch = e.load()"

b.NB["08"] = [
    ("md", b.header_md(
        "08. fold 0 전체 학습 (원본 Model 1 설정, 20 epoch)",
        "원본 Model 1 설정(B0, fp32, 배치 3, 20 epoch에서 저장)으로 fold 0을 끝까지 학습하고 학습 곡선과 검증 결과를 기록한다.",
        ["tmux에서 fold 0만 학습(1시간 넘는 작업 승인). 나머지 fold는 시작하지 않음",
         "docs/model1_train_config.md mixup 행에 GPU float32 mixup 차이(최대 1/255, 사용자 승인) 기록",
         "매 epoch lr, train loss, 검증 loss, QWK(전체·기관별)를 log.csv에 기록",
         "멈춤 기준: epoch 10 이후 검증 QWK < 0.70 또는 loss NaN → scripts/watch_train.py가 감시",
         "이 노트북: 학습 곡선, 혼동 행렬, 기관별 QWK, 예측 분포"])),
    ("code", S),
    ("md", "## 1. 입력과 설정\n학습 8,492장 / 검증 2,123장(fold 0, `excluded` 1장 제외). 라벨은 노이즈 제거 전 원래 라벨이다. "
           "모델은 timm `tf_efficientnet_b0.aa_in1k`, 입력은 mode 0 캐시다."),
    ("code", "print({k: cfg[k] for k in ['model', 'n_train', 'n_valid', 'labels', 'batch_size', 'precision', 'train_mode', 'n_epochs', 'save_epoch']})\n"
             "display(pd.crosstab(oof.provider, oof.isup, margins=True))\nprint(watch)"),
    ("md", "## 2. epoch별 기록 (log.csv)"),
    ("code", "display(log[['epoch', 'lr', 'train_loss', 'val_loss', 'acc', 'qwk', 'qwk_k', 'qwk_r', 'epoch_s', 'gpu_img_per_s', 'data_wait_pct', 'gpu_util_mean']].round(4))"),
    ("md", "### 그림 1: 학습 곡선\ntrain loss는 mixup(30%)이 섞인 라벨 기준이라 검증 loss와 바로 비교하기 어렵다. "
           "원본은 30 epoch 스케줄에서 20 epoch 모델을 썼으므로, lr이 0까지 내려가기 전에 멈춘다."),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))\ne.plot_curves(log, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "## 3. 마지막 epoch(20) 검증 결과\n`oof.csv`는 마지막 epoch의 검증 예측이다(원본도 20 epoch 모델을 사용)."),
    ("md", "### 기관별 QWK"),
    ("code", "display(e.provider_table(oof))"),
    ("md", "### 그림 2: 혼동 행렬"),
    ("code", "fig, ax = plt.subplots(figsize=(5.5, 5))\ne.plot_confusion(oof, ax)\nax.set_title('검증 fold 0 혼동 행렬 (epoch 20)')\nplt.tight_layout(); plt.show()\n"
             "for pv, d in oof.groupby('provider'):\n    print(pv); display(e.confusion(d))"),
    ("md", "### 그림 3: 예측 분포\n왼쪽은 정답 등급별 예측값(sigmoid 합) 분포다. 등급이 잘 나뉘면 색마다 다른 칸에 몰린다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))\ne.plot_pred_dist(oof, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 4: 전체 학습 동안 GPU 사용률과 메모리"),
    ("code", "fig, ax = plt.subplots(figsize=(12, 3.6))\ne.plot_gpu(gpu, ax)\nax.set_title(f'GPU 사용률 (평균 {gpu.util_pct.mean():.0f}%)')\nplt.tight_layout(); plt.show()"),
    ("md", "## 4. 결과 숫자"),
    ("code", "display(e.summary(log))"),
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\n**예상과 다른 점**\n- 검증 QWK는 epoch 20에서 가장 높았다(0.891). lr이 아직 3.1e-5로 남아 있고 곡선도 오르는 중이라, 원본처럼 20 epoch에서 멈추면 덜 학습된 상태일 수 있다. 원본 규칙을 그대로 따랐다.\n- 기관별로 보면 radboud가 karolinska보다 계속 낮다(epoch 20: 0.867 vs 0.888).\n- 5로 예측한 슬라이드 수(194)가 정답 ISUP 5 수(245)보다 적고, 1로 예측한 수(581)는 정답 ISUP 1 수(532)보다 많다. 반올림 경계(0.5, 1.5, …)를 그대로 썼다.\n- epoch마다 QWK가 ±0.01 정도 흔들린다(예: epoch 18 0.886 → 19 0.876 → 20 0.891). fold 하나의 마지막 epoch 값만으로 결론을 내리기는 어렵다.\n- 감시 스크립트를 처음 붙일 때 PID를 잘못 넘겨 1분 동안 감시하지 못했다(학습 프로세스가 아닌 셸 PID). 15:24:22부터 올바른 PID로 감시했고, 멈춤 조건은 한 번도 걸리지 않았다.\n\n**다음 확인할 것**\n- 나머지 fold 1~4 학습(각 약 88분, 합계 약 5.8시간). 5 fold OOF QWK로 원본과 비교\n- 노이즈 제거 라벨(B1 OOF 필요)을 쓰면 radboud QWK가 오르는지"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
