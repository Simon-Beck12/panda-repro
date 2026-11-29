import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_c1 as e\nc1_all, c0, removed, abc, per_fold, logs1, logs0 = e.load()"

b.NB["12"] = [
    ("md", b.header_md(
        "12. C1: 노이즈 제거 목록으로 Model 1(B0) 재학습",
        "B1(final_1) OOF로 만든 Model 1용 제거 목록(gap > 1.6, 440장)을 빼고 B0를 원본 설정 그대로 5 fold 재학습해, C0(원래 라벨)와 비교한다.",
        ["설정은 C0와 같음: B0, 256×36 mode 0 캐시, folds.csv, 20 epoch, fp32, seed 42, 배치 3, cudnn deterministic 끔(C0와 같은 조건, 사용자 결정)",
         "제거 목록: outputs/model2/noise_removed_model1_thresh16.csv (기준 1.6 그대로). 빠진 슬라이드는 학습·검증 양쪽에서 제외",
         "tmux c1에서 fold 0~4 차례로 학습(scripts/run_folds_c1.sh, 감시 스크립트, wandb 기록). 결과는 outputs/model1_c1/",
         "QWK 세 가지: (a) C1 남은 10,175장 (b) C1 전체 10,615장(빠진 슬라이드도 원래 라벨로 채점) (c) C0 OOF 남은 10,175장, 기관별도",
         "그림: 기관별 |라벨 − B0 C0 OOF 예측| 분포, 기관별 ISUP 분포. C1 (a)가 C0 (c)보다 낮으면 멈춤"])),
    ("code", S),
    ("md", "## 1. 입력: 제거된 슬라이드\nB1 OOF 기준으로 빠진 440장이다. 예측은 모두 epoch 20 모델, mode 0, TTA 없음, fp32의 sigmoid 합을 반올림한 값이다."),
    ("code", "display(e.removed_summary(c0))"),
    ("md", "### 그림 1: 기관별 |라벨 − B0 C0 OOF 예측| 분포\nB1 OOF로 고른 제거 슬라이드(빨강)가 B0 C0 예측에서도 오차가 큰 쪽에 몰려 있는지 본다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))\ne.plot_gap_c0(c0, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 2: 기관별 ISUP 분포 (전체, 제거된 슬라이드, 남은 슬라이드)"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))\ne.plot_isup_by_provider(c0, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "## 2. 학습 경과\nfold별 마지막 epoch 검증 QWK다. C0는 원래 검증 세트 전체, C1은 제거 후 검증 세트라서 서로 다른 세트에서 잰 값이다."),
    ("code", "display(e.fold_compare(logs1, logs0))"),
    ("md", "## 3. QWK 세 가지 비교 (전체·karolinska·radboud × a·b·c)\n"
           "- (a) C1, 남은 10,175장: 재학습 모델을 제거 후 세트에서 채점\n"
           "- (b) C1, 전체 10,615장: 빠진 440장도 C1 모델로 예측해 원래 라벨로 채점\n"
           "- (c) C0, 남은 10,175장: 재학습 없이 C0 OOF를 같은 세트에서 다시 채점\n\n"
           "(a)와 (c)는 같은 슬라이드 집합이라 재학습 효과를 직접 비교한다. (b)는 원래 라벨 전체 기준 점수다."),
    ("code", "display(abc.round(4))\ndisplay(per_fold.round(4))"),
    ("md", "### 그림 3: C1 OOF 혼동 행렬 (전체 10,615장)"),
    ("code", "fig, ax = plt.subplots(figsize=(5.8, 5.2))\ne.plot_confusion(c1_all, ax)\nax.set_title('C1 OOF (전체 10,615장)')\nplt.tight_layout(); plt.show()"),
    ("md", "### 3-2. 원본 추론 방식(mode 0·2 평균 + TTA 12)으로 다시 비교\n"
           "재학습 없이 같은 가중치(각 fold epoch 20)로 원본 제출 노트북처럼 다시 예측했다: mode 0과 mode 2 모자이크, "
           "각각 TTA 12가지(좌우·상하 뒤집기 × 0·90·180° 회전)의 로짓 평균 → sigmoid 합 → 두 mode 평균, fp32, 기본 반올림 경계. "
           "결과는 새 파일 `oof_tta_all_10615.csv`, `qwk_abc_tta.csv`이고 기존 OOF는 그대로다."),
    ("code", "c0t, c1t, abc_t = e.load_tta()\ndisplay(e.abc_compare(abc, abc_t))"),
    ("md", "### 그림 4: 추론 방식별 a·b·c QWK (전체)"),
    ("code", "fig, ax = plt.subplots(figsize=(9, 4))\ne.plot_abc(abc, abc_t, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "## 4. 결과 숫자"),
    ("code", "t = abc.set_index('평가')\ndisplay(pd.DataFrame([\n"
             "    ('(a) C1 남은 10,175장 전체 / k / r', ' / '.join(f'{v:.4f}' for v in t.iloc[0][['전체', 'karolinska', 'radboud']])),\n"
             "    ('(b) C1 전체 10,615장 전체 / k / r', ' / '.join(f'{v:.4f}' for v in t.iloc[1][['전체', 'karolinska', 'radboud']])),\n"
             "    ('(c) C0 남은 10,175장 전체 / k / r', ' / '.join(f'{v:.4f}' for v in t.iloc[2][['전체', 'karolinska', 'radboud']])),\n"
             "    ('(a) − (c) 전체', f\"{t.iloc[0]['전체'] - t.iloc[2]['전체']:+.4f}\"),\n"
             "    ('C1 총 학습 시간', f\"{logs1.epoch_s.sum() / 3600:.2f}시간\"),\n"
             "    ('TTA (a) / (b) / (c) 전체', ' / '.join(f'{v:.4f}' for v in abc_t['전체'])),\n"
             "    ('TTA (a) − (c) 전체 / k / r', ' / '.join(f'{abc_t.iloc[0][c] - abc_t.iloc[2][c]:+.4f}' for c in ['전체', 'karolinska', 'radboud'])),\n"
             "], columns=['항목', '값']))"),
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\n**예상과 다른 점**\n- 재학습 효과는 거의 없다. 같은 10,175장에서 C1 (a) 0.9222, C0 (c) 0.9213으로 차이가 +0.0009다. radboud는 오히려 (a) 0.8996 < (c) 0.9002(−0.0006)이고, karolinska는 +0.0031이다. 원래 라벨 전체 기준으로도 C1 (b) 0.8866, C0 0.8871로 같다.\n- fold별 검증 QWK가 C0 0.878~0.893에서 C1 0.915~0.928로 크게 오른 것처럼 보이는 이유는 검증 세트에서 어려운 440장이 빠졌기 때문이다. C0 OOF도 같은 세트에서 채점하면 0.921이다.\n- B1 OOF로 고른 440장은 B0 C0 예측에서도 오차가 크다(|라벨 − 예측| 중앙값 1.78, 남은 슬라이드 0.17. 251장은 C0 오차도 1.6 초과). 두 모델이 같이 틀리는 슬라이드라서, 빼고 학습해도 남은 슬라이드 예측은 거의 그대로다.\n- 빠진 440장만 보면 QWK가 C1 0.144, C0 0.123으로 둘 다 매우 낮다.\n- 다시 계산한 C1 예측과 학습 중 저장한 예측의 차이가 fold에 따라 최대 2.9e-4다. cudnn deterministic을 끈 상태(C0와 같은 조건)라 생기는 실행 간 미세 차이다.\n\n- 원본 추론 방식(mode 0·2 평균 + TTA 12)으로 다시 예측하면 모든 값이 0.005~0.009 오른다. 그래도 재학습 효과는 작다: (a) 0.9287 vs (c) 0.9269 (+0.0018; karolinska +0.0028, radboud +0.0019). 원래 라벨 전체 기준 (b) 0.8933 vs C0 0.8925 (+0.0008).\n- TTA를 넣으면 radboud도 C1이 C0보다 높아진다(TTA 없이는 −0.0006). 차이가 0.002 안팎이라 실행 간 흔들림과 구별하기 어려운 크기다.\n\n**다음 확인할 것**\n- final_2(B1)를 final_2용 목록으로 학습하고 Model 1과 앙상블했을 때의 점수"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
