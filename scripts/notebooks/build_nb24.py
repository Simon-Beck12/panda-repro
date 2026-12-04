import sys

import build_nb as b

S = (b.SETUP + "\nfrom panda_repro import seg_eval as se\nd = se.load(ROOT)")

b.NB["24"] = [
    ("md", b.header_md(
        "24. final_2에 48×48 분할 보조 출력을 더하면 OOF QWK가 오르는가",
        "final_2(B1) 학습에 48×48 칸마다 배경·정상·암을 맞히는 보조 출력을 더해 5 fold를 다시 학습하고, 분류 출력의 OOF QWK를 final_2와 같은 슬라이드에서 비교한다.",
        ["기준선은 기존 final_2 OOF다. 설정은 final_2와 같다(seed 1222, 같은 제거 목록, 30 epoch, batch 6, grad_acc 2, AMP, cudnn deterministic)",
         "손실 = 기존 분류 손실 + 0.2 × 분할 손실(cross entropy). 0.2는 고정한다",
         "출력층은 B1 특징 지도(48×48) 위의 1×1 conv이고, 센터마다 하나씩(radboud, karolinska) 둔다",
         "정답 지도는 노트북 23의 aug_mask_viz.py 함수로 만든 48×48 통일 마스크(0 배경, 1 정상, 2 암)다",
         "ignore: 마스크 없는 슬라이드 전체, Cutout이 가린 칸(칸의 50% 이상, 내가 정한 기준), 이미지는 조직(칸 평균 픽셀 < 240)인데 마스크가 0인 칸",
         "검증과 OOF는 분류 출력만 쓴다. 추론은 final_2와 같다(mode 0 + 2, TTA 12, fp32)",
         "final_2 대비 paired 부트스트랩 95% 구간(전체, karolinska, radboud). 앙상블 (a)의 final_2를 바꿔 넣은 OOF QWK도 계산한다"])),
    ("code", S),
    ("md", "## 1. 무엇을 돌렸나\n"
           "- 학습: `scripts/run_seg_all.sh` → fold 0~4마다 `scripts/train_m2seg.py`(감시 프로그램 `watch_train.py` 동시 실행) → `scripts/oof_m2seg.py`.\n"
           "- 비교: `scripts/seg_summary.py`(OOF 표, 구간, 곡선). 분할 출력 자체의 확인: `scripts/seg_head_eval.py`(지시에 없던 보조 확인).\n"
           "- 결과: `outputs/model2_seg/`. 가중치(`model_latest.pth`)는 커밋하지 않는다.\n"
           "- 학습 전 확인: 같은 설정으로 fold 0을 1 epoch씩 두 번 돌렸고, 로그·OOF·가중치 517개 텐서가 모두 같았다(아래 표)."),
    ("code", "display(pd.Series({k: v for k, v in d['repro'].items() if not isinstance(v, (dict, list))}, name='값').to_frame())"),
    ("md", "## 2. OOF QWK\n"
           "### 표 1: OOF QWK [95% 구간], 10,615장 전체\n"
           "모든 OOF는 fp32, mode 0 + 2 평균, TTA 12, 임계값 0.5…4.5, 원래 train.csv 라벨이고, 5 fold를 합쳐 한 번에 채점했다. "
           "앙상블은 0.5 × C1 + 0.5 × Model 2(OOF 값)다. 구간은 슬라이드 부트스트랩 1,000회(seed 0)이고, 모든 모델을 같은 재표본에서 채점했다(paired). "
           "final_2와 (a)의 값은 노트북 14의 `outputs/ensemble/qwk_table.csv`와 같다."),
    ("code", "display(se.main_score_table(d['qwk_table']))"),
    ("md", "### 표 2: QWK 차이 [95% 구간]\n"
           "'남은 장'은 final_2 제거 목록(1,287장)에 없는 9,328장, '제거한 장'은 그 1,287장이다. 두 모델 모두 제거한 장으로는 학습·검증하지 않았다. "
           "남은 장·제거한 장으로 나눈 비교는 지시에 없던 추가 분석이다."),
    ("code", "display(se.main_diff_table(d['diff_table']))"),
    ("md", "### 그림 1: QWK 차이와 95% 구간 (왼쪽 10,615장 전체, 오른쪽 남은 9,328장)\n"
           "**무엇을 보는 그림인가:** 분할 보조를 더한 모델이 final_2보다, 그리고 그 모델을 넣은 앙상블 (a')이 (a)보다 OOF QWK가 높은지 본다.\n"
           "**읽는 법:** 점이 0보다 오른쪽이면 분할 보조 쪽이 높다. 막대가 0을 걸치면 이 표본 크기에서는 차이를 확인할 수 없다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharex=True)\n"
             "se.plot_diffs(d['diff_table'], axes[0], '전체')\nse.plot_diffs(d['diff_table'], axes[1], '남은 장')\n"
             "plt.tight_layout(); plt.show()"),
    ("md", "### 그림 2: fold별 OOF QWK 차이\n"
           "**무엇을 보는 그림인가:** 차이가 한두 fold에서만 나오는지, 여러 fold에 고르게 나오는지 본다.\n"
           "**읽는 법:** 막대가 0보다 위면 그 fold에서 분할 보조가 높다. fold마다 약 2,120장이다."),
    ("code", "fig, ax = plt.subplots(figsize=(8, 3.8))\nse.plot_folds(d['qwk_per_fold'], ax)\nplt.tight_layout(); plt.show()\n"
             "display(d['qwk_per_fold'].pivot(index='fold', columns='provider', values='diff').round(4)[['전체', 'karolinska', 'radboud']]"
             ".rename_axis(columns='QWK 차이 (분할 보조 − final_2)'))"),
    ("md", "### 표 3: 오차 크기와 등급이 바뀐 슬라이드\n"
           "첫 표는 10,615장 전체에서 오차 1등급, 2등급 이상, 정확도, 원값 MAE다. 둘째 표는 final_2에서 분할 보조로 바꿨을 때 예측 등급이 바뀐 슬라이드 수다."),
    ("code", "q = d['qwk_table']\n"
             "display(q[(q.slides == '전체')].pivot(index='model', columns='provider', values=['n_err1', 'n_err2plus', 'accuracy', 'mae_raw'])"
             ".loc[list(se.NAMES.values())].round(4))\n"
             "display(d['change_table'].rename(columns={'provider': '센터', 'n': '장수', 'n_changed': '등급 바뀜', 'n_closer': '라벨에 가까워짐',\n"
             "    'n_farther': '멀어짐', 'n_same_dist': '거리 같음', 'raw_corr': '원값 상관', 'mean_raw_S_minus_F2': '원값 평균 차'}).round(4))"),
    ("md", "## 3. 학습 과정\n"
           "### 그림 3: epoch별 검증 QWK, 학습 분류 손실, 학습 분할 손실 (5 fold 평균, 띠 = 최소~최대)\n"
           "**무엇을 보는 그림인가:** 보조 손실이 분류 학습을 방해하거나 돕는지, 분할 손실이 줄어드는지 본다.\n"
           "**읽는 법:** 검증 QWK는 학습 중 기록이라 mode 0, TTA 없음, 제거 목록을 뺀 검증 장 기준이다(OOF와 다름). 학습 손실은 증강이 들어간 학습 데이터의 epoch 평균이다."),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))\nse.plot_curves(d['curves'], axes)\nplt.tight_layout(); plt.show()\n"
             "c = d['curves']\n"
             "display(c[c.epoch == 30].pivot(index='fold', columns='model', values='qwk').round(4).rename_axis(columns='30 epoch 검증 QWK'))\n"
             "display(c.groupby('model').agg(epoch_s_mean=('epoch_s', 'mean'), total_h=('epoch_s', lambda v: v.sum() / 3600),\n"
             "    max_alloc_gb=('max_alloc_gb', 'max')).round(2))\n"
             "print('분할 손실에 들어간 칸 비율 (epoch 평균의 범위):', c[c.model == 'S'].seg_counted_cell_frac.agg(['min', 'max']).round(4).to_dict())"),
    ("md", "## 4. 분할 출력은 제대로 학습됐나 (보조 확인, 지시에 없음)\n"
           "`scripts/seg_head_eval.py`: fold마다 그 fold 모델로 검증 슬라이드(OOF와 같은 장)를 mode 0, TTA 없음, fp32로 돌리고 슬라이드 센터의 출력층을 썼다. "
           "정답은 학습과 같은 48×48 지도이고, 조직인데 마스크가 0인 칸은 뺐다(검증에는 Cutout이 없다).\n\n"
           "### 표 4: 칸 단위 재현율·정밀도 (5 fold 합)"),
    ("code", "display(se.seg_metrics_table(d['seg_head_confusion']))"),
    ("md", "### 그림 4: 칸 혼동행렬(위)과 슬라이드별 예측 암 비율(아래)\n"
           "**무엇을 보는 그림인가:** 위는 마스크 칸이 어떤 클래스로 예측됐는지다. 아래는 마스크 없는 슬라이드까지 포함해, 예측 암 칸이 예측 조직 칸에서 차지하는 비율이 라벨 ISUP과 함께 오르는지 본다.\n"
           "**읽는 법:** 위 칸 안의 숫자는 행 기준 비율과 칸 수다. 아래 상자는 사분위, 수염은 1.5 IQR, 바깥 점은 그리지 않았다."),
    ("code", "fig, axes = plt.subplots(2, 2, figsize=(12, 9))\nse.plot_seg_confusion(d['seg_head_confusion'], axes[0])\n"
             "se.plot_cancer_frac(d['seg_head_slides'], axes[1])\nplt.tight_layout(); plt.show()\n"
             "s = d['seg_head_slides'].assign(frac=lambda x: x.pred_cancer / (x.pred_benign + x.pred_cancer).clip(lower=1))\n"
             "display(s.groupby(['provider', 'isup']).frac.median().unstack().round(3).rename_axis(index='센터', columns='예측 암 비율 중앙값 / ISUP'))"),
    ("md", "### 그림 5: 예시 지도 (fold 0 검증, 센터 × ISUP 0·3·5, 마스크 있는 장 중 image_id 순 첫 장)\n"
           "**무엇을 보는 그림인가:** 분할 출력이 마스크와 비슷한 자리를 암으로 보는지 눈으로 확인한다.\n"
           "**읽는 법:** 초록 정상, 빨강 암. 둘째 열의 회색 칸은 손실에서 뺀 칸(조직인데 마스크 0)이다. 넷째 열은 암 확률(검정 0, 밝을수록 1)이다. 모자이크는 256×256으로 줄였다."),
    ("code", "fig = plt.figure(figsize=(11, 17))\nse.plot_seg_examples(d['examples'], fig)\nplt.tight_layout(); plt.show()"),
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- 10,615장 전체에서 분할 보조는 final_2보다 OOF QWK가 +0.0024 높지만, 95% 구간 [−0.0011, +0.0057]이 0을 걸친다. 이 표본 크기로는 오른다고 확인하지 못했다.\n"
           "- 센터별로 다르다. karolinska는 +0.0000 [−0.0037, +0.0039]로 차이가 없고, radboud는 +0.0044 [−0.0013, +0.0099]다.\n"
           "- 앙상블 (a')(C1 + 분할 보조)은 0.9050으로 (a) 0.9035보다 +0.0015 [−0.0004, +0.0032] 높다. 이것도 구간이 0을 걸친다.\n"
           "- 학습 중 검증 QWK(노이즈 제거 뒤 검증 장, mode 0, TTA 없음)는 30 epoch에서 5 fold 모두 분할 보조가 높다(평균 0.9519 대 0.9466). "
           "추가 분석인 남은 9,328장 OOF도 +0.0037 [+0.0013, +0.0060], radboud만 +0.0068 [+0.0024, +0.0114]로 구간이 0보다 위다.\n"
           "- 반대로 제거한 1,287장에서는 −0.0132 [−0.0376, +0.0104]다. 라벨이 의심되는 장에서는 라벨과 덜 맞는 방향이다(추정, 구간이 0을 걸침). 그래서 전체 차이가 남은 장보다 작다.\n"
           "- fold별 전체 차이는 3 fold에서 +0.004 안팎, 2 fold에서 −0.0004·−0.0009다. karolinska는 fold 2·3에서 −0.005·−0.008이다.\n"
           "- 분할 출력은 칸 단위로 꽤 맞는다(암 재현율 0.78 / 0.77, 정밀도 0.92 / 0.80, karolinska / radboud). radboud는 예측 암 비율 중앙값이 ISUP 2~5에서 0.12~0.14로 거의 같다. "
           "radboud 마스크가 샘 단위로 칠해져 있어서로 보인다(추정, 노트북 23의 암 타일 속 암 비율 0.19와 같은 방향).\n"
           "- 학습 시간은 final_2와 비슷했다(epoch 평균 223.5초 대 228.9초). 보조 출력층의 계산은 작다.\n\n"
           "**다음 확인할 것**\n"
           "- 차이가 seed에 따른 흔들림보다 큰지: final_2와 분할 보조를 다른 seed로 한 번씩 더 학습해 비교할지\n"
           "- 남은 장과 제거한 장에서 방향이 반대인 이유: 제거한 장에서 분할 보조의 예측이 마스크 ISUP 쪽으로 움직였는지\n"
           "- (a')를 Kaggle 제출 후보로 둘지(이번 작업에서는 제출하지 않음)"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
