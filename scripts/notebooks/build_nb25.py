import sys

import build_nb as b

S = (b.SETUP + "\nimport numpy as np\nfrom panda_repro import drop_compare as dc\nd = dc.load(ROOT)")

CONCLUSION = """## 5. 예상과 다른 점, 다음 확인할 것
**예상과 다른 점**
- 두 방식 모두 final_2보다 OOF QWK가 오르지 않았다. fold 0–3(8,493장)에서 A − final_2 = −0.0014 [−0.0051, +0.0018], B − final_2 = −0.0030 [−0.0063, +0.0002], B − A = −0.0016 [−0.0054, +0.0021]이다. 세 구간 모두 0을 걸치지만 B − final_2는 부트스트랩의 96.5%가 0보다 작다.
- 암 없는 타일만 지우는 B가 무작위 A보다 낫다는 결과는 나오지 않았다. 센터별로도 B − final_2는 karolinska −0.0032, radboud −0.0035로 둘 다 음수다.
- A는 5 fold 전체(10,615장)에서도 −0.0016 [−0.0048, +0.0015]로 fold 0–3과 같은 방향이다.
- final_2 제거 목록을 뺀 남은 장에서는 차이가 줄어 A −0.0009, B −0.0014다(추가 분석). 제거한 장(1,014장)은 −0.007~−0.008이지만 구간이 ±0.025로 넓다.
- fold별로 B는 fold 0·1에서 final_2와 거의 같고(−0.0004, +0.0010), fold 2·3에서 −0.008·−0.005다. radboud fold 2·3이 −0.013·−0.009로 가장 크다.
- 학습 중 검증 QWK(30 epoch, fold 0–3 평균)는 final_2 0.9466, A 0.9460, B 0.9462로 거의 같다. A는 학습 손실이 0.075로 final_2 0.055보다 높아 증강이 학습을 어렵게 했지만(추정) 검증 손실은 0.106으로 가장 낮다. 그래도 OOF 등급 QWK는 오르지 않았다.
- A는 원값 평균이 final_2보다 +0.022 높고(예측이 조금 높은 등급 쪽), B는 −0.007이다.

**다음 확인할 것**
- B fold 4를 마저 학습해 5 fold 전체에서 B − final_2를 다시 계산할지(약 2시간 + OOF 9분). 현재 구간으로는 결론이 바뀔 가능성이 낮다(추정)
- 지우는 최대 수 16이 너무 큰지: 0~8 같은 더 약한 설정을 볼지, 아니면 타일 dropout을 접을지
- 차이가 seed에 따른 흔들림보다 큰지(final_2 다른 seed 한 번)"""

b.NB["25"] = [
    ("md", b.header_md(
        "25. final_2에 타일 dropout을 더하면 OOF QWK가 오르는가 (B는 fold 0–3만)",
        "final_2 학습에 모자이크 64장 중 일부 조직 타일을 흰색으로 지우는 증강을 더해 OOF QWK가 오르는지 본다. "
        "무작위로 지우는 A와, 마스크로 암이 없는 타일만 지우는 B를 final_2와 같은 슬라이드에서 비교한다.",
        ["기준선은 기존 final_2 OOF다. 설정은 final_2 그대로다(seed 1222, 같은 제거 목록, 30 epoch, batch 6, grad_acc 2, AMP, cudnn deterministic, 기존 증강과 Cutout 유지). 분할 보조 출력은 넣지 않는다",
         "지우는 수: 이미지마다 0~16장 중 하나를 균등하게 뽑는다. 후보가 그보다 적으면 있는 만큼만 지운다",
         "지울 후보는 조직 타일만이다. A = 조직 타일 중 무작위, B = 조직 타일 중 암 없는 타일. 마스크 없는 104장은 B도 A처럼 조직 타일 중 무작위",
         "지우는 시점: 캐시를 읽고 반전한 직후, 기하 증강 전. 지운 타일은 0(반전 전 흰색)",
         "암 타일·조직 타일 정의는 노트북 23과 같다(level 1 원본 마스크). 마스크 없는 장의 조직은 RGB 타일 평균 < 240",
         "평가는 노트북 24와 같다: OOF QWK 전체 / karolinska / radboud, mode 0 + 2, TTA 12, paired 부트스트랩 1,000회(seed 0). 비교: A 대 final_2, B 대 final_2, B 대 A",
         "변경(사용자 지시, 12월 5일): B의 fold 4는 나중에 하기로 하고 19:01에 학습을 멈췄다. 그래서 세 모델 비교는 fold 0–3의 검증 슬라이드에서만 한다. A 대 final_2는 5 fold 전체도 참고로 남긴다"])),
    ("code", S),
    ("md", "## 1. 무엇을 돌렸나\n"
           "- 학습: `scripts/run_drop_all.sh` → A fold 0~4 → A OOF(`scripts/oof_m2.py`) → B fold 0~3. B fold 4는 1 epoch 도중 SIGTERM으로 멈췄다(`outputs/model2_drop/drop_cancer_free_fold4_seed1222_ep30/`에 남아 있고 이 비교에는 쓰지 않는다).\n"
           "- B OOF: `scripts/oof_m2.py --folds 0 1 2 3` → `outputs/model2_drop/drop_cancer_free_oof_fold0-3.csv`.\n"
           "- 비교: `scripts/drop_summary.py`(`panda_repro/drop_compare.py`) → `outputs/model2_drop/compare/`. 가중치(`model_latest.pth`)는 커밋하지 않는다.\n"
           "- 학습 전 확인: 같은 설정으로 fold 0을 1 epoch씩 두 번 돌렸고, A와 B 모두 로그·OOF·가중치가 같았다(아래 표)."),
    ("code", "display(pd.DataFrame({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (dict, list))} for k, v in d['repro'].items()}))"),
    ("md", "## 2. 지운 타일 예시\n"
           "### 그림 1: 같은 슬라이드에서 A와 B가 지우는 타일 (mode 0, 한 번 뽑은 예)\n"
           "**무엇을 보는 그림인가:** A는 암 타일도 지울 수 있고, B는 암 타일을 남기고 정상 조직 타일만 지우는지 본다. 배경 타일은 둘 다 지우지 않는다.\n"
           "**읽는 법:** 빨간 테두리 = 마스크로 암이 있는 타일, 회색 테두리 = 배경 타일(왼쪽 열), 파란 굵은 테두리 + 흰 칸 = 지운 타일. "
           "A와 B는 같은 난수로 지우는 수 k를 같게 뽑았다. 슬라이드는 센터 × ISUP 2·4에서 마스크가 있고 암 타일이 8~32장인 장 중 image_id 순 첫 장이다. 모자이크는 384×384로 줄였다."),
    ("code", "fig = plt.figure(figsize=(11, 15))\ndc.plot_examples(d['examples'], fig)\nplt.tight_layout(); plt.show()"),
    ("md", "### 표 1: 600장 표본에서 1,000번 뽑았을 때 지운 타일 (노트북 23 표본, 학습 전 확인)\n"
           "mean_erased = 이미지당 평균 지운 수, bg_share = 지운 타일 중 배경 비율(마스크 기준 / 이미지 기준 평균 ≥ 240), cancer_share = 지운 타일 중 암 타일 비율, "
           "slides_fewer_than_16_candidates = 후보가 16장보다 적은 슬라이드 수."),
    ("code", "display(d['sample_summary'].round(3))"),
    ("md", "### 표 2: 마스크 기준 조직과 이미지 기준 조직(평균 < 240)의 일치 (600장 표본, 타일 단위)\n"
           "지울 후보는 마스크 기준 조직 타일이다. radboud는 마스크로는 조직인데 이미지가 흰 타일이 많고, karolinska는 반대다."),
    ("code", "display(d['tissue_check'].round(3))"),
    ("md", "## 3. OOF QWK\n"
           "### 표 3: fold 0–3 검증 슬라이드, OOF QWK [95% 구간]\n"
           "모든 OOF는 fp32, mode 0 + 2 평균, TTA 12, 임계값 0.5…4.5, 원래 train.csv 라벨이고, fold 0–3을 합쳐 한 번에 채점했다. "
           "구간은 슬라이드 부트스트랩 1,000회(seed 0)이고, 모든 모델을 같은 재표본에서 채점했다(paired)."),
    ("code", "display(dc.score_table(d['qwk_table'], 'fold 0-3'))"),
    ("md", "### 표 4: QWK 차이 [95% 구간], fold 0–3\n"
           "'남은 장'은 final_2 제거 목록에 없는 장, '제거한 장'은 그 목록의 장이다. 세 모델 모두 제거한 장으로는 학습·검증하지 않았다. 남은 장·제거한 장 구분은 지시에 없던 추가 분석이다."),
    ("code", "display(dc.diff_table(d['diff_table'], 'fold 0-3'))"),
    ("md", "### 표 5: 참고, A 대 final_2를 5 fold 전체(10,615장)에서"),
    ("code", "display(dc.score_table(d['qwk_table'], 'fold 0-4'))\ndisplay(dc.diff_table(d['diff_table'], 'fold 0-4'))"),
    ("md", "### 그림 2: QWK 차이와 95% 구간 (왼쪽 fold 0–3 전체 슬라이드, 오른쪽 fold 0–3 남은 장)\n"
           "**무엇을 보는 그림인가:** 타일 dropout이 final_2보다 OOF QWK를 올리는지, B가 A보다 나은지 본다.\n"
           "**읽는 법:** 점이 0보다 오른쪽이면 앞쪽 모델이 높다. 속이 찬 점은 final_2 대비, 빈 점은 B − A다. 막대가 0을 걸치면 이 표본 크기에서는 차이를 확인할 수 없다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharex=True)\n"
             "dc.plot_diffs(d['diff_table'], axes[0], 'fold 0-3', '전체')\ndc.plot_diffs(d['diff_table'], axes[1], 'fold 0-3', '남은 장')\n"
             "plt.tight_layout(); plt.show()"),
    ("md", "### 그림 3: fold별 OOF QWK\n"
           "**무엇을 보는 그림인가:** 차이가 한두 fold에서만 나오는지, 여러 fold에 고르게 나오는지 본다.\n"
           "**읽는 법:** fold마다 약 2,120장이다. B는 fold 4가 없다. 세로축은 패널마다 다르다."),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))\ndc.plot_folds(d['qwk_per_fold'], axes)\nplt.tight_layout(); plt.show()\n"
             "f = d['qwk_per_fold']\n"
             "display(f.pivot(index='fold', columns='provider', values=['qwk_F2', 'qwk_A', 'qwk_B']).round(4))"),
    ("md", "### 표 6: 오차 크기와 등급이 바뀐 슬라이드 (fold 0–3)\n"
           "첫 표는 오차 1등급, 2등급 이상, 정확도, 원값 MAE다. 둘째 표는 뒤 모델(b)에서 앞 모델(a)로 바꿨을 때 예측 등급이 바뀐 슬라이드 수다."),
    ("code", "q = d['qwk_table']\n"
             "display(q[(q.scope == 'fold 0-3') & (q.slides == '전체')].pivot(index='model', columns='provider', values=['n_err1', 'n_err2plus', 'accuracy', 'mae_raw'])"
             ".loc[list(dc.NAMES.values())].round(4))\n"
             "display(d['change_table'].rename(columns={'key': '비교 (a-b)', 'provider': '센터', 'n': '장수', 'n_changed': '등급 바뀜', 'n_closer': '라벨에 가까워짐',\n"
             "    'n_farther': '멀어짐', 'n_same_dist': '거리 같음', 'raw_corr': '원값 상관', 'mean_raw_diff': '원값 평균 차 (a − b)'}).round(4))"),
    ("md", "## 4. 학습 과정\n"
           "### 그림 4: epoch별 검증 QWK, 학습 손실, 검증 손실 (fold 0–3 평균, 띠 = 최소~최대)\n"
           "**무엇을 보는 그림인가:** 타일을 지우는 증강이 학습을 늦추거나 과적합을 줄이는지 본다.\n"
           "**읽는 법:** 검증 QWK는 학습 중 기록이라 mode 0, TTA 없음, 제거 목록을 뺀 검증 장 기준이다(OOF와 다름). 학습 손실은 지운 타일과 증강이 들어간 학습 데이터의 epoch 평균이라 세 모델 사이에 그대로 비교되지 않는다."),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))\ndc.plot_curves(d['curves'], axes)\nplt.tight_layout(); plt.show()\n"
             "c = d['curves']\n"
             "display(c[c.epoch == 30].pivot(index='fold', columns='model', values='qwk')[list(dc.NAMES)].round(4).rename_axis(columns='30 epoch 검증 QWK'))\n"
             "display(c.groupby('model').agg(epoch_s_mean=('epoch_s', 'mean'), total_h_4folds=('epoch_s', lambda v: v.sum() / 3600),\n"
             "    max_alloc_gb=('max_alloc_gb', 'max')).loc[list(dc.NAMES)].round(2))"),
    ("md", CONCLUSION),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
