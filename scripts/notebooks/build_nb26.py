import sys

import build_nb as b

S = (b.SETUP + "\nimport numpy as np\nfrom panda_repro import drop_debug as dg\nd = dg.load(ROOT)")

CONCLUSION = """## 6. 예상과 다른 점, 다음 확인할 것
**확인 결과 요약**
- 5 구현: 오류를 찾지 못했다. 지운 칸은 기하 증강 전에 정확히 0이고(300장 모두), 같은 seed에서 dropout만 다르다. 최종 학습 이미지의 조직 비율은 final_2 0.62 → A 0.57, B 0.57이다.
- 1 라벨 어긋남: 거의 없다. A가 지우기 한 번에 암 타일을 모두 지우는 비율은 0~2%, radboud 패턴 하나가 사라지는 비율은 0.5~2%다. 모자이크가 조직이 많은 타일을 고르므로 ISUP 1 이상에서는 조직 타일의 29~75%가 암 타일이고, 16장을 지워도 암이 남는다.
- 2 견고성: A는 의도대로 지우기에 조금 강해졌다(조직 16장을 지울 때 QWK −0.0154, final_2 −0.0216). 그러나 OOF 평가 이미지에는 지운 타일이 없으므로 이 견고성은 점수로 이어지지 않는다(추정).
- 2 B는 반대로 무작위 지우기(−0.0267)와 암 타일 지우기(−0.1247)에 final_2보다 약하다. 학습에서 암 타일이 빠지는 경우를 본 적이 없어서, 암 타일 양에 예측을 더 크게 기대도록 배운 것으로 보인다(추정). 조직 16장을 지울 때 원값 평균이 B는 −0.077 내려가 final_2(−0.052)보다 더 내려간다.
- 3 B는 학습 이미지에서 보이는 조직 중 암 비율을 0.07~0.09 올린다(예: karolinska ISUP 2, 0.57 → 0.66). OOF에서 암 비율 ≤0.25인 장은 B − final_2 = −0.016 [−0.041, +0.007]로 방향은 맞지만 구간이 0을 걸친다.
- 4 손해가 가장 뚜렷한 곳은 조직 타일이 31장 이하인 작은 슬라이드(509장)다. B −0.025 [−0.045, −0.008], A −0.018 [−0.039, +0.003]이다. 작은 슬라이드는 학습 때 지우면 조직의 절반 가까이가 사라진다(추정 원인). 그룹이 약 30개라 우연일 가능성도 남는다.
- A는 ISUP 0~3에서 예측 원값이 final_2보다 0.02~0.07 높다(karolinska ISUP 0 정확도 0.954 → 0.933). 학습 때 조직이 적은 이미지에 익숙해져서, 조직이 다 보이는 평가 이미지를 더 높게 보는 것으로 보인다(추정).
- final_2에는 이미 Cutout(128 px 구멍 36개, 확률 0.5)이 있어 조직의 약 21%를 가린다. dropout은 여기에 7~9%를 더 가리는 정도라, 가리기 증강을 더해서 얻을 몫이 작았다(추정).

**다음 확인할 것**
- 평가 때도 dropout을 넣는 TTA(지운 모자이크 여러 장 평균)가 A에서 OOF를 올리는지: 학습은 필요 없고 GPU 1~2시간이다
- 작은 슬라이드만 dropout 수를 줄이는 규칙(예: 조직 타일의 25% 이하)을 쓰면 손해가 사라지는지(재학습 필요)
- 위 해석 중 (추정)은 seed 반복 없이 한 번의 학습에서 나온 것이다"""

b.NB["26"] = [
    ("md", b.header_md(
        "26. 타일 dropout은 왜 OOF QWK를 올리지 못했나 (디버깅)",
        "노트북 25에서 A(무작위 지우기)와 B(암 없는 타일만 지우기)가 final_2보다 OOF QWK를 올리지 못한 이유를 학습 없이 확인한다.",
        ["사용자 지시: 성능이 안 올라도 괜찮다, 왜 안 올랐는지 디버깅한다. 제안한 확인 1~5를 진행한다",
         "1. 라벨-이미지 어긋남: A가 암 타일이나 Gleason 패턴을 통째로 지우는 비율 (600장 표본 시뮬레이션)",
         "2. 견고성: 평가 때 타일을 지웠을 때 final_2 / A / B가 얼마나 떨어지는지 (fold 0–3 가중치, mode 0, TTA 없음)",
         "3. B의 암 비율 변화: 보이는 조직 중 암 타일 비율이 B에서 얼마나 오르는지, 암 비율이 낮은 장에서 손해가 큰지",
         "4. 어디서 손해를 봤나: ISUP, 조직 타일 수, 암 비율, 마스크 유무, fold별 차이",
         "5. 구현 확인: 실제 학습 경로(DropF2Dataset → 기하 증강 → 밝기·대비 + Cutout)를 거친 이미지",
         "학습은 하지 않는다. 비교 OOF는 노트북 25의 fold 0–3(8,493장)이다"])),
    ("code", S),
    ("md", "## 1. 무엇을 돌렸나\n"
           "- `scripts/drop_debug_labels.py`(1, 3): 노트북 23의 600장 표본, mode 0, 장마다 종류별 1,000번 지우기(학습과 같은 `choose_drop`).\n"
           "- `scripts/drop_debug_robust.py`(2): fold 0–3 검증 장 8,493장 × 모델 3개 × 조건 5개, mode 0, TTA 없음, fp32. 지운 타일은 모델끼리 같다.\n"
           "- `scripts/drop_debug_errors.py`(3, 4): 노트북 25의 OOF(`outputs/model2_drop/compare/oof_compare_fold0-3.csv`)를 그룹으로 나눴다. 구간은 paired 부트스트랩 1,000회(seed 0).\n"
           "- `scripts/drop_debug_pipeline.py`(5): fold 0 학습 장 300개를 같은 seed로 final_2 / A / B 경로에 넣었다.\n"
           "- 공통 코드: `src/panda_repro/drop_debug.py`. 결과: `outputs/model2_drop/debug/`."),
    ("md", "## 2. 확인 1: A가 라벨과 어긋난 이미지를 만드나\n"
           "### 그림 1: A의 어긋나는 지우기 비율(왼쪽)과 보이는 조직 중 암 비율(오른쪽)\n"
           "**무엇을 보는 그림인가:** 왼쪽은 A가 지우기 한 번에 암 타일을 모두 지우거나, Gleason 패턴 하나를 통째로 지우거나, 마스크로 계산한 ISUP을 바꾸는 비율이다. "
           "이 비율이 높으면 라벨은 그대로인데 이미지가 다른 등급처럼 보이는 학습 예가 많다는 뜻이다. 오른쪽은 3번 확인이다(B가 암 비율을 얼마나 올리나).\n"
           "**읽는 법:** x축은 센터 앞 세 글자와 라벨 ISUP이다(ISUP 0은 암이 없어 뺐다). 패턴과 마스크 ISUP은 radboud 원본 마스크 값 3/4/5로만 계산했고, "
           "마스크 ISUP 규칙(주 패턴 = 픽셀 최다, 부 패턴 = 나머지 중 가장 높은 패턴)은 내가 정한 근사다. B는 모든 값이 0이라 왼쪽에 그리지 않았다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(16, 4.2))\ndg.plot_label_sim(d['label_sim_summary'], axes)\nplt.tight_layout(); plt.show()\n"
             "display(d['label_sim_summary'].round(3))"),
    ("md", "## 3. 확인 2: 타일 dropout으로 지우기에 강해졌나\n"
           "### 표 1과 그림 2: 평가 때 타일을 지웠을 때 QWK 변화와 예측 원값 변화 (fold 0–3 검증 8,493장, mode 0, TTA 없음)\n"
           "**무엇을 보는 그림인가:** dropout 증강이 의도대로 '타일이 빠져도 같은 등급'을 배웠는지 본다. A·B가 final_2보다 덜 떨어지면 증강 자체는 작동했다는 뜻이다.\n"
           "**읽는 법:** 막대는 같은 모델의 '지우기 없음' 대비 변화다. 지운 수 k는 고정(후보가 적으면 있는 만큼)이고 모델끼리 같은 타일을 지웠다. "
           "'암 타일 16장'은 암 타일을 지우면 예측이 내려가는지 보는 대조 조건이다(마스크 없는 장은 지우지 않음). 지우기 없음의 QWK는 TTA가 없어 OOF보다 낮다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(16, 4))\ndg.plot_robust(d['robust'], axes)\nplt.tight_layout(); plt.show()\n"
             "r = d['robust']\n"
             "display(r.pivot_table(index=['provider', 'model'], columns='cond', values='qwk', sort=False)[list(dg.CONDITIONS)].round(4)"
             ".rename_axis(columns='QWK'))\n"
             "display(r.pivot_table(index=['provider', 'model'], columns='cond', values='mean_shift', sort=False)[list(dg.CONDITIONS)].round(3)"
             ".rename_axis(columns='원값 평균 변화'))\n"
             "display(r[r.provider == '전체'].pivot_table(index='model', columns='cond', values='mean_tiles_erased', sort=False)"
             "[list(dg.CONDITIONS)].round(2).rename_axis(columns='평균 지운 수'))"),
    ("md", "## 4. 확인 3·4: 어디서 손해를 봤나\n"
           "### 그림 3: 조직 타일 수별(왼쪽), 암 비율별(오른쪽) QWK 차이와 95% 구간 (fold 0–3 OOF)\n"
           "**무엇을 보는 그림인가:** 손해가 특정 종류의 슬라이드에 몰려 있는지 본다. 3번 가설(B가 암 비율을 올려 암이 적은 장을 낮게 본다)이 맞다면 오른쪽 '≤0.25'에서 B가 크게 진다.\n"
           "**읽는 법:** 점은 QWK 차이, 막대는 paired 부트스트랩 95% 구간이다. 그룹이 많아(표 2 전체 약 30개) 하나쯤은 우연히 0을 벗어날 수 있다. "
           "조직 타일 수와 암 비율은 mode 0 표 기준이다. 암 비율 '0'에는 ISUP 0이 대부분이다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(15, 4))\ndg.plot_groups(d['error_by_group'], axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 표 2: 그룹별 정확도, 원값 치우침, QWK 차이 [95% 구간]\n"
           "acc = 등급 정확도, bias = 예측 원값 − 라벨 평균. QWK 차이는 라벨 클래스가 2개 이상이고 30장 이상인 그룹만 계산했다."),
    ("code", "g = d['error_by_group']\n"
             "cols = ['by', 'group', 'provider', 'n', 'acc_F2', 'acc_A', 'acc_B', 'bias_F2', 'bias_A', 'bias_B', 'A-F2', 'A-F2_lo', 'A-F2_hi', 'B-F2', 'B-F2_lo', 'B-F2_hi']\n"
             "display(g[g.by != 'isup'][cols].round(3))"),
    ("md", "### 그림 4: ISUP별 예측 치우침 (위)과 혼동행렬 차이 (아래)\n"
           "**무엇을 보는 그림인가:** 위는 모델이 라벨보다 높게(+) 또는 낮게(−) 보는 정도다. 아래는 같은 슬라이드에서 final_2 대신 A나 B를 썼을 때 각 칸의 장수가 얼마나 바뀌었는지다.\n"
           "**읽는 법:** 아래 그림에서 대각선(정답) 칸이 빨강(+)이면 좋아진 것이고, 대각선에서 먼 칸이 빨강이면 큰 오차가 늘어난 것이다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))\ndg.plot_bias(d['error_by_group'], axes)\nplt.tight_layout(); plt.show()\n"
             "fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))\ndg.plot_confusion_diff(d['confusion'], axes)\nplt.tight_layout(); plt.show()"),
    ("md", "## 5. 확인 5: 실제 학습 경로의 이미지\n"
           "### 표 3: 최종 학습 이미지에서 조직 픽셀 비율 (fold 0 학습 장 300개, 같은 seed)\n"
           "조직 픽셀 = 반전 이미지의 RGB 평균 > 15/255(반전 전 평균 < 240). 같은 seed라 mode, 기하 증강, 밝기·대비, Cutout은 세 모델이 같고 dropout만 다르다. "
           "지운 칸이 기하 증강 전에 정확히 0인지(erased_px_ok)도 확인했다."),
    ("code", "p = d['pipeline_items']\n"
             "print('지운 칸이 정확히 0:', bool(p.erased_px_ok_A.all()), bool(p.erased_px_ok_B.all()), f'({len(p)}장)')\n"
             "display(p.groupby('cutout_on')[['tissue_F2', 'tissue_A', 'tissue_B', 'n_drop_A', 'n_drop_B']].agg(['mean']).round(3)"
             ".rename_axis(index='Cutout 켬'))"),
    ("md", "### 그림 5: 같은 seed로 만든 실제 학습 이미지 (fold 0 학습 장, 384×384로 줄임)\n"
           "**무엇을 보는 그림인가:** 지운 타일이 기하 증강(뒤집기, 회전, 이동)과 Cutout을 거친 뒤 어떻게 보이는지, 구현이 의도대로인지 눈으로 확인한다.\n"
           "**읽는 법:** 반전을 되돌려 원래 색으로 그렸다. 흰 사각형 중 192 px 격자 모양(회전으로 기울 수 있음)이 dropout, 작은 128 px 사각형이 Cutout이다."),
    ("code", "fig = plt.figure(figsize=(10, 20))\ndg.plot_pipeline(d['examples'], fig)\nplt.tight_layout(); plt.show()"),
    ("md", CONCLUSION),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
