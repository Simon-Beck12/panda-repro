import sys

import build_nb as b

S = (b.SETUP + "\nimport numpy as np\nfrom IPython.display import Markdown\n"
     "from panda_repro import basic_eda as be\nd = be.load(ROOT)\ns = d['slides']")

LAST = """## 6. 예상과 다른 점, 다음 확인할 것
**예상과 다른 점**
- 기본 EDA는 노트북 01(센터별 ISUP 막대 하나), 04(fold·중복·펜), 22(마스크)에 흩어져 있었다. 피처별 통계와 value_counts를 한곳에 모은 노트북은 이번이 처음이다.
- 파생 피처와 ISUP의 전체 상관이 센터 안에서는 크게 줄어든다. 표 7처럼 전체만 보면 '조직 비율이 높을수록 등급이 높다'고 잘못 읽을 수 있다.
- 센터 안 상관에서 karolinska의 초록 잉크 비율이 ISUP과 음의 상관을 보인다(그림 8). karolinska에는 펜 의심이 거의 없으므로, 실제 잉크가 아니라 염색 색조가 '초록' 규칙(G − R ≥ 20)에 조금 걸린 것으로 보인다(추정).
- 규칙과 다른 라벨(gleason 4+3인데 ISUP 2)이 1장 있다. 학습에서는 라벨 그대로 썼다.
- 마스크 없는 슬라이드는 모두 radboud이고, 그중 ISUP 1이 가장 많다(표 6). 마스크를 쓰는 실험(분할 보조 등)에서는 이 장들이 마스크 손실 없이 학습된다.

**다음 확인할 것**
- 센터를 맞춘 뒤(센터 안에서) 파생 피처만으로 ISUP을 얼마나 맞히는지: 간단한 트리 모델 OOF QWK로 '이미지 없이 얻을 수 있는 점수'의 하한을 재기 (GPU 불필요)
- 중복 그룹에 같은 환자가 실제로 들어 있는지는 확인할 방법이 없다. 그룹 크기별 라벨 일치율을 보면 간접 확인 가능(추정)"""

b.NB["28"] = [
    ("md", b.header_md(
        "28. 기본 EDA: 피처별 통계, value_counts, 라벨 분포",
        "학습 표(train.csv)와 슬라이드마다 뽑아 둔 파생 피처의 기본 통계, 값 분포, 라벨 분포를 한곳에 정리한다.",
        ["피처별 통계치, 피처별 value_counts, 라벨 분포, 기타 기본 시각화",
         "새 학습·GPU 없음. data/의 표와 1~2단계 목록, outputs/mask_eda/mask_stats.csv(노트북 22)만 읽는다. TIFF는 파일 크기(os.stat)만 읽고 픽셀은 읽지 않는다",
         "코드는 src/panda_repro/basic_eda.py, 노트북은 import와 표·그림만"])),
    ("code", S),
    ("md", "## 0. 결론\n아래 숫자는 모두 코드가 파일에서 읽어 채웠다."),
    ("code", "display(Markdown(be.conclusion_md(d)))"),

    ("md", "## 1. 파일과 열\n"
           "### 표 1: 대회가 준 표 파일\n"
           "test.csv는 3장뿐이다. 실제 테스트 슬라이드(대회 설명 기준 약 1,000장)는 Kaggle 서버에서 제출할 때만 보인다."),
    ("code", "display(be.file_overview(d))"),
    ("md", "### 표 2: train.csv 열 요약 (자료형, 결측, 고유값 수)\n"
           "대회가 준 원래 피처는 이 4개가 전부다. 예측 대상은 isup_grade이고, gleason_score는 테스트에 없다(라벨을 다르게 적은 것일 뿐이라 입력으로 쓸 수 없음)."),
    ("code", "display(be.column_overview(d['train']))"),
    ("md", "### 표 3: 파생 피처 사전\n"
           "원래 열이 4개뿐이라, 1~2단계에서 슬라이드마다 뽑아 둔 값을 붙여 함께 본다. 모델 입력으로 쓴 것은 아니고 데이터를 이해하기 위한 값이다. "
           "마스크 두 값은 마스크가 없는 100장이 결측이고, 암 비율은 조직이 0인 마스크 4장도 결측이다."),
    ("code", "display(be.feature_dictionary(s))"),

    ("md", "## 2. 범주형 피처 value_counts\n"
           "### 그림 1: data_provider, isup_grade, gleason_score 값별 장수\n"
           "**무엇을 보는 그림인가:** 원래 범주형 열 3개의 값 분포.\n"
           "**읽는 법:** 막대 위 숫자는 장수다. Gleason 점수는 많은 순서로 놓았다."),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={'width_ratios': [1, 2, 3.2]})\n"
             "be.plot_value_counts(s, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 표 4: value_counts (전체와 센터별, 장수와 비율)"),
    ("code", "for col, order in [('data_provider', be.PROV), ('isup_grade', be.ISUP), ('gleason_score', None),\n"
             "                   ('primary', None), ('secondary', None)]:\n"
             "    print(f'--- {col}'); display(be.value_counts_table(s, col, order))"),
    ("md", "primary·secondary는 gleason_score를 '+'로 나눈 주 패턴과 부 패턴이다(`negative`는 0으로 둠)."),
    ("md", "### 표 5: 확인용 표시(마스크 유무, 제외, 조직 적음, 중복 그룹, 펜 의심)\n"
           "마스크 유무는 노트북 22, 제외·조직 적음·중복 그룹·펜 의심은 노트북 04에서 만든 목록이다. 학습에서 뺀 것은 '학습 제외' 1장뿐이다."),
    ("code", "display(be.flag_table(s))\nprint('--- pen_color'); display(be.value_counts_table(s, 'pen_color'))"),

    ("md", "## 3. 라벨 분포\n"
           "### 그림 2: 센터별 ISUP 분포 (왼쪽 장수, 오른쪽 센터 안 비율)\n"
           "**무엇을 보는 그림인가:** 두 센터의 등급 분포가 얼마나 다른지.\n"
           "**읽는 법:** 오른쪽 숫자는 각 센터 안에서의 % 다(센터마다 합이 100)."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))\nbe.plot_isup_by_provider(s, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 3: Gleason 점수 × ISUP 장수 (센터별)\n"
           "**무엇을 보는 그림인가:** 라벨 두 개(gleason_score, isup_grade)가 대회 규칙대로 대응하는지.\n"
           "**읽는 법:** 칸 숫자는 장수, 색은 장수의 로그다. 빨간 테두리 칸은 규칙(예: 4+3 → 3)과 다른 조합이다. "
           "ISUP 4는 4+4, 3+5, 5+3 세 가지, ISUP 5는 4+5, 5+4, 5+5 세 가지 조합에서 온다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)\nbe.plot_gleason_isup(s, axes)\n"
             "axes[1].tick_params(labelleft=False)\nplt.tight_layout(); plt.show()\n"
             "print('규칙과 다른 라벨:'); display(be.label_rule_check(s))\ndisplay(be.notation_table(s))"),
    ("md", "### 표 6: 마스크 없는 슬라이드의 센터 × ISUP"),
    ("code", "display(be.missing_mask_table(s))"),
    ("md", "### 그림 4: fold별 ISUP 비율 (센터별)\n"
           "**무엇을 보는 그림인가:** 5-fold 분할이 센터와 등급 비율을 고르게 나눴는지(노트북 04에서 고정한 분할).\n"
           "**읽는 법:** 막대 하나가 fold 하나이고, 칸 길이가 그 fold 안 ISUP 비율이다. 진할수록 높은 등급."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(14, 3.6))\nbe.plot_fold_balance(s, axes)\nplt.tight_layout(); plt.show()"),

    ("md", "## 4. 수치형 피처 통계\n"
           "### 표 7: 수치형 피처 describe (전체)\n"
           "왜도가 크면(> 1) 오른쪽 꼬리가 긴 분포다. '0 비율'은 값이 정확히 0인 장의 비율이다."),
    ("code", "st = be.numeric_stats(s)\ndisplay(st.round(4))"),
    ("md", "### 표 8: 센터별 describe"),
    ("code", "display(be.numeric_stats(s, by='data_provider').round(4))"),
    ("md", "### 표 9: 센터별 중앙값과 비 (radboud / karolinska)"),
    ("code", "display(be.provider_gap(s).round(3))"),
    ("md", "### 그림 5: 수치형 피처 분포 (센터별)\n"
           "**무엇을 보는 그림인가:** 각 피처의 모양과 두 센터의 차이.\n"
           "**읽는 법:** 선은 센터별 밀도 히스토그램(면적 1로 맞춤), 점선은 중앙값이다. 꼬리가 긴 피처는 x축이 로그이고, 로그 축에서는 0 값을 뺐다(제목에 장수)."),
    ("code", "fig, axes = plt.subplots(3, 3, figsize=(15, 10))\nbe.plot_hists(s, axes.ravel())\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 6: level 1 크기 (너비 × 높이, 센터별, 무작위 3,000장)\n"
           "**무엇을 보는 그림인가:** 두 센터 슬라이드의 모양 차이. radboud는 세로로 긴 슬라이드가 많다.\n"
           "**읽는 법:** 점 하나가 슬라이드 하나다. 잘 보이게 seed 0으로 3,000장만 그렸다."),
    ("code", "fig, ax = plt.subplots(figsize=(8, 6))\nbe.plot_shape(s, ax)\nplt.tight_layout(); plt.show()"),

    ("md", "## 5. 피처와 라벨의 관계\n"
           "### 그림 7: ISUP별 피처 중앙값과 사분위 범위 (센터별)\n"
           "**무엇을 보는 그림인가:** 등급이 올라갈 때 각 피처가 어떻게 바뀌는지, 그 변화가 센터 차이보다 큰지.\n"
           "**읽는 법:** 점은 중앙값, 세로선은 25~75% 범위다. 두 센터를 옆으로 조금 밀어 그렸다. 잉크 비율만 y축이 로그다."),
    ("code", "fig, axes = plt.subplots(3, 3, figsize=(15, 10))\nbe.plot_by_isup(s, axes.ravel())\n"
             "for ax in axes[-1]: ax.set_xlabel('ISUP 등급')\nplt.tight_layout(); plt.show()"),
    ("md", "### 표 10: 센터 × ISUP별 중앙값"),
    ("code", "display(be.median_by_isup(s))"),
    ("md", "### 그림 8: 피처와 ISUP의 Spearman 상관 (전체와 센터별)\n"
           "**무엇을 보는 그림인가:** 각 피처가 등급과 얼마나 같이 움직이는지. 전체에서 본 상관이 센터 안에서도 남는지.\n"
           "**읽는 법:** 빨강은 피처가 클수록 등급이 높음, 파랑은 반대. 전체 열과 센터 열의 부호나 크기가 다르면, 전체 상관은 센터 차이에서 온 것이다(추정). "
           "마스크 두 값은 병리의가 칠한 라벨 정보라 테스트에 없다."),
    ("code", "rho = be.spearman_with_isup(s)\nfig, ax = plt.subplots(figsize=(7.5, 7))\nbe.plot_spearman(rho, ax)\n"
             "plt.tight_layout(); plt.show()\ndisplay(rho.round(3))"),
    ("md", LAST),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
