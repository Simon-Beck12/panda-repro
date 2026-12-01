import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_kaggle as e\ns = e.load_scores()"

b.NB["18"] = [
    ("md", b.header_md(
        "18. Kaggle 제출 점수 (a), (b)",
        "(a) C1 + final_2와 (b) C0 + final_2의 public·private 점수를 비교 기준과 나란히 기록한다.",
        ["(a), (b) 순서로 Submit", "점수를 보고 구성을 바꾸지 않음",
         "public·private 점수를 모두 기록하고 비교 기준 public 0.894 / private 0.939와 나란히 표로 보고",
         "제출이 실패하면 다시 내지 않고 멈춰서 보고", "노트북과 데이터셋을 공개로 바꾸지 않음"])),
    ("code", S),
    ("md", "## 1. 입력\n제출 기록은 Kaggle CLI로 읽었다(`scripts/kaggle_scores.py` → `outputs/kaggle_submit/scores.csv`). "
           "두 노트북 모두 버전 1을 한 번씩만 제출했다. 비교 기준은 원본 제출 노트북을 재현한 점수이고(소수 셋째 자리까지만 있음), 대회 최종 점수 0.904/0.940이 아니다."),
    ("code", "display(e.submitted_view(s))"),
    ("md", "## 2. 결과"),
    ("code", "display(e.score_view(s))"),
    ("md", "지표: Kaggle이 채점한 QWK. 등급: 결합값(0.5:0.5)을 np.round. 집계: Kaggle public / private 분할 전체."),
    ("md", "### 그림 1: 기준과 (a), (b)"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(10, 4))\ne.plot_scores(s, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 2: (a)와 (b)의 차이, OOF와 Kaggle"),
    ("code", "fig, ax = plt.subplots(figsize=(7.5, 3.6))\ne.plot_ab_diff(s, ax)\nplt.tight_layout(); plt.show()"),
    ("code", "display(e.oof_vs_kaggle(s))"),
    ("md", "OOF 값은 학습 데이터(라벨 노이즈 포함)이고 fold 모델 하나의 예측이다. Kaggle 값은 테스트 데이터이고 8개 모델의 예측이다. "
           "그래서 OOF와 Kaggle 값의 크기는 직접 비교하지 않는다."),
    ("md", "## 3. 예상과 다른 점, 확인하지 못한 것\n"
           "**예상과 다른 점**\n"
           "- 두 제출 모두 public은 기준보다 조금 높고 private은 기준보다 낮다.\n"
           "- OOF에서는 (b)가 (a)보다 0.0026 높았지만 Kaggle에서는 public·private 모두 (a)가 높다. "
           "OOF 차이의 구간은 0을 포함했고, Kaggle 차이는 구간을 계산할 수 없다. **(a)와 (b)의 우열은 미확인**이다.\n\n"
           "**확인하지 못한 것**\n"
           "- private이 기준보다 낮은 원인. 원본과 다른 조건(timm 가중치, fold 구성, 노이즈 제거 목록, Model 1의 Cutout, fp16 구현)이 있지만 각각의 영향은 재지 않았다.\n"
           "- 점수 차이의 통계적 크기. 테스트 슬라이드별 예측과 라벨, 테스트 장수를 알 수 없다.\n"
           "- 같은 구성을 다시 학습했을 때 점수가 흔들리는 크기. C0·C1·final_1은 증강 난수를 고정하지 않아 같은 seed로도 재현되지 않는다.\n\n"
           "**비공개 확인:** 제출 뒤 노트북 세 개와 데이터셋을 로그인 없이 열면 모두 404이다(2026-12-02 00:48 KST).\n\n"
           "**다음 확인할 것**\n- 재현을 여기서 마칠지, private 차이의 원인을 더 볼지"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
