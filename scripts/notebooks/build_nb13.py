import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_final2 as e\nsummary, chk = e.load_cl()"

b.NB["13"] = [
    ("md", b.header_md(
        "13. final_2(B1) 5 fold 학습 계획과 channels_last 시험",
        "final_2(제출용 B1)를 final_2용 제거 목록으로 5 fold 학습하는 계획을 세우고, channels_last 1 epoch 속도와 결과값 차이를 확인한다. 학습은 시작하지 않는다.",
        ["포함: fold당·전체 시간 추정, 원본 final_2 설정과 다른 점, channels_last 1 epoch 속도 시험(deterministic 켬 유지, 결과값 차이 확인), wandb 그룹 model2_final2",
         "계획 문서: docs/model2_final2_plan.md",
         "시험은 final_1 설정·fold 0·1 epoch로 했다(증강 결정 전이라 final_2 증강의 영향을 피하려고). 기본 레이아웃 두 번, channels_last 한 번",
         "학습 코드에는 --config, --remove-list, --out-root, --channels-last, --wandb 옵션을 추가했다(기본값은 이전과 같은 동작)"])),
    ("code", S),
    ("md", "## 1. fold별 장수와 시간 추정\n제거 목록(1,287장)은 학습·검증 양쪽에서 뺀다. 시간은 final_1 fold별 실측 epoch 시간을 장수 비율로 줄여 30 epoch를 곱했고, "
           "channels_last 열은 2절 시험의 속도 비율로 나눴다(추정)."),
    ("code", "display(e.plan_table())"),
    ("md", "## 2. channels_last 1 epoch 시험\n모두 final_1 설정, fold 0(학습 8,492장), seed 1222, deterministic 켬."),
    ("code", "display(summary.round(4))"),
    ("md", "### 그림 1: 1 epoch 시간"),
    ("code", "fig, ax = plt.subplots(figsize=(8, 3.8))\ne.plot_speed(summary, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 2: 1 epoch 검증 loss와 QWK\n기본 레이아웃 두 번의 값이 서로 다르다(증강 난수가 고정되지 않음). 그래서 세 번째 막대의 차이를 channels_last 탓이라고 단정할 수 없다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(14, 4))\ne.plot_metrics(summary, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 같은 가중치·같은 입력에서의 수치 차이\n`scripts/check_channels_last.py`: 학습된 가중치(final_1 fold 0)를 고정하고 검증 60장을 예측했다. 학습 1 step은 같은 배치·같은 dropout seed로 비교했다."),
    ("code", "display(e.check_table(chk))\ndisplay(e.rng_table(chk))"),
    ("md", "## 3. 원본 final_2와 다른 점\n`docs/model2_final2_plan.md` 4절 표. **2026-11-30 정정:** 처음에는 원본 RandomBrightnessContrast가 0~1로 자르지 않는다고 적었으나 틀렸다. 원본도 자른다(0.4.1 functional.py 1237의 `@clipped`). 실제로 다른 것은 "
           "Cutout(원본은 구멍 중심을 가장자리까지 고르고 경계에서 자름; 2.x CoarseDropout은 항상 안쪽)이다. 근거는 albumentations 0.4.1 소스와 2.0.8 설치본이다."),
    ("md", "## 4. 결과 숫자\n"
           "| 항목 | 값 |\n|---|---|\n"
           "| 시험 epoch 시간 기본 / channels_last | 평균 268.8초 / 179.3초 (1.50배) |\n"
           "| 5 fold 추정 기본 / channels_last | 9.3시간 / 6.2시간 |\n"
           "| fp32 로짓 최대 차이 / 등급이 바뀐 슬라이드 | 0.0163 / 60장 중 1장 |\n"
           "| 전역 seed만으로 증강 재현 | 5회 중 0회 (final_1) |"),
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- 같은 seed, deterministic인데도 기본 레이아웃 두 번의 결과가 다르다(검증 loss 0.309 대 0.295, QWK 0.715 대 0.731). 원인은 albumentations 2.x가 `seed=None`일 때 전역 seed를 따르지 않는 것이다. "
           "Model 1 C0·C1과 final_1도 모두 이 상태로 학습됐다.\n"
           "- 지난 보고의 \"C0와 C1 차이의 흔들림은 cudnn deterministic을 끈 탓\"이라는 설명은 불완전했다. 증강 난수의 영향이 섞여 있고, 크기를 나눠 재지 않았다.\n"
           "- channels_last는 1.5배 빠르지만 결과가 비트 단위로 같지는 않다(기울기 상대 차이 5.4%, 로짓 최대 0.016). 1 epoch 결과의 차이는 실행 간 흔들림과 구별되지 않는다(실행 3회).\n"
           "- 원본 0.4.1 Cutout의 구멍 분포가 우리 CoarseDropout과 다르다. Model 1 설정 문서에서 \"동등\"이라고 적은 것은 틀렸다(문서 수정은 승인 후).\n\n"
           "**다음 확인할 것**\n"
           "- 세 결정(증강 대체안 A/B, channels_last, 증강 난수 고정) 뒤 final_2 학습을 시작할지\n"
           "- 증강 난수를 고정한 상태에서 같은 설정 2회로 실행 간 흔들림의 크기를 재 볼지"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
