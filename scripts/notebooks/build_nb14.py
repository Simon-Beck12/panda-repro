import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_f2 as e\nchk = e.load_check()"

b.NB["14"] = [
    ("md", b.header_md(
        "14. final_2 증강 구현·재현성 확인, 5 fold 학습 결과",
        "(1~4절, 2026-11-30) final_2 증강을 원본 0.4.1과 같게 구현하고 난수를 고정한 뒤, 같은 seed로 1 epoch를 두 번 돌려 결과가 같은지 확인한다. "
        "(5~8절, 2026-12-01 추가) final_2 5 fold × 30 epoch 학습과 fp32 OOF 결과를 final_1과 같은 슬라이드로 비교한다.",
        ["승인: 대체안 A(밝기·대비, Cutout을 원본과 같게 GPU float로), channels_last 끔, final_2부터 증강 난수 고정",
         "증강 구현과 테스트, 같은 seed로 1 epoch 두 번, B1 wandb 10 step 시험",
         "experiment_log의 C1 결론을 '증강 난수 미고정으로 효과 미확인'으로 고침",
         "오류가 나면 멈춤(노트북 그림 코드만 예외). 내려받은 외부 소스는 읽기만 하고 실행하지 않음",
         "(추가) final_2 fold 0~4 30 epoch 학습, fp32 OOF(2 mode × TTA 12)를 이 노트북에 추가",
         "(추가) 표와 선택 편향 설명, C0 기준 비교를 '결과 확인 후 추가 분석'으로 표시, OOF에서 빠진 슬라이드의 id와 이유"])),
    ("code", S),
    ("md", "## 1. 입력\nfold 0, final_2 제거 목록(1,287장)을 뺀 학습 7,467장 / 검증 1,861장. 설정은 `scripts/train_m2.py --config final2`(seed 1222, 배치 6 × 누적 2, AMP fp16, deterministic 켬, channels_last 끔)."),
    ("code", "print(chk['a']); print(chk['b'])"),
    ("md", "## 2. 증강\n워커는 Transpose·뒤집기·ShiftScaleRotate를 uint8 반전 이미지에 적용하고, 밝기·대비와 Cutout의 매개변수만 뽑아 넘긴다. "
           "GPU가 `/255` 뒤 원본 순서(밝기·대비 → 0~1로 자르기 → Cutout)로 적용한다. 수식은 테스트에서 0.4.1 식과 비교했다(최대 절대차 1e-6 이하, CPU·CUDA).\n\n"
           "**정정:** 앞선 계획에서 원본 밝기·대비가 0~1로 자르지 않는다고 적었으나 틀렸다. 원본도 자른다(`@clipped`, functional.py 25–32, 1237)."),
    ("md", "### 그림 1: 증강 예시 (위: 워커의 기하 증강 뒤, 아래: GPU 증강 뒤. 보기 쉽게 다시 반전했다)"),
    ("code", "e.show_augment(plt)"),
    ("md", "### 그림 2: Cutout 구멍 분포\n원본 0.4.1은 구멍 중심을 가장자리까지 고르고 경계에서 자른다. 2.x CoarseDropout은 구멍이 항상 안쪽이라 가장자리가 덜 가려진다(각 300회)."),
    ("code", "new, old = e.hole_maps()\nfig, axes = plt.subplots(1, 3, figsize=(16, 4.6))\ne.plot_holes(new, old, axes)\nplt.tight_layout(); plt.show()\ndisplay(e.edge_table(new, old))"),
    ("md", "## 3. 같은 seed로 1 epoch 두 번"),
    ("code", "display(e.metric_table(chk))\ndisplay(e.equality_table(chk))"),
    ("md", "## 4. 결과 숫자: 시간"),
    ("code", "display(e.time_table(chk))"),
    ("md", "## 5. 5 fold 학습\nfold 0~4를 30 epoch씩 tmux에서 차례로 학습했다(seed 1222, 워커 4개, wandb 그룹 model2_final2). 5개 모두 정상 종료(exit 0), 감시 이상 없음, GPU 최고 74℃. "
           "fold 0 epoch 1의 loss와 QWK는 3절의 재현성 시험과 같았다."),
    ("code", "s = e.load_summary()\ndisplay(e.run_table())"),
    ("md", "### 그림 3: 학습 곡선"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))\ne.plot_curves(axes)\nplt.tight_layout(); plt.show()"),
    ("md", "## 6. OOF 비교: final_2와 final_1\n"
           "두 OOF 모두 fp32, mode 0·2 평균 × TTA 12, 임계값 0.5…4.5, 원래 라벨(train.csv)이다. 5 fold를 합쳐 한 번에 QWK를 계산했다. "
           "구간은 슬라이드 부트스트랩 1,000회이고 phash 그룹은 무시했다. 표는 `scripts/f2_summary.py`가 만들었다.\n\n"
           "### 이 표를 읽을 때: 선택 편향\n"
           "- **남은 장(9,328)은 final_1에 유리하다.** final_1 OOF의 오차가 기준보다 작은 슬라이드만 남겼기 때문이다. "
           "그래서 final_1이 남은 장에서 2등급 이상 틀린 슬라이드는 정의상 0장이다(아래 오차 표). 이 표의 차이를 final_2의 성능 하락으로 볼 수 없다.\n"
           "- **제거한 장(1,287)은 final_1에 불리하다.** final_1이 크게 틀린 슬라이드만 모은 것이다. 이 표의 차이를 final_2의 개선으로 볼 수 없다.\n"
           "- **전체(10,615)는 슬라이드를 고르지 않았다.** 다만 제거 목록에 든 슬라이드의 원래 라벨에는 잡음이 많을 수 있다. "
           "final_1은 증강 난수를 고정하지 않았고 두 모델 모두 1회씩만 학습했다. 증강과 라벨이 함께 바뀌어 둘의 효과를 나눌 수도 없다.\n"
           "- final_2가 배운 라벨도 final_1 OOF로 골랐으므로 두 모델의 OOF는 서로 독립이 아니다."),
    ("code", "display(e.show_table(s['qwk_vs_final1']))\ndisplay(e.show_table(s['qwk_per_fold']))"),
    ("md", "### 그림 4: 같은 슬라이드로 비교한 QWK 차이"),
    ("code", "fig, ax = plt.subplots(figsize=(12, 5))\ne.plot_diff(s, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 5: 얼마나 크게 틀렸나\nQWK는 오차의 제곱에 벌점을 준다. 전체에서 final_2는 1등급 틀린 장이 줄었지만 2등급 이상 틀린 장이 늘었다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))\ne.plot_errors(s, axes)\nplt.tight_layout(); plt.show()\ndisplay(s['error_table'].round(4))"),
    ("md", "## 7. 결과 확인 후 추가 분석 (사후 분석): Model 1 기준으로 고른 슬라이드\n"
           "**6절의 결과를 본 뒤에 한 분석이다.** 처음부터 계획한 비교가 아니므로 결론의 근거로 쓰지 않는다. "
           "final_1 대신 Model 1 OOF의 오차에 final_2 목록과 같은 기관·등급별 기준을 적용해 슬라이드를 골랐다. 해 본 세 가지를 모두 적는다.\n"
           "- C0(원래 라벨로 학습한 Model 1) 두 행이 C1보다 공정하지만, 이것도 독립적인 정답은 아니다.\n"
           "- C1은 final_1 OOF로 440장을 뺀 라벨로 학습했으므로 final_2와 성향이 비슷해 final_2에 유리할 수 있다(참고용)."),
    ("code", "display(e.show_table(s['qwk_posthoc']))"),
    ("md", "## 8. OOF에서 빠진 슬라이드\ntrain.csv 10,616장 중 OOF는 10,615장이다. 빠진 1장은 오류가 아니라 `data/exclude.csv`로 처음부터 제외한 슬라이드이고, final_1 OOF에도 없다."),
    ("code", "display(s['missing_slides'])"),
    ("md", "## 9. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점 (5 fold 결과)**\n"
           "- 전체 10,615장 QWK는 final_2 0.8968, final_1 0.9011(−0.0043, 95% 구간 [−0.0093, +0.0007])로 **우열 미확인**이다. karolinska는 +0.0042(구간이 0을 포함), radboud는 −0.0094(구간이 0 아래)다.\n"
           "- 남은 9,328장의 −0.0156은 선택 편향 때문에 성능 하락의 근거가 아니다(6절).\n"
           "- 전체 정답률(0.718 → 0.733)과 평균 절대 오차(0.396 → 0.382)는 final_2가 나은데 QWK는 낮다. 전체에서 2등급 이상 틀린 장이 504장에서 565장으로 늘었다.\n"
           "- C0 기준 추가 분석에서는 final_2가 +0.0031~+0.0043 높았다. 결과를 본 뒤에 한 분석이라 참고로만 쓴다.\n\n"
           "**예상과 다른 점 (증강 구현, 2026-11-30)**\n"
           "- 밝기·대비에 대한 앞선 설명이 틀렸다(2절 정정). 구현은 원본대로 자르기를 포함한다.\n"
           "- 두 번의 결과가 지표, 로짓, 가중치까지 모두 같다. 증강 난수를 고정하기 전에는 같은 seed로도 검증 loss가 0.295~0.309로 달랐다(노트북 13). "
           "다만 이 확인은 fold 0, 1 epoch, 워커 4개 조건이다. 워커 수를 바꾸면 난수 배정이 달라진다.\n"
           "- 1 epoch 검증 QWK 0.805는 잡음 슬라이드를 뺀 검증 세트 값이라 final_1 1 epoch(0.715, 0.731)과 비교할 수 없다.\n\n"
           "**다음 확인할 것**\n"
           "- 원본처럼 Model 1과 final_2를 0.5:0.5로 평균했을 때의 OOF QWK(재학습 없이 계산 가능)\n"
           "- radboud에서 final_2가 2등급 이상 틀린 슬라이드를 눈으로 확인\n"
           "- C0·C1·final_1은 난수를 고정하지 않은 상태의 결과라는 점을 비교할 때 함께 적기"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
