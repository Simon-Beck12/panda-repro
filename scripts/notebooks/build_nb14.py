import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_f2 as e\nchk = e.load_check()"

b.NB["14"] = [
    ("md", b.header_md(
        "14. final_2 증강 구현과 재현성 확인",
        "final_2 증강을 원본 0.4.1과 같게 구현하고 난수를 고정한 뒤, 같은 seed로 1 epoch를 두 번 돌려 결과가 같은지 확인한다. 5 fold 학습은 시작하지 않는다.",
        ["승인: 대체안 A(밝기·대비, Cutout을 원본과 같게 GPU float로), channels_last 끔, final_2부터 증강 난수 고정",
         "증강 구현과 테스트, 같은 seed로 1 epoch 두 번, B1 wandb 10 step 시험",
         "experiment_log의 C1 결론을 '증강 난수 미고정으로 효과 미확인'으로 고침",
         "오류가 나면 멈춤(노트북 그림 코드만 예외). 내려받은 외부 소스는 읽기만 하고 실행하지 않음"])),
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
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- 밝기·대비에 대한 앞선 설명이 틀렸다(2절 정정). 구현은 원본대로 자르기를 포함한다.\n"
           "- 두 번의 결과가 지표, 로짓, 가중치까지 모두 같다. 증강 난수를 고정하기 전에는 같은 seed로도 검증 loss가 0.295~0.309로 달랐다(노트북 13). "
           "다만 이 확인은 fold 0, 1 epoch, 워커 4개 조건이다. 워커 수를 바꾸면 난수 배정이 달라진다.\n"
           "- 검증 QWK 0.805는 잡음 슬라이드를 뺀 검증 세트 값이라 final_1 1 epoch(0.715, 0.731)과 비교할 수 없다.\n\n"
           "**다음 확인할 것**\n"
           "- final_2 5 fold 학습(승인 필요)\n"
           "- C0·C1·final_1은 난수를 고정하지 않은 상태의 결과라는 점을 비교할 때 함께 적기"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
