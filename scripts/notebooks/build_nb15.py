import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_kaggle as e\ns = e.load()"

b.NB["15"] = [
    ("md", b.header_md(
        "15. Kaggle late submission 계획과 추론 코드 로컬 검증",
        "원본 submitted_notebook과 같은 구성으로 (a), (b) 두 제출을 만들 추론 코드를 쓰고, 학습 슬라이드 100장에서 타일과 모델 값이 기존 OOF와 같은지 로컬로 확인한다. 업로드와 제출은 하지 않는다.",
        ["final_2 fold는 원본 번호 1·4·5에 맞춰 우리 0·3·4 (OOF나 LB 점수로 고르지 않음)",
         "TTA 12개 유지. 8개 계산은 Kaggle 실측이 6시간에 가까울 때만 다시 묻는다",
         "추론 코드는 새 파일, 핵심 코드 파일은 고치지 않음. 학습 슬라이드 100장으로 로컬 검증",
         "비교 기준은 원본 제출 노트북 public 0.894 / private 0.939",
         "업로드하지 않고 검증이 끝나면 멈춰서 보고"])),
    ("code", S),
    ("md", "## 1. 입력\n학습 슬라이드 100장(기관 × ISUP에 고르게, seed 42, 제외 슬라이드 뺌). 추론 코드는 `src/panda_repro/kaggle_infer.py`(numpy·torch·timm·tifffile만 쓰는 단독 파일), 검증은 `scripts/verify_kaggle_infer.py`다."),
    ("code", "display(s['sample'].groupby(['provider', 'isup']).size().unstack())\ndisplay(s['sample'].groupby('fold').size().to_frame('장수').T)"),
    ("md", "## 2. 계획: 두 제출의 구성\n**비교 기준은 원본 제출 노트북(재현판) public 0.894 / private 0.939**다(원본 README 7절). 0.904 / 0.940은 대회 최종 제출 점수라 기준으로 쓰지 않는다."),
    ("code", "display(e.structure_table())\ndisplay(e.weights_table())"),
    ("md", "### 원본과 조건이 다른 점\n"
           "- fold 분할이 다르다(folds.csv). 원본 fold 1·4·5는 LB가 좋은 fold를 고른 것이고, 우리 0·3·4는 번호만 맞춘 것이다.\n"
           "- 모델은 timm B0/B1이고 가중치는 우리가 학습한 것이다. C0·C1은 증강 난수 미고정, 모두 1회 학습이다.\n"
           "- 타일은 TIFF level 1을 한 번 읽어 모자이크 4개를 만든다(원본은 모델·모드마다 다시 읽음). fold 0은 한 번만 계산한다. 둘 다 값은 같다.\n"
           "- 순서: 로컬 검증(이번) → 비공개 업로드(승인 필요) → Kaggle에서 학습 첫 17장으로 환경·시간 확인 → (a), (b) 제출. 점수를 보고 구성을 바꾸지 않는다."),
    ("md", "## 3. 검증 결과\n통과 기준은 실행 전에 정했다: 픽셀 차이 0, 모드별 값 차이 1e-3 이하, 등급 변화 0. "
           "값 비교는 슬라이드마다 **그 슬라이드를 학습하지 않은 fold 모델**의 값을 기존 OOF와 비교한 것이다. 표의 2e-7 크기는 새 값(float32)과 CSV에서 읽은 OOF(float64)를 비교해 생긴 반올림이고, 두 값을 CSV에 저장한 자릿수로 비교하면 차이가 0이다(그림 2 제목)."),
    ("code", "print('전체 통과:', s['summary']['passed'])\ndisplay(e.check_table(s))"),
    ("md", "### 그림 1: 새 추론 코드의 타일과 학습에 쓴 타일"),
    ("code", "e.show_mosaics(s, plt)"),
    ("md", "### 그림 2: 새 추론 값과 기존 OOF 값"),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))\ne.plot_values(s, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 3: 두 조각(GPU 2장 흉내)으로 나눴을 때의 값 차이\n"
           "값이 달라진 것은 조각마다 **마지막 배치의 2장**뿐이고 Model 1에서만 달라졌다(최대 4.8e-4, 등급 변화 0). 50장은 4로 나누어떨어지지 않아 마지막 배치가 2장이다. "
           "배치 크기에 따라 GPU 계산의 반올림이 달라지는 것으로 보이지만 원인을 따로 확인하지는 않았다."),
    ("code", "d = e.shard_diff(s)\nfig, ax = plt.subplots(figsize=(11, 4))\ne.plot_shard(d, ax)\nplt.tight_layout(); plt.show()\ndisplay(d[(d.diff_m1 > 0) | (d.diff_m2 > 0)])"),
    ("md", "## 4. 시간\n5090 실측과, T4가 6~10배 느리다는 **가정**으로 계산한 추정이다(테스트 1,000장 가정, 타일 만들기와 모델 읽기 포함). "
           "T4 2장은 1장의 절반으로 가정했다. Kaggle에서 재기 전에는 확정할 수 없다. GPU 제한 6시간은 오래된 대회 페이지 기준이다."),
    ("code", "fig, ax = plt.subplots(figsize=(10, 2.8))\ne.plot_time(s, ax)\nplt.tight_layout(); plt.show()\ndisplay(e.time_table(s))"),
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- 타일은 100장 × 4가지 모두 픽셀까지 같다. 값은 C0·C1·final_2의 두 모드 모두 최대 2.3e-7 차이(자료형 반올림, 저장한 자릿수로는 0)이고, 등급이 바뀐 슬라이드는 없다.\n"
           "- 조각으로 나누면 마지막 배치의 Model 1 값이 최대 4.8e-4 달라진다(그림 3). 기준 1e-3 안이고 등급은 같지만, 값이 반올림 경계에 아주 가까운 슬라이드는 등급이 바뀔 수도 있다.\n"
           "- 1장에 걸리는 시간이 계획 때의 추정(1.57초)보다 조금 길다. 타일 만들기와 모델 읽기를 포함했기 때문으로 보인다.\n\n"
           "**확인하지 못한 것**\n"
           "- Kaggle 환경(Python 3.13, timm·tifffile·imagecodecs 버전, GPU 종류)에서의 동작과 시간\n"
           "- 테스트 슬라이드 장수, 지금도 late submission을 받는지\n"
           "- 이 100장은 학습 슬라이드라 점수를 예상하는 데 쓸 수 없다(동작 확인용)\n\n"
           "**다음 확인할 것**\n"
           "- 비공개 업로드(승인 필요)와 Kaggle에서의 학습 첫 17장 시험 실행"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
