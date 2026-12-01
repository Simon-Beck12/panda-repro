import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_kaggle as e\ns = e.load17()"

b.NB["16"] = [
    ("md", b.header_md(
        "16. Kaggle 17장 시험 실행 (T4, 인터넷 끔)",
        "비공개 데이터셋과 비공개 노트북으로 학습 첫 17장을 Kaggle에서 추론해 환경·시간·값을 확인한다. 제출은 하지 않는다.",
        ["가중치 13개와 kaggle_infer.py를 비공개 데이터셋으로 올림(wheel 포함)",
         "비공개 노트북을 T4 ×2, 인터넷 끔으로 실행. 추론은 조각으로 나누지 않고 한 번에",
         "없는 패키지만 wheel로 설치", "17장 실측으로 1,000장 예상 시간 계산",
         "제출하지 않고 멈춰서 보고. 데이터셋·노트북을 공개로 바꾸지 않음. 오류는 직접 고치지 않음"])),
    ("code", S),
    ("md", "## 1. 입력\n데이터셋 `beckpro/panda-repro-infer`(가중치 13개 248.1MB, 추론 파일, wheel 3개), 노트북 `beckpro/panda-repro-test17`. "
           "둘 다 비공개를 확인했다(메타데이터 private true, 로그인 없이 열면 404). 대상은 원본 노트북과 같은 학습 첫 17장(`df_train.loc[:16]`)이다. "
           "노트북 코드는 `scripts/notebooks/build_kaggle_test17.py`, 스테이징은 `scripts/stage_kaggle_dataset.py`, 요약은 `scripts/kaggle_test17_summary.py`."),
    ("code", "display(e.env_table(s))"),
    ("md", "- imagecodecs만 없어서 wheel로 설치했다. timm 1.0.30과 tifffile 2026.10.15는 있는 것을 그대로 썼다(로컬은 timm 1.0.31, tifffile 2026.11.26).\n"
           "- torch는 2.11.0+cu130이다(로컬은 +cu128). GPU는 T4 2장이 잡혔지만 조각으로 나누지 않아 1장만 썼다."),
    ("md", "## 2. 결과: 시간\n예상 시간은 실행이 출력한 초/장에 1,000을 곱하고 한 번만 드는 시간(모델 읽기 등)을 더한 값이다. "
           "17장은 배치 5번뿐이고 첫 배치 준비 시간과 1장짜리 마지막 배치가 섞여 있어 정확도가 낮다. 상한은 17장 전체 시간을 17로 나눠 1,000을 곱한 값이다."),
    ("code", "display(e.times_view(s))"),
    ("md", "### 그림 1: 1,000장 예상 시간"),
    ("code", "fig, ax = plt.subplots(figsize=(10, 3.2))\ne.plot17_time(s, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "## 3. 결과: 값\n같은 17장, 같은 가중치를 로컬 5090과 Kaggle T4에서 돌린 값을 비교한다. 미리 정해 둔 Kaggle 값의 통과 기준은 없다."),
    ("code", "display(e.values_view(s))\ndisplay(s['t17'].slide_diff(s['r'], 'c1').round(4))"),
    ("md", "### 그림 2: 로컬과 Kaggle의 결합값"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))\ne.plot17(s, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "## 4. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- Kaggle T4의 값이 로컬과 완전히 같지는 않다. 모델 하나의 mode별 값은 최대 0.005, 0.5:0.5 결합값은 최대 0.0006 다르다. 등급이 다른 슬라이드는 없다. "
           "GPU 종류, torch(cu130), timm 1.0.30의 차이가 섞여 있고 원인을 나눠 확인하지 않았다. 경계까지 0.0049인 슬라이드가 있어 1,000장에서는 등급이 바뀌는 장이 드물게 있을 수 있다.\n"
           "- T4 1장은 로컬 5090의 약 7.4배 느리다(로컬 1.83초/장). 계획 때의 가정(6~10배) 안이다.\n"
           "- 17장은 학습 슬라이드라 점수로 쓸 수 없다.\n\n"
           "**확인하지 못한 것**\n"
           "- 테스트 장수(1,000장 가정)와 GPU 6시간 제한(오래된 페이지 기준), 지금 late submission을 받는지\n"
           "- 17장보다 큰 규모의 메모리·시간 안정성\n\n"
           "**다음 확인할 것**\n"
           "- 제출용 노트북(테스트 이미지 전체) 구성 승인 여부"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
