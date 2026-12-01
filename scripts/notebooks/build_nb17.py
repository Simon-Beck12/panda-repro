import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_kaggle as e\ns = e.load_submit()"

b.NB["17"] = [
    ("md", b.header_md(
        "17. 제출용 비공개 노트북 두 개의 샘플 실행",
        "(a) C1 + final_2와 (b) C0 + final_2 제출용 노트북을 만들고, 샘플 실행에서 submission.csv가 만들어지는지까지 확인한다. Submit은 하지 않는다.",
        ["시험 실행과 같은 설정(T4 ×2, 인터넷 끔, 조각 없이 GPU 1장, TTA 12개)을 바꾸지 않음",
         "샘플 테스트로 submission.csv가 만들어지는지까지만 확인", "Submit하지 않고 멈춰서 보고",
         "노트북과 데이터셋을 공개로 바꾸지 않음. 오류는 직접 고치지 않음"])),
    ("code", S),
    ("md", "## 1. 입력\n노트북 `beckpro/panda-repro-sub-a-c1-final2`, `beckpro/panda-repro-sub-b-c0-final2`(빌더 `scripts/notebooks/build_kaggle_submission.py`). "
           "메타데이터는 시험 실행과 같다(id와 이름만 다름). 데이터셋과 추론 파일은 바꾸지 않았다.\n\n"
           "**공개 실행에서 쓰는 이미지:** 공개 대회 데이터에는 test_images가 없고 test.csv는 3행이다. 그래서 원본 노트북처럼 학습 첫 17장을 예측해 submission.csv를 만든다. "
           "test_images가 있으면(숨은 테스트 재실행) test.csv 전체를 예측한다. test.csv가 3행보다 많은데 test_images가 없으면 조용히 넘어가지 않고 오류를 낸다."),
    ("md", "## 2. 결과\n각 노트북이 만든 submission.csv를 노트북 안에서 검사했다(열 이름, 행 수와 순서, 중복, 등급 0~5)."),
    ("code", "display(e.submit_view(s))"),
    ("code", "display(e.grade_view(s))"),
    ("md", "### 그림 1: (a)와 (b)의 값\n이 17장은 학습 슬라이드라 점수로 쓸 수 없다."),
    ("code", "fig, ax = plt.subplots(figsize=(5.4, 5))\ne.plot_a_b(s, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 2: 1,000장 예상 시간"),
    ("code", "fig, ax = plt.subplots(figsize=(7, 4))\ne.plot_submit_time(s, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "## 3. 확인한 것과 확인하지 못한 것\n"
           "**확인한 것**\n"
           "- 두 노트북이 오류 없이 끝나고 submission.csv를 만들었다. 원값 파일과 등급이 시험 실행과 완전히 같다.\n"
           "- test_images가 있는 경로(숨은 테스트)는 로컬에서 가짜 입력 폴더(학습 슬라이드 5장)로 시험해 통과했다(`scripts/dryrun_submission.py`).\n"
           "- 노트북 두 개와 데이터셋은 비공개(로그인 없이 404)이고, 대회 제출 기록은 없다.\n\n"
           "**확인하지 못한 것**\n"
           "- 숨은 테스트로 실제 재실행될 때의 동작과 시간. 저장된 버전의 submission.csv에는 테스트 id가 아니라 학습 첫 17장의 id가 들어 있다(원본도 같은 방식).\n"
           "- 테스트 장수, 6시간 제한, late submission 가능 여부\n\n"
           "**비교 기준:** 원본 제출 노트북 public 0.894 / private 0.939. 점수를 보고 구성을 바꾸지 않는다.\n\n"
           "**다음 확인할 것**\n- Submit 승인 여부와 순서"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
