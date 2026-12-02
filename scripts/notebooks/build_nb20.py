import sys

import build_nb as b

S = b.SETUP + "\nfrom IPython.display import Image\nfrom panda_repro import eda_review as e\ns = e.load()"

b.NB["20"] = [
    ("md", b.header_md(
        "20. radboud final_2 OOF 2등급 이상 오차 415장: 자동 지표와 블라인드 눈 평가 화면",
        "final_2가 2등급 이상 틀린 radboud 슬라이드를 조직 양, 펜 자국, 흐림, 라벨 의심 정도로 살펴볼 준비를 한다. 판정은 하지 않는다.",
        ["8칸의 실제 장수를 먼저 확인하고 6장 미만 칸은 전부 넣는다",
         "대조군은 '오차 0'으로 통일하고 흐림 기준도 같은 대조군에서 정한다",
         "눈 평가 화면은 블라인드: 라벨·예측·노이즈 여부를 숨기고 오차 표본과 대조군을 섞은 순서(seed 42), 정답 대응표는 별도 파일",
         "마스크 없는 슬라이드는 라벨 의심 지표를 빈칸으로 둔다",
         "학습·추론·제출·모델 변경 없음, 핵심 코드 수정 없음, 기존 결과를 덮어쓰지 않음. 커밋 전에 멈춤"])),
    ("code", S),
    ("md", "## 1. 입력과 표본\n"
           "- **오차 그룹:** radboud 5,160장 중 final_2 OOF(fp32, mode 0·2, TTA 12)가 라벨과 2등급 이상 다른 415장.\n"
           "- **대조군:** radboud 중 final_2 OOF가 라벨과 같은(오차 0) 3,437장.\n"
           "- **표본:** 방향 × 라벨 ISUP 8칸에서 6장씩(6장 미만이면 전부), 대조군은 ISUP 0~5에서 4장씩, seed 42. 아래처럼 8칸 모두 6장 이상이라 전부 6장씩 뽑았다.\n"
           "- 기준(흐림 하위 5%, 펜 0.05, 마스크 패턴 5%)은 지표를 계산하기 전에 정했다. 계산은 `scripts/review_rad.py`, 규칙은 `src/panda_repro/review_rad.py` 첫머리에 있다."),
    ("code", "display(e.cell_table(s))"),
    ("md", "## 2. 눈 평가 화면 (블라인드, 72장)\n"
           "**평가를 마칠 때까지 3절과 `outputs/review_rad/answer_key.csv`, `data/review_rad/all_415/`는 열지 않는다.** "
           "오차 표본 48장과 대조군 24장이 섞여 있고, 번호(R01~R72)만 보인다. 평가는 `outputs/review_rad/ratings_template.csv`에 적는다 "
           "(조직 양: 적음/보통/많음, 펜: 없음/있음/암 부위 가림, 흐림: 없음/일부/심함, 라벨 의심: 0/1/2, 메모).\n\n"
           "한 줄: **왼쪽** 조직 부분을 잘라 낸 썸네일(level 2), **가운데** 마스크 겹침(회색 간질, 초록 양성 상피, 노랑 Gleason 3, 주황 4, 빨강 5), "
           "**오른쪽** 모델이 본 192px × 64칸 모자이크(mode 0). 큰 그림은 `data/review_rad/blind/R01.jpg`(칸마다 512px)."),
    ("code", "for jpg in e.blind_jpegs():\n    display(Image(data=jpg, format='jpeg'))"),
    ("md", "## 3. 자동 지표 (오차 그룹 415장 대 대조군 3,437장)\n"
           "마스크로 추정한 ISUP은 라벨과 같은 주석 과정에서 나온 값이라 독립적인 정답이 아니다. 참고 지표로만 본다. 마스크 없는 슬라이드(오차 14장, 대조군 70장)는 빈칸이다."),
    ("code", "display(e.summary_table(s))"),
    ("code", "display(e.error_split_table(s))"),
    ("md", "### 그림 1: 조직 비율, 흐림 점수, 잉크 비율의 누적 분포"),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\ne.plot_dists(s, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 2: 라벨 ISUP과 마스크로 추정한 ISUP"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))\ne.plot_mask_vs_label(s, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "## 4. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- 마스크로 추정한 ISUP이 라벨과 같은 비율이 오차 그룹 48.9%, 대조군 84.5%다. 오차 그룹의 마스크 있는 401장 중 88장(21.9%)은 마스크가 라벨보다 예측에 가깝다. 대조군은 예측이 라벨과 같아 이 비율이 정의상 0%다.\n"
           "- 오차 그룹의 73.0%는 final_1이 이미 라벨 잡음으로 골라 final_2 학습에서 뺀 슬라이드다(대조군 5.4%).\n"
           "- 조직 비율 중앙값은 두 그룹이 거의 같고(0.152 대 0.151), 펜 의심 비율도 비슷하다(11.6% 대 11.1%). 조직 적음(7.5% 대 3.8%)과 흐림(7.2% 대 5.0%)은 오차 그룹에서 조금 높다. 구간은 계산하지 않았다.\n\n"
           "**주의**\n"
           "- 마스크 겹침 색은 주석자가 표시한 Gleason 패턴이라 라벨을 간접적으로 드러낸다. 블라인드는 라벨·예측·노이즈 여부의 숨김까지만이다.\n"
           "- 썸네일은 level 2를 512px로 줄인 것이라 가는 생검 조직은 작게 보인다. 흐림은 모델이 본 모자이크로 쟀다.\n\n"
           "**다음 확인할 것**\n- 사용자가 72장을 블라인드로 평가한 뒤 정답 대응표와 맞춰 본다"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
