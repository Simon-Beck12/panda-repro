import sys

import build_nb as b

S = b.SETUP + "\nfrom IPython.display import Image\nfrom panda_repro import eda_review as e\nt = e.load_boot()"

b.NB["21"] = [
    ("md", b.header_md(
        "21. radboud 오차 평가 화면 2단계와 흐림·조직 비율 차이의 부트스트랩 구간",
        "눈 평가를 1단계(썸네일·모자이크)와 2단계(마스크 겹침 추가)로 나누고, 노트북 20의 흐림·조직 비율 차이에 95% 구간을 붙인다.",
        ["노트북 20과 결과를 커밋하고 experiment_log 한 줄을 두 번째 커밋으로 push",
         "평가 화면 2단계: 1단계 썸네일과 모자이크만, 2단계 마스크 겹침 추가",
         "ratings_template에 단계별 라벨 의심 칸을 따로 둔다",
         "흐림·조직 비율 차이에 부트스트랩 95% 구간",
         "기존 결과는 덮어쓰지 않고 새 파일로. 커밋 전에 멈춤"])),
    ("code", S),
    ("md", "## 1. 입력\n노트북 20의 결과(`outputs/review_rad/metrics.csv`, `answer_key.csv`의 번호와 순서)를 그대로 쓴다. 새로 만든 파일:\n"
           "- `data/review_rad/stage1/R01.jpg` …: 1단계 화면(썸네일 | 모자이크). 마스크 파일은 읽지 않는다.\n"
           "- 2단계 화면은 노트북 20의 `data/review_rad/blind/`(썸네일 | 마스크 겹침 | 모자이크)를 그대로 쓴다. 고친 그리기 함수로 다시 그려 JPEG로 저장하면 72장 모두 기존 파일과 바이트까지 같다.\n"
           "- `outputs/review_rad/ratings_template_v2.csv`: `label_suspect_stage1`, `label_suspect_stage2` 칸을 따로 둔다. 노트북 20의 `ratings_template.csv`는 그대로 둔다.\n"
           "- `outputs/review_rad/bootstrap_diff.csv`: 아래 3절 표."),
    ("md", "## 2. 평가 순서\n"
           "1. 아래 1단계 화면(R01~R72)만 보고 조직 양, 펜, 흐림, `label_suspect_stage1`(0/1/2)을 적는다.\n"
           "2. 72장을 모두 마친 뒤에 2단계 화면(노트북 20의 2절, 또는 `data/review_rad/blind/`)을 보고 `label_suspect_stage2`를 적는다. 1단계 칸은 고치지 않는다.\n"
           "3. 두 단계를 마친 뒤에 `answer_key.csv`를 연다. 평가 전에는 노트북 20의 3절, 이 노트북의 3절, `data/review_rad/all_415/`를 보지 않는다.\n\n"
           "### 1단계 화면 (블라인드: 왼쪽 썸네일 level 2, 오른쪽 모델이 본 모자이크)"),
    ("code", "for jpg in e.stage1_jpegs():\n    display(Image(data=jpg, format='jpeg'))"),
    ("md", "## 3. 흐림·조직 비율 차이와 95% 구간\n"
           "오차 그룹(415장)과 대조군(오차 0, 3,437장)을 각각 따로 복원추출해 2,000번 다시 계산했다(seed 42, 백분위 구간). "
           "흐림 비율은 노트북 20에서 대조군으로 정한 기준 5,900을 고정한 채 계산했고, 기준을 정할 때의 변동은 구간에 들어 있지 않다. "
           "phash 그룹과 fold는 무시했다."),
    ("code", "display(e.boot_view(t))"),
    ("md", "### 그림 1: 중앙값의 차이"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(11, 2.6))\ne.plot_boot(t, axes, 'median')\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 2: 비율의 차이"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(11, 2.6))\ne.plot_boot(t, axes, 'mean')\nplt.tight_layout(); plt.show()"),
    ("md", "## 4. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- 흐림 점수 중앙값은 오차 그룹이 2,460 낮고 구간 [−2,951, −1,839]이 0을 포함하지 않는다. 반면 기준 미만 비율의 차이(+2.2%p)는 구간이 0을 포함한다. "
           "아주 흐린 슬라이드가 많아서가 아니라 분포 전체가 조금 낮은 쪽으로 옮겨 간 모양이다. 흐림 점수는 선명도뿐 아니라 조직 종류와 염색에도 영향을 받으므로 '흐려서 틀렸다'고 해석할 수 없다(원인 미확인).\n"
           "- 조직 비율 중앙값의 차이(+0.0012)는 구간이 0을 포함한다. 조직 적음 비율은 +3.6%p이고 구간 [+1.2, +6.3]%p가 0을 포함하지 않는다.\n\n"
           "**다음 확인할 것**\n- 사용자의 1단계·2단계 블라인드 평가 뒤 정답 대응표와 맞춰 보기"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
