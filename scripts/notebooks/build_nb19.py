import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_f2, eda_kaggle as e, final_summary as f\ns = e.load_scores()"

b.NB["19"] = [
    ("md", b.header_md(
        "19. 최종 요약 문서의 표와 그림",
        "docs/final_summary.md의 CV 표와 Kaggle 표가 결과 CSV와 같은지 대조하고 그림으로 남긴다.",
        ["재현을 마치고 최종 요약 문서 docs/final_summary.md 하나를 쓴다",
         "내용: CV 표, Kaggle 표, 원본과 다른 점, 미확인 사항(private 차이 원인, 재학습 흔들림)",
         "private 점수를 보고 모델·설정을 바꾸지 않음. 새 학습과 제출은 하지 않음",
         "커밋·push 전에 멈추고 보고"])),
    ("code", S),
    ("md", "## 1. 입력\n이미 커밋된 결과 CSV만 읽는다: `outputs/ensemble/`, `outputs/model2_final2/`, `outputs/kaggle_submit/`. 새 학습과 추론은 없다."),
    ("md", "## 2. 표 대조\nCSV에서 다시 만든 표의 모든 줄이 문서에 글자까지 그대로 있는지 확인한다(`src/panda_repro/final_summary.py`). "
           "본문 문장 속 숫자는 이 자동 대조에 들어 있지 않다."),
    ("code", "c = f.check_doc(ROOT)\nassert c['문서에 있음'].all()\nwith pd.option_context('display.max_colwidth', None):\n    display(c)"),
    ("md", "### 그림 1: CV (5 fold OOF QWK와 95% 구간)\nfinal_1은 구간을 계산하지 않아 그림에 없다."),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\neda_f2.plot_ensemble(eda_f2.load_ensemble(), axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 2: Kaggle 점수"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(10, 4))\ne.plot_scores(s, axes)\nplt.tight_layout(); plt.show()"),
    ("code", "display(e.oof_vs_kaggle(s))"),
    ("md", "## 3. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- private이 기준보다 (a) 0.0077, (b) 0.0132 낮다. 원인 미확인이다.\n"
           "- (a)와 (b)의 순서가 CV와 Kaggle에서 반대다. 우열 미확인이다.\n\n"
           "**다음 확인할 것**\n- 없음(재현을 마친다). 남은 미확인 사항은 docs/final_summary.md 5절에 있다."),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
