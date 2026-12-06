import sys

import build_nb as b

S = (b.SETUP + "\nimport numpy as np\nfrom IPython.display import Markdown\n"
     "from panda_repro import timeline_summary as ts\nd = ts.load(ROOT)")

LAST = """## 7. 예상과 다른 점, 다음 확인할 것
**예상과 다른 점**
- 노이즈 제거는 원본 해법의 핵심 단계인데, 우리 재현에서는 C0(원래 라벨 Model 1)과 C1(노이즈 슬라이드를 뺀 Model 1)의 차이가 재학습 흔들림과 구분되지 않았다. 효과가 작거나, seed 1개로는 보이지 않는 크기다(추정).
- CV에서는 (b)(C0 + final_2 평균)가, Kaggle에서는 (a)(C1 + final_2 평균, 원본 구성)가 높아 방향이 반대다.
- 재현 뒤 추가 실험(분할 보조 출력, 타일 드롭아웃 A·B)은 모두 final_2보다 확실히 좋아지지 않았다. 드롭아웃은 오히려 낮은 쪽이었고, 노트북 26에서 구현 오류는 없다고 확인했다.
- docs/experiment_log.md에 노트북 22(마스크 EDA) 행이 빠져 있었다. 노트북 27 정리 때 '2-5' 행으로 소급 추가했다. 노트북 22는 타일 드롭아웃 코드와 같은 커밋(4fce7f5)에 들어갔으므로, 타임라인에서는 9-3과 9-4 사이에 데이터 준비 색으로 보인다.

**다음 확인할 것**
- seed를 바꾼 반복 학습(예: final_2 fold 0만 seed 3개)으로 재학습 흔들림의 크기를 재면, 지금 미확인인 차이들을 판단할 기준이 생긴다(GPU 필요)
- radboud 블라인드 평가표(노트북 20·21)를 채우면 오차가 라벨 문제인지 모델 문제인지 나눌 수 있다
- 드롭아웃 A에 평가 때 dropout TTA를 넣는 시험(재학습 없이 GPU 1~2시간)"""

b.NB["27"] = [
    ("md", b.header_md(
        "27. 지금까지 한 일: 타임라인과 단계별 요약",
        "PANDA 1위 해법 재현과 추가 실험 전체를 하나의 노트북으로 정리한다. 타임라인 → 데이터 준비 → 학습 파이프라인 → 실험 기록 순서로 따라간다.",
        ["새 학습·GPU 재계산 없음. 이미 있는 outputs/ CSV, fold별 log.csv, docs/, git log, 1~2단계에서 만든 data/ 목록과 타일 PNG만 읽는다",
         "코드는 src/panda_repro/timeline_summary.py, 노트북은 표와 그림만. 보이는 숫자는 모두 파일에서 읽는다",
         "실험 이름은 처음 나올 때 쉬운 말로 풀어 쓴다. 확인하지 않은 해석은 (추정)",
         "핵심 숫자는 scripts/check_nb27.py로 CSV·docs/final_summary.md와 대조한다"])),
    ("code", S),
    ("md", "## 0. 결론\n아래 문장의 숫자는 모두 코드가 CSV에서 읽어 채웠다. 구간은 슬라이드 단위 paired 부트스트랩 1,000회(seed 0) 95% 구간이다."),
    ("code", "display(Markdown(ts.conclusion_md(d)))"),
    ("md", "### 표 0: 실험 이름 풀이\n"
           "Model 1은 타일 36장(256 px)짜리 작은 모자이크를 보는 EfficientNet-B0, Model 2는 타일 64장(192 px)짜리 큰 모자이크를 보는 EfficientNet-B1이다. "
           "'증강 난수 고정'은 같은 seed로 다시 학습하면 같은 결과가 나오도록 증강 난수까지 고정했는지다. 제거 장수는 `outputs/model2/noise_removal_table.csv`에서 읽었다."),
    ("code", "display(ts.name_table(d['noise_tab']))"),

    ("md", "## 1. 타임라인\n"
           "### 그림 1: 단계별 작업 구간 (docs/experiment_log.md 행과 git 커밋 시각)\n"
           "**무엇을 보는 그림인가:** 언제 어떤 단계를 했는지, 어느 단계에 시간이 많이 들었는지 본다.\n"
           "**읽는 법:** 막대 하나가 experiment_log의 행 하나다. 막대는 바로 앞 행의 커밋 시각에서 시작해 그 행의 커밋 시각에서 끝난다(첫 행은 저장소 첫 커밋부터). "
           "실제 작업 시작 시각은 기록이 없으므로 이 구간은 근사이고, 밤 시간이나 쉬는 시간도 들어 있다. 같은 커밋을 쓰는 행은 같은 구간이다. "
           "'소급 기록' 행은 나중에 정리해서 커밋 시각이 실제보다 늦다. 행은 커밋 시각 순서다(소급 행은 experiment_log에 날짜 순으로 적혀 있어 순서가 다를 수 있음). 색은 단계 묶음이다(앞자리 번호 기준: 0~2 데이터 준비, 3 Model 1, 4 Model 2·노이즈 제거, 5~7 앙상블·Kaggle 제출, 8 오차 검토, 9 추가 실험, 10 전체 요약은 7 최종 요약과 같은 묶음)."),
    ("code", "fig, ax = plt.subplots(figsize=(15, 9.5))\nts.plot_timeline(d['timeline'], ax)\nplt.tight_layout(); plt.show()\n"
             "tl = d['timeline']\n"
             "display(tl.groupby('category', sort=False).agg(행=('step', 'size'), 시작=('start', 'min'), 끝=('end', 'max'))"
             ".rename_axis('단계 묶음'))"),
    ("md", "### 표 1: 실험별 GPU 학습 시간 (fold별 log.csv의 epoch 시간 합)\n"
           "epoch 시간은 학습과 fold 검증을 합친 값이다. OOF 재예측, 1 epoch 시험 실행, 중단한 실행(outputs/model1_c1_aborted)은 넣지 않았다. "
           "C0·C1은 Model 1(20 epoch), 나머지는 Model 2(30 epoch)다. 드롭아웃 B는 fold 4를 2 epoch에서 멈췄다(나중에 하기로 함)."),
    ("code", "g = d['gpu']\ndisplay(g.round({'GPU 시간 (h)': 2, 'epoch당 평균 (s)': 1}))\n"
             "print(f\"합계 {g['GPU 시간 (h)'].sum():.2f}시간, epoch {g['epoch 합'].sum():,}개\")"),

    ("md", "## 2. 데이터 준비\n"
           "### 표 2: 제외·조직 적음·펜 의심·중복 그룹 장수\n"
           "제외한 1장만 학습과 평가에서 뺐고, 나머지 목록은 확인용이다. 중복 그룹은 썸네일 phash가 비슷한(거리 ≤ 6) 슬라이드 묶음이다. "
           "같은 환자의 다른 조각일 수 있어 같은 fold에 넣었다(추정: 같은 환자)."),
    ("code", "display(ts.data_counts(d))"),
    ("md", "### 그림 2: Model 1 타일 모자이크 예시 (seed 42로 센터마다 1장, ISUP ≥ 1)\n"
           "**무엇을 보는 그림인가:** Model 1이 실제로 보는 입력이다. 슬라이드 level 1에서 256 px 타일을 잘라 조직이 많은 순서로 36장을 골라 6×6으로 붙였다. "
           "mode 0과 mode 2는 타일 격자 시작점을 다르게 한 두 가지 자르기다(mode 2는 반 칸 밀림).\n"
           "**읽는 법:** 원래 1536×1536 PNG를 384×384로 줄였다. 흰 칸은 조직이 모자란 빈 타일이다. 제목의 조직 타일 수는 manifest의 '평균 < 240' 기준이다."),
    ("code", "smp = ts.sample_slides(d['train'], d['exclude'], seed=42)\n"
             "fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))\nts.plot_mosaics(ROOT, smp, d['manifest'], axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 3: fold별 센터 × ISUP 비율 (data/folds.csv)\n"
           "**무엇을 보는 그림인가:** 5개 fold가 센터와 등급 구성이 고르게 나뉘었는지 본다. 모든 실험이 이 한 가지 fold 분할을 쓴다.\n"
           "**읽는 법:** 칸 값은 그 fold 안에서의 비율(%)이고, 행 합은 100이다. 열마다 색이 비슷하면 고르게 나뉜 것이다. folds.csv에는 제외한 1장도 들어 있다."),
    ("code", "fd = ts.fold_dist(d['folds'])\nfig, ax = plt.subplots(figsize=(15, 3.6))\nts.plot_fold_dist(fd, d['folds'], ax)\nplt.tight_layout(); plt.show()\n"
             "print('fold 간 같은 칸 비율의 최대 − 최소 (%p):', round(float((fd.max() - fd.min()).max()), 2))"),
    ("md", "### 그림 4: 마스크 EDA 핵심 (노트북 22)\n"
           "**무엇을 보는 그림인가:** 왼쪽은 라벨 마스크로 잰 '조직 중 암 비율'이 등급에 따라 어떻게 다른지, 오른쪽은 radboud 마스크로 계산한 ISUP이 라벨과 얼마나 맞는지다.\n"
           "**읽는 법:** karolinska 마스크는 암/양성만, radboud 마스크는 Gleason 패턴(3/4/5)까지 있다. 마스크 ISUP은 노트북 22의 규칙으로 계산한 값이다. "
           "오른쪽에서 대각선 밖 칸은 라벨과 마스크가 다른 슬라이드이며, 라벨 잡음 후보다(추정)."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={'width_ratios': [1.3, 1]})\n"
             "ts.plot_mask_eda(d['mask_stats'], d['gleason_match'], axes)\nplt.tight_layout(); plt.show()"),

    ("md", "## 3. 학습 파이프라인\n"
           "### 그림 5: 흐름도\n"
           "**무엇을 보는 그림인가:** 원본 1위 해법을 어떤 순서로 재현했는지 본다. 먼저 Model 2 구조의 final_1(원래 라벨로 학습한 노이즈 찾기용 모델)로 5 fold OOF 예측을 만든다. "
           "라벨과 예측이 많이 다른 슬라이드를 노이즈로 보고 뺀 다음, Model 1(C1)과 Model 2(final_2)를 다시 학습한다. 마지막으로 두 모델 원값을 0.5:0.5로 평균해 제출한다.\n"
           "**읽는 법:** 상자 색은 그림 1의 단계 묶음 색이다. 제거 장수는 CSV에서 읽었다."),
    ("code", "fig, ax = plt.subplots(figsize=(14, 6))\nts.plot_flow(ax, d['noise_tab'])\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 6: final_1 OOF의 '라벨 − 예측' 차이와 제거 기준선\n"
           "**무엇을 보는 그림인가:** 노이즈 슬라이드를 어떤 기준으로 골랐는지 본다. 점 하나가 슬라이드 하나다.\n"
           "**읽는 법:** y는 |라벨 ISUP − final_1 OOF 원값|이다. 주황 점선(Model 1용, 모든 등급 같은 기준)을 넘으면 C1에서 빠지고, "
           "검은 가로선(final_2용, 센터 × ISUP마다 다른 기준)을 넘은 빨간 점은 final_2에서 빠진다. 기준값은 원본 코드와 같다. x 위치의 좌우 흔들림은 겹침을 줄이려는 것이다(seed 0)."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), sharey=True)\nts.plot_gap(d['final1_oof'], axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 표 3: 노이즈 제거 장수 (outputs/model2/noise_removal_table.csv)\n"
           "list = model1은 C1용(Model 1), final2는 final_2용(Model 2) 목록이다. original 열은 원본 팀이 보고한 장수다(ISUP별은 공개되지 않음)."),
    ("code", "display(d['noise_tab'])"),
    ("md", "### 그림 7: fold별 학습 곡선 (검증 QWK 위, 검증 loss 아래)\n"
           "**무엇을 보는 그림인가:** 각 실험이 epoch마다 어떻게 학습됐는지, fold끼리 얼마나 다른지 본다. "
           "C0·C1은 Model 1(원래 라벨 / 노이즈 제거 라벨), final_1·final_2는 Model 2(원래 라벨 / 노이즈 제거 라벨), 분할 보조는 final_2에 암 영역 예측을 덧붙인 모델이다.\n"
           "**읽는 법:** 학습 중 검증은 TTA 없이 fold 검증 장으로 한다. C1·final_2·분할 보조의 검증 장에서는 제거한 슬라이드가 빠져 있다. "
           "그래서 이 값은 실험끼리 직접 비교할 수 없다(어려운 장이 빠져 점수가 높게 나온다). 실험 비교는 4절의 OOF 표로 한다. Model 1은 20 epoch, Model 2는 30 epoch다."),
    ("code", "fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharex='col')\nts.plot_curves(d['curves'], axes)\nplt.tight_layout(); plt.show()"),

    ("md", "## 4. 실험 기록\n"
           "### 그림 8과 표 4: 5 fold OOF QWK와 95% 구간 (같은 10,615장, 센터별)\n"
           "**무엇을 보는 그림인가:** 모든 모델을 같은 슬라이드(train.csv에서 흰색 1장을 뺀 10,615장)의 OOF로 비교한다. "
           "(a)는 C1 + final_2 평균(원본 구성), (b)는 C0 + final_2 평균, (a')는 C1 + 분할 보조 평균이다.\n"
           "**읽는 법:** 점은 QWK, 가로선은 슬라이드 부트스트랩 95% 구간이다(final_1은 구간을 계산하지 않음). 채점은 fp32, mode 0·2 평균, TTA 12개, 임계값 0.5~4.5이고 원래 라벨을 쓴다. "
           "구간끼리 겹쳐도 짝지은 차이는 0을 벗어날 수 있으므로, 우열은 그림 13의 짝지은 차이로 판단한다. 타일 드롭아웃 B는 fold 4가 없어 여기 넣지 않았다."),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)\nts.plot_cv(d['cv'], axes)\nplt.tight_layout(); plt.show()\n"
             "cv = d['cv']\n"
             "display(cv.pivot_table(index='model', columns='provider', values='qwk', observed=True)[['전체', 'karolinska', 'radboud']].round(4))\n"
             "display(cv[cv.provider == '전체'][['model', 'n', 'qwk', 'ci_lo', 'ci_hi', 'n_err2plus', 'source']].round(4))"),
    ("md", "### 그림 9와 표 5: Kaggle 점수와 비교 기준 (outputs/kaggle_submit/score_table.csv)\n"
           "**무엇을 보는 그림인가:** 실제 테스트 세트 점수를 원본 제출 노트북의 재현 점수(비교 기준)와 비교한다.\n"
           "**읽는 법:** 점은 우리 제출 두 개(괄호는 기준 대비 차이), 점선은 비교 기준이다. public과 private은 y축 범위가 다르다. 비교 기준은 소수 셋째 자리까지만 공개되어 있다. "
           "각 구성은 한 번씩만 제출했고, 테스트 라벨이 없어 구간을 계산할 수 없다. Kaggle 추론은 Model 1 5 fold, Model 2 fold 3개를 쓰므로 CV(fold 모델 하나)와 직접 비교할 수 없다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(14, 4))\nts.plot_kaggle(d['kaggle'], axes)\nplt.tight_layout(); plt.show()\ndisplay(d['kaggle'])"),
    ("md", "### 그림 10: 증강·마스크 후보 살펴보기 (노트북 23)\n"
           "**무엇을 보는 그림인가:** Model 2 모자이크(8×8, 열 우선 배치)에서 뒤쪽 열로 갈수록 조직과 암이 얼마나 줄어드는지 본다. "
           "타일 드롭아웃과 타일 섞기 같은 후보를 고를 때 근거로 쓴 그림이다.\n"
           "**읽는 법:** 600장 표본(센터 × ISUP 50장씩, seed 42), mode 0, 타일 단위 마스크 비율의 열 평균이다. 조직 비율 = 1 − 배경 비율."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))\nts.plot_columns(ts.column_stats(d['tile_stats']), axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 표 6: 분할 보조 결과 (outputs/model2_seg/diff_table.csv)\n"
           "분할 보조 = final_2에 48×48 크기의 암 영역 예측 머리를 붙이고, 마스크를 정답으로 함께 학습한 모델이다(분할 손실 0.2배). "
           "S − F2는 분할 보조 − final_2, AS − A는 (a') − (a)다. share_boot_gt0은 부트스트랩에서 차이가 0보다 큰 비율이다."),
    ("code", "sd = d['seg_diff']\ndisplay(sd[(sd.slides == '전체') & sd.key.isin(['S-F2', 'AS-A'])][['provider', 'a', 'b', 'n', 'diff', 'ci_lo', 'ci_hi', 'share_boot_gt0']].round(4))"),
    ("md", "### 표 7과 표 8: 타일 드롭아웃 A·B 결과 (노트북 25·26)\n"
           "타일 드롭아웃 = final_2 학습 때 모자이크 64장 중 조직 타일 0~16장을 흰색으로 지우는 증강이다. A는 아무 조직 타일이나, B는 암이 없는 조직 타일만 지운다. "
           "표 7은 OOF 짝지은 차이다. B는 fold 0–3(8,493장)만 있어서 B가 들어간 비교는 그 슬라이드로만 했다. "
           "표 8은 노트북 26의 견고성 확인이다. 평가 때 타일을 일부러 지웠을 때 QWK가 지우기 없음 대비 얼마나 변하는지 보여 준다(fold 0–3, mode 0, TTA 없음)."),
    ("code", "dd = d['drop_diff']\ndisplay(dd[dd.slides == '전체'][['scope', 'provider', 'key', 'n', 'diff', 'ci_lo', 'ci_hi', 'share_boot_gt0']].round(4))\n"
             "display(ts.robust_table(d['robust_raw']).round(4).rename_axis(columns='평가 때 지우기 (QWK 변화)'))\n"
             "gr = d['drop_groups']\ndisplay(gr[(gr.by == 'tissue_bin') & (gr.provider == '전체')][['group', 'n', 'A-F2', 'A-F2_lo', 'A-F2_hi', 'B-F2', 'B-F2_lo', 'B-F2_hi']].round(3)"
             ".rename_axis(columns='조직 타일 수별'))"),
    ("md", "### 그림 11과 표 9: radboud 오차 검토 요약 (노트북 20·21)\n"
           "**무엇을 보는 그림인가:** final_2가 radboud에서 2등급 이상 틀린 슬라이드(오차 그룹)가 맞힌 슬라이드(대조군)와 무엇이 다른지 본다.\n"
           "**읽는 법:** 막대는 각 조건에 해당하는 비율이다. '마스크 ISUP = 라벨'은 마스크가 있는 장만 계산했다. 표 9는 노트북 21의 부트스트랩 차이(오차 − 대조, 2,000회)다. "
           "오차 그룹에 노이즈 목록 슬라이드가 많다는 것은 final_1과 final_2가 같은 슬라이드를 어려워한다는 뜻이고, 라벨 오류라는 증거는 아니다(추정)."),
    ("code", "rr = ts.review_rates(d['review'])\nfig, ax = plt.subplots(figsize=(11, 4))\nts.plot_review(rr, ax)\nplt.tight_layout(); plt.show()\n"
             "display(rr.round(1))\ndisplay(d['review_boot'][['name', 'n_error', 'n_control', 'error', 'control', 'diff', 'ci_lo', 'ci_hi']].round(4))"),

    ("md", "## 5. 짝지은 차이 한눈에 보기\n"
           "### 그림 12와 표 10: 모든 짝지은 QWK 차이와 95% 구간 (forest plot)\n"
           "**무엇을 보는 그림인가:** 지금까지의 비교를 한 그림에 모았다. 같은 슬라이드에서 두 모델의 QWK 차이(앞 − 뒤)를 구하고, 슬라이드를 다시 뽑는 paired 부트스트랩 1,000회(seed 0)로 구간을 냈다.\n"
           "**읽는 법:** 가로선이 0(세로선)을 걸치면 우열 미확인이다. 색은 비교 묶음이다. 괄호 안은 채점한 슬라이드다(드롭아웃 B 관련은 fold 0–3). "
           "각 모델을 한 번씩만 학습했으므로 구간에는 재학습 흔들림이 들어 있지 않다. 실제 불확실성은 이보다 크다(추정)."),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), sharey=True)\nts.plot_forest(d['forest'], axes)\nplt.tight_layout(); plt.show()\n"
             "ft = d['forest']\ndisplay(ft[ft.provider == '전체'][['group', 'label', 'n', 'diff', 'ci_lo', 'ci_hi']].round(4))"),
    ("code", "display(Markdown(ts.limits_md(d)))"),
    ("md", LAST),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
