import sys

import build_nb as b

S = (b.SETUP + "\nimport warnings\nwarnings.filterwarnings('ignore', message='ShiftScaleRotate')\n"
     "from panda_repro import aug_mask_viz as av\nd = av.load(ROOT)\nsl, tl = d['slides'], d['tiles']\nex = av.pick_examples(sl)")

b.NB["23"] = [
    ("md", b.header_md(
        "23. 증강·마스크 실험 후보 세 가지를 학습 없이 실제 데이터로 보기",
        "마스크 보조 출력, 타일 위치 섞기, 암 없는 타일만 지우기가 실제 Model 2 모자이크에서 어떻게 보이는지 그림과 숫자로 남긴다.",
        ["학습·추론·제출 없음. 기존 .py와 결과 파일은 고치지 않고 새 파일만 만든다",
         "캐시에 타일 좌표가 없으므로 select_tiles()의 안정 정렬로 타일 순서를 다시 계산하고, 마스크를 같은 자리에서 자른다",
         "표본 600장(seed 42, 센터 × ISUP 칸마다 50장), mode 0, TIFF level 1만 사용",
         "다시 만든 모자이크와 캐시가 픽셀 단위로 같은지, 마스크와 이미지의 level 1 크기가 같은지 검증",
         "20장 먼저 → 600장 → 같은 seed로 20장 재실행해 결과가 완전히 같은지 비교",
         "무작위 요소는 모두 seed 42의 numpy Generator(지우기 모의는 슬라이드마다 image_id로 seed를 정함)"])),
    ("code", S),
    ("md", "## 1. 입력과 검증\n"
           "`scripts/aug_mask_viz_stats.py`가 표본 600장마다 level 1 이미지로 타일 64장의 자리를 다시 계산했다. "
           "그 자리로 모자이크를 다시 만들어 `data/cache/tiles_m2_mode0.npy`와 비교하고, 마스크 level 1을 같은 자리에서 잘라 타일별 배경·정상·암 비율을 셌다. "
           "결과는 `outputs/aug_mask_viz/slide_stats.csv`(1장 1행)와 `tile_stats.csv`(1장 64행)다.\n\n"
           "통일 마스크 값: 0 배경, 1 정상(radboud 1·2, karolinska 1), 2 암(radboud 3·4·5, karolinska 2). "
           "암 타일 = 암 픽셀이 1개 이상인 타일, 조직 타일 = 정상 또는 암 픽셀이 1개 이상인 타일."),
    ("code", "display(d['runs'].rename(columns={'run': '실행', 'n': '장수', 'failures': '실패', 'seconds': '초', 'workers': '프로세스',\n"
             "    'max_pixel_diff': '픽셀 차 최대', 'n_pixel_diff_slides': '픽셀 차 있는 장수', 'n_shape_mismatch': '크기 불일치'}))\n"
             "display(sl.groupby(['provider', 'isup']).size().unstack().rename_axis(index='센터', columns='라벨 ISUP'))"),
    ("md", "### 표 1: 검증 (다시 만든 모자이크 대 캐시, 마스크 크기, 마스크 없음)\n"
           "픽셀 차는 다시 만든 모자이크와 캐시의 RGB 값 차이의 절댓값 최대다. 0이면 타일 자리를 정확히 다시 찾은 것이고, 같은 자리에서 자른 마스크도 모자이크와 겹친다."),
    ("code", "display(av.verify_table(sl))"),
    ("md", "### 재현 확인 (같은 seed로 20장 재실행)\n"
           "첫 표는 CSV 글자를 그대로 비교했다. 600장 실행의 개수 칸은 마스크 없는 6장 때문에 실수로 저장되어(`10.0`) 글자가 다르다. "
           "둘째 표는 숫자 칸을 숫자로 비교한 것이다. 슬라이드별 걸린 시간(`seconds`)은 결과가 아니라서 비교에서 뺐다."),
    ("code", "display(d['repro'])\ndisplay(d['repro_values'])"),
    ("md", "## 2. 마스크 보조 출력: 48×48 마스크가 모자이크와 겹치는가\n"
           "### 그림 1: 모자이크 / 통일 마스크 겹침 / 48×48 마스크 겹침 (센터 2 × ISUP 0~5)\n"
           "**무엇을 보는 그림인가:** 모자이크 타일과 같은 자리에서 자른 마스크가 조직 위에 정확히 놓이는지, 32×32 픽셀을 한 칸으로 줄인 48×48 마스크도 같은 모양을 유지하는지 본다.\n"
           "**읽는 법:** 초록은 정상 조직, 빨강은 암이다. 가운데 열의 색이 조직 경계를 따라가면 정렬이 맞다. 오른쪽 열은 칸마다 가장 많은 값(동률이면 작은 값)이다. "
           "표본에서 마스크가 있고 ISUP ≥ 1이면 암 타일이 1장 이상인 슬라이드를 칸마다 1장 골랐다(seed 42)."),
    ("code", "display(ex)\nfig = plt.figure(figsize=(15, 15.5))\nav.plot_mask_alignment(ROOT, ex, fig)\nplt.tight_layout(); plt.show()"),
    ("md", "## 3. 타일 위치 섞기: 조직과 암이 왼쪽 열에 몰려 있는가\n"
           "### 그림 2: 열(0~7)별 평균 조직 비율과 평균 암 비율\n"
           "**무엇을 보는 그림인가:** 타일은 픽셀 합이 작은(진한) 순서로 0번부터 놓이고, 열 우선 배치라 0~7번이 0열이다. 그래서 위치 자체가 '조직이 많다'는 정보를 담는지 본다.\n"
           "**읽는 법:** 선이 오른쪽으로 갈수록 내려가면 조직·암이 왼쪽 열에 몰려 있다. 값은 마스크 있는 슬라이드의 타일 픽셀 중 비율의 평균이다."),
    ("code", "fig, ax = plt.subplots(figsize=(8, 4))\nav.plot_columns(tl, ax)\nplt.tight_layout(); plt.show()\n"
             "t = tl.dropna(subset=['cancer_frac']).assign(tissue=lambda x: x.benign_frac + x.cancer_frac)\n"
             "display(t.groupby(['provider', 'col'])[['tissue', 'cancer_frac']].mean().unstack(0).round(3)"
             ".rename(columns={'tissue': '조직 비율', 'cancer_frac': '암 비율'}).rename_axis(index='열'))"),
    ("md", "## 4. 세 실험 공통: 타일 안에 암이 얼마나 있나\n"
           "### 그림 3: 센터 × ISUP별 타일 암 비율, 슬라이드당 암 타일 수\n"
           "**무엇을 보는 그림인가:** 암 타일 하나가 암으로 얼마나 차 있는지(왼쪽 둘), 한 슬라이드의 64장 중 몇 장이 암 타일인지(오른쪽) 본다.\n"
           "**읽는 법:** 히스토그램은 암 픽셀이 1개 이상인 타일만 그렸고 면적이 1이 되게 맞췄다. 상자그림은 마스크 있는 슬라이드만 쓴다."),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))\nav.plot_cancer_hist(tl, sl, axes)\nplt.tight_layout(); plt.show()\n"
             "k = sl[sl.has_mask]\n"
             "display(k.groupby(['provider', 'isup'])[['n_cancer_tiles', 'n_tissue_tiles', 'n_cancer_free_tissue_tiles']].median()"
             ".rename(columns={'n_cancer_tiles': '암 타일 (중앙값)', 'n_tissue_tiles': '조직 타일 (중앙값)', 'n_cancer_free_tissue_tiles': '암 없는 조직 타일 (중앙값)'})"
             ".rename_axis(index=['센터', '라벨 ISUP']))\n"
             "print('ISUP ≥ 1인데 암 타일 0장:', k[(k.isup > 0) & (k.n_cancer_tiles == 0)].groupby('provider').size().to_dict())"),
    ("md", "## 5. 암 없는 타일만 지우기: 무작위로 지우면 암이 다 사라지는가\n"
           "### 그림 4: 슬라이드당 암 없는 조직 타일 수, 무작위 16장 지우기에서 암 타일이 모두 사라질 확률\n"
           "**무엇을 보는 그림인가:** 왼쪽은 암 없는 조직 타일이 16장보다 적은 슬라이드가 얼마나 되는지 본다. 이런 슬라이드에서 '암 없는 타일만 16장'을 지우면 흰 배경 타일도 지워진다. "
           "오른쪽은 64장 중 16장을 무작위로 지울 때 암 타일이 하나도 남지 않을 확률이다.\n"
           "**읽는 법:** 오른쪽 막대는 슬라이드마다 1,000번 모의한 비율의 센터 × ISUP 평균이다. ISUP 0과 암 타일 0장인 슬라이드는 뺐다."),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))\nav.plot_erase(sl, axes)\nplt.tight_layout(); plt.show()\n"
             "k = sl[sl.has_mask & (sl.isup > 0) & (sl.n_cancer_tiles > 0)]\n"
             "g = k.groupby('provider')\n"
             "display(pd.DataFrame({'슬라이드': g.size(), '확률 > 0인 슬라이드': g.p_all_cancer_erased_sim.apply(lambda v: int((v > 0).sum())),\n"
             "    '확률 최대': g.p_all_cancer_erased_sim.max(), '확률 평균': g.p_all_cancer_erased_sim.mean().round(5),\n"
             "    '암 타일 ≤ 16장': g.n_cancer_tiles.apply(lambda v: int((v <= 16).sum())),\n"
             "    '암 없는 조직 타일 < 16장': g.n_cancer_free_tissue_tiles.apply(lambda v: int((v < 16).sum()))}).rename_axis('센터 (ISUP ≥ 1)'))\n"
             "print('모의 대 정확한 값(초기하분포) 차이 최대:', round((k.p_all_cancer_erased_sim - k.p_all_cancer_erased_exact).abs().max(), 4))"),
    ("md", "## 6. 증강 다섯 가지 나란히\n"
           "### 그림 5: 원본 / 기존 final_2 기하 증강 / 타일 섞기 / 무작위 16장 지우기 / 암 없는 16장 지우기 (센터 2 × ISUP 1·4)\n"
           "**무엇을 보는 그림인가:** 같은 모자이크에 다섯 가지 증강을 적용하고, 마스크도 같은 변환을 받는지 본다.\n"
           "**읽는 법:** 초록 정상, 빨강 암. 노란 테두리는 변환 뒤 암 타일, 빨간 테두리는 지운 타일이다. "
           "기존 기하 증강(`augment_f2.geometric_transform()`, `set_random_seed(42)`)은 회전·이동으로 타일 격자가 어긋나서 테두리를 그리지 않았다. 그 밖의 무작위 요소는 seed 42 Generator 하나를 차례로 쓴다."),
    ("code", "fig = plt.figure(figsize=(15, 13.6))\nav.plot_augmentations(ROOT, ex, fig)\nplt.tight_layout(); plt.show()"),
    ("md", "## 7. 학습 속도 영향\n"
           "### 표 2: 새 증강 함수의 CPU 시간 (ms/장, 마스크 있는 표본 앞 100장 평균)\n"
           "TIFF 읽기와 모자이크 재구성은 빼고 함수 호출만 쟀다(`time.process_time`, 프로세스 1개). 기존 final_2 기하 증강은 비교용으로 함께 쟀다."),
    ("code", "display(av.time_table(ROOT, sl))"),
    ("md", "## 8. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- 타일 자리 다시 계산은 600장 모두 캐시와 픽셀 차 0, 마스크·이미지 level 1 크기 불일치 0이다. 마스크 없는 6장은 모두 radboud(파일 없음)이고 빈 마스크는 0장이다. 같은 seed 재실행은 값이 완전히 같다.\n"
           "- 위치 편향이 뚜렷하다. 평균 조직 비율은 0열 0.94 / 0.88(radboud / karolinska)에서 7열 0.36 / 0.32로, 암 비율은 0.22 / 0.53에서 0.04 / 0.13으로 내려간다. "
           "타일을 진한 순서로 놓기 때문이다. 모델이 이 위치 정보를 실제로 쓰는지는 학습해 보지 않아 모른다(추정).\n"
           "- 무작위 16장 지우기로 암 타일이 모두 사라지는 일은 드물다. ISUP ≥ 1이고 암 타일이 있는 491장 중 확률이 0보다 큰 슬라이드는 11장이고, 최대는 25.5%(radboud ISUP 1, 암 타일 1장)다. "
           "센터 평균은 radboud 0.35%, karolinska 0.016%다. 위험은 암 타일이 아주 적은 슬라이드에 몰려 있다.\n"
           "- 반대로 암 없는 조직 타일이 16장보다 적은 슬라이드가 karolinska 105 / 250장, radboud 97 / 241장이다. 이 슬라이드에서 '암 없는 16장 지우기'는 흰 배경 타일도 지운다(후보에 배경 타일이 들어 있음).\n"
           "- 암 타일의 성격이 센터마다 다르다. 암 타일 속 암 픽셀 비율의 중앙값은 radboud 0.19, karolinska 0.78이고, 90% 이상이 암인 타일은 radboud 0%, karolinska 37.5%다. "
           "karolinska는 영역을 넓게 칠하고 radboud는 샘 단위로 칠한 결과로 보인다(추정). 그래서 '암 픽셀 1개 이상'이라는 같은 정의가 두 센터에서 다른 뜻이 된다.\n"
           "- 새 증강 함수는 CPU로 장당 2.1~14.1ms다(표 2). 기존 기하 증강(40.5ms)보다 짧다. 시간은 실행할 때마다 조금씩 달라진다.\n\n"
           "**다음 확인할 것**\n"
           "- 암 타일 정의(암 픽셀 비율 기준)를 센터별로 정할지\n"
           "- 암 없는 지우기의 후보를 '조직 타일'로 좁힐지, 그때 후보가 16장보다 적은 슬라이드를 어떻게 다룰지\n"
           "- 마스크 없는 radboud 100장(전체 기준)을 보조 출력 학습에서 어떻게 다룰지"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
