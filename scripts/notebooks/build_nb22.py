import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_mask as em\nd = em.load(ROOT)\ns = d['s']"

b.NB["22"] = [
    ("md", b.header_md(
        "22. 센터별 마스크 EDA (radboud, karolinska)",
        "radboud와 karolinska의 마스크(병리의가 칠한 영역 지도)를 센터별로 집계하고, 파일 이상·라벨과의 불일치·겹침 예시를 기록한다.",
        ["train.csv 10,616장 전체의 마스크를 level 2에서만 읽어 센터별로 집계 (level 0 읽지 않음)",
         "src/panda_repro/eda_mask.py 새로 만듦, review_rad.py의 mask_path·read_level2·mask_isup·overlay 재사용(수정 없음)",
         "exclude.csv의 1장은 excluded 칸으로 표시만 함",
         "재현 확인: 노트북 20의 3,768장에서 mask_isup = isup이 3,040장이어야 함",
         "학습·추론·제출 없음, 기존 파일 수정·덮어쓰기 없음, 확인하지 않은 해석은 (추정)"])),
    ("code", S),
    ("md", "## 1. 입력\n"
           "`scripts/mask_stats.py`가 train.csv의 슬라이드마다 마스크 level 2를 읽어 `outputs/mask_eda/mask_stats.csv`(1장 1행)를 만들었다. "
           "`scripts/mask_lists.py`가 이 표에서 이상 목록, 불일치 목록, 겹침 예시 목록, 재현 확인 표를 만들었다. 이 노트북은 그 CSV만 읽는다. "
           "예외로 12장 겹침 예시(9절)는 원본 TIFF와 마스크 level 2를 직접 읽어 그린다.\n\n"
           "마스크 값: radboud 0 배경, 1 기질, 2 양성 상피, 3·4·5 Gleason 패턴 / karolinska 0 배경, 1 양성 조직, 2 암. "
           "조직 픽셀 = 값 1 이상, cancer_frac = 암 픽셀 / 조직 픽셀(radboud 3+4+5, karolinska 2)."),
    ("code", "display(d['run_times'].rename(columns={'run': '실행', 'n': '장수', 'failures': '실패', 'seconds': '초', 'workers': '프로세스'}))\n"
             "print(f\"mask_stats.csv: {len(s):,}행, 칸 {s.shape[1]}개, 오류 칸이 빈 행 {s.error.isna().sum():,}\")"),
    ("md", "## 2. 마스크 유무\n"
           "모든 슬라이드에 마스크가 있는 것은 아니다. 센터별로 마스크가 있는지, 있어도 조직이 하나도 칠해지지 않은 빈 마스크인지 센다."),
    ("code", "display(em.presence_table(s))\ndisplay(em.nomask_isup(s))"),
    ("md", "### 그림 1: 센터별 마스크 유무 / 그림 2: 마스크 없는 슬라이드의 ISUP 분포"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))\nem.plot_presence(s, axes[0])\nem.plot_nomask_isup(s, axes[1])\n"
             "plt.tight_layout(); plt.show()"),
    ("md", "빈 마스크 목록 (`outputs/mask_eda/empty_masks.csv`):"),
    ("code", "display(d['empty_masks'].merge(s[['image_id', 'excluded']], on='image_id'))"),
    ("md", "## 3. 파일 이상\n"
           "마스크 파일이 이미지와 같은 구조인지 본다. level 수, 이미지와의 크기, 채널 1·2의 값, 센터 규칙 밖 값을 확인하고 각 목록을 CSV로 저장했다."),
    ("code", "display(em.anomaly_table(d))\nprint('목록: outputs/mask_eda/anomaly_levels.csv, anomaly_shape.csv, anomaly_channels.csv, anomaly_values.csv')"),
    ("md", "### 그림 3: 마스크 파일 이상 항목"),
    ("code", "fig, ax = plt.subplots(figsize=(9, 3))\nem.plot_anomalies(d, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "## 4. radboud 클래스 비율\n"
           "radboud는 조직을 기질, 양성 상피, 패턴 3·4·5로 나눠 칠했다. 라벨 ISUP이 높아질수록 각 클래스가 조직에서 차지하는 비율이 어떻게 바뀌는지 본다(빈 마스크 제외)."),
    ("code", "display(em.class_median_table(s, 'radboud'))"),
    ("md", "### 그림 4: radboud 조직 중 클래스별 비율 (라벨 ISUP별)"),
    ("code", "fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), sharey=True)\nem.plot_class_frac(s, 'radboud', axes)\nplt.tight_layout(); plt.show()"),
    ("md", "## 5. karolinska 클래스 비율\n"
           "karolinska는 조직을 양성과 암 두 가지로만 칠했다(패턴 구분 없음). 라벨 ISUP별 양성/암 비율을 본다(빈 마스크 제외)."),
    ("code", "display(em.class_median_table(s, 'karolinska'))"),
    ("md", "### 그림 5: karolinska 조직 중 양성/암 비율 (라벨 ISUP별)"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)\nem.plot_class_frac(s, 'karolinska', axes)\nplt.tight_layout(); plt.show()"),
    ("md", "## 6. 두 센터 비교\n"
           "같은 ISUP에서 두 센터의 암 비율과 칠한 조직의 양이 얼마나 다른지 같은 축에 그린다."),
    ("md", "### 그림 6: ISUP별 cancer_frac / 그림 7: 조직 픽셀 수 분포"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))\nem.plot_cancer_frac(s, axes[0])\nem.plot_tissue_px(s, axes[1])\n"
             "plt.tight_layout(); plt.show()\n"
             "k = s[s.has_mask & (s.tissue_px > 0)]\n"
             "display(k.groupby(['provider', 'isup']).cancer_frac.median().unstack().round(3).rename_axis(index='센터', columns='라벨 ISUP'))\n"
             "display(k.groupby('provider').tissue_px.describe(percentiles=[0.05, 0.5, 0.95]).round(0))"),
    ("md", "## 7. 라벨과 맞지 않는 경우 (두 센터 공통)\n"
           "라벨은 음성(ISUP 0)인데 마스크에 암이 칠해졌거나, 라벨은 암(ISUP 1 이상)인데 마스크에 암이 하나도 없는 슬라이드를 센다. 목록은 `outputs/mask_eda/label_mismatch.csv`."),
    ("code", "display(em.mismatch_table(d))\n"
             "m = d['label_mismatch']\n"
             "display(m.groupby(['provider', 'kind', 'isup']).size().unstack(fill_value=0).rename_axis(columns='라벨 ISUP'))\n"
             "print('빈 마스크(조직 픽셀 0)인 행:', int((m.tissue_px == 0).sum()))"),
    ("md", "### 그림 8: 라벨과 마스크가 맞지 않는 슬라이드"),
    ("code", "fig, ax = plt.subplots(figsize=(8, 3.6))\nem.plot_mismatch(d, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "## 8. radboud 마스크 ISUP 대 라벨 ISUP\n"
           "radboud 마스크의 패턴 면적으로 ISUP을 다시 매겨(패턴이 패턴 면적의 5% 이상일 때만 셈) 라벨과 비교한다. "
           "노트북 20에서 쓴 3,768장(final_2 오차 0 또는 2등급 이상, 마스크 있음)에도 같은 표를 따로 내어 이전 값(3,040장)이 재현되는지 본다."),
    ("code", "display(em.repro_view(d))\nsub = s[s.image_id.isin(d['sub_ids'])]\n"
             "print('radboud 마스크 전체 (행 라벨, 열 마스크)')\ndisplay(em.confusion_view(s))\n"
             "print('노트북 20의 3,768장')\ndisplay(em.confusion_view(sub))"),
    ("md", "### 그림 9: 혼동표 (칸 숫자는 장수, 색은 행 비율)"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))\n"
             "em.plot_confusion(em.confusion(s), axes[0], f'radboud 마스크 전체 ({int(s[(s.provider == \"radboud\") & s.has_mask].shape[0]):,}장)')\n"
             "em.plot_confusion(em.confusion(sub), axes[1], f'노트북 20의 부분집합 ({len(sub):,}장)')\n"
             "plt.tight_layout(); plt.show()"),
    ("md", "### 그림 10: |마스크 ISUP − 라벨 ISUP| 분포"),
    ("code", "c = em.confusion(s).values\nimport numpy as np\n"
             "print(f'마스크 ISUP < 라벨: {np.tril(c, -1).sum():,}장, 마스크 ISUP > 라벨: {np.triu(c, 1).sum():,}장')\n"
             "fig, ax = plt.subplots(figsize=(7, 3.4))\nem.plot_diff_dist(d, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "## 9. radboud Gleason 점수 비교\n"
           "ISUP보다 한 단계 자세한 Gleason 점수(주 패턴 + 부 패턴)를 train.csv와 마스크에서 비교한다. 'negative'와 '0+0', 마스크의 'none'은 모두 음성으로 본다."),
    ("code", "display(em.gleason_table(d))\nprint('어긋난 조합 상위 10개')\ndisplay(em.gleason_top_pairs(d))"),
    ("md", "### 그림 11: Gleason 점수 불일치 조합 상위 10개"),
    ("code", "t = em.gleason_top_pairs(d)\nfig, ax = plt.subplots(figsize=(7, 3.4))\n"
             "ax.barh([f'train {a} / 마스크 {b}' for a, b in zip(t['train.csv'], t['마스크'])], t['장수'], color='#4C72B0')\n"
             "ax.invert_yaxis(); ax.set_xlabel('슬라이드 수'); ax.set_title('radboud Gleason 점수 불일치 조합')\nplt.tight_layout(); plt.show()"),
    ("md", "## 10. 겹침 예시\n"
           "센터 × ISUP 0~5마다 1장씩(seed 42, 빈 마스크·제외 목록 빼고) 12장을 골랐다. 위는 level 2 썸네일, 아래는 마스크 겹침이다. "
           "radboud 색: 회색 기질, 초록 양성 상피, 노랑·주황·빨강 패턴 3·4·5. karolinska 색: 회색 양성 조직, 빨강 암."),
    ("code", "display(d['examples'])"),
    ("md", "### 그림 12: radboud 예시"),
    ("code", "fig = plt.figure(figsize=(15, 6))\nem.plot_examples(ROOT, d['examples'], 'radboud', fig)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 13: karolinska 예시"),
    ("code", "fig = plt.figure(figsize=(15, 6))\nem.plot_examples(ROOT, d['examples'], 'karolinska', fig)\nplt.tight_layout(); plt.show()"),
    ("md", "## 11. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- 파일 이상은 0건이다. level 수(모두 3), 이미지와의 level 2 크기, 채널 1·2(모두 0), 센터 규칙 밖 값이 모두 깨끗했다.\n"
           "- 'ISUP 0인데 암 픽셀 있음'은 두 센터 모두 0장이다. 반대로 'ISUP 1 이상인데 암 픽셀 0'은 radboud 85장, karolinska 3장이다. karolinska 3장은 모두 빈 마스크다.\n"
           "- radboud 마스크 ISUP이 라벨과 같은 비율은 전체 5,060장에서 76.6%(3,874장)다. 노트북 20의 부분집합에서는 80.7%로 더 높다. "
           "부분집합의 대부분이 final_2가 맞힌 슬라이드여서 그런 것으로 보인다(추정).\n"
           "- 마스크 ISUP이 라벨보다 낮은 경우가 789장으로 높은 경우(397장)의 약 2배다. 마스크가 작은 영역을 다 칠하지 않았거나 5% 기준이 소수 패턴을 지워서일 수 있다(추정).\n"
           "- Gleason 점수는 ISUP이 같은 슬라이드에서도 6.8%가 다르다(예: 4+5 / 5+4). 주·부 패턴을 면적 순서로 정하는 규칙이 병리의 판단과 다르다(추정).\n"
           "- 마스크 없는 radboud 100장 중 50장이 ISUP 1이다. 센터 전체에서 ISUP 1의 비율은 16.5%다.\n\n"
           "**다음 확인할 것**\n"
           "- radboud 'ISUP ≥ 1인데 암 픽셀 0' 85장이 final_2 노이즈 목록이나 OOF 오차와 겹치는지\n"
           "- 마스크 ISUP 판정의 5% 기준을 바꿨을 때 일치율이 얼마나 바뀌는지(기준은 고정된 것이 아니라 노트북 20에서 정한 값)"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
