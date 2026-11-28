import sys

import build_nb as b

S = b.SETUP + """
pick = r.pick_primer_slides(seed=42)
D = pick[(pick.provider == 'karolinska') & (pick.isup == 3)].image_id.iloc[0]  # 자세히 볼 슬라이드
img1 = r.read_level_img(D, 1)          # level 1 전체(이 슬라이드는 약 45MB)
sel0 = r.grid_selection(img1, mode=0)
sel2 = r.grid_selection(img1, mode=2)
print('자세히 볼 슬라이드:', D, '| level 1 크기', img1.shape)"""

b.NB["00"] = [
    ("md", b.header_md(
        "00. WSI 입문: 슬라이드 구조와 타일 모자이크 만들기",
        "전체 슬라이드 이미지(WSI)의 구조와, 학습용 6×6 타일 모자이크가 만들어지는 과정을 그림으로 설명한다.",
        ["folds.csv에서 기관 2곳 × ISUP 0, 3, 5로 6장 선택(seed 42)",
         "level 0/1/2 크기·해상도·파일 크기 표, 같은 위치를 level 2 → 1 → 0으로 확대",
         "level 1 위 256px 격자와 선택된 36칸(순위 1~36), 결과 모자이크, 픽셀 합 히스토그램, mode 0/2 격자 비교",
         "6장 썸네일과 모자이크(기관별 염색 차이), ISUP 0/3/5 한 칸 확대(참고용, 병리 판독 아님)",
         "make_tiles.py 로직은 바꾸지 않고, 그림용 함수만 src/panda_repro/report.py에 추가. level 0은 일부 영역만 읽음"])),
    ("code", S),
    ("md", "## 1. 고른 슬라이드 6장\n"
           "기관(karolinska, radboud) × ISUP 등급(0, 3, 5)마다 1장씩, seed 42로 무작위로 골랐다. "
           "학습 제외 슬라이드와 조직이 아주 적은 슬라이드(low_tissue.csv)는 후보에서 뺐다. "
           "아래 자세한 설명은 이 중 karolinska ISUP 3 슬라이드 하나로 한다."),
    ("code", "display(pick)"),
    ("md", "## 2. WSI는 피라미드 구조다\n"
           "WSI 파일 하나에는 같은 슬라이드가 해상도별로 여러 장(level) 들어 있다. level 0이 현미경 원래 배율이고, "
           "level 1은 가로세로 1/4, level 2는 1/16로 줄인 그림이다. 필요한 배율의 level만 읽으면 되므로 "
           "거대한 level 0을 통째로 열 필요가 없다."),
    ("code", "lv = r.level_table(D)\ndisplay(lv)\nprint('TIFF 파일 전체 크기:', lv.attrs['file_mb'], 'MB')"),
    ("md", "### 그림 1: 세 level을 같은 비율로 그린 크기 비교\n"
           "세 상자 모두 같은 슬라이드다. 크기는 픽셀 수에 비례하게 그렸다. level 2는 level 0보다 화소 수가 256배 적다."),
    ("code", "fig, ax = plt.subplots(figsize=(13, 7))\nr.plot_pyramid_scale(lv, r.shrink(r.read_level_img(D, 2), 512)[0], ax)\n"
             "plt.tight_layout(); plt.show()"),
    ("md", "## 3. 같은 위치를 level 2 → 1 → 0으로 확대\n### 그림 2: 확대 3단계\n"
           "왼쪽 빨간 상자를 확대한 것이 가운데, 가운데 빨간 상자(= 타일 한 칸, 256px)를 원래 배율로 본 것이 오른쪽이다. "
           "level 0에서는 세포 하나하나가 보인다. level 0은 이 부분(1024×1024px)만 파일에서 읽었다."),
    ("code", "cy, cx = int(sel0['ys'][0]) + 128, int(sel0['xs'][0]) + 128   # 1순위 칸의 중심(level 1 좌표)\n"
             "fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))\nr.plot_zoom(r.zoom_boxes(D, cy, cx), axes)\n"
             "plt.tight_layout(); plt.show()"),
    ("md", "## 4. 타일 고르기: 256px 격자와 36칸\n"
           "level 1 그림을 흰색으로 덧대 256px로 나누어떨어지게 만든 뒤 격자로 자른다. 칸마다 픽셀 값을 모두 더하고, "
           "합이 가장 작은(= 가장 어두운 = 조직이 많은) 36칸을 고른다. 아래 빨간 숫자가 그 순위다."),
    ("code", "display(r.check_selection(D, img1, sel0))"),
    ("md", "### 그림 3: level 1 격자 위 선택된 36칸(왼쪽: 전체, 가운데: 선택 영역 확대)과 결과 모자이크(오른쪽)\n"
           "고른 36칸을 순위대로 왼쪽 위부터 한 줄에 6칸씩 붙이면 1536×1536px 모자이크가 된다. "
           "모자이크 칸의 숫자는 왼쪽 그림의 순위와 같다. 흰 바탕은 버리고 조직만 모으는 셈이다."),
    ("code", "fig, ax = plt.subplots(1, 3, figsize=(17, 7), gridspec_kw={'width_ratios': [0.6, 1, 1]})\n"
             "r.plot_grid_selection(img1, sel0, ax[0], numbers=False); ax[0].set_title('전체 (격자 + 36칸)')\n"
             "r.plot_grid_selection(img1, sel0, ax[1], crop_to_selection=True); ax[1].set_title('선택 영역 확대 (순위 1~36)')\n"
             "r.plot_mosaic_ranks(r.load_mosaic_png(D), ax[2]); ax[2].set_title('결과 모자이크 1536×1536 (mode 0)')\n"
             "plt.tight_layout(); plt.show()"),
    ("md", "### 그림 4: 모든 격자 칸의 픽셀 합 분포\n"
           "오른쪽 끝 큰 막대는 완전히 흰 칸(배경)이다. 빨간 선(36번째 칸)보다 왼쪽에 있는 칸만 모자이크에 들어간다. "
           "조직이 많은 칸일수록 왼쪽에 있다."),
    ("code", "fig, ax = plt.subplots(figsize=(10, 4))\nr.plot_sum_hist(sel0, ax)\nax.set_title(f'{D[:8]} 격자 {len(sel0[\"sums\"])}칸의 픽셀 합')\n"
             "plt.tight_layout(); plt.show()"),
    ("md", "## 5. mode 0과 mode 2: 격자를 128px 옮긴 두 번째 세트\n"
           "mode 2는 덧대는 흰 여백을 256px 더 주고 양쪽에 반씩 나눈다. 그래서 격자가 가로세로 128px(반 칸)씩 밀린다. "
           "같은 조직이 다른 위치에서 잘리므로, 칸 경계에 걸린 조직도 다른 세트에서는 한 칸 안에 들어간다."),
    ("code", "print('위쪽 여백 mode 0 / mode 2:', sel0['top'], '/', sel2['top'], '→ 차이', sel2['top'] - sel0['top'], 'px')\n"
             "print('왼쪽 여백 mode 0 / mode 2:', sel0['left'], '/', sel2['left'], '→ 차이', sel2['left'] - sel0['left'], 'px')\n"
             "display(r.check_selection(D, img1, sel2))"),
    ("md", "### 그림 5: 같은 영역 위 두 격자(왼쪽)와 두 세트의 모자이크(가운데, 오른쪽)\n"
           "파란 선이 mode 0, 주황 선이 mode 2 격자다. 두 격자는 정확히 반 칸씩 어긋나 있다. 고른 칸도 달라져서 모자이크도 조금 다르다."),
    ("code", "fig, ax = plt.subplots(1, 3, figsize=(17, 6))\n"
             "r.plot_mode_shift(img1, sel0, sel2, ax[0], crop=(cy - 512, cx - 512, 1024)); ax[0].set_title('level 1 일부 1024×1024px')\n"
             "ax[1].imshow(r.shrink(r.load_mosaic_png(D, 0), 512)[0]); ax[1].set_title('mode 0 모자이크'); ax[1].axis('off')\n"
             "ax[2].imshow(r.shrink(r.load_mosaic_png(D, 2), 512)[0]); ax[2].set_title('mode 2 모자이크'); ax[2].axis('off')\n"
             "plt.tight_layout(); plt.show()"),
    ("md", "## 6. 기관별 염색 색 차이\n"
           "두 기관은 H&E 염색과 스캐너가 달라서 같은 조직도 색이 다르다. Karolinska는 보라·자주색이 강하고, "
           "Radboud는 분홍색이 강하다. 모델이 색에 기대지 않도록 학습 때 색 증강을 쓰는 이유다."),
    ("md", "### 그림 6: 6장의 원본 썸네일(위, level 2)과 모자이크(아래)"),
    ("code", "r.plot_six(pick, plt)"),
    ("md", "## 7. 등급별 조직 모양 (참고용, 병리 판독 아님)\n"
           "각 슬라이드 모자이크에서 잉크가 없고 조직이 가장 많은 칸 하나를 골라 크게 보였다. 이 그림은 **참고용이며 병리 판독이 아니다.** "
           "일반적으로 ISUP 0(양성)은 샘(gland)이 크고 둥근 모양을 유지하고, 등급이 높을수록 샘이 작아지고 서로 붙거나 "
           "모양이 무너진다. 칸 하나는 슬라이드의 아주 작은 일부라서 그 등급을 대표하지 않을 수 있다."),
    ("md", "### 그림 7: ISUP 0, 3, 5 모자이크에서 1칸씩 확대 (참고용, 병리 판독 아님)"),
    ("code", "r.plot_glands(pick, plt)"),
    ("md", "## 8. 결과 숫자\n(아래 셀에서 계산)"),
    ("code", "import numpy as np\n"
             "res = pd.DataFrame([\n"
             "    ('자세히 본 슬라이드', D[:8] + ' (karolinska ISUP 3)'),\n"
             "    ('level 0 / 1 / 2 크기(px)', ' / '.join(f\"{a}×{b}\" for a, b in zip(lv['너비(px)'], lv['높이(px)']))),\n"
             "    ('level 0 해상도', f\"{lv.loc[0, 'µm/픽셀']} µm/px\"),\n"
             "    ('격자 칸 수 mode 0 / mode 2', f\"{sel0['gh'] * sel0['gw']} / {sel2['gh'] * sel2['gw']}\"),\n"
             "    ('36번째 칸 픽셀 합 / 흰 칸 합', f\"{sel0['sums'][sel0['order'][-1]] / 1e6:.2f}M / {256 * 256 * 3 * 255 / 1e6:.2f}M\"),\n"
             "    ('mode 2 격자 이동', f\"{sel2['top'] - sel0['top']}px (세로), {sel2['left'] - sel0['left']}px (가로)\"),\n"
             "], columns=['항목', '값'])\ndisplay(res)"),
    ("md", "## 9. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- level 1·2의 해상도 태그는 분모가 4294967295인 특이한 값이지만, 계산하면 level 0의 정확히 4배, 16배가 된다.\n"
           "- 6장 중 2장(karolinska ISUP 0, radboud ISUP 3)은 240 기준 조직 칸이 36보다 적어서, 모자이크 끝부분에 배경에 가까운 칸이 들어간다.\n"
           "- 그림 7에서 '조직이 가장 많은 칸'을 고르면 radboud ISUP 0처럼 샘이 없는 간질(stroma) 칸이 나올 수 있다. "
           "칸 하나는 등급을 대표하지 않는다.\n"
           "- 그림 2의 level 0 일부 왼쪽 가장자리에 계단 모양 흰 영역이 보인다. 스캔 영역의 경계로 보이며, 타일 선택에는 영향이 없다.\n\n"
           "**다음 확인할 것**\n"
           "- 학습 입력 전처리(255 − x, /255, 채널 순서)를 그림으로 보여 주기\n"
           "- 기관별 색 차이에 맞는 색 증강 범위"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
