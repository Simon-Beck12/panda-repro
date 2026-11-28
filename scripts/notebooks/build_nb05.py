import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_ink as e\nfrom panda_repro import eda_cache as c\ndf = e.load()"
b.NB["05"] = [
    ("md", b.header_md(
        "05. 펜 잉크 타일 선택 비율, 학습용 memmap 캐시",
        "펜 의심 슬라이드에서 픽셀 합 기준으로 고른 36장(mode 0) 중 잉크 타일이 몇 장인지 확인하고, PNG를 uint8 memmap 캐시로 바꿔 로딩 속도를 비교한다.",
        ["1단계: 펜 의심 629장에서 36장 중 잉크 타일 수를 센다(mode 0)",
         "2단계: 잉크 타일 비율 분포와 상위 12장 그리드를 이 노트북에 넣는다",
         "3단계: 여기서 멈추고 보고 → 승인",
         "4~6단계: scripts/build_cache.py로 PNG → uint8 memmap, 100장 시험, PNG 대비 로딩 속도(img/s). 행 순서↔image_id 대응표(index.csv), 픽셀 차이 0 확인",
         "잉크 처리는 재현 단계에서 하지 않고 docs에 오류 분석 TODO로 적는다",
         "규칙 비교용으로 펜 의심이 아닌 슬라이드 629장(control)도 같은 규칙으로 셌다",
         "상시 규칙: 오류 자동 수정은 노트북 그림 코드에만 허용. 빌드 스크립트는 scripts/notebooks/에 두고 노트북과 같은 커밋"])),
    ("code", S),
    ("md", "## 1. 입력 데이터와 규칙\n`scripts/pen_tiles.py` → `data/pen_tiles.csv`"),
    ("code", "display(e.input_summary(df))\ndisplay(e.rule_table())"),
    ("md", "## 2. 잉크 타일 비율 표\n열 `0`~`18-36`은 36장 중 잉크 타일 수 구간별 슬라이드 수다."),
    ("code", "display(e.ratio_table(df))\ndisplay(e.ratio_by(df, 'pen_color'))\ndisplay(e.ratio_by(df, 'data_provider'))"),
    ("md", "### 그림 1: 슬라이드별 잉크 타일 비율 분포"),
    ("code", "fig, ax = plt.subplots(figsize=(9, 4))\ne.plot_hist(df, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 2: 선택 순위별 잉크 타일 확률\n순위 0은 픽셀 합이 가장 작은(가장 어두운) 타일이다."),
    ("code", "rr = e.rank_rate(df)\nfig, ax = plt.subplots(figsize=(10, 4))\ne.plot_rank(rr, ax)\nplt.tight_layout(); plt.show()\n"
             "display((rr * 100).round(1).T)"),
    ("md", "### 그림 3: 잉크 타일 수 상위 12장 (펜 의심)"),
    ("code", "e.show_top(df, plt)"),
    ("md", "### 그림 4: 규칙 점검 — control에서 잉크 타일이 가장 많이 잡힌 4장"),
    ("code", "e.show_top(df, plt, n=4, set_name='control', title='control 잉크 타일 수 상위 4장 (오탐 또는 놓친 펜 자국)')"),
    ("md", "### 그림 5: 규칙 점검 — 기준 바로 위(0.10~0.15) 타일 12장"),
    ("code", "e.show_border_tiles(df, plt)"),
    ("md", "## 3. 학습용 memmap 캐시 (100장 시험)\n"
           "`scripts/build_cache.py --sample 100 --out data/cache_test --bench` → `data/cache_test/`. "
           "모자이크 PNG를 압축 없이 `uint8` 배열 한 파일(.npy)에 이어 붙인다. 학습 때 `np.load(..., mmap_mode='r')`로 열면 "
           "PNG 압축을 풀 필요 없이 행 하나(7.08MB)를 바로 읽는다. 행 순서와 image_id의 대응은 같은 폴더 `index.csv`에 있다."),
    ("code", "meta, index, verify, bench = c.load()\ndisplay(c.meta_table(meta, index))\ndisplay(index.head())"),
    ("md", "### 픽셀 일치 확인\nPNG(cv2로 읽어 RGB로 바꾼 값)와 memmap 행을 모든 값에서 비교했다."),
    ("code", "display(c.verify_table(verify))"),
    ("md", "### 그림 6: 같은 슬라이드의 PNG, memmap, 두 값의 차이"),
    ("code", "c.show_same(index, plt)"),
    ("md", "### 그림 7: 로딩 속도 비교\n"
           "100장을 무작위 순서로 한 번씩 읽어 RGB 배열로 만드는 데 걸린 시간이다(3회 중앙값). cold는 읽기 전에 OS 페이지 캐시를 비운 경우, "
           "warm은 이미 메모리에 올라온 경우다. 여러 프로세스는 DataLoader 워커를 흉내 낸 것이다."),
    ("code", "fig, ax = plt.subplots(figsize=(10, 4.5))\nc.plot_speed(bench, ax)\nplt.tight_layout(); plt.show()\n"
             "display(c.speed_table(bench))"),
    ("md", "## 4. 결과 숫자\n"
           "| 항목 | 펜 의심 629장 | control 629장 |\n|---|---|---|\n"
           "| 36장 중 잉크 타일 평균 (비율) | 12.58장 (35.0%) | 0.46장 (1.3%) |\n"
           "| 중앙값 | 11장 | 0장 |\n"
           "| 잉크 타일 18장 이상(절반 이상) 슬라이드 | 131장 (20.8%) | 0장 |\n"
           "| 잉크 타일 0장 슬라이드 | 0장 | 551장 (87.6%) |\n"
           "| 앞 12장(가장 어두운 쪽) 중 잉크 평균 | 4.60장 (38%) | 0.15장 |\n"
           "| 순위 0 타일이 잉크일 확률 | 69.2% | 4.0% |\n\n"
           "| memmap 캐시 (100장, mode 0) | PNG | memmap |\n|---|---|---|\n"
           "| 픽셀 차이 (mode 0, 2 각 100장) | 기준 | 0 (최대 절대차 0) |\n"
           "| 1 프로세스 cold / warm (img/s) | 35.9 / 36.7 | 84.5 / 1,490 |\n"
           "| 8 프로세스 cold / warm (img/s) | 185.9 / 193.2 | 835.7 / 1,840 |\n"
           "| 전체 크기 (두 mode) | 80.8 GB | 150.3 GB (예상) |"),
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- 펜 의심 슬라이드는 가장 어두운 타일(순위 0)이 잉크일 확률이 69%다. 픽셀 합 기준 선택이 잉크를 먼저 고른다는 우려가 맞다.\n"
           "- 순위별 확률은 U자 모양이다. 앞쪽(진한 검정·파랑 잉크)과 맨 뒤쪽(조직이 적고 잉크가 묻은 가장자리 타일)에서 높다.\n"
           "- 펜 의심 슬라이드 중 20.8%(131장)는 36장 중 절반 이상이 잉크 타일이다. 이 슬라이드들은 실제 조직 정보가 크게 줄어든다.\n"
           "- 그림 3의 잉크는 대부분 조직 가장자리에 칠한 마킹 염료(파랑·초록·검정)다. 슬라이드 위에 그은 펜 선은 일부다.\n"
           "- 그림 4: control 상위 4장은 조직 가장자리의 검은 염료가 잉크 타일로 잡혔다. 슬라이드 단위 펜 의심 기준(0.05)이 "
           "가장자리 염료가 적은 슬라이드는 놓친다. control 629장 중 78장(12.4%)에 잉크 타일이 1장 이상 있다.\n"
           "- 그림 5: 기준 바로 위(0.10~0.15) 타일 12장은 모두 실제 잉크가 보인다. 타일 기준 0.10은 적절하다.\n"
           "- memmap은 cold에서도 PNG보다 2.4~6.6배 빠르다. 다만 PNG도 4 프로세스(110 img/s)면 GPU 학습 처리량(73 img/s)을 넘는다. "
           "memmap의 이득은 속도 자체보다 CPU를 증강에 쓸 여유다.\n"
           "- 두 mode 전체 캐시는 150GB로 RAM(125GB)보다 커서 전부 페이지 캐시에 올라가지 않는다. 한 mode(75GB)는 들어간다.\n\n"
           "**다음 확인할 것**\n"
           "- 잉크 처리는 재현 단계에서 하지 않는다(원본도 별도 처리 없음). 오류 분석 TODO로 docs/original_summary.md에 적었다.\n"
           "- 전체 캐시를 만들지(두 mode 150GB, 100장 시험 기준 약 5~6분 예상), 만든다면 mode 0만 먼저 만들지"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
