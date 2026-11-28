import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_cache as c\nmeta, index, checks, verify = c.load_full()"
b.NB["06"] = [
    ("md", b.header_md(
        "06. mode 0 전체 memmap 캐시",
        "학습용 mode 0 모자이크 10,616장을 uint8 memmap 캐시(data/cache/)로 만들고 크기·시간·픽셀 일치를 기록한다.",
        ["1~2단계: 빌드 스크립트가 다시 스크래치패드에 간 원인 기록, scripts/notebooks/에 00·05 빌드 스크립트 커밋 확인",
         "3단계: scripts/build_cache.py --out data/cache --modes 0 (mode 2는 만들지 않음)",
         "4단계: index.csv 행 수 10,616, excluded=True 1행 확인",
         "5단계: 무작위 200장을 PNG와 비교해 최대 절대차 0 확인 (scripts/verify_cache.py)",
         "data/tiles/, folds.csv, exclude.csv, data/cache_test/는 건드리지 않음. 학습 코드는 아직 쓰지 않음"])),
    ("code", S),
    ("md", "## 1. 입력 데이터 요약\n원본은 `data/tiles/mode0/*.png` 10,616장이고, 행 순서는 `data/folds.csv` 순서다. "
           "만든 파일은 `data/cache/tiles_mode0.npy`, `index.csv`, `meta.json`이다."),
    ("code", "print({k: meta[k] for k in ['shape', 'dtype', 'channels', 'format', 'row_order', 'excluded_rows']})\n"
             "display(index.head())\ndisplay(index[index.excluded])"),
    ("md", "## 2. 크기와 소요 시간"),
    ("code", "display(c.size_table(meta))"),
    ("md", "### 그림 1: 캐시 크기와 RAM·디스크 비교\nmode 0 캐시(75.1GB)는 RAM(125GB) 안에 들어가므로, 한 번 읽고 나면 다음 epoch부터는 메모리에서 읽힌다."),
    ("code", "fig, ax = plt.subplots(figsize=(9, 3.5))\nc.plot_sizes(ax)\nplt.tight_layout(); plt.show()"),
    ("md", "## 3. 행 수와 픽셀 비교\n무작위 200장(seed 0)을 PNG(cv2로 읽어 RGB로 바꾼 값)와 모든 값에서 비교했다."),
    ("code", "display(c.check_table(checks))\ndisplay(verify.describe().loc[['count', 'max']])"),
    ("md", "### 그림 2: 캐시 행의 fold × 기관 분포\nfolds.csv와 같은 순서·같은 분포다. 학습 코드는 `index.csv`의 fold 열로 행을 고른다."),
    ("code", "fig, ax = plt.subplots(figsize=(8, 3.5))\nc.plot_fold_rows(index, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 3: 무작위 5행과 제외 1행 — PNG(위)와 memmap(아래)\n맨 오른쪽은 exclude 슬라이드(완전한 흰색)다. 캐시에는 들어 있고, 학습 때 `excluded` 열로 뺀다."),
    ("code", "c.show_rows(index, plt)"),
    ("md", "## 4. 결과 숫자\n"
           "| 항목 | 값 |\n|---|---|\n"
           "| 캐시 크기 | 75.1 GB (75,138,859,136 B) |\n"
           "| 행 수 (index.csv / memmap) | 10,616 / 10,616 |\n"
           "| excluded=True | 1행 (3790f55c) |\n"
           "| 만드는 시간 | 55.3초 (16 프로세스) |\n"
           "| PNG 비교 200장 최대 절대차 | 0 |"),
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\n"
           "**예상과 다른 점**\n"
           "- 100장 시험으로 5~6분을 예상했지만 55초에 끝났다. 100장 시험은 프로세스 시작 비용 비중이 컸던 것으로 보인다.\n"
           "- 1~2단계: 빌드 스크립트가 다시 스크래치패드에 간 원인은, 첫 유실 뒤에도 '빌드 스크립트는 임시 파일'이라고 보고 시스템 기본값(임시 파일은 스크래치패드)을 따랐기 때문이다. "
           "지금은 scripts/notebooks/에 두고 노트북과 같이 커밋한다.\n\n"
           "**다음 확인할 것**\n"
           "- 학습 Dataset이 memmap 행을 읽은 뒤 전처리(255 − x, /255)와 증강을 붙였을 때의 실제 처리량\n"
           "- mode 2가 필요해지면 같은 스크립트로 `--modes 2` 추가 (75GB 더 필요)"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
