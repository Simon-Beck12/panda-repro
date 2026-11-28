# panda-repro

Kaggle PANDA (Prostate cANcer graDe Assessment) 1위 솔루션 재현.

데이터 경로: `data/` (git에서 제외됨)

## 원본과 다른 점
- 타일 저장 형식: 원본 npz/PNG 대신 무손실 PNG(Model 1 규칙, mode 0과 mode 2 두 세트).
- Fold: 원본 Model 1은 `StratifiedKFold(5, seed 42)`(등급만 층화). 우리는 중복 그룹 기준 `StratifiedGroupKFold(5, seed 42)`, 층화는 `isup_grade × data_provider`.
  - 그룹 기준: level 2 썸네일 phash 64비트, 해밍 거리 6 이하(유사도 ≥ 0.90), 연결 요소로 묶음.
  - 결과: `data/folds.csv`. 자세한 내용은 `docs/original_summary.md` 7절, `notebooks/04_folds_eda.ipynb`.
- 학습 제외: `data/exclude.csv`(완전한 흰색 1장). 조직 적은 슬라이드(`data/low_tissue.csv`, 231장)와 펜 자국 의심(`data/pen_suspect.csv`)은 목록만 두고 제외하지 않는다.

## 학습용 캐시
- `scripts/build_cache.py`가 `data/tiles/mode{0,2}/*.png`를 `uint8` memmap(`.npy`, 형태 (N, 1536, 1536, 3), RGB)으로 바꾼다.
- 행 순서는 `data/folds.csv` 순서이고, 대응표는 같은 폴더의 `index.csv`에 있다(row, image_id, fold, provider, isup, excluded).
- exclude 슬라이드도 캐시에 넣고 `excluded` 열로 표시한다. 학습 코드에서 뺀다.
- 100장 시험: `data/cache_test/` (PNG와 픽셀 차이 0). 결과는 `notebooks/05_pen_tiles.ipynb`.
