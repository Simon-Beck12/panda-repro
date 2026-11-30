# panda-repro

Kaggle PANDA (Prostate cANcer graDe Assessment) 1위 솔루션 재현.

데이터 경로: `data/` (git에서 제외됨)

## 원본과 다른 점
- 타일 저장 형식: 원본 npz/PNG 대신 무손실 PNG(Model 1 규칙, mode 0과 mode 2 두 세트).
- Fold: 원본 Model 1은 `StratifiedKFold(5, seed 42)`(등급만 층화). 우리는 중복 그룹 기준 `StratifiedGroupKFold(5, seed 42)`, 층화는 `isup_grade × data_provider`.
  - 그룹 기준: level 2 썸네일 phash 64비트, 해밍 거리 6 이하(유사도 ≥ 0.90), 연결 요소로 묶음.
  - 결과: `data/folds.csv`. 자세한 내용은 `docs/original_summary.md` 7절, `notebooks/04_folds_eda.ipynb`.
- 모델 가중치: timm `tf_efficientnet_b0.aa_in1k`. efficientnet_pytorch는 2021년 이후 유지보수가 끊겨 최신 PyTorch·CUDA 12.8 환경과 호환이 불확실함. 같은 TF 원본 가중치를 제공하는 timm으로 대체(사용자 결정). 원본 가중치와 수치가 같은지는 확인하지 못했다.
- 학습 라벨: 원본 Model 1은 노이즈 제거 라벨(B1 OOF와 차이 > 1.6인 슬라이드 제거)로 학습했다. 노이즈 제거용 B1 OOF가 아직 없어 당분간 원래 라벨(train.csv)로 학습한다.
- 학습 입력: 원본은 만드는 코드가 공개되지 않은 `train_256_36/*.npz`를 썼다. 우리는 같은 타일 규칙으로 만든 mode 0 memmap 캐시(`data/cache/`)를 쓰고, BGR 변환 → `255 − x` → 증강 → `/255` 순서로 넣는다(반전·BGR은 원본의 다른 코드 경로를 근거로 한 추정).
- mixup 짝 선택: 원본 `np.random.random_integers(0, len(df))`는 범위를 1 넘는 버그가 있어, 학습 세트 안에서 균등하게 고르도록 고쳤다.
- 증강: albumentations 0.4.1 → 2.0.8. `Cutout`은 `CoarseDropout`으로 바꿨는데 동작이 같지 않다(원본은 구멍이 가장자리에 걸칠 수 있고, 우리는 항상 안쪽. Model 1의 C0·C1에 해당). 테두리가 생기는 증강은 `border_mode=cv2.BORDER_REFLECT_101`을 명시했다. 설정 전체 비교는 `docs/model1_train_config.md`.
- Model 2(B1) 대체안 세 가지 (사용자 결정, 자세한 내용은 `docs/model2_train_config.md`):
  - 모델 가중치: efficientnet_pytorch 대신 timm `tf_efficientnet_b1.aa_in1k`(Model 1과 같은 이유). 원본 가중치와 수치가 같은지는 확인하지 못했다.
  - fp16: apex O1 대신 PyTorch 내장 AMP(`torch.autocast` fp16 + `GradScaler`). apex는 별도 빌드가 필요하고 유지보수가 끊겼다.
  - final_1 증강: albumentations 2.x에서 지정할 수 없는 두 값을 뺐다. `ElasticTransform`의 `alpha_affine=3.6`, `OpticalDistortion`의 `shift_limit=0.1`. 나머지 값은 원본 그대로다.
  - 증강 위치: 원본은 `255 − x`, `/255` 뒤 float 이미지에 증강했다. 우리는 워커→메인 전송량을 줄이려고 uint8 반전 이미지에 증강하고 GPU에서 `/255` 한다. 보간이 있는 증강(ShiftScaleRotate, Elastic/Grid/Optical, 밝기·대비)은 픽셀당 최대 0.5/255 반올림 차이가 난다.
- final_2 증강: 밝기·대비와 Cutout은 원본 0.4.1과 같은 식·구멍 분포로 GPU에서 float에 적용한다(`src/panda_repro/augment_f2.py`). 기하 증강은 uint8이다. 증강 난수를 고정해 같은 seed에서 1 epoch 결과가 같음을 확인했다(`notebooks/14_final2_augment.ipynb`).
- 재현성: C0·C1(Model 1)과 final_1은 증강 난수를 고정하지 않고 학습해 같은 seed로도 재현되지 않는다.
- 학습 제외: `data/exclude.csv`(완전한 흰색 1장). 조직 적은 슬라이드(`data/low_tissue.csv`, 231장)와 펜 자국 의심(`data/pen_suspect.csv`)은 목록만 두고 제외하지 않는다.

## 학습용 캐시
- `scripts/build_cache.py`가 `data/tiles/mode{0,2}/*.png`를 `uint8` memmap(`.npy`, 형태 (N, 1536, 1536, 3), RGB)으로 바꾼다.
- 행 순서는 `data/folds.csv` 순서이고, 대응표는 같은 폴더의 `index.csv`에 있다(row, image_id, fold, provider, isup, excluded).
- exclude 슬라이드도 캐시에 넣고 `excluded` 열로 표시한다. 학습 코드에서 뺀다.
- 100장 시험: `data/cache_test/` (PNG와 픽셀 차이 0). 결과는 `notebooks/05_pen_tiles.ipynb`.
