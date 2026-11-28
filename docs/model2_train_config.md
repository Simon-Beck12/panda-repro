# Model 2 (B1) 학습 설정: 원본 vs 우리 구현(계획)

근거: 원본 `src/` 아래 파일(줄 번호), `docker/requirements.txt`, `submitted_notebook.ipynb`, `docs/original_summary.md`.
원본 Model 2는 두 단계다.
- **final_1**: 노이즈 제거용 B1. 원래 라벨로 5 fold를 모두 학습하고, 검증 fold 예측(OOF)으로 잡음 슬라이드를 찾는다.
- **final_2**: 제출용 Model 2. final_1 OOF로 잡음을 뺀 라벨로 학습하고, fold 1·4·5만 제출에 썼다.

"차이" 열은 Model 1 표(`docs/model1_train_config.md`)와 같은 분류를 쓴다: **같음**, **동등**(구현 방식만 다르고 동작은 같게 맞춤), **승인됨**(이미 사용자가 정함), **필수 차이**(원본대로 할 수 없음).

## 1. 설정 표

| 항목 | 원본 final_1 (노이즈 제거용) | 원본 final_2 (제출용) | 우리 구현(계획) | 차이 | 근거 |
|---|---|---|---|---|---|
| 모델 | `efficientnet_pytorch==0.6.3` B1 `from_pretrained`(ImageNet) | 같음 | timm `tf_efficientnet_b1.aa_in1k` (Model 1과 같은 이유) | **필수 차이**: efficientnet_pytorch는 2021년 이후 유지보수가 끊겨 최신 PyTorch·CUDA 12.8 환경과 호환이 불확실함. Model 1 결정(timm 대체)을 B1에도 적용할지 결정 필요 | models/efficientnet.py 32–35, req 24 |
| 풀링·머리 | GeM(p=3, 학습됨, eps 1e-6) → Flatten → SEBlock(r=8) → Dropout(0.5) → Linear(1280, 10) | 같음 | 같은 구조를 새 모듈로 구현 (Model 1 코드는 그대로) | 같음 | models/efficientnet.py 41–46, models/layer.py 88–104, 112–123 |
| 학습 중 BN | `frozen_bn: False` → 일반 train 모드 (Model 1과 다름) | 같음 | `model.train()` | 같음 | final_1.yaml 10, trainer.py 32, 53–56 |
| 입력 타일 | level 1, **192px × 64장**, 픽셀 합 오름차순, 흰색 패딩, mode 0과 mode 2(96px 이동) PNG | 같음 | **새 캐시 필요**: `data/cache/`(256px × 36장, mode 0)는 쓸 수 없음 → 아래 2절 | **필수 차이 아님, 새 캐시 필요** | data_process/s07_simple_tile.py 19–68, dataset.py 205–208 |
| 모자이크 배치 | 8×8, **열 우선**(`hconcat([vconcat(row) ...])`: 0~7번 타일이 첫 번째 열) | 같음 | 같은 열 우선 배치로 캐시에 저장 (Model 1은 행 우선) | 같음 | dataset.py 89–91, kernel.py 60–62 |
| 학습 때 mode 섞기 | `mode_aug: True`: 학습 때 50% 확률로 mode 2 타일, 검증은 mode 0만 | 같음 | 같음 (mode 0·2 캐시 둘 다 필요) | 같음 | final_1.yaml 24, dataset.py 304–322 |
| 타일 순서 섞기 | 설정 키 `random_tile_train`, `random_rotate_tile`를 Dataset은 `random_tile`, `rotate_tile`로 읽음 → addict는 없는 키를 빈 Dict(거짓)로 돌려줘서 **실제로는 꺼짐** | 같음 | 끔 (원본의 실제 동작을 따름) | 같음 | final_1.yaml 18–20, dataset.py 159–162, factory.py 155, req 2 (addict 2.2.1) |
| 입력 전처리 | PNG를 cv2로 읽어 **RGB**로 바꿈 → float32 → `255 − x` → `/255` → 1536으로 resize(크기가 같아 변화 없음) → 증강 → ToTensorV2. 평균·표준편차 정규화 없음 | 같음 | 같음 (RGB, 반전, /255, 증강은 float 이미지에) | 같음 | dataset.py 266–278, factory.py 51 |
| 라벨 | 10칸: 앞 5칸 ISUP 순서형 + 뒤 5칸 Gleason 첫 숫자 순서형(`negative`는 0) | 같음 | 같음 | 같음 | dataset.py 216–219, 248–250 |
| 학습 라벨 출처 | 원래 라벨(`train-5kfold.csv`) | final_1 OOF로 잡음을 뺀 라벨 | final_1: 원래 라벨 / final_2: 우리 final_1 OOF로 만든 라벨 | 같음 (단계 순서대로) | final_1.yaml 15, final_2.yaml 15–18 |
| 제외 슬라이드 | `NOT_GOOD_IMAGE_IDS` = 3790f55c 1장 | 같음 | `data/exclude.csv` (같은 1장) | 같음 | dataset.py 9–17, 187–188 |
| 손실 | `BCEWithLogitsLoss(reduction=mean)`, 10칸. `weight`는 설정에 있지만 손실에 전달되지 않음(모두 1이라 영향 없음) | 같음 | 같음 | 같음 | final_1.yaml 60–65, factory.py 121–134 |
| optimizer | Adam, lr 3e-5, amsgrad False | 같음 | 같음 | 같음 | final_1.yaml 47–53 |
| 스케줄러 | `GradualWarmupScheduler(×10, 1 epoch)` → `CosineAnnealingLR(T_max=30)`, epoch 단위 | 같음 | 같은 lr 곡선을 직접 구현(epoch 1: 3e-5, 이후 3e-4에서 cosine T=30) | 동등 (`warmup_scheduler`·Lightning 없이) | final_1.yaml 54–58, trainer.py 164–181 |
| epoch / 사용 가중치 | 30 epoch, **마지막(latest)** 가중치로 OOF 계산 | 30 epoch, latest 가중치로 제출 | 같음 | 같음 | final_1.yaml 8, train.py 59–81, kernel.py 1088 |
| 배치 / 누적 / 워커 | 배치 6, gradient 누적 2(실효 배치 12), num_workers 4, 학습 `drop_last=True` | 같음 | 같음 (워커 수는 처리량 보고 조정 가능) | 같음 | final_1.yaml 9, 37–38, trainer.py 205–213 |
| 정밀도 | fp16, **apex O1** (`use_amp`, `amp_level: O1`) | 같음 | PyTorch 내장 AMP(`torch.autocast` fp16 + `GradScaler`) | **필수 차이**: apex는 별도 빌드가 필요하고 유지보수가 끊김. 동작이 가장 가까운 내장 AMP로 대체 | final_1.yaml 4–5, train.py 159–160 |
| 학습 프레임워크 | pytorch-lightning 0.8.5, `deterministic=True`, seed 1222 | 같음 | 우리 학습 루프(Model 1과 같은 구조), seed 1222, cudnn deterministic | 동등 | train.py 148–165, final_1.yaml 3, req 104 |
| mixup / cutmix | 둘 다 끔 | 같음 | 끔 | 같음 | final_1.yaml 26–28 |
| 증강 (final_1) | Transpose, HorizontalFlip, VerticalFlip, RandomRotate90 (각 p .5), ShiftScaleRotate(rotate 10, shift .05, scale .05, p .5), OneOf[ElasticTransform(alpha 120, sigma 6, **alpha_affine 3.6**), GridDistortion, OpticalDistortion(distort .1, **shift .1**)] p .5, albumentations 0.4.1 | – | albumentations 2.0.8로 같은 값. 테두리가 생기는 증강은 `border_mode=cv2.BORDER_REFLECT_101` 명시(0.4.1 기본값) | **필수 차이**: 2.x의 `ElasticTransform`에는 `alpha_affine`이, `OpticalDistortion`에는 `shift_limit`이 없음 | final_1.yaml 67–100, req 3 |
| 증강 (final_2) | – | Transpose, HorizontalFlip, VerticalFlip (각 p .5), ShiftScaleRotate(rotate 10, shift·scale 기본값 .0625·.1, p .5), RandomBrightnessContrast(.2, .2, p .5), Cutout(36개, 128px, fill 0, p .5) | 같은 값. Cutout → `CoarseDropout(36개, 128×128 고정, fill 0)` | 동등 (Model 1과 같은 대체) | final_2.yaml 70–96 |
| 검증 | 증강 없음, mode 0, 10칸 손실 + 앞 5칸 손실, 앞 5칸 sigmoid 합 반올림으로 QWK(전체·기관별) | 같음 | 같음 | 같음 | trainer.py 100–162 |
| fold | `train-5kfold.csv`: 중복 그룹(imghash 0.90 CSV)을 같은 fold에 두고 `MultilabelStratifiedKFold(5, seed 1222)`를 Gleason 점수 × 기관으로 층화. fold 번호 1~5 | 같은 fold, 제출에는 fold **1·4·5**만 사용 | `data/folds.csv`(phash 그룹 + StratifiedGroupKFold, ISUP × 기관 층화, fold 0~4) | 승인됨 (프로젝트 공통 fold). 층화 기준(Gleason 대 ISUP)과 그룹 방식이 원본과 다름 | data_process/s00_make_k_fold.py 39–97, submitted_notebook.ipynb (`for k in [1, 4, 5]`) |

## 1-1. 타일 순서 섞기가 실제로 꺼져 있던 근거
- 설정(`src/configs/final_1.yaml` 18–20, `final_2.yaml`도 같은 줄)의 키 이름은 `random_tile_train: True`, `random_rotate_tile: False`, `random_tile_white: False`다.
- Dataset(`src/dataset.py` 159–162)은 학습 단계에서 `conf_dataset.random_tile`, `conf_dataset.rotate_tile`, `conf_dataset.random_tile_white`를 읽는다. 앞의 두 키는 설정에 없다.
- 설정은 `addict.Dict`로 읽는다(`src/factory.py` 7, 152–155, `docker/requirements.txt` 2: addict 2.2.1). addict는 없는 키에 접근하면 오류 대신 빈 `Dict`를 돌려주고, 빈 `Dict`는 거짓이다.
- 그래서 `tile_augmentation`(`src/dataset.py` 32, 43)의 `if random_rotate and ...`, `if random_tile and ...` 조건이 항상 거짓이 되어 타일 회전·순서 섞기가 실행되지 않는다. `random_tile_white`는 키가 맞지만 값이 False다.
- 우리 구현은 이 실제 동작(셋 다 끔)을 따른다.

## 2. 입력 타일: 새 캐시가 필요하다

- 지금 캐시 `data/cache/tiles_mode0.npy`는 Model 1용(256px × 36장, 행 우선, mode 0)이라 Model 2에 쓸 수 없다.
- Model 2는 level 1에서 **192px × 64장**을 골라 **열 우선** 8×8(1536×1536)로 붙인 모자이크가 필요하다.
  - 학습 때 50% 확률로 mode 2(96px 이동)를 쓰고, OOF·추론은 mode 0과 mode 2를 평균하므로 **mode 0과 mode 2 두 세트**가 필요하다.
- 크기: 장당 1536 × 1536 × 3 = 7.08MB. 10,616장이면 mode 하나 75.1GB, 두 mode 150.3GB. 디스크 여유는 460GB다.
- 시간 추정: Model 1 타일을 TIFF에서 PNG 두 세트로 만드는 데 12.2분(16 프로세스), PNG를 캐시로 바꾸는 데 mode당 약 1분 걸렸다. Model 2를 TIFF에서 캐시로 바로 쓰면 15분 안팎으로 본다.
- 만드는 방법(계획): `make_tiles.py`의 타일 선택 함수 `select_tiles(img, tile=192, n_tiles=64, mode)`를 그대로 import하고, 열 우선 배치 함수만 새로 둔다. 기존 Model 1 코드와 파일은 바꾸지 않는다.

## 3. 노이즈 제거 규칙 (원본 근거)

1. **OOF 계산** (kernel.py 로컬 모드):
   - final_1을 fold 1~5에서 각각 30 epoch 학습한다.
   - fold마다 검증 슬라이드를 **latest(30 epoch) 가중치**로 예측한다(1088). TIFF level 1에서 바로 타일을 만들고, 전처리는 `255 − x`, `/255`다(69–120).
   - TTA: `ttach`로 HorizontalFlip × VerticalFlip × Rotate90(0°, 90°, 180°), 12가지 변환의 **로짓 평균**을 낸다(1175–1178, ttach wrappers.py 75–92).
   - 예측값 = 앞 5칸 sigmoid 합. mode 0 예측과 mode 2 예측을 **평균**한 것이 `probs_raw`다(978–1006).
   - fold 1~5 결과를 합쳐 `local_preds_final_1_efficientnet-b1.csv`로 저장한다(s12 71–80, kernel.py 1238–1244).
2. **Model 1용 제거** (s12 `remove_noisy`, 8–12, 84–87):
   - `|isup_grade − probs_raw| > 1.6`인 슬라이드를 뺀다.
   - 결과 `..._removed_noise_thresh_16.csv`를 Model 1이 학습 데이터로 읽는다(train_famdata-kfolds.py 110).
3. **Model 2(final_2)용 제거** (s12 `remove_noisy3`, 15–55, 89–98):
   - 기관별·등급별 임계값을 쓴다.
     - radboud: 등급 0~5 순서로 `[1.3, 0.8, 0.8, 0.8, 0.8, 1.3]`
     - karolinska: 등급 0~5 순서로 `[1.5, 1.0, 1.0, 1.0, 1.0, 1.5]`
   - 결과 `..._removed_noise_thresh_rad_13_08_ka_15_10.csv`를 final_2가 읽는다(final_2.yaml 18).
4. **제거 대상**: 제거된 슬라이드는 학습 CSV 자체에서 빠지므로 **학습과 검증 양쪽에서** 빠진다. fold는 `kfold` 열 그대로 쓴다(dataset.py 182–185).

## 4. 필수 차이 요약 (2026-11-28 사용자 결정: 1·2는 제안대로, 3은 대체안 A)

1. **모델 가중치**: efficientnet_pytorch 대신 timm `tf_efficientnet_b1.aa_in1k`(Model 1 결정과 같은 이유). 원본 가중치와 수치가 같은지는 확인하지 못한다.
2. **fp16 방식**: apex O1 대신 PyTorch 내장 AMP(fp16 autocast + GradScaler).
3. **final_1 증강 두 값**: albumentations 2.x에서 `ElasticTransform(alpha_affine=3.6)`과 `OpticalDistortion(shift_limit=0.1)`을 지정할 수 없다.
   - 대체안 A: 두 값만 빼고 나머지는 원본 값을 쓴다. alpha_affine 3.6은 1536px 이미지에서 3점 위치를 ±3.6px만 흔드는 아주 작은 아핀 변환이다.
   - 대체안 B: 같은 OneOf 가지 안에서 ElasticTransform 앞에 작은 `Affine`을 따로 넣어 흉내 낸다.
