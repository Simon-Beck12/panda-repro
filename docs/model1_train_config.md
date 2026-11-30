# Model 1 (B0) 학습 설정: 원본 vs 우리 구현

근거: 원본 `train_famdata-kfolds.py` (줄 번호), `docker/requirements.txt`, `docs/original_summary.md`.
"차이" 열: **같음**, **동등**(구현 방식만 다르고 동작은 같게 맞춤), **승인됨**(이미 사용자가 정함), **확정 차이**(원본대로 할 수 없어 대체안을 사용자가 정함).

| 항목 | 원본 Model 1 | 우리 구현(계획) | 차이 | 근거 |
|---|---|---|---|---|
| 모델 | EfficientNet-B0, `efficientnet_pytorch==0.6.3` `from_pretrained`(ImageNet, TF 원본 가중치), 평균 풀링 → `Linear(1280, 5)` | timm `tf_efficientnet_b0.aa_in1k`(TF 원본 AutoAugment 가중치 이식, TF same padding) → `Linear(1280, 5)` | **확정 차이**: efficientnet_pytorch는 2021년 이후 유지보수가 끊겨 최신 PyTorch·CUDA 12.8 환경과 호환이 불확실함. 같은 TF 원본 가중치를 제공하는 timm으로 대체(사용자 결정). 원본 가중치와 수치 동일성은 확인하지 못함 | 188–203, req 24 |
| 학습 중 모델 모드 | `train_epoch`가 `model.eval()`로 학습 (BN 통계 고정, dropout 끔) | 그대로 `model.eval()`로 학습 | 같음 (원본 특이점 유지) | 474–476 |
| 입력 데이터 | `input/train_256_36/{id}.npz` 1536×1536 (만드는 코드 비공개) | `data/cache/tiles_mode0.npy` (같은 `get_tiles` 규칙, mode 0, PNG와 픽셀 동일) | **확정 차이**: npz를 다시 만들 수 없음. 같은 규칙으로 만든 캐시로 대체(사용자 결정) | 342–344, 255–281 |
| 입력 전처리 | `255 − x`(반전), `/255`, 정규화 없음, 채널 BGR(cv2로 읽음, 추정) | RGB → BGR로 바꾼 뒤 `255 − x`, 증강, `/255` | 동등 (npz 내용이 반전·BGR이라는 것은 추정) | 331, 399, `get_tiles` 경로 |
| 학습 라벨 | 노이즈 제거 라벨: B1(`final_1`) 5-fold OOF에서 `\|isup − pred\| > 1.6` 슬라이드 제거 | 지금은 원래 라벨(train.csv) | **확정 차이**: 노이즈 제거용 B1 OOF가 아직 없어 당분간 원래 라벨로 학습(사용자 결정) | 110 |
| 라벨 형식 | 5칸 순서형: 등급 g면 앞 g칸 1 | 같음 | 같음 | 347–349 |
| 손실 | `BCEWithLogitsLoss` | 같음 | 같음 | 466 |
| mixup | 학습 때 30% 확률, λ ~ Beta(1,1), 두 이미지 모두 증강 후 섞고 라벨도 섞음 | 같음. 짝 이미지는 학습 세트에서 균등하게 뽑음. GPU에서 float32로 섞음. 원본은 섞은 뒤 uint8로 자름. 픽셀 최대 1/255 차이(사용자 승인) | 동등 (원본 `random_integers(0, len)`은 범위를 1 넘는 버그) | 355–372 |
| optimizer | Adam, 시작 lr `1e-4 / 10` | 같음 | 같음 | 25–26, 572 |
| 스케줄러 | `GradualWarmupScheduler`(×10, 1 epoch) → `CosineAnnealingLR(T=29)`, epoch 시작마다 `step(epoch−1)` | 같은 lr 곡선을 직접 구현(epoch 1: 1e-5, epoch k≥2: 1e-4·(1+cos(π(k−2)/29))/2) | 동등 (`warmup_scheduler` 패키지를 쓰지 않음) | 570–574, 588, req 146 |
| epoch | 30으로 설정, **20 epoch 모델을 저장해 사용** | 스케줄은 30 기준, 20 epoch에서 저장·중단. 이번 시험은 1 epoch | 같음 | 27, 606–608 |
| 배치 / 워커 | 배치 3, num_workers 8 | 같음 | 같음 | 22–23 |
| 정밀도 | fp32 (apex·AMP 없음) | fp32 | 같음 | 474–488 |
| 증강 | `ShiftScaleRotate(scale 0.25, rotate 180, p 0.5)`, `OneOf[HSV(0.2,0.2,0.2,p .5), BrightnessContrast(0.2,0.2,p .5)] p .9`, `Cutout(36개, 128px, fill 0, p .5)`, `Transpose`, `VerticalFlip`, `HorizontalFlip` (각 p .5), albumentations 0.4.1 | albumentations 2.0.8로 같은 값. `Cutout` → `CoarseDropout(num_holes_range=(36,36), hole 128×128, fill 0)`. 테두리가 생기는 `ShiftScaleRotate`는 `border_mode=cv2.BORDER_REFLECT_101`을 명시(0.4.1 기본값, 2.x 기본은 0=검정 채움) | **차이** (2026-11-30 정정, 처음에는 "동등"으로 잘못 적음): 0.4.1 `Cutout`은 구멍 중심을 이미지 전체(가장자리 포함)에서 고르고 경계에서 자른다. 2.0.8 `CoarseDropout`은 128×128 구멍을 항상 안쪽에 둔다(가장자리 32px이 가려지는 비율: 원본 방식 약 15%, 우리 약 4%). C0·C1은 이 상태로 학습했다. 또 증강 난수를 고정하지 않아 같은 seed로도 재현되지 않는다. 나머지 증강은 동등(API 이름·기본값만 맞춤) | 430–442, req 3 |
| 검증 | 증강 없음, `sigmoid` 합을 반올림, QWK(전체·기관별) | 같음 | 같음 | 496–522 |
| fold | `StratifiedKFold(5, seed 42)`, ISUP 층화 | `data/folds.csv`(StratifiedGroupKFold, phash 그룹, 기관×ISUP 층화) | 승인됨 | docs/original_summary.md 7절 |
| seed / cudnn | `torch.manual_seed(42)`, `np.random.seed(42)`, `cudnn.deterministic = True`, `cudnn.benchmark = False` | seed는 같음(인자로 바꿀 수 있게). cudnn은 설정하지 않음(PyTorch 기본값: deterministic False, benchmark False) | **차이**: deterministic을 켜지 않았다(표 작성 때 놓침, 2026-11-29 발견). C0와 C1을 같은 조건으로 비교하려고 C1도 끈 채 학습(사용자 결정). benchmark는 원본과 같다 | 97–100 |
| 추론 후처리 | mode 0과 mode 2 평균, hflip TTA, 기본 임계값 0.5·1.5·…·4.5로 반올림, Model 2와 0.5:0.5 평균 | 학습 단계에서는 해당 없음(나중에 추론 코드에서) | – | submitted_notebook.ipynb |

## 필수 차이 요약 (2026-11-28 사용자 결정: 아래 대체안으로 진행)
1. **학습 라벨**: 원본은 노이즈 제거 라벨로 학습했다. 이를 만들려면 먼저 Model 2 구조(B1)로 5-fold를 학습해 OOF를 얻어야 한다. 그 전까지는 원래 라벨로만 학습할 수 있다.
2. **모델 가중치**: timm `tf_efficientnet_b0.aa_in1k`로 확정. 이유: efficientnet_pytorch는 2021년 이후 유지보수가 끊겨 최신 PyTorch·CUDA 12.8 환경과 호환이 불확실함. 같은 TF 원본 가중치를 제공하는 timm으로 대체(사용자 결정). 수치 동일성은 미확인.
3. **입력 데이터**: 원본 npz 대신 같은 규칙으로 만든 우리 mode 0 캐시. 반전·BGR은 원본 코드의 다른 경로(`get_tiles`, 추론)를 근거로 한 추정이다.
