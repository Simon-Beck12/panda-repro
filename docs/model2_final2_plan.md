# Model 2 final_2 (B1) 5 fold 학습 계획

작성 2026-11-29. 학습은 아직 시작하지 않았다. 원본 근거는 `docs/model2_train_config.md`(final_2 열)와 albumentations 0.4.1 소스(`data/ref_pkgs/albu041/`, PyPI sdist).

## 1. 무엇을 학습하나
- 원본 `src/configs/final_2.yaml`: final_1과 학습 설정이 같다(B1 GeM·SE·Dropout 10칸, 192px × 64 열 우선, 50% mode 2, Adam 3e-5 ×10 warmup → cosine T=30, 30 epoch, 배치 6 × 누적 2, fp16, latest 가중치). 다른 점은 **라벨**과 **증강** 두 가지다.
  - 라벨: final_1 OOF 기준 기관·등급별 제거 목록 `outputs/model2/noise_removed_final2_rad13_08_ka15_10.csv`(1,287장). 학습·검증 양쪽에서 뺀다.
  - 증강: Transpose, HorizontalFlip, VerticalFlip (각 p .5), ShiftScaleRotate(rotate 10, shift .0625, scale .1, p .5), RandomBrightnessContrast(.2, .2, p .5), Cutout(36개, 128px, fill 0, p .5).
- fold: `data/folds.csv` 0~4 전부. 원본은 제출에 fold 1·4·5(원본 번호)만 썼지만, OOF로 비교하려고 5개 모두 학습한다.
- 실행: `scripts/train_m2.py --config final2 --remove-list ... --out-root outputs/model2_final2 --wandb --wandb-group model2_final2`, fold 0~4를 tmux 한 세션에서 차례로(실행 스크립트는 run_folds_m2.sh와 같은 방식, 학습 PID `$!`를 감시 스크립트에 넘김, GPU 90℃·NaN·epoch 10 이후 QWK 0.70 미만이면 멈춤). 로그는 `grep --line-buffered`로 남긴다.

## 2. fold별 장수와 시간 추정

| fold | 학습 장수 (final_1 → final_2) | 검증 장수 | 추정 시간 |
|---|---|---|---|
| 0 | 8,492 → 7,467 | 2,123 → 1,861 | 1.87시간 |
| 1 | 8,491 → 7,449 | 2,124 → 1,879 | 1.84시간 |
| 2 | 8,492 → 7,471 | 2,123 → 1,857 | 1.84시간 |
| 3 | 8,492 → 7,446 | 2,123 → 1,882 | 1.84시간 |
| 4 | 8,493 → 7,479 | 2,122 → 1,849 | 1.88시간 |
| 합계 | 남는 슬라이드 9,328 | | **약 9.3시간** (+ OOF 예측 약 45분) |

2026-11-30 갱신: 새 증강으로 fold 0을 1 epoch 두 번 재 보니 242초, 238초였다. fold당 약 2.0시간, 5 fold 약 **10.0시간**으로 고친다.

추정: fold별 final_1 실측 epoch 시간(학습·검증)을 장수 비율로 줄이고 30 epoch를 곱했다. channels_last를 쓰면 아래 3절 결과만큼 줄어든다.

## 3. channels_last 1 epoch 시험 (deterministic 켬)
- 시험 방법: final_1 설정·fold 0·1 epoch(학습 8,492장), seed 1222, deterministic 켬. 기본 레이아웃을 두 번(기존 1 epoch 시험, 재실행), channels_last를 한 번 돌렸다. 요약은 `outputs/model2/cl_test_summary.csv`.

| 실행 | epoch 시간 | 학습 처리량(GPU) | 검증 loss | QWK | 기본 대비 |
|---|---|---|---|---|---|
| 기본, 기존 시험 | 267.0초 | 34.1 img/s | 0.3086 | 0.7149 | – |
| 기본, 재실행 | 270.5초 | 33.4 img/s | 0.2952 | 0.7310 | – |
| channels_last | 179.3초 | 51.6 img/s | 0.3145 | 0.7097 | **1.50배 빠름** |

- **속도:** epoch 시간이 33% 줄어든다. fold당 1.84~1.88시간 → 약 1.24시간, 5 fold 9.3시간 → 약 **6.2시간**으로 추정한다(장수 비율은 같다고 가정).
- **결과값 (같은 가중치, 같은 입력):** 가중치를 고정하고 형식만 바꿔 검증 60장을 예측했다(`scripts/check_channels_last.py`, `outputs/model2/cl_check.json`).
  - fp32: 로짓 최대 차이 0.0163, sigmoid 합 최대 차이 0.0104, 등급이 바뀐 슬라이드 60장 중 1장. AMP fp16: 0.0156 / 0.0082 / 0장.
  - 같은 배치 1 step의 기울기는 상대 차이 5.4%, 손실 0.0996 대 0.1001이다. 기본 레이아웃끼리 다시 계산하면 로짓·기울기 차이가 모두 0이다.
  - 즉 channels_last는 결과를 비트 단위로 같게 유지하지 않는다. 크기는 작지만 0은 아니다.
- **결과값 (1 epoch 학습):** 검증 loss와 QWK는 기본 두 번(loss 0.295~0.309, QWK 0.715~0.731)보다 조금 나쁜 쪽(0.3145, 0.7097)이다. 기본 두 번끼리도 이만큼 차이가 나므로, 이 시험만으로 차이가 channels_last 때문이라고도, 아니라고도 할 수 없다(실행 3회).
- **기본 두 번의 결과가 왜 다른가:** 같은 seed와 deterministic인데도 다르다. 원인은 **증강 난수가 고정되지 않은 것**이다. albumentations 2.x는 `Compose(seed=None)`이면 전역 seed(`numpy`, `random`, `torch`)를 따르지 않는다. 같은 전역 seed로 `final1_transform`, `final2_transform`, Model 1의 `train_transform`을 각각 두 번 만들어 같은 이미지에 적용하면 5번 모두 결과가 달랐고, `set_random_seed`를 주면 5번 모두 같았다.


## 4. 원본 final_2와 다른 점

| 항목 | 원본 final_2 | 계획 | 분류 |
|---|---|---|---|
| 모델 가중치 | efficientnet_pytorch B1 | timm `tf_efficientnet_b1.aa_in1k` | 확정 차이(사용자 결정, final_1과 같음) |
| fp16 | apex O1 | PyTorch AMP | 확정 차이(사용자 결정) |
| fold | train-5kfold(Gleason×기관 층화, 원본 번호 1~5), 제출은 1·4·5 | folds.csv 0~4, 5개 모두 | 승인됨 |
| 제거 목록 | 원본 0622 예측으로 만든 CSV(1,488장) | 우리 final_1 OOF로 만든 목록(1,287장, 겹침 54%) | 단계 순서대로(값은 다름) |
| ShiftScaleRotate | float 이미지, REFLECT_101 | uint8 반전 이미지, REFLECT_101 명시 | 동등(픽셀당 최대 0.5/255 반올림) |
| RandomBrightnessContrast | float 이미지에서 `img*α + β` 뒤 **0~1로 자름**(0.4.1 functional.py 1237–1250, `@clipped` 25–32) | GPU에서 float로 같은 식과 같은 자르기 | 동등. 2026-11-30 정정: 처음에는 "자르지 않음"이라고 잘못 적었다(`@clipped` 데코레이터를 놓침) |
| **Cutout** | 구멍 중심을 이미지 전체(가장자리 포함)에서 고르고 경계에서 자름 → 가장자리 구멍은 작아짐(0.4.1 transforms.py 1468–1484) | GPU에서 원본과 같은 구멍 분포(`src/panda_repro/augment_f2.py`) | 같음(대체안 A로 구현) |
| 메모리 형식 | 기본(NCHW) | 3절 결과에 따라 channels_last 선택 | 결과값 영향은 3절 |

### 결정이 필요한 두 증강의 대체안
- **대체안 A(원본과 같게)**: 워커는 기하 증강(Transpose·Flip·SSR)만 uint8로 하고, 밝기·대비와 Cutout은 **원본 순서대로 GPU에서 float로** 적용한다. 워커가 각 이미지의 매개변수(적용 여부, α·β, 구멍 36개 좌표)를 함께 넘긴다. α = 1 + U(−0.2, 0.2), β = U(−0.2, 0.2)(0.4.1 get_params), 구멍 중심 = randint(0, H), randint(0, W), 경계에서 자름. 밝기·대비 뒤 0~1로 자르는 것까지 원본과 같다(2026-11-30 정정).
- **대체안 B(이전 코드)**: uint8 증강 유지. 밝기·대비는 원본과 반올림 차이뿐이고(2026-11-30 정정), 구멍 위치 분포가 다르다.

### 참고: Model 1에도 같은 Cutout 차이가 있었다
Model 1 원본(albumentations 0.4.1 `Cutout`)도 같은 구멍 분포를 쓴다. 우리 Model 1(C0·C1)은 `CoarseDropout`(구멍이 항상 안쪽)으로 학습했다. `docs/model1_train_config.md`에서 이 항목을 "동등"으로 적은 것은 틀렸다(문서 수정은 승인 후). C0·C1은 같은 조건이라 둘 사이 비교에는 영향이 없다.

## 5. 새로 확인한 문제: 지금까지의 학습은 seed로 재현되지 않는다
- 원인은 3절 마지막 항목(증강 난수)이다. 영향: C0(B0 5 fold), C1(B0 재학습), final_1(B1 5 fold) 모두 같은 seed로 다시 돌려도 같은 결과가 나오지 않는다.
- 지난 보고에서 C0·C1 차이에 섞인 흔들림을 "cudnn deterministic을 끈 탓"이라고 적은 것은 불완전했다. 증강 난수 쪽이 더 큰 원인일 가능성이 크지만, 두 원인의 크기를 나눠 재지는 않았다.
- 기본 레이아웃 1 epoch의 두 번 실행에서 검증 loss 0.295~0.309, QWK 0.715~0.731로 흔들렸다(final_1, fold 0, warmup epoch이라 원래 변동이 큰 구간이다). C0와 C1의 차이(+0.0009~+0.0018)를 노이즈 제거 효과로 단정할 수 없다는 뜻이다.
- 제안(승인 필요): 앞으로의 학습(final_2)부터 워커마다 `torch.initial_seed()`로 `set_random_seed`를 걸어 증강 난수를 고정한다. 이미 끝난 C0·C1·final_1은 다시 학습하지 않으면 바뀌지 않는다. 지금까지 결과 문서에는 "seed로 재현되지 않음"을 적는다.

## 6. 결정 (2026-11-30 사용자)
1. Cutout·밝기·대비: 대체안 A(원본 0.4.1과 같게, GPU float).
2. channels_last: 쓰지 않음.
3. 증강 난수 고정: final_2부터 적용(워커마다 `torch.initial_seed()`로 고정, `worker_init_f2`).
