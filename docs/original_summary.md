# PANDA 1위 원본 요약 (Team PND)

원본: `~/바탕화면/Kaggle/ref/Kaggle-PANDA-1st-place-solution` (commit `216cb3a`, CC-BY-NC 4.0).
최종 제출은 **Model 1(arutema, B0)** 과 **Model 2(fam_taro, B1)** 를 0.5 : 0.5로 평균한 앙상블이다.
두 모델 모두 노이즈를 제거한 라벨로 학습했다.

## 1. 타일 규칙 (Model 1, 2 공통 알고리즘: `get_tiles`)
- TIFF **level 1**(가로세로 1/4)을 RGB로 읽는다.
- 타일 크기의 배수가 되도록 **흰색(255)으로 패딩**한다. 여기에 `tile × mode // 2`만큼 더 패딩해 격자를 옮긴다(위/아래, 좌/우에 반씩 나눔).
  - mode 0: 이동 없음. mode 2: 타일 크기의 절반만큼 이동(256px 타일이면 128px).
- 격자로 자른 뒤 **픽셀 합이 작은(조직이 많은) 순서**로 N장을 고른다. N장보다 적으면 흰 타일로 채운다.
- 고른 순서대로 √N × √N 모자이크로 붙인다. 입력은 `255 − 이미지`로 반전하고 `/255`만 한다(평균·표준편차 정규화는 없음).

| | Model 1 (arutema) | Model 2 (fam_taro) |
|---|---|---|
| 타일 | 256px × 36장, 6×6 → 1536 | 192px × 64장, 8×8 → 1536 |
| mode 2 이동량 | 128px | 96px |
| 학습 입력 | 미리 만든 `train_256_36/*.npz` (생성 코드는 공개 안 됨) | 타일 PNG(mode 0, 2 두 세트), 학습할 때 50% 확률로 mode 2 사용 |
| 추론 | mode 0과 mode 2 결과의 평균, TTA(flip, rot90) | mode 0과 mode 2 결과의 평균, TTA |

## 2. 모델
- **Model 1**: EfficientNet-B0(ImageNet 사전학습), 평균 풀링, Linear 5개 출력.
- **Model 2**: EfficientNet-B1, GeM 풀링 → SE 블록 → Dropout → Linear 10개 출력.

## 3. Loss와 라벨
- 둘 다 `BCEWithLogitsLoss`로 순서형(ordinal) 이진 라벨을 학습한다.
  - Model 1: ISUP 등급 g를 5칸 중 앞 g칸만 1로 만든 벡터로 쓴다.
  - Model 2: 같은 5칸에 Gleason primary 5칸을 더해 10칸으로 쓴다.
- 예측값은 앞 5칸의 sigmoid 합이고, 반올림해 등급으로 쓴다.
- Model 1은 학습 중 30% 확률로 mixup을 쓴다(λ ~ Beta(1,1), 라벨도 같은 비율로 섞음).

## 4. 학습 설정
| | Model 1 | Model 2 |
|---|---|---|
| Optimizer | Adam, 최대 lr 1e-4 | Adam, 최대 lr 3e-4(기본 3e-5 × 10) |
| 스케줄 | 1 epoch 동안 ×10 warmup 후 Cosine | 1 epoch 동안 ×10 warmup 후 Cosine(T=30) |
| Epoch | 30 epoch로 설정했지만 **20 epoch에서 저장하고 중단** | 30 epoch |
| Batch | 3 | 6, grad_acc 2, fp16(apex O1) |
| 증강 | albumentations(타일별) | Transpose, Flip, ShiftScaleRotate, 밝기·대비, Cutout(36개 구멍, 128px) |
| Fold | StratifiedKFold 5개(seed 42), 5개 모두 사용 | imagehash로 묶은 그룹 기준 5-fold 중 1, 4, 5번만 사용 |

## 5. 노이즈 제거 규칙
1. 원래 라벨로 B1 모델(`final_1`, Model 2와 같은 구조)을 5-fold로 학습하고, 검증 fold의 예측값(`probs_raw`)을 모은다.
2. Model 1용: `|isup_grade − probs_raw| > 1.6`인 슬라이드를 뺀다.
3. Model 2용: 기관별·등급별로 다른 임계값을 써서 뺀다.
   - Radboud: 등급 0~5 순서로 `[1.3, 0.8, 0.8, 0.8, 0.8, 1.3]`
   - Karolinska: 등급 0~5 순서로 `[1.5, 1.0, 1.0, 1.0, 1.0, 1.5]`

## 6. 계획서 4-3절과 다른 점
계획서 4-3절은 level 1, 256px 36장, 6×6 모자이크, 128px 이동 2세트다.

| 항목 | 계획서 4-3 | 원본 Model 1 | 원본 Model 2 | 판단 |
|---|---|---|---|---|
| 해상도 | level 1 | level 1 | level 1 | 같음 |
| 타일 크기·개수 | 256px × 36 | 256px × 36 | 192px × 64 | Model 1과 같음 |
| 모자이크 | 6×6 (1536) | 6×6 (1536) | 8×8 (1536) | Model 1과 같음 |
| 이동 2세트 | 128px | 추론에서만 mode 0/2 사용, 학습 세트 규칙은 공개 안 됨 | 96px, 학습 때 50% 확률로 섞음 | 계획이 Model 1 추론과 같음 |
| 타일 선택 | 정하지 않음 | 픽셀 합 오름차순, 흰색 패딩 | 같음 | 원본 규칙을 따라야 함 |
| 저장 형식 | JPEG(12단계) | npz(무손실) | PNG(무손실) | **다름**: JPEG는 손실 압축 |
| 입력 전처리 | 정하지 않음 | `255 − x`, `/255`, BGR 순서 | `255 − x`, `/255`, RGB 순서 | 학습 코드에서 맞춰야 함 |

**확정 사항(2026-11-27):**
- 타일 규칙은 Model 1 규칙을 따른다: level 1, 256px × 36장, 6×6, mode 0과 mode 2(128px 이동) 두 세트, 픽셀 합 오름차순 선택, 흰색 패딩.
- 저장 형식은 무손실 PNG로 한다.

## 7. Fold (우리 방식, 2026-11-27 확정)
- 원본 Model 1은 `StratifiedKFold(5, shuffle=True, random_state=42)`를 `isup_grade`로 층화해 썼다. 중복 슬라이드를 고려하지 않았다.
- 원본 Model 2는 `duplicate_imgids_imghash_thres_090.csv`(2,121장, 631그룹, 최대 131장)로 중복 그룹을 같은 fold에 넣고, `MultilabelStratifiedKFold`(seed 1222)를 썼다.
- 우리는 Model 1에도 그룹 기준을 적용해 `StratifiedGroupKFold(5, shuffle=True, random_state=42)`를 쓴다.
  - 층화 라벨: `data_provider × isup_grade` (12개 범주)
  - 그룹: level 2 썸네일의 phash(64비트, `imagehash.phash(hash_size=8)`), 해밍 거리 6 이하(유사도 1 − d/64 ≥ 0.90)인 쌍을 연결 요소(union-find)로 묶는다.
  - 결과: 전체 8,293그룹(2장 이상 783그룹, 3,106장), 최대 그룹 197장, 20장 초과 17그룹. fold 간 등급 비율 차이 최대 0.09%p.
  - 큰 그룹은 "가는 조직 띠" 모양 슬라이드가 연쇄로 이어진 것이다. 누수를 줄이는 쪽으로 넉넉하게 묶는 것을 택했다.
  - phash는 중앙값 기준이라 1인 비트가 항상 32개이고, 그래서 해밍 거리는 짝수만 나온다(0.90 ⇔ d ≤ 6, 다음 단계는 d ≤ 4).
- 결과 파일: `data/folds.csv` (image_id, fold, group, provider, isup; 10,616행; 읽기 전용, 다시 만들지 않는다). 만든 코드: `scripts/make_folds.py`.
- 제외 슬라이드(`data/exclude.csv`, 1장)도 folds.csv에 남아 있다. 학습 코드에서 exclude.csv로 뺀다.

## 오류 분석 TODO (재현 단계에서는 하지 않음)
- [ ] 펜·마킹 잉크 타일. 재현 단계에서는 원본처럼 따로 처리하지 않는다. 학습 후 오류 분석에서 다음을 본다.
  - 근거(notebooks/05_pen_tiles.ipynb): 펜 의심 629장(`data/pen_suspect.csv`)에서 36장 중 잉크 타일 평균 12.6장(35%), 가장 어두운 1순위 타일이 잉크일 확률 69%, 절반 이상이 잉크인 슬라이드 131장. control 629장 중 12.4%에도 잉크 타일이 있다.
  - 할 일: 검증 fold 오차를 펜 의심/아님, 잉크 타일 수 구간별로 나눠 비교한다. 차이가 크면 (a) 잉크 픽셀을 흰색으로 지운 뒤 다시 타일 선택, (b) 잉크 타일 제외, (c) 슬라이드 가중치 낮춤을 비교 실험한다.
  - 슬라이드별 잉크 타일 수: `data/pen_tiles.csv` (펜 의심 + control만). 전체가 필요하면 `scripts/pen_tiles.py`를 확장한다.

## 학습 코드 TODO (입력 전처리)
- [ ] 모자이크를 `255 − x`로 반전한다. 원본은 흰 배경이 0이 되도록 바꾼다.
- [ ] `/255`로 0~1 범위로 맞춘다. 원본에는 ImageNet 평균·표준편차 정규화가 없다. 쓸지 말지 따로 정한다.
- [ ] 채널 순서를 하나로 정한다.
  - 원본 Model 1은 학습할 때 `cv2.imread`로 읽어 BGR이었고, 추론에서는 TIFF RGB를 `[:, :, ::-1]`로 바꿔 BGR로 맞췄다.
  - 우리 PNG는 `cv2.imwrite`로 저장하므로 `cv2.imread`로 읽으면 BGR이 된다. 학습과 추론에서 같은 순서를 쓴다.

## 참고 파일
- 타일: `src/data_process/s07_simple_tile.py`, `train_famdata-kfolds.py`의 `get_tiles`
- 추론과 앙상블: `submitted_notebook.ipynb`
- Model 2 설정: `src/configs/final_2.yaml`
- 노이즈 제거: `src/data_process/s12_remove_noise_by_local_preds.py`
- 확인 못 한 것: Model 2 설정의 `random_tile_train` 키는 `dataset.py`가 읽는 `random_tile` 키와 이름이 달라, 타일 순서 섞기가 실제로 적용됐는지 확인하지 못했다.
