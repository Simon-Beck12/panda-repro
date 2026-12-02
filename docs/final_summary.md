# 최종 요약: Kaggle PANDA 1위 해법 재현

작성 2026-12-02. 이 문서로 재현을 마친다. 점수를 본 뒤에 모델이나 설정을 바꾸지 않았고, 새 학습과 추가 제출도 하지 않았다.

## 1. 결론
- 원본과 같은 결합 구조인 (a) C1 + final_2의 Kaggle 점수는 **public 0.89672 / private 0.93131**이다. 비교 기준(원본 제출 노트북을 원본 저자가 재현한 점수) 0.894 / 0.939와 비교하면 public은 0.0027 높고 private은 0.0077 낮다.
- **private이 낮은 원인은 확인하지 못했다**(5절).
- (a)와 (b)의 우열, 노이즈 제거의 효과도 확인하지 못했다(5절).

구성 요소
- **C0, C1:** Model 1(EfficientNet-B0). C0은 원래 라벨, C1은 노이즈 슬라이드 440장을 뺀 라벨로 학습했다.
- **final_1:** 노이즈 제거에 쓴 Model 2 구조(B1). 원래 라벨로 학습했고 제출에는 쓰지 않는다.
- **final_2:** 제출용 Model 2(B1). final_1의 OOF로 고른 1,287장을 빼고 학습했다.
- **(a) C1 + final_2:** 원본 재현. **(b) C0 + final_2:** 비교용. 둘 다 원값을 0.5:0.5로 평균한다.

## 2. CV (5 fold OOF)

| 구성 | 전체 QWK | 95% 구간 | karolinska | radboud | 2등급 이상 오차 |
|---|---|---|---|---|---|
| C0 (B0, 원래 라벨) | 0.8925 | [0.8855, 0.8986] | 0.8971 | 0.8633 | 584장 |
| C1 (B0, 440장 제거) | 0.8933 | [0.8861, 0.8997] | 0.8956 | 0.8663 | 573장 |
| final_1 (B1, 원래 라벨) | 0.9011 | 계산 안 함 | 0.9056 | 0.8742 | 504장 |
| final_2 (B1, 1,287장 제거) | 0.8968 | [0.8894, 0.9032] | 0.9098 | 0.8647 | 565장 |
| **(a) C1 + final_2** (원본 재현) | 0.9035 | [0.8965, 0.9095] | 0.9084 | 0.8777 | 511장 |
| (b) C0 + final_2 (비교) | 0.9062 | [0.8995, 0.9118] | 0.9140 | 0.8785 | 503장 |

지표 QWK, 임계값 0.5·1.5·…·4.5, 원래 라벨(train.csv)로 10,615장의 5 fold OOF를 합쳐 한 번에 채점했다(fp32, mode 0·2 평균, TTA 12개). 구간은 슬라이드 부트스트랩 1,000회이고 재학습 변동은 담지 않는다. 장수는 karolinska 5,455, radboud 5,160이다.

- 짝지은 차이: (a) − (b) −0.0026 [−0.0053, +0.0001], final_2 − final_1 −0.0043 [−0.0093, +0.0007], C1 − C0 +0.0008 [−0.0039, +0.0054]. 모두 구간이 0을 포함해 **우열 미확인**이다.
- 0.5:0.5 평균은 전체에서 단일 모델보다 높다: (a) − C1 +0.0102 [+0.0076, +0.0131], (a) − final_2 +0.0067 [+0.0039, +0.0099].
- 노이즈 목록은 final_1의 OOF로 만들었으므로 final_1, C1, final_2의 OOF는 서로 독립이 아니다. 남긴 슬라이드만으로 채점한 값은 선택 편향이 있어 이 표에 넣지 않았다(노트북 14의 6절).
- train.csv 10,616장 중 전체가 흰색인 1장(3790f55cad63053e956fb73027179707)은 처음부터 제외했다.

## 3. Kaggle

| 구성 | public | 기준 대비 | private | 기준 대비 |
|---|---|---|---|---|
| 비교 기준 (원본 제출 노트북 재현) | 0.894 | – | 0.939 | – |
| (a) C1 + final_2 (원본 재현) | 0.89672 | +0.0027 | 0.93131 | −0.0077 |
| (b) C0 + final_2 (비교) | 0.89574 | +0.0017 | 0.92581 | −0.0132 |
| (a) − (b) | +0.00098 | – | +0.00550 | – |

지표는 Kaggle이 채점한 QWK, 등급은 0.5:0.5 결합값을 np.round한 값, 집계는 public·private 분할 전체다. 각각 한 번씩 제출했다((a) 59197759, (b) 59205211). 기준은 소수 셋째 자리까지만 공개되어 있다. 대회 최종 제출 점수 0.904 / 0.940은 기준이 아니다.

- CV와 Kaggle 값은 서로 직접 비교할 수 없다. CV는 잡음이 있는 학습 라벨을 fold 모델 하나로 예측한 값이고, Kaggle은 테스트 슬라이드를 모델 8개로 예측한 값이다.
- CV에서는 (b)가, Kaggle에서는 public·private 모두 (a)가 높다.

## 4. 원본과 다른 점

각 항목이 점수에 준 영향은 **하나도 따로 재지 않았다.**

| 구분 | 원본 | 우리 |
|---|---|---|
| 사전학습 가중치 | efficientnet_pytorch 0.6.3 B0·B1 | timm `tf_efficientnet_b0/b1.aa_in1k`. 원본 가중치와 수치가 같은지 미확인 |
| fp16 (Model 2 학습) | apex O1 | PyTorch AMP |
| Model 1 입력 | 만드는 코드가 공개되지 않은 npz | 같은 타일 규칙으로 만든 캐시. npz의 내용(반전, BGR)은 추정 |
| fold | Model 1: StratifiedKFold. Model 2: 중복 그룹 + Gleason × 기관 층화 | 두 모델 공통 `folds.csv`: phash 그룹 + ISUP × 기관 층화 |
| 노이즈 제거 목록 | Model 1용 596장, Model 2용 1,488장 | 440장, 1,287장. Model 2용은 808장이 겹침(원본의 54.3%) |
| Model 2 제출 fold | 1·4·5 (원본 README: LB가 좋은 fold) | 0·3·4 (번호만 맞춤, 점수로 고르지 않음) |
| Model 1의 Cutout | 구멍 중심이 가장자리까지(0.4.1) | 구멍이 항상 안쪽(2.x). 가장자리 32px 평균 가림 비율 원본 방식 약 15%, 우리 약 4% |
| final_1 증강 | ElasticTransform alpha_affine 3.6, OpticalDistortion shift 0.1 | 두 값 없음(albumentations 2.x에 없음) |
| 난수·결정성 | seed 고정(원본 README는 재현 가능하다고 적음) | C0·C1·final_1은 증강 난수 미고정. Model 1은 cudnn deterministic도 켜지 않음 |
| Model 1 TTA | 테스트가 50장을 넘을 때만 | 항상 12개 |
| 실행 환경 | 대회 당시 환경 | Kaggle T4 1장, PyTorch 2.11, timm 1.0.30 |

같거나 같게 맞춘 것: 타일 규칙, 모델 머리 구조, 손실과 라벨 형식, 학습률 곡선, epoch 수와 쓰는 가중치, final_2 증강(0.4.1 식을 GPU에서 구현), 노이즈 제거 임계값, 제출 결합 방식(Model 1 fold 가중치 0.6·0.1×4, Model 2 세 fold 평균, 0.5:0.5). 자세한 내용은 [model1_train_config.md](model1_train_config.md), [model2_train_config.md](model2_train_config.md), [model2_final2_plan.md](model2_final2_plan.md)에 있다. model2_train_config.md는 계획 문서라 final_2의 Cutout을 CoarseDropout 대체로 적고 있으나, 실제 학습은 model2_final2_plan.md 6절의 결정(원본 0.4.1 방식)을 따랐다.

## 5. 확인하지 못한 것

**private이 기준보다 낮은 원인**
- 4절의 차이가 후보이지만, 어느 것이 얼마나 영향을 주었는지 나눠 재지 않았다.
- 차이의 통계적 크기도 모른다. 테스트 슬라이드별 예측과 라벨, 장수를 알 수 없어 구간을 계산할 수 없다.
- 추론 코드의 오류일 가능성은 줄였으나 없앤 것은 아니다. 학습 슬라이드 100장에서 타일 픽셀 차이 0, 기존 OOF와 등급 차이 0장이었고, Kaggle T4에서는 17장에서 로컬과 등급 차이 0장이었다. 테스트 슬라이드에서는 확인할 수 없다.

**재학습 흔들림**
- C0, C1, final_1은 증강 난수를 고정하지 않아 같은 seed로도 재현되지 않는다. 각각 한 번만 학습했으므로 다시 학습했을 때 점수가 흔들리는 크기를 모른다.
- 참고로 final_1 fold 0을 1 epoch씩 두 번 학습하면 검증 loss 0.309와 0.295, QWK 0.715와 0.731이었다. 변동이 큰 warmup epoch라 30 epoch 결과의 흔들림으로 옮겨 쓸 수 없다.
- final_2는 증강 난수를 고정했고 fold 0, 1 epoch, 워커 4개 조건에서 두 번의 결과가 완전히 같았다. 30 epoch 전체를 두 번 돌려 비교하지는 않았고, 다른 seed의 흔들림도 모른다.
- 그래서 (a)와 (b)의 차이, C1과 C0의 차이(노이즈 제거 효과), 기준과의 차이가 재학습 흔들림보다 큰지 판단할 수 없다.

**그 밖**
- pytest가 한 번 "1 failed, 74 passed"로 끝났다. 테스트 이름과 원인은 미확인이다. 이후 반복 실행(13회, -rf 10회)에서는 다시 나타나지 않았다.

## 6. 근거 파일
- CV: `outputs/ensemble/qwk_table.csv`, `outputs/ensemble/diff_table.csv`, `outputs/model2_final2/qwk_vs_final1.csv`, [노트북 14](../notebooks/14_final2_augment.ipynb)
- Kaggle: `outputs/kaggle_submit/scores.csv`, `outputs/kaggle_submit/score_table.csv`, [노트북 18](../notebooks/18_kaggle_scores.ipynb)
- 추론 확인: [노트북 15](../notebooks/15_kaggle_submission_check.ipynb), [노트북 16](../notebooks/16_kaggle_test17.ipynb)
- 이 문서의 표와 CSV 대조: [노트북 19](../notebooks/19_final_summary.ipynb)
- 전체 기록: [experiment_log.md](experiment_log.md)
