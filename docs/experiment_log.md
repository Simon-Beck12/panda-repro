# 실험 로그

한 줄에 한 단계씩 쓴다. 커밋은 노트북과 결과가 들어간 커밋이다.

| 날짜 | 단계 | 핵심 숫자 | 노트북 경로 | 커밋 |
|---|---|---|---|---|
| 2026-11-27 | 1-1, 1-2 데이터 확보·원본 확인·GPU (소급 기록) | 파일 21,135개 / 411.9GB, CUDA 12.8, sm_120 ✓, B0 1536² 최대 배치 14, 73.3img/s | notebooks/01_original_and_gpu.ipynb | 7fe5bce |
| 2026-11-27 | 1-3 타일 시험 100장 (소급 기록) | 실패 0, PNG 200개, 1.28초/장(프로세스 16), 못 채움 mode0: 255 기준 9장 / 240 기준 27장 | notebooks/02_tiles_test.ipynb | 7fe5bce |
| 2026-11-27 | 1-4 전체 타일 10,616장 | 실패 0, PNG 21,232개 / 80.8GB, 12.2분, 못 채움 mode0: 255 기준 656장 / 240 기준 2,948장 | notebooks/03_tiles_full.ipynb | fb4cf43 |
| 2026-11-27 | 2-1 제외 목록·중복 그룹·5-fold 고정 | 제외 1장, 조직 적음 231장, 그룹(거리 ≤ 6) 783개/최대 197장, fold 간 등급 차이 0.09%p, 펜 의심 629장, pytest 31 통과 | notebooks/04_folds_eda.ipynb | 51fd9a9 |
| 2026-11-27 | 2-2 펜 잉크 타일 선택 비율 (mode 0) | 펜 의심 629장: 잉크 타일 평균 12.58/36(35.0%), 순위 0 잉크 69.2%, 절반 이상 잉크 131장 / control: 0.46/36(1.3%) | notebooks/05_pen_tiles.ipynb | 6614ca3 |
| 2026-11-28 | 0 WSI 입문 노트북 | 슬라이드 6장(기관 2 × ISUP 0/3/5, seed 42), level 0 0.503µm/px(karolinska), 격자 720칸 중 36칸 = select_tiles = 저장 PNG 일치, mode 2 이동 128px, 그림 7개 | notebooks/00_wsi_primer.ipynb | b6e60ba |
| 2026-11-28 | 기록 정리 | 01~04 빌드 스크립트 유실(임시 경로에 저장했음). 00, 05 빌드 스크립트는 대화 기록으로 다시 만들어 scripts/notebooks/에 둠(커밋된 노트북과 첫 셀 외 동일) | - | ea8997d |
| 2026-11-28 | 2-3 memmap 캐시 100장 시험 | PNG와 픽셀 차이 0(mode 0·2 각 100장), 1 프로세스 cold PNG 35.9 / memmap 84.5 img/s, 8 프로세스 cold 185.9 / 835.7 img/s, 전체 예상 150.3GB | notebooks/05_pen_tiles.ipynb | ea8997d |
| 2026-11-28 | 2-4 mode 0 전체 memmap 캐시 | 75.1GB, 10,616행(excluded 1), 55.3초(16 프로세스), 무작위 200장 PNG 대비 최대 절대차 0 | notebooks/06_cache_full.ipynb | 5f9a222 |
| 2026-11-28 | 3-1 B0 학습 코드·1 epoch 시험 (fold 0) | Dataset 4/8/12 workers 38→83 / 39→107 / 42→106 img/s(uint8 출력), 1 epoch 263초, fp32 GPU 34.4 img/s(1-2 AMP 73.3), GPU 98%, 대기 0.4%, 검증 QWK 0.620 | notebooks/07_train_smoke.ipynb | a3c1a9a |
| 2026-11-28 | 3-2 fold 0 전체 학습 (20 epoch, fp32) | 검증 QWK 0.891 (karolinska 0.888 / radboud 0.867), 정확도 68.7%, 87.6분, 34.7 img/s, 대기 0.4%, 멈춤 조건 해당 없음 | notebooks/08_fold0_full.ipynb | 6c5fa00 |
| 2026-11-28 | 3-3 Model 1 5 fold (20 epoch, fp32) | OOF QWK 0.887 (karolinska 0.892 / radboud 0.857), fold별 0.878~0.893 (표준편차 0.006), 정확도 69.3%, 5 fold 7.33시간, 멈춤 조건 해당 없음 | notebooks/09_model1_5fold.ipynb | 8d16865 |
| 2026-11-28 | 4-1 Model 2 설정·B1 캐시·1 epoch 시간 | 캐시 mode 0·2 150.3GB(13.6분), 200장 픽셀 차이 0, B1 AMP 1 epoch 267초(33.9 img/s, 대기 0.4%, 메모리 23.2GB), OOF fp32 0.29초/장, 추정 final_1 5 fold 11.1시간 + OOF 51분 | notebooks/10_model2_config.ipynb | e9fb87d |
| 2026-11-29 | 4-2 final_1(B1) 5 fold·OOF·노이즈 제거 | 5 fold 종료 코드 0(최고 75℃), fp32 OOF 10,615장 QWK 0.901, 제거 Model 1용 440장(4.15%, 원본 5.61%) / final_2용 1,287장(12.12%, 원본 14.02%), 학습 10.5시간 | notebooks/11_final1_noise.ipynb | 5cdefc1 |
| 2026-11-29 | 3-4 C1: 노이즈 제거 목록(440장)으로 B0 재학습 | **결론: 증강 난수 미고정으로 효과 미확인.** 남은 10,175장 QWK C1 0.9222 vs C0 0.9213 (+0.0009; karolinska +0.0031, radboud −0.0006), 전체 10,615장 C1 0.8866 vs C0 0.8871, 5 fold 7.08시간 | notebooks/12_c1_retrain.ipynb | 93c39de |
| 2026-11-29 | 3-5 C0·C1 원본 추론(mode 0·2 + TTA 12) 재예측 | **결론: 증강 난수 미고정으로 효과 미확인.** 남은 10,175장 C1 0.9287 vs C0 0.9269 (+0.0018; karolinska +0.0028, radboud +0.0019), 전체 10,615장 C1 0.8933 vs C0 0.8925, TTA로 모든 값 +0.006~0.009, 예측 72분 | notebooks/12_c1_retrain.ipynb | bd13507 |
| 2026-11-29 | 4-3 final_2 학습 계획·channels_last 시험 | 5 fold 추정 9.3시간(channels_last 6.2시간), 1 epoch 268.8초→179.3초(1.50배), 로짓 최대 차 0.016, 증강 난수 미고정 발견(전역 seed로 재현 0/5) | notebooks/13_final2_plan.ipynb | fff9811 |
| 2026-11-30 | 4-4 final_2 증강 구현·재현성 확인 | 같은 seed 1 epoch 2회 결과 완전 일치(로짓 차 0, 가중치 텐서 513개 차 0), 1 epoch 242/238초, 5 fold 추정 10.0시간, B1 wandb 10 step 기록 확인, pytest 61 통과 | notebooks/14_final2_augment.ipynb | fd405b2 |
| 2026-12-01 | 4-5 final_2 5 fold 학습·OOF | 전체 10,615장 QWK final_2 0.8968 vs final_1 0.9011 (−0.0043, 95% [−0.0093, +0.0007], **우열 미확인**; karolinska +0.0042, radboud −0.0094). 남은 9,328장 0.9529 vs 0.9685 (−0.0156)는 final_1 OOF로 고른 슬라이드라 final_1에 유리한 **선택 편향**, 제거한 1,287장(0.3165 vs 0.1285)은 반대로 불리. **[결과 확인 후 추가 분석]** C0 OOF로 고르면 final_2 +0.0031 [−0.0007, +0.0067](TTA, 9,258장), +0.0043 [+0.0008, +0.0083](TTA 없음, 9,164장). OOF에서 빠진 1장: 3790f55cad63053e956fb73027179707(원본 TIFF가 전부 흰색, data/exclude.csv). 학습 9.5시간 + OOF 42분, pytest 64 통과 | notebooks/14_final2_augment.ipynb | 5a127c8 |
| 2026-12-01 | 5-1 OOF 평균 0.5:0.5 (재학습 없음) | 10,615장 QWK: **(a) C1+final_2 (원본 재현) 0.9035** [0.8965, 0.9095] (karolinska 0.9084, radboud 0.8777), (b) C0+final_2 (비교) 0.9062 [0.8995, 0.9118] (0.9140, 0.8785); 단일 C0 0.8925, C1 0.8933, final_2 0.8968. 짝지은 차이: (a)−C1 +0.0102 [+0.0076, +0.0131], (a)−final_2 +0.0067 [+0.0039, +0.0099], (a)−(b) −0.0026 [−0.0053, +0.0001] **우열 미확인**(karolinska −0.0056 [−0.0092, −0.0022]이지만 각 1회 학습이라 우열 미확인). 2등급 이상 오차 (a) 511, (b) 503, final_2 565장. [결과 확인 후 추가 분석] 오차 상관 C1·final_2 0.810, C0·final_2 0.772. 원본과 같은 것은 평균 방식뿐(원본 Model 1은 fold 0과 5 fold 평균을 반씩, final_2는 fold 1·4·5 평균, 테스트 세트; 여기는 슬라이드마다 fold 모델 1개의 OOF). pytest 68 통과 | notebooks/14_final2_augment.ipynb | 30b3f94 |
