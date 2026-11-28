import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_m2 as e"

b.NB["10"] = [
    ("md", b.header_md(
        "10. Model 2 (B1) 설정, 새 캐시, 1 epoch 시간과 OOF 시간",
        "원본 Model 2(final_1 노이즈 제거용 B1, final_2 제출용) 설정을 대조하고, B1용 캐시를 만들어 검증하고, 1 epoch와 OOF 계산 시간을 재서 전체 시간을 추정한다.",
        ["설정 표: docs/model2_train_config.md (같음·동등·승인됨·필수 차이, 근거 줄 번호), 노이즈 제거 규칙",
         "사용자 결정: timm tf_efficientnet_b1.aa_in1k, PyTorch AMP, final_1 증강 대체안 A(alpha_affine=3.6, shift_limit=0.1 제외)",
         "새 캐시: data/cache/tiles_m2_mode{0,2}.npy (192px × 64장, 열 우선, index.csv와 같은 행 순서)",
         "무작위 200장(seed 0)을 원본 규칙으로 다시 만든 모자이크와 비교, 열 우선 배치 그림 3장",
         "B1 AMP fold 0 1 epoch: epoch 시간, 처리량, Dataset 대기 비율, GPU 메모리 / OOF(2 mode × TTA 12) 시간을 검증 100장으로 측정",
         "5 fold 학습은 시작하지 않음. Model 1 코드(dataset.py, train_lib.py)는 바꾸지 않고 B1은 새 모듈"])),
    ("code", S),
    ("md", "## 1. 원본 Model 2 설정과 우리 구현\n`docs/model2_train_config.md`의 표를 그대로 읽었다. 필수 차이 3개는 사용자가 대체안을 정했다."),
    ("code", "t = e.config_table()\ndisplay(e.diff_counts(t).rename('항목 수').to_frame())\n"
             "with pd.option_context('display.max_colwidth', 70):\n    display(t[['항목', '원본 final_1 (노이즈 제거용)', '우리 구현(계획)', '차이']])"),
    ("md", "## 2. 새 캐시 (B1용 모자이크)\nTIFF level 1에서 192px 타일 64장을 픽셀 합 오름차순으로 골라 8×8 **열 우선**으로 붙였다. "
           "타일 선택은 Model 1의 `select_tiles`를 그대로 쓰고, 배치 함수만 새로 만들었다."),
    ("code", "t1, t2 = e.cache_tables()\ndisplay(t1)"),
    ("md", "### 원본 규칙과 픽셀 비교\n원본 코드 경로(s07 `get_tiles`: 흰 타일을 먼저 덧댄 뒤 기본 argsort, dataset.py `concat_imgs`: cv2 hconcat/vconcat)를 "
           "따로 다시 구현해, 무작위 200장의 mode 0·2 모자이크를 TIFF에서 새로 만들어 캐시와 비교했다."),
    ("code", "display(t2)"),
    ("md", "### 그림 1~3: 열 우선 배치 확인 (3장)\n왼쪽 숫자는 선택 순위다. 1~8번이 첫 번째 열을 위에서 아래로 채우고, 9번은 두 번째 열 맨 위에서 시작한다. "
           "오른쪽은 칸별 픽셀 합이다. 열 우선이 맞다면 열을 따라 읽을 때 값이 계속 커진다(조직이 많은 칸일수록 합이 작다)."),
    ("code", "ids = pd.read_csv(ROOT / 'data' / 'cache' / 'index.csv').query('~excluded').sample(3, random_state=1).image_id.tolist()\n"
             "display(e.colmajor_check(ids))\ne.show_colmajor(plt, ids)"),
    ("md", "## 3. B1 AMP fold 0 1 epoch\n`scripts/train_m2.py --fold 0 --epochs 1` (final_1 설정: 배치 6 × 누적 2, Adam, epoch 1의 lr은 warmup 시작값 3e-5, "
           "학습 50% mode 2, train 모드 BN, AMP fp16)."),
    ("code", "cfg, log, gpu = e.load_run()\nprint({k: cfg[k] for k in ['model', 'n_train', 'n_valid', 'batch_size', 'grad_acc', 'num_workers', 'precision', 'augment']})\n"
             "display(log.T)"),
    ("md", "### 그림 4: 1 epoch 동안 GPU 사용률과 메모리"),
    ("code", "from panda_repro.eda_train import plot_gpu\nfig, ax = plt.subplots(figsize=(10, 3.6))\nplot_gpu(gpu, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "## 4. OOF 계산 시간 (검증 100장)\nkernel.py 로컬 모드와 같은 방식: 슬라이드마다 mode 0·2 × TTA 12(좌우 × 상하 뒤집기 × 0·90·180° 회전) = 24번 예측, "
           "TTA는 로짓 평균, 두 mode는 sigmoid 합 평균. 원본은 fp32로 예측했고, 참고로 AMP도 쟀다. 가중치는 위 1 epoch 모델이라 예측값 자체는 의미가 없다."),
    ("code", "timing, preds = e.load_oof_timing()\ndisplay(timing)\n"
             "print('fp32와 AMP의 probs_raw 최대 차이:', float((preds.probs_raw_fp32 - preds.probs_raw_amp_fp16).abs().max()))"),
    ("md", "## 5. 전체 시간 추정"),
    ("code", "display(e.estimates(log, timing))"),
    ("md", "## 6. 예상과 다른 점, 다음 확인할 것\n**예상과 다른 점**\n- B1 AMP 학습 처리량(33.9 img/s)이 Model 1 B0 fp32(34.7 img/s)와 거의 같다. B1이 더 크고, 원본처럼 cudnn deterministic(benchmark 끔)으로 돌렸기 때문으로 보인다. 그래서 final_1 fold 하나(30 epoch)는 약 2.2시간, 5 fold는 약 11시간 걸린다.\n- GPU 메모리는 최대 23.2GB(nvidia-smi), PyTorch 할당 최대 17.0GiB다. 배치 6 그대로 들어간다.\n- 원본 TTA 12가지 변환 중 서로 다른 것은 8가지뿐이다(좌우·상하 뒤집기 × 0·90·180° 회전에서 4가지가 겹친다). 원본 동작을 그대로 따른다.\n- OOF 예측값(probs_raw)이 fp32와 AMP 사이에서 최대 0.064 다르다. 1.6 기준 근처 슬라이드의 제거 여부가 바뀔 수 있어, 원본처럼 fp32로 계산한다(10,615장 약 51분).\n- B1 캐시 기준 64칸 못 채움은 mode 0에서 255 기준 913장, 240 기준 3,810장이다(Model 1의 36칸 기준보다 많다. 타일 수가 많기 때문).\n- 증강은 원본과 달리 uint8 반전 이미지에 적용한다(전송량 때문). 보간이 있는 증강은 픽셀당 최대 0.5/255 반올림 차이가 난다.\n\n**다음 확인할 것**\n- final_1 5 fold 30 epoch 학습(약 11시간, 승인 필요) → OOF(fp32, 약 51분) → 노이즈 제거 목록\n- cudnn benchmark를 켜면 빨라지는지(원본은 deterministic이라 지금은 끔)"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
