import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_noise as e\noof, r1, r2, table, per_fold, logs, watch = e.load()"

b.NB["11"] = [
    ("md", b.header_md(
        "11. final_1(B1) 5 fold, OOF, 노이즈 제거 목록",
        "원본 Model 2의 노이즈 제거 단계(final_1)를 재현한다. B1을 원래 라벨로 5 fold 학습하고, fp32 OOF로 라벨 잡음 슬라이드 목록 2개를 만든다.",
        ["final_1 fold 0~4, 30 epoch를 tmux 한 세션에서 차례로 학습(scripts/run_folds_m2.sh, 1시간 넘는 작업 승인)",
         "감시: 학습 PID($!)를 넘김, epoch 10 이후 QWK < 0.70 / NaN / GPU 온도 ≥ 90℃이면 멈춤",
         "latest 가중치로 fp32 OOF(2 mode × TTA 12) 10,615장 (scripts/oof_m2.py)",
         "제거 목록: Model 1용 |isup − probs_raw| > 1.6, final_2용 기관·등급별 기준 (scripts/noise_lists.py)",
         "제거 비율이 원본 보고와 2배 이상 다르면 멈춤. 제거 목록으로 재학습은 승인 뒤"])),
    ("code", S),
    ("md", "## 1. 학습 경과"),
    ("code", "display(e.time_table(logs))\nfor f, w in watch.items():\n    print(f'fold {f}:', w.strip().splitlines()[-2:])"),
    ("md", "### 그림 1: fold별 학습 곡선"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))\ne.plot_curves(logs, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "## 2. fold별 QWK\n`val_qwk_*`는 학습 마지막 epoch의 검증값(mode 0, TTA 없음), `oof_qwk_*`는 OOF(mode 0·2 평균, TTA 12, fp32, 원본 반올림 기준)다."),
    ("code", "display(per_fold.round(4))"),
    ("md", "### 그림 2: OOF 혼동 행렬"),
    ("code", "fig, ax = plt.subplots(figsize=(5.8, 5.2))\ne.plot_confusion(oof, ax)\nax.set_title('final_1 OOF (2 mode × TTA 12)')\nplt.tight_layout(); plt.show()"),
    ("md", "## 3. 노이즈 제거\n`gap = |ISUP − probs_raw|`. Model 1용은 gap > 1.6, final_2용은 기관·등급별 기준을 넘는 슬라이드를 뺀다. "
           "원본 보고값: Model 1용 596장(5.61%, radboud 445·karolinska 151, 팀 문서), final_2용 1,488장(14.02%, radboud 1,153·karolinska 335, 원본이 배포한 최종 CSV)."),
    ("code", "display(table)"),
    ("md", "### 그림 3: 기관별 gap 분포와 기준선"),
    ("code", "fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))\ne.plot_gap(oof, axes)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 4: 기관 × 등급별 제거 비율"),
    ("code", "fig, ax = plt.subplots(figsize=(11, 4.2))\ne.plot_removed_by_grade(oof, r1, r2, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "### final_2용: 기관 × 등급별 제거 비율을 원본 최종 CSV와 비교\n원본 값은 원본 팀이 배포한 `train-5kfold.csv`와 `train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv`의 차이로 계산했다. "
           "원본 Model 1용(1.6 기준)은 등급별 수가 공개되지 않았다."),
    ("code", "display(e.final2_grade_compare(oof, r2))\ndisplay(e.overlap_with_original(r2))"),
    ("md", "## 4. 결과 숫자"),
    ("code", "t = table.set_index(['list', 'group'])\nall_ = per_fold[per_fold.fold.astype(str) == 'all'].iloc[0]\n"
             "display(pd.DataFrame([\n"
             "    ('final_1 OOF QWK 전체 / karolinska / radboud', f\"{all_.oof_qwk_tta:.4f} / {all_.oof_qwk_karolinska:.4f} / {all_.oof_qwk_radboud:.4f}\"),\n"
             "    ('Model 1용 제거 (우리 / 원본)', f\"{t.loc[('model1','전체'),'removed']}장 {t.loc[('model1','전체'),'pct']}% / 596장 5.61%\"),\n"
             "    ('final_2용 제거 (우리 / 원본)', f\"{t.loc[('final2','전체'),'removed']}장 {t.loc[('final2','전체'),'pct']}% / 1,488장 14.02%\"),\n"
             "    ('총 학습 시간 (5 fold)', f\"{logs.epoch_s.sum() / 3600:.1f}시간\"),\n"
             "], columns=['항목', '값']))"),
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\n**예상과 다른 점**\n- final_1 OOF QWK는 0.901(karolinska 0.906, radboud 0.874)로, 학습 중 검증값(mode 0, TTA 없음)보다 fold마다 0.006~0.012 높다. mode 0·2 평균과 TTA 12의 효과다.\n- 제거 비율은 원본보다 조금 적다: Model 1용 4.15%(원본 5.61%, 0.74배), final_2용 12.12%(원본 14.02%, 0.86배). 멈춤 기준(2배 이상 차이)에는 해당하지 않는다. 줄어든 몫은 대부분 radboud다(Model 1용 radboud 0.67배, karolinska 0.95배).\n- final_2용 목록은 원본 최종 CSV와 54.3%만 겹친다(Jaccard 0.411). 원본 CSV는 다른 실행(0622, seed 고정 안 함)의 예측으로 만들었고, 우리는 fold·가중치(timm)·정밀도(AMP)가 다르므로 슬라이드 단위로 같을 수는 없다.\n- 등급별로 보면 ISUP 3·4 제거가 가장 많다(final_2용 27.1%, 21.7%). 원본도 radboud ISUP 3이 37.6%로 가장 높았다.\n- GPU 최고 온도는 75℃로 90℃ 기준에서 멀었다. 5 fold 모두 멈춤 조건 없이 끝났다.\n\n**다음 확인할 것**\n- Model 1(B0)을 Model 1용 목록(440장 제거)으로 다시 5 fold 학습해, 원래 라벨 결과(OOF QWK 0.887)와 비교(승인 필요)\n- final_2(B1)를 final_2용 목록으로 학습 (원본은 fold 1·4·5만 제출에 사용)\n- 제거된 슬라이드로 검증 점수가 오르는 것은 쉬운 데이터만 남기기 때문일 수 있다. 원래 라벨 전체 기준 점수도 함께 볼 것"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
