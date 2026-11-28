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
    ("md", "## 4. 결과 숫자"),
    ("code", "t = table.set_index(['list', 'group'])\nall_ = per_fold[per_fold.fold.astype(str) == 'all'].iloc[0]\n"
             "display(pd.DataFrame([\n"
             "    ('final_1 OOF QWK 전체 / karolinska / radboud', f\"{all_.oof_qwk_tta:.4f} / {all_.oof_qwk_karolinska:.4f} / {all_.oof_qwk_radboud:.4f}\"),\n"
             "    ('Model 1용 제거 (우리 / 원본)', f\"{t.loc[('model1','전체'),'removed']}장 {t.loc[('model1','전체'),'pct']}% / 596장 5.61%\"),\n"
             "    ('final_2용 제거 (우리 / 원본)', f\"{t.loc[('final2','전체'),'removed']}장 {t.loc[('final2','전체'),'pct']}% / 1,488장 14.02%\"),\n"
             "    ('총 학습 시간 (5 fold)', f\"{logs.epoch_s.sum() / 3600:.1f}시간\"),\n"
             "], columns=['항목', '값']))"),
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\nPLACEHOLDER_FINDINGS"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
