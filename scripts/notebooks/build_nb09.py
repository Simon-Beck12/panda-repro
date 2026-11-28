import sys

import build_nb as b

S = b.SETUP + "\nfrom panda_repro import eda_5fold as e\noof, overall, per_fold, logs = e.load()"

b.NB["09"] = [
    ("md", b.header_md(
        "09. Model 1 (B0) 5 fold 학습 결과",
        "원본 Model 1 설정(20 epoch, fp32)으로 학습한 fold 0~4의 검증 예측을 합쳐 5 fold OOF QWK를 구한다.",
        ["fold 0은 08에서 학습. 이번에 fold 1~4를 tmux 한 세션에서 차례로 학습(scripts/run_folds.sh, 1시간 넘는 작업 승인)",
         "감시 스크립트에는 학습을 띄운 직후 받은 PID($!)를 넘김. pgrep -f는 쓰지 않음",
         "fold마다 멈춤 조건(epoch 10 이후 QWK < 0.70, NaN) 확인. 걸리면 다음 fold를 시작하지 않음",
         "5 fold OOF 전체·기관별·fold별 QWK 표 (scripts/oof_summary.py → outputs/model1/)",
         "이 노트북: fold별 학습 곡선 겹친 그림, OOF 혼동 행렬, 기관별 QWK, fold 간 QWK 편차"])),
    ("code", S),
    ("md", "## 1. 입력\n각 fold의 `outputs/model1/fold{f}_seed42_ep20/oof.csv`(epoch 20 검증 예측)를 합쳤다. "
           "`excluded` 1장을 뺀 10,615장이 정확히 한 번씩 들어 있다. 라벨은 노이즈 제거 전 원래 라벨이다."),
    ("code", "display(e.input_table(oof))\nprint('슬라이드 수', len(oof), '| 중복 없음', oof.image_id.is_unique)"),
    ("md", "## 2. 학습 경과\n### 그림 1: fold별 학습 곡선 겹쳐 그리기"),
    ("code", "fig, axes = plt.subplots(1, 3, figsize=(18, 4.4))\ne.plot_curves(logs, axes)\nplt.tight_layout(); plt.show()\n"
             "display(e.time_table(logs))"),
    ("md", "## 3. 5 fold OOF QWK\n### 전체와 기관별"),
    ("code", "display(overall.round(4))"),
    ("md", "### fold별"),
    ("code", "display(e.per_fold_view(per_fold))"),
    ("md", "### fold 간 QWK 편차\nfold별 QWK 5개의 평균, 표준편차(n−1), 최소, 최대, 최대−최소다."),
    ("code", "display(e.spread_view(per_fold))"),
    ("md", "### 그림 2: fold별 QWK"),
    ("code", "fig, ax = plt.subplots(figsize=(10, 4.2))\ne.plot_fold_qwk(per_fold, overall, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "### 그림 3: 5 fold OOF 혼동 행렬"),
    ("code", "fig, ax = plt.subplots(figsize=(5.8, 5.2))\ne.plot_confusion(oof, ax)\nax.set_title('5 fold OOF 혼동 행렬 (epoch 20)')\nplt.tight_layout(); plt.show()\n"
             "for pv, d in oof.groupby('provider'):\n    print(pv); display(e.confusion(d))"),
    ("md", "### 그림 4: 정답 vs 예측 등급 분포"),
    ("code", "fig, ax = plt.subplots(figsize=(8, 4))\ne.plot_pred_dist(oof, ax)\nplt.tight_layout(); plt.show()"),
    ("md", "## 4. 결과 숫자\n(위 표의 요약)"),
    ("code", "r = overall.set_index('scope')\nsp = e.spread_view(per_fold)\n"
             "display(pd.DataFrame([\n"
             "    ('5 fold OOF QWK 전체 / karolinska / radboud', f\"{r.loc['all','qwk']:.4f} / {r.loc['karolinska','qwk']:.4f} / {r.loc['radboud','qwk']:.4f}\"),\n"
             "    ('fold별 QWK 평균 ± 표준편차', f\"{sp.loc['qwk','mean']:.4f} ± {sp.loc['qwk','std']:.4f}\"),\n"
             "    ('fold별 QWK 최소 ~ 최대', f\"{sp.loc['qwk','min']:.4f} ~ {sp.loc['qwk','max']:.4f}\"),\n"
             "    ('OOF 정확도 / 평균 절대 오차', f\"{r.loc['all','acc_pct']:.1f}% / {r.loc['all','mae_raw']:.3f}\"),\n"
             "    ('총 학습 시간 (5 fold)', f\"{logs.epoch_s.sum() / 3600:.2f}시간\"),\n"
             "], columns=['항목', '값']))"),
    ("md", "## 5. 예상과 다른 점, 다음 확인할 것\n**예상과 다른 점**\n- 5 fold 모두 멈춤 조건에 걸리지 않고 끝났다. fold별 epoch 20 QWK는 0.878~0.893(표준편차 0.006)로 고르다.\n- radboud가 모든 fold에서 karolinska보다 낮다(OOF 0.857 vs 0.892). fold 간 편차도 radboud가 더 크다(최대−최소 0.031 vs 0.016). fold 3·4의 전체 QWK가 낮은 것도 radboud 때문이다.\n- 등급 분포: 0과 5는 정답보다 적게, 1~4는 많게 예측된다(ISUP 5: 정답 1,224 → 예측 1,054). 반올림 경계는 원본 기본값(0.5, 1.5, …)을 그대로 썼다.\n- 최고 QWK epoch는 fold 0~2가 20, fold 3이 19, fold 4가 18이다. 원본 규칙대로 epoch 20 모델과 예측을 썼다.\n\n**다음 확인할 것**\n- 노이즈 제거 라벨: 원본은 B1(Model 2 구조) 5-fold OOF에서 |isup − 예측| > 1.6인 슬라이드를 빼고 Model 1을 학습했다. radboud 라벨 잡음이 크다고 알려져 있어 radboud QWK 차이와 관련 있을 수 있다.\n- 추론: mode 0과 mode 2 평균, hflip TTA를 넣은 OOF QWK"),
]

if __name__ == "__main__":
    b.build(sys.argv[1], sys.argv[2])
