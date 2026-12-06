from pathlib import Path

import pandas as pd
import pytest

from panda_repro import timeline_summary as ts

ROOT = Path(__file__).resolve().parents[1]


def test_parse_experiment_log_keeps_pipes_inside_numbers(tmp_path):
    p = tmp_path / "log.md"
    p.write_text("# t\n\n| 날짜 | 단계 | 핵심 숫자 | 노트북 경로 | 커밋 |\n|---|---|---|---|---|\n"
                 "| 2026-11-27 | 1-3 타일 | a 1 | b 2 | notebooks/02.ipynb | abc1234 |\n"
                 "| 2026-12-01 | 기록 정리 | x | notebooks/03.ipynb | def5678 |\n", encoding="utf-8")
    t = ts.parse_experiment_log(p)
    assert list(t.commit) == ["abc1234", "def5678"]
    assert t.numbers[0] == "a 1|b 2" and t.notebook[1] == "notebooks/03.ipynb"


def test_stage_category():
    assert ts.stage_category("1-4 전체 타일") == "데이터 준비"
    assert ts.stage_category("0 WSI 입문 노트북") == "데이터 준비"
    assert ts.stage_category("기록 정리") == "데이터 준비"
    assert ts.stage_category("3-4 C1") == "Model 1"
    assert ts.stage_category("4-5 final_2") == "Model 2·노이즈 제거"
    assert ts.stage_category("7 최종 요약 문서") == "앙상블·Kaggle 제출"
    assert ts.stage_category("8-1 radboud") == "오차 검토"
    assert ts.stage_category("9-5 디버깅") == "추가 실험"


def test_stage_category_summary_and_retro_rows():
    assert ts.stage_category("10 전체 타임라인·단계별 요약 노트북") == "앙상블·Kaggle 제출"
    assert ts.stage_category("10-1 노트북 27 수정") == ts.stage_category("7 최종 요약 문서")
    assert ts.stage_category("2-5 마스크 EDA (노트북 22, 소급 기록)") == "데이터 준비"
    with pytest.raises(ValueError):
        ts.stage_category("11 새 단계")


def test_signed_format_uses_typographic_minus():
    assert ts.sg(-0.00264) == "−0.0026" and ts.sg(0.0102) == "+0.0102" and ts.sg(-0.00769, 5) == "−0.00769"


@pytest.mark.skipif(not (ROOT / "outputs" / "ensemble" / "qwk_table.csv").exists() or
                    not (ROOT / "data" / "folds.csv").exists(), reason="needs result CSVs and data lists")
def test_load_key_numbers_timeline_and_forest():
    d = ts.load(ROOT)
    k = d["key"]
    assert round(k["(a)"], 4) == 0.9035 and round(k["final_1"], 4) == 0.9011 and k["Kaggle (a) private"] == 0.93131
    tl = d["timeline"]
    assert (tl.end >= tl.start).all() and tl.end.is_monotonic_increasing
    assert set(tl.category) <= set(ts.CATS)
    ft = d["forest"]
    assert set(ft.comparison) == set(ts.FOREST_ORDER)
    assert ((ft.ci_lo <= ft["diff"]) & (ft["diff"] <= ft.ci_hi)).all()
    g = d["gpu"].set_index("실험")
    assert g.loc["드롭아웃 B", "끝까지 학습한 fold"] == 4 and g.loc["final_2", "epoch 합"] == 150
    cv = d["cv"]
    assert (cv[cv.provider == "전체"].n == 10615).all()
    assert "-0." not in ts.conclusion_md(d) and "−0." in ts.conclusion_md(d)
