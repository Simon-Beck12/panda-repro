import pytest

from panda_repro.kaggle_scores import parse_submissions, score_table

HEAD = "ref,fileName,date,description,status,publicScore,privateScore\n"
A = '59197759,submission.csv,2026-12-01 08:39:18,"(a) x, y",SubmissionStatus.COMPLETE,0.9,0.93\n'
B = '59205211,submission.csv,2026-12-01 12:10:32,"(b) x, y",SubmissionStatus.COMPLETE,0.89,0.92\n'


def test_parse_orders_a_first_and_ignores_other_rows():
    s = parse_submissions("Warning: x\n" + HEAD + B + "1,s.csv,d,z,SubmissionStatus.COMPLETE,0.1,0.1\n" + A)
    assert s.ref.tolist() == [59197759, 59205211] and s.private.tolist() == [0.93, 0.92]


def test_parse_rejects_missing_or_unscored():
    with pytest.raises(ValueError):
        parse_submissions(HEAD + A)
    with pytest.raises(ValueError):
        parse_submissions(HEAD + A + B.replace("COMPLETE,0.89,0.92", "PENDING,,"))


def test_score_table():
    t = score_table(parse_submissions(HEAD + A + B))
    assert t.public_minus_ref[1] == pytest.approx(0.006) and t.private_minus_ref[2] == pytest.approx(-0.019)
    assert t.private[3] == pytest.approx(0.01) and t.public_minus_ref.isna().tolist() == [True, False, False, True]
