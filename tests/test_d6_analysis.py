from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.explainability import d6_analysis as a

SAMPLE = Path(__file__).parent / "fixtures" / "d6" / "group_1_SAMPLE.csv"


@pytest.fixture(scope="module")
def res():
    return a.analyse([SAMPLE], allow_sample=True)


def test_sample_refused_without_flag():
    with pytest.raises(ValueError, match="fake sample"):
        a.analyse([SAMPLE])


def test_per_format_shape(res):
    m = res["per_format"]
    assert set(m.format) == set(a.FORMATS)
    assert m.groupby("participant").size().eq(6).all()
    assert m.cards_answered.eq(4).all()
    assert m.q1_accuracy.between(0, 1).all()


def test_q1_accuracy_matches_trials(res):
    t = res["trials"]
    manual = t[t.q1_answered].groupby(["participant", "format"]).q1_correct.apply(lambda v: v.astype(float).mean())
    got = res["per_format"].set_index(["participant", "format"]).q1_accuracy
    pd.testing.assert_series_equal(got.sort_index(), manual.sort_index(), check_names=False)


def test_every_measure_tested_against_control(res):
    for k in a.MEASURES:
        vs = res["tests"][k]["vs_control"]
        assert list(vs.index) == ["F1", "F2", "F3", "F4", "F5"]
        assert (vs.p_holm >= vs.p - 1e-12).all()


def test_rank_biserial():
    assert a._rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert a._rank_biserial(np.array([-1.0, -2.0])) == -1.0
    assert a._rank_biserial(np.array([0.0, 0.0])) == 0.0
    assert a._rank_biserial(np.array([1.0, -1.0])) == 0.0


def test_holm():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    assert a._holm(p).round(6).to_dict() == {"a": 0.03, "b": 0.06, "c": 0.06}


def test_q2_baseline_matches_amendment():
    b = a.q2_baseline()
    assert b.loc["F0", "always_most_common_accuracy"] == pytest.approx(12 / 24)
    assert b.loc["F2", "always_most_common_accuracy"] == pytest.approx(17 / 24)
    assert b.loc["F4", "always_most_common_accuracy"] == pytest.approx(16 / 24)


def _failing_copy(tmp_path, shift_minutes=0):
    df = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)
    t1 = "T01 Q1. Will the model place this CVE in this month's top 100?"
    t2 = "T02 Q1. Will the model place this CVE in this month's top 100?"
    df[t1], df[t2] = "No", "Yes"
    if shift_minutes:
        df["Timestamp"] = [f"1999/11/15 3:{10 + i:02d}:00 PM EET" for i in range(len(df))]
    d = tmp_path / "excluded"
    d.mkdir(exist_ok=True)
    path = d / "group_1_SAMPLE.csv"
    df.to_csv(path, index=False)
    return path


def test_excluded_file_only_in_sensitivity(tmp_path):
    ex = _failing_copy(tmp_path, shift_minutes=1)
    main = a.analyse([SAMPLE], allow_sample=True, excluded_paths=[ex])
    sens = a.analyse([SAMPLE], allow_sample=True, excluded_paths=[ex], sensitivity=True)
    assert main["n_analysed"] == 3
    assert not main["per_format"].participant.str.contains("-X").any()
    assert sens["n_analysed"] == 6
    assert sens["per_format"].participant.str.contains("-X").sum() == 3 * 6


def test_excluded_duplicates_of_main_are_ignored(tmp_path):
    ex = _failing_copy(tmp_path)
    res = a.analyse([SAMPLE], allow_sample=True, excluded_paths=[ex])
    assert res["n_total"] == 3


def test_not_participants_dropped_and_reported(tmp_path):
    ts = pd.read_csv(SAMPLE, dtype=str).Timestamp.iloc[0]
    np_ = tmp_path / "not_participants.csv"
    pd.DataFrame({"group": [1], "timestamp": [ts], "reason": ["pilot by the researcher"]}).to_csv(np_, index=False)
    res = a.analyse([SAMPLE], allow_sample=True, not_participants=np_)
    assert res["n_total"] == 2
    assert res["dropped"].reason.tolist() == ["pilot by the researcher"]


def test_not_participants_unmatched_row_fails(tmp_path):
    np_ = tmp_path / "not_participants.csv"
    pd.DataFrame({"group": [1], "timestamp": ["1999/01/01 1:00:00 AM EET"], "reason": ["x"]}).to_csv(np_, index=False)
    with pytest.raises(ValueError, match="match no response"):
        a.analyse([SAMPLE], allow_sample=True, not_participants=np_)
