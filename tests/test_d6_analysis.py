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
