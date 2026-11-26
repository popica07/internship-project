"""Pipeline tests for the D6 parser, on the FAKE sample export only (never real data)."""
from pathlib import Path

import pandas as pd
import pytest

from src.explainability import d6_responses as r

SAMPLE = Path(__file__).parent / "fixtures" / "d6" / "group_1_SAMPLE.csv"


def _variant(tmp_path, edit, name="group_1_SAMPLE.csv"):
    df = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)
    df = edit(df)
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def test_sample_parses_completely():
    long = r.read_export(SAMPLE, allow_sample=True)
    assert long.groupby("participant").size().eq(176).all()
    cards = long[long.kind == "card"]
    assert cards.groupby("participant").cve_id.nunique().eq(24).all()
    assert cards.groupby(["participant", "format"]).position.nunique().eq(4).all()   # 4 cards per format
    assert long.loc[long.question_id.str.endswith("_T6") & long.answered, "value"].between(1, 7).all()


def test_sample_rejected_from_real_analysis():
    with pytest.raises(ValueError, match="fake sample"):
        r.read_export(SAMPLE)


def test_email_column_rejected(tmp_path):
    path = _variant(tmp_path, lambda d: d.assign(**{"Email Address": "x@example.org"}))
    with pytest.raises(ValueError, match="identifying column"):
        r.read_export(path, allow_sample=True)


def test_renamed_question_rejected(tmp_path):
    col = "C05 Q3. Would you escalate this CVE for patching this month?"
    path = _variant(tmp_path, lambda d: d.rename(columns={col: col.replace("escalate", "prioritise")}))
    with pytest.raises(ValueError, match="not in the blueprint"):
        r.read_export(path, allow_sample=True)


def test_unknown_q2_option_rejected(tmp_path):
    col = "C01 Q2. Which factor contributed most to this CVE's score?"
    path = _variant(tmp_path, lambda d: d.assign(**{col: "CVSS score"}))
    with pytest.raises(ValueError, match="unknown Q2 answers"):
        r.read_export(path, allow_sample=True)


def test_curly_apostrophes_tolerated(tmp_path):
    path = _variant(tmp_path, lambda d: d.rename(columns=lambda c: c.replace("'", "’")))
    assert len(r.read_export(path, allow_sample=True)) == 3 * 176


def test_blank_cards_trigger_exclusion(tmp_path):
    def blank(d):
        for pos in range(1, 8):
            d[f"C{pos:02d} Q1. Will the model place this CVE in this month's top 100?"] = ""
        return d
    p = r.participants(r.read_export(_variant(tmp_path, blank), allow_sample=True))
    assert p.cards_completed.eq(17).all() and p.excluded.all()


def test_file_name_must_carry_group(tmp_path):
    with pytest.raises(ValueError, match="group_<1-6>"):
        r.read_export(_variant(tmp_path, lambda d: d, name="responses.csv"), allow_sample=True)
