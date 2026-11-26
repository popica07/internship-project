"""D6: parse Google Forms CSV exports into one long table, and score them.

Design: reports/d6_human_study_protocol.md with amendment 1
(reports/d6_amendment_1.md). Question set: reports/d6_form_blueprint.csv.

Input is one CSV per participant group, named ``group_<n>.csv`` (n = 1..6), as
exported from Google Forms (Responses -> Sheets -> File -> Download -> CSV).
Real exports go in ``data/raw/d6/``, which git ignores. Each column is
matched to the blueprint by its exact question title, so the parser fails
loudly on a renamed, missing, extra or identifying column, rather than
mis-scoring silently.

The participant -> group assignment comes from the file name. A card's CVE
comes from its position (C01..C24 -> block, then the order within the block,
from outputs/d6_stimuli.csv), and its format from outputs/d6_latin_square.csv.

Usage:  python -m src.explainability.d6_responses data/raw/d6/group_*.csv
"""

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BLUEPRINT = ROOT / "reports" / "d6_form_blueprint.csv"
SQUARE = ROOT / "outputs" / "d6_latin_square.csv"
STIMULI = ROOT / "outputs" / "d6_stimuli.csv"

N_CARDS, CARDS_PER_BLOCK = 24, 4
MIN_CARDS_COMPLETED = 18                 # protocol §7 exclusion
# Participant-facing format names. They must match the debrief grid rows and
# the card headings exactly (amendment 1, A5).
FORMAT_NAMES = {
    "F0": "No explanation",
    "F1": "SHAP chart",
    "F2": "LIME chart",
    "F3": "What-if (counterfactual)",
    "F4": "EBM chart",
    "F5": "Plain-language summary",
}
# The fake sample uses placeholders A–F for F0–F5. Only accepted in sample files.
SAMPLE_PLACEHOLDERS = {f"Format {chr(65 + i)}": f"F{i}" for i in range(6)}
Q2_OPTIONS = {
    "EPSS (exploit prediction score)": "EPSS",
    "CVSS (score, severity or version)": "CVSS",
    "Description text (keywords)": "text",
    "Can't tell from this card": "cant_tell",
}
# The answer key for "which factor contributed most", per format (protocol §6, T2, as amended:
# F0/F3 use the top single SHAP feature, not the top group; amendment 1, B2).
Q2_KEY_COLUMN = {"F0": "T2_top_factor_F1_F5", "F3": "T2_top_factor_F1_F5", "F1": "T2_top_factor_F1_F5",
                 "F5": "T2_top_factor_F1_F5", "F2": "T2_top_factor_F2", "F4": "T2_top_factor_F4"}
TRAINING_FORMAT = {f"T0{k + 1}": f"F{k}" for k in range(6)}     # T01 shows F0, ..., T06 shows F5
TRAINING_CHECKS = ["T01_Q1", "T02_Q1"]                         # amendment 1, A6
RANK_VALUE = {"1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5, "6th": 6}
IDENTIFYING = re.compile(r"e-?mail|name|user|score$|ip address", re.I)


def _norm(text: str) -> str:
    """Normalise quotes, dashes and whitespace, which Forms and Sheets may change."""
    t = unicodedata.normalize("NFKC", str(text))
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace("–", "-").replace("—", "-")
    return " ".join(t.split())


def _group(term: str) -> str:
    """Map an answer-key feature or term name onto the four Q2 options."""
    t = term.lower()
    if t.startswith("epss"):
        return "EPSS"
    if t.startswith("cvss"):
        return "CVSS"
    if t.startswith("text"):
        return "text"
    raise ValueError(f"answer-key term {term!r} maps to no Q2 option")


def blueprint() -> pd.DataFrame:
    b = pd.read_csv(BLUEPRINT, dtype=str, keep_default_na=False)
    b["title_norm"] = b.question_title.map(_norm)
    return b


def card_order() -> pd.DataFrame:
    """Position C01..C24 -> CVE, block and stratum, from the `position` column of d6_stimuli.csv (amendment B3)."""
    s = pd.read_csv(STIMULI)
    s["block_n"] = s.block.str.extract(r"(\d+)").astype(int)[0]
    assert sorted(s.position) == list(range(1, N_CARDS + 1)), "stimuli do not fill 24 positions"
    assert ((s.position - 1) // CARDS_PER_BLOCK + 1 == s.block_n).all(), "a position falls outside its block"
    return s.set_index("position")


def map_columns(columns, sample: bool) -> dict[str, str]:
    """Export column -> question_id. Raises on anything unexpected."""
    b = blueprint()
    by_title = dict(zip(b.title_norm, b.question_id))
    names = {_norm(v): k for k, v in FORMAT_NAMES.items()}
    if sample:
        names.update({_norm(k): v for k, v in SAMPLE_PLACEHOLDERS.items()})
    rank_title = _norm(b.loc[b.question_id == "RANK", "question_title"].iloc[0])
    out, problems = {}, []
    for col in columns:
        n = _norm(col)
        if n == "Timestamp":
            out[col] = "TIMESTAMP"
        elif n in by_title and by_title[n] != "RANK":
            out[col] = by_title[n]
        elif (m := re.fullmatch(re.escape(rank_title) + r" \[(.+)\]", n)) and _norm(m.group(1)) in names:
            out[col] = f"RANK_{names[_norm(m.group(1))]}"
        elif IDENTIFYING.search(n):
            problems.append(f"identifying column {col!r}: turn off email collection / quiz mode and re-export")
        else:
            problems.append(f"column not in the blueprint: {col!r}")
    expected = set(b.question_id) - {"RANK", "BRIEF"} | {f"RANK_{f}" for f in FORMAT_NAMES}
    missing = sorted(expected - set(out.values()))
    if missing:
        problems.append(f"blueprint questions missing from the export: {missing}")
    if len(set(out.values())) != len(out):
        problems.append("two export columns map to the same question")
    if problems:
        raise ValueError("D6 export does not match the blueprint:\n  " + "\n  ".join(problems))
    return out


def read_export(path, allow_sample: bool = False) -> pd.DataFrame:
    """One Google Forms export -> long table: one row per participant × question."""
    path = Path(path)
    m = re.fullmatch(r"group_([1-6])(_SAMPLE)?\.csv", path.name)
    if not m:
        raise ValueError(f"{path.name}: name the export group_<1-6>.csv so the group is known")
    sample = m.group(2) is not None
    if sample and not allow_sample:
        raise ValueError(f"{path.name} is the fake sample; it must never enter the real analysis")
    if not sample and "fixtures" in path.parts:
        raise ValueError("real exports belong in data/raw/d6/, not in tests/fixtures/")
    group = int(m.group(1))
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = map_columns(raw.columns, sample)
    df = raw.rename(columns=cols)

    square = pd.read_csv(SQUARE, index_col=0)
    fmt_of_block = {b: square.loc[f"group_{group}", f"block_{b}"] for b in range(1, 7)}
    order = card_order()
    rows = []
    for i, r in df.iterrows():
        pid = f"G{group}-P{i + 1:02d}{'-SAMPLE' if sample else ''}"
        base = {"participant": pid, "group": group, "timestamp": r["TIMESTAMP"]}
        for q in ["CONSENT1", "CONSENT2", "ROLE", "EXP", "EPSS_FAM", "XAI_FAM", "IMPROVE", "OTHER"]:
            rows.append({**base, "kind": "about", "question_id": q, "answer": r[q]})
        for t, f in TRAINING_FORMAT.items():
            for q in range(1, 5):
                qid = f"{t}_Q{q}"
                rows.append({**base, "kind": "training", "question_id": qid, "format": f,
                             "answer": r[qid], "is_check": qid in TRAINING_CHECKS})
        for pos in range(1, N_CARDS + 1):
            st = order.loc[pos]
            block = int(st.block_n)
            f = fmt_of_block[block]
            for q in range(1, 5):
                qid = f"C{pos:02d}_Q{q}"
                rows.append({**base, "kind": "card", "question_id": qid, "item": f"Q{q}", "position": pos,
                             "block": block, "format": f, "cve_id": st.cve_id, "stratum": st.stratum,
                             "kev": int(st.kev), "answer": r[qid]})
        for blk in range(1, 7):
            for k in range(1, 8):
                qid = f"B{blk}_T{k}"
                rows.append({**base, "kind": "block", "question_id": qid, "item": f"T{k}", "block": blk,
                             "format": fmt_of_block[blk], "answer": r[qid]})
        for f in FORMAT_NAMES:
            rows.append({**base, "kind": "rank", "question_id": f"RANK_{f}", "format": f,
                         "answer": r[f"RANK_{f}"]})
    return _score(pd.DataFrame(rows), order)


def _score(long: pd.DataFrame, order: pd.DataFrame) -> pd.DataFrame:
    key = order.set_index("cve_id")
    long["is_check"] = long.is_check.eq(True)
    long["answered"] = long.answer.str.strip() != ""
    long["value"] = np.nan
    long["correct"] = pd.Series(pd.NA, index=long.index, dtype="boolean")
    card = long.kind.eq("card")

    q1 = card & long.item.eq("Q1") & long.answered
    truth = [bool(key.loc[c, "T1_in_top100_ebm" if f == "F4" else "T1_in_top100_xgb"])
             for c, f in zip(long.cve_id[q1], long.format[q1])]
    long.loc[q1, "correct"] = long.answer[q1].map({"Yes": True, "No": False}).to_numpy() == np.array(truth)

    q2 = card & long.item.eq("Q2") & long.answered
    chosen = long.answer[q2].map(_norm).map({_norm(k): v for k, v in Q2_OPTIONS.items()})
    if chosen.isna().any():
        raise ValueError(f"unknown Q2 answers: {sorted(set(long.answer[q2][chosen.isna()]))}")
    truth2 = [_group(str(key.loc[c, Q2_KEY_COLUMN[f]])) for c, f in zip(long.cve_id[q2], long.format[q2])]
    long.loc[q2, "correct"] = chosen.to_numpy() == np.array(truth2)

    q3 = card & long.item.eq("Q3") & long.answered
    long.loc[q3, "value"] = long.answer[q3].map({"Yes": 1, "No": 0})
    num = long.answered & ((card & long.item.eq("Q4")) | long.kind.eq("block")
                           | long.question_id.isin(["EPSS_FAM", "XAI_FAM"]))
    long.loc[num, "value"] = pd.to_numeric(long.answer[num], errors="raise")
    rev = long.kind.eq("block") & long.item.eq("T6") & long.answered
    long.loc[rev, "value"] = 8 - long.loc[rev, "value"]          # "I am wary of the model", reverse-scored
    rk = long.kind.eq("rank") & long.answered
    long.loc[rk, "value"] = long.answer[rk].map(RANK_VALUE)

    tr = long.kind.eq("training") & long.is_check & long.answered
    tcve = {"T01_Q1": True, "T02_Q1": False}                     # amendment 1, A6: fixed answers
    long.loc[tr, "correct"] = long.answer[tr].map({"Yes": True, "No": False}).to_numpy() == \
        long.question_id[tr].map(tcve).to_numpy()
    return long


def participants(long: pd.DataFrame) -> pd.DataFrame:
    """One row per participant, with the protocol §7 exclusions."""
    about = long[long.kind.eq("about")].pivot(index="participant", columns="question_id", values="answer")
    cards = long[long.kind.eq("card") & long.item.eq("Q1")].groupby("participant").answered.sum()
    checks = long[long.kind.eq("training") & long.is_check]
    failed = checks.groupby("participant").correct.apply(lambda v: int((v.fillna(False) == False).sum()))  # noqa: E712
    p = about[["CONSENT1", "CONSENT2", "ROLE", "EXP"]].join(cards.rename("cards_completed")).join(
        failed.rename("training_checks_failed"))
    p["excluded"] = ((p.CONSENT1 != "Yes") | (p.CONSENT2 != "Yes") | (p.cards_completed < MIN_CARDS_COMPLETED)
                     | (p.training_checks_failed >= len(TRAINING_CHECKS)))
    return p


def load(paths, allow_sample: bool = False) -> pd.DataFrame:
    return pd.concat([read_export(p, allow_sample) for p in paths], ignore_index=True)


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 30)
    long = load(sys.argv[1:])
    print(participants(long).to_string())
