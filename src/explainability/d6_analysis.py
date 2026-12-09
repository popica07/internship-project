import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.evaluation.statistical import friedman_nemenyi, wilcoxon_pair
from src.explainability.d6_responses import FORMAT_NAMES, Q2_KEY_COLUMN, STIMULI, _group, load, participants

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
FORMATS = list(FORMAT_NAMES)
CONTROL = "F0"
PRIMARY = "q1_accuracy"
MEASURES = {
    "q1_accuracy": "Q1 forward-simulation accuracy (primary)",
    "q2_accuracy": "Q2 top-factor accuracy",
    "q4_trust": "Q4 trust in this ranking (1-7)",
    "block_trust": "block trust score, Jian items 1-6 (1-7)",
    "understanding": "helped me understand (1-7)",
    "preference_rank": "debrief preference rank (1 = most useful)",
}
LOWER_IS_BETTER = {"preference_rank"}
N_BOOT = 2000


def trials(long: pd.DataFrame) -> pd.DataFrame:
    cards = long[long.kind.eq("card")]
    wide = cards.pivot_table(index=["participant", "group", "position", "cve_id", "format", "kev"],
                             columns="item", values=["correct", "value", "answered"], aggfunc="first")
    t = pd.DataFrame({
        "q1_answered": wide[("answered", "Q1")].astype(bool),
        "q1_correct": wide[("correct", "Q1")],
        "q2_correct": wide[("correct", "Q2")],
        "q3_escalate": wide[("value", "Q3")],
        "q4_trust": wide[("value", "Q4")],
    }).reset_index()
    key = pd.read_csv(STIMULI).set_index("cve_id")
    t["model_top100"] = [bool(key.loc[c, "T1_in_top100_ebm" if f == "F4" else "T1_in_top100_xgb"])
                         for c, f in zip(t.cve_id, t.format)]
    t["model_correct"] = t.model_top100 == t.kev.astype(bool)
    return t


def per_format(long: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    answered = t[t.q1_answered]
    m = answered.groupby(["participant", "format"]).agg(
        q1_accuracy=("q1_correct", lambda v: v.astype(float).mean()),
        q4_trust=("q4_trust", "mean"),
        cards_answered=("q1_correct", "size"))
    m["q2_accuracy"] = t.dropna(subset=["q2_correct"]).groupby(["participant", "format"]).q2_correct.apply(
        lambda v: v.astype(float).mean())
    block = long[long.kind.eq("block")]
    m["block_trust"] = block[block.item.isin([f"T{k}" for k in range(1, 7)])].groupby(
        ["participant", "format"]).value.mean()
    m["understanding"] = block[block.item.eq("T7")].groupby(["participant", "format"]).value.mean()
    rank = long[long.kind.eq("rank")]
    m["preference_rank"] = rank.groupby(["participant", "format"]).value.mean()
    return m.reset_index()


def _rank_biserial(d: np.ndarray) -> float:
    d = d[~np.isnan(d) & (d != 0)]
    if len(d) == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    pos, neg = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((pos - neg) / (pos + neg))


def _holm(p: pd.Series) -> pd.Series:
    order = p.sort_values()
    m = len(order)
    adj = np.maximum.accumulate([min(1.0, (m - i) * v) for i, v in enumerate(order.to_numpy())])
    return pd.Series(adj, index=order.index).reindex(p.index)


def compare(m: pd.DataFrame, measure: str, seed: int = 0) -> dict:
    mat = m.pivot(index="participant", columns="format", values=measure).reindex(columns=FORMATS)
    sign = -1 if measure in LOWER_IS_BETTER else 1
    out = {"measure": measure, "n_participants": int(mat.notna().any(axis=1).sum())}
    try:
        fn = friedman_nemenyi(sign * mat)
        out.update(friedman_stat=fn["statistic"], friedman_p=fn["p_value"], n_complete=fn["n_blocks"],
                   mean_ranks=fn["mean_ranks"], nemenyi=fn["nemenyi"])
    except ValueError as e:
        out.update(friedman_stat=np.nan, friedman_p=np.nan, n_complete=int(mat.dropna().shape[0]),
                   mean_ranks=None, nemenyi=None, friedman_note=str(e))
    rng = np.random.default_rng(seed)
    rows = []
    for f in FORMATS:
        if f == CONTROL:
            continue
        a, b = mat[f].to_numpy(float), mat[CONTROL].to_numpy(float)
        keep = ~(np.isnan(a) | np.isnan(b))
        a, b = a[keep], b[keep]
        d = sign * (a - b)
        row = {"format": f, "vs": CONTROL, "n": int(keep.sum()), "mean_format": float(np.mean(a)) if len(a) else np.nan,
               "mean_control": float(np.mean(b)) if len(b) else np.nan, "rank_biserial": _rank_biserial(d)}
        if len(d) and np.any(d != 0):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                w = wilcoxon_pair(a, b)
            row.update(wilcoxon_stat=w["statistic"], p=w["p_value"])
            boots = [_rank_biserial(d[rng.integers(0, len(d), len(d))]) for _ in range(N_BOOT)]
            row.update(r_ci_low=float(np.percentile(boots, 2.5)), r_ci_high=float(np.percentile(boots, 97.5)))
        else:
            row.update(wilcoxon_stat=np.nan, p=1.0, r_ci_low=np.nan, r_ci_high=np.nan)
        rows.append(row)
    vs = pd.DataFrame(rows).set_index("format")
    vs["p_holm"] = _holm(vs.p)
    out["vs_control"] = vs
    return out


def q2_baseline() -> pd.DataFrame:
    key = pd.read_csv(STIMULI)
    rows = []
    for f in FORMATS:
        groups = key[Q2_KEY_COLUMN[f]].map(lambda v: _group(str(v)))
        top = groups.value_counts()
        rows.append({"format": f, "most_common_key": top.index[0], "always_most_common_accuracy": top.iloc[0] / len(groups)})
    return pd.DataFrame(rows).set_index("format")


def reliance(t: pd.DataFrame) -> pd.DataFrame:
    e = t.dropna(subset=["q3_escalate"])
    by = e.groupby(["format", "kev"]).q3_escalate.agg(["mean", "size"]).unstack("kev")
    out = pd.DataFrame(index=FORMATS)
    out["kev_escalated"] = by[("mean", 1)] if ("mean", 1) in by else np.nan
    out["kev_trials"] = by[("size", 1)] if ("size", 1) in by else 0
    out["nonkev_not_escalated"] = 1 - by[("mean", 0)] if ("mean", 0) in by else np.nan
    out["nonkev_trials"] = by[("size", 0)] if ("size", 0) in by else 0
    return out


def trust_calibration(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    e = t.dropna(subset=["q4_trust"])

    def rho(g):
        if g.q4_trust.nunique() < 2 or g.model_correct.nunique() < 2:
            return pd.Series({"spearman_rho": np.nan, "p": np.nan, "trials": len(g)})
        r = spearmanr(g.q4_trust, g.model_correct.astype(float))
        return pd.Series({"spearman_rho": r.statistic, "p": r.pvalue, "trials": len(g)})

    per_participant = e.groupby("participant")[["q4_trust", "model_correct"]].apply(rho)
    per_fmt = e.groupby("format")[["q4_trust", "model_correct"]].apply(rho).reindex(FORMATS)
    return per_participant, per_fmt


def load_all(paths, allow_sample: bool = False, excluded_paths=(), not_participants=None):
    from src.explainability.d6_responses import read_export
    long = load(paths, allow_sample=allow_sample)
    seen = set(zip(long.group, long.timestamp))
    extra = []
    for path in excluded_paths:
        x = read_export(path, allow_sample=allow_sample)
        x = x[[(g, ts) not in seen for g, ts in zip(x.group, x.timestamp)]].copy()
        x["participant"] = x.participant.str.replace(r"-P(\d+)", r"-X\1", regex=True)
        extra.append(x)
    if extra:
        long = pd.concat([long, *extra], ignore_index=True)
    dropped = pd.DataFrame(columns=["group", "timestamp", "reason", "participant"])
    if not_participants is not None and Path(not_participants).exists():
        np_ = pd.read_csv(not_participants, dtype=str, keep_default_na=False)
        key = set(zip(np_.group.astype(int), np_.timestamp))
        hit = [(g, ts) in key for g, ts in zip(long.group, long.timestamp)]
        found = long.loc[hit, ["group", "timestamp", "participant"]].drop_duplicates()
        missing = key - set(zip(found.group, found.timestamp))
        if missing:
            raise ValueError(f"{not_participants}: rows match no response: {sorted(missing)}")
        dropped = found.merge(np_.assign(group=np_.group.astype(int)), on=["group", "timestamp"])
        long = long[[not h for h in hit]]
    return long, dropped


def _results(long: pd.DataFrame, p: pd.DataFrame, keep: pd.Index) -> dict:
    long_k = long[long.participant.isin(keep)]
    t = trials(long_k)
    m = per_format(long_k, t)
    res = {"participants": p, "n_total": len(p), "n_excluded": int(len(p) - len(keep)), "n_analysed": len(keep),
           "per_format": m, "trials": t, "q2_baseline": q2_baseline(), "reliance": reliance(t)}
    res["calibration_participant"], res["calibration_format"] = trust_calibration(t)
    res["tests"] = {k: compare(m, k) for k in MEASURES}
    return res


def analyse(paths, allow_sample: bool = False, excluded_paths=(), not_participants=None,
            sensitivity: bool = False) -> dict:
    long, dropped = load_all(paths, allow_sample, excluded_paths, not_participants)
    p = participants(long)
    p["source"] = np.where(p.index.str.contains("-X"), "excluded file", "main file")
    if sensitivity:
        training_only = ((p.CONSENT1 == "Yes") & (p.CONSENT2 == "Yes") & (p.cards_completed >= 18)
                         & (p.training_checks_failed >= 2))
        keep = p.index[~p.excluded | training_only]
    else:
        keep = p.index[~p.excluded & p.source.eq("main file")]
    res = _results(long, p, keep)
    res["dropped"] = dropped
    res["analysis"] = "sensitivity: training-check exclusions put back" if sensitivity else "registered"
    return res


def summary_table(res: dict) -> pd.DataFrame:
    m = res["per_format"]
    s = m.groupby("format")[list(MEASURES)].agg(["mean", "std"]).reindex(FORMATS)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.insert(0, "name", [FORMAT_NAMES[f] for f in s.index])
    return s


def tests_table(res: dict) -> pd.DataFrame:
    rows = []
    for k, r in res["tests"].items():
        for f, v in r["vs_control"].iterrows():
            rows.append({"measure": k, "role": "primary" if k == PRIMARY else "secondary (exploratory)",
                         "friedman_p": r["friedman_p"], "n_complete": r["n_complete"], "format": f, **v.to_dict()})
    return pd.DataFrame(rows)


def write(res: dict, out: Path = OUT) -> None:
    res["participants"].to_csv(out / "d6_participants.csv")
    res["per_format"].to_csv(out / "d6_per_participant_format.csv", index=False)
    summary_table(res).to_csv(out / "d6_summary.csv")
    tests_table(res).to_csv(out / "d6_tests.csv", index=False)
    res["q2_baseline"].join(res["per_format"].groupby("format").q2_accuracy.mean()).to_csv(out / "d6_q2_baseline.csv")
    res["reliance"].to_csv(out / "d6_reliance.csv")
    res["calibration_participant"].to_csv(out / "d6_trust_calibration_participant.csv")
    res["calibration_format"].to_csv(out / "d6_trust_calibration_format.csv")
    for k, r in res["tests"].items():
        if r["nemenyi"] is not None:
            r["nemenyi"].to_csv(out / f"d6_nemenyi_{k}.csv")


def report(res: dict) -> None:
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(f"participants: {res['n_total']}, excluded: {res['n_excluded']}, analysed: {res['n_total'] - res['n_excluded']}")
    print(res["participants"][["source", "ROLE", "EXP", "cards_completed", "training_checks_failed", "excluded"]].to_string())
    print("\nper-format means (participant-level, mean and std):")
    print(summary_table(res).round(3).to_string())
    for k, r in res["tests"].items():
        print(f"\n{MEASURES[k]}: Friedman p = {r['friedman_p']:.4g} (n complete = {r['n_complete']})")
        print(r["vs_control"].round(4).to_string())
    print("\nQ2 vs always-most-common-option baseline:")
    print(res["q2_baseline"].join(res["per_format"].groupby("format").q2_accuracy.mean()).round(3).to_string())
    print("\nreliance (Q3 vs KEV):")
    print(res["reliance"].round(3).to_string())
    print("\ntrust calibration by format (Spearman Q4 trust vs model correct):")
    print(res["calibration_format"].round(3).to_string())


def log_mlflow(res: dict, sens: dict) -> None:
    from src.tracking import log_experiment
    metrics = {"n_participants": res["n_total"], "n_excluded": res["n_excluded"], "n_analysed": res["n_analysed"],
               "n_dropped_not_participants": len(res["dropped"])}
    for k, r in res["tests"].items():
        metrics[f"{k}_friedman_p"] = r["friedman_p"]
        for f, v in r["vs_control"].iterrows():
            metrics[f"{k}_{f}_vs_F0_p_holm"] = v.p_holm
            metrics[f"{k}_{f}_vs_F0_rank_biserial"] = v.rank_biserial
    for f, row in summary_table(res).iterrows():
        for k in MEASURES:
            metrics[f"{k}_{f}_mean"] = row[f"{k}_mean"]
    for k, r in sens["tests"].items():
        metrics[f"sensitivity_{k}_friedman_p"] = r["friedman_p"]
    metrics["sensitivity_n_analysed"] = sens["n_analysed"]
    arts = sorted(OUT.glob("d6_*.csv"))
    log_experiment("D6", params={"primary": PRIMARY, "control": CONTROL, "n_boot": N_BOOT,
                                 "protocol": "d6_human_study_protocol.md + amendment 1"},
                   metrics=metrics, artifacts=arts, tags={"data": "REAL participants"}, run_name="D6_human_study")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="D6 analysis (protocol section 7, amendment 1)")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--sample", action="store_true", help="fake fixture only; prints, writes nothing")
    ap.add_argument("--excluded-dir", default=str(ROOT / "data" / "raw" / "d6" / "excluded"))
    ap.add_argument("--not-participants", default=str(ROOT / "data" / "raw" / "d6" / "not_participants.csv"))
    a = ap.parse_args(argv)
    excluded = sorted(Path(a.excluded_dir).glob("group_*.csv")) if not a.sample else []
    kw = dict(allow_sample=a.sample, excluded_paths=excluded, not_participants=None if a.sample else a.not_participants)
    res = analyse(a.paths, **kw)
    if len(res["dropped"]):
        print("dropped (not participants):")
        print(res["dropped"].to_string(index=False))
    report(res)
    sens = analyse(a.paths, sensitivity=True, **kw)
    print(f"\nSENSITIVITY (training-check exclusions put back, n = {sens['n_analysed']}):")
    for k, r in sens["tests"].items():
        print(f"  {k}: Friedman p = {r['friedman_p']:.4g}; Holm p vs F0: "
              + ", ".join(f"{f} {v:.3g}" for f, v in r["vs_control"].p_holm.items()))
    if not a.sample:
        groups = sorted(res["participants"].index.str.extract(r"^G(\d)")[0].astype(int).unique())
        if groups != list(range(1, 7)):
            print(f"\nNOTE: only groups {groups} present; the Latin square is incomplete.", file=sys.stderr)
        write(res)
        res["dropped"].to_csv(OUT / "d6_dropped_not_participants.csv", index=False)
        summary_table(sens).to_csv(OUT / "d6_sensitivity_summary.csv")
        tests_table(sens).to_csv(OUT / "d6_sensitivity_tests.csv", index=False)
        log_mlflow(res, sens)
        print("\nwrote outputs/d6_*.csv and logged the run to MLflow")


if __name__ == "__main__":
    main()
