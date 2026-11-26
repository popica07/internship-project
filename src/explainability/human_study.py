"""D6 - materials for the human evaluation study.

Protocol: reports/d6_human_study_protocol.md, as changed by amendment 1
(reports/d6_amendment_1.md).

Generates, from PUBLIC L1 CVEs only:
- outputs/d6_stimuli.csv          24 stimulus CVEs (3 strata x 8, seed 0), with card
                                  position (C01..C24) and the answer key
- outputs/d6_latin_square.csv     6x6 Williams square: participant group x block -> format
- outputs/d6_training_key.csv     6 training CVEs (T01..T06 = F0..F5) and their answers
- outputs/d6_cards/G{g}_{pos}.png the card image for group g at position pos (144 images)
- outputs/d6_cards/TRAIN_0k.png   training cards (6 images)
- outputs/d6_stimulus_cards.html  every card, for review (not shown to participants)
- outputs/d6_training_answers.md  text for the answer section after each training card

Amendment 1, part B, as applied here:
- B1: cards never show the model's score or rank; F0 shows no explanation.
- B2: SHAP (F1, F5, and the group keys for F0/F3) uses a test-era background;
  EBM term contributions (F4) are centred on the same background.
- B3: the order within each block is shuffled once (seed 0).
- The Q1 key is the seed-0 model's own top-100 decision. That is the model
  every card explains.

No participant data is produced or simulated here.

Usage:  python -m src.explainability.human_study   (after D2, D3, D4)
"""

import base64
import html
import io
import logging
import textwrap

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.explainability import common as c  # noqa: E402
from src.explainability.shap_local import attributions, month_ranks  # noqa: E402

logger = logging.getLogger(__name__)
OUT = c.OUTPUT_DIR
CARD_DIR = OUT / "d6_cards"
# Participant-facing names (amendment 1, A5; F0 renamed under B1). They must match the form's ranking grid.
FORMATS = {"F0": "No explanation", "F1": "SHAP chart", "F2": "LIME chart",
           "F3": "What-if (counterfactual)", "F4": "EBM chart", "F5": "Plain-language summary"}
STRATA = {"top-10": (1, 10), "rank 11-500": (11, 500), "below 500": (501, 10 ** 9)}
PER_STRATUM, N_BLOCKS, CARDS_PER_BLOCK = 8, 6, 4
EPSS_GRID = 400
UP, DOWN = "#d9622b", "#2f6fbd"           # raises / lowers the score


# ---------------------------------------------------------------- design
def latin_square(n: int = 6) -> pd.DataFrame:
    """Williams-style balanced square for even n: rows = participant groups, cols = blocks."""
    first = [0]
    for k in range(1, n):
        first.append((first[-1] + (k if k % 2 else n - k)) % n)
    rows = [[(f + r) % n for f in first] for r in range(n)]
    keys = list(FORMATS)
    return pd.DataFrame([[keys[v] for v in row] for row in rows],
                        index=[f"group_{g + 1}" for g in range(n)], columns=[f"block_{b + 1}" for b in range(n)])


def stimuli() -> pd.DataFrame:
    """The registered draw (seed 0, unchanged), then a seed-0 shuffle inside each block (amendment B3)."""
    attr = attributions()
    r = month_ranks().iloc[attr["index"]].copy()
    r["pos"] = np.arange(len(r))
    rng = np.random.default_rng(0)
    picks = []
    for name, (lo, hi) in STRATA.items():
        pool = r[(r.rank_in_month >= lo) & (r.rank_in_month <= hi)]
        take = pool.iloc[np.sort(rng.choice(len(pool), PER_STRATUM, replace=False))]
        picks.append(take.assign(stratum=name))
    s = pd.concat(picks)
    order = np.concatenate([rng.permutation(np.flatnonzero(s.stratum.to_numpy() == k)) for k in STRATA])
    s = s.iloc[order].copy()
    s["block"] = [f"block_{i % N_BLOCKS + 1}" for i in range(len(s))]
    s = s.sort_values(["block", "rank_in_month"])                     # the registered order ...
    shuffle = np.random.default_rng([0, 6])                            # ... shuffled once within each block
    s = pd.concat([g.iloc[shuffle.permutation(len(g))] for _, g in s.groupby("block", sort=True)])
    s["position"] = np.arange(1, len(s) + 1)
    return s


def training_cves(exclude: set, rank0: np.ndarray) -> pd.DataFrame:
    """Six training CVEs outside the study pool. T01 is ranked in the top 3 (key Yes), T02 below 5,000 (key No)."""
    attr = attributions()
    r = month_ranks().iloc[attr["index"]].copy()
    r["pos"] = np.arange(len(r))
    r["rank0"] = rank0[attr["index"]]
    r = r[~r.cve_id.isin(exclude)]
    rng = np.random.default_rng([0, 7])
    t01 = r[r.rank0 <= 3]
    t02 = r[r.rank0 > 5000]
    rest = r[(r.rank0 > 3) & (r.rank0 <= 5000)]
    picks = [t01.iloc[[rng.integers(len(t01))]], t02.iloc[[rng.integers(len(t02))]],
             rest.iloc[np.sort(rng.choice(len(rest), 4, replace=False))]]
    t = pd.concat(picks)
    t["training_id"] = [f"T0{k + 1}" for k in range(6)]
    t["format"] = list(FORMATS)
    return t


# ---------------------------------------------------------------- explanations
def nice(name: str) -> str:
    """Feature name as participants see it."""
    fixed = {"cvss_score": "CVSS score", "cvss_severity": "CVSS severity", "cvss_version": "CVSS version",
             "epss_pit": "EPSS score", "epss_pit_pct": "EPSS percentile"}
    if name in fixed:
        return fixed[name]
    if name.startswith("text_"):
        terms = [t for t in c.text_terms().loc[name, "terms"].split(", ") if not t.endswith("(-)")][:3]
        return "Description keywords: " + (", ".join(terms) if terms else "(mixed)")
    return name


def test_background() -> pd.DataFrame:
    """1,000 random test rows, no labels used. The same background as the exploratory DX analysis."""
    d = c.data()
    rng = np.random.default_rng([0, 2])
    return d["X_eval"].iloc[np.sort(rng.choice(len(d["y_eval"]), c.N_BACKGROUND, replace=False))]


def seed0_scores() -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Seed-0 XGBoost: the model every card explains. Its score, rank in month, and 100th score per month."""
    from src.models import classical
    d = c.data()
    p = classical.predict(c.model("xgboost", 0), d["X_eval"])
    month = pd.Series(d["group_eval"])
    rank = pd.Series(p).groupby(month).rank(ascending=False, method="first").to_numpy()
    tau = pd.Series(p).groupby(month).apply(lambda v: np.sort(v.to_numpy())[::-1][min(99, len(v) - 1)])
    return p, rank, tau


def epss_threshold(i: int, tau_month: float) -> dict:
    """Smallest EPSS (others fixed) at which the seed-0 model puts CVE i in its month's top 100."""
    from src.models import classical
    d = c.data()
    X = d["X_eval"]
    same = (d["scoring_date_eval"] == d["scoring_date_eval"][i]) & X["epss_pit"].notna().to_numpy()
    pairs = X.loc[same, ["epss_pit", "epss_pit_pct"]].sort_values("epss_pit")
    e0 = float(X["epss_pit"].iloc[i])
    grid = np.geomspace(1e-5, 1.0, EPSS_GRID)
    if not np.isnan(e0):
        grid = np.unique(np.append(grid, e0))
    Q = pd.concat([X.iloc[[i]]] * len(grid), ignore_index=True)
    Q["epss_pit"] = grid
    Q["epss_pit_pct"] = np.interp(grid, pairs.epss_pit.to_numpy(), pairs.epss_pit_pct.to_numpy())
    hit = classical.predict(c.model("xgboost", 0), Q) >= tau_month
    # The statement "in the top 100 if EPSS >= y" holds only if every EPSS above y also hits.
    monotone_from = next((k for k in range(len(grid)) if hit[k:].all()), None) if hit.any() else None
    return {"epss_now": e0, "epss_needed": float(grid[monotone_from]) if monotone_from is not None else np.nan,
            "any_epss": bool(hit.all()), "no_epss": bool(not hit.any()),
            "monotone": monotone_from is not None and hit[:monotone_from].sum() == 0}


# ---------------------------------------------------------------- card rendering
def _fmt_epss(x) -> str:
    return "—" if pd.isna(x) else f"{x:.4f}"


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _header(row, x) -> list[str]:
    pct = "" if pd.isna(x.epss_pit_pct) else f" ({_ordinal(round(x.epss_pit_pct * 100))} percentile)"
    return [f"{row.cve_id}   ·   scoring month {row.month}",
            f"CVSS {x.cvss_score:.1f} (version {x.cvss_version:.1f})   ·   EPSS {_fmt_epss(x.epss_pit)}{pct}"]


def render(fmt: str, header: list[str], body: dict, path) -> None:
    """One card as a PNG: format name, CVE facts, then the explanation (chart or text)."""
    chart = body.get("values") is not None
    fig = plt.figure(figsize=(8.6, 5.4 if chart else 3.0), dpi=150)
    fig.patch.set_facecolor("white")
    fig.text(0.04, 0.95, FORMATS[fmt], fontsize=15, weight="bold", color="#1f1f1f", va="top")
    fig.text(0.04, 0.95 - (0.075 if chart else 0.13), "\n".join(header), fontsize=10.5, color="#444",
             va="top", linespacing=1.5)
    if body.get("note"):
        fig.text(0.04, 0.745 if chart else 0.56, body["note"], fontsize=9.5, color="#666", va="top", style="italic")
    if chart:
        v, labels = np.asarray(body["values"], float), body["labels"]
        order = np.argsort(-np.abs(v))[:8][::-1]
        ax = fig.add_axes([0.42, 0.10, 0.54, 0.49])
        ax.barh(range(len(order)), v[order], color=[UP if v[j] > 0 else DOWN for j in order], height=0.62)
        ax.set_yticks(range(len(order)), [textwrap.fill(textwrap.shorten(labels[j], 76, placeholder="…"), 40) for j in order], fontsize=8.5)
        ax.axvline(0, color="#888", lw=0.8)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.tick_params(axis="x", labelsize=8, colors="#555")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel(body["xlabel"], fontsize=8.5, color="#555")
        fig.text(0.04, 0.685, body["title"], fontsize=10, color="#333")
        fig.text(0.04, 0.645, "■ raises the score", fontsize=9, color=UP)
        fig.text(0.20, 0.645, "■ lowers the score", fontsize=9, color=DOWN)
    else:
        fig.text(0.04, 0.47, textwrap.fill(body["text"], 95), fontsize=11, color="#1f1f1f", va="top",
                 linespacing=1.45)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def card_body(fmt: str, k: int, i: int, phi_test, lime, ebm_c, ebm_names, thr: dict, names) -> dict:
    if fmt == "F0":
        return {"text": "No explanation is shown for this CVE."}
    if fmt == "F1":
        return {"values": phi_test, "labels": [nice(n) for n in names], "xlabel": "contribution to the score (log-odds)",
                "title": "What raised or lowered the model's score, compared with an average recent CVE"}
    if fmt == "F2":
        return {"values": lime, "labels": [nice(n) for n in names], "xlabel": "local weight (probability)",
                "title": "How the model's score responds to each factor around this CVE"}
    if fmt == "F3":
        if thr["no_epss"]:
            text = "What-if: with everything else about this CVE unchanged, no EPSS value would put it in this month's top 100."
        elif thr["any_epss"]:
            text = ("What-if: with everything else about this CVE unchanged, the model puts it in this month's top 100 "
                    "at any EPSS value. Its other properties decide it.")
        else:
            text = ("What-if: with everything else about this CVE unchanged, the model puts it in this month's top 100 "
                    f"if its EPSS score is at least {thr['epss_needed']:.4f}.")
        return {"text": text}
    if fmt == "F4":
        return {"values": ebm_c, "labels": [nice(n) for n in ebm_names], "xlabel": "contribution to the score (log-odds)",
                "title": "Contribution of each factor, compared with an average recent CVE",
                "note": "This card explains a different, glass-box model (EBM). On this card, \"the model\" means the EBM."}
    if fmt == "F5":
        top = np.argsort(-np.abs(phi_test))[:3]
        parts = [f"{nice(names[j])} ({'raises' if phi_test[j] > 0 else 'lowers'} the score)" for j in top]
        return {"text": f"The main reason for the model's assessment of this CVE is {parts[0]}. "
                        f"Next come {parts[1]}, then {parts[2]}."}
    raise KeyError(fmt)


# ---------------------------------------------------------------- build
def _group(name: str) -> str:
    return c.group_of(name)


def build() -> dict:
    from src.models.d4_interpretable import load_model

    attr = attributions()
    names = c.feature_names()
    d = c.data()
    X = d["X_eval"]
    s = stimuli()
    p0, rank0, tau = seed0_scores()
    train = training_cves(set(s.cve_id), rank0)
    both = pd.concat([s.assign(kind="study"), train.assign(kind="training")])

    bg = test_background()
    xgb = c.model("xgboost", 0)
    phi_test = c.xgb_shap(xgb, X.iloc[both.index.to_numpy()], bg)
    ebm = load_model(c.CACHE_DIR / "d4_ebm_s0.pkl").m
    ebm_names = list(ebm.term_names_)
    ebm_bg_mean = ebm.eval_terms(bg).mean(axis=0)
    ebm_c = ebm.eval_terms(X.iloc[both.index.to_numpy()]) - ebm_bg_mean
    ebm_pred = pd.read_pickle(c.CACHE_DIR / "d4_test_predictions.pkl")["ebm__s0"].to_numpy()
    ebm_rank = pd.Series(ebm_pred).groupby(d["group_eval"]).rank(ascending=False, method="first").to_numpy()

    CARD_DIR.mkdir(exist_ok=True)
    square = latin_square()
    rows, review = [], []
    for j, (i, row) in enumerate(both.iterrows()):
        k = row.pos
        lime = attr["lime_xgboost"][k]
        thr = epss_threshold(i, float(tau[row.month]))
        grp = pd.Series(phi_test[j], index=names).groupby([_group(n) for n in names]).sum()
        in100 = bool(rank0[i] <= 100)
        rec = {"kind": row.kind, "cve_id": row.cve_id, "month": row.month,
               "stratum": row.get("stratum"), "block": row.get("block"), "position": row.get("position"),
               "training_id": row.get("training_id"), "training_format": row.get("format"),
               "kev": int(row.y), "xgb_rank_seed_mean": int(row.rank_in_month), "xgb_rank": int(rank0[i]),
               "month_size": int(row.month_size), "T1_in_top100_xgb": in100,
               "T1_in_top100_ebm": bool(ebm_rank[i] <= 100), "ebm_rank": int(ebm_rank[i]),
               "T2_top_factor_F1_F5": names[int(np.argmax(np.abs(phi_test[j])))],
               "T2_top_factor_F2": names[int(np.argmax(np.abs(lime)))],
               "T2_top_factor_F4": ebm_names[int(np.argmax(np.abs(ebm_c[j])))],
               "T2_top_group_F0_F3": grp.abs().idxmax(),
               "F3_epss_needed": thr["epss_needed"], "F3_any_epss": thr["any_epss"], "F3_no_epss": thr["no_epss"],
               "F3_monotone": thr["monotone"],
               "F3_implies_top100": bool(thr["any_epss"] or (not thr["no_epss"] and thr["epss_now"] >= thr["epss_needed"]))}
        rows.append(rec)
        header = _header(row, X.iloc[i])
        fmts = [row.format] if row.kind == "training" else list(FORMATS)
        for f in fmts:
            body = card_body(f, k, i, phi_test[j], lime, ebm_c[j], ebm_names, thr, names)
            if row.kind == "training":
                files = [CARD_DIR / f"TRAIN_0{row.training_id[-1]}.png"]
            else:
                b = int(row.block.split("_")[1])
                files = [CARD_DIR / f"G{g}_{int(row.position):02d}.png" for g in range(1, 7)
                         if square.loc[f"group_{g}", f"block_{b}"] == f]
            for path in files:
                render(f, header, body, path)
            label = row.training_id if row.kind == "training" else f"C{int(row.position):02d}"
            review.append((row.kind, label, f, files[0]))

    key = pd.DataFrame(rows)
    study = key[key.kind == "study"].drop(columns=["kind", "training_id", "training_format"])
    study["position"] = study.position.astype(int)
    study.sort_values("position").to_csv(OUT / "d6_stimuli.csv", index=False)
    trainkey = key[key.kind == "training"].drop(columns=["kind", "stratum", "block", "position"])
    trainkey.to_csv(OUT / "d6_training_key.csv", index=False)
    square.to_csv(OUT / "d6_latin_square.csv")
    _training_answers(trainkey)
    _review_page(review)
    return {"stimuli": study, "training": trainkey, "square": square, "n_images": len(list(CARD_DIR.glob("*.png")))}


def _q2_option(fmt: str, r) -> str:
    col = {"F0": "T2_top_factor_F1_F5", "F3": "T2_top_factor_F1_F5", "F1": "T2_top_factor_F1_F5",
           "F5": "T2_top_factor_F1_F5", "F2": "T2_top_factor_F2", "F4": "T2_top_factor_F4"}[fmt]
    g = _group(r[col])
    return {"EPSS": "EPSS (exploit prediction score)", "CVSS": "CVSS (score, severity or version)",
            "text": "Description text (keywords)"}[g]


def _training_answers(t: pd.DataFrame) -> None:
    lines = ["# D6 training cards: answer text for the section after each card", "",
             "Paste each block into a text item in the section that follows the training card.", ""]
    for _, r in t.iterrows():
        f = r.training_format
        top = r.T1_in_top100_ebm if f == "F4" else r.T1_in_top100_xgb
        model = "the EBM" if f == "F4" else "the model"
        lines += [f"## {r.training_id} — {FORMATS[f]} ({r.cve_id})", "",
                  f"- **Q1:** {'Yes' if top else 'No'}. {model.capitalize()} "
                  f"{'puts' if top else 'does not put'} this CVE in its top 100 this month.",
                  f"- **Q2:** {_q2_option(f, r)}." + (" On the No explanation card this is a guess: there is "
                                                     "nothing to read it from." if f == "F0" else ""),
                  "- **Q3 and Q4** have no right answer. They ask for your own judgement.", ""]
    (OUT / "d6_training_answers.md").write_text("\n".join(lines), encoding="utf-8")


def _review_page(review) -> None:
    def img(path):
        return base64.b64encode(path.read_bytes()).decode()
    parts = [f"<figure><figcaption>{html.escape(str(kind))} {html.escape(str(pos))} · {f} · {FORMATS[f]}</figcaption>"
             f"<img src='data:image/png;base64,{img(path)}'></figure>" for kind, pos, f, path in review]
    page = ("<!doctype html><meta charset='utf-8'><title>D6 stimulus cards</title><style>"
            "body{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#222}"
            "figure{margin:1.5rem 0;border:1px solid #ddd;border-radius:6px;padding:.5rem}"
            "figcaption{font-size:.8rem;color:#666}img{max-width:100%}</style>"
            "<h1>D6 cards for review (public CVEs only)</h1><p>Every study CVE in all six formats, plus the six "
            "training cards. Participants see only the PNGs in <code>outputs/d6_cards/</code>, one format per CVE. "
            "Captions are for review only.</p>" + "".join(parts))
    (OUT / "d6_stimulus_cards.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = build()
    print(out["square"].to_string())
    print(out["stimuli"].groupby(["block", "stratum"]).size().unstack(fill_value=0))
    print("images:", out["n_images"])
