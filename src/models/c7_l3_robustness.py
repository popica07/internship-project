"""C7 - L3 robustness sweeps (exploratory, descriptive; L3 is SIMULATED).

Design: Study C addendum 3, reports/analysis_plan_preregistration.md
(commit dafbf3c), registered before any C7 model ran.

The stored L3 findings are relabelled under each configuration with
src/simulator/labeller.py (the estate itself is not regenerated). Target,
model and splits are those of C4 L3: High/Critical, XGBoost defaults,
finding-only / context-only / all features, 10 grouped-by-asset 80/20 splits.

- C7a  misconfig_scale       in {0.25, 0.40, 0.55, 0.70, 0.85, 1.00}
- C7b  noise_level           in {0, 0.05, 0.10, 0.20, 0.30, 0.40}  (train noisy; test clean and noisy)
- C7c  real_component_weight in {0.40, 0.50, 0.60, 0.70, 0.80}

Thresholds are "recalibrated" (score quantiles reproducing the default
class sizes) for every model; class sizes under the "fixed" default
thresholds are reported descriptively.

Usage:  python -m src.models.c7_l3_robustness
"""

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

from src.evaluation.metrics import evaluate
from src.models import classical
from src.models.baselines import SEEDS
from src.models.c4_ablation import CONTEXT, FINDING
from src.simulator import labeller
from src.simulator.config import DEFAULT_CONFIG, PRIORITY_ORDER

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path("outputs")
FINDINGS = Path("data/simulator/l3_simulated_findings.csv")
ASSETS = Path("data/simulator/l3_assets.csv")
SETS = {"finding_only": FINDING, "context_only": CONTEXT, "all": FINDING + CONTEXT}
SWEEPS = {
    "C7a_misconfig_scale": ("misconfig_scale", [0.25, 0.40, 0.55, 0.70, 0.85, 1.00]),
    "C7c_real_weight": ("real_component_weight", [0.40, 0.50, 0.60, 0.70, 0.80]),
}
NOISE = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]
POSITIVE = ["High", "Critical"]
REPORT = ["pr_auc", "precision_at_100", "roc_auc"]


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    f = pd.read_csv(FINDINGS, low_memory=False)
    a = pd.read_csv(ASSETS, low_memory=False)
    X = f[FINDING + CONTEXT].copy()
    for col in X.columns:                       # identical preprocessing to C4 L3
        if X[col].dtype == object:
            X[col] = X[col].astype("category")
        elif X[col].dtype == bool:
            X[col] = X[col].astype(int)
    return f, a, X


def score(f, a, cfg) -> np.ndarray:
    real = labeller.compute_real_component(f, cfg)
    ctx = labeller.compute_context_component(f, a, cfg)
    return cfg.real_component_weight * real + cfg.context_component_weight * ctx


def default_shares(f, a) -> dict:
    lab = labeller.assign_labels(score(f, a, DEFAULT_CONFIG), DEFAULT_CONFIG)
    return {k: float(np.mean(lab == k)) for k in PRIORITY_ORDER}


def recalibrated(s: np.ndarray, shares: dict) -> np.ndarray:
    """Thresholds at the score quantiles that reproduce the default class sizes."""
    crit = np.quantile(s, 1 - shares["Critical"])
    high = np.quantile(s, 1 - shares["Critical"] - shares["High"])
    med = np.quantile(s, shares["Low"])
    cfg = replace(DEFAULT_CONFIG, threshold_critical=crit, threshold_high=high, threshold_medium=med)
    return labeller.assign_labels(s, cfg)


def describe(f, labels: np.ndarray) -> dict:
    pos = np.isin(labels, POSITIVE)
    return {**{f"share_{k}": float(np.mean(labels == k)) for k in PRIORITY_ORDER},
            "ami_source_layer": float(adjusted_mutual_info_score(f.source_layer, labels)),
            "l2_share_of_high_critical": float((f.source_layer.to_numpy()[pos] == "L2").mean()) if pos.any() else np.nan}


def fit_eval(X, groups, y_train_full, y_eval_sets: dict, seed: int) -> list[dict]:
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, groups=groups))
    rows = []
    for name, cols in SETS.items():
        m = XGBClassifier(tree_method="hist", enable_categorical=True, n_jobs=classical.N_JOBS, random_state=seed)
        m.fit(X.iloc[tr][cols], y_train_full[tr])
        p = m.predict_proba(X.iloc[te][cols])[:, 1]
        for test_label, y in y_eval_sets.items():
            rows.append({"feature_set": name, "seed": seed, "test_label": test_label, **evaluate(y[te], p)})
    return rows


def sweep(f, a, X, shares) -> tuple[pd.DataFrame, pd.DataFrame]:
    results, desc = [], []
    for sweep_name, (param, values) in SWEEPS.items():
        for v in values:
            cfg = replace(DEFAULT_CONFIG, **{param: v})
            if param == "real_component_weight":
                cfg = replace(cfg, context_component_weight=round(1 - v, 10))
            s = score(f, a, cfg)
            lab_fixed = labeller.assign_labels(s, DEFAULT_CONFIG)
            lab_recal = recalibrated(s, shares)
            desc += [{"sweep": sweep_name, "value": v, "thresholds": "fixed", **describe(f, lab_fixed)},
                     {"sweep": sweep_name, "value": v, "thresholds": "recalibrated", **describe(f, lab_recal)}]
            y = np.isin(lab_recal, POSITIVE).astype(int)
            for seed in SEEDS:
                results += [{"sweep": sweep_name, "value": v, **r} for r in fit_eval(X, f.asset_id, y, {"clean": y}, seed)]
            logger.info("%s %s=%.2f done", sweep_name, param, v)
    return pd.DataFrame(results), pd.DataFrame(desc)


def noise(f, a, X) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = score(f, a, DEFAULT_CONFIG)
    clean = labeller.assign_labels(s, DEFAULT_CONFIG)
    y_clean = np.isin(clean, POSITIVE).astype(int)
    results, desc = [], []
    for n in NOISE:
        cfg = replace(DEFAULT_CONFIG, noise_level=n)
        for seed in SEEDS:
            noisy = labeller.inject_label_noise(clean, cfg, np.random.default_rng([seed, 7]))
            y_noisy = np.isin(noisy, POSITIVE).astype(int)
            if seed == SEEDS[0]:
                desc.append({"sweep": "C7b_noise", "value": n, "thresholds": "fixed",
                             "labels_changed": float(np.mean(noisy != clean)),
                             "positives_changed": float(np.mean(y_noisy != y_clean)), **describe(f, noisy)})
            results += [{"sweep": "C7b_noise", "value": n, **r}
                        for r in fit_eval(X, f.asset_id, y_noisy, {"clean": y_clean, "noisy": y_noisy}, seed)]
        logger.info("C7b noise=%.2f done", n)
    return pd.DataFrame(results), pd.DataFrame(desc)


def reading(summary: pd.DataFrame) -> pd.DataFrame:
    """The registered reading rule: does C4's L3 ablation conclusion hold in each configuration?"""
    rows = []
    for (sw, v, tl), g in summary.groupby(["sweep", "value", "test_label"]):
        m, sd = g.set_index("feature_set")["pr_auc_mean"], g.set_index("feature_set")["pr_auc_std"]
        best_single = max(m["finding_only"], m["context_only"])
        rows.append({"sweep": sw, "value": v, "test_label": tl, "all": m["all"], "finding_only": m["finding_only"],
                     "context_only": m["context_only"], "margin_all_vs_best_single": m["all"] - best_single,
                     "largest_std": float(sd.max()),
                     "holds": bool((m["all"] - best_single > sd.max()) and best_single < 0.9)})
    return pd.DataFrame(rows)


def run() -> dict:
    from src.tracking import log_experiment

    f, a, X = load()
    shares = default_shares(f, a)
    res_s, desc_s = sweep(f, a, X, shares)
    res_n, desc_n = noise(f, a, X)
    results = pd.concat([res_s, res_n], ignore_index=True)
    results.to_csv(OUTPUT_DIR / "c7_results_by_seed.csv", index=False)
    desc = pd.concat([desc_s, desc_n], ignore_index=True)
    desc.to_csv(OUTPUT_DIR / "c7_label_descriptives.csv", index=False)
    g = results.groupby(["sweep", "value", "test_label", "feature_set"])[REPORT]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std")).reset_index()
    summary.to_csv(OUTPUT_DIR / "c7_summary.csv", index=False)
    read = reading(summary)
    read.to_csv(OUTPUT_DIR / "c7_reading.csv", index=False)
    noise_all = summary[(summary.sweep == "C7b_noise") & (summary.feature_set == "all")]
    below = noise_all[(noise_all.test_label == "clean") & (noise_all.pr_auc_mean < 0.9)]
    log_experiment("C7", run_name="C7_l3_robustness_SIMULATED",
                   params={"design": "Study C addendum 3 (dafbf3c)", "data": "L3 SIMULATED - not ground truth",
                           "model": "xgboost defaults", "split": "10x grouped-by-asset 80/20"},
                   metrics={"configs_where_c4_conclusion_holds": int(read[read.test_label == "clean"].holds.sum()),
                            "configs_total": int((read.test_label == "clean").sum()),
                            "first_noise_below_0_9_clean": float(below.value.min()) if len(below) else -1.0},
                   artifacts=sorted(OUTPUT_DIR.glob("c7_*")), tags={"layer": "L3_simulated", "study": "C"})
    return {"summary": summary, "descriptives": desc, "reading": read}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    pd.set_option("display.width", 250, "display.max_rows", 200)
    out = run()
    print(out["descriptives"].round(4).to_string())
    print(out["reading"].round(4).to_string())
