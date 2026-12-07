import logging
import numpy as np
from sklearn.metrics import cohen_kappa_score
logger = logging.getLogger(__name__)

def kappa_with_ci(
    rater_a,
    rater_b,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    weights: str | None = None,
) -> dict:
    a = np.asarray(rater_a)
    b = np.asarray(rater_b)
    n = len(a)
    if n == 0:
        return {"kappa": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": 0, "std": np.nan}
    kappa = cohen_kappa_score(a, b, weights=weights)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        if len(set(a[idx])) < 2 and len(set(b[idx])) < 2:
            continue
        samples.append(cohen_kappa_score(a[idx], b[idx], weights=weights))

    if not samples:
        return {"kappa": kappa, "ci_low": np.nan, "ci_high": np.nan, "n": n, "std": np.nan}
    alpha = (1 - confidence) / 2
    return {
        "kappa": float(kappa),
        "ci_low": float(np.quantile(samples, alpha)),
        "ci_high": float(np.quantile(samples, 1 - alpha)),
        "n": int(n),
        "std": float(np.std(samples)),
    }
def interpret_kappa(kappa: float) -> str:
    if np.isnan(kappa):
        return "undefined"
    if kappa < 0:
        return "worse than chance"
    if kappa < 0.20:
        return "slight"
    if kappa < 0.40:
        return "fair"
    if kappa < 0.60:
        return "moderate"
    if kappa < 0.80:
        return "substantial"
    return "almost perfect"
def friedman_nemenyi(scores: "pd.DataFrame") -> dict:
    import pandas as pd
    import scikit_posthocs as sp
    from scipy.stats import friedmanchisquare
    complete = scores.dropna()
    statistic, p_value = friedmanchisquare(*[complete[c] for c in complete.columns])
    ranks = complete.rank(axis=1, ascending=False).mean().sort_values()
    nemenyi = sp.posthoc_nemenyi_friedman(complete.to_numpy())
    nemenyi.index = nemenyi.columns = complete.columns
    return {
        "statistic": float(statistic), "p_value": float(p_value),
        "mean_ranks": ranks, "nemenyi": pd.DataFrame(nemenyi),
        "n_blocks": len(complete), "n_blocks_dropped": len(scores) - len(complete),
    }
def wilcoxon_pair(a, b) -> dict:
    from scipy.stats import wilcoxon

    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = ~(np.isnan(a) | np.isnan(b))
    result = wilcoxon(a[mask], b[mask], zero_method="zsplit")
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue),
            "n": int(mask.sum()), "median_diff": float(np.median(a[mask] - b[mask]))}
