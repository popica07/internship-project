import numpy as np
def expected_cost(y_true, decide, cost_ratio: float) -> float:
    y = np.asarray(y_true).astype(bool)
    d = np.asarray(decide).astype(bool)
    false_negatives = np.sum(y & ~d)
    false_positives = np.sum(~y & d)
    return float((cost_ratio * false_negatives + false_positives) / len(y) * 1000)

def best_threshold(y_true, y_prob, cost_ratio: float) -> float:
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(y_prob, float)
    candidates = np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, 2001)), [np.inf]]))
    pos, neg = np.sort(p[y]), np.sort(p[~y])
    false_negatives = np.searchsorted(pos, candidates, side="left")
    false_positives = len(neg) - np.searchsorted(neg, candidates, side="left")
    costs = cost_ratio * false_negatives + false_positives
    return float(candidates[int(np.argmin(costs))])

def bayes_threshold(cost_ratio: float) -> float:
    return 1.0 / (1.0 + cost_ratio)
