import logging

import numpy as np
import pandas as pd
from src.simulator.config import PRIORITY_ORDER, SimulatorConfig
logger = logging.getLogger(__name__)

def compute_real_component(findings: pd.DataFrame, config: SimulatorConfig) -> np.ndarray:
    is_vuln = findings["source_layer"].to_numpy() == "L1"

    epss_column = "epss_percentile" if config.use_epss_percentile else "epss_score"
    epss = findings[epss_column].fillna(0.0).to_numpy(dtype=float)
    in_kev = findings["in_kev"].fillna(0).to_numpy(dtype=float)
    public_exploit = findings["public_exploit"].fillna(0).to_numpy(dtype=float)
    vuln_component = config.w_epss * epss + config.w_in_kev * in_kev + config.w_public_exploit * public_exploit
    misconfig_component = (
        findings["base_severity"].map(config.severity_score).to_numpy(dtype=float)
        * config.misconfig_scale
    )
    return np.where(is_vuln, vuln_component, misconfig_component)

def compute_context_component(
    findings: pd.DataFrame, assets: pd.DataFrame, config: SimulatorConfig
) -> np.ndarray:
    context = assets.set_index("asset_id").loc[findings["asset_id"]]
    tier_weights = np.array(config.tier_weights)
    tier_term = tier_weights[context["criticality_tier"].to_numpy()]
    internet_term = context["internet_facing"].to_numpy(dtype=float)
    regulatory_term = context["regulatory_scope"].to_numpy(dtype=float)
    sla_term = findings["sla_breached"].to_numpy(dtype=float)
    recurrence_term = np.minimum(
        findings["recurrence_count"].to_numpy(dtype=float) / config.recurrence_cap, 1.0
    )

    return (
        config.w_tier * tier_term
        + config.w_internet_facing * internet_term
        + config.w_regulatory * regulatory_term
        + config.w_sla_breached * sla_term
        + config.w_recurrence * recurrence_term
    )


def assign_labels(scores: np.ndarray, config: SimulatorConfig) -> np.ndarray:
    labels = np.full(len(scores), "Low", dtype=object)
    labels[scores >= config.threshold_medium] = "Medium"
    labels[scores >= config.threshold_high] = "High"
    labels[scores >= config.threshold_critical] = "Critical"
    return labels
def inject_label_noise(
    labels: np.ndarray, config: SimulatorConfig, rng: np.random.Generator
) -> np.ndarray:
    if config.noise_level <= 0:
        return labels
    order = list(PRIORITY_ORDER)
    index = np.array([order.index(label) for label in labels])
    flip = rng.random(len(labels)) < config.noise_level
    direction = rng.choice([-1, 1], size=len(labels))
    index[flip] = np.clip(index[flip] + direction[flip], 0, len(order) - 1)
    return np.array([order[i] for i in index], dtype=object)


def label_findings(
    findings: pd.DataFrame,
    assets: pd.DataFrame,
    config: SimulatorConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    real = compute_real_component(findings, config)
    context = compute_context_component(findings, assets, config)
    score = config.real_component_weight * real + config.context_component_weight * context
    labelled = findings.copy()
    labelled["real_component"] = real
    labelled["context_component"] = context
    labelled["priority_score"] = score
    labelled["priority_label_clean"] = assign_labels(score, config)
    labelled["priority_label"] = inject_label_noise(
        labelled["priority_label_clean"].to_numpy(), config, rng
    )

    distribution = labelled["priority_label"].value_counts(normalize=True)
    logger.info(
        "Labels: %s",
        ", ".join(f"{label} {100 * distribution.get(label, 0):.1f}%" for label in PRIORITY_ORDER),
    )
    return labelled
