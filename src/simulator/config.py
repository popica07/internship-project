from dataclasses import dataclass, field
@dataclass(frozen=True)
class BusinessUnit:
    name: str
    weight: float
    criticality_bias: float
    pci_likelihood: float
    dora_likelihood: float
    remediation_discipline: float
@dataclass(frozen=True)
class SimulatorConfig:
    seed: int = 42

    n_assets: int = 5_000
    business_units: tuple[BusinessUnit, ...] = (
        BusinessUnit("Payments", 0.14, 0.85, 0.80, 0.95, 0.75),
        BusinessUnit("Retail Banking", 0.22, 0.65, 0.55, 0.90, 0.65),
        BusinessUnit("Investment Banking", 0.18, 0.75, 0.10, 0.90, 0.70),
        BusinessUnit("Wealth Management", 0.12, 0.55, 0.15, 0.85, 0.60),
        BusinessUnit("Risk & Compliance", 0.10, 0.70, 0.05, 0.95, 0.80),

        BusinessUnit("Corporate IT", 0.16, 0.25, 0.05, 0.40, 0.45),
        BusinessUnit("Digital Channels", 0.08, 0.60, 0.45, 0.75, 0.70),
    )
    environments: tuple[tuple[str, float], ...] = (
        ("production", 0.35),
        ("staging", 0.20),
        ("development", 0.33),
        ("dr", 0.12),
    )
    non_prod_tier_floor: int = 2
    regions: tuple[tuple[str, float], ...] = (
        ("eu-central-1", 0.34),
        ("eu-west-1", 0.26),
        ("us-east-1", 0.22),
        ("ap-southeast-1", 0.10),
        ("us-west-2", 0.08),
    )
    providers: tuple[tuple[str, float], ...] = (
        ("aws", 0.55),
        ("azure", 0.32),
        ("gcp", 0.13),
    )
    internet_facing_by_env: tuple[tuple[str, float], ...] = (
        ("production", 0.22),
        ("staging", 0.10),
        ("development", 0.06),
        ("dr", 0.12),
    )

    principals_per_100_assets: int = 22
    admin_principal_share: float = 0.06
    mean_assets_per_principal: float = 9.0
    cross_bu_edge_probability: float = 0.08
    assume_role_edge_probability: float = 0.04
    mean_misconfig_findings_per_asset: float = 5.5
    mean_vuln_findings_per_asset: float = 2.5
    vuln_recency_window_days: int = 1_460
    vuln_recency_half_life_days: int = 365

    simulation_window_days: int = 540
    sla_days_by_severity: tuple[tuple[str, int], ...] = (
        ("critical", 7),
        ("high", 30),
        ("medium", 90),
        ("low", 180),
        ("informational", 365),
    )
    internet_facing_sla_multiplier: float = 0.5
    recurrence_probability: float = 0.18
    max_recurrences: int = 8
    real_component_weight: float = 0.60
    context_component_weight: float = 0.40
    w_epss: float = 0.40
    w_in_kev: float = 0.35
    w_public_exploit: float = 0.25


    use_epss_percentile: bool = True

    misconfig_scale: float = 0.55

    misconfig_severity_map: tuple[tuple[str, float], ...] = (
        ("critical", 1.00),
        ("high", 0.75),
        ("medium", 0.50),
        ("low", 0.25),
        ("informational", 0.10),
        ("unknown", 0.50),
    )
    w_tier: float = 0.30
    w_internet_facing: float = 0.20
    w_regulatory: float = 0.20
    w_sla_breached: float = 0.15
    w_recurrence: float = 0.15
    recurrence_cap: int = 5

    tier_weights: tuple[float, ...] = (1.00, 0.75, 0.50, 0.25, 0.00)


    threshold_critical: float = 0.545
    threshold_high: float = 0.420
    threshold_medium: float = 0.285
    noise_level: float = 0.0
    def sla_days(self) -> dict[str, int]:
        return dict(self.sla_days_by_severity)
    def severity_score(self, severity: str | None) -> float:
        return dict(self.misconfig_severity_map).get(severity or "unknown", 0.50)

DEFAULT_CONFIG = SimulatorConfig()

PRIORITY_ORDER: tuple[str, ...] = ("Low", "Medium", "High", "Critical")

def as_records(config: SimulatorConfig) -> list[dict]:

    records = []
    for key, value in vars(config).items():
        if key == "business_units":
            for bu in value:
                for bu_key, bu_value in vars(bu).items():
                    if bu_key != "name":
                        records.append({"parameter": f"business_unit.{bu.name}.{bu_key}", "value": bu_value})
        elif isinstance(value, tuple) and value and isinstance(value[0], tuple):
            for item_key, item_value in value:
                records.append({"parameter": f"{key}.{item_key}", "value": item_value})
        else:
            records.append({"parameter": key, "value": value})
    return records
_ = field
