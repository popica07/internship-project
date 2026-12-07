from common import *

write("notebooks/C7_l3_robustness.ipynb", [
md("""# C7 — L3 robustness sweeps (SIMULATED; exploratory, descriptive)

The locked evaluation protocol made C7 binding ("`misconfig_scale` is swept in C7"). It was pre-registered as Study C addendum 3 (commit dafbf3c) before any C7 model ran.

**Setup.**
- The stored L3 findings (39,989) are relabelled under each configuration with the simulator's own labeller. Relabelling reproduces the stored scores exactly.
- Target, model and splits are those of C4 L3: High or Critical; XGBoost defaults; finding-only / context-only / all features; 10 grouped-by-asset 80/20 splits.
- Thresholds are recalibrated to keep the default class sizes. Class sizes under the fixed default thresholds are shown too, because the protocol requires one or the other.

**L3 is simulated. Nothing here is evidence about real data.** The question is how much the C4 L3 conclusions depend on choices made when the label formula was written.

Run: `python -m src.models.c7_l3_robustness` (about 1–2 min)."""),
SETUP,
md("## (1) What each choice does to the labels"),
code("""d = pd.read_csv("outputs/c7_label_descriptives.csv")
d.drop(columns=["labels_changed", "positives_changed"]).round(3)"""),
md("""- **`misconfig_scale` decides which layer gets flagged.** With thresholds recalibrated, the share of misconfigurations (L2) among High/Critical findings rises from 45% at 0.25, to 83% at the default 0.55, to 99.7% at 1.00 (the original unscaled formula).
- The `source_layer` shortcut (AMI) grows with it: 0.013 → 0.098 → 0.264.
- With the thresholds fixed, scale 1.00 would flag 42% of all findings as High/Critical, against 5.6% at the default. This is the coupling the protocol warns about.
- **The real/context weight barely moves the layer mix** (L2 share 83–86%), but it changes which features carry the label (see (3))."""),
md("## (2) Registered reading rule: does C4's L3 conclusion hold?"),
code('pd.read_csv("outputs/c7_reading.csv").round(4)'),
md("""**Holds in all 23 configurations:**
- "all" beats the better single-source set by 0.22–0.61 PR-AUC, far more than the split std (at most 0.04);
- no single-source set reaches 0.9.

So the claim "you need both the finding and its context" is robust to every choice swept here."""),
md("## (3) But *which* half matters more is set by the formula, not discovered"),
code("""s = pd.read_csv("outputs/c7_summary.csv")
t = s[(s.test_label == "clean") & s.sweep.isin(["C7a_misconfig_scale", "C7c_real_weight"])]
t.pivot_table(index=["sweep", "value"], columns="feature_set", values="pr_auc_mean").round(3)"""),
md("""- **Real/context weight:**
  - at 0.40, context-only reaches 0.68 PR-AUC and finding-only 0.16;
  - at 0.80 the two swap (0.16 against 0.69).
- **`misconfig_scale`:** pushes the balance the same way.
- **C4's "0.388 vs 0.388" at the default is a coincidence of the 60/40 and 0.55 choices.** The thesis must not report from L3 that "finding features and context matter equally", or that either matters more. That would be reading our own weights back.

The robust statement is only the qualitative one in (2)."""),
md("## (4) Label noise: train on noisy labels, score on clean and on noisy test labels"),
code("""n = s[(s.sweep == "C7b_noise") & (s.feature_set == "all")]
n.pivot_table(index="value", columns="test_label", values=["pr_auc_mean", "precision_at_100_mean"]).round(3)"""),
code("""d[d.sweep == "C7b_noise"][["value", "labels_changed", "positives_changed", "share_High", "share_Critical"]].round(3)"""),
md("""- **The model recovers the formula through heavy noise.** On clean test labels, PR-AUC is still 0.917 at 40% noise, where 29% of labels are bumped. No noise level drops it below 0.9 (the registered rule).
- **Evaluating against noisy labels understates the model badly:**
  - 0.87 at 5% noise;
  - 0.64 at 20%;
  - 0.52 at 40%.

  The model hasn't got worse; the yardstick has.
- **This matters for any real deployment.** Analyst-assigned priorities are noisy, so a model scored against them will look much weaker than it is. A small, carefully adjudicated test set is worth more than a large noisy one.
- This finally gives C4's registered clean-vs-noisy check content; it was empty because `noise_level` was 0."""),
md("""## Summary (L3, SIMULATED)
1. **Robust:** both finding and context features are needed. This holds across every `misconfig_scale`, noise level and real/context weight swept.
2. **Not robust:** which half matters more, and how much of the flagged queue is misconfigurations, are set directly by the formula's weights. Report them as consequences of a documented design choice, not as findings.
3. **Noise:** learning is robust (clean-label PR-AUC ≥ 0.92 at 40% noise), but measurement is not. Noisy evaluation labels cut the apparent PR-AUC roughly in half."""),
])
