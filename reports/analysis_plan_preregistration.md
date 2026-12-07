# Pre-Registered Analysis Plan

**Experiment:** A6 · **Registered:** 2026-09-09 · **Before:** any Study B model is trained

Written after A6's EDA and before any modelling, per CLAUDE.md rule 13. Its
purpose is to state what will be tested and what would count as a negative
result *before* seeing any model output, so that a disappointing result cannot
be quietly reframed afterwards.

---

## Research questions

**SQ1** — Which ML methods are most suitable for classifying/prioritising
security findings?
**SQ2** — How can XAI make those predictions understandable to security
engineers?

---

## Hypotheses

| # | Hypothesis | Decides |
|---|---|---|
| H1 | A learned model beats CVSS-score ordering on PR-AUC and Precision@100 for KEV prediction (B2) | Whether ML adds anything over current practice |
| H2 | Gradient-boosted trees (XGBoost/LightGBM/CatBoost) beat logistic regression and single trees on PR-AUC (C1) | Model family choice for SQ1 |
| H3 | Learning-to-rank (LambdaMART) beats pointwise classification on NDCG@100 (C2) | Whether ranking objectives matter |
| H4 | Deep tabular models (TabNet, FT-Transformer) do **not** beat GBMs at this data scale (C3) | Whether complexity is justified |
| H5 | Performance decays as the test year moves further from the training year (B5) | Model maintenance burden |
| H6 | SHAP and LIME disagree materially on per-finding attributions (D5, Kendall's τ) | Reliability of explanations for SQ2 |

**Every one of these is allowed to fail.** H1 failing — no model beating CVSS —
is a publishable negative result and will be reported as the headline finding
if it occurs, not buried.

---

## Primary analyses

1. **B1 baselines** — CVSS v3 ordering, severity label, publication recency,
   EPSS-current ranking, random. Establishes the bar.
2. **B2 KEV prediction** — binary classification, temporal split at 2023-01-01,
   point-in-time EPSS only (see protocol §3).
3. **C1 model comparison** — 6 classical families × 10 seeds, Friedman +
   Nemenyi.
4. **C5 calibration** — Brier/ECE/reliability for every probabilistic model.
5. **D1/D2 explainability** — global SHAP + per-finding TreeSHAP/LIME.

## Features (fixed now)

**Permitted for B2:** CVSS base score, CVSS severity, CVSS version, CVE age at
split date, `public_exploit` (NVD `Exploit` reference tag), `has_patch`,
description-derived text features, **point-in-time EPSS only**.

**Forbidden for B2:** `epss_score` from the current snapshot; `kev_date_added`
and any field derived from it; anything computed after the split date.

## Label sources

- **L1/L2 experiments:** CISA KEV membership only. Never invented, never
  tool-severity-derived — A3 measured Prowler↔ScoutSuite agreement at
  κ = 0.179, so tool severity is not a trustworthy label.
- **L3 experiments:** the documented 60/40 formula, reported separately and
  never described as ground truth.

### KEV label timing under a temporal split (registered 2026-11-24, before B1)

`in_kev` is KEV membership *today*. 174 of the 1,038 training-period KEV CVEs
(published before 2023-01-01) were added to KEV only after that date.

- **Primary:** training labels are KEV **as of the split date**
  (`kev_date_added < T`; 864 positives); test labels are KEV as of the data
  snapshot (752 positives). This is exactly what a model built at `T` could
  have known.
- **Sensitivity:** training labels are KEV as of today (1,038 positives).
  Reported alongside the primary result, never in place of it.
- Implemented once in `src/evaluation/labels.py` (`temporal_labels`); every
  Study B experiment must use it.
- **Consequence to state in the write-up:** under the primary rule the 174
  late-added CVEs are training *negatives*. KEV's lag is therefore label noise
  in training, which bounds what B2 can achieve (see threat 5).

## Stopping and reporting rules

- Metrics are those in the locked protocol; no metric will be introduced after
  seeing results in order to make a model look better.
- Model selection is on PR-AUC alone.
- Minimum 10 seeds, mean ± std, everywhere.
- Any deviation from this plan is recorded in the CLAUDE.md Deviations Log with
  its reason and the date.

---

## Known threats to validity (stated up front)

1. **EPSS point-in-time coverage** — daily archives verified back to 2021; CVEs
   published before then have no contemporaneous EPSS and will be missing that
   feature rather than back-filled.
2. **The L3 label is partly our own function.** A model recovering it is not
   evidence the approach works on real bank data.
3. **L1/L2 scale mismatch in the L3 label** (A5) — resolved 2026-09-09 by the
   label amendment (evaluation protocol §7), but the residual `source_layer`
   signal (AMI ≈ 0.09) is not zero; L3 results must report it alongside any
   feature-ablation finding.
4. **No real enterprise data exists in this project.** No L3 result may be
   presented as a measurement of Deutsche Bank's estate.
5. **KEV is a lagging, partial ground truth** — it records exploitation that was
   *observed and published*, so absence of KEV membership is not evidence of
   non-exploitation. This bounds the ceiling on any B2 result.

---

## Study B design addendum (registered 2026-11-24, after B1, before any B2–B6 model)

Fixed before any learned model was trained. B1 (fixed orderings, no training)
had run; nothing below was tuned on a model result.

**Scoring date (point-in-time features).** A model built at split date `T`
scores each CVE as it would have been scored in practice:
- training CVEs (published < `T`): features as of `T`;
- test CVEs: features as of the first monthly EPSS snapshot on or after
  publication (1st of each month, 2021-05 onward; the 2026-11-23 download for
  the last weeks). Mean lag ≈ 15 days.

**Evaluation set for B2–B4/B6.** Test CVEs already in KEV on their scoring date
are excluded: an analyst would already know, so there is nothing to predict.
The number excluded is reported. Every scorer, B1 baselines included, is
re-evaluated on this same set, so all comparisons are like for like.

**Features — primary (strict point-in-time):** CVSS base score, CVSS severity
(ordinal), CVSS version, description text (TF-IDF → 64-d SVD, fitted on
training text only), point-in-time EPSS score and percentile.
- `public_exploit` / `has_patch` are moved to a **sensitivity** run. They come
  from NVD reference tags *as of today*, and NVD adds `Exploit` tags
  retroactively, often after exploitation is public — the same leakage class as
  EPSS-current. Stricter than the original plan, decided before any result.
- "CVE age at split date" is **dropped**: training ages span decades while test
  ages span days, so the feature can only encode KEV lag, not risk.
- Residual threat, stated not fixed: CVSS scores and descriptions are also
  today's versions; NVD rarely rescores, so this is minor.

**Models.** B2 primary: `HistGradientBoostingClassifier` (scikit-learn GBM; the
LightGBM build needs `libomp`, absent on this machine — LightGBM/XGBoost/
CatBoost belong to C1 anyway). Reference: L2-regularised logistic regression.
No class re-weighting, so probabilities stay calibratable for B6. 10 seeds.

**Labels.** As registered above: train = KEV as of `T`; test = KEV as of the
data snapshot. Sensitivity: train = KEV as of today.

**B3 (EPSS regression).** Target: logit of EPSS. Training target = EPSS as of
`T` (known at `T`); EPSS features excluded (it is the target). Evaluated as a
regression (Spearman ρ against today's EPSS on test) and as a KEV ranker.

**B4 (ranking).** Every scorer ranks each *monthly* batch of test CVEs — the
queue an analyst actually works. Metrics per month (P@10, NDCG@10, MAP, MRR);
Friedman across scorers with months as blocks, Nemenyi post-hoc, Wilcoxon for
B2 vs CVSS v3. Months with no KEV positive are excluded (metrics undefined).

**B5 (temporal drift).** Train on publication year `N`, test on `N+1..N+3`,
`N ∈ {2018,…,2021}`. To separate drift from KEV lag (B1 finding), labels use a
**fixed 365-day horizon**: positive iff added to KEV within 365 days of
publication, for train and test alike; only test years whose every CVE has
had 365 days (≤ 2024) are used. EPSS is excluded from B5 features (no
archive before 2021, so it would be absent for most `N`). H5 is tested here.

**B6 (cost-sensitive).** No bank cost data exists, so the cost ratio
`C_FN / C_FP` is swept over {10, 50, 100, 500}. Thresholds are chosen on a
validation year (train < 2022-01-01, validate on 2022, KEV as of 2023-01-01),
never on test. Compared policies: B2 model at its chosen threshold, CVSS ≥ 7,
CVSS ≥ 9, remediate-all, remediate-none; plus a fixed monthly remediation
budget (top-k per month). Calibration (Brier, ECE) of B2 is reported first.

**Deviation (2026-11-24, before B5 ran — a data property, not a result):** KEV
was launched on 2021-11-03, so a 365-day-horizon label is 0 for *every* CVE
published in 2016–2019 (14 positives in 2020). Training years 2018–2021 would
train on no positives. B5 therefore uses `N ∈ {2021, 2022, 2023, 2024}`, test
years `N+1..N+3` up to 2025, where 2025 is restricted to CVEs published by
2025-11-23 (the last date with a complete 365-day horizon). 2021 itself is
partially affected (KEV did not yet exist for its first ten months) — stated
as a caveat on the `N = 2021` row.

---

## Study C addendum — C1 design + Study B exploratory follow-ups (registered 2026-11-24, after Study B, before any Study C model)

Written after seeing Study B (so B results motivate it), but before any C1
model was fitted or tuned. Nothing below was chosen by looking at a C result.

### C1 — classical model suite

**Data, features, labels, evaluation set:** exactly B2's (split 2023-01-01,
`src/features.py` primary features incl. point-in-time EPSS, train labels KEV
as of T via `temporal_labels`, test CVEs already in KEV at their scoring date
excluded: 309 KEV of 226,463). C1 results are therefore directly comparable
with every B2 number. No class re-weighting (calibration matters for C5; class
weighting belongs to C4).

**Families (6):** logistic regression (L2), decision tree, random forest,
XGBoost, LightGBM, CatBoost. LR/DT/RF get median imputation + missing
indicators; the three GBM libraries use native missing handling.
(`libomp` was installed 2026-11-24, so the B2 restriction to scikit-learn GBM
no longer applies.)

**Tuning — new compared with B2, where nothing was tuned.** One time-ordered
validation fold, never touching test: fit on CVEs published < 2022-01-01
(labels KEV as of 2022-01-01: 309 positives), validate on CVEs published in
2022 (scoring dates and exclusions as in B2; labels KEV as of 2023-01-01:
39 positives, 26,372 CVEs). Random search, **20 configurations per family**,
sampled with seed 0 from the fixed spaces below, each fitted once (seed 0);
the configuration with the highest validation PR-AUC is selected. The selected
configuration is then refitted on all training data (< 2023-01-01) with 10
seeds and evaluated once on test. Default-hyperparameter results are reported
alongside, so the effect of tuning is visible.

*Stated threat:* 39 validation positives make selection noisy (B6 showed the
same for thresholds). The small budget (20) limits over-fitting to the fold;
no larger budget will be run after seeing results.

Search spaces (fixed now):

| family | space |
|---|---|
| LR | C log-uniform [1e-3, 10] |
| DT | max_depth 3–20; min_samples_leaf 10–500 (log); criterion {gini, entropy} |
| RF | 300 trees; max_depth {None, 10, 20, 30}; min_samples_leaf 1–50 (log); max_features {sqrt, 0.3, 0.5} |
| XGBoost | n_estimators 200–800; learning_rate log [0.01, 0.2]; max_depth 3–10; subsample [0.5, 1]; colsample_bytree [0.5, 1]; min_child_weight 1–20 (log); reg_lambda log [0.1, 10] |
| LightGBM | n_estimators 200–800; learning_rate log [0.01, 0.2]; num_leaves 15–127 (log); min_child_samples 10–200 (log); subsample [0.5, 1] (freq 1); colsample_bytree [0.5, 1]; reg_lambda log [0.1, 10] |
| CatBoost | iterations 200–800; learning_rate log [0.01, 0.2]; depth 4–8; l2_leaf_reg log [1, 10] |

No early stopping anywhere (a random validation carve-out of time-ordered data
is forbidden; tree count is a searched hyperparameter instead).

**H2 (as registered):** GBMs beat LR and single trees on PR-AUC. Operationalised
now: the GBM family with the best *validation* PR-AUC (chosen without seeing
test) is compared with LR and with DT by paired bootstrap over test CVEs
(seed-averaged scores, 500 resamples). H2 is supported if both PR-AUC
differences have 95% CIs above 0. All three GBM families are reported against
LR and DT as well, as secondary.

**H1b (new, confirmatory — the second bar after B2):** the best C1 model
(highest validation PR-AUC across all families) beats point-in-time EPSS on
PR-AUC *and* P@100, by the same paired bootstrap. The models receive EPSS as a
feature, so H1b asks whether anything adds value *on top of* EPSS. A failure is
reported as a headline negative result, exactly as H1 would have been.

**Family comparison (feeds C6):** per-month metrics on B4's monthly batches
(seed-averaged), Friedman across the 6 families with months as blocks, Nemenyi
post-hoc; critical-difference diagram in C6.

### Study B exploratory follow-ups (labelled exploratory, never replacing the primary B results)

**B6-R — threshold robustness.** The validated threshold was unstable (39
validation KEV). Exploratory alternative: the threshold minimising the *mean*
validation cost over 200 bootstrap resamples of the validation set (same
validation fold, same models, same ratios). Reported next to the primary
validated threshold and the Bayes reference; the primary B6 table is
unchanged.

**B5-M — monthly drift.** B5 had only 9 (N, test-year) cells. Exploratory
re-analysis of the same B5 models: per test *month* (CVEs grouped by
publication month), GBM PR-AUC minus CVSS v3 PR-AUC (tie-broken, 10 seeds);
months with < 3 positives dropped (count reported). Decay is summarised as
the slope of that margin on months since the end of the training year, per N,
with a bootstrap CI over months. The registered B5 result (ρ = −0.53,
p = 0.14) remains the H5 test.

**Deviation (2026-11-24, before B6-R ran — a property of the definition, not a
result):** as written, B6-R is identical to the primary B6 rule. Cost is
linear in the sample weights and a bootstrap resample has expected weight 1
per CVE, so the *mean* bootstrap cost of any threshold equals its cost on
the original validation set, and the argmin is the same threshold. B6-R is
therefore defined as the **median of the 200 per-resample cost-minimising
thresholds** (a bagged threshold). That keeps the stated intent, which is to
reduce dependence on the 39 validation positives. Everything else is
unchanged.

---

## Selection protocol v2 + C1-R (registered 2026-11-24, after C1, before any run below)

**Why.** C1 showed that the registered selection fold (validate on 2022, 39
KEV) cannot select models: LightGBM was best on validation and weakest of the
GBMs on test, and tuning made LR worse. **C1's registered verdict stands
(H2 and H1b not supported) and is reported as the primary C1 result.**
Everything below is a revision made *after* seeing C1's test results. C1-R
is therefore labelled post-hoc with respect to C1, while protocol v2 is
prospective and binding for C2–C6.

**What v2 changes, and why it is not tuned to C1's outcome.** The change
follows one mechanism, too few validation positives, and was chosen by
counting positives (a data property), not by looking at any model's score:

- *Validation window:* CVEs published 2021-05-01 → 2022-12-31 (2021-05-01 is
  the first EPSS archive), scored at their first snapshot like test, with
  already-known CVEs excluded like test.
- *Fold training set:* CVEs published < 2021-05-01, features as of
  2021-05-01.
- *Fold labels:* KEV as of 2023-01-01 (the split date T) for both fold
  training and fold validation. This is exactly what was knowable when the B2
  model was built at T, so nothing after T is used. The C1 fold instead used
  KEV as of each fold's own start, which left almost nothing to learn from.
- Effect: 652 fold-training positives (was 309) and **145 validation
  positives (was 39)**.
- Same 20 configurations per family as C1 (same sampling seeds), one fit
  each (seed 0), selection by validation PR-AUC. Only the fold changes.

Stated caveats: (1) as in the C1 fold, EPSS v1 files (2021 to early 2022)
have no percentile, so `epss_pit_pct` is missing for fold-training rows;
(2) validation labels for 2021 CVEs had a longer observation window than for
2022 CVEs.

**Selection-reliability diagnostic (new, never used for selection).** All
126 searched configurations (6 × (20 + default)) are fitted once on the full
training set (seed 0) and scored on test. For each fold (C1 fold, v2 fold)
we report the Spearman correlation between validation PR-AUC and test
PR-AUC, within each family and pooled. This measures whether a fold can
select models at all. It is the evidence for or against v2, and it is
reported whatever it shows.

**C1-R.** The v2-selected configuration per family is refitted with 10 seeds
on the full training set and tested once. H2 and H1b are re-tested exactly as
registered in the Study C addendum (best-validation GBM vs LR and DT;
best-validation model overall vs point-in-time EPSS; paired bootstrap).
Reported as "under protocol v2 (post-hoc for C1)", next to the C1 primary
result, never instead of it.

**Binding for C2–C6:** model and hyperparameter selection use the v2 fold.

---

## Study C addendum 2 — C2–C6 design (registered 2026-11-24, after C1/C1-R, before any C2–C6 model)

Written after C1 and C1-R and before any C2–C6 model was fitted. The only
things run beforehand were (a) caching the C1-R feature matrices
(`src/models/study_c_data.py`, byte-identical to C1-R's) and (b) a one-epoch
**speed** benchmark of the three deep models on the training matrix (no
validation or test score was computed). The benchmark (MLP ≈ 0.3 s/epoch,
TabNet ≈ 9 s, FT-Transformer 30–130 s on 5 threads) is the only reason the
deep-model search budgets below are smaller than C1's.

**Common to C2–C6.** Data, features, labels and the test set are C1-R's (B2
evaluation set: 226,463 CVEs, 309 KEV). Selection always uses the v2 fold
(162,231 / 652 train, 41,354 / 145 validation). 10 seeds (0–9) for every
final model. Thread count 5. Test is touched once per final model.
Monthly analyses use B4's 46 monthly batches (scoring date); per-month
metrics are computed per seed and then averaged over seeds.

### C2 — learning-to-rank (H3)

*Query groups.* Training rows all share one scoring date, so a training query
is a **publication month** (that month's new CVEs = one queue). Validation and
test queries are scoring-date months (B4 batches).

*Contenders (six, one function class).* All are gradient-boosted trees, so
only the **objective** varies:

| objective type | contender | library objective |
|---|---|---|
| pointwise | XGBoost-binary | `binary:logistic` |
| pointwise | LightGBM-binary | `binary` |
| pairwise (RankNet loss) | XGBoost-pairwise | `rank:pairwise`, pair method `mean`, 8 pairs/sample |
| listwise (LambdaMART) | XGBoost-LambdaMART | `rank:ndcg`, pair method `topk`, k = 100 |
| listwise (LambdaMART) | LightGBM-LambdaMART | `lambdarank`, truncation level 100 |
| listwise | LightGBM-XE-NDCG | `rank_xendcg` |

RankNet is implemented as its pairwise logistic loss on boosted trees, not as
a neural network: that keeps the model class fixed so H3 isolates the
objective. (Neural models are C3.)

*Search.* Each XGBoost contender re-uses **the exact 20 C1 XGBoost draws +
default**; each LightGBM contender the exact 20 C1 LightGBM draws + default.
One fit each (seed 0) on the v2 fold. **Selection metric for all six
(pointwise included): mean monthly NDCG@100 over the 20 validation months**
(H3's metric, so pointwise and ranking contenders are selected by the same
criterion; this may pick a different pointwise config than C1-R did).

*H3 (operationalised now).* "LambdaMART" = the better-on-validation of the
two LambdaMART contenders; "pointwise" = the better-on-validation of the two
pointwise contenders. Statistic: per-month test NDCG@100 (46 months, seed
averaged), difference LambdaMART − pointwise. **H3 is supported if the 95%
paired bootstrap CI over months (2,000 resamples) of the mean difference is
above 0.** Wilcoxon signed-rank is reported alongside. Secondary: global
test NDCG@100, PR-AUC and P@100 by the C1 paired bootstrap; Friedman/Nemenyi
across the six contenders on monthly NDCG@100 and MAP.

### C3 — deep tabular models (H4)

*Models.* MLP (PyTorch), TabNet (`pytorch-tabnet` 4.1.0), FT-Transformer
(own PyTorch implementation after Gorishniy et al. 2021: per-feature linear
tokenizer + [CLS], pre-norm Transformer blocks; GELU feed-forward instead of
ReGLU). Inputs: median imputation + missing indicators + standard scaling,
fitted on the training rows (74 columns). Unweighted binary cross-entropy,
AdamW (TabNet: its own Adam), **no early stopping** (epochs are searched, as
tree count was in C1), no class weighting.

*Search (budget fixed by the speed benchmark):* MLP 20 configs, TabNet 10,
FT-Transformer 8, sampled with seed 0, one fit each on the v2 fold, selected
by validation PR-AUC (as C1-R).

| model | space |
|---|---|
| MLP | layers 1–3; width {64, 128, 256}; dropout [0, 0.3]; lr log [1e-4, 3e-3]; weight decay log [1e-6, 1e-3]; epochs {5, 10, 20}; batch 1024 |
| TabNet | n_d = n_a {8, 16, 32}; n_steps 3–6; gamma [1.0, 2.0]; lambda_sparse log [1e-6, 1e-3]; lr log [5e-3, 3e-2]; epochs {5, 10, 20}; batch 4096, virtual batch 256 |
| FT-Transformer | d_token {32, 64}; blocks {1, 2}; 4 heads; attention dropout [0, 0.2]; FFN dropout [0, 0.2]; lr log [1e-4, 1e-3]; weight decay log [1e-6, 1e-4]; epochs {2, 4, 6}; batch 1024 |

*H4 (as registered: deep models do **not** beat GBMs), operationalised now.*
The best-validation deep model vs the C1-R best-validation GBM (XGBoost, its
cached 10-seed test scores), PR-AUC by the C1 paired bootstrap. **H4 is
supported if the 95% CI of PR-AUC(deep) − PR-AUC(GBM) is not entirely above
0.** Because that is an absence-of-superiority claim, we also report whether
the CI is entirely below 0 (the GBM is significantly better). All three deep
models vs XGBoost are reported as secondary; P@100 as secondary.

### C4 — feature ablation and class imbalance (exploratory, no hypothesis)

*L1 feature groups:* CVSS = {score, severity, version}; text = 64 SVD
components; EPSS-PIT = {score, percentile}. Seven sets: each alone, each pair,
all. Models: the C1-R-selected XGBoost and LR configurations, **not re-tuned
per subset** (stated limitation). Every set vs "all" by paired bootstrap.

*L1 imbalance (XGBoost, all features):* none; `scale_pos_weight` =
√(neg/pos); = neg/pos; random negative undersampling to 1:20 (new sample
per seed). LR with `class_weight="balanced"` vs unweighted. Reported:
PR-AUC, P@100, Brier, ECE, each vs "none" by paired bootstrap.

*"Context-only" needs asset context, which only L3 has.* L3 exploratory
ablation, **simulated, reported separately, never as ground truth**: target
`priority_label` ∈ {High, Critical} (5.6%); finding features = {source
layer, tool, base severity, EPSS score/percentile, CVSS, in_kev,
public_exploit}; context features = {criticality tier, internet-facing,
PCI/DORA/regulatory scope, environment, asset type, business unit,
provider, principal counts, blast radius, admin path, SLA breached,
recurrence, age}; finding-only vs context-only vs all. XGBoost library
defaults (no L3 tuning), 10 grouped-by-asset 80/20 splits (split seed =
model seed). Formula outputs (`real_component`, `context_component`,
`priority_score`, `priority_label_clean`) and SLA/due-date fields are
excluded. Secondary: the same against `priority_label_clean` (no label
noise). This measures how the documented formula distributes signal; it is
not evidence about a real estate.

### C5 — calibration (descriptive, every final model)

Models: C1-R (6), C2 (6), C3 (3), C4 imbalance variants (4). Raw Brier and
ECE (locked: 10 equal-width bins) for probabilistic models. Because almost
all mass sits in the first equal-width bin at a 0.14% base rate, an
**adaptive ECE (15 equal-mass bins)** is added and labelled as such.
Recalibration: Platt (logistic regression on logit(p), or on the raw score for
ranking objectives) and isotonic, **fitted on v2-fold validation predictions
of the same configuration trained on the v2 fold (seed 0)**, then applied to
every test seed. Reliability diagrams (equal-mass bins, log axes). Platt vs
raw Brier difference by paired bootstrap per model. Stated caveat: the
calibrator is learned on a model trained on less data than the test model.

### C6 — statistical comparison across Study C

All final models (C1-R 6, C2 6, C3 3) plus the B2 baselines CVSS v3 and
point-in-time EPSS. (1) Global test metrics, 10 seeds, mean ± std.
(2) Monthly MAP (primary — the monthly form of PR-AUC), P@10, NDCG@10,
NDCG@100, MRR over 46 months; Friedman + Nemenyi; **critical-difference
diagrams** (α = 0.05). (3) Wilcoxon of every model vs the best mean-rank
model and vs point-in-time EPSS, Holm-adjusted per metric. Stated caveat:
with 17 methods and 46 blocks Nemenyi is conservative; Wilcoxon-Holm is the
more powerful, reported alongside, never instead.

---

## Study D addendum — D1–D6 design (registered 2026-11-25, after Study C, before any Study D explanation or model)

Written after Study C was complete and before any Study D explanation was
computed or any D4 model was scored. Run beforehand, and only on **training
data** (no validation or test score computed): (a) a check that refitting the
TF-IDF→SVD text model on the training rows reproduces the cached `text_*`
columns exactly (max |diff| = 0.0), so each component can be labelled by its
top terms; (b) a fit-time benchmark of the D4 models on the v2-fold training
rows: EBM ≈ 430 s, RuleFit (50k rows) ≈ 70 s, GOSDT threshold-guess
binarisation (200 stumps of depth 2 → 58 binary features) ≈ 540 s. In the
benchmark GOSDT **with plain misclassification loss returned a single leaf
("not KEV")** at the 1:250 base rate; with `balance=True` depth 3 fitted in
13 s while depths 4–5 returned nothing within the benchmark. That is the only
reason the sparse-tree design below differs from a default GOSDT run.
`imodels` 3.0.4 and `gosdt` 1.0.4 were added to the environment (no other
package changed).

**Common to D1–D5.** Data, features, labels and test set are C1-R's (B2
evaluation set, 226,463 CVEs, 309 KEV). Models explained: **M-LR** = C1-R
logistic regression (selected config, deterministic) and **M-XGB** = C1-R
XGBoost (selected config; seed 0 for every primary explanation, seeds 0–9
for stability). Both are refitted on the full training set exactly as in
C1-R; their test scores must reproduce the cached C1-R predictions (checked,
run aborts otherwise). Attributions are in **log-odds** (LR: decision
function; XGB: margin). Feature groups for group-level summaries: CVSS (3),
text (64), EPSS-PIT (2). Each text component is reported with its 10
highest-|loading| TF-IDF terms.

*Explanation sets (drawn once, seed 0, before any explanation is computed).*
"Complete case" = CVSS score and point-in-time EPSS both present.
- **E-rand:** 1,000 test CVEs, uniform among complete-case test rows — the
  primary set for every agreement/stability statistic;
- **E-top:** per monthly batch, the 10 complete-case CVEs with the highest
  seed-mean C1-R XGBoost score (≤ 460) — what an analyst would actually read;
- **E-kev:** every complete-case KEV positive in test.
- **G-sample:** 10,000 random test rows (all, missing values included) for
  global SHAP summaries.
SHAP background: 1,000 random training rows (seed 0), shared by both models.

### D1 — global explainability (descriptive)

(1) **SHAP:** interventional TreeSHAP for M-XGB, exact linear SHAP for M-LR
(φⱼ = βⱼ(zⱼ − E_bg zⱼ) in the imputed, scaled space; missing-indicator
columns folded into their source feature), on G-sample. Mean |φ| per feature
and per group; beeswarm of the top 15. (2) **Permutation importance** on the
full test set, metric PR-AUC, 10 repeats (seeds 0–9), per group and per
feature (each group permuted jointly for group importance). (3) **ALE**
(first order, 20 quantile bins, own implementation) on a 20,000-row random
test sample for `epss_pit`, `epss_pit_pct`, `cvss_score` and the three text
components with the largest M-XGB mean |φ|, both models. (4) **Global
agreement:** Kendall's τ-b between the 69-feature rankings by mean |SHAP|,
by permutation importance, and across the two models.
(5) **L3 explanation-correctness check (SIMULATED, exploratory, reported
separately):** on L3 the label's generating formula is known, so explanations
can be checked against it. XGBoost, library defaults, `priority_label` ∈
{High, Critical}, grouped-by-asset 80/20 split (seed 0), C4's feature list;
TreeSHAP on the held-out split. Reported: the share of total mean |φ| that
falls on features the formula uses (source layer, base severity, EPSS
percentile, in_kev, public_exploit, criticality tier, internet-facing,
regulatory/PCI/DORA scope, SLA breached, recurrence) versus features it does
not use, and Kendall's τ between SHAP importance and the formula's own
importance (mean |wⱼ(xⱼ − E xⱼ)| on the score).

### D2 — local explainability (descriptive)

TreeSHAP (M-XGB) / linear SHAP (M-LR) and **LIME** (`lime` 0.2.0.1,
`LimeTabularExplainer`, continuous features not discretised,
`sample_around_instance=True`, 5,000 samples, all 69 features, default
kernel width, explaining P(KEV); LIME training statistics from complete-case
training rows; LIME seed 0) on E-rand ∪ E-top ∪ E-kev. LIME's weight vector
as returned by `explain_instance` is the LIME attribution. LIME local R²
reported. **Case studies** (fixed selection rule): from E-top under M-XGB,
the three highest-ranked KEV hits, the three highest-ranked non-KEV
findings, and from E-kev the three KEV positives ranked lowest within their
month — SHAP waterfall + LIME bar + top text terms, shown side by side.

### D3 — counterfactual explanations (descriptive)

*L3 (SIMULATED, primary for D3 because only L3 has actionable context):* the
D1(5) model; 100 held-out findings predicted High/Critical (p ≥ 0.5),
random seed 0; **DiCE** (`dice-ml` 0.12, method "random", 4 counterfactuals
per finding, desired class 0) varying only remediation levers an engineer
controls: `internet_facing`, `has_admin_path`, `admin_principal_count`,
`principal_count` (ranges = observed training ranges). Reported: share of
findings with ≥ 1 valid CF; validity under the model; **validity under the
true formula** (the CF row re-scored with the documented L3 weights; the
re-scorer must reproduce `priority_score` exactly on the original rows);
sparsity (features changed); diversity. Expected and stated in advance: the
formula uses `internet_facing` but not the IAM features, so a CF that relies
only on IAM levers and is "valid" under the model is a model artefact.
*L1 (descriptive):* a CVE's CVSS and description do not change, so the only
meaningful what-if is EPSS. For each E-rand CVE ranked below its month's
top-100 under M-XGB, the **minimum `epss_pit`** (with `epss_pit_pct` set by
that scoring date's empirical EPSS→percentile map) at which its score
reaches τ₁₀₀ — the median over months of the 100th-highest seed-0 score —
found by monotone 1-D search on a 200-point grid. This is a deterministic
search, not DiCE: DiCE varying score and percentile independently would
produce impossible EPSS pairs. Reported: distribution of required EPSS
uplift; share of CVEs that no EPSS value escalates.

### D4 — interpretable models (descriptive: "price of interpretability")

Models: **EBM** (`interpret` 0.7.8), **RuleFit** (`imodels` 3.0.4),
**sparse optimal tree** (GOSDT 1.0.4, `balance=True`, threshold-guess
binarisation with 200 depth-2 stumps; leaf score = training KEV rate of the
leaf, so the tree ranks). RuleFit and GOSDT get median imputation + missing
indicators fitted on training rows; EBM handles missing values natively.
*Search* on the v2 fold, selected by validation PR-AUC (as C1-R), one fit
per config with seed 0:
- EBM: `interactions` ∈ {0, 10} × `learning_rate` ∈ {0.015, 0.04} (4);
- RuleFit: `max_rules` ∈ {10, 30, 60} (3);
- GOSDT: `depth_budget` ∈ {3, 4} × `regularization` ∈ {0.001, 0.005}
  (4; time limit 900 s per fit). **Fallback, fixed now:** if no GOSDT config
  returns a tree with > 1 leaf, class-weighted CART with max depth ∈ {3, 4}
  replaces it and is labelled as such.
Final: selected config on the full training set, 10 seeds (GOSDT and its
binarisation are deterministic apart from the stump seed; the stump seed is
varied), test once. Reported: PR-AUC, P@100, NDCG@100, Brier, mean ± std;
paired bootstrap of PR-AUC vs C1-R LR, C1-R XGBoost and EPSS-PIT; model size
(terms / rules / leaves). EBM's global term importances join D1(4)'s
agreement table.

### D5 — stability and agreement (H6)

*H6 (as registered: SHAP and LIME disagree materially on per-finding
attributions), operationalised now.* For each E-rand CVE, Kendall's τ-b
between |TreeSHAP| and |LIME| over all 69 features (M-XGB, both seed 0).
Statistic: the **median τ over E-rand**, 95% CI by bootstrap over instances
(2,000 resamples). "Material disagreement" means τ < 0.5. **H6 is supported
if the CI upper bound is < 0.5, not supported if the CI lower bound is
≥ 0.5, inconclusive otherwise.**
*Secondary (reported, never in place of H6):* the same on E-top and E-kev
and for M-LR; top-5 feature agreement (|top-5 ∩ top-5| / 5) and top-5 sign
agreement; τ over the three group attributions.
*Noise ceilings, to tell systematic disagreement from sampling noise:*
(a) **LIME self-agreement:** LIME seeds 0–9 on the first 200 E-rand CVEs, τ
between seed 0 and each other seed; (b) **SHAP model-seed stability:** M-XGB
refitted with seeds 1–9, τ between its TreeSHAP and seed 0's on E-rand;
(c) SHAP–LIME τ vs LIME–LIME τ on the same 200 CVEs by Wilcoxon (is SHAP–LIME
disagreement larger than LIME's own noise?). Also reported: the global
ranking agreement from D1(4).

### D6 — human evaluation (protocol and materials; data collection outside this pipeline)

D6 needs CSO engineers as participants; no participant data can be produced
here, and none will be simulated or invented. Deliverables: a study protocol
(within-subject; six formats — F0 score and rank only (control), F1 SHAP
waterfall, F2 LIME bar chart, F3 counterfactual "what-if" text, F4 EBM term
contributions, F5 template-generated plain-language summary of the top three
SHAP factors; a 6×6 Latin square for format order; tasks: forward simulation
"which of two findings does the model rank higher", comprehension items,
trust (short trust-in-automation scale), agreement with the ranking, decision
time), a pre-specified analysis (Friedman + Nemenyi across formats on
per-participant means, Wilcoxon-Holm vs F0; target n ≥ 12, with the
detectable effect size stated), and the rendered stimulus set built only from
**public L1 CVEs** (no internal data). Ethics review (DACS) and CSO approval
are prerequisites, recorded in the protocol. D6 results are reported as "not
yet collected" until real sessions take place.

## Study C addendum 3 — C7 L3 robustness sweeps (registered 2026-12-07, before any C7 model)

**Why now:** the locked evaluation protocol says `misconfig_scale` "is swept
in C7", and the L3 formula's weights and `noise_level` were declared
sweepable. C7 was never run. C4's clean-vs-noisy L3 check was empty because
`noise_level` = 0. Studies A–D are otherwise complete. Nothing below has been
run, except a check that relabelling the stored L3 findings from their
components reproduces `priority_score` exactly (max |diff| 1e-16, labels
100% equal).

**Status: exploratory and descriptive, no hypothesis. L3 is SIMULATED.**
Results are reported separately from L1 and never as evidence about real
data. The question is how much the C4 L3 conclusions depend on choices made
when writing the label formula:

- all features recover the label (PR-AUC 0.998);
- neither finding-only nor context-only features suffice (about 0.39 each).

**Fixed design (all sweeps):**

- Data: the stored L3 findings (39,989) and assets, relabelled with
  `src/simulator/labeller.py` under each configuration. The estate itself is
  not regenerated.
- Target, model and splits as in C4 L3:
  - target: High or Critical;
  - XGBoost defaults, finding-only / context-only / all features;
  - 10 grouped-by-asset 80/20 splits, seeds 0–9.
- Metrics: PR-AUC (primary, as everywhere), P@100, ROC-AUC. Mean ± std over
  splits.
- **Threshold policy:**
  - "recalibrated": the thresholds are the score quantiles that reproduce the
    default class sizes (Low 54.11 / Medium 40.31 / High 5.22 / Critical
    0.36%), so the positive rate stays at 5.58%;
  - "fixed": the default thresholds 0.545 / 0.420 / 0.285, reported for
    class sizes only.

  The protocol requires one or the other, because thresholds and scales are
  coupled. Models are trained under "recalibrated" only.

**Descriptive, for every configuration:** class sizes under both threshold
policies; the shortcut, AMI(`source_layer`; label); and the share of L2
findings among High/Critical.

**C7a — cross-layer balance.** `misconfig_scale` ∈ {0.25, 0.40, 0.55
(default), 0.70, 0.85, 1.00}. 1.00 is the original, unscaled formula.

**C7b — label noise.** `noise_level` ∈ {0, 0.05, 0.10, 0.20, 0.30, 0.40},
default formula.

- Noise is as implemented: P(a label is bumped to an adjacent class), drawn
  with seed `[split seed, 7]`.
- Models are trained on noisy training labels and scored on **clean** test
  labels (primary: does the model recover the formula through noise?) and on
  **noisy** test labels (what a real evaluation would see).

**C7c — real vs context weighting.** `real_component_weight` ∈ {0.40, 0.50,
0.60 (default), 0.70, 0.80}, with the context weight = 1 − real. Default
`misconfig_scale`, thresholds recalibrated.

**Reading rules, fixed now:**

- **C4's L3 ablation conclusion "holds"** across a sweep if, in every
  configuration:
  - "all" exceeds both single-source sets by more than the larger split
    std;
  - neither single-source set reaches 0.9.
- **C7b:** report the noise level at which clean-label PR-AUC falls below
  0.9, if any. The gap between clean-label and noisy-label scores is
  reported as the measurement penalty of noisy labels.
- No configuration is chosen as "best". The default stays the documented
  formula.

Code `src/models/c7_l3_robustness.py`; outputs `outputs/c7_*`; MLflow runs
`C7_*` (tag layer=L3_simulated).
