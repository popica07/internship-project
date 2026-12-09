from common import *

write("notebooks/D6_human_study.ipynb", [
md("""# D6 — Human evaluation of explanation formats

> **STATUS: RUN with 12 CSO engineers (December 2026)**, under the prerequisites in `reports/d6_human_study_protocol.md` §2: ethics approval, supervisor approval and informed consent. Nothing here simulates, imputes or invents responses; section (6) reads the saved results of the real sessions.

**Design:** the protocol (`reports/d6_human_study_protocol.md`, registered in the Study D addendum c0a3ee1) as changed by **amendment 1** (`reports/d6_amendment_1.md`, FINAL, made before any participant).
- **Within-subject**, six explanation formats:
  - F0: no explanation (control);
  - F1: SHAP chart;
  - F2: LIME chart;
  - F3: what-if (the EPSS threshold for the model's top 100);
  - F4: EBM chart;
  - F5: plain-language summary of the top-3 SHAP factors.
- **Cards never show the model's score or rank**, so Q1 is a genuine forward-simulation task.
- 24 public CVEs in 3 rank strata × 8, split into 6 blocks of 4. A 6×6 Williams Latin square assigns formats to blocks per participant group.
- **Measures per card:** Q1 top-100 prediction (primary), Q2 main factor, Q3 escalation, Q4 trust (1–7). After each block: six trust items and one understanding item. Decision time is not measured (Google Forms).
- **Delivery:** six Google Forms built from `reports/d6_form_blueprint.csv`. Exports are parsed by `src/explainability/d6_responses.py`.
- **Planned n = 12.** The minimum detectable paired effect is d_z 0.91 at α 0.05 and 1.19 at α 0.01 (power 0.8).
- **No internal data:** every stimulus is a public CVE (NVD + EPSS + CISA KEV).

Run: `python -m src.explainability.human_study` (needs D2 attributions and the D4 EBM)."""),
SETUP,
md("## (1) Williams Latin square: format per participant group × CVE block"),
code('pd.read_csv("outputs/d6_latin_square.csv", index_col=0)'),
md("## (2) Stimuli in card order, with the answer key (never shown to participants)"),
code("""s = pd.read_csv("outputs/d6_stimuli.csv")
print(pd.crosstab(s.block, s.stratum))
s[["position", "block", "stratum", "cve_id", "month", "kev", "xgb_rank", "T1_in_top100_xgb", "ebm_rank",
   "T1_in_top100_ebm", "T2_top_factor_F1_F5", "T2_top_factor_F2", "T2_top_factor_F4", "F3_epss_needed"]]"""),
md("## (3) Checks on the key (amendment 1, B1–B3)"),
code("""grp = lambda v: "EPSS" if v.startswith("epss") else "CVSS" if v.startswith("cvss") else "text"
print("Q1 key, seed-0 XGBoost:", s.T1_in_top100_xgb.value_counts().to_dict(), "| EBM:", s.T1_in_top100_ebm.value_counts().to_dict())
for col in ["T2_top_factor_F1_F5", "T2_top_factor_F2", "T2_top_factor_F4"]:
    print(f"Q2 key {col}:", s[col].map(lambda v: grp(str(v))).value_counts().to_dict())
print("What-if statement implies the correct Q1 answer:", int((s.F3_implies_top100 == s.T1_in_top100_xgb).sum()), "of 24")
print("Within-block position of the top-10 CVEs:", ((s.position - 1) % 4)[s.stratum == "top-10"].value_counts().sort_index().to_dict())"""),
md("""- The Q1 key is balanced enough to be informative: 10 Yes / 14 No.
- No card reveals it: scores and ranks are hidden.
- The what-if card states the model's EPSS threshold, which implies the right answer for every CVE. Conveying the decision boundary is what a counterfactual is for.
- The Q2 key is no longer almost always "CVSS", because explanations use a test-era background (DX).
- Top-10 CVEs no longer sit first in their block."""),
md("## (4) One CVE in all six formats (position C01 as shown to groups 1–6)"),
code("""from IPython.display import Image, display
sq = pd.read_csv("outputs/d6_latin_square.csv", index_col=0)
for g in range(1, 7):
    print(f"group {g}: {sq.loc[f'group_{g}', 'block_1']}")
    display(Image(f"outputs/d6_cards/G{g}_01.png", width=640))"""),
md("## (5) Training cards and their answers"),
code("""t = pd.read_csv("outputs/d6_training_key.csv")
print(t[["training_id", "training_format", "cve_id", "xgb_rank", "T1_in_top100_xgb", "T1_in_top100_ebm"]].to_string(index=False))
print(open("outputs/d6_training_answers.md").read()[:1200])"""),
md("""## (6) Analysis — 12 CSO engineers (run 2026-12-09)

Registered analysis (protocol §7, amendment 1). Run: `python -m src.explainability.d6_analysis data/raw/d6/group_*.csv`. Raw responses stay in `data/raw/d6/` (gitignored).

- **Who:** 14 responses, of which 2 were excluded by the registered training-check rule. Both were in group 2 and were replaced by 2 new participants, recorded before any outcome was computed (CLAUDE.md, D6 deviation). That leaves 12 analysed, 2 per Latin-square group, every one with 24/24 cards answered."""),
code('pd.read_csv("outputs/d6_participants.csv", index_col=0)[["source", "ROLE", "EXP", "cards_completed", "training_checks_failed", "excluded"]]'),
md("### Per-format means (participant level)"),
code('pd.read_csv("outputs/d6_summary.csv", index_col=0).round(3)'),
md("### Tests: Friedman across formats; Wilcoxon vs No explanation, Holm over 5; rank-biserial r with bootstrap 95% CI"),
code("""t = pd.read_csv("outputs/d6_tests.csv")
t[["measure", "role", "friedman_p", "format", "mean_format", "mean_control", "rank_biserial", "r_ci_low", "r_ci_high", "p", "p_holm"]].round(4)"""),
md("### Q1 baselines, Q2 baseline, reliance and trust calibration (exploratory)"),
code("""s = pd.read_csv("outputs/d6_stimuli.csv")
print("Q1 accuracy of always answering No: XGBoost key", round(1 - s.T1_in_top100_xgb.mean(), 3), "| EBM key", round(1 - s.T1_in_top100_ebm.mean(), 3))
display(pd.read_csv("outputs/d6_q2_baseline.csv", index_col=0).round(3))
display(pd.read_csv("outputs/d6_reliance.csv", index_col=0).round(3))
display(pd.read_csv("outputs/d6_trust_calibration_format.csv", index_col=0).round(3))"""),
md("### Sensitivity: the two training-check exclusions put back (n = 14)"),
code("""v = pd.read_csv("outputs/d6_sensitivity_tests.csv")
v.pivot_table(index="measure", columns="format", values="p_holm").join(v.groupby("measure").friedman_p.first()).round(4)"""),
md("""**Reading.**
- **Primary (Q1): no explanation format helped engineers predict the model's decision.**
  - Accuracy was 0.48–0.60 for every format, and Friedman p = 0.84.
  - No format beats "No explanation" (every Holm p = 1.0).
  - Every format sits at or below the 0.58 an engineer would score by always answering "No". Engineers answered "Yes" on 66% of cards, against 42% in the key, so they systematically over-predicted that the model flags a CVE.
  - At n = 12 this is reported as **underpowered** (detectable d_z ≈ 0.91 at α = 0.05), not as "no difference". It is the negative result defined in protocol §8, which counts as a finding for SQ2.
- **The what-if card states the answer and still scored 0.60.** Its threshold sentence implies the correct Q1 answer on all 24 CVEs, so the information was on the card. Engineers did not use it, or did not read it as intended.
- **Q2 (top factor):** formats differ (Friedman p = 0.002), but none beats "No explanation" after Holm. Accuracy is at or below always answering "CVSS" for every format. F0 and F3 cards do not show the SHAP factor, so Q2 there is a guess by design.
- **Exploratory: explanations raise trust and are preferred, but do not improve understanding.**
  - *Trust:* Q4 trust is higher with the EBM chart (Holm p = 0.016) and the LIME chart (0.033). Block trust is higher with the SHAP chart (0.038).
  - *Preference:* every explanation format is preferred over none (Holm p 0.002–0.04).
  - *Understanding:* the "helped me understand" rating does not differ (Friedman p = 0.48).
  - *Calibration:* trust is uncorrelated with whether the model was right, for every format (|ρ| ≤ 0.19).
- **Sensitivity:** the primary null holds with the excluded pair put back. The trust and preference effects partly lose significance, so treat them as fragile.
- **Sample caveat:** 9 of 12 analysed engineers reported less than 2 years of triage experience, and most chose role "Other". One engineer (G3-P01) gave the same Q1 answer on all 24 cards. This was not an exclusion criterion, so they stay in."""),
])
