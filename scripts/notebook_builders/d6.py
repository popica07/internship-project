from common import *

write("notebooks/D6_human_study.ipynb", [
md("""# D6 — Human evaluation of explanation formats (materials only)

> **STATUS: NO PARTICIPANT DATA EXISTS.** This notebook shows the *materials* for the pre-registered human study. Nothing here simulates, imputes or invents participant responses. The analysis section stays empty until real sessions with CSO engineers have taken place, under the prerequisites in `reports/d6_human_study_protocol.md` §2: ethics approval, supervisor approval and informed consent.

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
md("""## (6) Analysis — NOT RUN (no data)

Fixed in advance in protocol §7 and amendment 1. Per participant × format, scores are averaged over that format's four trials, using answered trials only.
- **Primary outcome:** Q1 forward-simulation accuracy.
- **Across the six formats:** Friedman test, then Nemenyi.
- **Each format vs F0:** Wilcoxon signed-rank, Holm-adjusted over the five comparisons.
- **Effect sizes:** matched-pairs rank-biserial r, with 95% CI.
- **Secondary, labelled exploratory:**
  - Q2 accuracy, next to the always-the-most-common-option baseline;
  - trust and understanding ratings;
  - appropriate reliance (Q3 against the KEV outcome);
  - trust calibration.

  Same tests, not Holm-adjusted across measures.
- **Exclusions:** a participant who declines either consent item, fails both training checks (T01 Q1, T02 Q1), or completes fewer than 18 of 24 cards.
- **Negative result** (protocol §8): no format beats F0 on Q1 or Q2. That would be a finding for SQ2, not a failure of the study.

Responses are parsed with `src.explainability.d6_responses.load(...)`. The pipeline is tested only on the FAKE sample in `tests/fixtures/d6/`."""),
])
