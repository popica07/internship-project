# D6 protocol — Amendment 1 (2026-11-26)

**Status: DRAFT.** Part A is settled. Part B lists problems in the
materials that must be decided before the first participant. When they are
decided, this document is updated, its status becomes FINAL, and it is
committed. **No participant data exists at the time of writing.** Every
change here is made before any data collection, as the protocol requires.

Amends `reports/d6_human_study_protocol.md` (design registered in the
Study D addendum, commit c0a3ee1). The form itself is specified in
`reports/d6_form_blueprint.csv`, and responses are parsed and scored by
`src/explainability/d6_responses.py`.

---

## Part A — Settled

### A1. Delivery by Google Forms, and decision time not measured

Responses are collected with six Google Forms, one per Latin-square group.
Forms records only a submission timestamp, so the secondary outcome
**decision time (protocol §6, step 3) is not measured.** It is dropped from
§7. No other outcome depends on it.

### A2. Q2 ("Which factor contributed most to this CVE's score?") has four fixed options

The same four options appear on every card:

1. EPSS (exploit prediction score)
2. CVSS (score, severity or version)
3. Description text (keywords)
4. Can't tell from this card

**Scoring.** The answer key from protocol §6 (T2) is mapped onto these
options by feature group:

- `epss_*` → option 1;
- `cvss_*` (score, severity, version) → option 2;
- `text_*` → option 3.

The key column depends on the format:

| Format | Key |
|---|---|
| F0, F3 | top SHAP group |
| F1, F5 | top SHAP feature |
| F2 | top LIME feature |
| F4 | top EBM term |

"Can't tell from this card" is always scored incorrect.

### A3. Block questionnaire: six trust items plus one understanding item

The six trust items are adapted from Jian, Bisantz and Drury (2000), with
"the system" replaced by "the model". They are answered on a 1–7 scale
after each block of four cards:

1. I am confident in the model.
2. The model is reliable.
3. The model is dependable.
4. I can trust the model.
5. The model has integrity.
6. I am wary of the model. *(reverse-scored as 8 − x)*

The block trust score is the mean of items 1–6 after reversing item 6.

The understanding item (protocol §6, step 4) is a separate 1–7 item and is
not part of the trust score: *"This explanation format helped me understand
why the model ranked the CVE as it did."*

### A4. Card questions are optional

Q1–Q4 on the study cards are not required in the form. This keeps the
registered exclusion "fewer than 18 of 24 trials" meaningful.

**Definition.** A trial counts as completed when its **Q1 (the primary
outcome) is answered.** Per-format means use the answered trials only.

Consent, background, block and debrief items remain required.

### A5. Participant-facing format names

These names are used for the debrief ranking grid and for the card
headings:

| Code | Name |
|---|---|
| F0 | Score only |
| F1 | SHAP chart |
| F2 | LIME chart |
| F3 | What-if (counterfactual) |
| F4 | EBM chart |
| F5 | Plain-language summary |

Cards will show only these names: no F-codes, and no word "control".

### A6. Training checks

There are six training cards. T01–T06 show formats F0–F5 in that order and
are unscored. The protocol's exclusion "fails both training-check
questions" refers to:

- **T01 Q1**, on a training CVE ranked in its month's top 3, so the key is
  **Yes**;
- **T02 Q1**, on a training CVE ranked below 5,000, so the key is **No**.

Training CVEs are not among the 24 study CVEs.

### A7. Consent

- Answering "No" to the first consent item ends the form.
- Answering "No" to the second consent item excludes the response from
  analysis.

### A8. Two background items added

Both are descriptive only and enter no test:

- familiarity with EPSS (1–5);
- familiarity with SHAP or LIME (1–5).

---

## Part B — Problems found in the materials, to decide before the first participant

These were found while checking the form against the materials. They are
problems in the stimulus cards generated for D6, not in the form blueprint.

### B1. Every card reveals the answer to Q1, the primary outcome — must fix

All 144 cards show the model's output:

- the rank in the month on F0–F3;
- "Ranked #r of N" on F5;
- the EBM's rank on F4.

F3 also states "Already in the top-100" or "Would enter the top-100 if…".
Q1 then reduces to reading "rank ≤ 100" off the card, so every format would
reach ceiling and T1 could not separate the formats. Forward simulation
(Doshi-Velez & Kim 2017) requires the model's output to be **hidden**.

**Proposed fix:**

- Cards show the CVE facts (CVSS, EPSS, month) and the explanation, but not
  the model's score or rank.
- F0 becomes "No explanation" (CVE facts only), which is still the control.
- F5's sentence drops "Ranked #r of N".
- F4 drops the EBM rank.
- F3 keeps its what-if statement, stated as an EPSS threshold, e.g. "a CVE
  like this enters the top-100 at EPSS ≥ y". Conveying the model's decision
  boundary is what a counterfactual is for, so F3 doing well on Q1 is a
  legitimate result, not a leak.
- Q4 ("trust the model's ranking") is then asked about the model's
  *assessment*, and Q3 stays as it is.

### B2. Q2's answer is "CVSS" for almost every card

Mapped onto the four options, the key is CVSS for:

| Format | Cards keyed CVSS |
|---|---|
| F1 and F5 (top SHAP feature) | 23 of 24 |
| F2 (LIME) | 17 of 24 |
| F4 (EBM) | 24 of 24 |
| F0 and F3 (SHAP group) | 22 of 24 |

A participant who always answers "CVSS" would score about 90% on most
formats. The cause is the training-background artefact found in Study D:
`cvss_version` dominates the explanations.

**Options:**

- **(a)** Keep the registered explanations. Report T2 next to the "always
  CVSS" baseline accuracy for each format, labelled exploratory.
- **(b)** Regenerate F1, F3 and F5 with the test-era SHAP background. Study
  D found this to be the right background for deployment, and with it
  `cvss_version` falls from 51% to 15% of attribution mass. Then recompute
  the key.

**Recommendation: (b).** Showing engineers explanations whose top factor is
mostly the CVSS *version* would test an artefact. The change is
pre-specified here, before any data, and is reported as an amendment.

### B3. The first card of each block is usually a top-10 CVE

Within each block, the cards are ordered by model rank:

- 6 of 8 top-10 CVEs sit in position 1 of their block;
- the other 2 sit in position 2.

A participant could learn "first card means Yes".

**Proposed fix:** shuffle the order within each block once (seed 0), keep it
the same for all groups, and record it in `outputs/d6_stimuli.csv`. The
parser takes the order from that file.

### B4. Form layout: two points from the blueprint notes

- **Training answers.** If the correct answers sit in a text block in the
  same section as the training card, they are visible before answering. That
  makes the training checks (A6) meaningless. Put the answers in the
  **next** section.
- **Block questionnaire.** The B1–B6 items share a section with the fourth
  card of each block. Put them in their own section after the card, so the
  card is answered before the format is rated.

---

## Settings that keep responses parseable

The parser fails on purpose, with a message, rather than mis-scoring. It
matches every column by its exact question title (normalising curly quotes,
dashes and spacing).

- **Collect email addresses: Do not collect.** Leave sign-in off and quiz
  mode off. An email, name or "Score" column is rejected.
- **Question titles and option text must stay exactly as in the blueprint.**
  This includes the `C01 Q1.` prefixes, the order of the Q2 options' wording
  (not their display order), and the ranking-grid row names from A5. Don't
  edit a question after the first response.
- **Shuffle question order: off.** Shuffling option order within a question
  is fine.
- **Linear scales stay numeric**, 1–5 or 1–7. Labels at the ends are fine.
- **Each form exports one file**, named `group_<n>.csv` (n = 1…6), saved in
  `data/raw/d6/`. The fake sample lives in `tests/fixtures/d6/` and is
  refused by the real analysis.
