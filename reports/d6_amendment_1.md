# D6 protocol — Amendment 1 (2026-11-26)

**Status: FINAL (2026-11-26).** Part A records the delivery decisions.
Part B records problems found in the first version of the stimuli and how
they were fixed. **No participant data existed when any of these changes
were made**, as the protocol requires.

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
| F0, F3 | top single SHAP feature (changed from "top SHAP group" under B2) |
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
| F0 | No explanation (renamed from "Score only" under B1) |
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

## Part B — Problems found in the first stimuli, and how they were fixed

The first card set (commit 37b2dcd) was checked against the form before any
participant took part. Four problems were found. All four are fixed by
`src/explainability/human_study.py`. The cards participants see are the PNG
files in `outputs/d6_cards/`.

### B1. The cards revealed the Q1 answer — fixed

Every card showed the model's output:

- the rank in the month on F0–F3;
- "Ranked #r of N" on F5;
- the EBM's rank on F4.

F3 also said "Already in the top-100". Q1, the primary outcome, then reduced
to reading the rank off the card. Forward simulation (Doshi-Velez & Kim
2017) requires the model's output to be hidden.

**Now:**

- No card shows the model's score or rank. Each card shows the CVE facts
  (ID, scoring month, CVSS and version, EPSS and its percentile) plus the
  explanation.
- F0 shows no explanation and is renamed **"No explanation"**.
- F3 states the model's EPSS threshold: "with everything else unchanged, the
  model puts it in this month's top 100 if its EPSS score is at least y", or
  "at any EPSS value". Conveying the model's decision boundary is what a
  counterfactual is for, so F3 can legitimately do well on Q1.
  - The threshold is the smallest EPSS from which the seed-0 model's score
    stays at or above the month's 100th score.
  - It was checked against the key: for all 24 CVEs the statement implies
    the correct Q1 answer, and the model's response to EPSS is monotone
    above the threshold in every case.

### B1a. The Q1 key now uses the model the cards explain

The first key used the rank from the **10-seed mean** XGBoost score. Every
card explains the **seed-0** model. The key is now the seed-0 model's own
top-100 decision; for F4, the EBM's.

No key changed: all 24 CVEs fall on the same side of 100 under both. The
seed-mean rank is kept in `d6_stimuli.csv` as `xgb_rank_seed_mean`. The
strata were drawn on it, as registered.

**Key balance:** 10 Yes / 14 No for XGBoost; 9 Yes / 15 No for the EBM.

### B2. Q2's answer was "CVSS" on almost every card — fixed

The SHAP explanations used the training-era background, where
`cvss_version` dominates (D2, DX).

**Now:**

- **F1, F5, and the keys for F0 and F3** use SHAP with the test-era
  background (1,000 random test rows, no labels; the same background as the
  DX analysis).
- **F4 (EBM)** term contributions are centred on the mean contribution over
  the same background rows, so they read "compared with an average recent
  CVE", like SHAP.
- **F2 (LIME)** is unchanged. LIME does not use a background in the same
  way, and its sampling distribution stays as registered (D2).
- **Group key replaced.** With the test-era background, the registered
  "top SHAP *group*" key for F0 and F3 became "Description text" on all 24
  CVEs. The text group sums 64 small attributions, against 3 for CVSS and 2
  for EPSS, so it wins by size, not importance. The key for F0 and F3 is now
  the group of the **top single SHAP feature**, the same as F1 and F5. The
  group key stays in the file (`T2_top_group_F0_F3`) for reference only.

**Resulting keys (options EPSS / CVSS / text):**

| Formats | CVSS | text | EPSS |
|---|---|---|---|
| F0, F1, F3, F5 | 12 | 7 | 5 |
| F2 | 17 | 0 | 7 |
| F4 | 16 | 3 | 5 |

**Added analysis, exploratory:** T2 accuracy is reported next to the
accuracy of always answering the most common option for that format.

### B3. Rank order inside blocks — fixed

Cards inside each block were in rank order, so a top-10 CVE came first in 6
of 8 cases. The order is now shuffled once inside each block (seed `[0, 6]`)
and is the same for every group. The `position` column of `d6_stimuli.csv`
is authoritative: position p is card `C<p>` and image `G<g>_<p>.png`. The
block of every position is unchanged.

### B4. Form layout

- **Training answers** go in a text item in the **next** section after each
  training card, never on the same page. The text is in
  `outputs/d6_training_answers.md`.
- **Block questionnaires** (B1–B6) start a **new section** after the fourth
  card of each block.

The blueprint notes now say both.

### B5. Training cards

T01–T06 are six public test CVEs outside the 24 study CVEs, showing
formats F0–F5 in that order.

- **T01** (check, key Yes): CVE-2016-15057. It is ranked 2nd in its month,
  with CVSS 9.9 and EPSS in the 97th percentile.
- **T02** (check, key No): CVE-2026-29055. It is ranked 5,435th, with CVSS
  5.3 and EPSS 0.0004.

Both are answerable from the CVE facts alone, as a training check should be.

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
