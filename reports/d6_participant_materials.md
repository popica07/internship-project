# D6 — Participant materials

These texts go into the form (protocol §6, amendment 1). The information
sheet is shown before consent item 1, and the briefing is section 3 of the
form.

**Before use:** replace the contact placeholders, and check the wording with
the DACS ethics committee and your Deutsche Bank supervisor.

---

## Information sheet (show before the consent questions)

**Study: How well do different explanations help security engineers
understand a vulnerability-ranking model?**

This study is part of a Master's thesis in Artificial Intelligence at
Maastricht University. It is carried out during an internship at the
Deutsche Bank Chief Security Office.

**What you will do.** You will see 24 short cards, each describing a public
vulnerability (CVE) and how a machine-learning model assessed it. Some cards
include an explanation of the model's assessment, in one of several
formats. For each card you answer four short questions. After every four
cards you rate the explanation format you just saw. It takes about 45
minutes.

**What this is not.** This is not a test of you or of your work. Nothing is
reported to your manager or used to assess your performance. We are testing
the explanations, not the people reading them.

**Data.** We do not record your name or email address. We ask only for your
role and your years of experience, both in broad bands. Your answers are
stored without anything that identifies you, are used only for this
research, and are reported only as group results. Every vulnerability shown
is public; no Deutsche Bank data appears in the study.

**Voluntary.** Taking part is voluntary. You can stop at any time without
giving a reason, simply by closing the form. Because responses are
anonymous, an answer cannot be withdrawn after it has been submitted.

**Contact.** [student name and university email] · supervisor: [academic
supervisor name and email] · ethics: [DACS ethics committee contact]

---

## Briefing (section 3 of the form)

**Background.** Every month, thousands of new vulnerabilities (CVEs) are
published. Few are ever exploited. The model in this study ranks each
month's new CVEs by how likely they are to be exploited, and flags the top
100 for attention. Each card gives you three pieces of public information
about one CVE:

- **CVSS:** the standard severity score, from 0 to 10, plus the CVSS
  version used.
- **EPSS:** a public estimate of how likely the CVE is to be exploited soon
  (0 to 1). The percentile shows how it compares with other CVEs.
- **The scoring month:** when the model assessed the CVE.

**What the model does.** It combines CVSS, EPSS and keywords from the CVE's
description into a score, and puts the 100 highest-scoring CVEs of each
month in its top 100. It is useful but far from perfect. Most CVEs it ranks
highly are never exploited. Trusting it *less* is sometimes the right
answer.

**The cards.** You will never see the model's score or rank. Instead, most
cards show an explanation of what drove the model's assessment, in one of
these formats:

- **SHAP chart:** bars showing how much each factor raised or lowered the
  score, compared with an average recent CVE.
- **LIME chart:** bars showing how the score responds to each factor around
  this CVE.
- **What-if:** the EPSS value at which the model would put this CVE in its
  top 100.
- **EBM chart:** the same kind of bars as SHAP, but for a different,
  fully transparent model (the EBM). On these cards, "the model" means the
  EBM.
- **Plain-language summary:** the three most important factors, in a
  sentence.
- **No explanation:** only the CVE facts.

"Description keywords" are groups of words that often appear together in
CVE descriptions. They are one of the model's inputs.

**For each card, you will answer:**

1. Will the model place this CVE in this month's top 100? Answer what you
   think *the model* does, not what you think it should do.
2. Which factor contributed most to the model's score?
3. Would *you* escalate this CVE for patching this month?
4. How much do you trust the model's ranking of this CVE?

There are no trick questions. If a card does not let you tell, say so or
make your best guess. Some questions are optional, but please answer every
card if you can.

You start with six practice cards, one per format. After each practice
card you will see the correct answers.
