# Failure analysis, 2022 test

The system was frozen (tag `frozen-for-2022`) before these patients were opened.
The reported scores are from that frozen version. Two fixes were made afterwards
(sections 2 and 4); neither has been measured on held-out data. Causes were judged
by reading the cases; no clinician has checked them.

## 1. Expert-eligible trials that were excluded (17 of 82)

| Cause | Count | Trials |
|---|---|---|
| A rule for another group of the trial was applied to this patient | 9 | NCT00001754, NCT02255747, NCT04773184, NCT01270204, NCT01484678, NCT01451281, NCT04287582, NCT00468832, NCT01823783 |
| The same, together with a second problem | 2 | NCT00007150 (also a likely typo in the trial's genotype list), NCT00690911 |
| The exclusion looks right from the note and the failing rule | 6 | NCT02973230, NCT01541813, NCT04648527, NCT03944928, NCT02194127, NCT03143088 |

**Main finding: 11 of the 17 involve trials with more than one group or route in.**
Examples: a Duchenne muscular dystrophy study also enrols healthy controls, who
must be "free of DMD". A patient with DMD was excluded by the control group's rule.
A sarcoidosis study accepts a biopsy with granulomas or without them, and both
routes were required at once.

The design causes this: every rule is treated as mandatory and one failure excludes.
A fix would have the model mark which group or route each rule belongs to, and
exclude only when the patient fails every group.

The last row means the expert grade and the trial text disagree as far as I can
see, for example asbestosis against a trial for idiopathic pulmonary fibrosis. For
those six, only the failing rules were read, not always the whole trial.

## 2. Verdicts stay "uncertain"

64 of 82 expert-eligible trials were "uncertain", and one was "eligible". All 64
had at least one rule the note could not answer. The median trial had 14.5 rules,
11 of them unanswered (756 of 1,008 rules in total).

Rough keyword grouping of the unanswered rules: history, drugs and other 516, laboratory
or test values 128, consent and willingness 63, allergy 26, pregnancy or
contraception 12, investigator judgement 11.

A short patient note cannot answer most rules, so "eligible" is close to
unreachable. A more useful output would be "no known barrier" plus the list of
things to confirm.

Fixed after the test: the service now shows that summary and list. The verdict
itself is unchanged.

## 3. Search

Across 50 patients: 11 had nDCG@10 above 0.8, 6 were below 0.2, and 8 did worse
than keyword search.

Four of the 6 weakest notes describe findings without naming the condition
(patients 43, 28, 19, 40: a rash on biopsy, two bleeding disorders, a sting
reaction). Trials are written around condition names, so the words do not meet. A
step that proposes likely conditions before searching is the obvious thing to try.

## 4. Sex read from the wrong person

Patient 45 is a male infant, but was read as female because the note mentions his
"39-year-old woman" mother. Male-only trials were therefore filtered out. I have
not measured how much this changed that patient's score.

Fixed after the test: only the opening sentence, then pronouns, decide sex. Of the
125 patient notes from both years, this changes one reading, patient 45 of 2022.

## 5. Smaller items

- Two checks for patient 18 hit the 8,000 token limit and were dropped.
- On 30 hand-labelled 2021 rules, agreement moved between 20 and 25 as the prompt
  changed, so single-rule answers are not stable.

## What to try next, in order

1. Groups and routes in eligibility rules (section 1).
2. Suggest conditions before searching (section 3).

Each needs a new held-out set to measure honestly: 2022 has now been seen.
