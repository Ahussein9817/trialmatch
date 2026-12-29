# Case study: matching patients to clinical trials

## The question

Can a system rank 375,580 trials for a patient and explain, rule by rule, whether the
patient could join, without guessing?

## Approach

Each step had to earn its place against a measured baseline, using public TREC data with
synthetic patients and expert grades. 2021 patients were for building. 2022 patients
stayed unopened until the system was frozen.

## Decisions

| Decision | Why |
|---|---|
| Fuse keyword and meaning search | Better than either on 2021 (nDCG@10 0.463 against 0.363 and 0.386) |
| Leave exclusion text out of keyword search | A trial that excludes a condition should not match on its name |
| Drop reranking | Both rerankers tried scored below the fused ranking |
| Code decides verdicts, the model only reads rules | Verdict logic can be tested without a model |
| Separate "is it true" from "is it a requirement" | A requirement listed under Exclusion was being counted against the patient |
| Cheap model first, stronger model on fragile results | Lower cost; in the 2022 run the cheap model settled 137 of 198 checks |
| Freeze despite a falling hand-label score | Further tuning on 30 rules would have fitted noise |

## Result

On 50 unseen patients, nDCG@10 was 0.543 against 0.325 for keyword search (gain +0.218,
95% interval +0.154 to +0.284).

Eligibility was weaker. On 198 checks it removed many unsuitable trials but also lost 17
of 82 expert-eligible ones, and it called only one trial eligible.

## What went wrong, and what it taught

- **Trials have groups.** A patient with Duchenne muscular dystrophy was excluded by the
  healthy control group's rule. Treating every rule as mandatory was the wrong model of
  a trial.
- **Short notes cannot confirm eligibility.** "No known barrier, items to confirm" is a
  more honest output than a verdict.
- **A score on 30 labels is noisy.** It moved between 20 and 25 with prompt wording.
- **A relative's sex was read as the patient's.** The check for age and sex was tuned on
  one year's wording and failed on a note from the next.

Details are in the [failure analysis](failure_analysis.md).

## Limits

No clinician reviewed the output, no users were interviewed, expert grades are
incomplete, and the fixes made after the test are not yet measured.

## Next

Handle patient groups, then measure on patients that have not been seen.
