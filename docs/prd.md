# TrialMatch: product requirements

A research prototype. Not medical advice, not for real patients.

## Problem

Finding a trial for a patient means searching hundreds of thousands of records and then
reading long eligibility rules one at a time. A keyword search returns trials that use
the same words, including trials the patient cannot join.

## Intended user (an assumption)

A research coordinator screening a patient description for trials worth a closer look.
No users have been interviewed. This is the first thing to test.

## Job to be done

Given a short patient description, show a ranked shortlist, say what rules out each
trial, and list what still needs to be confirmed, with the trial's own words.

## Requirements

| Requirement | Status |
|---|---|
| Rank trials from the full collection | Built |
| Remove trials the patient cannot join by age or sex | Built |
| Judge each rule, with a quote that is really in the trial | Built |
| Never treat "unknown" as met | Built |
| Say what remains to be confirmed | Built, not tested with users |
| Send unclear rules to a person | Built as a list; no review screen |
| Keep spending under a cap and log each request | Built |
| Handle trials with several patient groups | **Not built** |
| Screen for reviewers | **Not built** |

## Out of scope

Real patient data, enrolment decisions, contacting sites, and use in care.

## Success measures

Measured values are in the [metric tree](metric_tree.md). Before a pilot with users, these
targets are proposed, and none is met or agreed:

- Lose fewer than 5% of expert-eligible trials to wrong exclusion (now 21%).
- Keep every quote traceable to the trial text (now 2,773 of 2,773).
- A coordinator screens a patient faster than by hand. Not measured.

## Risks

| Risk | What limits it today | Gap |
|---|---|---|
| A suitable trial is hidden | Excluded trials are still returned, ranked last | 21% wrongly excluded |
| A user trusts a verdict too much | Disclaimer, quotes, list of items to confirm | No user testing |
| Trial text contains instructions to the model | Code decides verdicts; quotes are checked | Not attack-tested |
| Patient data leaves the machine | Synthetic patients only | Eligibility checks send the note to an API |

## Next

1. Separate patient groups inside a trial.
2. Ask five coordinators how they screen today.
3. Build a review screen for the items to confirm.
4. Measure on patients not yet seen.
