# Metric tree

Values are from the 2022 test of the frozen version unless noted.

```
Goal: suitable trials reach the reviewer, with little wasted reading
│
├── Find them (search, 50 patients)
│   ├── Recall@100            0.306
│   └── Eligible trials removed by age/sex filter   2.0%
│
├── Rank them well
│   ├── nDCG@10               0.543   (keyword search: 0.325)
│   ├── Precision@10          0.422
│   └── MRR                   0.711
│
├── Judge them safely (198 checks, 20 patients)
│   ├── Eligible trials wrongly excluded            17 of 82 (21%)
│   ├── Eligible trials called eligible             1 of 82
│   ├── Expert-excluded trials called eligible      0 of 43
│   └── Quotes found in the trial text              2,773 of 2,773
│
└── Stay affordable and usable
    ├── API cost per patient (top 10 trials)        about $0.07
    ├── Checks settled by the cheap model alone     137 of 198
    ├── Rules queued for human review               47
    ├── Search time, warm (2021, 2 requests)        about 0.1 s
    └── Time to screen with eligibility             not measured
```

## The one number to move next

**Eligible trials wrongly excluded.** A missed trial is worse than one extra trial to
read. 11 of the 17 involve trials with several patient groups, so that is the first fix.

## Guardrails

These must not get worse while that number improves:

- Expert-excluded trials called eligible (0).
- Quotes not found (0).
- Cost per patient.
