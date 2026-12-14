# BillSum blinded summary review

30 final-test bills (sample seed 2026), summaries from training seed 42, rated separately by two reviewers who did not know the method.

| Reviewer | Method | Unsupported claim (%) | Missing key point (%) | Readability (1-5) |
|---|---|---:|---:|---:|
| kunj | full_ft | 70.0 | 86.7 | 3.8 |
| kunj | lora | 53.3 | 83.3 | 3.53 |
| kunj | dora | 56.7 | 83.3 | 3.57 |
| kunj | qlora | 60.0 | 90.0 | 3.7 |
| jainish | full_ft | 63.3 | 50.0 | 3.33 |
| jainish | lora | 56.7 | 46.7 | 3.2 |
| jainish | dora | 56.7 | 53.3 | 3.23 |
| jainish | qlora | 60.0 | 53.3 | 3.3 |

## Agreement between reviewers

- Unsupported claim: 82.5% agree, Cohen's kappa 0.637
- Missing key point: 51.7% agree, Cohen's kappa 0.022
- Readability: 65.0% exact, 88.3% within one point, mean absolute difference 0.48

121 item-level disagreements are listed in disagreements.csv. We report them as they are instead of settling them.
