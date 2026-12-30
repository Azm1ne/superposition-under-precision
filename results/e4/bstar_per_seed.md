# b* per seed, C2, 1-S = 0.05 (20 instances per cell)

b* = smallest INT-b with pentagon fraction >= 0.5 (D12/D18); length rule = column-norm spread <= 10% (R24). In brackets: the fraction at the predicted precision. Written by `diag_bstar_table.py`.

| scale, test | weights | predicted | seed 2 | seed 7 | seed 11 | seed 13 | seed 17 | seed 19 | b* = predicted | recorded | check |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Per-feature, angle | QAT | INT3 | INT3 (0.80) | INT3 (0.75) | INT4 (0.40) | INT3 (0.85) | INT3 (0.85) | INT3 (0.80) | 5/6 | 5/6 | match |
| Per-feature, angle | PTQ | INT3 | INT3 (0.85) | INT3 (0.75) | INT3 (1.00) | INT3 (0.95) | INT3 (0.90) | INT3 (1.00) | 6/6 | 6/6 | match |
| Per-tensor, angle | QAT | INT4 | INT4 (0.80) | INT4 (0.90) | INT4 (0.90) | INT4 (0.90) | INT4 (0.90) | INT4 (0.90) | 6/6 | 6/6 | match |
| Per-tensor, angle | PTQ | INT4 | INT4 (0.90) | INT4 (0.85) | INT4 (1.00) | INT4 (0.95) | INT3 (1.00) | INT4 (1.00) | 5/6 | 5/6 | match |
| Per-tensor + length | QAT | INT4 | INT5 (0.35) | INT5 (0.35) | INT4 (0.60) | INT4 (0.60) | INT5 (0.40) | INT5 (0.40) | 2/6 | 2/6 | match |
| Per-tensor + length | PTQ | INT4 | INT4 (0.80) | INT4 (0.60) | INT4 (0.70) | INT4 (0.85) | INT4 (0.80) | INT4 (0.85) | 6/6 | 6/6 | match |
