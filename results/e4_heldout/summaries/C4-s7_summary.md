# E4 summary: C4-s7 (D12 rules)

Provenance: commit ae54b5b70702c0d503361e15a88c64ef82c20802, account mdbinmonjurazmine, Tesla T4, torch 2.11.0+cu128, seed 7.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.003 | 0.003661 | n/a | nan |
| binary_feature | 0.003 | 0.008508 | n/a | nan |
| binary_tensor | 0.0003 | 0.003856 | n/a | nan |
| int2_feature | 0.003 | 0.004572 | n/a | nan |
| int2_tensor | 0.0003 | 0.03644 | n/a | nan |
| int3_feature | 0.003 | 0.003553 | n/a | nan |
| int3_tensor | 0.0003 | 0.006865 | n/a | nan |
| int4_feature | 0.003 | 0.00331 | n/a | nan |
| int4_tensor | 0.003 | 0.003565 | n/a | nan |
| int5_feature | 0.003 | 0.003292 | n/a | nan |
| int5_tensor | 0.003 | 0.003335 | n/a | nan |
| int6_feature | 0.003 | 0.003544 | n/a | nan |
| int6_tensor | 0.003 | 0.003493 | n/a | nan |
| int8_feature | 0.003 | 0.003635 | n/a | nan |
| int8_tensor | 0.003 | 0.003665 | n/a | nan |
| ternary_feature | 0.003 | 0.005221 | n/a | nan |
| ternary_tensor | 0.0003 | 0.01056 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.1657, ternary 0.1013, rel. gap +0.64
- per-feature @1-S=1: binary 0.08314, ternary 0.08294, rel. gap +0.00

## H7: phase cells per label (best-loss / modal of 9) and agreement with FP32

| arm | extra not learned | extra dedicated, drops one | extra antipodal with one | 1,2 antipodal, extra dedicated | all three joint | agree w/ fp32 (best / modal) |
|---|---|---|---|---|---|---|
| fp32 | 47 / 46 | 13 / 35 | 159 / 221 | 179 / 98 | 2 / 0 | 1.00 / 1.00 |
| binary_feature | 47 / 59 | 10 / 46 | 162 / 225 | 181 / 70 | 0 / 0 | 0.92 / 0.69 |
| binary_tensor | 0 / 0 | 0 / 0 | 208 / 241 | 192 / 159 | 0 / 0 | 0.80 / 0.60 |
| int2_feature | 47 / 47 | 11 / 32 | 156 / 251 | 186 / 70 | 0 / 0 | 0.96 / 0.81 |
| int2_tensor | 133 / 337 | 121 / 62 | 79 / 1 | 66 / 0 | 1 / 0 | 0.34 / 0.15 |
| int3_feature | 47 / 47 | 12 / 32 | 158 / 218 | 180 / 103 | 3 / 0 | 0.97 / 0.91 |
| int3_tensor | 46 / 54 | 27 / 46 | 155 / 215 | 168 / 62 | 4 / 23 | 0.88 / 0.79 |
| int4_feature | 47 / 46 | 12 / 34 | 157 / 210 | 182 / 110 | 2 / 0 | 0.99 / 0.94 |
| int4_tensor | 48 / 47 | 14 / 29 | 156 / 204 | 179 / 120 | 3 / 0 | 0.93 / 0.91 |
| int5_feature | 47 / 46 | 12 / 34 | 158 / 213 | 181 / 107 | 2 / 0 | 0.98 / 0.98 |
| int5_tensor | 47 / 47 | 8 / 32 | 161 / 212 | 182 / 109 | 2 / 0 | 0.95 / 0.96 |
| int6_feature | 47 / 47 | 13 / 35 | 159 / 217 | 179 / 101 | 2 / 0 | 0.99 / 0.99 |
| int6_tensor | 47 / 46 | 11 / 35 | 160 / 218 | 180 / 101 | 2 / 0 | 0.98 / 0.98 |
| int8_feature | 47 / 46 | 13 / 35 | 159 / 221 | 179 / 98 | 2 / 0 | 1.00 / 0.99 |
| int8_tensor | 47 / 46 | 12 / 35 | 159 / 222 | 180 / 97 | 2 / 0 | 1.00 / 0.99 |
| ternary_feature | 47 / 48 | 8 / 33 | 156 / 253 | 189 / 65 | 0 / 1 | 0.94 / 0.83 |
| ternary_tensor | 57 / 106 | 37 / 114 | 148 / 140 | 156 / 39 | 2 / 1 | 0.84 / 0.54 |

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| int3_tensor | -0.87 | 0.00 0.00 0.00 |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):


## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0886 / 0.01 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| int3_tensor | 0.91 | -0.12 / -0.25 / -0.46 | -0.06 / -0.19 / -0.14 | -0.011 / -0.00091 / -4.9e-05 |
