# E4 summary: C4-s11 (D12 rules)

Provenance: commit 81000bcc12dcb7b41d715a0692f05f5c972cee54, account <co-author>, Tesla T4, torch 2.11.0+cu128, seed 11.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.001 | 0.003743 | n/a | nan |
| binary_feature | 0.003 | 0.008525 | n/a | nan |
| binary_tensor | 0.0003 | 0.003976 | n/a | nan |
| int2_feature | 0.003 | 0.004457 | n/a | nan |
| int2_tensor | 0.0003 | 0.03629 | n/a | nan |
| int3_feature | 0.003 | 0.003727 | n/a | nan |
| int3_tensor | 0.003 | 0.006902 | n/a | nan |
| int4_feature | 0.003 | 0.003413 | n/a | nan |
| int4_tensor | 0.003 | 0.003629 | n/a | nan |
| int5_feature | 0.003 | 0.003377 | n/a | nan |
| int5_tensor | 0.003 | 0.003407 | n/a | nan |
| int6_feature | 0.003 | 0.003631 | n/a | nan |
| int6_tensor | 0.003 | 0.00369 | n/a | nan |
| int8_feature | 0.003 | 0.003755 | n/a | nan |
| int8_tensor | 0.003 | 0.003752 | n/a | nan |
| ternary_feature | 0.003 | 0.005738 | n/a | nan |
| ternary_tensor | 0.0003 | 0.01072 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.1579, ternary 0.101, rel. gap +0.56
- per-feature @1-S=1: binary 0.08312, ternary 0.08295, rel. gap +0.00

## H7: phase cells per label (best-loss / modal of 9) and agreement with FP32

| arm | extra not learned | extra dedicated, drops one | extra antipodal with one | 1,2 antipodal, extra dedicated | all three joint | agree w/ fp32 (best / modal) |
|---|---|---|---|---|---|---|
| fp32 | 46 / 47 | 9 / 38 | 156 / 226 | 187 / 89 | 2 / 0 | 1.00 / 1.00 |
| binary_feature | 47 / 52 | 10 / 75 | 166 / 218 | 177 / 55 | 0 / 0 | 0.94 / 0.66 |
| binary_tensor | 0 / 1 | 1 / 0 | 204 / 243 | 195 / 156 | 0 / 0 | 0.82 / 0.58 |
| int2_feature | 46 / 45 | 8 / 34 | 162 / 253 | 184 / 68 | 0 / 0 | 0.95 / 0.82 |
| int2_tensor | 130 / 343 | 127 / 57 | 70 / 0 | 71 / 0 | 2 / 0 | 0.34 / 0.14 |
| int3_feature | 46 / 46 | 9 / 33 | 161 / 220 | 180 / 101 | 4 / 0 | 0.97 / 0.89 |
| int3_tensor | 50 / 44 | 25 / 24 | 133 / 50 | 168 / 108 | 24 / 174 | 0.78 / 0.41 |
| int4_feature | 47 / 46 | 11 / 34 | 157 / 210 | 183 / 110 | 2 / 0 | 0.98 / 0.91 |
| int4_tensor | 48 / 46 | 17 / 32 | 156 / 201 | 178 / 121 | 1 / 0 | 0.91 / 0.89 |
| int5_feature | 46 / 47 | 9 / 36 | 157 / 212 | 186 / 105 | 2 / 0 | 0.99 / 0.94 |
| int5_tensor | 47 / 46 | 7 / 36 | 155 / 209 | 189 / 109 | 2 / 0 | 0.97 / 0.93 |
| int6_feature | 46 / 47 | 8 / 37 | 157 / 217 | 187 / 99 | 2 / 0 | 0.98 / 0.95 |
| int6_tensor | 47 / 47 | 8 / 37 | 154 / 219 | 189 / 97 | 2 / 0 | 0.98 / 0.96 |
| int8_feature | 46 / 47 | 9 / 38 | 157 / 221 | 186 / 94 | 2 / 0 | 0.99 / 0.98 |
| int8_tensor | 46 / 47 | 9 / 38 | 157 / 222 | 186 / 93 | 2 / 0 | 0.99 / 0.97 |
| ternary_feature | 46 / 52 | 9 / 43 | 159 / 242 | 186 / 63 | 0 / 0 | 0.95 / 0.81 |
| ternary_tensor | 58 / 109 | 32 / 106 | 152 / 141 | 156 / 43 | 2 / 1 | 0.81 / 0.54 |

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| int3_tensor | nan | 0.00 0.00 0.00 |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):


## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0886 / 0.01 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| int3_tensor | 0.96 | -0.04 / -0.36 / -0.80 | +0.01 / -0.33 / -0.71 | -0.0037 / -0.0016 / -0.00023 |
