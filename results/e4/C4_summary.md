# E4 summary: C4 (D12 rules)

Provenance: commit 0739fe9fb238e68bede7632ecfc4d8e15b5f7309, account mdbinmonjurazmine, Tesla T4, torch 2.11.0+cu128, seed 1.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.003 | 0.003505 | n/a | nan |
| binary_feature | 0.003 | 0.008358 | n/a | nan |
| binary_tensor | 0.001 | 0.003936 | n/a | nan |
| int2_feature | 0.003 | 0.004468 | n/a | nan |
| int2_tensor | 0.0003 | 0.03614 | n/a | nan |
| int3_feature | 0.003 | 0.003607 | n/a | nan |
| int3_tensor | 0.003 | 0.006818 | n/a | nan |
| int4_feature | 0.003 | 0.003085 | n/a | nan |
| int4_tensor | 0.003 | 0.003498 | n/a | nan |
| int5_feature | 0.003 | 0.003083 | n/a | nan |
| int5_tensor | 0.003 | 0.003121 | n/a | nan |
| int6_feature | 0.003 | 0.003361 | n/a | nan |
| int6_tensor | 0.003 | 0.003407 | n/a | nan |
| int8_feature | 0.003 | 0.00345 | n/a | nan |
| int8_tensor | 0.003 | 0.00345 | n/a | nan |
| ternary_feature | 0.003 | 0.005108 | n/a | nan |
| ternary_tensor | 0.0003 | 0.01046 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.3837, ternary 0.1174, rel. gap +2.27
- per-feature @1-S=1: binary 0.08326, ternary 0.08292, rel. gap +0.00

## H7: phase cells per label (best-loss / modal of 9) and agreement with FP32

| arm | extra not learned | extra dedicated, drops one | extra antipodal with one | 1,2 antipodal, extra dedicated | all three joint | agree w/ fp32 (best / modal) |
|---|---|---|---|---|---|---|
| fp32 | 46 / 46 | 9 / 33 | 156 / 219 | 188 / 102 | 1 / 0 | 1.00 / 1.00 |
| binary_feature | 47 / 52 | 9 / 61 | 158 / 225 | 186 / 62 | 0 / 0 | 0.92 / 0.69 |
| binary_tensor | 0 / 1 | 2 / 1 | 195 / 163 | 203 / 235 | 0 / 0 | 0.83 / 0.49 |
| int2_feature | 47 / 47 | 11 / 33 | 156 / 236 | 186 / 84 | 0 / 0 | 0.97 / 0.81 |
| int2_tensor | 137 / 337 | 128 / 63 | 64 / 0 | 70 / 0 | 1 / 0 | 0.33 / 0.15 |
| int3_feature | 46 / 46 | 9 / 35 | 153 / 214 | 190 / 105 | 2 / 0 | 0.98 / 0.90 |
| int3_tensor | 46 / 42 | 26 / 22 | 138 / 41 | 162 / 101 | 28 / 194 | 0.74 / 0.41 |
| int4_feature | 46 / 46 | 9 / 32 | 155 / 210 | 189 / 112 | 1 / 0 | 1.00 / 0.96 |
| int4_tensor | 48 / 46 | 16 / 29 | 150 / 196 | 180 / 129 | 6 / 0 | 0.90 / 0.91 |
| int5_feature | 47 / 46 | 9 / 33 | 155 / 216 | 188 / 105 | 1 / 0 | 1.00 / 0.99 |
| int5_tensor | 48 / 46 | 9 / 32 | 153 / 212 | 189 / 110 | 1 / 0 | 0.97 / 0.96 |
| int6_feature | 47 / 46 | 10 / 33 | 154 / 218 | 188 / 103 | 1 / 0 | 0.99 / 1.00 |
| int6_tensor | 47 / 46 | 10 / 32 | 155 / 219 | 187 / 103 | 1 / 0 | 0.98 / 0.99 |
| int8_feature | 46 / 46 | 9 / 33 | 156 / 219 | 188 / 102 | 1 / 0 | 1.00 / 1.00 |
| int8_tensor | 46 / 46 | 9 / 33 | 156 / 220 | 188 / 101 | 1 / 0 | 1.00 / 1.00 |
| ternary_feature | 47 / 48 | 10 / 35 | 155 / 235 | 188 / 81 | 0 / 1 | 0.96 / 0.82 |
| ternary_tensor | 55 / 108 | 36 / 112 | 151 / 131 | 156 / 49 | 2 / 0 | 0.82 / 0.49 |

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | 0.50 | 0.00 0.00 0.00 |
| binary_tensor | -0.50 | 0.01 0.01 0.00 |
| int2_feature | -1.00 | 0.00 0.00 0.00 |
| int2_tensor | 0.00 | 0.00 0.00 0.00 |
| int3_feature | 0.00 | 0.00 0.00 0.00 |
| int3_tensor | 0.00 | 0.00 0.00 0.00 |
| int4_feature | nan | 0.00 0.00 0.00 |
| int4_tensor | 0.00 | 0.00 0.00 0.00 |
| int5_feature | nan | 0.00 0.00 0.00 |
| int5_tensor | nan | 0.00 0.00 0.00 |
| int6_feature | nan | 0.00 0.00 0.00 |
| int6_tensor | nan | 0.00 0.00 0.00 |
| int8_feature | nan | 0.00 0.00 0.00 |
| int8_tensor | nan | 0.00 0.00 0.00 |
| ternary_feature | 0.50 | 0.01 0.01 0.01 |
| ternary_tensor | -1.00 | 0.05 0.05 0.03 |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int6: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int5: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int4: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int3: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int2: tensor 0.000, feature 0.000, diff -0.000 [-0.000, +0.000]
- ternary: tensor 0.044, feature 0.011, diff +0.033 [+0.027, +0.038]
- binary: tensor 0.006, feature 0.001, diff +0.005 [+0.003, +0.008]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0886 / 0.01 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | -0.97 | -0.00 / +0.27 / +1.64 | +0.07 / +0.30 / +1.67 | -0.00012 / 0.00073 / 7.2e-05 |
| binary_tensor | -0.86 | -0.70 / +0.38 / +2.42 | +0.16 / +0.41 / +2.47 | -0.27 / 0.00099 / 7.9e-05 |
| int2_feature | -1.00 | -0.00 / +0.51 / +2.57 | +0.01 / +1.37 / +5.74 | -9.8e-07 / 0.0013 / 8.8e-05 |
| int2_tensor | 0.96 | -0.75 / -0.87 / -0.96 | -0.64 / -0.79 / -0.93 | -0.25 / -0.026 / -0.0033 |
| int3_feature | -0.98 | -0.03 / +0.10 / +0.73 | -0.00 / +0.12 / +1.59 | -0.0021 / 0.00025 / 2.4e-05 |
| int3_tensor | 0.95 | -0.04 / -0.34 / -0.79 | -0.02 / -0.32 / -0.67 | -0.0031 / -0.0014 / -0.00022 |
| int4_feature | -0.91 | -0.00 / +0.05 / +0.41 | +0.02 / +0.06 / +0.53 | -0.00018 / 0.00013 / 1.2e-05 |
| int4_tensor | 0.74 | -0.03 / -0.03 / -0.54 | +0.01 / -0.02 / -0.49 | -0.0021 / -7.7e-05 / -4.9e-05 |
| int5_feature | -0.34 | +0.01 / +0.02 / +0.18 | +0.02 / +0.03 / +0.25 | 0.0011 / 5.9e-05 / 5.5e-06 |
| int5_tensor | 0.77 | -0.00 / -0.00 / -0.17 | +0.00 / +0.00 / -0.14 | -9.4e-05 / -7.7e-06 / -7.5e-06 |
| int6_feature | 0.10 | +0.02 / +0.01 / +0.09 | +0.02 / +0.01 / +0.09 | 0.0019 / 2.8e-05 / 2.8e-06 |
| int6_tensor | 0.37 | +0.02 / +0.01 / +0.08 | +0.03 / +0.01 / +0.09 | 0.0018 / 1.6e-05 / 2.6e-06 |
| int8_feature | 0.18 | +0.02 / +0.00 / +0.10 | +0.02 / +0.00 / +0.10 | 0.0019 / 1.1e-05 / 3.2e-06 |
| int8_tensor | 0.22 | +0.02 / +0.00 / +0.11 | +0.02 / +0.00 / +0.12 | 0.0019 / 8.3e-06 / 3.4e-06 |
| ternary_feature | -0.94 | +0.05 / +0.32 / +2.59 | +0.89 / +0.35 / +2.63 | 0.0042 / 0.00083 / 8.3e-05 |
| ternary_tensor | 0.28 | +0.19 / -0.07 / -0.16 | +2.15 / -0.06 / -0.15 | 0.022 / -0.00028 / -2.2e-05 |
