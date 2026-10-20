# E4 summary: C1 (D12 rules)

Provenance: commit 0739fe9fb238e68bede7632ecfc4d8e15b5f7309, account mdbinmonjurazmine, Tesla T4, torch 2.11.0+cu128, seed 1.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.003 | 0.007375 | n/a | nan |
| binary_feature | 0.003 | 0.007375 | n/a | nan |
| binary_tensor | 0.0003 | 0.004841 | n/a | nan |
| int2_feature | 0.003 | 0.007375 | n/a | nan |
| int2_tensor | 0.0003 | 0.02319 | n/a | nan |
| int3_feature | 0.003 | 0.007375 | n/a | nan |
| int3_tensor | 0.003 | 0.01101 | n/a | nan |
| int4_feature | 0.003 | 0.007375 | n/a | nan |
| int4_tensor | 0.003 | 0.008304 | n/a | nan |
| int5_feature | 0.003 | 0.007375 | n/a | nan |
| int5_tensor | 0.003 | 0.007466 | n/a | nan |
| int6_feature | 0.003 | 0.007375 | n/a | nan |
| int6_tensor | 0.003 | 0.007369 | n/a | nan |
| int8_feature | 0.003 | 0.007375 | n/a | nan |
| int8_tensor | 0.003 | 0.007376 | n/a | nan |
| ternary_feature | 0.003 | 0.007375 | n/a | nan |
| ternary_tensor | 0.0003 | 0.01874 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.1182, ternary 0.08364, rel. gap +0.41
- per-feature @1-S=1: binary 0.07832, ternary 0.07832, rel. gap +0.00

## H7: phase cells per label (best-loss / modal of 9) and agreement with FP32

| arm | extra not learned | extra dedicated | antipodal | same sign | agree w/ fp32 (best / modal) |
|---|---|---|---|---|---|
| fp32 | 46 / 68 | 47 / 68 | 307 / 264 | 0 / 0 | 1.00 / 1.00 |
| binary_feature | 46 / 68 | 47 / 68 | 307 / 264 | 0 / 0 | 1.00 / 1.00 |
| binary_tensor | 0 / 0 | 0 / 0 | 400 / 400 | 0 / 0 | 0.77 / 0.66 |
| int2_feature | 46 / 68 | 47 / 68 | 307 / 264 | 0 / 0 | 1.00 / 1.00 |
| int2_tensor | 129 / 197 | 132 / 198 | 139 / 5 | 0 / 0 | 0.58 / 0.34 |
| int3_feature | 46 / 68 | 47 / 68 | 307 / 264 | 0 / 0 | 1.00 / 1.00 |
| int3_tensor | 46 / 95 | 47 / 91 | 307 / 214 | 0 / 0 | 1.00 / 0.79 |
| int4_feature | 46 / 68 | 47 / 68 | 307 / 264 | 0 / 0 | 1.00 / 1.00 |
| int4_tensor | 46 / 65 | 47 / 64 | 307 / 271 | 0 / 0 | 1.00 / 0.96 |
| int5_feature | 46 / 68 | 47 / 68 | 307 / 264 | 0 / 0 | 1.00 / 1.00 |
| int5_tensor | 46 / 66 | 47 / 69 | 307 / 265 | 0 / 0 | 1.00 / 0.99 |
| int6_feature | 46 / 68 | 47 / 68 | 307 / 264 | 0 / 0 | 1.00 / 1.00 |
| int6_tensor | 46 / 65 | 47 / 68 | 307 / 266 | 0 / 1 | 1.00 / 0.99 |
| int8_feature | 46 / 68 | 47 / 68 | 307 / 264 | 0 / 0 | 1.00 / 1.00 |
| int8_tensor | 46 / 68 | 47 / 68 | 307 / 264 | 0 / 0 | 1.00 / 1.00 |
| ternary_feature | 46 / 68 | 47 / 68 | 307 / 264 | 0 / 0 | 1.00 / 1.00 |
| ternary_tensor | 118 / 193 | 113 / 191 | 169 / 16 | 0 / 0 | 0.66 / 0.37 |

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | nan | 0.00 0.00 |
| binary_tensor | 1.00 | 0.00 0.00 |
| int2_feature | nan | 0.00 0.00 |
| int2_tensor | nan | 0.00 0.00 |
| int3_feature | nan | 0.00 0.00 |
| int3_tensor | nan | 0.00 0.00 |
| int4_feature | nan | 0.00 0.00 |
| int4_tensor | nan | 0.00 0.00 |
| int5_feature | nan | 0.00 0.00 |
| int5_tensor | nan | 0.00 0.00 |
| int6_feature | nan | 0.00 0.00 |
| int6_tensor | nan | 0.00 0.00 |
| int8_feature | nan | 0.00 0.00 |
| int8_tensor | nan | 0.00 0.00 |
| ternary_feature | nan | 0.00 0.00 |
| ternary_tensor | 1.00 | 0.00 0.00 |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int6: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int5: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int4: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int3: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int2: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- ternary: tensor 0.004, feature 0.000, diff +0.004 [+0.003, +0.006]
- binary: tensor 0.004, feature 0.000, diff +0.004 [+0.003, +0.006]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0886 / 0.01 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | -0.10 | +0.01 / +0.22 / -0.10 | +0.01 / +0.22 / -0.10 | 0.00057 / 0.00094 / -5.8e-06 |
| binary_tensor | -0.26 | -0.13 / +0.94 / +0.52 | +2.05 / +0.94 / +0.54 | -0.015 / 0.0025 / 1.9e-05 |
| int2_feature | -0.10 | +0.01 / +0.22 / -0.10 | +0.01 / +0.22 / -0.10 | 0.00057 / 0.00094 / -5.8e-06 |
| int2_tensor | 0.95 | -0.70 / -0.82 / -0.98 | -0.69 / -0.82 / -0.98 | -0.18 / -0.023 / -0.0032 |
| int3_feature | -0.10 | +0.01 / +0.22 / -0.10 | +0.01 / +0.22 / -0.10 | 0.00057 / 0.00094 / -5.9e-06 |
| int3_tensor | 0.95 | -0.05 / -0.41 / -0.81 | -0.00 / -0.41 / -0.81 | -0.0043 / -0.0035 / -0.00023 |
| int4_feature | -0.10 | +0.01 / +0.22 / -0.09 | +0.01 / +0.22 / -0.09 | 0.00057 / 0.00094 / -5.5e-06 |
| int4_tensor | 0.32 | -0.04 / +0.10 / -0.49 | -0.03 / +0.10 / -0.49 | -0.0035 / 0.00049 / -5.2e-05 |
| int5_feature | -0.10 | +0.01 / +0.22 / -0.10 | +0.01 / +0.22 / -0.10 | 0.00057 / 0.00094 / -5.9e-06 |
| int5_tensor | 0.07 | +0.00 / +0.12 / -0.29 | +0.00 / +0.12 / -0.29 | 0.00011 / 0.00056 / -2.2e-05 |
| int6_feature | -0.10 | +0.01 / +0.22 / -0.09 | +0.01 / +0.22 / -0.09 | 0.00057 / 0.00094 / -5e-06 |
| int6_tensor | -0.03 | +0.01 / +0.17 / -0.15 | +0.01 / +0.17 / -0.15 | 0.00052 / 0.00076 / -9.8e-06 |
| int8_feature | -0.10 | +0.01 / +0.22 / -0.10 | +0.01 / +0.22 / -0.10 | 0.00057 / 0.00094 / -5.8e-06 |
| int8_tensor | -0.11 | +0.01 / +0.22 / -0.08 | +0.01 / +0.22 / -0.08 | 0.00055 / 0.00094 / -4.5e-06 |
| ternary_feature | -0.10 | +0.01 / +0.22 / -0.10 | +0.01 / +0.22 / -0.10 | 0.00057 / 0.00094 / -5.8e-06 |
| ternary_tensor | 0.99 | +0.52 / -0.81 / -0.98 | +2.40 / -0.81 / -0.98 | 0.044 / -0.022 / -0.0029 |
