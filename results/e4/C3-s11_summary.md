# E4 summary: C3-s11 (D12 rules)

Provenance: commit 0d5bf5c7d4402e56da3ea65b9ba5893f4a39c470, account mdbinmonjurazmine, Tesla T4, torch 2.11.0+cu128, seed 11.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.0003 | 0.001535 | n/a | nan |
| binary_feature | 0.0003 | 0.004119 | n/a | nan |
| binary_tensor | 0.0003 | 0.0106 | n/a | nan |
| int2_feature | 0.003 | 0.001628 | n/a | nan |
| int2_tensor | 0.0003 | 0.01489 | n/a | nan |
| int3_feature | 0.003 | 0.001818 | n/a | nan |
| int3_tensor | 0.001 | 0.003483 | n/a | nan |
| int4_feature | 0.0003 | 0.001679 | n/a | nan |
| int4_tensor | 0.001 | 0.00198 | n/a | nan |
| int5_feature | 0.001 | 0.001566 | n/a | nan |
| int5_tensor | 0.001 | 0.001682 | n/a | nan |
| int6_feature | 0.001 | 0.001545 | n/a | nan |
| int6_tensor | 0.0003 | 0.001553 | n/a | nan |
| int8_feature | 0.0003 | 0.001536 | n/a | nan |
| int8_tensor | 0.0003 | 0.001536 | n/a | nan |
| ternary_feature | 0.003 | 0.001827 | n/a | nan |
| ternary_tensor | 0.0003 | 0.004009 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.2935, ternary 0.1653, rel. gap +0.78
- per-feature @1-S=1: binary 0.1785, ternary 0.1223, rel. gap +0.46

## H1: onset density per arm (D13: median over instances, drops and stays; m = 5)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 0.483 | 0.483 | 1 |
| binary_feature | 0.336 | 0.483 | 0.483 |
| binary_tensor | 0.695 | 0.695 | 0.695 |
| int2_feature | 0.483 | 0.483 | 0.695 |
| int2_tensor | 0.00886 | 0.00886 | 0.0379 |
| int3_feature | 0.483 | 0.483 | 0.695 |
| int3_tensor | 0.336 | 0.695 | 0.695 |
| int4_feature | 0.483 | 0.483 | 0.695 |
| int4_tensor | 0.483 | 0.483 | 0.695 |
| int5_feature | 0.483 | 0.483 | 0.695 |
| int5_tensor | 0.483 | 0.483 | 0.695 |
| int6_feature | 0.483 | 0.483 | 0.695 |
| int6_tensor | 0.483 | 0.483 | 0.695 |
| int8_feature | 0.483 | 0.483 | 1 |
| int8_tensor | 0.483 | 0.483 | 1 |
| ternary_feature | 0.483 | 0.483 | 0.695 |
| ternary_tensor | 1 | 0.483 | 0.483 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.85, CI [0.34, 0.85] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.17, CI [-0.09, 0.65] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.85, CI [0.77, 0.93] (0 undefined resamples)
- per-feature, count > m: rho = nan, CI [-0.83, 0.13] (578 undefined resamples)
- per-feature, D* < 0.95: rho = nan, CI [-0.83, 0.13] (559 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = 0.65, CI [0.00, 0.65] (55 undefined resamples)

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | 0.78 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.08 0.31 0.45 0.69 - - - - - |
| binary_tensor | -0.98 | 0.57 0.57 0.57 0.57 0.57 0.51 0.49 0.47 0.41 0.32 0.08 0.02 0.01 0.00 0.00 - - - - - |
| int2_feature | 0.79 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.04 0.06 0.15 - - - - - |
| int2_tensor | 0.72 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.14 0.33 0.48 0.54 - - - - - |
| int3_feature | 0.70 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.05 0.06 0.08 - - - - - |
| int3_tensor | 0.77 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.12 0.10 0.23 - - - - - |
| int4_feature | 0.43 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.15 - - - - - |
| int4_tensor | 0.77 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.06 0.03 0.15 - - - - - |
| int5_feature | 0.31 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.00 0.00 - - - - - |
| int5_tensor | 0.77 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.04 0.03 0.08 - - - - - |
| int6_feature | nan | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 - - - - - |
| int6_tensor | 0.59 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.06 0.15 - - - - - |
| int8_feature | nan | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 - - - - - |
| int8_tensor | 0.31 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.00 0.00 - - - - - |
| ternary_feature | 0.87 | 0.01 0.01 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.07 0.22 0.45 0.74 0.85 - - - - - |
| ternary_tensor | -0.86 | 0.64 0.64 0.64 0.65 0.64 0.61 0.57 0.58 0.50 0.45 0.25 0.27 0.27 0.32 0.38 - - - - - |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.001]
- int6: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int5: tensor 0.002, feature 0.000, diff +0.002 [+0.000, +0.003]
- int4: tensor 0.002, feature 0.001, diff +0.002 [+0.000, +0.004]
- int3: tensor 0.005, feature 0.002, diff +0.003 [+0.000, +0.004]
- int2: tensor 0.018, feature 0.003, diff +0.015 [+0.011, +0.020]
- ternary: tensor 0.563, feature 0.044, diff +0.519 [+0.473, +0.566]
- binary: tensor 0.466, feature 0.015, diff +0.451 [+0.404, +0.499]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0264 / 0.001 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | -0.95 | -0.40 / +1.10 / +1.78 | +0.32 / +1.58 / +2.32 | -0.072 / 0.003 / 0.00012 |
| binary_tensor | -0.84 | +0.29 / +1.32 / +1.55 | +2.09 / +1.45 / +1.97 | 0.086 / 0.011 / 0.0003 |
| int2_feature | -0.91 | +1.61 / +2.25 / +2.98 | +6.14 / +12.47 / +23.94 | 0.075 / 0.0027 / 9.6e-05 |
| int2_tensor | 0.42 | -0.29 / -0.51 / -0.48 | +1.58 / +2.02 / +3.39 | -0.081 / -0.0064 / -0.00028 |
| int3_feature | -0.18 | -0.33 / +0.15 / -0.06 | -0.07 / +0.55 / +0.42 | -0.026 / 0.00021 / -3e-06 |
| int3_tensor | -0.26 | -0.63 / -0.32 / -0.26 | -0.35 / +0.04 / +0.38 | -0.11 / -0.00094 / -2.8e-05 |
| int4_feature | 0.59 | -0.20 / -0.04 / -0.17 | -0.13 / +0.01 / -0.09 | -0.012 / -5.3e-05 / -6.1e-06 |
| int4_tensor | 0.10 | -0.47 / -0.13 / -0.13 | -0.36 / +0.01 / +0.08 | -0.045 / -0.0002 / -5.3e-06 |
| int5_feature | 0.16 | -0.02 / -0.03 / -0.05 | -0.01 / -0.01 / -0.03 | -0.0011 / -3.8e-05 / -1.5e-06 |
| int5_tensor | 0.34 | -0.29 / -0.05 / -0.11 | -0.26 / -0.02 / -0.07 | -0.019 / -6.3e-05 / -3.4e-06 |
| int6_feature | 0.23 | -0.01 / -0.02 / -0.03 | -0.01 / -0.02 / -0.03 | -0.00051 / -2.4e-05 / -8.3e-07 |
| int6_tensor | 0.55 | -0.12 / -0.03 / -0.11 | -0.11 / -0.02 / -0.11 | -0.0065 / -3.2e-05 / -3.2e-06 |
| int8_feature | 0.73 | -0.00 / -0.02 / -0.11 | -0.00 / -0.02 / -0.11 | -5.8e-05 / -2.5e-05 / -3.2e-06 |
| int8_tensor | 0.75 | -0.02 / -0.02 / -0.12 | -0.01 / -0.02 / -0.12 | -0.00072 / -2.7e-05 / -3.4e-06 |
| ternary_feature | -0.68 | -0.03 / +4.47 / +1.85 | +1.66 / +4.91 / +2.65 | -0.0039 / 0.0053 / 0.00015 |
| ternary_tensor | -0.72 | +0.56 / +5.48 / +4.64 | +4.31 / +5.85 / +6.46 | 0.093 / 0.016 / 0.00039 |
