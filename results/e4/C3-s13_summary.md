# E4 summary: C3-s13 (D12 rules)

Provenance: commit 81000bcc12dcb7b41d715a0692f05f5c972cee54, account <co-author>, Tesla T4, torch 2.11.0+cu128, seed 13.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.001 | 0.001525 | n/a | nan |
| binary_feature | 0.0003 | 0.004124 | n/a | nan |
| binary_tensor | 0.0003 | 0.009698 | n/a | nan |
| int2_feature | 0.003 | 0.001589 | n/a | nan |
| int2_tensor | 0.0003 | 0.01506 | n/a | nan |
| int3_feature | 0.003 | 0.001874 | n/a | nan |
| int3_tensor | 0.003 | 0.003332 | n/a | nan |
| int4_feature | 0.003 | 0.00168 | n/a | nan |
| int4_tensor | 0.0003 | 0.001983 | n/a | nan |
| int5_feature | 0.003 | 0.001563 | n/a | nan |
| int5_tensor | 0.0003 | 0.001629 | n/a | nan |
| int6_feature | 0.003 | 0.001541 | n/a | nan |
| int6_tensor | 0.0003 | 0.001535 | n/a | nan |
| int8_feature | 0.001 | 0.001525 | n/a | nan |
| int8_tensor | 0.001 | 0.001526 | n/a | nan |
| ternary_feature | 0.003 | 0.002011 | n/a | nan |
| ternary_tensor | 0.0003 | 0.003485 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.273, ternary 0.1644, rel. gap +0.66
- per-feature @1-S=1: binary 0.176, ternary 0.1059, rel. gap +0.66

## H1: onset density per arm (D13: median over instances, drops and stays; m = 5)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 0.483 | 0.483 | 1 |
| binary_feature | 0.483 | 0.483 | 0.695 |
| binary_tensor | 0.695 | 0.695 | 0.695 |
| int2_feature | 0.483 | 0.483 | 0.695 |
| int2_tensor | 0.0183 | 0.0183 | 0.0264 |
| int3_feature | 0.483 | 0.483 | 0.695 |
| int3_tensor | 0.483 | 0.695 | 0.695 |
| int4_feature | 0.483 | 0.483 | 0.695 |
| int4_tensor | 0.483 | 0.483 | 0.695 |
| int5_feature | 0.483 | 0.483 | 0.695 |
| int5_tensor | 0.483 | 0.483 | 0.695 |
| int6_feature | 0.483 | 0.483 | 1 |
| int6_tensor | 0.483 | 0.483 | 0.695 |
| int8_feature | 0.483 | 0.483 | 0.695 |
| int8_tensor | 0.483 | 0.483 | 1 |
| ternary_feature | 0.483 | 0.483 | 0.695 |
| ternary_tensor | 1 | 0.483 | 0.483 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.65, CI [0.17, 0.68] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.17, CI [0.00, 0.85] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.85, CI [0.65, 0.93] (0 undefined resamples)
- per-feature, count > m: rho = nan, CI [-0.65, -0.65] (982 undefined resamples)
- per-feature, D* < 0.95: rho = nan, CI [-0.65, -0.65] (982 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = 0.39, CI [-0.65, 0.88] (201 undefined resamples)

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | 0.84 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.09 0.20 0.45 0.25 - - - - - |
| binary_tensor | -0.98 | 0.57 0.57 0.57 0.57 0.57 0.51 0.49 0.45 0.41 0.31 0.09 0.04 0.01 0.00 0.00 - - - - - |
| int2_feature | 0.58 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.05 0.07 0.00 - - - - - |
| int2_tensor | 0.84 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.10 0.25 0.52 0.58 - - - - - |
| int3_feature | 0.58 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.04 0.03 0.00 - - - - - |
| int3_tensor | 0.83 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.04 0.04 0.10 0.08 - - - - - |
| int4_feature | 0.70 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.03 0.03 0.08 - - - - - |
| int4_tensor | 0.62 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.02 0.01 0.00 0.08 - - - - - |
| int5_feature | 0.55 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.03 0.00 0.08 - - - - - |
| int5_tensor | 0.58 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.04 0.03 0.00 - - - - - |
| int6_feature | 0.37 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.03 0.00 - - - - - |
| int6_tensor | 0.31 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.04 0.00 0.00 - - - - - |
| int8_feature | 0.50 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.03 0.00 - - - - - |
| int8_tensor | 0.70 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.03 0.03 0.08 - - - - - |
| ternary_feature | 0.83 | 0.01 0.01 0.01 0.01 0.02 0.02 0.02 0.01 0.01 0.03 0.04 0.20 0.34 0.69 0.92 - - - - - |
| ternary_tensor | -0.91 | 0.63 0.62 0.63 0.63 0.64 0.58 0.59 0.54 0.51 0.44 0.32 0.24 0.22 0.14 0.33 - - - - - |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.001, feature 0.001, diff +0.001 [+0.000, +0.001]
- int6: tensor 0.001, feature 0.000, diff +0.001 [-0.000, +0.002]
- int5: tensor 0.001, feature 0.001, diff +0.001 [-0.001, +0.002]
- int4: tensor 0.001, feature 0.001, diff +0.000 [-0.001, +0.001]
- int3: tensor 0.004, feature 0.001, diff +0.002 [+0.000, +0.005]
- int2: tensor 0.014, feature 0.002, diff +0.013 [+0.009, +0.016]
- ternary: tensor 0.555, feature 0.036, diff +0.520 [+0.471, +0.565]
- binary: tensor 0.463, feature 0.011, diff +0.452 [+0.401, +0.503]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0264 / 0.001 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | -0.93 | -0.43 / +1.21 / +1.28 | +0.22 / +1.62 / +1.89 | -0.076 / 0.0033 / 0.00011 |
| binary_tensor | -0.86 | +0.49 / +2.05 / +1.95 | +2.37 / +2.11 / +2.38 | 0.13 / 0.013 / 0.00034 |
| int2_feature | -0.87 | +2.02 / +2.30 / +3.29 | +9.95 / +12.21 / +21.20 | 0.094 / 0.0027 / 0.00011 |
| int2_tensor | 0.36 | -0.21 / -0.51 / -0.11 | +2.64 / +2.67 / +5.93 | -0.052 / -0.006 / -3.9e-05 |
| int3_feature | -0.10 | -0.27 / +0.13 / -0.04 | +0.09 / +0.49 / +0.58 | -0.02 / 0.00018 / -2.2e-06 |
| int3_tensor | -0.15 | -0.73 / -0.24 / -0.38 | -0.52 / +0.27 / +0.34 | -0.16 / -0.00061 / -4.1e-05 |
| int4_feature | 0.10 | -0.10 / +0.01 / -0.02 | -0.01 / +0.07 / +0.10 | -0.0055 / 1.6e-05 / -7.6e-07 |
| int4_tensor | 0.15 | -0.41 / -0.04 / -0.10 | -0.33 / +0.09 / +0.11 | -0.034 / -5.4e-05 / -4e-06 |
| int5_feature | 0.08 | -0.04 / +0.01 / +0.01 | -0.02 / +0.03 / +0.04 | -0.0019 / 1.8e-05 / 3.4e-07 |
| int5_tensor | 0.37 | -0.23 / -0.03 / -0.13 | -0.19 / +0.00 / -0.06 | -0.014 / -3.3e-05 / -4e-06 |
| int6_feature | 0.15 | -0.01 / +0.01 / +0.01 | -0.00 / +0.02 / +0.02 | -0.00045 / 1.4e-05 / 3.5e-07 |
| int6_tensor | 0.53 | -0.12 / -0.01 / -0.09 | -0.12 / -0.00 / -0.08 | -0.0066 / -1e-05 / -2.7e-06 |
| int8_feature | 0.20 | -0.00 / +0.01 / +0.03 | -0.00 / +0.01 / +0.03 | -5.5e-05 / 1.2e-05 / 6.8e-07 |
| int8_tensor | 0.17 | -0.00 / +0.01 / +0.01 | -0.00 / +0.01 / +0.02 | -0.00013 / 1e-05 / 3.5e-07 |
| ternary_feature | -0.64 | +0.08 / +4.63 / +2.39 | +1.75 / +4.93 / +3.11 | 0.0088 / 0.0056 / 0.00016 |
| ternary_tensor | -0.74 | +0.57 / +6.17 / +4.55 | +4.45 / +6.46 / +6.29 | 0.094 / 0.017 / 0.00038 |
