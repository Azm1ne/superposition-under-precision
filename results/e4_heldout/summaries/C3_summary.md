# E4 summary: C3 (D12 rules)

Provenance: commit 4f02f83dc47da8353e6e7b34d94cab1a1d15374f, account mdbinmonjurazmine, Tesla T4, torch 2.11.0+cu128, seed 3.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.0003 | 0.00154 | n/a | nan |
| binary_feature | 0.001 | 0.004164 | n/a | nan |
| binary_tensor | 0.0003 | 0.01041 | n/a | nan |
| int2_feature | 0.001 | 0.001628 | n/a | nan |
| int2_tensor | 0.0003 | 0.01552 | n/a | nan |
| int3_feature | 0.003 | 0.001861 | n/a | nan |
| int3_tensor | 0.0003 | 0.003525 | n/a | nan |
| int4_feature | 0.001 | 0.001664 | n/a | nan |
| int4_tensor | 0.0003 | 0.002001 | n/a | nan |
| int5_feature | 0.001 | 0.001576 | n/a | nan |
| int5_tensor | 0.0003 | 0.001598 | n/a | nan |
| int6_feature | 0.001 | 0.001547 | n/a | nan |
| int6_tensor | 0.001 | 0.00156 | n/a | nan |
| int8_feature | 0.0003 | 0.001541 | n/a | nan |
| int8_tensor | 0.0003 | 0.001542 | n/a | nan |
| ternary_feature | 0.003 | 0.001842 | n/a | nan |
| ternary_tensor | 0.0003 | 0.003856 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.3124, ternary 0.1764, rel. gap +0.77
- per-feature @1-S=1: binary 0.2207, ternary 0.1162, rel. gap +0.90

## H1: onset density per arm (D13: median over instances, drops and stays; m = 5)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 0.483 | 0.483 | 1 |
| binary_feature | 0.336 | 0.483 | 0.483 |
| binary_tensor | 0.695 | 0.695 | 0.695 |
| int2_feature | 0.483 | 0.483 | 0.695 |
| int2_tensor | 0.0127 | 0.0127 | 0.0379 |
| int3_feature | 0.483 | 0.483 | 0.695 |
| int3_tensor | 1 | 0.483 | 0.695 |
| int4_feature | 0.483 | 0.483 | 0.695 |
| int4_tensor | 0.336 | 0.483 | 0.695 |
| int5_feature | 0.483 | 0.483 | 0.695 |
| int5_tensor | 0.336 | 0.336 | 0.695 |
| int6_feature | 0.483 | 0.483 | 0.695 |
| int6_tensor | 0.483 | 0.483 | 0.695 |
| int8_feature | 0.483 | 0.483 | 0.695 |
| int8_tensor | 0.483 | 0.483 | 1 |
| ternary_feature | 0.483 | 0.483 | 0.695 |
| ternary_tensor | 1 | 0.483 | 0.483 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.38, CI [-0.03, 0.93] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.51, CI [-0.09, 0.77] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.85, CI [0.61, 0.94] (0 undefined resamples)
- per-feature, count > m: rho = nan, CI [-0.88, 0.65] (229 undefined resamples)
- per-feature, D* < 0.95: rho = nan, CI [-0.88, 0.65] (208 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = nan, CI [-0.13, 0.83] (253 undefined resamples)

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | 0.72 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.10 0.33 0.45 - - - - - - |
| binary_tensor | -0.98 | 0.56 0.56 0.56 0.56 0.56 0.50 0.48 0.45 0.39 0.31 0.09 0.02 0.00 0.00 - - - - - - |
| int2_feature | 0.71 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.10 0.03 - - - - - - |
| int2_tensor | 0.63 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.15 0.35 0.42 - - - - - - |
| int3_feature | 0.71 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.05 0.03 - - - - - - |
| int3_tensor | 0.70 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.05 0.13 0.03 - - - - - - |
| int4_feature | 0.45 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.03 - - - - - - |
| int4_tensor | 0.72 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.02 0.07 0.13 - - - - - - |
| int5_feature | nan | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 - - - - - - |
| int5_tensor | 0.71 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.02 0.07 0.06 - - - - - - |
| int6_feature | nan | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 - - - - - - |
| int6_tensor | 0.61 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.03 0.06 - - - - - - |
| int8_feature | nan | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 - - - - - - |
| int8_tensor | 0.38 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.03 0.00 - - - - - - |
| ternary_feature | 0.79 | 0.00 0.01 0.01 0.01 0.03 0.01 0.01 0.02 0.00 0.03 0.04 0.20 0.48 0.55 - - - - - - |
| ternary_tensor | -0.96 | 0.62 0.62 0.62 0.64 0.62 0.59 0.58 0.54 0.50 0.45 0.30 0.20 0.42 0.19 - - - - - - |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.001]
- int6: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int5: tensor 0.003, feature 0.000, diff +0.003 [+0.001, +0.004]
- int4: tensor 0.003, feature 0.000, diff +0.003 [+0.001, +0.004]
- int3: tensor 0.004, feature 0.002, diff +0.003 [+0.001, +0.005]
- int2: tensor 0.015, feature 0.002, diff +0.013 [+0.009, +0.017]
- ternary: tensor 0.556, feature 0.034, diff +0.522 [+0.474, +0.570]
- binary: tensor 0.461, feature 0.013, diff +0.448 [+0.398, +0.501]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0264 / 0.001 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | -0.92 | -0.51 / +0.94 / +1.53 | -0.04 / +1.33 / +2.36 | -0.11 / 0.0028 / 0.00012 |
| binary_tensor | -0.89 | +0.22 / +1.65 / +2.26 | +1.96 / +1.72 / +2.84 | 0.069 / 0.012 / 0.00034 |
| int2_feature | -0.79 | +1.56 / +2.22 / +1.87 | +6.24 / +12.26 / +16.78 | 0.081 / 0.0026 / 8.4e-05 |
| int2_tensor | 0.13 | -0.44 / -0.33 / -0.07 | +0.88 / +3.79 / +7.27 | -0.16 / -0.0029 / -2e-05 |
| int3_feature | -0.12 | -0.20 / +0.15 / -0.01 | +0.37 / +0.54 / +0.73 | -0.014 / 0.0002 / -5e-07 |
| int3_tensor | -0.13 | -0.60 / -0.11 / -0.17 | -0.17 / +0.22 / +0.72 | -0.093 / -0.00028 / -1.5e-05 |
| int4_feature | 0.27 | -0.08 / +0.01 / -0.08 | +0.01 / +0.08 / +0.05 | -0.0042 / 1.1e-05 / -2.8e-06 |
| int4_tensor | 0.34 | -0.36 / -0.08 / -0.09 | -0.22 / +0.05 / +0.09 | -0.027 / -0.00011 / -3.7e-06 |
| int5_feature | 0.24 | -0.03 / +0.01 / -0.03 | +0.00 / +0.03 / -0.01 | -0.0014 / 1.7e-05 / -7.4e-07 |
| int5_tensor | 0.35 | -0.22 / -0.00 / -0.17 | -0.20 / +0.03 / -0.12 | -0.013 / -4.2e-07 / -5.6e-06 |
| int6_feature | 0.26 | -0.01 / +0.01 / -0.02 | -0.00 / +0.01 / -0.02 | -0.00034 / 1.2e-05 / -6.1e-07 |
| int6_tensor | 0.49 | -0.04 / +0.00 / -0.05 | -0.03 / +0.01 / -0.04 | -0.0019 / 2.7e-06 / -1.2e-06 |
| int8_feature | 0.75 | -0.00 / +0.01 / -0.12 | -0.00 / +0.01 / -0.12 | -4.3e-05 / 8.5e-06 / -3.3e-06 |
| int8_tensor | 0.68 | -0.02 / +0.01 / -0.12 | -0.02 / +0.01 / -0.12 | -0.00084 / 1.1e-05 / -3.4e-06 |
| ternary_feature | -0.79 | -0.01 / +4.68 / +4.34 | +1.83 / +5.32 / +6.17 | -0.0012 / 0.0056 / 0.00019 |
| ternary_tensor | -0.77 | +0.46 / +5.56 / +4.99 | +4.01 / +5.99 / +6.73 | 0.081 / 0.016 / 0.0004 |
