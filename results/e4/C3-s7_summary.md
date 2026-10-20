# E4 summary: C3-s7 (D12 rules)

Provenance: commit fcc4b79015b7850ef459bb420d751046cc1b0be1, account mdbinmonjurazmine, Tesla T4, torch 2.11.0+cu128, seed 7.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.001 | 0.001522 | n/a | nan |
| binary_feature | 0.0003 | 0.004163 | n/a | nan |
| binary_tensor | 0.0003 | 0.009442 | n/a | nan |
| int2_feature | 0.003 | 0.001528 | n/a | nan |
| int2_tensor | 0.0003 | 0.01498 | n/a | nan |
| int3_feature | 0.003 | 0.001828 | n/a | nan |
| int3_tensor | 0.001 | 0.00331 | n/a | nan |
| int4_feature | 0.001 | 0.001706 | n/a | nan |
| int4_tensor | 0.0003 | 0.002005 | n/a | nan |
| int5_feature | 0.001 | 0.001549 | n/a | nan |
| int5_tensor | 0.0003 | 0.001612 | n/a | nan |
| int6_feature | 0.0003 | 0.001539 | n/a | nan |
| int6_tensor | 0.001 | 0.001549 | n/a | nan |
| int8_feature | 0.001 | 0.001531 | n/a | nan |
| int8_tensor | 0.001 | 0.001531 | n/a | nan |
| ternary_feature | 0.003 | 0.001933 | n/a | nan |
| ternary_tensor | 0.0003 | 0.003918 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.2668, ternary 0.1486, rel. gap +0.80
- per-feature @1-S=1: binary 0.1729, ternary 0.09052, rel. gap +0.91

## H1: onset density per arm (D13: median over instances, drops and stays; m = 5)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 0.483 | 0.483 | 0.695 |
| binary_feature | 0.336 | 0.483 | 0.483 |
| binary_tensor | 0.695 | 0.695 | 0.695 |
| int2_feature | 0.483 | 0.483 | 0.695 |
| int2_tensor | 0.0127 | 0.0127 | 0.0264 |
| int3_feature | 0.483 | 0.483 | 0.695 |
| int3_tensor | 0.336 | 0.695 | 0.695 |
| int4_feature | 0.483 | 0.483 | 0.695 |
| int4_tensor | 0.336 | 0.483 | 0.695 |
| int5_feature | 0.483 | 0.483 | 0.695 |
| int5_tensor | 0.336 | 0.483 | 0.695 |
| int6_feature | 0.336 | 0.336 | 1 |
| int6_tensor | 0.483 | 0.483 | 0.695 |
| int8_feature | 0.483 | 0.483 | 0.695 |
| int8_tensor | 0.483 | 0.483 | 0.695 |
| ternary_feature | 0.483 | 0.483 | 0.695 |
| ternary_tensor | 1 | 0.483 | 0.483 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.93, CI [0.31, 0.93] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.17, CI [-0.09, 0.65] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.65, CI [0.65, 0.85] (0 undefined resamples)
- per-feature, count > m: rho = -0.39, CI [-0.88, -0.13] (178 undefined resamples)
- per-feature, D* < 0.95: rho = -0.39, CI [-0.88, -0.13] (148 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = 0.39, CI [-0.21, 0.85] (19 undefined resamples)

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | 0.77 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.09 0.29 0.45 0.40 - - - - - |
| binary_tensor | -0.98 | 0.57 0.57 0.57 0.57 0.57 0.51 0.48 0.45 0.41 0.32 0.09 0.04 0.01 0.00 0.00 - - - - - |
| int2_feature | 0.58 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.03 0.15 0.00 - - - - - |
| int2_tensor | 0.78 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.09 0.26 0.42 0.60 - - - - - |
| int3_feature | 0.78 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.02 0.03 0.03 0.10 - - - - - |
| int3_tensor | 0.77 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.03 0.07 0.15 0.10 - - - - - |
| int4_feature | nan | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 - - - - - |
| int4_tensor | 0.77 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.02 0.07 0.06 0.10 - - - - - |
| int5_feature | nan | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 - - - - - |
| int5_tensor | 0.41 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.04 0.00 0.00 - - - - - |
| int6_feature | nan | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 - - - - - |
| int6_tensor | 0.41 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.01 0.00 0.00 - - - - - |
| int8_feature | nan | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 - - - - - |
| int8_tensor | nan | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 - - - - - |
| ternary_feature | 0.79 | 0.01 0.01 0.01 0.03 0.01 0.03 0.01 0.02 0.01 0.02 0.04 0.19 0.41 0.70 0.60 - - - - - |
| ternary_tensor | -0.93 | 0.61 0.62 0.64 0.63 0.64 0.56 0.57 0.54 0.49 0.47 0.31 0.27 0.30 0.27 0.10 - - - - - |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int6: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.001]
- int5: tensor 0.002, feature 0.000, diff +0.002 [+0.000, +0.003]
- int4: tensor 0.003, feature 0.001, diff +0.002 [+0.000, +0.004]
- int3: tensor 0.004, feature 0.002, diff +0.002 [-0.000, +0.004]
- int2: tensor 0.014, feature 0.003, diff +0.012 [+0.008, +0.015]
- ternary: tensor 0.553, feature 0.038, diff +0.515 [+0.472, +0.562]
- binary: tensor 0.463, feature 0.015, diff +0.448 [+0.397, +0.500]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0264 / 0.001 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | -0.96 | -0.42 / +0.76 / +1.93 | +0.37 / +1.29 / +2.66 | -0.073 / 0.0022 / 0.00013 |
| binary_tensor | -0.91 | +0.53 / +1.63 / +2.08 | +2.46 / +1.68 / +2.61 | 0.14 / 0.012 / 0.00034 |
| int2_feature | -0.92 | +1.79 / +2.08 / +4.40 | +7.52 / +10.67 / +20.32 | 0.083 / 0.0024 / 0.00014 |
| int2_tensor | 0.33 | -0.53 / -0.62 / -0.54 | +0.89 / +1.36 / +3.27 | -0.19 / -0.0092 / -0.00031 |
| int3_feature | -0.28 | -0.38 / +0.31 / +0.11 | -0.08 / +0.78 / +0.79 | -0.034 / 0.0004 / 4.9e-06 |
| int3_tensor | -0.31 | -0.59 / -0.13 / -0.24 | -0.30 / +0.33 / +0.57 | -0.086 / -0.00031 / -2.2e-05 |
| int4_feature | 0.25 | -0.08 / -0.00 / -0.08 | +0.05 / +0.06 / +0.02 | -0.0039 / -2.5e-06 / -2.5e-06 |
| int4_tensor | 0.23 | -0.41 / -0.05 / -0.11 | -0.35 / +0.05 / +0.08 | -0.035 / -7.2e-05 / -4.8e-06 |
| int5_feature | -0.04 | -0.03 / +0.03 / +0.00 | -0.01 / +0.04 / +0.03 | -0.0013 / 3e-05 / 1e-07 |
| int5_tensor | 0.44 | -0.20 / -0.01 / -0.17 | -0.17 / +0.01 / -0.12 | -0.011 / -1.7e-05 / -5.7e-06 |
| int6_feature | 0.60 | -0.02 / +0.02 / -0.12 | -0.01 / +0.02 / -0.11 | -0.00073 / 2.7e-05 / -3.3e-06 |
| int6_tensor | -0.07 | -0.05 / +0.00 / -0.03 | -0.05 / +0.01 / -0.02 | -0.0027 / 5.2e-06 / -7.7e-07 |
| int8_feature | -0.22 | -0.00 / +0.03 / +0.02 | -0.00 / +0.03 / +0.03 | -5.2e-05 / 2.9e-05 / 5.8e-07 |
| int8_tensor | -0.19 | -0.00 / +0.02 / +0.02 | -0.00 / +0.03 / +0.03 | -0.0001 / 2.9e-05 / 6e-07 |
| ternary_feature | -0.63 | +0.21 / +4.05 / +2.11 | +2.68 / +4.39 / +2.76 | 0.019 / 0.0047 / 0.00018 |
| ternary_tensor | -0.75 | +0.74 / +5.22 / +4.83 | +5.03 / +5.37 / +6.51 | 0.11 / 0.016 / 0.00039 |
