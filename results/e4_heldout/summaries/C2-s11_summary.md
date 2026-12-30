# E4 summary: C2-s11 (D12 rules)

Provenance: commit 81000bcc12dcb7b41d715a0692f05f5c972cee54, account <co-author>, Tesla T4, torch 2.11.0+cu128, seed 11.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.0003 | 0.006216 | 0.75 [0.53, 0.89] | 5 |
| binary_feature | 0.003 | 0.01743 | 0.00 [0.00, 0.16] | 3 |
| binary_tensor | 0.0003 | 0.02165 | 0.00 [0.00, 0.16] | 5 |
| int2_feature | 0.0003 | 0.01594 | 0.00 [0.00, 0.16] | 4 |
| int2_tensor | 0.0003 | 0.0322 | 0.00 [0.00, 0.16] | 2 |
| int3_feature | 0.0003 | 0.008337 | 0.40 [0.22, 0.61] | 5 |
| int3_tensor | 0.0003 | 0.01388 | 0.35 [0.18, 0.57] | 5 |
| int4_feature | 0.001 | 0.006914 | 0.85 [0.64, 0.95] | 5 |
| int4_tensor | 0.001 | 0.007812 | 0.90 [0.70, 0.97] | 5 |
| int5_feature | 0.001 | 0.00635 | 0.95 [0.76, 0.99] | 5 |
| int5_tensor | 0.003 | 0.006745 | 1.00 [0.84, 1.00] | 5 |
| int6_feature | 0.003 | 0.006251 | 1.00 [0.84, 1.00] | 5 |
| int6_tensor | 0.001 | 0.006326 | 1.00 [0.84, 1.00] | 5 |
| int8_feature | 0.001 | 0.006244 | 0.80 [0.58, 0.92] | 5 |
| int8_tensor | 0.0003 | 0.006216 | 0.75 [0.53, 0.89] | 5 |
| ternary_feature | 0.001 | 0.01599 | 0.00 [0.00, 0.16] | 4 |
| ternary_tensor | 0.001 | 0.01647 | 0.00 [0.00, 0.16] | 4 |

## H3: observed b* (pentagon frac >= 0.5 at 1-S = 0.05) vs E3 prediction

- per-feature: observed b* = INT4; E3 predicted INT3.
- per-tensor: observed b* = INT4; E3 predicted INT4.

## H2: ternary geometry at 1-S <= 0.05 (cross / X / other)

- ternary_tensor @1-S=0.05: cross 11, X 8, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0464: cross 16, X 4, other 0 of 20; cross+X = 1.00 [0.84, 1.00]
- ternary_tensor @1-S=0.0316: cross 15, X 4, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0215: cross 14, X 3, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.0147: cross 15, X 3, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.01: cross 13, X 3, other 4 of 20; cross+X = 0.80 [0.58, 0.92]
- ternary_tensor @1-S=0.00681: cross 12, X 7, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.00464: cross 13, X 5, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.00316: cross 16, X 1, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.00215: cross 13, X 7, other 0 of 20; cross+X = 1.00 [0.84, 1.00]
- ternary_tensor @1-S=0.00147: cross 14, X 5, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.001: cross 15, X 5, other 0 of 20; cross+X = 1.00 [0.84, 1.00]
- ternary_feature @1-S=0.05: cross 7, X 4, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_feature @1-S=0.0464: cross 6, X 6, other 8 of 20; cross+X = 0.60 [0.39, 0.78]
- ternary_feature @1-S=0.0316: cross 6, X 2, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.0215: cross 6, X 6, other 8 of 20; cross+X = 0.60 [0.39, 0.78]
- ternary_feature @1-S=0.0147: cross 3, X 4, other 13 of 20; cross+X = 0.35 [0.18, 0.57]
- ternary_feature @1-S=0.01: cross 8, X 4, other 8 of 20; cross+X = 0.60 [0.39, 0.78]
- ternary_feature @1-S=0.00681: cross 3, X 7, other 10 of 20; cross+X = 0.50 [0.30, 0.70]
- ternary_feature @1-S=0.00464: cross 6, X 5, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_feature @1-S=0.00316: cross 7, X 4, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_feature @1-S=0.00215: cross 6, X 5, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_feature @1-S=0.00147: cross 5, X 3, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.001: cross 3, X 4, other 13 of 20; cross+X = 0.35 [0.18, 0.57]

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.3094, ternary 0.2501, rel. gap +0.24
- per-tensor @1-S=0.05: binary 0.02398, ternary 0.01834, rel. gap +0.31
- per-feature @1-S=1: binary 0.2499, ternary 0.2499, rel. gap -0.00
- per-feature @1-S=0.05: binary 0.03171, ternary 0.01754, rel. gap +0.81

## H1: onset density per arm (D13: median over instances, drops and stays; m = 2)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 1 | 0.681 | 1 |
| binary_feature | 0.681 | 0.681 | 1 |
| binary_tensor | 1 | 0.681 | 0.681 |
| int2_feature | 1 | 0.681 | 0.681 |
| int2_tensor | 0 | 0.0215 | 0.316 |
| int3_feature | 1 | 0.681 | 0.681 |
| int3_tensor | 1 | 0.681 | 0.681 |
| int4_feature | 1 | 0.681 | 0.681 |
| int4_tensor | 1 | 0.681 | 0.681 |
| int5_feature | 1 | 0.681 | 1 |
| int5_tensor | 1 | 0.681 | 1 |
| int6_feature | 0.681 | 0.681 | 1 |
| int6_tensor | 1 | 0.681 | 1 |
| int8_feature | 1 | 0.681 | 1 |
| int8_tensor | 1 | 0.681 | 1 |
| ternary_feature | 1 | 0.681 | 1 |
| ternary_tensor | 1 | 0.464 | 1 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.65, CI [0.65, 0.65] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.65, CI [0.65, 0.65] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.93, CI [0.85, 0.93] (0 undefined resamples)
- per-feature, count > m: rho = -0.39, CI [-0.83, -0.39] (36 undefined resamples)
- per-feature, D* < 0.95: rho = nan, CI [0.65, 0.65] (863 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = 0.88, CI [0.39, 0.88] (7 undefined resamples)

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | 0.10 | 0.00 0.00 0.00 0.00 0.00 |
| binary_tensor | 0.30 | 0.01 0.01 0.02 0.02 0.01 |
| int2_feature | 0.89 | 0.00 0.00 0.00 0.00 0.00 |
| int2_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| int3_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int3_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| int4_feature | 0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int4_tensor | 0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int5_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int5_tensor | 0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int6_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int6_tensor | 0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int8_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int8_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| ternary_feature | -0.60 | 0.02 0.02 0.02 0.02 0.02 |
| ternary_tensor | -0.30 | 0.06 0.05 0.05 0.06 0.04 |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int6: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int5: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int4: tensor 0.001, feature 0.001, diff +0.000 [+0.000, +0.000]
- int3: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int2: tensor 0.000, feature 0.001, diff -0.001 [-0.003, +0.000]
- ternary: tensor 0.052, feature 0.018, diff +0.034 [+0.020, +0.051]
- binary: tensor 0.015, feature 0.003, diff +0.012 [+0.003, +0.022]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0316 / 0.001 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | 0.66 | +0.04 / -0.38 / -0.37 | +0.60 / -0.29 / -0.30 | 0.0095 / -0.0075 / -0.00023 |
| binary_tensor | 0.52 | -0.05 / -0.15 / -0.07 | +1.56 / +0.18 / +0.28 | -0.015 / -0.0023 / -3.2e-05 |
| int2_feature | 0.08 | +0.01 / +0.34 / +0.14 | +0.20 / +1.35 / +1.13 | 0.003 / 0.0036 / 4.7e-05 |
| int2_tensor | -0.36 | -0.32 / -0.40 / -0.46 | +0.61 / +1.22 / +1.14 | -0.13 / -0.013 / -0.00044 |
| int3_feature | 0.30 | -0.00 / +0.06 / -0.38 | +0.02 / +0.14 / -0.33 | -0.0012 / 0.00031 / -6.6e-05 |
| int3_tensor | 0.95 | -0.04 / -0.43 / -0.59 | +0.07 / -0.27 / -0.45 | -0.011 / -0.0048 / -0.0002 |
| int4_feature | 0.55 | -0.00 / -0.05 / -0.11 | +0.00 / -0.03 / -0.09 | -0.00025 / -0.00025 / -1.2e-05 |
| int4_tensor | 0.95 | -0.01 / -0.23 / -0.29 | +0.04 / -0.16 / -0.21 | -0.002 / -0.0014 / -3.6e-05 |
| int5_feature | 0.25 | -0.00 / -0.02 / -0.03 | +0.00 / -0.02 / -0.02 | -0.00033 / -0.00011 / -2.6e-06 |
| int5_tensor | 0.92 | +0.00 / -0.04 / -0.07 | +0.01 / -0.02 / -0.06 | 0.0001 / -0.00021 / -6.9e-06 |
| int6_feature | 0.51 | +0.00 / -0.01 / -0.04 | +0.00 / -0.01 / -0.04 | 2.5e-05 / -2.7e-05 / -3.8e-06 |
| int6_tensor | 0.34 | -0.00 / -0.01 / -0.03 | +0.00 / -0.00 / -0.01 | -0.00019 / -2.3e-05 / -2.4e-06 |
| int8_feature | -0.03 | +0.00 / +0.00 / -0.01 | +0.00 / +0.00 / -0.01 | 4.4e-05 / 9.8e-06 / -1.2e-06 |
| int8_tensor | 0.22 | +0.00 / +0.00 / -0.05 | +0.00 / +0.00 / -0.05 | 4.6e-05 / 8.4e-06 / -4.4e-06 |
| ternary_feature | -0.48 | +0.12 / +0.28 / +0.34 | +1.02 / +0.82 / +0.97 | 0.03 / 0.0033 / 0.00012 |
| ternary_tensor | -0.61 | +0.17 / +0.25 / +0.32 | +1.58 / +0.83 / +0.95 | 0.043 / 0.0028 / 0.00011 |
