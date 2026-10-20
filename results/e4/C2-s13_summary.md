# E4 summary: C2-s13 (D12 rules)

Provenance: commit 81000bcc12dcb7b41d715a0692f05f5c972cee54, account <co-author>, Tesla T4, torch 2.11.0+cu128, seed 13.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.001 | 0.006243 | 1.00 [0.84, 1.00] | 5 |
| binary_feature | 0.003 | 0.0198 | 0.00 [0.00, 0.16] | 3 |
| binary_tensor | 0.003 | 0.01865 | 0.00 [0.00, 0.16] | 5 |
| int2_feature | 0.003 | 0.01597 | 0.00 [0.00, 0.16] | 4 |
| int2_tensor | 0.0003 | 0.031 | 0.00 [0.00, 0.16] | 2 |
| int3_feature | 0.001 | 0.00856 | 0.85 [0.64, 0.95] | 5 |
| int3_tensor | 0.001 | 0.01432 | 0.20 [0.08, 0.42] | 5 |
| int4_feature | 0.001 | 0.006941 | 1.00 [0.84, 1.00] | 5 |
| int4_tensor | 0.003 | 0.008286 | 0.90 [0.70, 0.97] | 5 |
| int5_feature | 0.001 | 0.006437 | 1.00 [0.84, 1.00] | 5 |
| int5_tensor | 0.001 | 0.006798 | 1.00 [0.84, 1.00] | 5 |
| int6_feature | 0.001 | 0.00627 | 0.95 [0.76, 0.99] | 5 |
| int6_tensor | 0.0003 | 0.00632 | 0.95 [0.76, 0.99] | 5 |
| int8_feature | 0.001 | 0.006245 | 1.00 [0.84, 1.00] | 5 |
| int8_tensor | 0.001 | 0.006247 | 1.00 [0.84, 1.00] | 5 |
| ternary_feature | 0.0003 | 0.01601 | 0.00 [0.00, 0.16] | 5 |
| ternary_tensor | 0.001 | 0.01672 | 0.00 [0.00, 0.16] | 4 |

## H3: observed b* (pentagon frac >= 0.5 at 1-S = 0.05) vs E3 prediction

- per-feature: observed b* = INT3; E3 predicted INT3.
- per-tensor: observed b* = INT4; E3 predicted INT4.

## H2: ternary geometry at 1-S <= 0.05 (cross / X / other)

- ternary_tensor @1-S=0.05: cross 16, X 2, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.0464: cross 12, X 6, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.0316: cross 13, X 4, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.0215: cross 14, X 5, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0147: cross 9, X 8, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.01: cross 14, X 2, other 4 of 20; cross+X = 0.80 [0.58, 0.92]
- ternary_tensor @1-S=0.00681: cross 15, X 3, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.00464: cross 13, X 6, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.00316: cross 15, X 3, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.00215: cross 16, X 3, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.00147: cross 16, X 3, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.001: cross 15, X 3, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_feature @1-S=0.05: cross 4, X 4, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.0464: cross 4, X 4, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.0316: cross 7, X 3, other 10 of 20; cross+X = 0.50 [0.30, 0.70]
- ternary_feature @1-S=0.0215: cross 3, X 2, other 15 of 20; cross+X = 0.25 [0.11, 0.47]
- ternary_feature @1-S=0.0147: cross 2, X 2, other 16 of 20; cross+X = 0.20 [0.08, 0.42]
- ternary_feature @1-S=0.01: cross 4, X 4, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.00681: cross 4, X 4, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.00464: cross 4, X 5, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.00316: cross 2, X 2, other 16 of 20; cross+X = 0.20 [0.08, 0.42]
- ternary_feature @1-S=0.00215: cross 3, X 4, other 13 of 20; cross+X = 0.35 [0.18, 0.57]
- ternary_feature @1-S=0.00147: cross 1, X 4, other 15 of 20; cross+X = 0.25 [0.11, 0.47]
- ternary_feature @1-S=0.001: cross 0, X 4, other 16 of 20; cross+X = 0.20 [0.08, 0.42]

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 7.729e+07, ternary 0.2507, rel. gap +308332640.00
- per-tensor @1-S=0.05: binary 0.02461, ternary 0.01843, rel. gap +0.34
- per-feature @1-S=1: binary 0.2502, ternary 0.2514, rel. gap -0.00
- per-feature @1-S=0.05: binary 0.03145, ternary 0.01784, rel. gap +0.76

## H1: onset density per arm (D13: median over instances, drops and stays; m = 2)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 1 | 0.681 | 1 |
| binary_feature | 0.681 | 0.681 | 1 |
| binary_tensor | 1 | 1 | 1 |
| int2_feature | 0.681 | 0.681 | 1 |
| int2_tensor | 0 | 0 | 0.00681 |
| int3_feature | 1 | 0.681 | 1 |
| int3_tensor | 1 | 0.464 | 0.681 |
| int4_feature | 1 | 0.681 | 1 |
| int4_tensor | 1 | 0.681 | 0.681 |
| int5_feature | 1 | 0.681 | 1 |
| int5_tensor | 1 | 0.681 | 1 |
| int6_feature | 1 | 0.681 | 1 |
| int6_tensor | 1 | 0.681 | 1 |
| int8_feature | 1 | 0.681 | 1 |
| int8_tensor | 1 | 0.681 | 1 |
| ternary_feature | 1 | 0.681 | 0.681 |
| ternary_tensor | 1 | 0.681 | 1 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.65, CI [0.17, 0.65] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.85, CI [0.65, 0.85] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.93, CI [0.68, 0.97] (0 undefined resamples)
- per-feature, count > m: rho = 0.65, CI [0.00, 0.65] (43 undefined resamples)
- per-feature, D* < 0.95: rho = nan, CI n/a (1000 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = nan, CI [0.13, 0.39] (673 undefined resamples)

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | -0.15 | 0.00 0.01 0.00 0.00 0.01 |
| binary_tensor | -0.80 | 0.02 0.01 0.01 0.01 0.01 |
| int2_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int2_tensor | -0.78 | 0.00 0.00 0.00 0.00 0.00 |
| int3_feature | -0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int3_tensor | -0.89 | 0.01 0.00 0.00 0.00 0.00 |
| int4_feature | -0.35 | 0.00 0.00 0.00 0.00 0.00 |
| int4_tensor | -0.78 | 0.00 0.00 0.00 0.00 0.00 |
| int5_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int5_tensor | -0.78 | 0.00 0.00 0.00 0.00 0.00 |
| int6_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int6_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| int8_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int8_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| ternary_feature | -0.20 | 0.02 0.02 0.02 0.01 0.02 |
| ternary_tensor | 0.20 | 0.07 0.07 0.06 0.07 0.07 |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int6: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int5: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.003]
- int4: tensor 0.001, feature 0.001, diff +0.001 [+0.000, +0.002]
- int3: tensor 0.002, feature 0.001, diff +0.001 [+0.000, +0.003]
- int2: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.003]
- ternary: tensor 0.066, feature 0.019, diff +0.047 [+0.028, +0.065]
- binary: tensor 0.013, feature 0.003, diff +0.010 [+0.002, +0.019]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0316 / 0.001 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | 0.70 | +0.03 / -0.39 / -0.40 | +0.56 / -0.30 / -0.32 | 0.0071 / -0.0079 / -0.00024 |
| binary_tensor | 0.07 | -1.00 / -0.16 / -0.22 | -1.00 / +0.18 / +0.10 | -7.7e+07 / -0.0024 / -0.00011 |
| int2_feature | 0.01 | +0.09 / +0.33 / +0.21 | +0.55 / +1.28 / +1.33 | 0.022 / 0.0035 / 6.9e-05 |
| int2_tensor | -0.32 | -0.57 / -0.29 / -0.44 | -0.06 / +1.67 / +1.27 | -0.37 / -0.0077 / -0.00044 |
| int3_feature | -0.23 | +0.01 / -0.02 / -0.24 | +0.10 / +0.01 / -0.19 | 0.002 / -0.00013 / -3.3e-05 |
| int3_tensor | 0.96 | -0.01 / -0.43 / -0.62 | +0.13 / -0.31 / -0.43 | -0.0031 / -0.0049 / -0.00022 |
| int4_feature | 0.71 | -0.00 / -0.04 / -0.09 | +0.01 / -0.01 / -0.07 | -0.00066 / -0.00021 / -9e-06 |
| int4_tensor | 0.89 | -0.01 / -0.18 / -0.26 | +0.04 / -0.12 / -0.15 | -0.0014 / -0.0011 / -3.3e-05 |
| int5_feature | 0.67 | -0.00 / -0.01 / -0.07 | +0.00 / -0.00 / -0.06 | -0.00022 / -2.9e-05 / -6.1e-06 |
| int5_tensor | 0.77 | -0.00 / -0.04 / -0.13 | +0.00 / -0.02 / -0.08 | -0.00075 / -0.0002 / -1.2e-05 |
| int6_feature | 0.62 | -0.00 / +0.00 / -0.04 | -0.00 / +0.00 / -0.04 | -0.00016 / 9.4e-06 / -3.3e-06 |
| int6_tensor | 0.72 | -0.00 / -0.01 / -0.09 | -0.00 / -0.00 / -0.08 | -0.0005 / -2.6e-05 / -7.6e-06 |
| int8_feature | 0.51 | +0.00 / +0.00 / -0.03 | +0.00 / +0.00 / -0.03 | 6.9e-05 / 1.1e-05 / -2.5e-06 |
| int8_tensor | 0.53 | -0.00 / +0.00 / -0.03 | -0.00 / +0.01 / -0.03 | -5.9e-05 / 1.5e-05 / -2.2e-06 |
| ternary_feature | 0.04 | +0.08 / +0.35 / -0.04 | +0.81 / +0.91 / +0.40 | 0.019 / 0.0039 / -1.6e-05 |
| ternary_tensor | -0.18 | +0.17 / +0.27 / +0.22 | +1.29 / +0.86 / +0.81 | 0.042 / 0.0031 / 7.3e-05 |
