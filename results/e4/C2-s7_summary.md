# E4 summary: C2-s7 (D12 rules)

Provenance: commit ae76f06ce4295b2d31c401863e121121f6e02404, account mdbinmonjurazmine, Tesla T4, torch 2.11.0+cu128, seed 7.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.001 | 0.006215 | 0.85 [0.64, 0.95] | 5 |
| binary_feature | 0.003 | 0.0176 | 0.00 [0.00, 0.16] | 4 |
| binary_tensor | 0.0003 | 0.02126 | 0.00 [0.00, 0.16] | 5 |
| int2_feature | 0.001 | 0.01583 | 0.00 [0.00, 0.16] | 4 |
| int2_tensor | 0.0003 | 0.03176 | 0.00 [0.00, 0.16] | 2 |
| int3_feature | 0.001 | 0.008195 | 0.75 [0.53, 0.89] | 5 |
| int3_tensor | 0.003 | 0.01265 | 0.05 [0.01, 0.24] | 5 |
| int4_feature | 0.001 | 0.00677 | 0.95 [0.76, 0.99] | 5 |
| int4_tensor | 0.001 | 0.007764 | 0.90 [0.70, 0.97] | 5 |
| int5_feature | 0.003 | 0.006364 | 1.00 [0.84, 1.00] | 5 |
| int5_tensor | 0.003 | 0.006717 | 1.00 [0.84, 1.00] | 5 |
| int6_feature | 0.001 | 0.006241 | 0.85 [0.64, 0.95] | 5 |
| int6_tensor | 0.003 | 0.006322 | 1.00 [0.84, 1.00] | 5 |
| int8_feature | 0.001 | 0.006218 | 0.85 [0.64, 0.95] | 5 |
| int8_tensor | 0.001 | 0.00622 | 0.85 [0.64, 0.95] | 5 |
| ternary_feature | 0.003 | 0.01607 | 0.00 [0.00, 0.16] | 4.5 |
| ternary_tensor | 0.001 | 0.01648 | 0.00 [0.00, 0.16] | 4 |

## H3: observed b* (pentagon frac >= 0.5 at 1-S = 0.05) vs E3 prediction

- per-feature: observed b* = INT3; E3 predicted INT3.
- per-tensor: observed b* = INT4; E3 predicted INT4.

## H2: ternary geometry at 1-S <= 0.05 (cross / X / other)

- ternary_tensor @1-S=0.05: cross 10, X 8, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.0464: cross 14, X 4, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.0316: cross 13, X 6, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0215: cross 17, X 2, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0147: cross 10, X 6, other 4 of 20; cross+X = 0.80 [0.58, 0.92]
- ternary_tensor @1-S=0.01: cross 15, X 0, other 5 of 20; cross+X = 0.75 [0.53, 0.89]
- ternary_tensor @1-S=0.00681: cross 13, X 4, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.00464: cross 9, X 7, other 4 of 20; cross+X = 0.80 [0.58, 0.92]
- ternary_tensor @1-S=0.00316: cross 17, X 1, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.00215: cross 12, X 7, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.00147: cross 14, X 3, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.001: cross 11, X 6, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_feature @1-S=0.05: cross 6, X 3, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.0464: cross 13, X 1, other 6 of 20; cross+X = 0.70 [0.48, 0.85]
- ternary_feature @1-S=0.0316: cross 8, X 3, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_feature @1-S=0.0215: cross 9, X 1, other 10 of 20; cross+X = 0.50 [0.30, 0.70]
- ternary_feature @1-S=0.0147: cross 4, X 4, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.01: cross 8, X 1, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.00681: cross 6, X 3, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.00464: cross 6, X 5, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_feature @1-S=0.00316: cross 6, X 1, other 13 of 20; cross+X = 0.35 [0.18, 0.57]
- ternary_feature @1-S=0.00215: cross 8, X 4, other 8 of 20; cross+X = 0.60 [0.39, 0.78]
- ternary_feature @1-S=0.00147: cross 8, X 1, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.001: cross 5, X 6, other 9 of 20; cross+X = 0.55 [0.34, 0.74]

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.3257, ternary 0.2852, rel. gap +0.14
- per-tensor @1-S=0.05: binary 0.024, ternary 0.0184, rel. gap +0.30
- per-feature @1-S=1: binary 0.25, ternary 0.2498, rel. gap +0.00
- per-feature @1-S=0.05: binary 0.01767, ternary 0.01934, rel. gap -0.09

## H1: onset density per arm (D13: median over instances, drops and stays; m = 2)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 1 | 0.681 | 1 |
| binary_feature | 0.681 | 0.681 | 1 |
| binary_tensor | 1 | 0.681 | 0.681 |
| int2_feature | 1 | 0.681 | 1 |
| int2_tensor | 0.001 | 0.00215 | 0.316 |
| int3_feature | 1 | 0.681 | 1 |
| int3_tensor | 1 | 0.681 | 0.681 |
| int4_feature | 1 | 0.681 | 1 |
| int4_tensor | 1 | 0.681 | 1 |
| int5_feature | 1 | 0.681 | 1 |
| int5_tensor | 1 | 0.681 | 1 |
| int6_feature | 1 | 0.681 | 1 |
| int6_tensor | 1 | 0.681 | 1 |
| int8_feature | 1 | 0.681 | 1 |
| int8_tensor | 1 | 0.681 | 1 |
| ternary_feature | 1 | 0.681 | 1 |
| ternary_tensor | 1 | 0.681 | 0.681 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.65, CI [0.34, 0.65] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.65, CI [0.65, 0.85] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.85, CI [0.85, 0.94] (0 undefined resamples)
- per-feature, count > m: rho = nan, CI [-0.13, 0.65] (836 undefined resamples)
- per-feature, D* < 0.95: rho = nan, CI n/a (1000 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = nan, CI [0.13, 0.13] (997 undefined resamples)

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | -0.36 | 0.00 0.00 0.01 0.00 0.00 |
| binary_tensor | 0.10 | 0.02 0.01 0.01 0.01 0.02 |
| int2_feature | 0.34 | 0.00 0.00 0.00 0.00 0.00 |
| int2_tensor | -0.10 | 0.00 0.00 0.00 0.00 0.00 |
| int3_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int3_tensor | -0.10 | 0.00 0.00 0.01 0.00 0.00 |
| int4_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int4_tensor | 0.21 | 0.00 0.00 0.01 0.01 0.00 |
| int5_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int5_tensor | -0.35 | 0.00 0.00 0.00 0.00 0.00 |
| int6_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int6_tensor | 0.34 | 0.00 0.00 0.00 0.00 0.00 |
| int8_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int8_tensor | 0.00 | 0.00 0.00 0.00 0.00 0.00 |
| ternary_feature | 0.70 | 0.02 0.02 0.03 0.02 0.02 |
| ternary_tensor | 0.70 | 0.05 0.06 0.06 0.06 0.07 |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int6: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.003]
- int5: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int4: tensor 0.003, feature 0.000, diff +0.003 [+0.000, +0.007]
- int3: tensor 0.002, feature 0.000, diff +0.002 [+0.000, +0.005]
- int2: tensor 0.002, feature 0.001, diff +0.001 [-0.002, +0.003]
- ternary: tensor 0.061, feature 0.021, diff +0.041 [+0.024, +0.059]
- binary: tensor 0.012, feature 0.003, diff +0.009 [+0.001, +0.017]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0316 / 0.001 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | 0.62 | +0.03 / -0.38 / -0.23 | +0.70 / -0.30 / -0.11 | 0.0066 / -0.0077 / -0.0001 |
| binary_tensor | 0.62 | -0.12 / -0.16 / -0.11 | +1.28 / +0.17 / +0.27 | -0.041 / -0.0024 / -4.7e-05 |
| int2_feature | -0.15 | +0.09 / +0.31 / +0.21 | +0.85 / +1.28 / +1.36 | 0.022 / 0.0034 / 6.9e-05 |
| int2_tensor | -0.30 | -0.57 / -0.29 / -0.33 | +0.08 / +1.65 / +1.72 | -0.42 / -0.0077 / -0.00027 |
| int3_feature | -0.06 | +0.01 / +0.07 / -0.00 | +0.04 / +0.11 / +0.06 | 0.0015 / 0.00035 / -3.9e-07 |
| int3_tensor | 0.94 | -0.00 / -0.35 / -0.56 | +0.14 / -0.15 / -0.39 | -0.0011 / -0.0033 / -0.00018 |
| int4_feature | 0.71 | -0.00 / -0.02 / -0.07 | +0.00 / +0.00 / -0.03 | -0.00015 / -0.00012 / -6.5e-06 |
| int4_tensor | 0.95 | -0.01 / -0.17 / -0.33 | +0.03 / -0.12 / -0.27 | -0.0021 / -0.0011 / -4.5e-05 |
| int5_feature | 0.75 | -0.00 / -0.02 / -0.11 | +0.00 / -0.02 / -0.10 | -0.00013 / -0.0001 / -9.9e-06 |
| int5_tensor | 0.85 | -0.00 / -0.06 / -0.15 | +0.01 / -0.04 / -0.13 | -0.00044 / -0.0003 / -1.5e-05 |
| int6_feature | 0.47 | -0.00 / +0.01 / -0.05 | +0.00 / +0.01 / -0.04 | -0.00013 / 5.3e-05 / -3.8e-06 |
| int6_tensor | 0.72 | -0.00 / -0.01 / -0.07 | +0.00 / -0.00 / -0.06 | -0.00033 / -3.7e-05 / -6.3e-06 |
| int8_feature | 0.46 | -0.00 / +0.01 / -0.05 | -0.00 / +0.01 / -0.04 | -7.9e-05 / 5.5e-05 / -3.7e-06 |
| int8_tensor | 0.32 | -0.00 / +0.01 / -0.04 | -0.00 / +0.01 / -0.04 | -9.1e-05 / 5.6e-05 / -3.7e-06 |
| ternary_feature | -0.70 | +0.09 / +0.37 / +0.37 | +0.56 / +0.93 / +0.94 | 0.021 / 0.0041 / 0.00012 |
| ternary_tensor | -0.23 | +0.02 / +0.27 / +0.21 | +1.08 / +0.85 / +0.77 | 0.0054 / 0.0031 / 7.2e-05 |
