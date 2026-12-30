# E4 summary: C2-s17 (D12 rules)

Provenance: commit 525485581b2e7a2978ca2a0e3bbbb9419cf71fa0, account <co-author>, Tesla T4, torch 2.11.0+cu128, seed 17.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.003 | 0.006281 | 1.00 [0.84, 1.00] | 5 |
| binary_feature | 0.003 | 0.01684 | 0.00 [0.00, 0.16] | 3 |
| binary_tensor | 0.003 | 0.02072 | 0.00 [0.00, 0.16] | 5 |
| int2_feature | 0.003 | 0.01608 | 0.00 [0.00, 0.16] | 4 |
| int2_tensor | 0.0003 | 0.03177 | 0.00 [0.00, 0.16] | 2 |
| int3_feature | 0.003 | 0.008344 | 0.85 [0.64, 0.95] | 5 |
| int3_tensor | 0.0003 | 0.01366 | 0.15 [0.05, 0.36] | 5 |
| int4_feature | 0.001 | 0.006849 | 0.95 [0.76, 0.99] | 5 |
| int4_tensor | 0.003 | 0.008454 | 0.90 [0.70, 0.97] | 5 |
| int5_feature | 0.003 | 0.006478 | 1.00 [0.84, 1.00] | 5 |
| int5_tensor | 0.001 | 0.006739 | 1.00 [0.84, 1.00] | 5 |
| int6_feature | 0.001 | 0.006328 | 0.95 [0.76, 0.99] | 5 |
| int6_tensor | 0.003 | 0.006384 | 1.00 [0.84, 1.00] | 5 |
| int8_feature | 0.003 | 0.006278 | 1.00 [0.84, 1.00] | 5 |
| int8_tensor | 0.003 | 0.006289 | 1.00 [0.84, 1.00] | 5 |
| ternary_feature | 0.0003 | 0.01608 | 0.00 [0.00, 0.16] | 4 |
| ternary_tensor | 0.0003 | 0.01659 | 0.00 [0.00, 0.16] | 4 |

## H3: observed b* (pentagon frac >= 0.5 at 1-S = 0.05) vs E3 prediction

- per-feature: observed b* = INT3; E3 predicted INT3.
- per-tensor: observed b* = INT4; E3 predicted INT4.

## H2: ternary geometry at 1-S <= 0.05 (cross / X / other)

- ternary_tensor @1-S=0.05: cross 16, X 2, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.0464: cross 14, X 5, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0316: cross 12, X 7, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0215: cross 17, X 2, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0147: cross 14, X 3, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.01: cross 11, X 8, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.00681: cross 11, X 5, other 4 of 20; cross+X = 0.80 [0.58, 0.92]
- ternary_tensor @1-S=0.00464: cross 10, X 3, other 7 of 20; cross+X = 0.65 [0.43, 0.82]
- ternary_tensor @1-S=0.00316: cross 7, X 4, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_tensor @1-S=0.00215: cross 7, X 4, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_tensor @1-S=0.00147: cross 4, X 3, other 13 of 20; cross+X = 0.35 [0.18, 0.57]
- ternary_tensor @1-S=0.001: cross 3, X 5, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.05: cross 8, X 3, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_feature @1-S=0.0464: cross 7, X 2, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.0316: cross 5, X 4, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.0215: cross 5, X 4, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.0147: cross 5, X 2, other 13 of 20; cross+X = 0.35 [0.18, 0.57]
- ternary_feature @1-S=0.01: cross 4, X 7, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_feature @1-S=0.00681: cross 2, X 4, other 14 of 20; cross+X = 0.30 [0.15, 0.52]
- ternary_feature @1-S=0.00464: cross 3, X 3, other 14 of 20; cross+X = 0.30 [0.15, 0.52]
- ternary_feature @1-S=0.00316: cross 4, X 3, other 13 of 20; cross+X = 0.35 [0.18, 0.57]
- ternary_feature @1-S=0.00215: cross 1, X 3, other 16 of 20; cross+X = 0.20 [0.08, 0.42]
- ternary_feature @1-S=0.00147: cross 1, X 3, other 16 of 20; cross+X = 0.20 [0.08, 0.42]
- ternary_feature @1-S=0.001: cross 1, X 3, other 16 of 20; cross+X = 0.20 [0.08, 0.42]

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 6.043e+07, ternary 0.2754, rel. gap +219457216.00
- per-tensor @1-S=0.05: binary 0.02405, ternary 0.01828, rel. gap +0.32
- per-feature @1-S=1: binary 0.25, ternary 0.2507, rel. gap -0.00
- per-feature @1-S=0.05: binary 0.0316, ternary 0.01754, rel. gap +0.80

## H1: onset density per arm (D13: median over instances, drops and stays; m = 2)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 0.681 | 0.681 | 1 |
| binary_feature | 0.681 | 0.681 | 1 |
| binary_tensor | 1 | 1 | 1 |
| int2_feature | 0.681 | 0.681 | 1 |
| int2_tensor | 0.00147 | 0.00215 | 0.316 |
| int3_feature | 1 | 0.681 | 1 |
| int3_tensor | 1 | 0.681 | 0.681 |
| int4_feature | 1 | 0.681 | 1 |
| int4_tensor | 1 | 0.681 | 0.681 |
| int5_feature | 1 | 0.681 | 1 |
| int5_tensor | 1 | 0.681 | 1 |
| int6_feature | 1 | 0.681 | 1 |
| int6_tensor | 1 | 0.681 | 1 |
| int8_feature | 0.681 | 0.681 | 1 |
| int8_tensor | 0.681 | 0.681 | 1 |
| ternary_feature | 1 | 0.681 | 0.681 |
| ternary_tensor | 1 | 0.464 | 0.464 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.17, CI [0.00, 0.65] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.65, CI [0.65, 0.85] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.93, CI [0.62, 0.93] (0 undefined resamples)
- per-feature, count > m: rho = 0.00, CI [-0.10, 0.65] (0 undefined resamples)
- per-feature, D* < 0.95: rho = nan, CI n/a (1000 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = nan, CI [0.13, 0.13] (930 undefined resamples)

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | -0.10 | 0.01 0.00 0.01 0.00 0.01 |
| binary_tensor | -0.67 | 0.01 0.01 0.01 0.01 0.01 |
| int2_feature | 0.45 | 0.00 0.00 0.00 0.00 0.00 |
| int2_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| int3_feature | 0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int3_tensor | -0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int4_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int4_tensor | 0.34 | 0.00 0.00 0.00 0.00 0.00 |
| int5_feature | -0.35 | 0.00 0.00 0.00 0.00 0.00 |
| int5_tensor | -0.35 | 0.00 0.00 0.00 0.00 0.00 |
| int6_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int6_tensor | -0.35 | 0.00 0.00 0.00 0.00 0.00 |
| int8_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int8_tensor | -0.35 | 0.00 0.00 0.00 0.00 0.00 |
| ternary_feature | -0.50 | 0.03 0.03 0.01 0.01 0.02 |
| ternary_tensor | -0.67 | 0.07 0.07 0.05 0.06 0.06 |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int6: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int5: tensor 0.001, feature 0.001, diff +0.000 [+0.000, +0.000]
- int4: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.003]
- int3: tensor 0.001, feature 0.001, diff +0.000 [-0.002, +0.002]
- int2: tensor 0.000, feature 0.001, diff -0.001 [-0.003, +0.000]
- ternary: tensor 0.064, feature 0.022, diff +0.042 [+0.028, +0.059]
- binary: tensor 0.010, feature 0.005, diff +0.006 [-0.002, +0.014]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0316 / 0.001 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | 0.75 | +0.02 / +0.15 / -0.39 | +0.44 / +0.31 / -0.33 | 0.0041 / 0.0016 / -0.00024 |
| binary_tensor | -0.24 | -1.00 / -0.16 / -0.12 | -1.00 / +0.17 / +0.23 | -6e+07 / -0.0024 / -5.4e-05 |
| int2_feature | -0.26 | +0.07 / +0.31 / +0.23 | +0.62 / +1.27 / +1.33 | 0.017 / 0.0034 / 7.5e-05 |
| int2_tensor | -0.25 | -0.53 / -0.40 / -0.35 | +0.11 / +1.23 / +1.45 | -0.35 / -0.013 / -0.0003 |
| int3_feature | -0.31 | +0.00 / +0.02 / +0.01 | +0.04 / +0.07 / +0.11 | 0.00095 / 8.6e-05 / 8.9e-07 |
| int3_tensor | 0.96 | -0.05 / -0.44 / -0.62 | +0.15 / -0.26 / -0.49 | -0.013 / -0.0048 / -0.00021 |
| int4_feature | 0.79 | -0.00 / +0.01 / -0.09 | +0.00 / +0.04 / -0.05 | -0.00018 / 7.1e-05 / -9.3e-06 |
| int4_tensor | 0.92 | -0.00 / -0.12 / -0.33 | +0.03 / -0.05 / -0.27 | -0.00076 / -0.00067 / -4.4e-05 |
| int5_feature | 0.86 | +0.00 / -0.01 / -0.10 | +0.00 / -0.00 / -0.08 | 8.5e-05 / -2.4e-05 / -8.6e-06 |
| int5_tensor | 0.94 | -0.00 / -0.03 / -0.10 | +0.00 / -0.01 / -0.08 | -0.0013 / -0.00014 / -9.3e-06 |
| int6_feature | 0.27 | +0.00 / +0.03 / -0.05 | +0.00 / +0.03 / -0.05 | 0.00015 / 0.00013 / -4.1e-06 |
| int6_tensor | 0.66 | -0.00 / +0.02 / -0.06 | +0.00 / +0.02 / -0.05 | -0.00017 / 7.4e-05 / -5.2e-06 |
| int8_feature | 0.52 | +0.00 / +0.03 / -0.06 | +0.00 / +0.03 / -0.06 | 0.0002 / 0.00012 / -5.2e-06 |
| int8_tensor | 0.42 | +0.00 / +0.02 / -0.07 | +0.00 / +0.03 / -0.07 | 0.00019 / 0.00011 / -6.1e-06 |
| ternary_feature | 0.08 | +0.05 / +0.38 / +0.17 | +0.53 / +0.96 / +0.71 | 0.013 / 0.0042 / 6.4e-05 |
| ternary_tensor | 0.31 | +0.06 / +0.27 / +0.00 | +0.98 / +0.86 / +0.49 | 0.016 / 0.0031 / 6.9e-07 |
