# E4 summary: C2 (D12 rules)

Provenance: commit 3356e80e18cc981a107e72de96bfd2649baef937, account mdbinmonjurazmine, Tesla T4, torch 2.11.0+cu128, seed 2.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.003 | 0.006242 | 1.00 [0.84, 1.00] | 5 |
| binary_feature | 0.003 | 0.01764 | 0.00 [0.00, 0.16] | 3.5 |
| binary_tensor | 0.0003 | 0.01967 | 0.00 [0.00, 0.16] | 5 |
| int2_feature | 0.003 | 0.01581 | 0.00 [0.00, 0.16] | 4 |
| int2_tensor | 0.0003 | 0.03111 | 0.00 [0.00, 0.16] | 2.5 |
| int3_feature | 0.003 | 0.008494 | 0.80 [0.58, 0.92] | 5 |
| int3_tensor | 0.003 | 0.01402 | 0.20 [0.08, 0.42] | 5 |
| int4_feature | 0.001 | 0.006814 | 1.00 [0.84, 1.00] | 5 |
| int4_tensor | 0.0003 | 0.00806 | 0.80 [0.58, 0.92] | 5 |
| int5_feature | 0.001 | 0.006342 | 0.90 [0.70, 0.97] | 5 |
| int5_tensor | 0.001 | 0.006604 | 1.00 [0.84, 1.00] | 5 |
| int6_feature | 0.003 | 0.006267 | 1.00 [0.84, 1.00] | 5 |
| int6_tensor | 0.001 | 0.006372 | 0.95 [0.76, 0.99] | 5 |
| int8_feature | 0.003 | 0.006243 | 1.00 [0.84, 1.00] | 5 |
| int8_tensor | 0.001 | 0.006241 | 0.90 [0.70, 0.97] | 5 |
| ternary_feature | 0.001 | 0.01576 | 0.00 [0.00, 0.16] | 4 |
| ternary_tensor | 0.001 | 0.01661 | 0.00 [0.00, 0.16] | 4 |

## H3: observed b* (pentagon frac >= 0.5 at 1-S = 0.05) vs E3 prediction

- per-feature: observed b* = INT3; E3 predicted INT3.
- per-tensor: observed b* = INT4; E3 predicted INT4.

## H2: ternary geometry at 1-S <= 0.05 (cross / X / other)

- ternary_tensor @1-S=0.05: cross 17, X 2, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0464: cross 9, X 8, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.0316: cross 17, X 2, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0215: cross 16, X 2, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.0147: cross 11, X 6, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.01: cross 15, X 3, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.00681: cross 16, X 2, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.00464: cross 11, X 7, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.00316: cross 11, X 3, other 6 of 20; cross+X = 0.70 [0.48, 0.85]
- ternary_tensor @1-S=0.00215: cross 11, X 5, other 4 of 20; cross+X = 0.80 [0.58, 0.92]
- ternary_tensor @1-S=0.00147: cross 10, X 8, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.001: cross 11, X 7, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_feature @1-S=0.05: cross 9, X 1, other 10 of 20; cross+X = 0.50 [0.30, 0.70]
- ternary_feature @1-S=0.0464: cross 6, X 4, other 10 of 20; cross+X = 0.50 [0.30, 0.70]
- ternary_feature @1-S=0.0316: cross 11, X 2, other 7 of 20; cross+X = 0.65 [0.43, 0.82]
- ternary_feature @1-S=0.0215: cross 7, X 2, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.0147: cross 4, X 5, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.01: cross 10, X 4, other 6 of 20; cross+X = 0.70 [0.48, 0.85]
- ternary_feature @1-S=0.00681: cross 9, X 3, other 8 of 20; cross+X = 0.60 [0.39, 0.78]
- ternary_feature @1-S=0.00464: cross 4, X 4, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.00316: cross 8, X 6, other 6 of 20; cross+X = 0.70 [0.48, 0.85]
- ternary_feature @1-S=0.00215: cross 6, X 3, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.00147: cross 3, X 5, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.001: cross 5, X 3, other 12 of 20; cross+X = 0.40 [0.22, 0.61]

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.2881, ternary 0.2511, rel. gap +0.15
- per-tensor @1-S=0.05: binary 0.02477, ternary 0.0184, rel. gap +0.35
- per-feature @1-S=1: binary 0.2499, ternary 0.25, rel. gap -0.00
- per-feature @1-S=0.05: binary 0.02436, ternary 0.01756, rel. gap +0.39

## H1: onset density per arm (D13: median over instances, drops and stays; m = 2)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 0.681 | 0.681 | 1 |
| binary_feature | 0.681 | 0.681 | 1 |
| binary_tensor | 1 | 0.681 | 0.681 |
| int2_feature | 0.681 | 0.681 | 1 |
| int2_tensor | 0.00147 | 0.00147 | 0.316 |
| int3_feature | 1 | 0.681 | 1 |
| int3_tensor | 1 | 0.681 | 0.681 |
| int4_feature | 1 | 0.681 | 1 |
| int4_tensor | 1 | 0.681 | 0.681 |
| int5_feature | 1 | 0.681 | 1 |
| int5_tensor | 1 | 0.681 | 1 |
| int6_feature | 0.681 | 0.681 | 1 |
| int6_tensor | 1 | 0.681 | 1 |
| int8_feature | 0.681 | 0.681 | 1 |
| int8_tensor | 1 | 0.681 | 1 |
| ternary_feature | 1 | 0.681 | 1 |
| ternary_tensor | 1 | 0.464 | 0.681 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.65, CI [0.17, 0.65] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.65, CI [0.65, 0.85] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.93, CI [0.77, 0.93] (0 undefined resamples)
- per-feature, count > m: rho = -0.29, CI [-0.29, 0.65] (0 undefined resamples)
- per-feature, D* < 0.95: rho = nan, CI n/a (1000 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = nan, CI [0.13, 0.13] (992 undefined resamples)

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | 0.90 | 0.00 0.00 0.00 0.00 0.01 |
| binary_tensor | 0.56 | 0.01 0.01 0.02 0.01 0.01 |
| int2_feature | 0.11 | 0.00 0.00 0.00 0.00 0.00 |
| int2_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| int3_feature | -0.35 | 0.00 0.00 0.00 0.00 0.00 |
| int3_tensor | 0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int4_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int4_tensor | 0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int5_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int5_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| int6_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int6_tensor | 0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int8_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int8_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| ternary_feature | -0.10 | 0.02 0.02 0.03 0.01 0.02 |
| ternary_tensor | -0.50 | 0.06 0.07 0.08 0.06 0.06 |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int6: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int5: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int4: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int3: tensor 0.001, feature 0.001, diff +0.000 [-0.002, +0.002]
- int2: tensor 0.000, feature 0.001, diff -0.001 [-0.003, +0.000]
- ternary: tensor 0.068, feature 0.021, diff +0.047 [+0.029, +0.066]
- binary: tensor 0.009, feature 0.004, diff +0.004 [-0.003, +0.012]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0316 / 0.001 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | 0.84 | +0.04 / -0.38 / -0.40 | +0.64 / -0.30 / -0.33 | 0.01 / -0.0077 / -0.00024 |
| binary_tensor | 0.52 | -0.05 / -0.17 / -0.15 | +1.64 / +0.16 / +0.19 | -0.014 / -0.0026 / -6.8e-05 |
| int2_feature | -0.16 | +0.04 / +0.33 / +0.21 | +0.30 / +1.36 / +1.35 | 0.01 / 0.0035 / 6.8e-05 |
| int2_tensor | -0.37 | -0.52 / -0.40 / -0.19 | +0.08 / +1.22 / +2.25 | -0.3 / -0.012 / -0.00013 |
| int3_feature | -0.23 | +0.00 / +0.03 / +0.02 | +0.03 / +0.10 / +0.10 | 0.00055 / 0.00015 / 2.4e-06 |
| int3_tensor | 0.95 | -0.00 / -0.42 / -0.59 | +0.19 / -0.27 / -0.46 | -0.0011 / -0.0046 / -0.0002 |
| int4_feature | 0.69 | +0.00 / -0.01 / -0.15 | +0.01 / +0.02 / -0.12 | 0.00016 / -3.9e-05 / -1.5e-05 |
| int4_tensor | 0.93 | -0.01 / -0.13 / -0.38 | +0.02 / -0.07 / -0.27 | -0.0033 / -0.00076 / -5.2e-05 |
| int5_feature | 0.60 | -0.00 / -0.00 / -0.07 | +0.00 / +0.00 / -0.06 | -1e-05 / -1.6e-05 / -6.1e-06 |
| int5_tensor | 0.88 | -0.00 / -0.06 / -0.12 | +0.00 / -0.03 / -0.08 | -0.0012 / -0.00028 / -1.1e-05 |
| int6_feature | 0.61 | -0.00 / +0.01 / -0.06 | -0.00 / +0.01 / -0.06 | -0.00024 / 3.3e-05 / -5e-06 |
| int6_tensor | 0.56 | -0.00 / -0.01 / -0.04 | +0.00 / +0.00 / -0.03 | -0.00045 / -2.6e-05 / -3.7e-06 |
| int8_feature | 0.51 | -0.00 / +0.01 / -0.06 | -0.00 / +0.01 / -0.06 | -1.9e-05 / 2.6e-05 / -4.9e-06 |
| int8_tensor | 0.21 | -0.00 / +0.01 / -0.04 | -0.00 / +0.01 / -0.04 | -0.00019 / 3.1e-05 / -3.1e-06 |
| ternary_feature | -0.53 | +0.10 / +0.41 / +0.39 | +1.01 / +0.99 / +1.02 | 0.025 / 0.0043 / 0.00012 |
| ternary_tensor | -0.31 | +0.15 / +0.27 / +0.26 | +1.44 / +0.85 / +0.87 | 0.039 / 0.0031 / 8.8e-05 |
