# E4 summary: C2-s19 (D12 rules)

Provenance: commit 525485581b2e7a2978ca2a0e3bbbb9419cf71fa0, account <co-author>, Tesla T4, torch 2.11.0+cu128, seed 19.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.003 | 0.006208 | 1.00 [0.84, 1.00] | 5 |
| binary_feature | 0.003 | 0.01657 | 0.00 [0.00, 0.16] | 3.5 |
| binary_tensor | 0.003 | 0.01946 | 0.00 [0.00, 0.16] | 5 |
| int2_feature | 0.003 | 0.01586 | 0.00 [0.00, 0.16] | 4 |
| int2_tensor | 0.0003 | 0.03196 | 0.00 [0.00, 0.16] | 2 |
| int3_feature | 0.001 | 0.007943 | 0.80 [0.58, 0.92] | 5 |
| int3_tensor | 0.003 | 0.01456 | 0.30 [0.15, 0.52] | 5 |
| int4_feature | 0.003 | 0.00687 | 1.00 [0.84, 1.00] | 5 |
| int4_tensor | 0.001 | 0.008218 | 0.90 [0.70, 0.97] | 5 |
| int5_feature | 0.001 | 0.006388 | 0.95 [0.76, 0.99] | 5 |
| int5_tensor | 0.003 | 0.006712 | 1.00 [0.84, 1.00] | 5 |
| int6_feature | 0.003 | 0.006222 | 1.00 [0.84, 1.00] | 5 |
| int6_tensor | 0.003 | 0.00635 | 1.00 [0.84, 1.00] | 5 |
| int8_feature | 0.003 | 0.00621 | 1.00 [0.84, 1.00] | 5 |
| int8_tensor | 0.001 | 0.006235 | 0.95 [0.76, 0.99] | 5 |
| ternary_feature | 0.001 | 0.0158 | 0.00 [0.00, 0.16] | 4 |
| ternary_tensor | 0.003 | 0.01668 | 0.00 [0.00, 0.16] | 4 |

## H3: observed b* (pentagon frac >= 0.5 at 1-S = 0.05) vs E3 prediction

- per-feature: observed b* = INT3; E3 predicted INT3.
- per-tensor: observed b* = INT4; E3 predicted INT4.

## H2: ternary geometry at 1-S <= 0.05 (cross / X / other)

- ternary_tensor @1-S=0.05: cross 11, X 7, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.0464: cross 11, X 8, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0316: cross 12, X 4, other 4 of 20; cross+X = 0.80 [0.58, 0.92]
- ternary_tensor @1-S=0.0215: cross 16, X 3, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.0147: cross 15, X 3, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.01: cross 14, X 3, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.00681: cross 14, X 4, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.00464: cross 14, X 5, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_tensor @1-S=0.00316: cross 14, X 3, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.00215: cross 13, X 5, other 2 of 20; cross+X = 0.90 [0.70, 0.97]
- ternary_tensor @1-S=0.00147: cross 11, X 6, other 3 of 20; cross+X = 0.85 [0.64, 0.95]
- ternary_tensor @1-S=0.001: cross 13, X 6, other 1 of 20; cross+X = 0.95 [0.76, 0.99]
- ternary_feature @1-S=0.05: cross 4, X 6, other 10 of 20; cross+X = 0.50 [0.30, 0.70]
- ternary_feature @1-S=0.0464: cross 6, X 5, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_feature @1-S=0.0316: cross 11, X 5, other 4 of 20; cross+X = 0.80 [0.58, 0.92]
- ternary_feature @1-S=0.0215: cross 6, X 2, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.0147: cross 10, X 3, other 7 of 20; cross+X = 0.65 [0.43, 0.82]
- ternary_feature @1-S=0.01: cross 8, X 5, other 7 of 20; cross+X = 0.65 [0.43, 0.82]
- ternary_feature @1-S=0.00681: cross 3, X 6, other 11 of 20; cross+X = 0.45 [0.26, 0.66]
- ternary_feature @1-S=0.00464: cross 4, X 4, other 12 of 20; cross+X = 0.40 [0.22, 0.61]
- ternary_feature @1-S=0.00316: cross 5, X 5, other 10 of 20; cross+X = 0.50 [0.30, 0.70]
- ternary_feature @1-S=0.00215: cross 10, X 3, other 7 of 20; cross+X = 0.65 [0.43, 0.82]
- ternary_feature @1-S=0.00147: cross 4, X 7, other 9 of 20; cross+X = 0.55 [0.34, 0.74]
- ternary_feature @1-S=0.001: cross 4, X 6, other 10 of 20; cross+X = 0.50 [0.30, 0.70]

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 9.334e+07, ternary 0.2503, rel. gap +372976192.00
- per-tensor @1-S=0.05: binary 0.02456, ternary 0.01835, rel. gap +0.34
- per-feature @1-S=1: binary 0.2498, ternary 0.2499, rel. gap -0.00
- per-feature @1-S=0.05: binary 0.02477, ternary 0.01871, rel. gap +0.32

## H1: onset density per arm (D13: median over instances, drops and stays; m = 2)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 0.681 | 0.681 | 1 |
| binary_feature | 1 | 0.681 | 1 |
| binary_tensor | 1 | 1 | 1 |
| int2_feature | 0.681 | 0.681 | 1 |
| int2_tensor | 0.00147 | 0.00147 | 0.464 |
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
| ternary_tensor | 0.464 | 0.464 | 0.681 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.65, CI [0.31, 0.65] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.65, CI [0.65, 0.85] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.93, CI [0.68, 0.94] (0 undefined resamples)
- per-feature, count > m: rho = -0.29, CI [-0.29, 0.29] (0 undefined resamples)
- per-feature, D* < 0.95: rho = nan, CI n/a (1000 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = nan, CI [0.39, 0.39] (979 undefined resamples)

## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14

| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |
|---|---|---|
| binary_feature | -0.80 | 0.01 0.01 0.01 0.00 0.00 |
| binary_tensor | 0.50 | 0.01 0.02 0.01 0.02 0.01 |
| int2_feature | -0.71 | 0.00 0.00 0.00 0.00 0.00 |
| int2_tensor | -0.10 | 0.00 0.01 0.00 0.00 0.00 |
| int3_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int3_tensor | 0.40 | 0.00 0.01 0.00 0.00 0.00 |
| int4_feature | -0.89 | 0.00 0.00 0.00 0.00 0.00 |
| int4_tensor | -0.87 | 0.00 0.00 0.00 0.00 0.00 |
| int5_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int5_tensor | -0.35 | 0.00 0.00 0.00 0.00 0.00 |
| int6_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int6_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| int8_feature | nan | 0.00 0.00 0.00 0.00 0.00 |
| int8_tensor | nan | 0.00 0.00 0.00 0.00 0.00 |
| ternary_feature | 0.10 | 0.02 0.02 0.03 0.02 0.02 |
| ternary_tensor | -0.40 | 0.07 0.07 0.06 0.07 0.06 |

Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, 95% bootstrap CI, 1000 resamples):

- int8: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int6: tensor 0.000, feature 0.000, diff +0.000 [+0.000, +0.000]
- int5: tensor 0.001, feature 0.000, diff +0.001 [+0.000, +0.002]
- int4: tensor 0.002, feature 0.001, diff +0.001 [+0.000, +0.002]
- int3: tensor 0.003, feature 0.000, diff +0.003 [+0.001, +0.006]
- int2: tensor 0.002, feature 0.001, diff +0.002 [+0.000, +0.004]
- ternary: tensor 0.069, feature 0.022, diff +0.047 [+0.029, +0.067]
- binary: tensor 0.013, feature 0.004, diff +0.009 [+0.002, +0.019]

## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)

| arm | rho(density, rel gap) | rel gap @ 1-S = 1 / 0.0316 / 0.001 | raw PTQ rel gap, same densities | abs gap (refit), same densities |
|---|---|---|---|---|
| binary_feature | 0.67 | +0.03 / -0.37 / -0.22 | +0.50 / -0.28 / -0.11 | 0.0071 / -0.0074 / -0.0001 |
| binary_tensor | 0.00 | -1.00 / -0.16 / -0.20 | -1.00 / +0.17 / +0.12 | -9.3e+07 / -0.0024 / -9.4e-05 |
| int2_feature | -0.29 | +0.04 / +0.30 / +0.19 | +0.38 / +1.22 / +1.29 | 0.01 / 0.0033 / 6.3e-05 |
| int2_tensor | -0.37 | -0.60 / -0.40 / -0.19 | -0.08 / +1.30 / +2.23 | -0.45 / -0.013 / -0.00013 |
| int3_feature | -0.04 | +0.00 / -0.02 / +0.02 | +0.03 / +0.01 / +0.10 | 0.00078 / -0.0001 / 2.1e-06 |
| int3_tensor | 0.94 | -0.01 / -0.48 / -0.60 | +0.16 / -0.39 / -0.40 | -0.0017 / -0.0059 / -0.0002 |
| int4_feature | 0.97 | -0.00 / -0.04 / -0.12 | +0.01 / -0.01 / -0.08 | -4.3e-05 / -0.00021 / -1.2e-05 |
| int4_tensor | 0.92 | -0.00 / -0.28 / -0.37 | +0.02 / -0.22 / -0.33 | -0.001 / -0.0019 / -5.4e-05 |
| int5_feature | 0.51 | -0.00 / +0.00 / -0.11 | +0.00 / +0.01 / -0.11 | -0.00022 / 1.6e-05 / -9.8e-06 |
| int5_tensor | 0.91 | -0.00 / -0.05 / -0.12 | +0.00 / -0.04 / -0.09 | -0.0011 / -0.00026 / -1.1e-05 |
| int6_feature | 0.57 | -0.00 / -0.00 / -0.08 | -0.00 / -0.00 / -0.06 | -0.00013 / -1.5e-05 / -6.5e-06 |
| int6_tensor | 0.61 | -0.00 / -0.02 / -0.07 | +0.00 / -0.01 / -0.07 | -0.00043 / -7.8e-05 / -6.2e-06 |
| int8_feature | 0.40 | -0.00 / -0.00 / -0.06 | -0.00 / -0.00 / -0.06 | -5.9e-05 / -9e-06 / -5.4e-06 |
| int8_tensor | 0.37 | -0.00 / +0.00 / -0.05 | +0.00 / -0.00 / -0.05 | -4.2e-05 / 7.7e-07 / -4.5e-06 |
| ternary_feature | -0.48 | +0.12 / +0.42 / +0.30 | +0.90 / +1.01 / +0.96 | 0.031 / 0.0044 / 0.0001 |
| ternary_tensor | -0.07 | +0.18 / +0.25 / +0.23 | +1.40 / +0.84 / +0.94 | 0.045 / 0.0029 / 7.5e-05 |
