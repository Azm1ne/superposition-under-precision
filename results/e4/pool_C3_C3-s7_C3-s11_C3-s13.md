# Pooled H1 (D16): C3, C3-s7, C3-s11, C3-s13

## H1: onset density per arm (D13: median over instances, drops and stays; m = 5)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 0.483 | 0.483 | 1 |
| binary_feature | 0.336 | 0.483 | 0.483 |
| binary_tensor | 0.695 | 0.695 | 0.695 |
| int2_feature | 0.483 | 0.483 | 0.695 |
| int2_tensor | 0.0183 | 0.0183 | 0.0264 |
| int3_feature | 0.483 | 0.483 | 0.695 |
| int3_tensor | 0.336 | 0.695 | 0.695 |
| int4_feature | 0.483 | 0.483 | 0.695 |
| int4_tensor | 0.483 | 0.483 | 0.695 |
| int5_feature | 0.483 | 0.483 | 0.695 |
| int5_tensor | 0.483 | 0.483 | 0.695 |
| int6_feature | 0.483 | 0.483 | 0.695 |
| int6_tensor | 0.483 | 0.483 | 0.695 |
| int8_feature | 0.483 | 0.483 | 0.695 |
| int8_tensor | 0.483 | 0.483 | 1 |
| ternary_feature | 0.483 | 0.483 | 0.695 |
| ternary_tensor | 1 | 0.483 | 0.483 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.85, CI [0.34, 0.93] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.17, CI [-0.03, 0.65] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.85, CI [0.65, 0.85] (0 undefined resamples)
- per-feature, count > m: rho = nan, CI [-0.65, -0.23] (904 undefined resamples)
- per-feature, D* < 0.95: rho = nan, CI [-0.65, -0.23] (904 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = nan, CI [0.39, 0.83] (295 undefined resamples)
