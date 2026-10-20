# Pooled H1 (D16): C5, C5-s7

## H1: onset density per arm (D13: median over instances, drops and stays; m = 30)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 0.621 | 0.621 | 0.788 |
| binary_feature | 0.386 | 0.386 | 0.489 |
| binary_tensor | 0.0728 | 0.304 | 0.621 |
| int2_feature | 0.489 | 0.489 | 0.489 |
| int2_tensor | 0.621 | 0.386 | 0.489 |
| int3_feature | 0.386 | 0.489 | 0.489 |
| int3_tensor | 0.386 | 0.386 | 0.489 |
| int4_feature | 0.489 | 0.621 | 0.621 |
| int4_tensor | 0.386 | 0.386 | 0.489 |
| int5_feature | 0.621 | 0.621 | 0.621 |
| int5_tensor | 0.489 | 0.621 | 0.621 |
| int6_feature | 0.621 | 0.621 | 0.621 |
| int6_tensor | 0.489 | 0.621 | 0.621 |
| int8_feature | 0.621 | 0.621 | 0.788 |
| int8_tensor | 0.621 | 0.621 | 0.788 |
| ternary_feature | 0.386 | 0.386 | 0.489 |
| ternary_tensor | 0.189 | 0.304 | 0.386 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.24, CI [0.24, 0.93] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.88, CI [0.74, 0.88] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.93, CI [0.93, 0.97] (0 undefined resamples)
- per-feature, count > m: rho = 0.83, CI [0.49, 0.93] (0 undefined resamples)
- per-feature, D* < 0.95: rho = 0.83, CI [0.83, 0.83] (0 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = 0.93, CI [0.93, 0.93] (0 undefined resamples)
