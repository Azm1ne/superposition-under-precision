# E4 summary: C5-s7 (D12 rules)

Provenance: commit a766eea76ea344b25db4110a947a917f986150ce, account <co-author>, Tesla T4, torch 2.11.0+cu128, seed 7.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.001 | 2.915 | n/a | nan |
| binary_feature | 0.0003 | 3.117 | n/a | nan |
| binary_tensor | 0.0003 | 3.244 | n/a | nan |
| int2_feature | 0.0003 | 3.237 | n/a | nan |
| int2_tensor | 0.0003 | 3.626 | n/a | nan |
| int3_feature | 0.0003 | 3.004 | n/a | nan |
| int3_tensor | 0.0003 | 3.088 | n/a | nan |
| int4_feature | 0.001 | 2.936 | n/a | nan |
| int4_tensor | 0.0003 | 2.961 | n/a | nan |
| int5_feature | 0.001 | 2.92 | n/a | nan |
| int5_tensor | 0.001 | 2.925 | n/a | nan |
| int6_feature | 0.001 | 2.915 | n/a | nan |
| int6_tensor | 0.001 | 2.917 | n/a | nan |
| int8_feature | 0.001 | 2.914 | n/a | nan |
| int8_tensor | 0.001 | 2.915 | n/a | nan |
| ternary_feature | 0.0003 | 3.048 | n/a | nan |
| ternary_tensor | 0.0003 | 3.136 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 38.97, ternary 41.51, rel. gap -0.06
- per-feature @1-S=1: binary 45.13, ternary 41.46, rel. gap +0.09

## H1: onset density per arm (D13: median over instances, drops and stays; m = 30)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) |
|---|---|---|---|
| fp32 | 0.489 | 0.621 | 0.788 |
| binary_feature | 0.386 | 0.386 | 0.489 |
| binary_tensor | 0.0728 | 0.304 | 0.386 |
| int2_feature | 0.489 | 0.489 | 0.489 |
| int2_tensor | 0.621 | 0.489 | 0.489 |
| int3_feature | 0.386 | 0.489 | 0.489 |
| int3_tensor | 0.386 | 0.386 | 0.489 |
| int4_feature | 0.489 | 0.621 | 0.621 |
| int4_tensor | 0.386 | 0.386 | 0.489 |
| int5_feature | 0.489 | 0.621 | 0.621 |
| int5_tensor | 0.489 | 0.621 | 0.621 |
| int6_feature | 0.621 | 0.621 | 0.621 |
| int6_tensor | 0.489 | 0.621 | 0.621 |
| int8_feature | 0.489 | 0.621 | 0.788 |
| int8_tensor | 0.621 | 0.621 | 0.788 |
| ternary_feature | 0.386 | 0.386 | 0.489 |
| ternary_tensor | 0.189 | 0.304 | 0.386 |

Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, 1000 resamples (D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).

- per-tensor, count > m: rho = 0.24, CI [0.09, 0.93] (0 undefined resamples)
- per-tensor, D* < 0.95: rho = 0.74, CI [0.41, 0.88] (0 undefined resamples)
- per-tensor, D* < 1 (literal D6): rho = 0.93, CI [0.62, 0.97] (0 undefined resamples)
- per-feature, count > m: rho = 0.51, CI [0.37, 0.96] (0 undefined resamples)
- per-feature, D* < 0.95: rho = 0.83, CI [0.78, 0.83] (0 undefined resamples)
- per-feature, D* < 1 (literal D6): rho = 0.93, CI [0.93, 0.96] (0 undefined resamples)
