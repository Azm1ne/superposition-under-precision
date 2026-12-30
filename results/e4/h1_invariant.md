# H1 with a scale-invariant measure and a seed bootstrap (D26, exploratory)

Written by `diag_h1_invariant.py` from C3, C3-s7, C3-s11, C3-s13; m = 5, 80 instances per (arm, density). H1 stays "not resolved" (D16/D23).

Check: onsets, rho and instance CIs of the original measures equal `results/e4/pool_C3_C3-s7_C3-s11_C3-s13.md`: PASS. Relative count unchanged for 0.25 W and 8 W on every arm: PASS.

Relative count = number of columns with ||W_i|| > 0.5 max_j ||W_j||; superposed when the per-density median is > m.

## Onset density per arm (D13; 0 = no onset)

| arm | count > m | D* < 0.95 | D* < 1 (literal D6) | relative count > m |
|---|---|---|---|---|
| fp32 | 0.483 | 0.483 | 1 | 0.483 |
| binary_feature | 0.336 | 0.483 | 0.483 | 0.336 |
| binary_tensor | 0.695 | 0.695 | 0.695 | 1 |
| int2_feature | 0.483 | 0.483 | 0.695 | 0.483 |
| int2_tensor | 0.0183 | 0.0183 | 0.0264 | 0.0183 |
| int3_feature | 0.483 | 0.483 | 0.695 | 0.483 |
| int3_tensor | 0.336 | 0.695 | 0.695 | 0.336 |
| int4_feature | 0.483 | 0.483 | 0.695 | 0.483 |
| int4_tensor | 0.483 | 0.483 | 0.695 | 0.483 |
| int5_feature | 0.483 | 0.483 | 0.695 | 0.483 |
| int5_tensor | 0.483 | 0.483 | 0.695 | 0.483 |
| int6_feature | 0.483 | 0.483 | 0.695 | 0.483 |
| int6_tensor | 0.483 | 0.483 | 0.695 | 0.483 |
| int8_feature | 0.483 | 0.483 | 0.695 | 0.483 |
| int8_tensor | 0.483 | 0.483 | 1 | 0.483 |
| ternary_feature | 0.483 | 0.483 | 0.695 | 0.483 |
| ternary_tensor | 1 | 0.483 | 0.483 | 1 |

## Spearman rho(log2 levels, onset), INT2-INT8; 95% percentile CIs, 1000 resamples, numpy seed 0

(a) = instance bootstrap (D16). (b) = seed-cluster bootstrap: 4 seeds drawn with replacement (one draw for all arms and densities), then instances within each drawn seed and density. With 4 seeds, (b) is coarse. CIs use the defined resamples only.

| scale | measure | rho | CI (a) | undefined (a) | CI (b) | undefined (b) |
|---|---|---|---|---|---|---|
| per-tensor | count > m | 0.85 | [0.34, 0.93] | 0 | [0.31, 0.93] | 0 |
| per-tensor | D* < 0.95 | 0.17 | [-0.03, 0.65] | 0 | [-0.03, 0.65] | 0 |
| per-tensor | relative count > m | 0.85 | [0.46, 0.93] | 0 | [0.34, 0.93] | 0 |
| per-feature | count > m | undefined | [-0.65, -0.23] | 904 | [-0.86, -0.13] | 781 |
| per-feature | D* < 0.95 | undefined | [-0.65, -0.23] | 904 | [-0.86, -0.13] | 781 |
| per-feature | relative count > m | undefined | [-0.65, -0.23] | 904 | [-0.85, -0.13] | 778 |

## Reading (D26)

- per-tensor: CI (b) excludes 0: the scale-invariant measure points to rho > 0 (lattice view); 0 undefined resamples.
- per-feature: the onset is equal to FP32 at every INT, so rho is undefined; that is the result (778 of 1000 resamples (b) undefined).
