# E4 summary: C1-s11 (D12 rules)

Provenance: commit 81000bcc12dcb7b41d715a0692f05f5c972cee54, account <co-author>, Tesla T4, torch 2.11.0+cu128, seed 11.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.003 | 0.006934 | n/a | nan |
| binary_feature | 0.003 | 0.006934 | n/a | nan |
| binary_tensor | 0.0003 | 0.004758 | n/a | nan |
| int2_feature | 0.003 | 0.006934 | n/a | nan |
| int2_tensor | 0.0003 | 0.02278 | n/a | nan |
| int3_feature | 0.003 | 0.006934 | n/a | nan |
| int3_tensor | 0.003 | 0.01072 | n/a | nan |
| int4_feature | 0.003 | 0.006934 | n/a | nan |
| int4_tensor | 0.003 | 0.007615 | n/a | nan |
| int5_feature | 0.003 | 0.006934 | n/a | nan |
| int5_tensor | 0.003 | 0.007024 | n/a | nan |
| int6_feature | 0.003 | 0.006934 | n/a | nan |
| int6_tensor | 0.003 | 0.006944 | n/a | nan |
| int8_feature | 0.003 | 0.006934 | n/a | nan |
| int8_tensor | 0.003 | 0.006928 | n/a | nan |
| ternary_feature | 0.003 | 0.006934 | n/a | nan |
| ternary_tensor | 0.0003 | 0.01881 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.1169, ternary 0.08373, rel. gap +0.40
- per-feature @1-S=1: binary 0.07831, ternary 0.07831, rel. gap +0.00

## H7: phase cells per label (best-loss / modal of 9) and agreement with FP32

| arm | extra not learned | extra dedicated | antipodal | same sign | agree w/ fp32 (best / modal) |
|---|---|---|---|---|---|
| fp32 | 47 / 75 | 47 / 63 | 306 / 262 | 0 / 0 | 1.00 / 1.00 |
| binary_feature | 47 / 75 | 47 / 63 | 306 / 262 | 0 / 0 | 1.00 / 1.00 |
| binary_tensor | 0 / 0 | 0 / 0 | 400 / 400 | 0 / 0 | 0.77 / 0.66 |
| int2_feature | 47 / 75 | 47 / 63 | 306 / 262 | 0 / 0 | 1.00 / 1.00 |
| int2_tensor | 134 / 208 | 136 / 188 | 129 / 4 | 1 / 0 | 0.56 / 0.34 |
| int3_feature | 47 / 75 | 47 / 63 | 306 / 262 | 0 / 0 | 1.00 / 1.00 |
| int3_tensor | 46 / 93 | 47 / 89 | 307 / 218 | 0 / 0 | 1.00 / 0.80 |
| int4_feature | 47 / 75 | 47 / 63 | 306 / 262 | 0 / 0 | 1.00 / 1.00 |
| int4_tensor | 47 / 69 | 47 / 57 | 306 / 274 | 0 / 0 | 1.00 / 0.94 |
| int5_feature | 47 / 75 | 47 / 63 | 306 / 262 | 0 / 0 | 1.00 / 1.00 |
| int5_tensor | 47 / 75 | 47 / 61 | 306 / 264 | 0 / 0 | 1.00 / 0.98 |
| int6_feature | 47 / 75 | 47 / 63 | 306 / 262 | 0 / 0 | 1.00 / 1.00 |
| int6_tensor | 47 / 74 | 47 / 61 | 306 / 265 | 0 / 0 | 1.00 / 0.99 |
| int8_feature | 47 / 75 | 47 / 63 | 306 / 262 | 0 / 0 | 1.00 / 1.00 |
| int8_tensor | 47 / 75 | 47 / 63 | 306 / 262 | 0 / 0 | 1.00 / 1.00 |
| ternary_feature | 47 / 75 | 47 / 63 | 306 / 262 | 0 / 0 | 1.00 / 1.00 |
| ternary_tensor | 117 / 198 | 113 / 184 | 169 / 18 | 1 / 0 | 0.66 / 0.39 |
