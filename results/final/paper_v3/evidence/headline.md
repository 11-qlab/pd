# Matrix comparison — experimental vs DFT

A = .cache/discovery/matrix_experimental.json
B = .cache/discovery/matrix_dft.json

## Headline: CV at the largest common n

n = 24

| method | experimental CV | DFT CV | ratio |
|---|---|---|---|
| mc3_no_mu | 30.933 K | 1.058e+00 K | 29× |
| mc3_with_mu | 28.030 K | 7.624e-01 K | 37× |
| mc4_free_b | 29.766 K | 5.077e-01 K | 59× |
| mc7_logwlog | 29.353 K | 3.126e+00 K | 9× |
| mc8_tanh_corr | 29.914 K | 2.989e+00 K | 10× |
| power_3var | 184.236 K | 3.857e+00 K | 48× |

## Cross-seed stability — the real identifiability signal

Lower cross-seed ratio = more stable CV mean across random seeds.

| n | mc3_no_mu | mc3_with_mu | mc4_free_b | mc7_logwlog | mc8_tanh_corr | power_3var |
|---|---|---|---|---|---|---|
| 6 | 0.286 * | 0.090 | 0.423 * | 0.458 * | 0.348 * | 0.041 |
| 8 | 0.169 | 0.144 | 0.031 | 0.094 | 0.177 | 0.049 |
| 12 | 0.128 | 0.193 | 0.117 | 0.137 | 0.228 | 0.022 |
| 16 | 0.146 | 0.165 | 0.147 | 0.146 | 0.282 * | 0.028 |
| 20 | 0.136 | 0.105 | 0.160 | 0.142 | 0.090 | 0.026 |
| 24 | 0.042 | 0.052 | 0.010 | 0.018 | 0.078 | 0.007 |

* * = cross-seed ratio > 0.25 (unstable)


## Cross-seed ratio for DFT (reference — should be stable)

| n | mc3_no_mu | mc3_with_mu | mc4_free_b | mc7_logwlog | mc8_tanh_corr | power_3var |
|---|---|---|---|---|---|---|
| 6 | 1.230 | 1.411 | 1.346 | 1.338 | 1.180 | 1.188 |
| 8 | 0.676 | 1.414 | 1.414 | 1.270 | 1.371 | 1.312 |
| 12 | 0.087 | 0.183 | 0.203 | 0.231 | 0.761 | 0.309 |
| 16 | 0.684 | 0.707 | 0.880 | 1.140 | 0.788 | 0.735 |
| 20 | 0.175 | 0.124 | 0.433 | 0.458 | 0.715 | 0.182 |
| 24 | 0.862 | 1.409 | 0.257 | 0.996 | 0.985 | 0.427 |