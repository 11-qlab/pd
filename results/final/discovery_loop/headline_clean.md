# Matrix comparison — experimental vs clean_DFT

A = .cache/discovery/matrix_exp_clean.json
B = .cache/discovery/matrix_dft_clean.json

## Headline: CV at the largest common n

n = 15

| method | experimental CV | clean_DFT CV | ratio |
|---|---|---|---|
| mc3_no_mu | 26.107 K | 1.350e+02 K | 0× |
| mc3_with_mu | 30.095 K | 1.482e+02 K | 0× |
| mc4_free_b | 27.824 K | 6.284e+01 K | 0× |
| mc7_logwlog | 25.981 K | 5.560e+01 K | 0× |
| mc8_tanh_corr | 33.405 K | 9.418e+01 K | 0× |
| power_3var | 169.127 K | 8.892e+02 K | 0× |

## Cross-seed stability — the real identifiability signal

Lower cross-seed ratio = more stable CV mean across random seeds.

| n | mc3_no_mu | mc3_with_mu | mc4_free_b | mc7_logwlog | mc8_tanh_corr | power_3var |
|---|---|---|---|---|---|---|
| 6 | 0.200 | 0.316 * | 0.090 | 0.097 | 0.794 * | 0.105 |
| 8 | 0.104 | 0.154 | 0.100 | 0.202 | 0.161 | 0.016 |
| 10 | 0.236 | 0.182 | 0.274 * | 0.229 | 0.945 * | 0.049 |
| 12 | 0.126 | 0.124 | 0.076 | 0.202 | 0.241 | 0.016 |
| 15 | 0.050 | 0.019 | 0.110 | 0.081 | 0.098 | 0.004 |

* * = cross-seed ratio > 0.25 (unstable)


## Cross-seed ratio for clean_DFT (reference — should be stable)

| n | mc3_no_mu | mc3_with_mu | mc4_free_b | mc7_logwlog | mc8_tanh_corr | power_3var |
|---|---|---|---|---|---|---|
| 6 | 0.343 | 0.184 | 0.379 | 0.315 | 0.251 | 0.082 |
| 8 | 0.972 | 1.364 | 1.363 | 1.133 | 1.347 | 0.434 |
| 10 | 0.938 | 0.846 | 0.164 | 0.156 | 0.549 | 0.163 |
| 12 | 0.876 | 1.258 | 0.916 | 0.795 | 0.613 | 0.550 |
| 15 | 0.950 | 0.962 | 0.318 | 0.440 | 0.684 | 1.254 |