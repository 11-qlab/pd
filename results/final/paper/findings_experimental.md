# Discovery loop findings — method identifiability vs n

Dataset: matrix  n_max=24


## CV vs n for each method

| n | null | mc3_no_mu | mc3_with_mu | mc4_free_b | mc7_logwlog | mc8_tanh_corr | power_3var |
|---|---|---|---|---|---|---|---|
| 6 | 63.8 | 19.7 | 29.9 | 25.1 | 22.1 | 41.2 | 189.8 |
| 8 | 63.8 | 37.9 | 35.3 | 47.6 | 46.2 | 42.1 | 187.5 |
| 12 | 63.8 | 42.8 | 44.9 | 44.6 | 39.7 | 46.4 | 185.6 |
| 16 | 63.8 | 37.1 | 32.2 | 31.8 | 31.6 | 30.5 | 182.7 |
| 20 | 63.8 | 32.5 | 28.6 | 31.7 | 30.9 | 29.4 | 184.0 |
| 24 | 63.8 | 30.9 | 28.0 | 29.8 | 29.4 | 29.9 | 184.2 |

* * = CV std / CV mean > 0.5 (overfit signature)


## Identifiability thresholds

For each method, the minimum n at which:
- CV mean < null baseline (beats mean predictor)
- CV ratio < 0.5 (stable across folds)

| method | min n beating null | min n stable | asymptotic CV |
|---|---|---|---|
| mc3_no_mu | 6 | 6 | 30.93 |
| mc3_with_mu | 6 | 6 | 28.03 |
| mc4_free_b | 6 | 6 | 29.77 |
| mc7_logwlog | 6 | 6 | 29.35 |
| mc8_tanh_corr | 6 | 6 | 29.91 |
| power_3var | never | 6 | 184.24 |

## Method crossovers

n at which method A first beats method B (lower CV)

- mc3_no_mu beats mc3_with_mu starting at n = 6
- mc3_no_mu beats mc4_free_b starting at n = 6
- mc3_no_mu beats mc7_logwlog starting at n = 6
- mc3_no_mu beats mc8_tanh_corr starting at n = 6
- mc3_no_mu beats power_3var starting at n = 6
- mc3_with_mu beats mc4_free_b starting at n = 8
- mc3_with_mu beats mc7_logwlog starting at n = 8
- mc3_with_mu beats mc8_tanh_corr starting at n = 6
- mc3_with_mu beats power_3var starting at n = 6
- mc4_free_b beats mc8_tanh_corr starting at n = 6
- mc4_free_b beats power_3var starting at n = 6
- mc7_logwlog beats mc8_tanh_corr starting at n = 6
- mc7_logwlog beats power_3var starting at n = 6
- mc8_tanh_corr beats power_3var starting at n = 6

## Complexity vs data requirement

For each method, how much data does each parameter need?

| method | params | min stable n | n per parameter |
|---|---|---|---|
| mc3_no_mu | 2 | 6 | 3 |
| mc3_with_mu | 3 | 6 | 2 |
| mc4_free_b | 3 | 6 | 2 |
| mc7_logwlog | 4 | 6 | 2 |
| mc8_tanh_corr | 6 | 6 | 1 |
| power_3var | 4 | 6 | 2 |