# Discovery loop findings — method identifiability vs n

Dataset: matrix  n_max=24


## CV vs n for each method

| n | null | mc3_no_mu | mc3_with_mu | mc4_free_b | mc7_logwlog | mc8_tanh_corr | power_3var |
|---|---|---|---|---|---|---|---|
| 6 | 20.3 | 4.0 * | 5.4 * | 18.3 | 20.0 | 11.0 | 27.5 |
| 8 | 20.3 | 0.6 | 19.5 | 14439.4 * | 12.3 * | 118.4 * | 105.6 |
| 12 | 20.3 | 0.8 | 0.0 | 1.2 | 0.9 | 16.7 * | 72.8 * |
| 16 | 20.3 | 2.6 * | 4.6 * | 2.1 * | 4.8 * | 14.8 * | 30.0 * |
| 20 | 20.3 | 0.4 | 0.0 | 0.4 * | 0.6 * | 1.2 * | 3.5 * |
| 24 | 20.3 | 1.1 * | 0.8 | 0.5 * | 3.1 * | 3.0 * | 3.9 * |

* * = CV std / CV mean > 0.5 (overfit signature)


## Identifiability thresholds

For each method, the minimum n at which:
- CV mean < null baseline (beats mean predictor)
- CV ratio < 0.5 (stable across folds)

| method | min n beating null | min n stable | asymptotic CV |
|---|---|---|---|
| mc3_no_mu | 6 | 8 | 1.06 |
| mc3_with_mu | 6 | 8 | 0.76 |
| mc4_free_b | 6 | 6 | 0.51 |
| mc7_logwlog | 6 | 6 | 3.13 |
| mc8_tanh_corr | 6 | 6 | 2.99 |
| power_3var | 20 | 6 | 3.86 |

## Method crossovers

n at which method A first beats method B (lower CV)

- mc3_no_mu beats mc3_with_mu starting at n = 6
- mc3_no_mu beats mc4_free_b starting at n = 6
- mc3_no_mu beats mc7_logwlog starting at n = 6
- mc3_no_mu beats mc8_tanh_corr starting at n = 6
- mc3_no_mu beats power_3var starting at n = 6
- mc3_with_mu beats mc4_free_b starting at n = 6
- mc3_with_mu beats mc7_logwlog starting at n = 6
- mc3_with_mu beats mc8_tanh_corr starting at n = 6
- mc3_with_mu beats power_3var starting at n = 6
- mc4_free_b beats mc7_logwlog starting at n = 6
- mc4_free_b beats mc8_tanh_corr starting at n = 12
- mc4_free_b beats power_3var starting at n = 6
- mc7_logwlog beats mc8_tanh_corr starting at n = 8
- mc7_logwlog beats power_3var starting at n = 6
- mc8_tanh_corr beats power_3var starting at n = 6

## Complexity vs data requirement

For each method, how much data does each parameter need?

| method | params | min stable n | n per parameter |
|---|---|---|---|
| mc3_no_mu | 2 | 8 | 4 |
| mc3_with_mu | 3 | 8 | 3 |
| mc4_free_b | 3 | 6 | 2 |
| mc7_logwlog | 4 | 6 | 2 |
| mc8_tanh_corr | 6 | 6 | 1 |
| power_3var | 4 | 6 | 2 |