# Hydride Tc — full results summary

## Dataset
- 227 real hydride measurements
- λ ∈ [0.44, 4.36]  (80% at λ < 1.5)
- μ* ∈ [0.081, 0.160]  (narrow — limits C identifiability)
- ω_log ∈ [1.15, 124.48] meV

## Best-fit formula
`Tc = 8.0221 · ω_log · exp(-2.4198/λ)` with C=0 (μ* coefficient at physical bound)

In Kelvin: `Tc = 0.691 · ω_log[K] · exp(-2.4198/λ)` (matches McMillan 1/1.45 = 0.690)

## RMSE comparison (in-sample on 227 real rows)
| Method | n_params | RMSE (K) |
|---|---|---|
| Allen-Dynes 1975 | 5 | 59.38 |
| SISSO 2021 | 6 | 11.23 |
| **P3 (this work)** | **3** | **5.84** |

## λ-bin stability
| λ bin | n | A | B | C | RMSE |
|---|---|---|---|---|---|
| [0.4,1.0) | 151 | 2.227 | 0.861 | 1.939 | 0.25 |
| [1.0,1.5) | 30 | 4.469 | 1.212 | 2.445 | 0.88 |
| [1.5,2.0) | 19 | 3.196 | 0.556 | 5.000 | 4.29 |
| [2.0,2.5) | 23 | 104.581 | 7.273 | 1.030 | 2.10 |
| [2.5,4.4) | 4 | - | - | - | - |

## Seed stability
| seed | CV mean | CV std | A range | B range |
|---|---|---|---|---|
| 42 | 6.61 | 2.07 | [6.38, 8.31] | [1.94, 2.50] |
| 2024 | 6.84 | 4.20 | [5.80, 8.29] | [1.75, 2.51] |
| 7 | 6.40 | 2.28 | [7.58, 8.31] | [2.32, 2.54] |

## Honest limitations
- C=0 is supported but not proven; only C<0.5 is ruled out
- 80% of data is λ<1.5; strong-coupling regime λ>2.5 has n=4
- SISSO comparison is unfair (SISSO trained on 5179 mixed rows)
- No microscopic derivation of C=0
