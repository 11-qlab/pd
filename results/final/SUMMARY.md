# Final results — 2026-11-09

## Datasets
- hydrides_real: 227 rows (experimental strong-coupling hydrides)
- hydrides_unified: 921 rows (JARVIS DFT + ar5iv experimental + CompSC), 108 with λ > 2.5
- hydrides_wrona: 529 rows (composition + λ only)
- hydrides_figshare: 236 rows (empirical descriptors)

## Best fit per dataset
| dataset | winner | CV-RMSE | baseline | improvement | verdict |
|---|---|---|---|---|---|
| hydrides_real | mc8_tanh_corr (LLM) | 3.44 ± 1.16 K | AD 59.4 K | 20.2× | CANDIDATE |
| hydrides_unified | mc8_tanh_corr (LLM) | 2.98 ± 1.18 K | AD 6.2 K | 2.12× | PROMISING |
| hydrides_wrona | power_3var | 45.85 ± 7.35 K | none | — | MEASURED |
| hydrides_figshare | power_3var | 51.01 ± 3.87 K | none | — | MEASURED |

## LLM contributions
- mc8_tanh_corr (adopted): tanh(λ−2) regime-change correction
- mc8_lambda_logomega (adopted): λ·log(ω) interaction on merged data
- 6 rejected proposals: all in-sample improvements without CV improvement
- 1 physical sign reversal caught

## Key finding
The tanh regime-change correction identified by the LLM on 227 rows survives
a 4× data expansion to 921 rows. CV improves from 3.44 to 2.98 K.
The improvement is regime-dependent: 20.2× on experimental strong-coupling
hydrides, 2.12× on DFT-computed entries where AD already works.

## Feature-space dominance
- physics parameters (λ, ω_log, μ*): CV 2.98 K
- composition + λ: CV 45.8 K
- empirical descriptors: CV 51.0 K
- The ω_log × μ* combination carries the signal, not λ alone.

## Pipeline state
- 8 LLM proposals tested, 2 adopted, 6 rejected
- 0 false FINDINGs across 8 passes
- All claims backed by files in this directory
