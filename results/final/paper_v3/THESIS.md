# The λ < 1.5 validity boundary of the McMillan family

## Independent confirmation of SISSO 2022 with new diagnostics

### Headline result

| regime | n | cross-seed method CV | cross-seed ratio |
|---|---|---|---|
| Lanthanide (λ < 1.5)   | 23 | 3.5–4.8 K   | 0.013–0.11 |
| MH18 (λ > 1.5)         | 11 | 123–401 K   | 0.29–0.95  |

30–100× CV degradation at matched homogeneity and matched feature space.

### The boundary is at λ ≈ 1.5

- Allen-Dynes 1975 was calibrated on λ < 1.5 superconductors.
- Above λ = 1.5, every McMillan-family variant fails.
- SISSO 2022 reached this independently via a correction-factor
  approach on 5179 synthetic α²F functions.
- This pipeline reaches it via cross-validated symbolic regression on
  11 real MH18 rows from three primary theoretical papers.

### The LLM correction does not help at high λ

- mc8_tanh_corr (6 params, LLM-generated) achieves CV 3.53 K on
  lanthanide regime (best).
- Same method achieves CV 162.31 K on MH18 regime (worse than
  mc7_logwlog's 123.31 K with 4 params).
- Cross-seed ratio 0.512 on MH18 vs 0.304 for mc7.
- The tanh(λ−2) correction activates at λ ≈ 2 but requires data
  density there. 11 rows is not enough. The correction overfits.

### The pipeline's contribution (honest)

- NOT new physics.
- Independent confirmation of SISSO 2022.
- Two new diagnostics: cross-seed stability as identifiability metric,
  and the LLM-grammar-extension sample-size requirement.
- Four calibrated verdicts (PROMISING / CANDIDATE /
  MEASURED_CIRCULAR / NO_IMPROVEMENT) with zero false positives
  across 8 passes.

### Data provenance

All rows traceable to one of:
- Semenok et al. 2025 Adv. Mater. (Table S1-S4)
- Semenok 2019 PRB 102, 144524 (Table I)
- Zhong et al. 2023 arXiv:2308.09538 (Table I)
- Chen et al. 2021 Nat. Commun. 12:273 (BaH12)
- Original hydrides_real dataset from ar5iv 2407.12922

### What this paper does NOT claim

- Not a discovery of a new Tc formula.
- Not a new physics boundary (the λ=1.5 boundary was known).
- Not a claim that the McMillan family can be fixed by more parameters.
  The MH18 test falsifies that.

---

## Middle-regime result (added)

| regime | n | CV range | cross-seed range | failure mode |
|---|---|---|---|---|
| Lanthanide (λ < 1.5) | 23 | 3.5–4.8 K | 0.013–0.11 | none |
| Middle (1.5 ≤ λ < 2.5) | 9 | 64–99 K | 0.07–0.23 | systematic (stable bias) |
| MH18 (λ ≥ 2.5) | 11 | 123–401 K | 0.29–0.95 | noisy (overfit + data scarcity) |

The transition at λ = 1.5 is sharp (16–28× jump) but the failure
mode above the boundary evolves: at 1.5 ≤ λ < 2.5, the fit fails
consistently (low cross-seed ratio), indicating a systematic bias.
At λ ≥ 2.5, the fit fails noisily (high cross-seed ratio),
indicating overfit and insufficient data density in the active
region.

Two specific observations:
1. mc8_tanh_corr (LLM-generated, designed to extend validity to high λ)
   achieves 3.5 K on lanthanide, 98.7 K on middle, 162.3 K on MH18 —
   worse than the 4-parameter mc7_logwlog (123.3 K) in the strong-
   coupling regime. The tanh(λ−2) correction overfits the 11 MH18 rows.
2. power_3var (pure power law) has cross-seed ratio 0.014–0.055 across
   all three regimes — consistently bad everywhere. The McMillan family
   is sharply good below λ=1.5 and sharply bad above; the pure power
   law is uniformly mediocre. Neither is a substitute for the other.

The pipeline produces four calibrated verdicts (PROMISING / CANDIDATE /
MEASURED_CIRCULAR / NO_IMPROVEMENT) across the four datasets
(hydrides_unified 921, hydrides_real 227, hydrides_dft 908,
hydrides_experimental_verified 15) with zero false-positive findings
across 8 automated passes.
