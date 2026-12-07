# Numerology Audit v3.1 — Is 1/α unusually compressible?

**Negative-control benchmark for closed-form claims about physical constants**
Target: 1/α = 137.035999177(21). Status: v3.1, reproducible.

## 0. Changes since v2 — including one correction

| Item | v2 | v2.1 |
|---|---|---|
| Reference handling | one widened tolerance | **per-determination compatibility + separate envelope test** |
| Target precision | unmatched | **rounding study (8–12 sig figs)** |
| MDL | coefficients + basis only | **complete two-part code: basis, term count, coefficients, structure** |
| Stage 5 | claimed sin²θ_W = 3/8 was "satisfied" | **CORRECTED: that is an algebraic identity, not a prediction** |
| Headline statistic | implicit | **P(E_random ≤ E_α) reported per grammar** |
| Power of the test | untested | **v2.2: no grammar has both power and a passing α** |
| Sensitivity of the test | never calibrated | **v3: positive control + a derived detectability bound (new result)** |
| Second grammar control | single grammar only | **v3.1: positive control repeated on grammar C** |
| Third constant | two constants | **v3.1: sin²θ_W added; bound is worse for coarse constants** |

The Stage 5 correction is substantive: my v2 claimed the MSSM prediction was
"verified". It is not a test at all — see §7.

## 1. Objective

Test whether 1/α has an unusually compressible representation compared with
randomly chosen reals, under an identical exhaustive search. Reported statistic:

    P(E_random ≤ E_alpha),  E = best achievable error under the same grammar

## 2. Design

| Element | Choice |
|---|---|
| Targets | 10,000 (and 7,500) uniform on [100, 200], full double precision |
| Grammar | integer coeffs × {1, π, π², π³, π⁴, e, e², √2, √3, √5, φ, ln2, ln10, πe} |
| Search | meet-in-the-middle, exhaustive, verified against brute force |
| Grammars | A (14 terms, ±3, 6.78×10¹¹); B (alt basis, 14, ±3); A_b2 (14, ±2, 6.10×10⁹); C (10, ±4, 3.49×10⁹) |
| Cost | 107 ms/target for the 6.78×10¹¹ grammar |

## 3. Headline result

| Grammar | n | ε_min(α) | Median ε_min (random) | **P(E_rand ≤ E_α)** | Random pass rate |
|---|---|---|---|---|---|
| A (14, ±3) | 7,500 | 2.19×10⁻⁹ | 7.00×10⁻¹⁰ | **88.7%** | 100.0% |
| A_b2 (14, ±2) | 1,200 | 1.59×10⁻⁷ | 4.59×10⁻⁸ | **91.2%** | 84.8% |
| B (14, ±3, alt) | 1,200 | 3.65×10⁻¹⁰ | 4.54×10⁻¹⁰ | **42.2%** | 100.0% |
| C (10, ±4) | 10,000 | 4.25×10⁻⁹ | 7.65×10⁻⁸ | **3.9%** | 63.8% |

α's percentile swings from 3.9% to 91.2% across four defensible grammar
choices. The rank is a property of the grammar, not of α.

## 4. Reference handling (reviewer point 2)

Two separate evaluations, no widening of any measurement uncertainty.

**(a) Compatibility with each determination, using its own σ.** Grammar A's best
expression is 137.035999174812:

| Determination | \|expr − value\| | σ | Tension | Verdict |
|---|---|---|---|---|
| CODATA 2022 | 2.19×10⁻⁹ | 2.1×10⁻⁸ | 0.10σ | compatible |
| CODATA 2018 | 9.08×10⁻⁸ | 2.1×10⁻⁸ | 4.32σ | **excluded** |
| Berkeley Rb 2020 | 3.12×10⁻⁸ | 1.1×10⁻⁸ | 2.84σ | **excluded** |
| electron g−2 2023 | 8.81×10⁻⁹ | 1.5×10⁻⁸ | 0.59σ | compatible |

The expression is compatible with two determinations and excluded by two. It
inherits the experimental dispute; it does not resolve it. Same pattern in
grammars B and C.

**(b) Numerical robustness across the envelope.** The envelope of central values
is 1.22×10⁻⁷. Grammar A's ε_min is 55.8× smaller (B: 334×; C: 28.7×). So the fit
is numerically insensitive to which central value is adopted, even though it is
statistically incompatible with two of them. These are different claims and are
now reported separately.

**(c) Precision matching (reviewer point 1).** Rounding the target changes ε_min
by ~10⁻⁹, five orders below the envelope:

| Target precision | ε_min |
|---|---|
| 12 sig figs | 2.19×10⁻⁹ |
| 10 sig figs | 4.21×10⁻¹⁰ |
| 9 sig figs | 9.19×10⁻¹⁰ |
| 8 sig figs | 7.18×10⁻¹⁰ |

## 5. Findings

**F1. No grammar is selective.** 63.8%–100% of random numbers are fitted to
better than the tolerance. "My formula matches 1/α to nine digits" carries no
information.

**F2. α's rank is grammar-dependent** — 3.9% to 91.2%. A genuinely special
constant would rank consistently high.

**F3. No grammar compresses at all.** Under the complete code of §6, compression
is negative in all four grammars (−1.2 to −7.8 bits): every model is *longer*
than the number it encodes. α's compression relative to the median random target
is small and inconsistent in sign (−1.6 to +4.1 bits), so no advantage can be
claimed either way.

**F4. The calibration objection is sidestepped, not answered.** Reviewer point 3
is right that 2/6.78×10¹¹ is an empirical fraction and that Bonferroni over
12,240 correlated configurations is not an exact correction. v2.1 therefore does
not rely on either: P(E_random ≤ E_α) is a direct empirical null and needs no
multiplicity model.

## 6. Complete two-part description length (reviewer point 4)

    L_model = L_basis + L_nterms + L_coeff + L_struct
            = log2 C(18,n) + log2 15 + n·log2(2c+1) + 0

    L_data  = log2(span / eps_min),   span = 100 (search interval)

| Grammar | L_basis | L_nterms | L_coeff | L_struct | L_model | L_data | Compression | Random median |
|---|---|---|---|---|---|---|---|---|
| A | 0.0 | 3.9 | 39.3 | 0.0 | 43.2 | 35.4 | **−7.8** | −6.2 |
| B | 0.0 | 3.9 | 39.3 | 0.0 | 43.2 | 38.0 | **−5.2** | −5.5 |
| C | 0.0 | 3.9 | 31.7 | 0.0 | 35.6 | 34.5 | **−1.2** | −5.3 |
| A_b2 | 0.0 | 3.9 | 32.5 | 0.0 | 36.4 | 29.2 | **−7.2** | −5.4 |

Note L_basis = 0 because n = number of available constants in every config (the
whole basis is used); a partial-subset grammar would add log2 C(18,n) bits.
Operator and structure cost is zero only because the grammar fixes "+" and "×";
allowing products, ratios or powers adds bits and makes compression worse.

## 7. Independent prediction — corrected (reviewer point 5)

**v2 was wrong here and the reviewer is right.** At any point where α₁ = α₂,

    sin²θ_W = (3/5)α₁ / (α₂ + (3/5)α₁) = (3/5)/(1 + 3/5) = 3/8  — identically.

So "sin²θ_W → 3/8" is an algebraic consequence of the crossing, not a prediction
tested against data. My v2 claim that it was "satisfied" was circular.

The non-trivial test is whether all three couplings meet at one scale:

- Standard Model: crossings 9,500× apart, third coupling 15–23% off — fails.
- MSSM: crossings 1.16× apart, all three within 0.4% — approximately holds.

And even that is not parameter-free: it needs one-loop running, a sharp
SUSY threshold at ~1 TeV, no threshold corrections, and a scheme choice. MSSM
unification remains a framework with falsifiable content (proton decay,
superpartners) — which is what distinguishes it from numerology — but its
α-related statement is weaker than v2 implied.

## 8. Reuse on a second constant (m_p/m_e = 1836.15267343)

6π⁵ = 1836.118109, relative error 1.88×10⁻⁵: four digits, when ten are needed.
Same framework, grammar scaled to magnitude (6 terms, ±40, 2.82×10¹¹):

- best fit 4.00×10⁻⁹ (relative 2.2×10⁻¹²): 26 − 30π − 23π² − 38π³ + 33π⁴ + 35e
- null, 600 targets on [1500, 2200]: median 1.09×10⁻⁸
- 25.8% of random numbers fitted better; 100% pass the 6π⁵-level error

Design lesson: a ±3 grammar over these constants tops out near 511 and silently
fails on targets of order 10³. `grammar_range()` reports the reachable interval.


## 8b. Power analysis — is there any grammar that can decide? (v2.2)

A test is only informative where it has *power*: a grammar must be rigid enough
that random targets usually **fail**, otherwise "α passes" means nothing. Sweeping
19 grammars (n = 4…14 terms, coefficient bounds 1…12; 200 random targets each,
identical procedure):

| n | c | Space | ε_min(α) | Median (random) | Pass rate | P(E_rand ≤ E_α) | α passes? | Selective? |
|---|---|---|---|---|---|---|---|---|
| 4 | 6 | 28,561 | 3.05×10⁻⁴ | 4.31×10⁻³ | 0.0% | 3.5% | fail | yes |
| 6 | 3 | 117,649 | 1.37×10⁻² | 1.42×10⁻³ | 0.0% | 99.5% | fail | yes |
| 8 | 3 | 5.76×10⁶ | 1.41×10⁻⁵ | 3.18×10⁻⁵ | 0.0% | 25.0% | fail | yes |
| 10 | 2 | 9.77×10⁶ | 3.86×10⁻⁵ | 1.70×10⁻⁵ | 0.0% | 82.5% | fail | yes |
| 10 | 3 | 2.82×10⁸ | 4.23×10⁻⁶ | 8.49×10⁻⁷ | 11.0% | 98.5% | fail | no |
| 12 | 2 | 2.44×10⁸ | 2.49×10⁻⁶ | 1.07×10⁻⁶ | 8.5% | 80.5% | fail | no |
| 12 | 3 | 1.38×10¹⁰ | 2.89×10⁻⁸ | 3.51×10⁻⁸ | 94.0% | 43.0% | **PASS** | no |
| 14 | 2 | 6.10×10⁹ | 1.59×10⁻⁷ | 3.92×10⁻⁸ | 91.0% | 95.0% | fail | no |
| 14 | 3 | 6.78×10¹¹ | 2.19×10⁻⁹ | 7.51×10⁻¹⁰ | 100.0% | 90.5% | **PASS** | no |

**Result: 0 of 19 grammars have both properties.**

- In all 14 selective grammars (pass rate < 5%), α passes **0/14** times. The
  median ε_min there is 6.85×10⁻³ against a tolerance of 1.22×10⁻⁷ — α would
  have to beat the median by **~56,000×** to pass.
- In the only grammars where α passes (12 terms ±3, 14 terms ±3), the pass rate
  is 94–100%: every random number passes, so the pass is uninformative.
- The transition sits near space ≈ span/tol ≈ 8.2×10⁸. Above it, everything
  passes; below it, nothing does. α never occupies the region in between.
- Best rank achieved in a selective grammar: 4 terms ±6, P(E_rand ≤ E_α) = 3.5%
  — yet ε_min = 3.05×10⁻⁴, still 2,500× above the tolerance. Ranking well and
  matching well are different things, and α does neither in the same grammar.

This is the sharpest statement the framework can make: **α is not distinguishable
from a random real at any level of grammar complexity where the test has power.**
Operationally, a "mathematically special" constant would show up as passing a
*selective* grammar — a small rigid grammar that reproduces it to ten digits
while failing on random numbers. No such grammar exists in this family for α.


## 8c. Detectability bound — the new result (v3)

### The law

Let a grammar contain N expressions whose values span S. Near any target the
density of achievable values is ρ ≈ N/S, so the distribution of ε_min is
approximately exponential with mean 1/ρ. Then the probability that a *random*
target is fitted at least as well as a candidate achieving error ε is

    p ≈ ρ ε ,        and since ε ≥ δ (the measurement precision),

    p_min ≈ ρ δ = N δ / S.

**The significance of any closed-form claim is capped by the size of the search,
divided by the measurement precision.** No amount of agreement can exceed this.

### Empirical check (i): is the null exponential?

| Grammar | n | mean ε_min | median | median/mean | KS vs exp. | KS 5% crit |
|---|---|---|---|---|---|---|
| A | 7,500 | 1.017×10⁻⁹ | 7.00×10⁻¹⁰ | 0.688 | 0.0115 | 0.0157 ✓ |
| A_b2 | 1,200 | 6.48×10⁻⁸ | 4.59×10⁻⁸ | 0.708 | 0.0157 | 0.0393 ✓ |
| B | 1,200 | 1.04×10⁻⁹ | 4.54×10⁻¹⁰ | 0.436 | 0.153 | 0.0393 ✗ |
| C | 10,000 | 1.76×10⁻⁷ | 7.65×10⁻⁸ | 0.434 | 0.150 | 0.0136 ✗ |

Exponential (median/mean = ln 2 = 0.693) where the value distribution is locally
uniform — grammars A and A_b2. B and C deviate because their bases cluster
achievable values near the target, so the *local* density exceeds N/S. The law
must therefore be written with the local density ρ̂, measured empirically.

### Empirical check (ii): does ρ̂ reproduce the pass rates?

Predicted pass rate = 1 − exp(−ρ̂ τ), τ = 1.22×10⁻⁷:

| Grammar | ρ̂ (measured) | Predicted | Observed |
|---|---|---|---|
| A | 9.83×10⁸ | 100.0% | 100.0% |
| A_b2 | 1.54×10⁷ | 84.8% | 84.8% |
| B | 9.62×10⁸ | 100.0% | 100.0% |
| C | 5.67×10⁶ | 50.0% | 63.8% |

Exact for A and A_b2, within 22% for C.

### The cap, tabulated

p_min = N δ / S with δ = 2.1×10⁻⁸ and S = 100:

| N (formulas considered) | p_min | Significance | Free decimal digits |
|---|---|---|---|
| 1 | 2.1×10⁻¹⁰ | 6.35σ | 0 |
| 10 | 2.1×10⁻⁹ | 5.99σ | 1 |
| 100 | 2.1×10⁻⁸ | 5.60σ | 2 |
| 1,000 | 2.1×10⁻⁷ | 5.19σ | 3 |
| 10⁴ | 2.1×10⁻⁶ | 4.74σ | 4 |
| 10⁶ | 2.1×10⁻⁴ | 3.71σ | 6 |
| 10⁸ | 2.1×10⁻² | 2.31σ | 8 |
| 10¹⁰ | 1 | 0σ | 10 |
| 6.78×10¹¹ | 1 | 0σ | 11.8 |

**A 5σ claim requires N < 1.4×10³ — at most about three free decimal digits.**
A formula with six free digits caps at 3.7σ; with nine, at 1.3σ. The
6.78×10¹¹-expression grammar would require |err| < 4.3×10⁻¹⁷, i.e. *below double
precision* (2.2×10⁻¹⁶ relative): the agreement demanded is numerically
unreachable, not merely unachieved. That is the single most quotable consequence
of the bound — no amount of care in constructing a formula can supply it.

| Grammar | N | ε needed for 5σ | α's ε_min | Detected? |
|---|---|---|---|---|
| A | 6.78×10¹¹ | 4.3×10⁻¹⁷ | 2.19×10⁻⁹ | no |
| B | 6.78×10¹¹ | 4.3×10⁻¹⁷ | 3.65×10⁻¹⁰ | no |
| C | 3.49×10⁹ | 8.3×10⁻¹⁵ | 4.25×10⁻⁹ | no |
| A_b2 | 6.10×10⁹ | 4.8×10⁻¹⁵ | 1.59×10⁻⁷ | no |

## 8d. Positive control — is the instrument actually sensitive? (v3)

The audit so far only used negative controls. Planted-signal test: 120 targets
that **are** exact grammar expressions in [100, 200], perturbed by known noise,
scored against the empirical null (5% detection threshold ε_crit = 5.26×10⁻¹¹;
grammar resolution 1/ρ̂ = 1.02×10⁻⁹).

| Noise σ | Detection rate | Median ε_min | Reading |
|---|---|---|---|
| 0 | 100% | 7.1×10⁻¹⁵ | exact membership |
| 10⁻¹³ | 100% | 7.8×10⁻¹⁴ | resolved |
| 10⁻¹¹ | 100% | 6.1×10⁻¹² | resolved |
| 3×10⁻¹¹ | 94% | 1.8×10⁻¹¹ | resolved |
| 10⁻¹⁰ | 32% | 7.6×10⁻¹¹ | transition |
| 10⁻⁹ | 7% | 4.1×10⁻¹⁰ | chance |
| 10⁻⁸ | 3% | 6.6×10⁻¹⁰ | chance |
| 10⁻⁷ | 5% | 8.0×10⁻¹⁰ | chance |

The instrument works: it resolves grammar membership cleanly while the
perturbation stays below its own resolution, and loses all power above it.

**α sits at ε_min = 2.19×10⁻⁹ — 41.6× above the 5% threshold and about 2× the
grammar's resolution.** That is chance level. α is not "grammar-like" in any
sense beyond the one every number shares at this precision.


## 8e. Positive control on a second grammar (v3.1)

The v3 control ran on grammar A only. Grammar C (10 terms, ±4, 3.49×10⁹
expressions): ρ̂ = 5.67×10⁶, resolution 1/ρ̂ = 1.76×10⁻⁷, 5% threshold
ε_crit = 5.27×10⁻⁹. Planted expressions, 120 targets, same protocol:

| Noise σ | Detected | Median ε_min |
|---|---|---|
| 0 | 100% | 0 |
| 10⁻⁹ | 100% | 6.8×10⁻¹⁰ |
| 10⁻⁸ | 41% | 6.6×10⁻⁹ |
| 10⁻⁷ | 14% | 3.6×10⁻⁸ |
| 3×10⁻⁷ | 9% | 3.7×10⁻⁸ |
| 10⁻⁶ | 10% | 4.4×10⁻⁸ |
| 10⁻⁵ | 11% | 5.6×10⁻⁸ |

Same shape as grammar A: full sensitivity below the grammar's resolution, chance
level above it. The control is a property of the framework, not of one grammar.

## 8f. Third constant: sin²θ_W = 0.23122 ± 0.00004 (v3.1)

Grammar A, null of 500 targets on [0, 1]:

- best fit 0.231219999139718 — ε_min = 8.60×10⁻¹⁰
- null median 7.38×10⁻¹⁰, local density ρ̂ = 9.99×10⁸
- P(E_random ≤ E_target) = 55.8%
- pass rate at its own precision (4×10⁻⁵) = 100%
- p_min = ρ̂δ = 9.99×10⁸ × 4×10⁻⁵ = **4.0×10⁴** — no significance possible at all

The bound scales linearly in δ, so a *coarse* constant is strictly harder to
certify than a precise one: the null density is unchanged while the tolerance
grows by 2,000×. Any 5-digit constant is trivially fittable and never
certifiable by a large grammar. Same verdict as α and m_p/m_e.

## 9. Limitations

1. One grammar family; products, ratios, nested powers and logs need their own
   nulls. The method generalises, the numbers do not.
2. The null interval [100, 200] is a modelling choice; it should match the prior
   range of the constant.
3. 7,500 rather than 10,000 targets for the 6.78×10¹¹ grammar (107 ms/target,
   wall-clock limit). The percentile stabilises well below this n.
4. Reference values are unsettled (χ² = 27.1 / 3 dof). §4 must be redone when
   the measurements are reconciled.
5. **Negative result about coincidence, not about physics.** Nothing here
   disproves a deeper mathematical origin for α; it shows numerical agreement
   cannot establish one.

## 10. Verdict

The instrument is now calibrated in both directions. The negative controls show
α is indistinguishable from a random real (rank 4th–91st percentile depending on
grammar; 64–100% of random numbers pass; every grammar's description is longer
than the number it encodes). The positive control shows the test *can* detect a
special constant — cleanly, down to perturbations of ~10⁻¹¹ — so the negative
result is a statement about α, not about the method's blindness.

The general result is the detectability bound: **p_min ≈ ρ̂δ**, so the
significance of any closed-form claim is capped by how many expressions the
author was willing to consider. A 5σ claim permits about three free decimal
digits. Every numerological claim about a ten-digit constant in the literature
uses thousands to billions, and is therefore capped at 1–4σ before any physics
is discussed.

α is not mathematically special in any sense this framework can resolve, and the
framework now states precisely how special a constant would have to be for that
to change.

## 11. Files

- `numerology_audit.py` — framework (`bench`, `run`, `grammar_range`)
- `audit_v21.py` — the v2.1 checks in this note
- `power_analysis.py`, `power_sweep.json` — the v2.2 grammar sweep
- `detectability_bound.py` — the v3 bound, exponential-null test, per-grammar cap
- `positive_control.py` — the v3 planted-signal sensitivity curve
- `upgrade_v31.py` — v3.1: control on grammar C, and sin²θ_W
- `null_*.npz`, `null_summary.json` — raw null runs and analysis
