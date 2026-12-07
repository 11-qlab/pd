# Numerology Audit v3

A reproducible negative-control benchmark for closed-form claims about physical
constants. Target studied: 1/α = 137.035999177(21). Reusable for any constant.

## What it does

Given a target number and a grammar (integer coefficients × mathematical
constants), it answers three separate questions:

1. **How well can the grammar fit it?** — exhaustive meet-in-the-middle search,
   verified against brute force. Not sampling.
2. **How well does the same grammar fit random numbers?** — the empirical null
   distribution of ε_min, and P(E_random ≤ E_target).
3. **Is the grammar selective, and how special would the target have to be?** —
   pass rate at the measurement tolerance, a complete two-part description
   length, and a derived detectability bound p_min ≈ ρ̂·δ.

## Quick start

    pip install -r requirements.txt
    python numerology_audit.py bench                  # time the search
    python numerology_audit.py run A 200 7 out.npz   # null run, 200 targets
    python analyze_nulls.py                          # percentiles + MDL
    python detectability_bound.py                    # the v3 bound
    python positive_control.py                       # sensitivity curve
    python power_analysis.py                         # grammar sweep
    python demo_mu.py                                # reuse on m_p/m_e

## Files

| File | Purpose |
|---|---|
| `numerology_audit.py` | framework: grammars, exhaustive search, `bench`/`run`, `grammar_range` |
| `analyze_nulls.py` | percentiles, pass rates, MDL from the `.npz` runs |
| `audit_v21.py` | per-determination compatibility, precision matching, complete MDL |
| `power_analysis.py` | grammar sweep: selectivity vs whether α passes |
| `detectability_bound.py` | the bound p_min ≈ ρ̂δ; exponential-null test |
| `positive_control.py` | planted-signal sensitivity curve |
| `parallel_run.py` | multiprocessing benchmark |
| `demo_mu.py` | reuse on m_p/m_e = 1836.15267343 |
| `nulls/` | raw null runs (`.npz`), `null_summary.json`, `power_sweep.json` |
| `report/numerology_audit_report.md` | the v3 write-up |

## Headline results

| Grammar | n | ε_min(α) | Median (random) | P(E_rand ≤ E_α) | Pass rate | Compression |
|---|---|---|---|---|---|---|
| A: 14 terms ±3 | 7,500 | 2.19×10⁻⁹ | 7.00×10⁻¹⁰ | 88.7% | 100% | −7.8 bits |
| B: alt basis | 1,200 | 3.65×10⁻¹⁰ | 4.54×10⁻¹⁰ | 42.2% | 100% | −5.2 bits |
| C: 10 terms ±4 | 10,000 | 4.25×10⁻⁹ | 7.65×10⁻⁸ | 3.9% | 63.8% | −1.2 bits |
| A_b2: 14 terms ±2 | 1,200 | 1.59×10⁻⁷ | 4.59×10⁻⁸ | 91.2% | 84.8% | −7.2 bits |

- α's rank moves from the 4th to the 91st percentile on arbitrary grammar choices.
- 64–100% of random numbers pass the measurement tolerance: the grammars are
  non-selective, so "my formula matches to nine digits" carries no information.
- No grammar compresses: every description is longer than the number it encodes.
- Power sweep: 0 of 19 grammars have both selectivity and a passing α.
- Positive control: the test *does* detect planted signals, cleanly down to
  perturbations of ~10⁻¹¹, and loses power above its resolution (~10⁻⁹).
- Detectability bound: p_min ≈ ρ̂δ. A 5σ claim permits ~3 free decimal digits.

## Should you run this on a GPU / Colab?

**No — and the reason is scientific, not just technical.**

1. **The workload is GPU-hostile.** The inner loop is `np.searchsorted` on an
   823k-element sorted array plus a gather and a min: binary search with
   divergent branches, latency-bound, not throughput-bound. GPUs are built for
   the opposite. Measured here: 119 ms/target on 1 core, and 2 cores gave
   0.96× — no gain at all, because the pod is memory/latency limited.
2. **The search space cannot be materialized on any device.** 6.78×10¹¹ values
   at 8 bytes = 5.4 TB. The meet-in-the-middle structure is what makes it
   feasible; a GPU would not change that.
3. **More compute makes the answer *worse*.** By the detectability bound,
   significance scales as 1/N. Doubling the grammar on a GPU halves the
   achievable significance. Scaling up is self-defeating.
4. **Colab gives you fewer cores than you think.** Free tier is ~2 vCPU, the
   same as this sandbox. The only real speedup available is embarrassingly
   parallel across *targets* (thousands of independent searches) — a
   many-core CPU machine, not a GPU.

If you want the 10,000-target null at the 6.78×10¹¹ grammar, run `run` in
batches of ~2,000 (each ≈ 215 s) or parallelize across targets on a 16–64 core
box. That is the whole optimisation.

## Scope and caveats

- One grammar family. Products, ratios, nested powers and logs need their own
  null runs; the method generalises, the numbers do not.
- The null interval [100, 200] is a modelling choice; match it to the prior
  range of the constant under study.
- Reference values for α are themselves unsettled (χ² = 27.1 / 3 dof). The
  per-determination table in the report should be redone when they reconcile.
- **This is a negative result about coincidence, not about physics.** It does not
  disprove a deeper mathematical origin for α; it shows numerical agreement
  cannot establish one.

## Requirements

Python ≥ 3.9, numpy, mpmath. No GPU, no network, no data downloads.
