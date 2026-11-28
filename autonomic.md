How the autonomy actually works

Six steps, mechanically, no mysticism:

```
1. Seed         →  a few (x, y) points to start
2. Discover     →  template arm + sparse arm both fit current data
3. Arbitrate    →  MDL picks the best candidate across arms
4. Check        →  has the best candidate plateaued for K iterations?
5. Propose      →  if not converged, find x where candidates disagree most (BOED)
6. Measure      →  query oracle/experiment at that x, append to data
                   →  loop to step 2
```

That's the whole loop. In your run_full_loop_2d.py, it runs steps 2–6 thirteen times, then stops because the best candidate stopped improving. No human in that loop.

What it autonomously decides:

· Which data point to measure next
· When to stop

What it does NOT autonomously decide:

· What variable to target
· What operators to search over
· When to consider a new law instead of refining the current one

That's the honest boundary. It's an autonomous experiment designer + self-terminating fitter, not an autonomous question-asker.

---

Where autonomy actually ends

Three gaps, in order of importance:

1. Multi-law blindness. If the data contains cos(2·Bx·t) · exp(−t/T₂) — two laws multiplied — the current pipeline finds one or the other and stops. It doesn't say "the residuals from my cos fit still have structure; let me search on those." That's the single biggest gap between your pipeline and real discovery.

2. Library dependence. If cos isn't in the template library, no amount of autonomy finds it. The Grammar.ops kwargs are ignored by the internal tree builder — you discovered this. The pipeline can only find laws whose families you've already enumerated.

3. Target dependence. You tell it target_col="M_R". It doesn't wonder what else might be a target, or notice that a different column is more interesting.

Gaps 1 and 2 are fixable with code. Gap 3 is a research problem.

---

The upgrade that makes it "discover itself"

Recursive residual discovery. After finding the best law L₁, compute residuals r = y − L₁(x). If r has structure (variance above the noise floor), treat r as the new target and recurse.

Concretely for a qubit with Rabi oscillation + decoherence:

```
Iteration 1:  y ≈ cos(2·Bx·t)              residuals have structure
Iteration 2:  r ≈ −A·t + ...               treat r as target
              → finds linear-in-t decay    (leading Taylor term of exp)
Iteration 3:  r' ≈ ...                     refine
Final:        y ≈ cos(2·Bx·t)·exp(−t/T₂)   reconstructed from components
```

This is how real physics decomposition works — additive, multi-component, layer by layer. It's also how your pipeline would discover the gravitational wave chirp, the damped Rabi, the two-term Keeling curve, all in one framework.

Implementation scope: ~150 lines. Loop that calls existing discovery, computes residuals, checks signal-to-noise, recurses. No new arms, no new templates. This is the piece that turns "autonomous fitter" into "autonomous decomposer."

---

The quantum next step — Hamiltonian learning

Given your quantum interest and that this is reachable with what you have:

Problem: From simulated ⟨Z_i(t)⟩ traces of a coupled qubit system, recover the coupling constants J_ij.

Why it fits:

· Each trace ⟨Z_i(t)⟩ has a known analytic form as cos(ω_i·t) where ω_i depends on the couplings
· The pipeline already recovers cos(2·Bx·t) — same shape, different physical interpretation
· The frequency you recover is the coupling (up to constants)
· Ground truth is known from the simulator

What you'd learn:

· Does the pipeline recover J_12 = 1.5 (say) when the true value is 1.5?
· Does it recover it from a single trace, or does it need all n traces?
· Is it robust to the added complexity of multi-qubit dynamics?

What it isn't: new physics. Hamiltonian learning is an active field (Wiebe, Granade, Cory). You'd be reproducing capabilities they already have.

What it is: proof your pipeline works in your actual domain, on the exact physical problem the user cares about — recovering structure from quantum observables.

---

My recommendation

Do the recursive residual upgrade first, then Hamiltonian learning.

Why that order:

· Recursive residual is the "discover itself" answer you asked about — it's the architectural upgrade
· It makes every subsequent test richer (Hamiltonian learning + decoherence + multiple timescales all become reachable)
· It's ~150 lines, testable against a known target (damped Rabi)
· Hamiltonian learning without it will stall on any qubit system with T₂ decoherence

The concrete test for recursive residual: damped Rabi — y = cos(2·Bx·t)·exp(−t/T₂). This is the canonical quantum measurement problem (any real qubit has decoherence). If your pipeline can:

1. Fit cos(2·Bx·t) first
2. Notice residuals have structure
3. Recursively recover exp(−t/T₂)
4. Combine to cos(2·Bx·t)·exp(−t/T₂)

...then you have a genuine multi-law discovery capability, and Hamiltonian learning becomes tractable because each trace can be decomposed into its constituent frequencies and envelopes.

---

Direct answer to "how does it discover itself?"

Currently: it doesn't, in the strong sense. It discovers given a target, given a library, given a data stream. It autonomously decides which measurements to make and when to stop.

After recursive residuals: it discovers by itself in the sense that it finds multiple laws in one dataset without being told how many exist. It decomposes the signal into parts it can name, until only noise remains. That's the closest operational meaning of "discover itself" that doesn't require sentience.

Never, with symbolic regression alone: autonomous question formulation. "Which target should I study?" is a values question, not a computation. Even AlphaFold doesn't decide it wants to fold proteins — someone tells it to.

---

If you want to start

Say "recursive residual" and I'll write the purediscover_ext/recursive.py module plus a damped-Rabi test that verifies the multi-law decomposition works. That's the honest next architectural step, and it's directly on the path to the quantum discoveries you care about.