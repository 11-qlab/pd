# PureDiscover RT — Riemann Theory

A standalone RT extension scaffold for PureDiscover. It includes typed expression
grammar, candidate definitions, a guarded research state machine, analytic/prime/
spectral/formal routing, numerical and symbolic checks, counterexample search,
Lean integration, reports, datasets and tests.

**This package does not prove the Riemann Hypothesis.** Finite zero checks,
numerical agreement, spectral statistics and symbolic samples cannot establish
a universal theorem. The Lean file is an interface placeholder containing `sorry`
and is explicitly rejected as a proof-quality artifact.

## Install and run

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,numeric,symbolic]"
pytest
python -m purediscover_rt.cli baseline
python -m purediscover_rt.cli discover --domain analytic
python -m purediscover_rt.cli validate RT-001
```

Lean 4/Mathlib is optional. Install separately, then run
`python -m purediscover_rt.cli lean-check --file lean/RT/RiemannHypothesis.lean`.

## Integration

Copy `purediscover_rt/`, `datasets/riemann/`, `experiments/riemann/`,
`tests/test_rt/`, and `lean/RT/` into your PD checkout. Existing PD modules are
not modified. See `docs/PD_INTEGRATION.md`.

## Mathematical constraints

The Dirichlet series and Euler product are asserted only for Re(s)>1.
The nontrivial-zero predicate refers to the analytically continued zeta function
and the critical strip 0<Re(s)<1. The completed zeta function is
xi(s)=1/2*s*(s-1)*pi^(-s/2)*Gamma(s/2)*zeta(s), with xi(s)=xi(1-s).
RH states that every nontrivial zero has real part 1/2.

A proof acceptance pipeline must pin Lean/Mathlib versions, record assumptions,
check a complete proof without `sorry`, and undergo independent audit.
