# Abstract

We deploy a cross-validated symbolic-regression pipeline with an
LLM-driven grammar proposer on hydride superconductor Tc datasets.
Across three homogeneous regime splits (23 lanthanide rows, 9 middle-
coupling rows, 11 strong-coupling MH18 rows) plus a 15-row curated
experimental dataset and a 921-row pooled dataset, the pipeline
produces four calibrated verdicts (PROMISING, CANDIDATE,
MEASURED_CIRCULAR, NO_IMPROVEMENT) with zero false-positive findings
across 8 automated passes.

The central result is a sharp validity boundary at λ ≈ 1.5 in the
McMillan family of Tc formulas. Cross-validated RMSE jumps 16–28×
across this boundary (3.5–4.8 K for λ<1.5; 64–99 K for 1.5≤λ<2.5;
123–401 K for λ≥2.5). The failure mode above the boundary splits
into two distinct behaviours: at 1.5≤λ<2.5, cross-seed ratio stays
low (0.07–0.23), indicating systematic bias; at λ≥2.5, cross-seed
ratio rises to 0.29–0.95, indicating overfit and data scarcity in
the activation region.

Two specific diagnostic findings follow: (i) the LLM-generated
tanh(λ−2) correction, designed to extend validity to high λ, makes
the strong-coupling fit worse (162 K vs 123 K for the simpler
baseline); (ii) a pure 4-parameter power law is stably bad across
all three regimes (cross-seed 0.014–0.055), while the McMillan
family is sharply good below λ=1.5 and sharply bad above it.

Together these results quantify the boundary at which a symbolic-
regression model class stops containing the data-generating process,
and demonstrate that grammar extensions require data density in
the region where the correction activates.
