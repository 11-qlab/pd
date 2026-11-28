# Abstract

We present a cross-validated symbolic-regression pipeline with LLM-driven
grammar extension and a four-check adoption gate (CV stability, baseline
improvement, feature compatibility, residual cleanliness). Applied to
hydride superconductor datasets ranging from 24 to 921 measurements, the
pipeline produces four distinct verdicts (PROMISING, CANDIDATE,
MEASURED_CIRCULAR, NO_IMPROVEMENT) with zero false-positive findings
across eight automated passes.

The central quantitative result is a 9–59× cross-validated error gap at
fixed n and fixed model complexity between experimental and DFT-computed
hydride critical temperatures. At n=24, six McMillan-family and power-law
forms achieve CV-RMSE 28–31 K on 24 experimental hydride Tc measurements
with paired theoretical λ and ω_log, but 0.5–4 K on 24-row subsamples of
921 DFT-computed hydrides. The experimental data exhibits a monotone
cross-seed identifiability curve (CV std/mean drops 0.28 → 0.04 from n=6
to n=24). The DFT subsamples do not, because pooling 921 rows from three
sources (ar5iv table, JARVIS-DFT, CompSC) creates a heterogeneous
population whose between-subsample variance exceeds the noise floor of
the fit.

We conclude that symbolic-regression identifiability on physical data is
determined by the containment of the data-generating process in the model
class, not by sample size or parameter count. The pipeline's four-verdict
architecture is one concrete way to enforce this discipline
automatically.
