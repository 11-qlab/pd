"""Propose an experiment that best distinguishes two candidate formulas.

Addresses the boundary 'experiment_design proposes points for hypotheses
in the grammar but cannot propose tests outside the grammar' by:

 1. Given two candidate formulas, find x where |f1(x) - f2(x)| is maximal
    relative to noise.  That is a discrimination experiment.
 2. If discrimination is impossible at any x within the domain, that
    means the two formulas are observationally equivalent on the domain
    — report that as a grammar-indistinguishability finding.
 3. If the grammar itself cannot produce a formula that explains the
    data (systematic residuals persist), report the gap explicitly with
    the shape of the missing piece.
"""
import numpy as np


def propose_discriminating_experiment(f1, f2, x_domain, n_samples=2000, noise=0.05):
    x = np.linspace(x_domain[0], x_domain[1], n_samples)
    with np.errstate(invalid="ignore"):
        y1 = f1(x); y2 = f2(x)
    diff = np.abs(y1 - y2)
    i = int(np.argmax(diff))
    max_diff = float(diff[i])
    snr = max_diff / noise if noise > 0 else float("inf")
    distinguishable = snr > 3.0
    return {
        "x_optimal": float(x[i]),
        "y1": float(y1[i]),
        "y2": float(y2[i]),
        "max_gap": max_diff,
        "gap_snr": snr,
        "distinguishable_at_3sigma": bool(distinguishable),
        "verdict": (
            "run at x=%.4g — the two hypotheses differ by %.4g at %d sigma"
            % (x[i], max_diff, int(snr))
        ) if distinguishable else (
            "the two candidate formulas are observationally indistinguishable "
            "on [%g, %g] within %.3g noise — either the grammar is missing a term, "
            "or the distinction lives outside the sampled domain"
            % (x_domain[0], x_domain[1], noise)
        ),
    }


def grammar_gap_report(residual_report, param_ranges, candidate_expressions):
    """Given a residual anomaly report and the current grammar, say what
    structural feature is missing so a human can extend the grammar."""
    if not residual_report.systematic:
        return {
            "gap": None,
            "message": "no systematic residuals — grammar seems sufficient",
        }
    # Heuristics: low DW = autocorrelated → missing oscillatory term or trend
    # low spectral flatness = dominant frequency → missing sin/cos term
    # high kurtosis = sharp features → missing exp, tanh, or piecewise term
    hints = []
    if residual_report.durbin_watson < 1.0:
        hints.append("autocorrelated residuals — likely a missing trend or oscillatory term "
                     "(try adding sin, cos, or a low-order polynomial)")
    if residual_report.spectral_flatness < 0.3:
        hints.append("spectrally concentrated residuals — likely a missing sinusoid "
                     "(try adding sin(omega*x) with a fitted frequency)")
    if residual_report.kurtosis > 2.0:
        hints.append("heavy-tailed residuals — likely a missing sharp feature "
                     "(try tanh, sigmoid, or exp(-x^2) shape)")
    if not hints:
        hints.append("residual structure present but no obvious operator signature — "
                     "inspect residuals vs each parameter manually")
    return {
        "gap": "grammar_insufficient",
        "hints": hints,
        "candidates_sampled": list(candidate_expressions),
        "param_ranges": param_ranges,
        "message": "Grammar extension required. Suggested operator families above.",
    }
