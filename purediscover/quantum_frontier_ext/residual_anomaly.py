"""Residual structure detector with corrected noise estimation."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class AnomalyReport:
    n: int
    rms: float
    noise_sigma_estimate: float
    snr_per_point: np.ndarray
    max_abs_snr: float
    kurtosis: float
    skewness: float
    durbin_watson: float
    spectral_flatness: float
    kurt_threshold: float
    dw_threshold: float
    sf_threshold: float
    systematic: bool
    candidate_anomaly_idx: list = field(default_factory=list)
    interpretation: str = ""


def _noise_sigma(r):
    r = np.asarray(r, float)
    n = len(r)
    if n < 4:
        return float(np.std(r, ddof=1) if n > 1 else 1.0)
    med = np.median(r)
    mad = np.median(np.abs(r - med))
    sigma_mad = mad / 0.6745
    diffs = np.diff(r)
    mad_d = np.median(np.abs(diffs - np.median(diffs)))
    sigma_diff = mad_d / (0.6745 * np.sqrt(2))
    return float(max(sigma_mad, sigma_diff, 1e-12))


def _durbin_watson(r):
    if len(r) < 2:
        return np.nan
    num = float(np.sum(np.diff(r) ** 2))
    den = float(np.sum(r ** 2))
    return num / den if den > 0 else np.nan


def _spectral_flatness(r):
    if len(r) < 8:
        return np.nan
    f = np.abs(np.fft.rfft(r))[1:]
    if len(f) < 4 or np.any(f <= 0):
        return np.nan
    return float(np.exp(np.mean(np.log(f))) / np.mean(f))


def scan_residuals(y_true, y_pred, label=""):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    r = y_true - y_pred
    n = len(r)
    sig = _noise_sigma(r)
    snr = r / sig

    # Sample-size-aware thresholds for white Gaussian residuals
    kurt_se = np.sqrt(24.0 / max(n, 4))
    kurt_thresh = max(4.0, 5.0 * kurt_se)
    dw_thresh = 2.0 - 3.0 * np.sqrt(4.0 / max(n, 4))
    dw_thresh = float(min(1.5, max(0.8, dw_thresh)))
    sf_thresh = 0.25

    kurt = float(np.mean(((r - np.mean(r)) / sig) ** 4) - 3) if sig > 0 else 0.0
    skew = float(np.mean(((r - np.mean(r)) / sig) ** 3)) if sig > 0 else 0.0
    dw = _durbin_watson(r)
    sf = _spectral_flatness(r)

    triggers = []
    if not np.isnan(dw) and dw < dw_thresh:
        triggers.append(f"DW={dw:.2f} < {dw_thresh:.2f} (autocorrelation)")
    if not np.isnan(sf) and sf < sf_thresh:
        triggers.append(f"flatness={sf:.2f} < {sf_thresh} (spectral peak)")
    if abs(kurt) > kurt_thresh:
        triggers.append(f"|kurt|={abs(kurt):.2f} > {kurt_thresh:.2f} (heavy tails)")
    systematic = len(triggers) > 0

    thr_snr = 4.0
    idx = [int(i) for i in np.where(np.abs(snr) > thr_snr)[0]]

    if systematic:
        interp = "SYSTEMATIC: " + "; ".join(triggers)
    elif idx:
        interp = f"{len(idx)} point(s) exceed {thr_snr}sigma — review"
    else:
        interp = "consistent with noise"

    return AnomalyReport(
        n=n, rms=float(np.sqrt(np.mean(r ** 2))),
        noise_sigma_estimate=sig, snr_per_point=snr,
        max_abs_snr=float(np.max(np.abs(snr))) if len(snr) else 0.0,
        kurtosis=kurt, skewness=skew, durbin_watson=dw, spectral_flatness=sf,
        kurt_threshold=kurt_thresh, dw_threshold=dw_thresh,
        sf_threshold=sf_thresh,
        systematic=systematic, candidate_anomaly_idx=idx,
        interpretation=f"[{label}] {interp}",
    )


def classify_residual(report):
    if report.systematic:
        return "outside_grammar_or_wrong_formula"
    if report.candidate_anomaly_idx:
        return "outliers_need_review"
    return "clean_fit"
