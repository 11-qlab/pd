"""Known closed-form laws that SR results are compared against.

Each benchmark returns (predictions, formula_str, reference_doi_or_arxiv).
"""
import numpy as np


def allen_dynes(lam, wlog, mu_star):
    """Allen-Dynes / McMillan Tc formula. Reference: Allen & Dynes 1975 PRB 12, 905.

        Tc = (wlog / 1.2) * exp(-1.04*(1+lam) / (lam - mu_star*(1+0.62*lam)))
    """
    lam = np.asarray(lam, float)
    wlog = np.asarray(wlog, float)
    mu = np.asarray(mu_star, float)
    denom = lam - mu * (1 + 0.62 * lam)
    with np.errstate(invalid="ignore", divide="ignore"):
        expo = -1.04 * (1 + lam) / denom
        pred = (wlog / 1.2) * np.exp(np.clip(expo, -50, 50))
    pred = np.where(denom > 0, pred, 0.0)
    return pred, "Tc = (wlog/1.2) exp[-1.04(1+lam)/(lam - mu*(1+0.62lam))]", "PRB 12, 905 (1975)"


def kerr_qnm_fit(M, a):
    """Berti-Cardoso-Will leading-order QNM fit for l=m=2, n=0.

        f_R * M  ~=  0.055 / (1 + 0.7*a)
        f_I * M  ~=  0.055 * (1 - a)^0.45  /  (2*pi)
    Reference: Berti, Cardoso & Will 2006 PRD 73, 064030.
    """
    M = np.asarray(M, float); a = np.asarray(a, float)
    f_R = 0.055 / (M * (1 + 0.7 * a))
    f_I = 0.055 * (1 - a) ** 0.45 / (2 * np.pi * M)
    return f_R, f_I, "BCW 2006 PRD 73, 064030"


def sisso_tc_formula(lam, wlog, mu_star):
    """Reference SISSO Tc fit (2024 hydride paper). Placeholder form used for
    parity testing; replace with exact coefficients from the paper if
    data/quantum/eliashberg_sisso_runs.zip exposes them.

    Baseline behaviour: log-log linear model in (lambda, wlog).
    """
    lam = np.asarray(lam, float)
    wlog = np.asarray(wlog, float)
    mu = np.asarray(mu_star, float)
    pred = np.exp(0.6 * np.log(np.clip(wlog, 1e-6, None))
                  + 1.4 * np.log(np.clip(lam, 1e-6, None))
                  - 0.9 * mu)
    return pred, "Tc = wlog^0.6 * lam^1.4 * exp(-0.9*mu)", "reference SISSO fit (parity only)"


def benchmark_dataset(dataset, sr_predictions=None, benchmark_name="allen_dynes"):
    """Compare SR predictions to a benchmark formula on the same inputs."""
    X = dataset["X"]
    y_true = dataset["y"]
    if benchmark_name == "allen_dynes":
        pred, formula, ref = allen_dynes(X[:, 0], X[:, 1], X[:, 2])
    elif benchmark_name == "kerr_qnm":
        f_R, _, ref = kerr_qnm_fit(X[:, 0], X[:, 1])
        pred, formula = f_R, "f_R = 0.055/(M(1+0.7a))"
    elif benchmark_name == "sisso":
        pred, formula, ref = sisso_tc_formula(X[:, 0], X[:, 1], X[:, 2])
    else:
        raise ValueError(f"unknown benchmark {benchmark_name}")
    mask = np.isfinite(pred) & np.isfinite(y_true)
    pred = pred[mask]; yy = y_true[mask]
    bench_rmse = float(np.sqrt(np.mean((pred - yy) ** 2))) if len(yy) else None
    bench_mape = float(np.mean(np.abs((pred - yy) / np.where(yy == 0, 1, yy)))) if len(yy) else None
    out = {
        "benchmark": benchmark_name,
        "formula": formula,
        "reference": ref,
        "n": int(len(yy)),
        "benchmark_rmse": bench_rmse,
        "benchmark_mape": bench_mape,
    }
    if sr_predictions is not None:
        sr_p = np.asarray(sr_predictions, float)[mask]
        sr_rmse = float(np.sqrt(np.mean((sr_p - yy) ** 2)))
        sr_mape = float(np.mean(np.abs((sr_p - yy) / np.where(yy == 0, 1, yy))))
        out["sr_rmse"] = sr_rmse
        out["sr_mape"] = sr_mape
        out["sr_beats_benchmark"] = bool(sr_rmse < bench_rmse)
        out["improvement_factor"] = bench_rmse / sr_rmse if sr_rmse > 0 else float("inf")
    return out
