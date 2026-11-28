"""Apply SISSO 2021 formula to the 227 real hydride rows and compare to P3.

SISSO formula (from SISSO.out, round_1/trial_0):
    descriptor = ws^2*(lambda - mu) + mu*lambda - ws - lambda
    ratio_1_pred = 0.2856518086 - 0.7032659916 * descriptor
    T_Eliash_pred = ratio_1_pred * T_McMillan

The mapping ws <-> omega_log is unknown from the SISSO output alone, so we
sweep plausible scales and report best/worst.  If the best scale is
unphysical, the comparison is void.
"""
import csv
import json
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
QDIR = REPO_ROOT / "data" / "quantum" / "eliashberg"

SISSO_COEF  = -0.7032659916
SISSO_INTER =  0.2856518086


def load_real_with_mcmillan():
    files = ["data_hydrides.csv", "data_literature.csv",
             "data_calculated.csv", "data_AD29.csv"]
    rows = []
    per_file = {}
    for name in files:
        p = QDIR / name
        if not p.exists():
            continue
        with open(p, newline="") as f:
            rdr = list(csv.reader(f))
        if len(rdr) < 2:
            continue
        header = [h.strip() for h in rdr[0]]
        def col(*names):
            for n in names:
                for i, h in enumerate(header):
                    if h.strip().lower() == n.lower():
                        return i
            return None
        c_T   = col("T_Eliash", "Tc", "TC")
        c_lam = col("lambda")
        c_w   = col("omega_log")
        c_mu  = col("mu*", "mu_star")
        c_mc  = col("T_McMillan")
        if any(c is None for c in (c_T, c_lam, c_w, c_mu, c_mc)):
            print(f"  {name}: missing column, skipping")
            continue
        cnt = 0
        for r in rdr[1:]:
            try:
                T   = float(r[c_T]);   lam = float(r[c_lam])
                w   = float(r[c_w]);   mu  = float(r[c_mu])
                mc  = float(r[c_mc])
                if 0.5 <= T <= 350 and 0.1 <= lam <= 10 and \
                   1 <= w <= 5000 and 0.01 <= mu <= 0.5 and mc > 0:
                    rows.append((lam, w, mu, T, mc, name))
                    cnt += 1
            except Exception:
                continue
        per_file[name] = cnt
    return rows, per_file


def sisso_predict(rows, ws_scale):
    lam = np.array([r[0] for r in rows])
    w   = np.array([r[1] for r in rows])
    mu  = np.array([r[2] for r in rows])
    mc  = np.array([r[4] for r in rows])
    ws  = w / ws_scale
    desc = ws**2 * (lam - mu) + mu*lam - ws - lam
    ratio = SISSO_INTER + SISSO_COEF * desc
    return ratio * mc


def p3_predict(rows, A, B):
    lam = np.array([r[0] for r in rows])
    w   = np.array([r[1] for r in rows])
    return A * w * np.exp(-B / lam)


def rmse(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    return float(np.sqrt(np.mean((y[m] - p[m]) ** 2))) if m.any() else None


def main(out_path="sisso_headtohead.json"):
    rows, per_file = load_real_with_mcmillan()
    print(f"loaded {len(rows)} real rows with T_McMillan")
    for name, cnt in per_file.items():
        print(f"  {name:25s} {cnt:4d}")
    if not rows:
        print("no rows loaded — check column names in CSVs")
        return

    y_true = np.array([r[3] for r in rows])

    # P3 baseline (constrained fit from prior run)
    A_p3, B_p3 = 8.0221, 2.4198
    p3 = p3_predict(rows, A_p3, B_p3)
    p3_rmse = rmse(y_true, p3)
    print(f"\nP3 (constrained): Tc = {A_p3:.4f}*omega_log*exp(-{B_p3:.4f}/lambda)")
    print(f"  RMSE on all {len(rows)} real rows: {p3_rmse:.3f} K")

    print(f"\nSISSO formula across ws_scale grid "
          f"(ws = omega_log / scale):")
    print(f"  {'scale':>8s}  {'RMSE(K)':>10s}  {'pred range':>24s}")
    sisso_results = {}
    best = None
    for scale in [50, 75, 100, 120, 130, 133, 140, 150, 175, 200, 250, 300, 400, 500]:
        try:
            pred = sisso_predict(rows, ws_scale=scale)
            r = rmse(y_true, pred)
            if r is None:
                continue
            finite = pred[np.isfinite(pred)]
            if len(finite) == 0:
                continue
            prange = f"[{finite.min():.1f}, {finite.max():.1f}]"
            sisso_results[scale] = {"rmse": r,
                                     "pred_min": float(finite.min()),
                                     "pred_max": float(finite.max())}
            marker = ""
            if best is None or r < best[1]:
                best = (scale, r); marker = " *"
            print(f"  {scale:>8d}  {r:>10.2f}  {prange:>24s}{marker}")
        except Exception as e:
            print(f"  {scale:>8d}  failed: {type(e).__name__}: {e}")

    if best is None:
        print("\nSISSO formula failed at every scale")
        return

    best_scale, best_rmse = best
    print(f"\nBest scale: {best_scale}  RMSE: {best_rmse:.2f} K")
    if best_rmse < p3_rmse:
        print(f"SISSO WINS on real data (best-scale form).")
        print(f"  SISSO: {best_rmse:.2f} K  vs  P3: {p3_rmse:.2f} K  "
              f"(SISSO improvement {p3_rmse/best_rmse:.2f}x)")
    else:
        print(f"P3 WINS on real data.")
        print(f"  P3: {p3_rmse:.2f} K  vs  SISSO best: {best_rmse:.2f} K  "
              f"(P3 improvement {best_rmse/p3_rmse:.2f}x)")

    # Physical plausible scale — from first row of SISSO train.dat,
    # ws=0.441 and omega_log in this repo is typically ~100-300
    phys_pred = sisso_predict(rows, ws_scale=133)
    phys_rmse = rmse(y_true, phys_pred)
    print(f"\nAt physical ws = omega_log/133:")
    print(f"  SISSO RMSE: {phys_rmse:.2f} K")

    p3_finite = np.isfinite(p3).sum()
    sis_finite = np.isfinite(phys_pred).sum()
    print(f"\nFinite predictions: P3={p3_finite}/{len(rows)}   "
          f"SISSO(133)={sis_finite}/{len(rows)}")

    result = {
        "n_rows": len(rows),
        "per_file": per_file,
        "p3_rmse": p3_rmse,
        "p3_params": {"A": A_p3, "B": B_p3},
        "sisso_sweep": {str(k): v for k, v in sisso_results.items()},
        "sisso_best_scale": best_scale,
        "sisso_best_rmse": best_rmse,
        "sisso_physical_scale_133_rmse": phys_rmse,
        "verdict": "SISSO wins" if best_rmse < p3_rmse else "P3 wins",
    }
    Path(out_path).write_text(json.dumps(result, indent=2))
    print(f"\nwritten: {out_path}")


if __name__ == "__main__":
    main()
