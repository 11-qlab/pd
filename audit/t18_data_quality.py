"""T18: Flag implausible omega_log values and lambda-Tc inconsistent rows.
If conventional metals show <omega_log> ~ 1200 K, the class labels or units are wrong."""
import csv, numpy as np

def classify(src):
    s = src.lower()
    for k in ["hydride","h3s","lah","yh","h2s","h2","ceh","thh","superhydride",
              "im3m","fmmm","p63","sulfur","phosphine","gpa","im-3m"]:
        if k in s: return "hydride"
    if "eliashberg" in s: return "eliashberg_calc"
    return "conventional"

rows = list(csv.DictReader(open("audit/experimental.csv")))
classes = {}
for r in rows: classes.setdefault(classify(r["source"]), []).append(r)

print(f"{'class':18s} {'n':>4s} {'lam p10/p50/p90':>26s} {'omega_log p10/p50/p90 (K)':>32s} {'Tc p10/p50/p90 (K)':>26s}")
for c, rs in classes.items():
    lam = np.array([float(r["lambda"])    for r in rs])
    wl  = np.array([float(r["omega_log"]) for r in rs])
    tc  = np.array([float(r["Tc_K"])      for r in rs])
    print(f"{c:18s} {len(rs):4d} "
          f"{np.percentile(lam,10):6.2f}/{np.percentile(lam,50):5.2f}/{np.percentile(lam,90):5.2f}"
          f"    {np.percentile(wl,10):7.0f}/{np.percentile(wl,50):6.0f}/{np.percentile(wl,90):6.0f}"
          f"      {np.percentile(tc,10):6.1f}/{np.percentile(tc,50):5.1f}/{np.percentile(tc,90):5.1f}")

print("\nReference physical ranges (from phonon spectra):")
print("  Conventional:  omega_log 50–700 K,  Tc 1–40 K (MgB2 39 K w/ omega_log~700K)")
print("  Hydride:       omega_log 900–1800 K, Tc 100–250 K")
print("  Eliashberg DFT: omega_log varies widely, 50–1500 K")

print("\nFlagged rows:")
n_flag = 0
for r in rows:
    c = classify(r["source"])
    lam = float(r["lambda"]); wl = float(r["omega_log"]); tc = float(r["Tc_K"])
    flag = None
    if c == "conventional" and wl > 900:  flag = f"conv omega_log={wl:.0f}K too high"
    if c == "hydride"      and wl < 500:  flag = f"hyd omega_log={wl:.0f}K too low"
    if lam > 3.0           and tc < 15:   flag = f"lam={lam:.2f} but Tc={tc:.1f}K inconsistent"
    if lam < 0.5           and tc > 40:   flag = f"lam={lam:.2f} but Tc={tc:.1f}K inconsistent"
    if flag:
        n_flag += 1
        if n_flag <= 30:
            print(f"  {r['source'][:28]:28s} class={c:16s} lam={lam:5.2f} wlog={wl:7.0f} Tc={tc:6.1f}  {flag}")
print(f"\nTotal flagged: {n_flag} / {len(rows)}")
if n_flag > 20:
    print("VERDICT: data quality issue. Class labels or units likely mixed.")
    print("         Fix before quoting mechanism from T12–T17.")
else:
    print("VERDICT: data quality acceptable.")
