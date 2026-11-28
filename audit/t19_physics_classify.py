"""T19: Classify by physics (Tc, omega_log), not by filename.
The seed-file classifier put Tc=330 K rows into 'conventional'."""
import csv, numpy as np

def classify_physics(tc, wlog):
    if tc > 50 and wlog > 500:  return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

rows = list(csv.DictReader(open("audit/experimental.csv")))
classes = {}
for r in rows:
    lam = float(r["lambda"]); wl = float(r["omega_log"]); tc = float(r["Tc_K"])
    c = classify_physics(tc, wl)
    classes.setdefault(c, []).append((r, lam, wl, tc))

print(f"{'class':14s} {'n':>4s} {'lam p10/50/90':>20s} {'wlog p10/50/90':>22s} {'Tc p10/50/90':>22s}")
for c, items in sorted(classes.items()):
    lam = np.array([x[1] for x in items])
    wl  = np.array([x[2] for x in items])
    tc  = np.array([x[3] for x in items])
    print(f"{c:14s} {len(items):4d} "
          f"{np.percentile(lam,10):5.2f}/{np.percentile(lam,50):4.2f}/{np.percentile(lam,90):5.2f}"
          f"   {np.percentile(wl,10):6.0f}/{np.percentile(wl,50):5.0f}/{np.percentile(wl,90):6.0f}"
          f"   {np.percentile(tc,10):6.1f}/{np.percentile(tc,50):5.1f}/{np.percentile(tc,90):6.1f}")

print("\nReclassified rows that were 'conventional' by filename:")
for r, lam, wl, tc in classes.get("hydride_like", []):
    src = r["source"]
    if "seed:" in src or "eliashberg" in src:
        print(f"  {src[:32]:32s} lam={lam:5.2f} wlog={wl:7.0f} Tc={tc:6.1f}  -> hydride_like")

print("\nAnomalous rows (no clean class — investigate individually):")
for r, lam, wl, tc in classes.get("anomalous", [])[:40]:
    print(f"  {r['source'][:32]:32s} lam={lam:5.2f} wlog={wl:7.0f} Tc={tc:6.1f}")
print(f"\nTotal anomalous: {len(classes.get('anomalous', []))}")
