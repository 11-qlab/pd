import numpy as np, glob, json, math, mpmath as mp
mp.mp.dps = 30
TOL = 1.22e-7          # audit tolerance = spread between determinations (Stage 1)
files = sorted(glob.glob('null_*.npz') + glob.glob('nulls/null_*.npz'))
runs = {}
for f in files:
    d = np.load(f)
    cfg = str(d['cfg'])
    runs.setdefault(cfg, []).append((d['targets'], d['err'], float(d['alpha_err']),
                                     int(d['space']), int(d['nterms']), int(d['cmax'])))
print(f"tolerance = {TOL:.2e}  (spread between the four determinations)\n")
print(f"{'cfg':6s} {'n':>6s} {'space':>15s} {'terms':>5s} {'bound':>5s} {'alpha err':>10s} "
      f"{'median':>10s} {'pct better':>10s} {'pass rate':>9s} {'L_model':>8s} {'L_targ':>7s} {'comp':>6s}")
summary = {}
for cfg, parts in runs.items():
    tg = np.concatenate([p[0] for p in parts]); er = np.concatenate([p[1] for p in parts])
    a_err = parts[0][2]; space = parts[0][3]; nterms = parts[0][4]; cmax = parts[0][5]
    pct_better = float(np.mean(er < a_err))       # fraction of randoms fitted BETTER than alpha
    pass_rate = float(np.mean(er < TOL))
    from numerology_audit import BASIS_SETS, CONFIGS
    nb = len(BASIS_SETS[CONFIGS[cfg][0]][0][:nterms])
    L_model = nterms*math.log2(2*cmax+1) + math.log2(math.comb(nb, nterms) or 1)
    L_targ = math.log2(1000.0/TOL)
    summary[cfg] = dict(n=len(tg), space=space, alpha_err=a_err, median=float(np.median(er)),
                        pct_better=pct_better, pass_rate=pass_rate,
                        L_model=L_model, L_targ=L_targ, comp=L_targ-L_model,
                        passes_tol=bool(a_err < TOL))
    print(f"{cfg:6s} {len(tg):6d} {space:15,d} {nterms:5d} {cmax:5d} {a_err:10.2e} "
          f"{np.median(er):10.2e} {pct_better:9.1%} {pass_rate:9.1%} {L_model:8.1f} {L_targ:7.1f} {L_targ-L_model:+6.1f}")

# ---- how discriminative is each grammar? ----
print("\nDISCRIMINATIVE POWER: a grammar is only evidence if random targets usually FAIL")
for cfg, s in summary.items():
    verdict = "selective" if s['pass_rate'] < 0.05 else ("weak" if s['pass_rate'] < 0.5 else "NON-SELECTIVE")
    print(f"  {cfg:6s}: {s['pass_rate']:5.1%} of random targets pass the tolerance -> {verdict}")

# ---- look-elsewhere count for the best expression, per config ----
print("\nALPHA'S RANK (percentile of random targets fitted better than alpha):")
for cfg, s in summary.items():
    print(f"  {cfg:6s}: {s['pct_better']:5.1%}  -> alpha sits at the {100*s['pct_better']:.0f}th percentile from the good end")

json.dump(summary, open('null_summary.json','w'), indent=1)
print("\nsaved null_summary.json")
