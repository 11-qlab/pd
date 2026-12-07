"""Adds CPU parallelism to the null runs and measures the speedup.
The workload is binary-search + sort: branch-divergent, latency-bound, i.e. a poor
fit for a GPU and a good fit for more cores."""
import numpy as np, time, os
from multiprocessing import Pool
from numerology_audit import build, best_errors, CONFIGS

S = build(CONFIGS["A"])
CHUNK = 200

def work(args):
    i, tg = args
    return i, best_errors(tg, S)

if __name__ == "__main__":
    tg = np.random.default_rng(999).uniform(100, 200, 400)
    t0 = time.time(); serial = best_errors(tg, S); t_ser = time.time()-t0
    print(f"serial: {len(tg)} targets in {t_ser:.1f}s  ({t_ser/len(tg)*1000:.0f} ms/target)")
    chunks = [(i, tg[i:i+CHUNK]) for i in range(0, len(tg), CHUNK)]
    for w in (2, 4, 8):
        if w > os.cpu_count(): break
        t0 = time.time()
        with Pool(w) as p: res = p.map(work, chunks)
        t_par = time.time()-t0
        out = np.concatenate([r[1] for r in sorted(res)])
        print(f"{w:2d} workers: {t_par:6.1f}s  speedup {t_ser/t_par:4.2f}x  identical={np.allclose(out, serial)}")
