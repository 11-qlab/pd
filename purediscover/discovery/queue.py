"""Persistent queue of EPW candidates. Loop state survives restarts.

The queue tracks:
    pending   — candidates not yet computed
    running   — actively being computed
    converged — EPW ran successfully, result appended to unified dataset
    failed    — EPW crashed, soft mode, or timed out
"""
import json
import csv
from pathlib import Path
from dataclasses import asdict

QUEUE_PATH = Path("discovery_queue.json")
WRONA_CSV = Path("data/quantum/eliashberg/wrona_high_lambda.csv")
UNIFIED_CSV = Path("data/quantum/eliashberg/hydrides_unified.csv")


class DiscoveryQueue:
    def __init__(self, path=QUEUE_PATH):
        self.path = Path(path)
        self.jobs = self._load()

    def _load(self):
        if self.path.exists():
            try:
                return json.loads(self.path.read_text())
            except Exception:
                pass
        return {"pending": [], "running": [], "converged": [], "failed": []}

    def _save(self):
        self.path.write_text(json.dumps(self.jobs, indent=2, default=str))

    # ---- Enqueue from various sources ----

    def enqueue_wrona_unknowns(self):
        """Queue every Wrona candidate with λ > 2.5 but no omega_log yet."""
        if not WRONA_CSV.exists():
            print(f"[queue] {WRONA_CSV} not found")
            return 0

        # What is already known? Match by (formula, λ) — a formula can have
        # multiple λ values across sources, and each is a distinct candidate.
        known_pairs = set()
        if UNIFIED_CSV.exists():
            for r in csv.DictReader(open(UNIFIED_CSV)):
                f = r["formula"].replace(" ", "")
                try:
                    lam = float(r["lambda"])
                    known_pairs.add((f, round(lam, 2)))
                except (KeyError, ValueError):
                    known_pairs.add((f, None))

        # Existing queue entries
        in_queue = {j["formula"] for j in
                    self.jobs["pending"] + self.jobs["running"] +
                    self.jobs["converged"]}

        queued = 0
        for r in csv.DictReader(open(WRONA_CSV)):
            f = r["formula"].replace(" ", "")
            if f in in_queue:
                continue
            try:
                lam = float(r["EPC"])
                tc_known = float(r["Tc_K"]) if r.get("Tc_K") else None
            except (KeyError, ValueError):
                continue
            if lam < 2.5:
                continue
            # Only skip if (formula, λ) already known — same formula at
            # different λ is a genuinely different structural candidate
            if (f, round(lam, 2)) in known_pairs:
                continue
            if any(p[0] == f and p[1] is not None and abs(p[1] - lam) < 0.1
                   for p in known_pairs if p[1] is not None):
                continue
            # Extract DOI from the Ref column if present
            doi = (r.get("doi") or r.get("Ref") or "").strip("[]'\"")
            self.jobs["pending"].append({
                "formula": f,
                "lambda": lam,
                "Tc_known": tc_known,
                "doi": doi if doi else None,
                "status": "pending",
            })
            queued += 1

        self._save()
        print(f"[queue] queued {queued} Wrona unknowns (λ>2.5, no ω_log)")
        return queued

    # ---- Consume ----

    def next_job(self):
        """Pop the next pending job. Returns dict or None."""
        if not self.jobs["pending"]:
            return None
        job = self.jobs["pending"].pop(0)
        job["status"] = "running"
        self.jobs["running"].append(job)
        self._save()
        return job

    def mark_converged(self, job, lambda_, omega_log, tc_k):
        """Move job from running → converged, append to unified CSV."""
        for j in list(self.jobs["running"]):
            if j["formula"] == job["formula"]:
                self.jobs["running"].remove(j)
                break
        self.jobs["converged"].append({
            "formula": job["formula"],
            "lambda": lambda_,
            "omega_log": omega_log,
            "Tc_K": tc_k,
            "Tc_known": job.get("Tc_known"),
            "status": "converged",
        })
        self._append_to_unified(job["formula"], lambda_, omega_log, tc_k)
        self._save()

    def mark_failed(self, job, error):
        for j in list(self.jobs["running"]):
            if j["formula"] == job["formula"]:
                self.jobs["running"].remove(j)
                break
        self.jobs["failed"].append({**job, "status": "failed", "error": error})
        self._save()

    def _append_to_unified(self, formula, lambda_, omega_log, tc_k):
        if not UNIFIED_CSV.exists():
            print(f"[queue] {UNIFIED_CSV} missing — cannot append")
            return
        with open(UNIFIED_CSV, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                formula,
                f"{lambda_:.4f}",
                f"{omega_log:.2f}",
                "0.12",
                f"{tc_k:.2f}" if tc_k else "",
                "",
                "EPW",
                "DFT",
            ])
        print(f"[queue] appended {formula} to {UNIFIED_CSV}")

    # ---- Reporting ----

    def report(self):
        n = {k: len(v) for k, v in self.jobs.items()}
        print(f"\n[queue] pending={n['pending']}  running={n['running']}  "
              f"converged={n['converged']}  failed={n['failed']}")
        if self.jobs["converged"]:
            print("\n  converged so far:")
            for j in self.jobs["converged"]:
                print(f"    {j['formula']:12s}  "
                      f"λ={j['lambda']:.3f}  ω_log={j['omega_log']:.0f}  "
                      f"Tc={j.get('Tc_K', '?')} K")
        if self.jobs["pending"]:
            print(f"\n  next up: {self.jobs['pending'][0]['formula']}  "
                  f"λ={self.jobs['pending'][0]['lambda']:.3f}")
