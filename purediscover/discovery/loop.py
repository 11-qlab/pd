"""Discovery loop driver.

Runs one full loop iteration:
  1. Enqueue unknowns from Wrona (if queue is empty)
  2. For each pending job (bounded by --max-jobs):
       a. Check structure availability
       b. Run EPW
       c. Append to unified dataset
  3. If any job converged → re-run pipeline on hydrides_unified
  4. Report verdict change

The loop is designed to be idempotent — rerunning it after each converged
job gives the same result as running it once with all jobs converged.
"""
from pathlib import Path

from purediscover.discovery.queue import DiscoveryQueue
from purediscover.discovery.epw_runner import EPWRunner, EPWJob


def run_loop(max_jobs=1, timeout_hours=72, recheck_pipeline=True):
    q = DiscoveryQueue()
    q.report()

    # Enqueue if empty
    if not q.jobs["pending"] and not q.jobs["running"]:
        print("\n[loop] queue empty — enqueueing Wrona unknowns")
        q.enqueue_wrona_unknowns()

    if not q.jobs["pending"]:
        print("[loop] nothing to do")
        return

    # Serial mode for chroot/container environments where UCX and MPI
    # refuse to run. Set use_mpi=True on a normal Linux host.
    import os
    use_mpi = os.environ.get("EPW_USE_MPI", "0") == "1"
    runner = EPWRunner(use_mpi=use_mpi)
    issues = runner.check_available()
    if issues:
        print("\n[loop] EPW environment not ready:")
        for i in issues:
            print(f"  - {i}")
        print("\n[loop] To install:")
        print("  sudo apt install quantum-espresso")
        print("  git clone https://gitlab.com/QEF/q-e.git && cd q-e && ./configure && make epw")
        print("  mkdir -p ~/qe-pseudo  # download SSSP pseudos into this dir")
        print("\n[loop] Queue is saved — rerun this command after installation")
        return

    converged = 0
    for i in range(max_jobs):
        job_dict = q.next_job()
        if job_dict is None:
            break
        print(f"\n[loop] job {i+1}/{max_jobs}: {job_dict['formula']}")

        structure = _get_structure(job_dict["formula"],
                                    doi=job_dict.get("doi"))
        if structure is None:
            print(f"  no structure available — moving to failed")
            q.mark_failed(job_dict, "structure not available in Wrona dataset")
            continue

        job = EPWJob(
            formula=job_dict["formula"],
            structure=structure,
            pressure_gpa=job_dict.get("pressure_gpa", 0.0),
        )
        result = runner.run(job, timeout_hours=timeout_hours)

        if result.status == "converged":
            q.mark_converged(job_dict, result.lambda_,
                             result.omega_log, result.tc_k)
            converged += 1
        else:
            q.mark_failed(job_dict, result.error)

    q.report()

    if converged > 0 and recheck_pipeline:
        print(f"\n[loop] {converged} new rows — re-running pipeline")
        _rerun_pipeline()

    return q


def _get_structure(formula, doi=None):
    """Get structure from Wrona first, then public databases, then arXiv."""
    from purediscover.discovery.structure_fetch import fetch_any

    struct = _get_structure_from_wrona(formula)
    if struct:
        return struct

    print(f"  {formula}: fetching from databases (doi={doi})")
    return fetch_any(formula, doi=doi)


def _get_structure_from_wrona(formula):
    """Extract structure for a formula from Wrona's main file."""
    import ast
    from pathlib import Path
    import csv

    wrona_full = Path("data/quantum/eliashberg/binary_hydrides_580.xlsm")
    if not wrona_full.exists():
        return None

    try:
        import pandas as pd
        df = pd.read_excel(wrona_full, sheet_name=0, header=6,
                           engine="openpyxl")
    except Exception:
        return None

    if "Name" not in df.columns:
        return None

    match = df[df["Name"].str.replace(" ", "") == formula.replace(" ", "")]
    if len(match) == 0:
        return None

    row = match.iloc[0]
    try:
        # Not all rows have structure data; try to parse
        species_str = str(row.get("species", ""))
        xred_str = str(row.get("xred", ""))
        a = float(row.get("a", 0))
        b = float(row.get("b", 0))
        c = float(row.get("c", 0))
        alpha = float(row.get("alpha", 90))
        beta = float(row.get("beta", 90))
        gamma = float(row.get("gamma", 90))

        species = ast.literal_eval(species_str.replace(" ", ""))
        xred = ast.literal_eval(xred_str)

        # Convert lattice parameters to Cartesian
        import math
        alpha_r = math.radians(alpha)
        beta_r = math.radians(beta)
        gamma_r = math.radians(gamma)
        va = [a, 0, 0]
        vb = [b * math.cos(gamma_r), b * math.sin(gamma_r), 0]
        cx = c * math.cos(beta_r)
        cy = c * (math.cos(alpha_r) - math.cos(beta_r) * math.cos(gamma_r)) / math.sin(gamma_r)
        cz = math.sqrt(c**2 - cx**2 - cy**2)
        vc = [cx, cy, cz]

        return {
            "lattice": [va, vb, vc],
            "species": [s.strip() for s in species],
            "xred": xred,
        }
    except Exception:
        return None


def _rerun_pipeline():
    """Re-run the pipeline on hydrides_unified after new data."""
    import subprocess
    result = subprocess.run(
        ["python3", "-u", "-m", "purediscover.quantum_scientist",
         "--once", "--dataset", "hydrides_unified"],
        capture_output=True, text=True,
    )
    print(result.stdout[-1000:])
