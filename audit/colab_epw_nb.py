# Colab notebook: Nb multiband Eliashberg λ_ij via EPW
# Paste this entire file into a single Colab cell and run.
# Runtime: ~20-40 min CPU.
# Results saved to: /content/drive/MyDrive/epw_nb/

import subprocess, os, sys

def sh(cmd, check=True):
    print(f"$ {cmd}")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.stdout: print(r.stdout[-2000:])
    if r.stderr and r.returncode != 0: print("STDERR:", r.stderr[-2000:])
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")
    return r.returncode

print("=== Installing Quantum ESPRESSO ===")
sh("apt-get -qq update")
sh("apt-get -qq install -y quantum-espresso > /dev/null 2>&1")
for b in ["pw.x", "ph.x", "epw.x"]:
    sh(f"which {b}")

print("\n=== Mounting Google Drive ===")
from google.colab import drive
drive.mount('/content/drive')
DRIVE_DIR = "/content/drive/MyDrive/epw_nb"
os.makedirs(DRIVE_DIR, exist_ok=True)
print(f"Results -> {DRIVE_DIR}")

print("\n=== Cloning epw_run/ from GitHub ===")
sh("cd /content && rm -rf pd")
sh("cd /content && git clone --depth 1 --filter=blob:none --sparse "
   "https://github.com/11-qlab/pd.git")
sh("cd /content/pd && git sparse-checkout set epw_run")
WORK = "/content/pd/epw_run"
os.chdir(WORK)
print(f"Working dir: {WORK}")
for f in sorted(os.listdir(WORK)):
    print(f"  {f:40s} {os.path.getsize(os.path.join(WORK, f)):>10d} bytes")

# === Helper: skip if stage output exists ===
def stage_done(fn, marker="JOB DONE"):
    return os.path.exists(fn) and marker in open(fn).read()

# === Stage 1: SCF ===
print("\n=== STAGE 1: SCF ===")
if stage_done("01_scf.out"):
    print("  done, skipping")
else:
    sh("/usr/bin/pw.x < 01_scf.in > 01_scf.out 2>&1", check=False)
    if not stage_done("01_scf.out"):
        print(open("01_scf.out").read()[-2000:]); raise RuntimeError("SCF failed")
    print("  OK")

# === Stage 2: NSCF ===
print("\n=== STAGE 2: NSCF ===")
if stage_done("02_nscf.out"):
    print("  done, skipping")
else:
    sh("/usr/bin/pw.x < 02_nscf.in > 02_nscf.out 2>&1", check=False)
    if not stage_done("02_nscf.out"):
        print(open("02_nscf.out").read()[-2000:]); raise RuntimeError("NSCF failed")
    print("  OK")

# === Stage 3: Phonons (slow) ===
print("\n=== STAGE 3: Phonons (10-20 min) ===")
if stage_done("03_ph.out"):
    print("  done, skipping")
else:
    sh("/usr/bin/ph.x < 03_ph.in > 03_ph.out 2>&1", check=False)
    if not stage_done("03_ph.out"):
        print(open("03_ph.out").read()[-3000:]); raise RuntimeError("Phonons failed")
    print("  OK")

# === Stage 4a: EPW write (EPW does NOT print JOB DONE) ===
print("\n=== STAGE 4a: EPW write eph ===")
if os.path.exists("nb.epb1"):
    print("  nb.epb1 exists, skipping")
else:
    sh("/usr/bin/epw.x < 04a_write.in > 04a_write.out 2>&1", check=False)
    if not os.path.exists("nb.epb1"):
        print(open("04a_write.out").read()[-3000:]); raise RuntimeError("EPW 4a failed")
    print(f"  nb.epb1 = {os.path.getsize('nb.epb1')/1e6:.1f} MB")

# Save intermediates to Drive BEFORE stage 4b (so resumption works)
print("\n=== Saving epb files to Drive ===")
for f in ["nb.epb1", "nb.epmatwp1"]:
    if os.path.exists(f):
        sh(f"cp {f} '{DRIVE_DIR}/{f}'")

# === Stage 4b: EPW Eliashberg ===
print("\n=== STAGE 4b: EPW Eliashberg (15-30 min) ===")
if os.path.exists("nb.lambda_pairs"):
    print("  lambda_pairs exists, skipping")
else:
    sh("/usr/bin/epw.x < 04b_eliash.in > 04b_eliash.out 2>&1", check=False)
    if not os.path.exists("nb.lambda_pairs"):
        print(open("04b_eliash.out").read()[-3000:]); raise RuntimeError("EPW 4b failed")
    print("  OK")

# === Extract λ_ij ===
print("\n=== EXTRACT λ_ij ===")
if os.path.exists("nb.lambda_pairs"):
    sh("python3 extract_lambda.py nb.lambda_pairs > nb_lambda_ij.txt")
    print(open("nb_lambda_ij.txt").read())

# === Save everything to Drive ===
print("\n=== Saving results to Drive ===")
for f in ["nb.lambda_pairs", "nb.lambda_k_pairs", "nb_lambda_ij.txt",
          "04a_write.out", "04b_eliash.out", "01_scf.out", "02_nscf.out", "03_ph.out"]:
    if os.path.exists(f):
        sh(f"cp '{f}' '{DRIVE_DIR}/{f}'")
for f in sorted(os.listdir(".")):
    if f.startswith(("nb.imag_aniso_", "nb.pade_aniso_", "nb.gap_aniso_")):
        sh(f"cp '{f}' '{DRIVE_DIR}/{f}'")

print(f"\n=== DONE — results in {DRIVE_DIR} ===")
for f in sorted(os.listdir(DRIVE_DIR)):
    print(f"  {f:40s} {os.path.getsize(os.path.join(DRIVE_DIR, f))/1e6:>8.2f} MB")
