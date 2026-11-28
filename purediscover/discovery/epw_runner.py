"""QE + EPW orchestration for hydride Tc prediction.

Not a full QE installer — assumes quantum-espresso and EPW binaries are
already on PATH. Provides:
  - input generation from a structure dict
  - workflow execution (scf → nscf → ph → epw)
  - output parsing (lambda, wlog, Tc)
  - fallback McMillan Tc from parsed lambda and wlog
"""
import re
import subprocess
import shutil
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PSEUDO_DIR = Path.home() / "qe-pseudo"
DEFAULT_MPI = "mpirun"
DEFAULT_NP = 4


@dataclass
class EPWJob:
    formula: str
    structure: dict  # {lattice: [[a,b,c],...], species: [...], xred: [...]}
    pressure_gpa: float = 0.0
    status: str = "pending"
    lambda_: float = None
    omega_log: float = None
    tc_k: float = None
    error: str = None


def find_pseudo(element, pseudo_dir):
    """Locate the pseudo file for an element. Returns basename or None."""
    from pathlib import Path
    pd = Path(pseudo_dir)
    # Priority order: more accurate pseudos first
    patterns = [
        f"{element}.pbe-spdn-rrkjus_psl.1.0.0.UPF",
        f"{element}.pbe-spfn-rrkjus_psl.1.0.0.UPF",
        f"{element}.pbe-spdn-kjpaw_psl.1.0.0.UPF",
        f"{element}.pbe-spn-kjpaw_psl.1.0.0.UPF",
        f"{element}.pbe-spn-rrkjus_psl.1.0.0.UPF",
        f"{element}.pbe-n-kjpaw_psl.1.0.0.UPF",
        f"{element}.pbe-n-rrkjus_psl.1.0.0.UPF",
    ]
    for pat in patterns:
        if (pd / pat).exists():
            return pat
    # Fallback: any UPF starting with element + ".pbe"
    for f in pd.glob(f"{element}.*.UPF"):
        if ".pbe" in f.name.lower() or ".pbesol" in f.name.lower():
            return f.name
    # Last resort: any file starting with element
    for f in pd.glob(f"{element}*.UPF"):
        return f.name
    return None


class EPWRunner:
    def __init__(self, workdir=".cache/epw_jobs", qe_bin=None,
                 pseudo_dir=None, mpi=DEFAULT_MPI, np=DEFAULT_NP,
                 use_mpi=True):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.qe_bin = Path(qe_bin) if qe_bin else self._find_qe_bin()
        self.pseudo_dir = Path(pseudo_dir) if pseudo_dir else DEFAULT_PSEUDO_DIR
        self.mpi = mpi
        self.np = np
        self.use_mpi = use_mpi

    @staticmethod
    def _find_qe_bin():
        """Locate QE installation. Prefer source-compiled over Debian package."""
        candidates = [
            Path.home() / "q-e-qe-7.3.1" / "bin",
            Path("/usr/local/bin"),
            Path("/usr/bin"),
            Path.home() / "qe" / "bin",
        ]
        for candidate in candidates:
            if (candidate / "pw.x").exists():
                return Path(candidate)
        return None

    def check_available(self):
        """Verify QE + EPW + MPI are installed."""
        issues = []
        for binary in ("pw.x", "ph.x", "epw.x"):
            if self.qe_bin is None or not (self.qe_bin / binary).exists():
                issues.append(f"{binary} not found (looked in {self.qe_bin})")
        if self.use_mpi and shutil.which(self.mpi) is None:
            issues.append(f"{self.mpi} not found on PATH")
        if not self.pseudo_dir.exists():
            issues.append(f"pseudo_dir {self.pseudo_dir} does not exist")
        return issues

    def prepare(self, job):
        """Generate scf.in, nscf.in, ph.in, epw.in."""
        jd = self.workdir / f"{job.formula}_{int(job.pressure_gpa)}GPa"
        jd.mkdir(parents=True, exist_ok=True)

        species = job.structure["species"]
        xred = job.structure["xred"]
        lattice = job.structure["lattice"]
        uniq = list(dict.fromkeys(species))

        # scf.in
        lines = [
            "&CONTROL",
            f"  calculation = 'scf'",
            f"  prefix = '{job.formula}'",
            f"  pseudo_dir = '{self.pseudo_dir}'",
            "  outdir = './tmp'",
            "/",
            "&SYSTEM",
            "  ibrav = 0",
            f"  nat = {len(species)}",
            f"  ntyp = {len(uniq)}",
            "  ecutwfc = 60",
            "  ecutrho = 480",
            "  occupations = 'smearing'",
            "  smearing = 'mv'",
            "  degauss = 0.02",
            "  input_dft = 'PBE'",
            "/",
            "&ELECTRONS",
            "  conv_thr = 1e-8",
            "  mixing_beta = 0.5",
            "/",
            "ATOMIC_SPECIES",
        ]
        masses = {"H": 1.008, "Ac": 227.0, "La": 138.9, "Y": 88.9,
                  "Ca": 40.08, "Mg": 24.31, "Th": 232.0, "Ce": 140.12,
                  "Ba": 137.33, "K": 39.10, "Na": 22.99, "Nb": 92.91,
                  "S": 32.06, "Hf": 178.49, "Sc": 44.96, "Li": 6.94,
                  "Ti": 47.87, "Zr": 91.22, "Cr": 52.00, "V": 50.94,
                  "Ta": 180.95, "Ra": 226.0, "Sr": 87.62}
        for el in uniq:
            mass = masses.get(el, 100.0)
            pseudo_file = find_pseudo(el, self.pseudo_dir)
            if pseudo_file is None:
                raise ValueError(
                    f"pseudo for {el} not found in {self.pseudo_dir}"
                )
            lines.append(f"  {el}  {mass}  {pseudo_file}")

        lines.append("CELL_PARAMETERS angstrom")
        for vec in lattice:
            lines.append(f"  {vec[0]:.8f}  {vec[1]:.8f}  {vec[2]:.8f}")

        lines.append("ATOMIC_POSITIONS crystal")
        for el, pos in zip(species, xred):
            lines.append(f"  {el}  {pos[0]:.8f}  {pos[1]:.8f}  {pos[2]:.8f}")

        lines.extend(["K_POINTS automatic", "  12 12 12 0 0 0"])
        (jd / "scf.in").write_text("\n".join(lines) + "\n")

        # nscf.in — dense grid
        (jd / "nscf.in").write_text(
            "\n".join(lines)
            .replace("calculation = 'scf'", "calculation = 'nscf'")
            .replace("12 12 12 0 0 0", "48 48 48 0 0 0") + "\n"
        )

        # ph.in
        (jd / "ph.in").write_text(
            "&INPUTPH\n"
            f"  prefix = '{job.formula}'\n"
            "  outdir = './tmp'\n"
            f"  fildyn = '{job.formula}.dyn'\n"
            "  tr2_ph = 1e-14\n"
            "  ldisp = .true.\n"
            "  nq1 = 4\n  nq2 = 4\n  nq3 = 4\n"
            "/\n"
        )

        # epw.in (minimal working example — will need per-system tuning)
        (jd / "epw.in").write_text(
            "&INPUTEPW\n"
            f"  prefix = '{job.formula}'\n"
            "  outdir = './tmp'\n"
            "  elph = .true.\n"
            "  input_dft = 'PBE'\n"
            "  epbwrite = .false.\n"
            "  epbread = .false.\n"
            "  epwwrite = .true.\n"
            "  epwread = .false.\n"
            "  wannierize = .true.\n"
            "  num_iter = 300\n"
            "  nbndsub = 20\n"
            "  proj(1) = 'H:s'\n"
            "  fsthick = 0.5\n"
            "  eptemp = 200 300 400\n"
            "  degaussw = 0.02\n"
            "  nk1 = 24\n  nk2 = 24\n  nk3 = 24\n"
            "  nq1 = 4\n  nq2 = 4\n  nq3 = 4\n"
            "  mp_mesh_k = .true.\n"
            "  nkf1 = 24\n  nkf2 = 24\n  nkf3 = 24\n"
            "  laniso = .false.\n"
            "  liso = .true.\n"
            "  eliashberg = .true.\n"
            "  muc = 0.12\n"
            "  niter = 20\n"
            "/\n"
        )

        return jd

    def run(self, job, timeout_hours=72):
        """Execute full workflow. Returns updated job."""
        issues = self.check_available()
        if issues:
            job.status = "failed"
            job.error = "environment not ready: " + "; ".join(issues)
            return job

        jd = self.prepare(job)
        script = jd / "run.sh"
        jd_abs = jd.resolve()
        if self.use_mpi:
            # MPI mode — adds root bypass and UCX fallback for chroot/containers
            preamble = (
                "#!/bin/bash\n"
                "set -e\n"
                "export OMPI_ALLOW_RUN_AS_ROOT=1\n"
                "export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1\n"
                "export OMPI_MCA_pml=ob1\n"
                "export OMPI_MCA_btl=self,vader,tcp\n"
                "export UCX_TLS=self,tcp\n"
                "export UCX_NET_DEVICES=all\n"
                f"cd {jd_abs}\n"
            )
            mpi_prefix = f"{self.mpi} --allow-run-as-root -np {self.np}"
        else:
            # Serial mode — no MPI at all (works in chroot where UCX fails)
            preamble = (
                "#!/bin/bash\n"
                "set -e\n"
                f"cd {jd_abs}\n"
            )
            mpi_prefix = ""

        script.write_text(
            preamble
            + f"{mpi_prefix} {self.qe_bin}/pw.x -in scf.in > scf.out 2>&1\n"
            + f"{mpi_prefix} {self.qe_bin}/pw.x -in nscf.in > nscf.out 2>&1\n"
            + f"{mpi_prefix} {self.qe_bin}/ph.x -in ph.in > ph.out 2>&1\n"
            + f"{mpi_prefix} {self.qe_bin}/epw.x -in epw.in > epw.out 2>&1\n"
        )
        script.chmod(0o755)

        try:
            result = subprocess.run(
                ["bash", str(script)], cwd=jd,
                timeout=timeout_hours * 3600,
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                job.status = "failed"
                job.error = f"exit {result.returncode}: {result.stderr[-400:]}"
                return job
        except subprocess.TimeoutExpired:
            job.status = "failed"
            job.error = f"timeout after {timeout_hours}h"
            return job

        return self._parse(jd, job)

    def _parse(self, jd, job):
        epw_out = jd / "epw.out"
        if not epw_out.exists():
            job.status = "failed"
            job.error = "epw.out missing"
            return job

        text = epw_out.read_text(errors="replace")
        m = re.search(r"lambda\s*[:=]\s*([\d.]+)", text)
        if m:
            job.lambda_ = float(m.group(1))
        m = re.search(r"wlog\s*[:=]\s*([\d.]+)", text)
        if m:
            job.omega_log = float(m.group(1))
        m = re.search(r"\bTc\s*[:=]\s*([\d.]+)", text)
        if m:
            job.tc_k = float(m.group(1))

        if job.lambda_ and job.omega_log:
            if job.tc_k is None:
                job.tc_k = mcmillan_tc(job.lambda_, job.omega_log, 0.12)
            job.status = "converged"
        else:
            job.status = "failed"
            job.error = "could not parse lambda/wlog from epw.out"
        return job


def mcmillan_tc(lam, wlog, mu_star=0.12):
    """McMillan Tc (Allen-Dynes correction)."""
    import math
    denom = lam - mu_star * (1 + 0.62 * lam)
    if denom <= 0:
        return 0.0
    expo = -1.04 * (1 + lam) / denom
    expo = max(-50, min(50, expo))
    return (wlog / 1.2) * math.exp(expo)
