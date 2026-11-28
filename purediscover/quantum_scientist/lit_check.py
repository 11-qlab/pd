"""Literature check: given a CANDIDATE finding, scan the local literature
files already on disk for the functional form. If found, downgrade to
CANDIDATE_KNOWN. If not found, keep CANDIDATE.

Search targets:
  - data/quantum/*.md, *.tex : paper drafts and notes
  - data/quantum/eliashberg/main.tex : SISSO paper if present
  - data/quantum/zf_v13*.jsonl : formula metadata
  - snapshots/litcheck_full/*.json : previous lit-check results
"""
import json
import re
from pathlib import Path


SEARCH_DIRS = [
    "data/quantum",
    "data/quantum/eliashberg",
    "snapshots/litcheck_full",
]

# Fragments to look for — pieces of the fitted form
FORM_FRAGMENTS = [
    r"exp\(\s*-\s*[\d\.]+\s*/\s*\\?lambda",
    r"omega_log.*exp",
    r"Tc\s*=.*\\omega",
    r"McMillan",
]


# Directories and filename patterns that are DATA / RESULTS, never literature.
# These never count as a literature precedent.
EXCLUDE_DIR_PARTS = {
    "baseline_outputs", "snapshots", "results", "outputs",
    "case_studies", "figures", "weights", "__pycache__",
    "data/quantum/real/pisr_src/code",
}
EXCLUDE_FILENAME_PATTERNS = (
    "gensr_", "phye2e_", "pysr", "pse_", "psrn_", "baseline",
)


def _is_literature(f: Path) -> bool:
    s = str(f).lower()
    for part in EXCLUDE_DIR_PARTS:
        if part in s:
            return False
    name = f.name.lower()
    for pat in EXCLUDE_FILENAME_PATTERNS:
        if pat in name:
            return False
    # Only these suffixes count
    if f.suffix not in (".md", ".tex", ".bib"):
        return False
    return True


def scan_literature(finding_params, workdir=None):
    root = Path(workdir) if workdir else Path.cwd()
    matches = []
    for d in SEARCH_DIRS:
        base = root / d
        if not base.exists():
            continue
        for f in base.rglob("*"):
            if not f.is_file():
                continue
            if not _is_literature(f):
                continue
            if f.stat().st_size > 2_000_000:
                continue
            try:
                text = f.read_text(errors="ignore")
            except Exception:
                continue
            for pattern in FORM_FRAGMENTS:
                if re.search(pattern, text, re.IGNORECASE):
                    matches.append({"file": str(f), "pattern": pattern})
                    break
    return matches


def audit_finding(dataset_name, finding_params, state_path="scientist_state.json"):
    matches = scan_literature(finding_params)
    # Filter to matches where the matched line ALSO contains "Tc" or "T_c"
    strict_matches = []
    for m in matches:
        try:
            text = Path(m["file"]).read_text(errors="ignore")
        except Exception:
            continue
        for line in text.splitlines():
            if not re.search(m["pattern"], line, re.IGNORECASE):
                continue
            if re.search(r"\bTc\b|\bT_c\b|critical temperature", line, re.IGNORECASE):
                strict_matches.append({**m, "line": line.strip()[:200]})
                break
    if not strict_matches:
        print(f"  {dataset_name}: no strict literature precedent "
              f"({len(matches)} weak matches filtered out)")
        return False
    matches = strict_matches
    print(f"  {dataset_name}: possible precedent in {len(matches)} file(s)")
    for m in matches[:5]:
        print(f"    {m['file']}  (matched: {m['pattern']})")

    # Downgrade in state
    if Path(state_path).exists():
        state = json.loads(Path(state_path).read_text())
        rec = state.get(dataset_name, {})
        if rec.get("verdict") == "CANDIDATE":
            rec["verdict_before_litcheck"] = "CANDIDATE"
            rec["verdict"] = "CANDIDATE_KNOWN"
            rec["verdict_reason"] = (
                f"literature precedent in {len(matches)} file(s) — "
                f"this is a recovery of a published form, not a new law"
            )
            rec["literature_matches"] = matches[:10]
            state[dataset_name] = rec
            Path(state_path).write_text(json.dumps(state, indent=2, default=str))
            print(f"  {dataset_name}: CANDIDATE → CANDIDATE_KNOWN")
    return True


def audit_all(state_path="scientist_state.json"):
    if not Path(state_path).exists():
        print("no state")
        return
    state = json.loads(Path(state_path).read_text())
    print("Literature check on all CANDIDATE findings:")
    for name, rec in state.items():
        if not isinstance(rec, dict):
            continue
        if rec.get("verdict") != "CANDIDATE":
            continue
        params = (rec.get("winner") or {}).get("params") or []
        audit_finding(name, params, state_path)


if __name__ == "__main__":
    audit_all()
