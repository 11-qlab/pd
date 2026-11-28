"""Agenda: turn negative verdicts into concrete proposals for what to try next.

Reads scientist_state.json after a pass. For each dataset with a non-finding
verdict, proposes one of:
  - new_method         : a method not yet tried that might fix residuals
  - new_data           : what dataset would let the machine reach FINDING
  - relax_constraint   : a bound to loosen that is currently binding
  - abandon            : no productive next step; move on

These proposals are written to agenda.json. The next pass can load them
and either apply automatically (new_method) or log for human review.
"""
import json
from pathlib import Path


def _propose_for_hydrides_real(rec):
    """4 method families tried; systematic residual persists at mc5/mc6.
    The residual is in the ω_log scaling at high λ — so next step is a
    method that decouples ω_log and λ more cleanly."""
    props = []
    from purediscover.quantum_scientist.methods import METHODS
    if rec.get("winner", {}).get("residual_systematic"):
        if "mc7_logwlog" not in METHODS:
            props.append({
                "kind": "new_method",
                "suggested_name": "mc7_logwlog",
                "description": "Tc = A · log(ω_log)^b · exp(-B/λ) · exp(-D·μ*)",
                "rationale": ("Residual structure was ω_log-scaling at high λ; "
                              "log(ω_log) is the other natural scaling that "
                              "reduces at low ω_log and saturates at high ω_log"),
            })
        props.append({
            "kind": "new_data",
            "description": ("Add 40+ rows with λ > 2.5. Current dataset has 4 rows "
                            "above λ=2.5 out of 227. Allen-Dynes vs McMillan-family "
                            "difference only diverges in the strong-coupling regime; "
                            "with 4 rows the machine cannot distinguish the families"),
            "source_hint": "Migdal-Eliashberg review hydride Tc tables; "
                           "Margine & Kafle 2023 review; "
                           "Migdal-Eliashberg Tc compiled tables",
        })
        props.append({
            "kind": "relax_constraint",
            "target": "mc6_extended bounds on B1",
            "current": "[-5, 5]",
            "suggested": "[-20, 20]",
            "rationale": ("mc6 with B1=-0.145 nearly collapsed to mc5. "
                          "If the exponent really is λ-dependent, the "
                          "coefficient could be > 5 in magnitude."),
        })
    return props


def _propose_for_hydrides_mixed(rec):
    """Dataset is 92% synthetic. No method can give a finding here."""
    return [{
        "kind": "abandon",
        "description": ("hydrides_mixed is 92% synthetic output of an "
                        "unknown generating formula. Any fit recovers that "
                        "formula, not physics. Keep for pipeline validation "
                        "only; never report as a physics result."),
        "reason": "circular_warning present",
    }]


def _propose_for_ligo(rec):
    """2 events; need GWTC-3 for any meaningful fit."""
    return [{
        "kind": "new_data",
        "description": ("LIGO ringdown data has only 2 events (GW150914, "
                        "GW190521). Any 3-parameter formula fits 2 points "
                        "exactly. Need 20+ events from the full GWTC-3 "
                        "catalog to fit f_ringdown vs (M_final, a_final) "
                        "and compare to Berti-Cardoso-Will"),
        "source_hint": "GWTC-3 event catalog, gwosc.org/eventapi, Zenodo",
    }]


def _propose_for_hepdata(rec, name):
    return [{
        "kind": "new_data",
        "description": (f"HEPData table {name} was loaded but has no obvious "
                        "physical relation to fit; SR on a generic cross-section "
                        "table is not a discovery problem. Better suited for "
                        "a targeted physics question (e.g. Higgs coupling "
                        "extraction) than for autonomous exploration."),
        "suggested_action": "remove from auto-run; keep for manual analysis",
    }]


PROPOSERS = {
    "hydrides_real":  _propose_for_hydrides_real,
    "hydrides_mixed": _propose_for_hydrides_mixed,
    "ligo_ringdown":  _propose_for_ligo,
}


def generate_agenda(state_path="scientist_state.json",
                    out_path="agenda.json"):
    if not Path(state_path).exists():
        print(f"no state at {state_path}; run the scientist first")
        return {}
    state = json.loads(Path(state_path).read_text())
    agenda = {}
    for name, rec in state.items():
        if not isinstance(rec, dict):
            continue
        v = rec.get("verdict", "")
        # Only skip datasets already fully resolved AND clean.
        # CANDIDATE still benefits from a proposal (typically "add data to
        # reach FINDING"). SKIPPED_LOADER gets an abandon proposal.
        if v == "FINDING":
            continue
        props = []
        if name in PROPOSERS:
            props = PROPOSERS[name](rec)
        elif name.startswith("hepdata_"):
            props = _propose_for_hepdata(rec, name)
        elif v == "SKIPPED_LOADER":
            props = [{
                "kind": "abandon",
                "description": f"loader for {name} raises on real data; "
                               f"fix source file or drop from registry",
                "reason": rec.get("error", "")[:200],
            }]
        if props:
            agenda[name] = {
                "current_verdict": v,
                "current_winner": rec.get("winner"),
                "proposals": props,
            }
    Path(out_path).write_text(json.dumps(agenda, indent=2, default=str))

    # Autonomous action: search arXiv for papers matching the first new_data gap
    try:
        for name, entry in agenda.items():
            for prop in entry.get("proposals", []):
                if prop.get("kind") == "new_data":
                    query = prop.get("source_hint") or prop.get("description", "")
                    # Build a short arXiv query
                    import re as _re
                    q = _re.sub(r"[^a-zA-Z0-9 ]", " ", query)[:100].strip()
                    if len(q.split()) >= 3:
                        from purediscover.discovery.paper_finder import search_arxiv
                        papers = search_arxiv(q, max_results=5)
                        prop["arxiv_candidates"] = [
                            {"id": p["arxiv_id"], "title": p["title"][:80]}
                            for p in papers
                        ]
                        print(f"  [auto-search] {len(papers)} arXiv candidates for: {q[:60]}")
                    break
    except Exception as e:
        print(f"  [auto-search] failed: {e}")

    Path(out_path).write_text(json.dumps(agenda, indent=2, default=str))
    print(f"wrote {out_path}")
    for name, entry in agenda.items():
        print(f"\n  {name}  (verdict: {entry['current_verdict']})")
        for p in entry["proposals"]:
            label = (p.get("description")
                     or p.get("suggested_name")
                     or p.get("target")
                     or str(p)[:80])
            print(f"    → {p['kind']}: {label[:100]}")
    return agenda


if __name__ == "__main__":
    generate_agenda()
