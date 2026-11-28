"""Retrospective re-audit of stored discoveries. Gap 4."""

import json
from pathlib import Path

try:
    from purediscover.audit import audit_discovery
except Exception:
    audit_discovery = None


def retrospective_audit(history_path="daemon_state.json"):
    path = Path(history_path)
    if not path.exists() or audit_discovery is None:
        return []
    records = json.loads(path.read_text())
    corrections = []
    for r in records:
        if not r.get("audit_accept", False):
            continue
        try:
            new_audit = audit_discovery(
                law_name=r["law_name"],
                node_count=len(r.get("expression") or ""),
                consistency_error=r.get("fit_error") or 1.0,
            )
            if not new_audit.accept:
                r["audit_accept"] = False
                r["retro_retracted"] = True
                corrections.append(r)
        except Exception:
            continue
    path.write_text(json.dumps(records, indent=2))
    return corrections
