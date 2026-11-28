"""Self-improvement: adjust search parameters from run history. Gap 2."""

import json
from pathlib import Path
from collections import Counter


class MetaTuner:
    def __init__(self, history_path="daemon_state.json"):
        self.history_path = Path(history_path)
        self.records = []
        if self.history_path.exists():
            try:
                self.records = json.loads(self.history_path.read_text())
            except Exception:
                self.records = []

    def failure_profile(self):
        fails = [r for r in self.records if not r.get("audit_accept", False)]
        reasons = Counter()
        for r in fails:
            if r.get("novelty_class") == "NONE":
                reasons["search_miss"] += 1
            elif (r.get("fit_error") or 1.0) > 0.1:
                reasons["fit_bad"] += 1
            elif "multi_var" in (r.get("expression") or ""):
                reasons["multi_var_unsupported"] += 1
        return reasons

    def auto_tune(self):
        profile = self.failure_profile()
        overrides = {}
        if profile.get("search_miss", 0) > 5:
            overrides["compose_budget"] = 15.0
        if profile.get("multi_var_unsupported", 0) > 3:
            overrides["grammar_depth"] = 3
        if profile.get("fit_bad", 0) > 10:
            overrides["max_iterations"] = 8
        return overrides
