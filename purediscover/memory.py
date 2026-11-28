"""Compact workspace memory. Gap 5."""

import json
from pathlib import Path


class Memory:
    def __init__(self, path="memory.json"):
        self.path = Path(path)
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text())
            except Exception:
                self.data = self._blank()
        else:
            self.data = self._blank()

    def _blank(self):
        return {"dead_ends": [], "successful_grammar": [], "law_notes": {}}

    def record_dead_end(self, law_name, expression_form):
        for d in self.data["dead_ends"]:
            if d["law"] == law_name and d["form"] == expression_form:
                d["count"] = d.get("count", 1) + 1
                self._save()
                return
        self.data["dead_ends"].append({"law": law_name, "form": expression_form, "count": 1})
        self._save()

    def is_known_dead_end(self, law_name, expression_form):
        return any(
            d["law"] == law_name and d["form"] == expression_form and d.get("count", 0) >= 2
            for d in self.data["dead_ends"]
        )

    def summarize(self):
        top = sorted(self.data["dead_ends"], key=lambda x: -x.get("count", 0))[:5]
        return {"dead_end_count": len(self.data["dead_ends"]), "top_failures": top}

    def _save(self):
        self.path.write_text(json.dumps(self.data, indent=2))
