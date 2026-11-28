"""Tracking wrapper around ClosedLoopDiscovery. Gap 6."""

import json
import time

try:
    from purediscover.closed_loop import ClosedLoopDiscovery
except Exception:
    from .closed_loop import ClosedLoopDiscovery


class TrackedClosedLoop(ClosedLoopDiscovery):
    def __init__(self, *args, tracking_path="tracking.jsonl", **kwargs):
        super().__init__(*args, **kwargs)
        self.tracking_path = tracking_path

    def run(self):
        result = super().run()
        track = {
            "expression": str(getattr(result, "discovered_expr", "")),
            "fit": getattr(result, "discovered_fit", None),
            "iteration": getattr(result, "final_iteration", 0),
            "timestamp": time.time(),
        }
        with open(self.tracking_path, "a") as f:
            f.write(json.dumps(track) + "\n")
        return result
