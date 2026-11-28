"""Dynamic workflow topology. Gap 9."""


class Scheduler:
    STAGES = (
        "direct_search",
        "propose_experiment",
        "compositional_search",
        "audit",
        "theory_generation",
        "stop",
    )

    def __init__(self):
        self.stage = "direct_search"

    def next_action(self, state):
        n_points = getattr(state, "n_points", 0)
        top_fit = getattr(state, "top_fit", 1.0) or 1.0
        top_expr = getattr(state, "top_expr", None)
        audited = getattr(state, "audited", False)
        accept = getattr(state, "audit_accept", False)
        if n_points < 5:
            self.stage = "propose_experiment"
        elif top_fit > 0.1:
            self.stage = "compositional_search"
        elif top_expr is not None and not audited:
            self.stage = "audit"
        elif audited and accept:
            self.stage = "theory_generation"
        else:
            self.stage = "stop"
        return self.stage
