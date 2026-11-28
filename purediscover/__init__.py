"""purediscover — pure Python symbolic discovery."""
from purediscover.symbolic import discover_law, Grammar
from purediscover.groups import explore_groups
from purediscover.mdl import mdl_score
from purediscover.audit import replay_audit
__all__ = ["discover_law", "Grammar", "explore_groups", "mdl_score", "replay_audit"]
__version__ = "0.1.0"

# --- autonomous scientist extensions ---
try:
    # lazy: import purediscover.daemon directly when needed
    from purediscover.meta import MetaTuner
    from purediscover.agenda import Agenda
    from purediscover.retro import retrospective_audit
    from purediscover.memory import Memory
    from purediscover.verify import (
        beats_baseline, provenance_record, directive_complete, brier_score,
    )
    from purediscover.scheduler import Scheduler
    from purediscover.closed_loop_tracked import TrackedClosedLoop
    from purediscover.experiment_design_cal import propose_experiment_calibrated
except Exception:
    pass
