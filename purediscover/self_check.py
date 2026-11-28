"""Verify every extension imports cleanly."""

import importlib

MODULES = [
    "purediscover.daemon",
    "purediscover.meta",
    "purediscover.agenda",
    "purediscover.retro",
    "purediscover.memory",
    "purediscover.verify",
    "purediscover.scheduler",
    "purediscover.closed_loop_tracked",
    "purediscover.experiment_design_cal",
]

if __name__ == "__main__":
    ok, fail = [], []
    for m in MODULES:
        try:
            importlib.import_module(m)
            ok.append(m)
        except Exception as e:
            fail.append((m, repr(e)))
    for m in ok:
        print("OK  ", m)
    for m, e in fail:
        print("FAIL", m, e)
    raise SystemExit(0 if not fail else 1)
