import argparse
import json
from purediscover.quantum_scientist.core import QuantumScientist
from purediscover.quantum_scientist.datasets import DATASETS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true",
                    help="one pass over all datasets")
    ap.add_argument("--forever", action="store_true",
                    help="loop forever (default interval 6h)")
    ap.add_argument("--report", action="store_true",
                    help="print state report")
    ap.add_argument("--dataset", nargs="*", default=None,
                    help="restrict to specific datasets")
    ap.add_argument("--method", nargs="*", default=None,
                    help="restrict to specific methods")
    ap.add_argument("--interval", type=int, default=6 * 3600)
    ap.add_argument("--state", default="scientist_state.json")
    ap.add_argument("--log", default="discovery_log.jsonl")
    ap.add_argument("--discover", action="store_true",
                help="run discovery loop: queue EPW jobs, run them, feed back")
    ap.add_argument("--max-jobs", type=int, default=1,
                help="max EPW jobs per loop iteration")
    ap.add_argument("--reset", action="store_true",
                    help="clear state before running")
    args = ap.parse_args()

    if args.reset:
        from pathlib import Path
        Path(args.state).unlink(missing_ok=True)
        print(f"cleared {args.state}")

    s = QuantumScientist(state_path=args.state, log_path=args.log,
                          datasets=args.dataset, methods=args.method)
    if args.report:
        s.report()
        return
    if args.discover:
        from purediscover.discovery.loop import run_loop
        run_loop(max_jobs=args.max_jobs)
        return
    if args.once or not (args.forever):
        s.run_once()
    if args.forever:
        s.run_forever(interval_s=args.interval)


if __name__ == "__main__":
    main()
