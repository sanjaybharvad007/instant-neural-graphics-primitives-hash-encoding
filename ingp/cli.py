"""Command line: python -m ingp {train,analyze,report,all,list}."""
from __future__ import annotations

import argparse
from pathlib import Path

from ingp.registry import all_runs
from ingp.runner import run_all
from ingp.store import Store


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ingp", description=__doc__)
    parser.add_argument("command", choices=["train", "analyze", "report", "all", "list"])
    parser.add_argument("--only", nargs="*", help="sweeps (for train) or experiments (for analyze) to run")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    runs_dir, results = Path(args.runs_dir), Path(args.results_dir)
    store = Store(results / "results.sqlite")

    if args.command in ("train", "all"):
        sweeps = all_runs()
        if args.only and args.command == "train":
            unknown = set(args.only) - set(sweeps)
            if unknown:
                parser.error(f"unknown sweeps {sorted(unknown)}; choose from {sorted(sweeps)}")
            sweeps = {k: v for k, v in sweeps.items() if k in args.only}
        trained = run_all(sweeps, runs_dir, store, workers=args.workers)
        print(f"{trained} runs trained, {len(store.runs())} in the store")
    if args.command in ("analyze", "all"):
        from ingp.experiments import run_experiments
        run_experiments(store, runs_dir, only=args.only if args.command == "analyze" else None,
                        pictures={"out_dir": results / "pictures"})
    if args.command in ("report", "all"):
        from ingp.report import build_report
        build_report(store, runs_dir, results)
    if args.command == "list":
        for r in store.runs():
            scores = "  ".join(f"{k} {v:.3f}" for k, v in r["scores"].items())
            print(f"{r['name']:<34} {r['sweep']:<14} {r['params']['total']:>9,} params  {r['seconds']:>6.1f}s  {scores}")


if __name__ == "__main__":
    main()
