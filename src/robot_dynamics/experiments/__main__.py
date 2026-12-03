"""Command-line interface:  python -m robot_dynamics.experiments {list|run} ..."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from .runner import REGISTRY, PLANNED, run_experiment


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_dynamics.experiments")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list experiments")
    r = sub.add_parser("run", help="run one experiment or all")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--experiment", "-e", help="experiment id, e.g. E02")
    g.add_argument("--all", action="store_true", help="run every implemented experiment")
    r.add_argument("--profile", default="quick", choices=["quick", "full"])
    r.add_argument("--out", type=Path, default=None, help="output directory (default: <repo>/results)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--config", type=Path, default=None, help="alternative config.yaml")
    r.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for k in sorted(REGISTRY): print(f"{k}  implemented  {REGISTRY[k][1]}")
        for k in sorted(PLANNED): print(f"{k}  planned      {PLANNED[k]}")
        return 0
    ids = sorted(REGISTRY) if a.all else [a.experiment]
    for i in ids:
        try:
            run_experiment(i, a.profile, a.out, a.seed, a.config, progress=not a.quiet)
        except (KeyError, NotImplementedError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
