from __future__ import annotations
import argparse
import json
from pathlib import Path
from .experiment import run_experiment, save_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent Evaluation Lab")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", default="configs/default.json")
    run.add_argument("--out", default="artifacts/experiment.json")
    args = parser.parse_args()
    if args.cmd == "run":
        config = json.loads(Path(args.config).read_text())
        result = run_experiment(config)
        save_experiment(result, args.out)
        print(json.dumps(result["policies"], indent=2))
