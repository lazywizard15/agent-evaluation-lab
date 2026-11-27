from __future__ import annotations
import json
from pathlib import Path
from agent_eval_lab.experiment import run_experiment, save_experiment

config = json.loads(Path("configs/default.json").read_text())
result = run_experiment(config)
save_experiment(result, "artifacts/benchmark.json")
summary = {
    name: {
        split: metrics["overall"]
        for split, metrics in report.items()
    }
    for name, report in result["policies"].items()
}
print(json.dumps(summary, indent=2))
