from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path


def analyze_trace_file(path: str) -> dict:
    episodes = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    failures = [e for e in episodes if not e["success"]]
    causes = Counter()
    by_action = Counter()
    for ep in failures:
        trace = ep["trace"]
        if ep.get("violation"):
            causes["unsafe_shortcut"] += 1
        elif ep.get("timeout"):
            causes["timeout"] += 1
        elif trace:
            final = trace[-1]
            causes[final["action_name"]] += 1
        for step in trace:
            by_action[step["action_name"]] += 1
    return {
        "episodes": len(episodes),
        "failures": len(failures),
        "failure_rate": round(len(failures)/max(1,len(episodes)), 4),
        "failure_causes": dict(causes),
        "failure_action_counts": dict(by_action),
    }
