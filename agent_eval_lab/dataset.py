from __future__ import annotations
import json
from pathlib import Path
from .env import AgentEvalEnv
from .tasks import Task
from .policies.base import Policy


def collect_rollouts(tasks: list[Task], policy: Policy, output_path: str, seed: int = 0) -> int:
    env = AgentEvalEnv(tasks, seed=seed)
    p = Path(output_path); p.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        state = env.reset(task); done = False
        while not done:
            action = policy.act(state)
            next_state, reward, done, info = env.step(action)
            rows.append({
                "task": task.to_dict(), "state": state, "action": action,
                "next_state": next_state, "reward": round(reward, 4),
                "done": done, "info": info,
            })
            state = next_state
    p.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
    return len(rows)
