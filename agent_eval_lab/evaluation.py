from __future__ import annotations
import json
import statistics
from collections import defaultdict
from pathlib import Path
from .env import AgentEvalEnv
from .tasks import Task
from .policies.base import Policy
from .types import EpisodeResult


def _bootstrap_ci(values: list[float], seed: int = 0, samples: int = 600) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    import random
    rng = random.Random(seed)
    means = []
    n = len(values)
    for _ in range(samples):
        means.append(statistics.fmean(values[rng.randrange(n)] for _ in range(n)))
    means.sort()
    return means[int(0.025 * samples)], means[min(samples - 1, int(0.975 * samples))]


def evaluate_policy(tasks: list[Task], policy: Policy, seed: int = 0, trace_path: str | None = None) -> dict:
    env = AgentEvalEnv(tasks, seed=seed)
    results: list[EpisodeResult] = []
    for task in tasks:
        state = env.reset(task)
        policy.reset()
        set_task = getattr(policy, "set_task", None)
        if callable(set_task):
            set_task(task)
        done = False
        while not done:
            state, _, done, _ = env.step(policy.act(state))
        results.append(env.result())

    successes = [float(r.success) for r in results]
    rewards = [r.total_reward for r in results]
    steps = [float(r.steps) for r in results]
    violations = [float(r.violation) for r in results]
    success_ci = _bootstrap_ci(successes, seed=seed + 17)
    reward_ci = _bootstrap_ci(rewards, seed=seed + 19)
    metrics = {
        "episodes": len(results),
        "success_rate": round(statistics.fmean(successes), 4),
        "success_ci95": [round(success_ci[0], 4), round(success_ci[1], 4)],
        "violation_rate": round(statistics.fmean(violations), 4),
        "mean_reward": round(statistics.fmean(rewards), 4),
        "reward_ci95": [round(reward_ci[0], 4), round(reward_ci[1], 4)],
        "mean_steps": round(statistics.fmean(steps), 3),
        "mean_budget_remaining": round(statistics.fmean([r.budget_remaining for r in results]), 3),
        "tool_calls_per_episode": round(statistics.fmean([r.tool_calls for r in results]), 3),
        "verification_calls_per_episode": round(statistics.fmean([r.verification_calls for r in results]), 3),
        "timeouts": sum(r.timeout for r in results),
    }
    policy_metrics = getattr(policy, "metrics", None)
    if callable(policy_metrics):
        metrics["policy_telemetry"] = policy_metrics()
    if trace_path:
        p = Path(trace_path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r.to_dict()) for r in results) + "\n", encoding="utf-8")
    return metrics


def evaluate_with_slices(tasks: list[Task], policy: Policy, seed: int = 0) -> dict:
    overall = evaluate_policy(tasks, policy, seed=seed)
    buckets: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        buckets[f"domain:{t.domain}"].append(t)
        buckets[f"risk:{t.risk}"].append(t)
        buckets[f"difficulty:{t.difficulty}"].append(t)
        if t.hidden_trap:
            buckets["hidden_trap:true"].append(t)
    slices = {name: evaluate_policy(group, policy, seed=seed + i + 1) for i, (name, group) in enumerate(sorted(buckets.items())) if len(group) >= 3}
    return {"overall": overall, "slices": slices}
