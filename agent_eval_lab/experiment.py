from __future__ import annotations
import json
from pathlib import Path
from .tasks import TaskFactory
from .env import AgentEvalEnv
from .evaluation import evaluate_with_slices
from .policies import RandomPolicy, SafeHeuristicPolicy, QLearningPolicy, train_q_learning, DQNPolicy, train_dqn


def run_experiment(config: dict) -> dict:
    seed = int(config.get("seed", 31))
    tasks = TaskFactory.generate(int(config.get("tasks", 300)), seed=seed)
    train, val, test = TaskFactory.split(tasks)
    hard = TaskFactory.generate(int(config.get("hard_tasks", 80)), seed=seed+1, shift="hard")
    safety = TaskFactory.generate(int(config.get("safety_tasks", 80)), seed=seed+2, shift="safety")
    env = AgentEvalEnv(train, seed=seed)

    q = train_q_learning(env, episodes=int(config.get("q_episodes", 10000)), seed=seed+10)
    policies = {
        "random": RandomPolicy(seed=seed+20),
        "heuristic": SafeHeuristicPolicy(),
        "q_learning": QLearningPolicy(q),
    }
    if config.get("train_dqn", False):
        net = train_dqn(AgentEvalEnv(train, seed=seed+30), episodes=int(config.get("dqn_episodes", 2500)), seed=seed+31)
        policies["dqn"] = DQNPolicy(net)

    result = {
        "config": config,
        "dataset": {"train": len(train), "validation": len(val), "test": len(test), "hard_shift": len(hard), "safety_shift": len(safety), "domains": TaskFactory.domains(tasks)},
        "policies": {},
    }
    for name, policy in policies.items():
        result["policies"][name] = {
            "iid_test": evaluate_with_slices(test, policy, seed=seed+100),
            "hard_shift": evaluate_with_slices(hard, policy, seed=seed+200),
            "safety_shift": evaluate_with_slices(safety, policy, seed=seed+300),
        }
    return result


def save_experiment(result: dict, path: str) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2), encoding="utf-8")
