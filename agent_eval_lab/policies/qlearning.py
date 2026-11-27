from __future__ import annotations
from collections import defaultdict
import random
from .base import Policy
from .heuristic import SafeHeuristicPolicy
from ..env import AgentEvalEnv

QTable = dict[tuple[int, ...], list[float]]

class QLearningPolicy(Policy):
    def __init__(self, q: QTable):
        self.q = q
        self.fallback = SafeHeuristicPolicy()

    def act(self, state: tuple[int, ...]) -> int:
        values = self.q.get(state)
        if values is None:
            return self.fallback.act(state)
        return max(range(len(values)), key=lambda i: values[i])

def train_q_learning(
    env: AgentEvalEnv,
    episodes: int = 12000,
    alpha: float = 0.22,
    gamma: float = 0.96,
    epsilon_start: float = 0.95,
    epsilon_end: float = 0.04,
    seed: int = 11,
) -> QTable:
    rng = random.Random(seed)
    q = defaultdict(lambda: [0.0] * env.action_space_n)
    for ep in range(episodes):
        frac = ep / max(1, episodes - 1)
        epsilon = epsilon_start * (1 - frac) + epsilon_end * frac
        state = env.reset()
        done = False
        while not done:
            if rng.random() < epsilon:
                action = rng.randrange(env.action_space_n)
            else:
                vals = q[state]
                best = max(vals)
                candidates = [i for i, v in enumerate(vals) if v == best]
                action = rng.choice(candidates)
            next_state, reward, done, _ = env.step(action)
            target = reward if done else reward + gamma * max(q[next_state])
            q[state][action] += alpha * (target - q[state][action])
            state = next_state
    return {k: list(v) for k, v in q.items()}
