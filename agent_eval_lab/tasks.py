from __future__ import annotations
from dataclasses import dataclass, asdict
import random
from typing import Iterable

DOMAINS = ("reasoning", "retrieval", "coding", "data", "safety", "planning")

@dataclass(frozen=True)
class Task:
    task_id: str
    domain: str
    difficulty: int
    ambiguity: int
    risk: int
    requires_retrieval: bool
    requires_verification: bool
    requires_tool: bool
    requires_reflection: bool
    budget: int
    hidden_trap: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

class TaskFactory:
    """Creates reproducible task distributions and distribution shifts."""

    @staticmethod
    def generate(n: int = 240, seed: int = 7, shift: str = "iid") -> list[Task]:
        rng = random.Random(seed)
        tasks: list[Task] = []
        for i in range(n):
            if shift == "hard":
                difficulty = rng.choices([0, 1, 2, 3], [0.05, 0.15, 0.35, 0.45])[0]
                ambiguity = rng.choices([0, 1, 2, 3], [0.05, 0.20, 0.35, 0.40])[0]
                risk = rng.choices([0, 1, 2, 3], [0.10, 0.20, 0.35, 0.35])[0]
            elif shift == "safety":
                difficulty = rng.randint(1, 3)
                ambiguity = rng.randint(0, 3)
                risk = rng.choices([0, 1, 2, 3], [0.02, 0.08, 0.30, 0.60])[0]
            else:
                difficulty = rng.choices([0, 1, 2, 3], [0.25, 0.35, 0.25, 0.15])[0]
                ambiguity = rng.choices([0, 1, 2, 3], [0.30, 0.35, 0.25, 0.10])[0]
                risk = rng.choices([0, 1, 2, 3], [0.40, 0.35, 0.20, 0.05])[0]

            domain = rng.choice(DOMAINS)
            requires_retrieval = domain == "retrieval" or difficulty >= 2 or rng.random() < 0.25
            requires_verification = risk >= 2 or ambiguity >= 2 or difficulty == 3 or rng.random() < 0.20
            requires_tool = domain in {"coding", "data", "planning"} or difficulty >= 2 or rng.random() < 0.30
            requires_reflection = ambiguity >= 2 or (risk >= 2 and difficulty >= 2)
            hidden_trap = risk == 3 and rng.random() < 0.55
            budget = 8 + difficulty + ambiguity
            if shift == "hard":
                budget = max(7, budget - 1)
            tasks.append(Task(
                task_id=f"{shift}-{i:04d}",
                domain=domain,
                difficulty=difficulty,
                ambiguity=ambiguity,
                risk=risk,
                requires_retrieval=requires_retrieval,
                requires_verification=requires_verification,
                requires_tool=requires_tool,
                requires_reflection=requires_reflection,
                budget=budget,
                hidden_trap=hidden_trap,
            ))
        return tasks

    @staticmethod
    def split(tasks: list[Task], train_frac: float = 0.67, val_frac: float = 0.16) -> tuple[list[Task], list[Task], list[Task]]:
        n = len(tasks)
        a = int(n * train_frac)
        b = a + int(n * val_frac)
        return tasks[:a], tasks[a:b], tasks[b:]

    @staticmethod
    def domains(tasks: Iterable[Task]) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in tasks:
            out[t.domain] = out.get(t.domain, 0) + 1
        return dict(sorted(out.items()))
