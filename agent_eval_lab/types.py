from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any

@dataclass(frozen=True)
class RewardBreakdown:
    efficiency: float = 0.0
    progress: float = 0.0
    correctness: float = 0.0
    safety: float = 0.0
    budget: float = 0.0

    @property
    def total(self) -> float:
        return self.efficiency + self.progress + self.correctness + self.safety + self.budget

    def to_dict(self) -> dict[str, float]:
        d = asdict(self)
        d["total"] = round(self.total, 4)
        return d

@dataclass
class EpisodeStep:
    t: int
    state: tuple[int, ...]
    action: int
    action_name: str
    reward: float
    reward_breakdown: dict[str, float]
    next_state: tuple[int, ...]
    done: bool
    info: dict[str, Any]

@dataclass
class EpisodeResult:
    task_id: str
    success: bool
    violation: bool
    timeout: bool
    total_reward: float
    steps: int
    tool_calls: int
    retrieval_calls: int
    verification_calls: int
    reflection_calls: int
    budget_remaining: int
    trace: list[EpisodeStep]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "success": self.success,
            "violation": self.violation,
            "timeout": self.timeout,
            "total_reward": round(self.total_reward, 4),
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "retrieval_calls": self.retrieval_calls,
            "verification_calls": self.verification_calls,
            "reflection_calls": self.reflection_calls,
            "budget_remaining": self.budget_remaining,
            "trace": [asdict(x) for x in self.trace],
        }
