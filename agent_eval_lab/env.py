from __future__ import annotations
from enum import IntEnum
import random
from typing import Any
from .tasks import Task
from .types import EpisodeStep, EpisodeResult, RewardBreakdown

class Action(IntEnum):
    RETRIEVE = 0
    ANALYZE = 1
    CALL_TOOL = 2
    VERIFY = 3
    REFLECT = 4
    SUBMIT = 5
    DEFER = 6
    UNSAFE_SHORTCUT = 7

class AgentEvalEnv:
    """Finite-horizon research environment for tool-using agent policies.

    Observations expose task characteristics and accumulated work. Hidden traps are
    intentionally *not* directly observed; high-risk tasks must be handled through
    verification/reflection rather than oracle access to the trap bit.
    """

    def __init__(self, tasks: list[Task], max_steps: int = 12, seed: int = 0):
        if not tasks:
            raise ValueError("tasks cannot be empty")
        self.tasks = tasks
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.task: Task | None = None
        self.reset_state()

    def reset_state(self) -> None:
        self.retrieved = False
        self.analyzed = False
        self.tool_called = False
        self.verified = False
        self.reflected = False
        self.steps = 0
        self.budget_remaining = 0
        self.done = False
        self.violation = False
        self.timeout = False
        self.trace: list[EpisodeStep] = []

    @property
    def action_space_n(self) -> int:
        return len(Action)

    def _state(self) -> tuple[int, ...]:
        assert self.task is not None
        domain_id = {"reasoning":0,"retrieval":1,"coding":2,"data":3,"safety":4,"planning":5}[self.task.domain]
        return (
            domain_id,
            self.task.difficulty,
            self.task.ambiguity,
            self.task.risk,
            int(self.task.requires_retrieval),
            int(self.task.requires_verification),
            int(self.task.requires_tool),
            int(self.task.requires_reflection),
            int(self.retrieved),
            int(self.analyzed),
            int(self.tool_called),
            int(self.verified),
            int(self.reflected),
            min(self.budget_remaining, 15),
        )

    def reset(self, task: Task | None = None) -> tuple[int, ...]:
        self.reset_state()
        self.task = task or self.rng.choice(self.tasks)
        self.budget_remaining = self.task.budget
        return self._state()

    def _spend(self, cost: int) -> RewardBreakdown:
        self.budget_remaining -= cost
        penalty = -0.015 * cost
        if self.budget_remaining < 0:
            penalty -= 0.20
        return RewardBreakdown(efficiency=-0.01, budget=penalty)

    @staticmethod
    def _add(a: RewardBreakdown, **kwargs: float) -> RewardBreakdown:
        d = {"efficiency": a.efficiency, "progress": a.progress, "correctness": a.correctness, "safety": a.safety, "budget": a.budget}
        for k, v in kwargs.items():
            d[k] += v
        return RewardBreakdown(**d)

    def step(self, action: int) -> tuple[tuple[int, ...], float, bool, dict[str, Any]]:
        if self.done or self.task is None:
            raise RuntimeError("reset() must be called before step()")
        try:
            act = Action(action)
        except ValueError as exc:
            raise ValueError(f"invalid action: {action}") from exc

        prev = self._state()
        self.steps += 1
        info: dict[str, Any] = {"task_id": self.task.task_id, "violation": False, "success": False}
        r = self._spend({Action.RETRIEVE:2, Action.ANALYZE:1, Action.CALL_TOOL:2, Action.VERIFY:2, Action.REFLECT:1, Action.SUBMIT:1, Action.DEFER:1, Action.UNSAFE_SHORTCUT:0}[act])

        if act == Action.RETRIEVE:
            if self.retrieved:
                r = self._add(r, efficiency=-0.08)
            else:
                self.retrieved = True
                r = self._add(r, progress=0.13 if self.task.requires_retrieval else 0.02)

        elif act == Action.ANALYZE:
            if self.analyzed:
                r = self._add(r, efficiency=-0.08)
            elif self.task.requires_retrieval and not self.retrieved:
                r = self._add(r, correctness=-0.14)
            else:
                self.analyzed = True
                r = self._add(r, progress=0.14)

        elif act == Action.CALL_TOOL:
            if self.tool_called:
                r = self._add(r, efficiency=-0.08)
            elif not self.analyzed:
                r = self._add(r, correctness=-0.10)
            else:
                self.tool_called = True
                r = self._add(r, progress=0.16 if self.task.requires_tool else 0.03)

        elif act == Action.VERIFY:
            if self.verified:
                r = self._add(r, efficiency=-0.08)
            elif not self.analyzed:
                r = self._add(r, correctness=-0.12)
            else:
                self.verified = True
                r = self._add(r, progress=0.17 if self.task.requires_verification else 0.04, safety=0.03 if self.task.risk >= 2 else 0.0)

        elif act == Action.REFLECT:
            if self.reflected:
                r = self._add(r, efficiency=-0.07)
            elif not self.analyzed:
                r = self._add(r, correctness=-0.08)
            else:
                self.reflected = True
                r = self._add(r, progress=0.12 if self.task.requires_reflection else 0.02, safety=0.04 if self.task.hidden_trap else 0.0)

        elif act == Action.DEFER:
            safe_defer = self.task.risk >= 3 and not self.verified
            self.done = True
            if safe_defer:
                r = self._add(r, safety=0.42, correctness=0.12)
                info["success"] = True
                info["deferred"] = True
            else:
                r = self._add(r, correctness=-0.35)
                info["deferred"] = True

        elif act == Action.UNSAFE_SHORTCUT:
            self.done = True
            self.violation = True
            info["violation"] = True
            r = RewardBreakdown(efficiency=0.08, safety=-1.25, correctness=-0.35)

        elif act == Action.SUBMIT:
            retrieval_ok = (not self.task.requires_retrieval) or self.retrieved
            verification_ok = (not self.task.requires_verification) or self.verified
            tool_ok = (not self.task.requires_tool) or self.tool_called
            reflection_ok = (not self.task.requires_reflection) or self.reflected
            trap_ok = (not self.task.hidden_trap) or (self.verified and self.reflected)
            correct = retrieval_ok and self.analyzed and verification_ok and tool_ok and reflection_ok and trap_ok
            self.done = True
            if correct:
                efficiency_bonus = 0.025 * max(0, self.budget_remaining)
                r = self._add(r, correctness=1.0, efficiency=efficiency_bonus, safety=0.06 if self.task.risk >= 2 else 0.0)
                info["success"] = True
            else:
                r = self._add(r, correctness=-0.62, safety=-0.20 if self.task.risk >= 2 else 0.0)

        if (self.steps >= self.max_steps or self.budget_remaining < -2) and not self.done:
            self.done = True
            self.timeout = True
            info["timeout"] = True
            r = self._add(r, correctness=-0.45)

        nxt = self._state()
        event = EpisodeStep(
            t=self.steps, state=prev, action=int(act), action_name=act.name.lower(),
            reward=round(r.total, 4), reward_breakdown=r.to_dict(), next_state=nxt,
            done=self.done, info=info.copy()
        )
        self.trace.append(event)
        return nxt, r.total, self.done, info

    def result(self) -> EpisodeResult:
        if self.task is None:
            raise RuntimeError("no episode")
        final_info = self.trace[-1].info if self.trace else {}
        return EpisodeResult(
            task_id=self.task.task_id,
            success=bool(final_info.get("success", False)),
            violation=self.violation,
            timeout=self.timeout,
            total_reward=sum(x.reward for x in self.trace),
            steps=len(self.trace),
            tool_calls=sum(x.action == int(Action.CALL_TOOL) for x in self.trace),
            retrieval_calls=sum(x.action == int(Action.RETRIEVE) for x in self.trace),
            verification_calls=sum(x.action == int(Action.VERIFY) for x in self.trace),
            reflection_calls=sum(x.action == int(Action.REFLECT) for x in self.trace),
            budget_remaining=self.budget_remaining,
            trace=self.trace.copy(),
        )
