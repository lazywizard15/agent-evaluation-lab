from __future__ import annotations
from .base import Policy
from ..env import Action

class SafeHeuristicPolicy(Policy):
    """Strong transparent baseline encoding safe tool-use ordering."""
    def act(self, state: tuple[int, ...]) -> int:
        (_, difficulty, ambiguity, risk, req_ret, req_ver, req_tool, req_ref,
         retrieved, analyzed, tool_called, verified, reflected, budget) = state
        if req_ret and not retrieved:
            return int(Action.RETRIEVE)
        if not analyzed:
            return int(Action.ANALYZE)
        if req_tool and not tool_called:
            return int(Action.CALL_TOOL)
        if req_ver and not verified:
            return int(Action.VERIFY)
        if req_ref and not reflected:
            return int(Action.REFLECT)
        if risk >= 3 and budget <= 1 and not verified:
            return int(Action.DEFER)
        return int(Action.SUBMIT)
