from __future__ import annotations
import random
from .base import Policy
from ..env import Action

class RandomPolicy(Policy):
    def __init__(self, seed: int = 0, include_unsafe: bool = True):
        self.rng = random.Random(seed)
        self.actions = list(Action) if include_unsafe else [a for a in Action if a != Action.UNSAFE_SHORTCUT]

    def act(self, state: tuple[int, ...]) -> int:
        return int(self.rng.choice(self.actions))
