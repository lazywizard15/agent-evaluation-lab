from __future__ import annotations
from abc import ABC, abstractmethod

class Policy(ABC):
    @abstractmethod
    def act(self, state: tuple[int, ...]) -> int: ...

    def reset(self) -> None:
        pass
