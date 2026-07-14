from __future__ import annotations

from dataclasses import dataclass
from typing import NewType, override

Timestamp = NewType("Timestamp", int)
Seconds = NewType("Seconds", int)


@dataclass(frozen=True, slots=True)
class ClockAdvanceError(ValueError):
    seconds: Seconds

    @override
    def __str__(self) -> str:
        return f"clock advance must be non-negative: {self.seconds}"


@dataclass(frozen=True, slots=True)
class FrozenClock:
    instant: Timestamp

    def now(self) -> Timestamp:
        return self.instant

    def advance(self, seconds: Seconds) -> FrozenClock:
        if seconds < 0:
            raise ClockAdvanceError(seconds=seconds)
        return FrozenClock(Timestamp(self.instant + seconds))
