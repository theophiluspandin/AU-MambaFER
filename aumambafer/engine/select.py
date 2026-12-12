"""Epoch selection on a trailing mean (c2_plan section 7, rule 7.1, locked 2026-11-03).

`update(value)` returns the mean of the last `window` values, or None until `window` values
exist (the window starts at epoch `window`). With window 1 it returns the value itself. The
caller replaces its best only on a strictly larger result, so a tie keeps the earlier epoch."""

from __future__ import annotations


class WindowSelector:
    def __init__(self, window: int):
        if window < 1:
            raise ValueError(f"select_window must be >= 1, got {window}")
        self.window = window
        self.values: list[float] = []

    def update(self, value: float) -> float | None:
        self.values.append(float(value))
        if len(self.values) < self.window:
            return None
        tail = self.values[-self.window :]
        return sum(tail) / self.window

    def state(self) -> list[float]:
        return list(self.values)

    def load_state(self, values: list[float]) -> None:
        self.values = list(values)
