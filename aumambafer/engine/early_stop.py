"""Early stopping on validation signals only (thesis ¶351-353).

Patience P restarts whenever any of the `criteria` (UAR, WAR) improves by more than `min_delta`
(the thesis-v1 "multi-criterion" rule); the checkpoint is selected on `select` (UAR) alone. The
thesis guards are active after epoch `after`: plateau (validation loss not down by more than
`loss_delta` and `select` not improved, both for `epochs` epochs) and jump (validation loss up
by more than `rise` relative to the previous epoch for `epochs` epochs in a row while `select` is
more than `drop` below its best). The validation loss is plain NLL (C9).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class Decision:
    improved: bool
    stop: bool
    reason: str = ""


class EarlyStopping:
    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 0.0005,
        criteria: tuple[str, ...] = ("uar",),
        select: str = "uar",
        plateau: dict[str, Any] | None = None,
        jump: dict[str, Any] | None = None,
    ):
        self.patience, self.min_delta, self.plateau, self.jump = patience, min_delta, plateau, jump
        self.select = select
        self.criteria_best = dict.fromkeys(criteria, -math.inf)
        self.best, self.best_epoch, self.select_bad, self.bad = -math.inf, None, 0, 0
        self.best_loss, self.loss_bad = math.inf, 0
        self.prev_loss, self.rises = None, 0

    def step(self, epoch: int, metrics: dict[str, float], val_loss: float) -> Decision:
        metric = metrics[self.select]
        improved = metric > self.best + self.min_delta
        if improved:
            self.best, self.best_epoch, self.select_bad = metric, epoch, 0
        else:
            self.select_bad += 1
        any_improved = False
        for k, best in self.criteria_best.items():
            if metrics[k] > best + self.min_delta:
                self.criteria_best[k], any_improved = metrics[k], True
        self.bad = 0 if any_improved else self.bad + 1
        if self.plateau:
            if val_loss < self.best_loss - self.plateau["loss_delta"]:
                self.best_loss, self.loss_bad = val_loss, 0
            else:
                self.loss_bad += 1
        if self.jump:
            rose = self.prev_loss is not None and val_loss > self.prev_loss * (
                1 + self.jump["rise"]
            )
            self.rises = self.rises + 1 if rose else 0
        self.prev_loss = val_loss

        reason = ""
        if self.bad >= self.patience:
            reason = f"patience: no {'/'.join(self.criteria_best)} gain for {self.bad} epochs"
        elif (
            self.plateau
            and epoch > self.plateau["after"]
            and min(self.loss_bad, self.select_bad) >= self.plateau["epochs"]
        ):
            reason = f"plateau guard: loss and metric flat for {self.plateau['epochs']} epochs"
        elif (
            self.jump
            and epoch > self.jump["after"]
            and self.rises >= self.jump["epochs"]
            and metric < self.best - self.jump["drop"]
        ):
            reason = f"jump guard: loss up > {self.jump['rise']:.0%} for {self.rises} epochs"
        return Decision(improved, bool(reason), reason)
