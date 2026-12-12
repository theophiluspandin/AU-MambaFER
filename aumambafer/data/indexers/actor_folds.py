"""Actor-independent folds balanced by sex (PLANS/03 §5, PLANS/04 §3): the actors of each sex are
shuffled with a fixed seed and dealt round robin to the k folds, so every fold has (almost) the
same number of male and female actors and no actor appears in two folds."""

from __future__ import annotations

import numpy as np


def sex_balanced_folds(actor_sex: dict[str, str], k: int, seed: int = 42) -> dict[str, int]:
    """{actor: fold 1..k}."""
    rng = np.random.default_rng(seed)
    out: dict[str, int] = {}
    offset = 0
    for sex in sorted(set(actor_sex.values())):
        actors = sorted(a for a, s in actor_sex.items() if s == sex)
        for i, a in enumerate(rng.permutation(actors)):
            out[str(a)] = 1 + (offset + i) % k
        offset += len(actors)
    return out
