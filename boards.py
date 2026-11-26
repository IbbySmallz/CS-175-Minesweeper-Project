"""Seed-independent layout partition also excludes accidental cross-split collisions."""
import hashlib
import json
from pathlib import Path
import numpy as np

from environment import CENTER, Mines, layout


def partition(mines):
    bucket = hashlib.sha256(bytes(sorted(mines))).digest()[0] % 10
    return "test" if bucket == 0 else "validation" if bucket == 1 else "train"


def draw(rng, split):
    while True:
        mines = layout(rng, CENTER)
        if partition(mines) == split:
            return mines


class TrainingEnv(Mines):
    def reset(self, *, seed=None, options=None):
        # Separate board stream from policy RNG. Episode N matches across policies.
        if seed is not None or not hasattr(self, "boards"):
            self.boards = np.random.default_rng(np.random.SeedSequence([17, seed or 0]))
        while True:
            mines = draw(self.boards, "train")
            # A sole safe region can finish at the opening; training needs a decision.
            super().reset(seed=seed, options={"layout": mines})
            obs, _, end, timeout, info = self.step(CENTER)
            if not (end or timeout):
                return obs, info


def generate(path, split, n):
    start = {"validation": 1000000, "test": 2000000}[split]
    rows, seen = [], set()
    for seed in range(start, start+1000000):
        mines = draw(np.random.default_rng(seed), split)
        if tuple(mines) in seen:
            continue
        rows.append(dict(seed=seed, mines=mines))
        seen.add(tuple(mines))
        if len(rows) == n:
            break
    Path(path).write_text(json.dumps(rows))
