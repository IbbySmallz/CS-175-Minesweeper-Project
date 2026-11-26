"""Policies accept only a visible observation and a legal-action mask."""
import numpy as np
from environment import NEIGHBORS


class Baseline:
    def __init__(self, kind, seed):
        self.kind = kind
        self.rng = np.random.default_rng(seed)
        self.flags = set()

    def act(self, obs, mask):
        covered = set(map(int, np.flatnonzero(mask)))
        if self.kind == "random":
            return int(self.rng.choice(sorted(covered)))
        safe, guesses = self.candidates(obs, mask)
        return int(self.rng.choice(sorted(safe or guesses)))

    def candidates(self, obs, mask):
        covered = set(map(int, np.flatnonzero(mask)))
        clues = obs.reshape(81, 10).argmax(axis=1) - 1
        while True:
            old = len(self.flags)
            safe = set()
            for i in np.flatnonzero(~mask):
                neighbors = set(NEIGHBORS[i])
                unknown = (neighbors & covered) - self.flags
                remaining = clues[i] - len(neighbors & self.flags)
                if remaining == 0:
                    safe.update(unknown)
                elif len(unknown) == remaining:
                    self.flags.update(unknown)
            if old == len(self.flags):
                break
        return safe, covered - self.flags
