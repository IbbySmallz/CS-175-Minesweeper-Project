"""Beginner Minesweeper. Policies only receive the visible grid and legal mask."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

CENTER = 40
NEIGHBORS = [tuple(9*r+c for r in range(max(0,i//9-1), min(9,i//9+2))
                   for c in range(max(0,i%9-1), min(9,i%9+2)) if 9*r+c != i)
             for i in range(81)]
ENCODE = np.eye(10, dtype=np.uint8)


def layout(rng, opening):
    return sorted(map(int, rng.choice(np.delete(np.arange(81), opening), 10, replace=False)))


class Mines(gym.Env):
    def __init__(self, bonus=0., cap=100):
        super().__init__()
        if cap < 1 or bonus < 0:
            raise ValueError("Expected positive cap and nonnegative bonus")
        self.bonus, self.cap = bonus, cap
        self.action_space = spaces.Discrete(81)
        self.observation_space = spaces.Box(0, 1, (9, 9, 10), np.uint8)

    def action_masks(self):
        return self.visible == 0

    def state(self):
        return ENCODE[self.visible.reshape(9, 9)]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.visible = np.zeros(81, dtype=np.uint8)
        self.hidden = None
        self.steps = self.count = 0
        self.done = False
        self.fixed = (options or {}).get("layout")
        return self.state(), {"action_mask": self.action_masks()}

    def step(self, action):
        if self.done or not self.action_space.contains(action):
            raise ValueError("Episode ended or action outside board")
        action = int(action)
        if self.hidden is None:
            mines = self.fixed if self.fixed is not None else layout(self.np_random, action)
            if len(set(mines)) != 10 or any(i not in range(81) for i in mines) or action in mines:
                raise ValueError("Layout must contain ten distinct mines and a safe opening")
            self.hidden = set(mines)
        self.steps += 1
        before = self.count
        hit = action in self.hidden
        repeat = bool(self.visible[action])
        if not hit and not repeat:
            queue = [action]
            while queue:
                i = queue.pop()
                if self.visible[i]:
                    continue
                clue = sum(j in self.hidden for j in NEIGHBORS[i])
                self.visible[i] = 1 + clue
                self.count += 1
                if clue == 0:
                    queue.extend(NEIGHBORS[i])
        won = self.count == 71
        terminal = hit or won
        timeout = self.steps >= self.cap and not terminal
        self.done = terminal or timeout
        reward = float(won) - float(hit) + self.bonus*(self.count-before) - 0.05*repeat
        return self.state(), reward, terminal, timeout, {
            "action_mask": self.action_masks(), "won": won, "safe": self.count,
            "new_safe": self.count-before, "timeout": timeout}
