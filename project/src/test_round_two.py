import itertools
import unittest
from pathlib import Path
import numpy as np
import torch

from boards import partition
from comparison import play, q_values
from dqn import QNet, transform_replay
from environment import NEIGHBORS
from evaluate import read_boards, evaluate
from risk import lowest_risk, BudgetExceeded


class RoundTwoTests(unittest.TestCase):
    def test_oracle_agrees_with_brute_force(self):
        # An artificial endgame with isolated/off-frontier unknowns, two flags
        # and enough remaining cells to have several compatible mine layouts.
        mines = {0, 2, 4, 18, 20, 22, 55, 57, 77, 79}
        covered = mines | {1, 3, 19, 21, 54, 56, 58, 76, 78, 80}
        flags = {0, 2}
        obs = np.eye(10, dtype=np.uint8)[
            np.array(
                [
                    0 if v in covered else 1 + len(set(NEIGHBORS[v]) & mines)
                    for v in range(81)
                ]
            )
        ].reshape(9, 9, 10)
        unknown = covered - flags
        counts = dict.fromkeys(unknown, 0)
        # Use only the displayed clues to establish compatibility.
        clues = obs.reshape(81, 10).argmax(1) - 1
        constraints = [
            (
                set(NEIGHBORS[v]) & unknown,
                int(clues[v]) - len(set(NEIGHBORS[v]) & flags),
            )
            for v in np.flatnonzero(clues >= 0)
        ]
        for assignment in itertools.combinations(unknown, 10 - len(flags)):
            occupied = set(assignment)
            if all(len(group & occupied) == n for group, n in constraints):
                for v in occupied:
                    counts[v] += 1
        self.assertGreater(sum(counts.values()), 0)
        self.assertEqual(
            lowest_risk(obs, unknown, flags),
            {v for v, n in counts.items() if n == min(counts.values())},
        )
        with self.assertRaises(BudgetExceeded):
            lowest_risk(obs, unknown, flags, limit=1)

    def test_total_count_applies_to_unconstrained_cells(self):
        obs = np.eye(10, dtype=np.uint8)[np.zeros((9, 9), dtype=int)]
        obs[0, 0] = np.eye(10, dtype=np.uint8)[2]  # one mine among 1,9,10
        cells = set(range(1, 81))
        self.assertEqual(lowest_risk(obs, cells, set()), cells - {1, 9, 10})

    def test_replay_transforms_action_and_transition_together(self):
        state = np.zeros((2, 9, 9, 10), dtype=np.uint8)
        actions = np.array([1, 65])
        state.reshape(2, 81, 10)[np.arange(2), actions, 0] = 1
        nxt = state.copy()
        nxt.reshape(2, 81, 10)[np.arange(2), actions, 1] = 1
        for k in range(4):
            for flip in (True, False):
                x, a, y = transform_replay(state, actions, nxt, k, flip)
                np.testing.assert_equal(x.reshape(2, 81, 10)[np.arange(2), a, 0], 1)
                np.testing.assert_equal(y.reshape(2, 81, 10)[np.arange(2), a, 1], 1)

    def test_symmetry(self):
        torch.manual_seed(41)
        net = QNet()
        x = np.random.default_rng(11).integers(0, 2, (9, 9, 10), dtype=np.uint8)
        a = q_values(net, [x], True).reshape(9, 9)
        b = q_values(net, [np.rot90(x)], True).reshape(9, 9)
        np.testing.assert_allclose(np.rot90(a), b, atol=1e-6)

    def test_splits_and_baseline_reproduction(self):
        seen = set()
        for folder in ["results", "round2"]:
            for split in ["validation", "test"]:
                boards = read_boards(Path(folder) / (split + ".json"))
                for row in boards:
                    key = tuple(row["mines"])
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    self.assertEqual(partition(key), split)
                    self.assertNotIn(40, key)
        for policy, mode in [("random", "random"), ("deduction", "basic")]:
            boards = read_boards("round2/validation.json")[:20]
            a = play(boards, mode)
            b = evaluate(policy, boards)
            for r, s in zip(a, b):
                self.assertEqual(
                    [r[k] for k in ("win", "length", "safe_fraction")],
                    [s[k] for k in ("win", "length", "safe_fraction")],
                )
