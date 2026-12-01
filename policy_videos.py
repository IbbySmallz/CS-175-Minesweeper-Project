import json
from pathlib import Path

import numpy as np

from comparison import q_values
from environment import NEIGHBORS
from evaluate import evaluate, load_policy, read_boards
from policies import Baseline
from risk import BudgetExceeded, lowest_risk


class DqnPolicy:
    def __init__(self, model, symmetry=False):
        self.model = model
        self.symmetry = symmetry

    def act(self, obs, mask):
        scores = q_values(self.model, [obs], self.symmetry)[0]
        return int(np.flatnonzero(mask)[np.argmax(scores[mask])])


class HybridPolicy:
    def __init__(self, mode, seed, model, symmetry=False):
        self.mode = mode.removesuffix("-dqn")
        self.rules = Baseline("deduction", seed)
        self.model = model
        self.symmetry = symmetry

    def act(self, obs, mask):
        safe, possible = self.rules.candidates(obs, mask)
        if safe:
            return int(self.rules.rng.choice(sorted(safe)))

        choices = possible
        if self.mode.startswith("risk"):
            try:
                choices = lowest_risk(obs, choices, self.rules.flags)
            except BudgetExceeded:
                pass
        if self.mode == "risk-corner":
            degree = min(len(NEIGHBORS[cell]) for cell in choices)
            choices = {
                cell for cell in choices if len(NEIGHBORS[cell]) == degree
            }
        ordered = sorted(choices)
        if self.model is None or len(ordered) == 1:
            return int(self.rules.rng.choice(ordered))
        scores = q_values(self.model, [obs], self.symmetry)[0]
        return int(ordered[np.argmax(scores[ordered])])


def generate(boards_path, output_dir, board_index):
    boards = read_boards(boards_path)
    if not 0 <= board_index < len(boards):
        raise ValueError(f"Board index {board_index} is out of range for {boards_path}")
    board = boards[board_index]
    selection = json.loads(Path("round2/selection.json").read_text())
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    policies = [
        ("Random baseline", "random"),
        ("Rule-based deduction", "deduction"),
        (
            "Original DQN (sparse)",
            DqnPolicy(load_policy("dqn", "results/dqn-sparse.seed1.pt")),
        ),
        (
            "Original DQN (shaped)",
            DqnPolicy(load_policy("dqn", "results/dqn-shaped.seed1.pt")),
        ),
        (
            "Long-trained DQN (sparse)",
            DqnPolicy(
                load_policy(
                    "dqn",
                    f"round2/checkpoints/sparse.1.{selection['sparse']}.pt",
                )
            ),
        ),
        (
            "Long-trained DQN (shaped)",
            DqnPolicy(
                load_policy(
                    "dqn",
                    f"round2/checkpoints/shaped.1.{selection['shaped']}.pt",
                )
            ),
        ),
        (
            "Long-trained DQN (augmented)",
            DqnPolicy(
                load_policy(
                    "dqn",
                    f"round2/checkpoints/augmented.1.{selection['augmented']}.pt",
                )
            ),
        ),
        (
            "Symmetry-averaged DQN",
            DqnPolicy(
                load_policy(
                    "dqn",
                    f"round2/checkpoints/{selection['best']}.1."
                    f"{selection[selection['best']]}.pt",
                ),
                symmetry=bool(selection["sym"]),
            ),
        ),
        (
            "Original PPO",
            load_policy("ppo", "results/ppo-sparse.seed1.zip"),
        ),
        (
            "Spatial PPO",
            load_policy(
                "ppo",
                f"round2/checkpoints/ppo.1.{selection['ppo']}.zip",
            ),
        ),
        (
            "Deduction + DQN",
            HybridPolicy(
                "basic-dqn",
                board["seed"],
                load_policy(
                    "dqn",
                    f"round2/checkpoints/{selection['best']}.1."
                    f"{selection[selection['best']]}.pt",
                ),
                symmetry=bool(selection["sym"]),
            ),
        ),
        ("Minimum-risk random", HybridPolicy("risk", board["seed"], None)),
        (
            "Minimum-risk corner",
            HybridPolicy(selection["risk_tie"], board["seed"], None),
        ),
        (
            "Minimum-risk + DQN",
            HybridPolicy(
                "risk-dqn",
                board["seed"],
                load_policy(
                    "dqn",
                    f"round2/checkpoints/{selection['best']}.1."
                    f"{selection[selection['best']]}.pt",
                ),
                symmetry=bool(selection["sym"]),
            ),
        ),
        (
            "Minimum-risk corner + DQN",
            HybridPolicy(
                selection["risk_tie"] + "-dqn",
                board["seed"],
                load_policy(
                    "dqn",
                    f"round2/checkpoints/{selection['best']}.1."
                    f"{selection[selection['best']]}.pt",
                ),
                symmetry=bool(selection["sym"]),
            ),
        ),
    ]

    print(f"Using board {board_index + 1} (seed {board['seed']})")
    for label, policy in policies:
        rows = evaluate(
            policy,
            [board],
            video_path=output / f"{label.lower().replace(' ', '-').replace('+', 'plus')}.gif",
            policy_label=label,
        )
        result = "win" if rows[0]["win"] else "not won"
        print(f"{label}: {result}; {rows[0]['length']} moves")
