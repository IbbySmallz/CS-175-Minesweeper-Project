import csv
import json
import time
from pathlib import Path
import numpy as np

from environment import CENTER, Mines
from policies import Baseline


def write_csv(path, rows):
    with Path(path).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class PPOPolicy:
    def __init__(self, model):
        self.model = model

    def act(self, obs, mask):
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
        return int(action)


def load_policy(name, checkpoint):
    if name == "dqn":
        import torch
        from dqn import QNet
        model = QNet()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return model.eval()
    if name == "ppo":
        from sb3_contrib import MaskablePPO
        return PPOPolicy(MaskablePPO.load(checkpoint, device="cpu"))
    return name


def show(obs):
    symbols = np.array(list("#012345678"))
    print("\n".join(" ".join(row) for row in symbols[obs.argmax(-1)]))


def evaluate(policy, boards, playback=False, video_path=None, policy_label="Minesweeper"):
    rows = []
    env = Mines()
    for board in boards:
        start = time.perf_counter()
        seed = board["seed"]
        agent = Baseline(policy, seed) if isinstance(policy, str) else policy
        env.reset(seed=seed, options={"layout": board["mines"]})
        action = CENTER
        states = []
        actions = []
        while True:
            obs, _, end, timeout, info = env.step(action)
            if video_path is not None:
                states.append(env.visible.copy())
                actions.append(action)
            if playback:
                print(f"Move {env.steps}: row {action//9+1}, col {action%9+1}")
                show(obs)
            if end or timeout:
                break
            action = agent.act(obs, info["action_mask"])
        if video_path is not None:
            from video import save_gif
            save_gif(video_path, states, actions, env.hidden, info["won"], timeout,
                     policy_label)
        rows.append(dict(board_seed=seed, win=int(info["won"]), safe_fraction=info["safe"]/71,
                         length=env.steps, decisions=env.steps-1, timeout=int(timeout),
                         seconds=time.perf_counter()-start))
    return rows


def summary(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("win","safe_fraction","length","timeout")}


def read_boards(path):
    return json.loads(Path(path).read_text())
