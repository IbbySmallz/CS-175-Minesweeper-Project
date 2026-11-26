"""Round-two benchmark. Run each stage from the repository root."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch

from boards import TrainingEnv, draw
from dqn import train
from environment import CENTER, Mines
from evaluate import load_policy, read_boards, write_csv
from policies import Baseline

OUT = Path("round2")
MODELS = OUT / "checkpoints"
TICKS = (8192, 16384, 32768, 65536)


def setup():
    MODELS.mkdir(parents=True, exist_ok=True)
    used = {
        tuple(b["mines"])
        for split in ["test", "validation"]
        for b in read_boards(f"results/{split}.json")
    }
    for split, start, count in [("validation", 3000000, 256), ("test", 4000000, 500)]:
        rows = []
        seed = start
        while len(rows) < count:
            mines = draw(np.random.default_rng(seed), split)
            if tuple(mines) not in used:
                rows.append(dict(seed=seed, mines=mines))
                used.add(tuple(mines))
            seed += 1
        (OUT / f"{split}.json").write_text(json.dumps(rows))


def original(kind, seed):
    return load_policy("dqn", f"results/dqn-{kind}.seed{seed}.pt")


def diagnose():
    rows = []
    for kind in ["sparse", "shaped"]:
        for seed in (1, 2, 3):
            model = original(kind, seed)
            for board in read_boards(OUT / "validation.json"):
                rules = Baseline("deduction", board["seed"])
                env = Mines()
                env.reset(options={"layout": board["mines"]})
                obs, _, end, trunc, info = env.step(CENTER)
                opportunities = chosen = fatal_miss = 0
                while not (end or trunc):
                    safe, _ = rules.candidates(obs, info["action_mask"])
                    action = model.act(obs, info["action_mask"])
                    opportunities += bool(safe)
                    chosen += action in safe
                    obs, _, end, trunc, info = env.step(action)
                    fatal_miss = int(end and not info["won"] and bool(safe))
                rows.append(
                    dict(
                        kind=kind,
                        seed=seed,
                        board=board["seed"],
                        win=int(info["won"]),
                        opportunities=opportunities,
                        chosen=chosen,
                        fatal_miss=fatal_miss,
                    )
                )
    write_csv(OUT / "diagnostic.csv", rows)


def fit(kind, seed):
    name = f"{kind}.{seed}"
    rows = []
    start = time.perf_counter()

    def checkpoint(step, net, losses, timeouts):
        if step not in TICKS:
            return False
        torch.save(net.state_dict(), MODELS / f"{name}.{step}.pt")
        seconds = time.perf_counter() - start
        rows.append(
            dict(
                step=step,
                seed=seed,
                kind=kind,
                loss=np.mean(losses),
                timeouts=timeouts,
                seconds=seconds,
                steps_per_second=step / seconds,
            )
        )
        write_csv(OUT / f"training.{name}.csv", rows)
        return True

    train(
        TrainingEnv(bonus=0.01 if kind == "shaped" else 0.0),
        65536,
        seed,
        checkpoint,
        ramp=6144,
        augment=kind == "augmented",
    )


def add_arguments(p):
    p.add_argument(
        "stage", choices=["setup", "diagnose", "fit", "validate", "final", "report"]
    )
    p.add_argument(
        "--kind", choices=["sparse", "shaped", "augmented", "ppo"], default="sparse"
    )
    p.add_argument("--seed", type=int, choices=[1, 2, 3], default=1)


def run(args):
    torch.set_num_threads(1)
    if args.stage == "setup":
        setup()
    elif args.stage == "diagnose":
        diagnose()
    elif args.stage == "fit":
        if args.kind == "ppo":
            from spatial_ppo import fit as fit_ppo

            fit_ppo(args.seed)
        else:
            fit(args.kind, args.seed)
    else:
        from comparison import validate, final, report

        {"validate": validate, "final": final, "report": report}[args.stage]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    run(parser.parse_args())
