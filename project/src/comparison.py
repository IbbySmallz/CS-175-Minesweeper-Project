"""Shared board runner; validation choices are persisted before final scoring."""

import json
import time
import numpy as np
import torch

from environment import CENTER, Mines, NEIGHBORS
from policies import Baseline
from evaluate import load_policy, read_boards, write_csv
from risk import BudgetExceeded, lowest_risk
from round_two import MODELS, OUT, TICKS


@torch.no_grad()
def q_values(net, states, symmetry):
    x = torch.from_numpy(np.stack(states))
    if not symmetry:
        return net(x).numpy()
    total = torch.zeros(len(x), 9, 9)
    for flip in (False, True):
        view = x.flip((2,)) if flip else x
        for k in range(4):
            rotated = torch.rot90(view, k, (1, 2))
            scores = net(rotated).reshape(-1, 9, 9)
            scores = torch.rot90(scores, -k, (1, 2))
            total += scores.flip((2,)) if flip else scores
    return (total / 8).reshape(-1, 81).numpy()


class Game:
    def __init__(self, board):
        self.env = Mines()
        self.seed = board["seed"]
        self.rules = Baseline("deduction", self.seed)
        self.fallbacks = 0
        self.guesses = 0
        self.env.reset(options={"layout": board["mines"]})
        self.move(CENTER)

    def move(self, action):
        self.obs, _, end, trunc, self.info = self.env.step(int(action))
        self.done = end or trunc
        self.mask = self.info["action_mask"]

    def candidates(self, mode):
        safe, possible = self.rules.candidates(self.obs, self.mask)
        if safe:
            return safe, False
        self.guesses += 1
        if mode.startswith("risk"):
            try:
                possible = lowest_risk(self.obs, possible, self.rules.flags)
            except BudgetExceeded:
                self.fallbacks += 1
        return possible, True


def play(boards, mode, model=None, sym=False):
    # Batched inference changes no board or observation. Time is recorded per run.
    games = [Game(b) for b in boards]
    active = [g for g in games if not g.done]
    while active:
        if mode == "ppo":
            for offset in range(0, len(active), 64):
                batch = active[offset : offset + 64]
                actions, _ = model.model.predict(
                    np.stack([g.obs for g in batch]),
                    action_masks=np.stack([g.mask for g in batch]),
                    deterministic=True,
                )
                for g, action in zip(batch, actions):
                    g.move(action)
            active = [g for g in active if not g.done]
            continue
        waiting = []
        menus = []
        for g in active:
            if mode in ("dqn", "random"):
                choices = set(np.flatnonzero(g.mask))
                use_model = model is not None
            else:
                choices, guess = g.candidates(mode)
                use_model = guess and model is not None
                if guess and mode == "risk-corner":
                    degree = min(len(NEIGHBORS[v]) for v in choices)
                    choices = {v for v in choices if len(NEIGHBORS[v]) == degree}
                if guess and mode == "risk-space":
                    # Tie-break only: prefer squares with more covered neighbors.
                    sizes = {v: sum(g.mask[i] for i in NEIGHBORS[v]) for v in choices}
                    maximum = max(sizes.values())
                    choices = {v for v, n in sizes.items() if n == maximum}
            menu = sorted(choices)
            if use_model and len(menu) > 1:
                waiting.append(g)
                menus.append(menu)
            else:
                g.move(g.rules.rng.choice(menu))
        for offset in range(0, len(waiting), 64):
            batch = waiting[offset : offset + 64]
            scores = q_values(model, [g.obs for g in batch], sym)
            for g, menu, q in zip(batch, menus[offset : offset + 64], scores):
                g.move(menu[np.argmax(q[menu])])
        active = [g for g in active if not g.done]
    return [
        dict(
            board_seed=g.seed,
            win=int(g.info["won"]),
            safe_fraction=g.info["safe"] / 71,
            length=g.env.steps,
            timeout=int(g.info["timeout"]),
            stalls=g.guesses,
            budget_fallbacks=g.fallbacks,
        )
        for g in games
    ]


def score(boards, mode, model=None, sym=False):
    start = time.perf_counter()
    rows = play(boards, mode, model, sym)
    return rows, dict(
        wins=sum(r["win"] for r in rows),
        boards=len(rows),
        safe_fraction=np.mean([r["safe_fraction"] for r in rows]),
        length=np.mean([r["length"] for r in rows]),
        seconds=time.perf_counter() - start,
        timeouts=sum(r["timeout"] for r in rows),
        fallbacks=sum(r["budget_fallbacks"] for r in rows),
    )


def checkpoint(kind, seed, step):
    return load_policy("dqn", MODELS / f"{kind}.{seed}.{step}.pt")


def validate():
    boards = read_boards(OUT / "validation.json")
    rows = []
    choices = {}
    for kind in ("sparse", "shaped", "augmented"):
        for step in TICKS:
            for seed in (1, 2, 3):
                net = checkpoint(kind, seed, step)
                _, metric = score(boards, "dqn", net)
                rows.append(dict(kind=kind, step=step, seed=seed, sym=0, **metric))

        def rank(step):
            these = [
                r
                for r in rows
                if r["kind"] == kind and r["step"] == step and not r["sym"]
            ]
            return (
                sum(r["wins"] for r in these),
                sum(r["safe_fraction"] for r in these),
                -step,
            )

        choices[kind] = max(TICKS, key=rank)
    # Test one fixed spatial upgrade at the validation-selected vanilla step.
    for kind in ("sparse", "shaped", "augmented"):
        step = choices[kind]
        for seed in (1, 2, 3):
            _, metric = score(boards, "dqn", checkpoint(kind, seed, step), True)
            rows.append(dict(kind=kind, step=step, seed=seed, sym=1, **metric))
    write_csv(OUT / "validation-curves.csv", rows)

    def quality(option):
        kind, sym = option
        these = [
            r
            for r in rows
            if r["kind"] == kind and r["sym"] == sym and r["step"] == choices[kind]
        ]
        return sum(r["wins"] for r in these), sum(r["safe_fraction"] for r in these)

    kind, sym = max(
        [(k, s) for k in ("sparse", "shaped", "augmented") for s in (0, 1)], key=quality
    )
    choices.update(best=kind, sym=sym)
    originals = []
    for seed in (1, 2, 3):
        original = load_policy("ppo", f"results/ppo-sparse.seed{seed}.zip")
        _, metric = score(boards, "ppo", original)
        originals.append(dict(policy="original-ppo", seed=seed, **metric))
    write_csv(OUT / "original-ppo-validation.csv", originals)
    ppo_rows = []
    for step in (8192, 16384, 32768):
        for seed in (1, 2, 3):
            policy = load_policy("ppo", MODELS / f"ppo.{seed}.{step}.zip")
            _, metrics = score(boards, "ppo", policy)
            ppo_rows.append(dict(step=step, seed=seed, **metrics))
    write_csv(OUT / "validation-ppo.csv", ppo_rows)

    def ppo_rank(step):
        subset = [r for r in ppo_rows if r["step"] == step]
        return (
            sum(r["wins"] for r in subset),
            sum(r["safe_fraction"] for r in subset),
            -step,
        )

    choices["ppo"] = max((8192, 16384, 32768), key=ppo_rank)
    choices["pure_rl"] = (
        "spatial-ppo"
        if ppo_rank(choices["ppo"])[:2] > quality((kind, sym))
        else (("symmetry-" if sym else "long-") + kind)
    )
    rules = []
    for mode in ("basic", "risk", "risk-space", "risk-corner"):
        _, metric = score(boards, mode)
        rules.append(dict(mode=mode, **metric))
    write_csv(OUT / "validation-rules.csv", rules)
    choices["risk_tie"] = max(rules[1:], key=lambda r: (r["wins"], r["safe_fraction"]))[
        "mode"
    ]
    (OUT / "selection.json").write_text(json.dumps(choices, indent=2))


def final():
    choices = json.loads((OUT / "selection.json").read_text())
    boards = read_boards(OUT / "test.json")
    dest = OUT / "heldout"
    dest.mkdir(exist_ok=True)
    summary = []

    def run(name, seed, mode, model=None, sym=False):
        rows, metric = score(boards, mode, model, sym)
        write_csv(dest / f"{name}.{seed}.csv", rows)
        summary.append(dict(policy=name, seed=seed, **metric))
        write_csv(OUT / "heldout-summary.csv", summary)

    for name, mode in [
        ("random", "random"),
        ("deduction", "basic"),
        ("risk-random", "risk"),
    ]:
        run(name, 0, mode)
    if choices["risk_tie"] != "risk":
        run(choices["risk_tie"], 0, choices["risk_tie"])
    for seed in (1, 2, 3):
        run(
            "spatial-ppo",
            seed,
            "ppo",
            load_policy("ppo", MODELS / f"ppo.{seed}.{choices['ppo']}.zip"),
        )
        run(
            "original-ppo",
            seed,
            "ppo",
            load_policy("ppo", f"results/ppo-sparse.seed{seed}.zip"),
        )
        for kind in ("sparse", "shaped", "augmented"):
            if kind != "augmented":
                run(
                    "original-" + kind,
                    seed,
                    "dqn",
                    load_policy("dqn", f"results/dqn-{kind}.seed{seed}.pt"),
                )
            run("long-" + kind, seed, "dqn", checkpoint(kind, seed, choices[kind]))
            if kind in ("sparse", "shaped") and choices[kind] != 65536:
                run("budget-" + kind, seed, "dqn", checkpoint(kind, seed, 65536))
        best = choices["best"]
        net = checkpoint(best, seed, choices[best])
        if choices["sym"]:
            run("symmetry-" + best, seed, "dqn", net, True)
        run("basic-dqn", seed, "basic", net, choices["sym"])
        run("risk-dqn", seed, "risk", net, choices["sym"])
        if choices["risk_tie"] != "risk":
            mode = choices["risk_tie"]
            run(mode + "-dqn", seed, mode, net, choices["sym"])


def report():
    from round_report import render

    render()
