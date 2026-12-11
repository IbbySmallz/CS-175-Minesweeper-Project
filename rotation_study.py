"""Measure raw DQN symmetry on the fixed safe-move validation trajectories."""
import csv
from pathlib import Path

import numpy as np
import torch

from comparison import Game, checkpoint, q_values
from evaluate import read_boards, write_csv
from round_two import original


@torch.no_grad()
def aligned_views(net, states):
    x = torch.from_numpy(np.stack(states))
    views = []
    for flip in (False, True):
        base = x.flip((2,)) if flip else x
        for k in range(4):
            q = net(torch.rot90(base, k, (1, 2))).reshape(-1, 9, 9)
            q = torch.rot90(q, -k, (1, 2))
            views.append((q.flip((2,)) if flip else q).reshape(-1, 81).numpy())
    return np.stack(views)


def replay(boards, seed, driver, nets, expected):
    games = [Game(b) for b in boards]
    policy = original("sparse", seed) if driver == "original" else nets["augmented"]
    totals = {kind: np.zeros((len(games), 3)) for kind in nets}
    while active := [i for i, g in enumerate(games) if not g.done]:
        for offset in range(0, len(active), 64):
            ids = active[offset:offset+64]
            states = [games[i].obs for i in ids]
            mask = np.stack([games[i].mask for i in ids])
            for kind, net in nets.items():
                views = aligned_views(net, states)
                if not totals[kind].any():
                    np.testing.assert_allclose(views.mean(0), q_values(net, states, True),
                                               atol=1e-6)
                masked = np.where(mask, views, -np.inf)
                best = masked >= masked.max(axis=2, keepdims=True) - 1e-6
                agree = (best[0] & best[1:]).any(axis=2)
                error = (abs(views[1:] - views[0]) * mask).sum(axis=2) / mask.sum(axis=1)
                totals[kind][ids] += np.column_stack((np.ones(len(ids)), agree.mean(0), error.mean(0)))
            moves = np.where(mask, q_values(policy, states, driver == "stronger"), -np.inf).argmax(1)
            for i, move in zip(ids, moves):
                games[i].move(move)
    rows = []
    for i, game in enumerate(games):
        assert int(game.info["won"]) == expected[seed, driver, game.seed]
        for kind, values in totals.items():
            n, agree, error = values[i]
            rows.append(dict(seed=seed, driver=driver, board=game.seed, model=kind,
                             positions=int(n), agreement_sum=agree, abs_error_sum=error))
    return rows


def main():
    torch.set_num_threads(1)
    boards = read_boards("round2/validation.json")
    with open("safe_move_results/boards.csv") as f:
        expected = {(int(r["seed"]), r["driver"], int(r["board"])): int(r["win"])
                    for r in csv.DictReader(f)}
    rows = []
    summary = []
    for seed in (1, 2, 3):
        nets = {k: checkpoint(k, seed, 65536) for k in ("sparse", "augmented")}
        for driver in ("original", "stronger"):
            batch = replay(boards, seed, driver, nets, expected)
            rows.extend(batch)
            for kind in nets:
                subset = [r for r in batch if r["model"] == kind]
                n = sum(r["positions"] for r in subset)
                summary.append(dict(seed=seed, driver=driver, model=kind, positions=n,
                                    agreement=sum(r["agreement_sum"] for r in subset)/n,
                                    mean_abs_error=sum(r["abs_error_sum"] for r in subset)/n))
    out = Path("rotation_results")
    out.mkdir(exist_ok=True)
    write_csv(out/"boards.csv", rows)
    write_csv(out/"summary.csv", summary)


if __name__ == "__main__":
    main()
