"""Replay frozen DQNs on validation boards and score both on each visited position."""
import csv
from pathlib import Path

import numpy as np
import torch

from comparison import Game, checkpoint, q_values
from evaluate import read_boards, write_csv
from round_two import original


def replay(boards, seed, driver, models):
    games = [Game(b) for b in boards]
    records = [dict(seed=seed, board=g.seed, driver=driver, opportunities=0,
                    original_safe=0, stronger_safe=0, fatal_miss=0) for g in games]
    while True:
        active = [i for i, g in enumerate(games) if not g.done]
        if not active:
            break
        for offset in range(0, len(active), 64):
            indices = active[offset:offset+64]
            states = [games[i].obs for i in indices]
            masks = np.stack([games[i].mask for i in indices])
            moves = {}
            for name, net in models.items():
                values = q_values(net, states, symmetry=name == "stronger")
                moves[name] = np.where(masks, values, -np.inf).argmax(axis=1)
            for j, i in enumerate(indices):
                game, row = games[i], records[i]
                safe, _ = game.rules.candidates(game.obs, game.mask)
                row["opportunities"] += bool(safe)
                for name in models:
                    row[name+"_safe"] += moves[name][j] in safe
                game.move(moves[driver][j])
                row["fatal_miss"] += bool(safe and game.done and not game.info["won"]
                                          and not game.info["timeout"])
    for g, row in zip(games, records):
        row.update(win=int(g.info["won"]), timeout=int(g.info["timeout"]))
    return records


def main():
    torch.set_num_threads(1)
    boards = read_boards("round2/validation.json")
    with open("round2/diagnostic.csv") as f:
        baseline = {(int(r["seed"]), int(r["board"])): r for r in csv.DictReader(f)
                    if r["kind"] == "sparse"}
    with open("round2/validation-curves.csv") as f:
        expected = {int(r["seed"]): int(r["wins"]) for r in csv.DictReader(f)
                    if r["kind"] == "augmented" and r["step"] == "65536" and r["sym"] == "1"}
    rows = []
    for seed in (1, 2, 3):
        models = {"original": original("sparse", seed), "stronger": checkpoint("augmented", seed, 65536)}
        for driver in models:
            batch = replay(boards, seed, driver, models)
            if driver == "original":
                for row in batch:
                    old = baseline[seed, row["board"]]
                    for new, key in [("win","win"),("opportunities","opportunities"),
                                     ("original_safe","chosen"),("fatal_miss","fatal_miss")]:
                        assert row[new] == int(old[key]), (row, key)
            else:
                assert sum(row["win"] for row in batch) == expected[seed]
            rows.extend(batch)
    out = Path("safe_move_results")
    out.mkdir(exist_ok=True)
    write_csv(out/"boards.csv", rows)
    sums = []
    for driver in models:
        for seed in (1,2,3,"all"):
            subset = [r for r in rows if r["driver"] == driver and seed in (r["seed"],"all")]
            totals = {k: sum(r[k] for r in subset) for k in ("opportunities","original_safe",
                       "stronger_safe","win","fatal_miss","timeout")}
            sums.append(dict(driver=driver,seed=seed,games=len(subset),**totals))
    write_csv(out/"summary.csv", sums)
    for r in sums:
        print(r)


if __name__ == "__main__":
    main()
