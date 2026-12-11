"""Compare inference budgets on the frozen validation split; run from repo root."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from comparison import Game, checkpoint
from evaluate import read_boards, write_csv


@torch.no_grad()
def play(boards, model, views):
    games = [Game(b) for b in boards]
    start = perf_counter()
    while active := [g for g in games if not g.done]:
        for offset in range(0, len(active), 64):
            batch = active[offset:offset + 64]
            x = torch.from_numpy(np.stack([g.obs for g in batch]))
            total = torch.zeros(len(batch), 9, 9)
            for i in range(views):
                base = x.flip((2,)) if i >= 4 else x
                rotated = torch.rot90(base, i % 4, (1, 2))
                q = model(rotated).reshape(-1, 9, 9)
                aligned = torch.rot90(q, -(i % 4), (1, 2))
                total += aligned.flip((2,)) if i >= 4 else aligned
            mask = np.stack([g.mask for g in batch])
            moves = np.where(mask, total.flatten(1).numpy(), -np.inf).argmax(1)
            for g, move in zip(batch, moves):
                g.move(move)
    return games, perf_counter() - start


def main():
    torch.set_num_threads(1)
    boards = read_boards("round2/validation.json")
    with open("round2/validation-curves.csv") as f:
        expected = {(int(r["seed"]), int(r["sym"])): int(r["wins"])
                    for r in csv.DictReader(f) if r["kind"] == "augmented" and r["step"] == "65536"}
    rows, summary = [], []
    for seed in (1, 2, 3):
        model = checkpoint("augmented", seed, 65536)
        for views in (1, 4, 8):
            games, seconds = play(boards, model, views)
            win = np.array([bool(g.info["won"]) for g in games])
            if views == 1:
                baseline = win
            if views != 4:
                assert win.sum() == expected[seed, int(views == 8)]
            summary.append(dict(seed=seed, views=views, wins=win.sum(), gained=(win & ~baseline).sum(),
                                lost=(baseline & ~win).sum(), seconds=seconds))
            rows.extend(dict(seed=seed, views=views, board=g.seed, win=int(w),
                             timeout=int(g.info["timeout"]), steps=g.env.steps) for g, w in zip(games, win))
    out = Path("orientation_results")
    out.mkdir(exist_ok=True)
    write_csv(out / "boards.csv", rows)
    write_csv(out / "summary.csv", summary)


if __name__ == "__main__":
    main()
