"""Compare every tied guess on validation trajectories of the frozen risk-corner baseline."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from comparison import Game, checkpoint, q_values
from environment import NEIGHBORS
from evaluate import read_boards, write_csv
from risk import BudgetExceeded, minimum_risk_detail


def menu(game):
    safe, possible = game.rules.candidates(game.obs, game.mask)
    if safe:
        return sorted(safe), None
    probability = None
    try:
        possible, mines, total = minimum_risk_detail(game.obs, possible, game.rules.flags)
        probability = mines / total
    except BudgetExceeded:
        pass
    degree = min(len(NEIGHBORS[v]) for v in possible)
    return sorted(v for v in possible if len(NEIGHBORS[v]) == degree), probability


def outcome(game, action, stream):
    branch = deepcopy(game)
    branch.move(action)
    survived = not branch.done or branch.info["won"]
    rng = np.random.default_rng(stream)
    while not branch.done:
        options, _ = menu(branch)
        branch.move(rng.choice(options))
    assert not branch.info["timeout"]
    return int(survived), int(branch.info["won"])


def main():
    torch.set_num_threads(1)
    models = [checkpoint("augmented", seed, 65536) for seed in (1,2,3)]
    raw, positions = [], []
    baseline_wins = 0
    for board in read_boards("round2/validation.json"):
        game = Game(board)
        while not game.done:
            options, risk = menu(game)
            if risk is not None and 0 < risk < 1 and len(options) > 1:
                choices = []
                for model in models:
                    values = q_values(model,[game.obs],True)[0]
                    choices.append(options[np.argmax(values[options])])
                wins, survived = {}, {}
                for action in options:
                    trials = [outcome(game, action, [175,game.seed,game.env.steps,r])
                              for r in range(4)]
                    survived[action] = trials[0][0]
                    wins[action] = np.mean([w for _,w in trials])
                    raw.append(dict(board=game.seed,clicks_before=game.env.steps,risk=risk,
                                    action=action,survived=survived[action],
                                    wins_in_four=sum(w for _,w in trials)))
                positions.append(dict(board=game.seed,clicks_before=game.env.steps,
                                      candidates=len(options),uniform_win=np.mean(list(wins.values())),
                                      uniform_survive=np.mean(list(survived.values())),
                                      **{f"pick{s}":a for s,a in enumerate(choices,1)},
                                      **{f"win{s}":wins[a] for s,a in enumerate(choices,1)},
                                      **{f"survive{s}":survived[a] for s,a in enumerate(choices,1)}))
            game.move(game.rules.rng.choice(options))
        baseline_wins += game.info["won"]
    assert baseline_wins == 217
    out = Path("tied_guess_results")
    out.mkdir(exist_ok=True)
    write_csv(out/"alternatives.csv",raw)
    write_csv(out/"positions.csv",positions)
    groups = defaultdict(list)
    for p in positions:
        groups[p["board"]].append(p)
    print(len(groups),"boards;",len(positions),"positions;",len(raw)*4,"branch rollouts")
    for field in ("win","survive"):
        uniform=np.mean([p["uniform_"+field] for p in positions])
        scores=[np.mean([p[field+str(s)] for p in positions]) for s in (1,2,3)]
        # Cluster bootstrap: sample whole boards, retain all seeds and positions together.
        totals=np.array([[sum(np.mean([p[field+str(s)] for s in (1,2,3)])-p["uniform_"+field]
                              for p in group),len(group)] for group in groups.values()])
        ids=np.random.default_rng(175).integers(len(groups),size=(10000,len(groups)))
        boot=totals[ids].sum(1)
        print(field,"uniform",uniform,"DQN by seed",scores,"gap",np.mean(scores)-uniform,
              "95% CI",np.quantile(boot[:,0]/boot[:,1],[.025,.975]))


if __name__ == "__main__":
    main()
