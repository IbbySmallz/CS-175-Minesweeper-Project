"""Run the frozen comparison. Use a fresh output directory for a new experiment."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from boards import generate
from evaluate import evaluate, read_boards, load_policy, write_csv, summary
from experiment import train
from plots import render


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[1,2,3])
    p.add_argument("--steps", type=int, default=8192)
    p.add_argument("--boards", type=int, default=500)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not 1 <= len(args.seeds) <= 3:
        p.error("Choose 1 to 3 distinct training seeds")
    if args.steps < 64 or args.steps % 64 or not 1 <= args.boards <= 1000:
        p.error("Use a positive multiple of 64 steps and 1 to 1000 boards")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error("Output directory must be empty")
    torch.set_num_threads(1)
    for split, count in [("validation",32),("test",args.boards)]:
        generate(out/f"{split}.json",split,count)
    boards = read_boards(out/"test.json")
    scores = []

    def score(name, policy):
        rows = evaluate(policy, boards)
        write_csv(out/f"{name}.boards.csv",rows)
        scores.append(dict(run=name,boards=len(rows),**summary(rows)))
        write_csv(out/"summary.csv",scores)
        print(scores[-1], flush=True)

    for baseline in ["random","deduction"]:
        score(baseline, baseline)
    for seed in args.seeds:
        for name, agent, bonus, ext in [("dqn-sparse","dqn",0.,"pt"),
                                        ("dqn-shaped","dqn",.01,"pt"),
                                        ("ppo-sparse","ppo",0.,"zip")]:
            run = f"{name}.seed{seed}"
            prefix = out/run
            train(SimpleNamespace(agent=agent,out=prefix,seed=seed,steps=args.steps,
                                  interval=max(64,args.steps//256*64),bonus=bonus,
                                  validation=out/"validation.json"))
            score(run, load_policy(agent,str(prefix)+"."+ext))
    render(out)


if __name__ == "__main__":
    main()
