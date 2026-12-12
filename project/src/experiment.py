"""Single CLI for dataset generation, training, evaluation, playback and plotting."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from boards import TrainingEnv, generate, partition
from evaluate import PPOPolicy, evaluate, load_policy, read_boards, summary, write_csv


def train(args):
    from dqn import train as train_dqn
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    if args.steps < 1 or (args.agent == "ppo" and args.steps % 64):
        raise ValueError("Positive budget required; PPO budgets must be multiples of 64")
    boards = read_boards(args.validation)
    if any(partition(b["mines"]) != "validation" for b in boards):
        raise ValueError("Training requires validation boards")
    env = TrainingEnv(bonus=args.bonus)
    prefix = Path(args.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    curve = []
    elapsed_eval = 0.
    start = time.perf_counter()

    def record(step, policy, losses, timeouts):
        nonlocal elapsed_eval
        if step % args.interval and step != args.steps:
            return False
        before = time.perf_counter()
        metrics = summary(evaluate(policy, boards))
        seconds = before-start-elapsed_eval
        curve.append(dict(step=step, seed=args.seed, bonus=args.bonus, agent=args.agent,
                          train_seconds=seconds, steps_per_second=step/seconds,
                          loss=float(np.mean(losses)) if losses else "", train_timeouts=timeouts,
                          **metrics))
        elapsed_eval += time.perf_counter()-before
        return True

    if args.agent == "dqn":
        net = train_dqn(env, args.steps, args.seed, record)
        torch.save(net.state_dict(), str(prefix)+".pt")
    else:
        class Monitor(BaseCallback):
            timeouts = 0

            def _on_step(self):
                self.timeouts += sum(i.get("TimeLimit.truncated", False) for i in self.locals["infos"])
                return True

            def log_update(self):
                loss = self.model.logger.name_to_value.get("train/loss")
                record(self.num_timesteps, PPOPolicy(self.model),
                       [] if loss is None else [loss], self.timeouts)

            def _on_rollout_start(self):
                if self.num_timesteps:
                    self.log_update()

            def _on_training_end(self):
                self.log_update()

        model = MaskablePPO("MlpPolicy", env, seed=args.seed, device="cpu", n_steps=64,
                            batch_size=32, n_epochs=4, policy_kwargs=dict(net_arch=[64,64]))
        model.learn(args.steps, callback=Monitor())
        model.save(str(prefix)+".zip")
    write_csv(str(prefix)+".curve.csv", curve)
    print(json.dumps(curve[-1]))


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    import round_two
    round_two.add_arguments(sub.add_parser("round-two", help="reproduce the follow-up benchmark"))
    b = sub.add_parser("boards")
    b.add_argument("split", choices=["validation","test"])
    b.add_argument("n", type=int, choices=range(1,1001), metavar="1..1000")
    b.add_argument("out")
    t = sub.add_parser("train")
    t.add_argument("agent", choices=["dqn","ppo"])
    t.add_argument("out")
    t.add_argument("--steps", type=int, default=8192)
    t.add_argument("--interval", type=int, default=2048)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--bonus", type=float, default=0.)
    t.add_argument("--validation", default="validation.json")
    for name in ["eval","demo"]:
        e = sub.add_parser(name)
        e.add_argument("agent", choices=["random","deduction","dqn","ppo"])
        e.add_argument("boards")
        e.add_argument("--checkpoint")
        if name == "eval":
            e.add_argument("out")
        else:
            e.add_argument("--video", help="save the demo as an animated GIF")
    g = sub.add_parser("plot")
    g.add_argument("folder")
    v = sub.add_parser("videos", help="save labeled GIFs for the benchmark policies")
    v.add_argument("boards", nargs="?", default="round2/test.json")
    v.add_argument("--out-dir", default="policy-videos")
    v.add_argument("--board-index", type=int, default=192)
    args = p.parse_args()
    if args.command == "round-two":
        round_two.run(args)
    elif args.command == "boards":
        generate(args.out, args.split, args.n)
    elif args.command == "train":
        train(args)
    elif args.command == "plot":
        from plots import render
        render(Path(args.folder))
    elif args.command == "videos":
        from policy_videos import generate
        generate(args.boards, args.out_dir, args.board_index)
    else:
        policy = load_policy(args.agent, args.checkpoint)
        boards = read_boards(args.boards)
        rows = evaluate(policy, boards[:1] if args.command=="demo" else boards,
                        playback=args.command=="demo",
                        video_path=args.video if args.command=="demo" else None)
        if args.command=="eval":
            write_csv(args.out, rows)
        print(json.dumps(summary(rows)))


if __name__ == "__main__":
    main()
