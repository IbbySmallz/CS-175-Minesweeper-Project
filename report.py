"""Summarize the frozen runs by training seed. All percentages are board means."""
import csv
from pathlib import Path
import statistics
import sys


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def describe(values, scale=1):
    values = [scale*v for v in values]
    mean = statistics.mean(values)
    return f"{mean:.2f} ± {statistics.stdev(values):.2f}" if len(values)>1 else f"{mean:.2f}"


def report(folder):
    scores = rows(folder/"summary.csv")
    groups = {}
    for row in scores:
        groups.setdefault(row["run"].split(".seed")[0], []).append(row)
    print("# Held-out results\n")
    print("Means across the same boards, then across training seeds. ± is one sample standard deviation across seeds. Baselines use one reproducible decision stream per board.\n")
    print("| Policy | Win (%) | Safe uncovered (%) | Clicks | Training decisions/s |")
    print("|---|---:|---:|---:|---:|")
    for name, runs in groups.items():
        means = [describe([float(r[k]) for r in runs], scale)
                 for k,scale in [("win",100),("safe_fraction",100),("length",1)]]
        speed = [float(rows(folder/(r["run"]+".curve.csv"))[-1]["steps_per_second"])
                 for r in runs if ".seed" in r["run"]]
        print("|", " | ".join([name,*means,describe(speed) if speed else "—"]), "|")
    print("\n## Paired DQN reward comparison\n")
    for run in groups.get("dqn-sparse",[]):
        tag = run["run"]
        sparse = rows(folder/(tag+".boards.csv"))
        shaped = rows(folder/(tag.replace("sparse","shaped")+".boards.csv"))
        assert [x["board_seed"] for x in sparse] == [x["board_seed"] for x in shaped]
        diff = [statistics.mean((float(b[k])-float(a[k]))*100
                for a,b in zip(sparse,shaped)) for k in ["win","safe_fraction"]]
        print(f"- {tag.split('.')[-1]}: shaped minus sparse was {diff[0]:+.2f} percentage points for wins and {diff[1]:+.2f} points for safe cells.")
    print("\nThe same held-out boards recur across training seeds. Treating all episodes as independent boards would understate uncertainty.")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
