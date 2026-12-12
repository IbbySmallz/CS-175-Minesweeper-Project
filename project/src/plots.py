import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def render(folder):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    groups = {}
    for path in sorted(folder.glob("*.curve.csv")):
        rows = read(path)
        key = path.name.split(".seed")[0]
        groups.setdefault(key, []).append(rows)
    for key, runs in groups.items():
        steps = [int(r["step"]) for r in runs[0]]
        for ax, field in zip(axes, ["win", "safe_fraction"]):
            values = np.array([[float(r[field]) for r in rows] for rows in runs])
            ax.plot(steps, values.mean(0), marker=".", label=key)
            ax.fill_between(steps, values.min(0), values.max(0), alpha=.15)
    for ax, title in zip(axes, ["Validation win rate","Validation safe-cell fraction"]):
        ax.set(xlabel="Training decisions", ylabel=title, ylim=(-.02,1.02))
        ax.legend()
    fig.savefig(folder/"learning.png", dpi=150)
    plt.close(fig)
    groups = {}
    for path in sorted(folder.glob("*.boards.csv")):
        key = path.name.removesuffix(".boards.csv").split(".seed")[0]
        groups.setdefault(key, []).append(read(path))
    fig, axes = plt.subplots(1, 2, figsize=(10,4), constrained_layout=True)
    for ax, field in zip(axes, ["win","safe_fraction"]):
        for index, (key, runs) in enumerate(groups.items()):
            means = [np.mean([float(r[field]) for r in rows]) for rows in runs]
            ax.bar(index, np.mean(means), color="steelblue")
            ax.scatter(np.full(len(means),index),means,color="black",s=12)
        ax.set_xticks(range(len(groups)),groups,rotation=30,ha="right")
        ax.set(ylabel="Held-out "+field.replace("_"," "),ylim=(0,1))
    fig.savefig(folder/"heldout.png", dpi=150)
    plt.close(fig)
