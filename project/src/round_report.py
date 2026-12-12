"""Generate comparisons, plots and Markdown from the recorded local measurements."""

from collections import defaultdict
import csv
import json
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate import write_csv
from round_two import OUT


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def render():
    selection = json.loads((OUT / "selection.json").read_text())
    by = defaultdict(list)
    for row in read(OUT / "heldout-summary.csv"):
        by[row["policy"]].append(row)
    best = selection["pure_rl"]
    base = {
        "random": "random",
        "deduction": "random",
        "original-ppo": "random",
        "spatial-ppo": "original-ppo",
        "original-sparse": "random",
        "original-shaped": "random",
        "budget-sparse": "original-sparse",
        "budget-shaped": "original-shaped",
        "long-sparse": "original-sparse",
        "long-shaped": "original-shaped",
        "symmetry-" + selection["best"]: "long-" + selection["best"],
        "risk-corner": "risk-random",
        "long-augmented": "long-sparse",
        "basic-dqn": "deduction",
        "risk-random": "deduction",
        "risk-space": "risk-random",
        "risk-space-dqn": "risk-space",
        "risk-corner-dqn": "risk-corner",
        "risk-dqn": "risk-random",
    }

    def rates(name):
        return [100 * int(r["wins"]) / int(r["boards"]) for r in by[name]]

    order = [
        p
        for p in [
            "random",
            "deduction",
            "original-ppo",
            "spatial-ppo",
            "original-sparse",
            "long-sparse",
            "original-shaped",
            "long-shaped",
            "budget-sparse",
            "budget-shaped",
            "long-augmented",
            "symmetry-" + selection["best"],
            "basic-dqn",
            "risk-random",
            "risk-space",
            "risk-corner",
            "risk-dqn",
            "risk-corner-dqn",
            "risk-space-dqn",
        ]
        if p in by
    ]
    lines = [
        "# Round-two benchmark",
        "",
        "All methods played the same 500 fresh center-safe boards. Win counts are per 500 in training-seed order (1, 2, 3). SD is the sample standard deviation of win rates across training seeds. Baselines have one fixed action stream per board.",
        "",
        "| Method | Wins | Mean win % | SD (pp) | Difference (pp) | Comparator |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name in order:
        a = rates(name)
        gap = st.mean(a) - st.mean(rates(base[name]))
        counts = ", ".join(r["wins"] for r in by[name])
        sd = f"{st.stdev(a):.2f}" if len(a) > 1 else "—"
        lines.append(
            f"| {name} | {counts} | {st.mean(a):.2f} | {sd} | {gap:+.2f} | {base[name]} |"
        )
    lines += [
        "",
        "The selected pure RL policy was **"
        + best
        + "**. The basic hybrid uses the same safe moves as deduction. The risk hybrid uses the same minimum-risk candidate set as risk-random. Every difference in these hybrid comparisons comes from the choice at a stall and its subsequent trajectory.",
        "",
    ]
    fixed = {
        k: ("budget-" if "budget-" + k in by else "long-") + k
        for k in ("sparse", "shaped")
    }
    diffs = np.array(rates(fixed["shaped"])) - np.array(rates(fixed["sparse"]))
    lines += [
        "At exactly 65,536 training decisions, shaped minus sparse win-rate differences (percentage points, seeds 1 through 3) were "
        + ", ".join(f"{d:+.2f}" for d in diffs)
        + f". Mean difference: {np.mean(diffs):+.2f} pp.",
        "",
    ]
    paired = []
    for name in order:
        comparator = base[name]
        if name == comparator:
            continue
        for r in by[name]:
            candidates = by[comparator]
            ref = next((x for x in candidates if x["seed"] == r["seed"]), candidates[0])

            def wins(method, seed):
                return {
                    int(x["board_seed"]): int(x["win"])
                    for x in read(OUT / "heldout" / f"{method}.{seed}.csv")
                }

            a = wins(name, r["seed"])
            b = wins(comparator, ref["seed"])
            assert a.keys() == b.keys()
            gained = sum(a[k] > b[k] for k in a)
            lost = sum(a[k] < b[k] for k in a)
            paired.append(
                dict(
                    policy=name,
                    seed=r["seed"],
                    reference=comparator,
                    gained=gained,
                    lost=lost,
                    unchanged=len(a) - gained - lost,
                    gap_pp=100 * (gained - lost) / len(a),
                )
            )
    write_csv(OUT / "paired.csv", paired)
    # Resample entire boards, keeping the three model outcomes paired.
    # The interval is conditional on these trained models.
    rule = selection["risk_tie"] if selection["risk_tie"] != "risk" else "risk-random"
    hybrid = rule + "-dqn" if rule != "risk-random" else "risk-dqn"

    def ordered_wins(name, seed):
        board_rows = read(OUT / "heldout" / f"{name}.{seed}.csv")
        return np.array(
            [
                int(r["win"])
                for r in sorted(board_rows, key=lambda r: int(r["board_seed"]))
            ]
        )

    reference = ordered_wins(rule, 0)
    differences = np.mean(
        [ordered_wins(hybrid, seed) - reference for seed in (1, 2, 3)], axis=0
    )
    rng = np.random.default_rng(175)
    samples = rng.choice(differences, size=(10000, len(reference))).mean(axis=1) * 100
    low, high = np.quantile(samples, [0.025, 0.975])
    lines += [
        f"For {hybrid} versus {rule}, the mean paired difference was {100 * differences.mean():+.2f} pp. A 95% paired board-bootstrap interval was [{low:+.2f}, {high:+.2f}] pp (10,000 resamples, fixed training seeds).",
        "",
    ]
    diag = read(OUT / "diagnostic.csv")
    lines += ["## Why add deduction?", ""]
    for k in ["sparse", "shaped"]:
        rows = [r for r in diag if r["kind"] == k]

        def total(field):
            return sum(int(r[field]) for r in rows)

        lines.append(
            f"- Original {k} DQN took a provably safe move on {total('chosen')}/{total('opportunities')} decisions where one existed. On {total('fatal_miss')}/{len(rows) - total('win')} lost episodes a provably safe alternative was available on the fatal click."
        )
    lines += [
        "",
        "## Budget and selection",
        "",
        f"Vanilla checkpoint steps selected on validation: sparse {selection['sparse']:,}, shaped {selection['shaped']:,}. Symmetry averages Q values over eight board orientations at inference. The risk tie strategy selected on validation was {selection['risk_tie']}. See validation-curves.csv and validation-rules.csv for every candidate.",
        "",
    ]
    timing = [read(p)[-1] for p in OUT.glob("training.*.csv")]
    if timing:
        seconds = sum(float(r["seconds"]) for r in timing)
        lines.append(
            f"All follow-up training runs used {seconds / 60:.1f} summed minutes; throughput ranged from {min(float(r['steps_per_second']) for r in timing):.0f} to {max(float(r['steps_per_second']) for r in timing):.0f} decisions/s. Times include checkpoint writes, exclude validation and scoring."
        )
    lines += [
        "",
        f"Final scoring recorded {sum(int(r['timeouts']) for runs in by.values() for r in runs)} timeouts and {sum(int(r['fallbacks']) for runs in by.values() for r in runs)} budget fallbacks across all policy runs. Per-run totals and wall times are in heldout-summary.csv.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    curves = read(OUT / "validation-curves.csv")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for k in ["sparse", "shaped", "augmented"]:
        selected = [r for r in curves if r["kind"] == k and r["sym"] == "0"]
        steps = sorted({int(r["step"]) for r in selected})
        y = np.array(
            [
                [
                    100 * int(r["wins"]) / int(r["boards"])
                    for r in selected
                    if int(r["step"]) == step
                ]
                for step in steps
            ]
        )
        ax.plot(steps, y.mean(1), marker="o", label=k)
        ax.fill_between(steps, y.min(1), y.max(1), alpha=0.16)
    ax.set(
        xlabel="Training decisions",
        ylabel="Validation wins (%)",
        title="Matched DQN training · 256 validation boards",
    )
    ax.legend()
    fig.savefig(OUT / "validation.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    pos = np.arange(len(order))
    ax.barh(pos, [st.mean(rates(k)) for k in order], color="steelblue")
    for i, k in enumerate(order):
        ax.scatter(rates(k), [i] * len(rates(k)), color="black", s=10)
    ax.set_yticks(pos, order)
    ax.invert_yaxis()
    ax.set(
        xlabel="Held-out wins (%)",
        xlim=(0, 100),
        title="Same 500 boards · dots show individual runs",
    )
    fig.savefig(OUT / "heldout.png", dpi=160)
    plt.close(fig)
