"""Exact uniform-board mine probabilities from visible constraints.

Enumerate independent frontier components. Combine their mine-count histograms
with binomial counts for unobserved cells. Abort the whole calculation on a
deterministic search budget; no partial counts are interpreted as probabilities.
"""

from collections import Counter, defaultdict
from math import comb
import numpy as np
from environment import NEIGHBORS


class BudgetExceeded(Exception):
    pass


def convolve(a, b):
    counts = Counter()
    for i, x in a.items():
        for j, y in b.items():
            if i + j <= 10:
                counts[i + j] += x * y
    return counts


def assignments(cells, equations, remaining, budget):
    # Visit the most constrained cells first. Prune each incident clue as soon
    # as its remaining mine count falls outside the remaining variable count.
    incidence = {v: [] for v in cells}
    need, left = [], []
    for idx, (group, count) in enumerate(equations):
        need.append(count)
        left.append(len(group))
        for v in group:
            incidence[v].append(idx)
    order = sorted(cells, key=lambda v: (-len(incidence[v]), v))
    counts = Counter()
    occupied = {v: Counter() for v in cells}
    selected = []

    def visit(depth):
        budget[0] -= 1
        if budget[0] < 0:
            raise BudgetExceeded
        if depth == len(order):
            k = len(selected)
            counts[k] += 1
            for v in selected:
                occupied[v][k] += 1
            return
        v = order[depth]
        for bit in (0, 1):
            if bit and len(selected) >= remaining:
                continue
            legal = True
            for i in incidence[v]:
                left[i] -= 1
                need[i] -= bit
                legal &= 0 <= need[i] <= left[i]
            if legal:
                if bit:
                    selected.append(v)
                visit(depth + 1)
                if bit:
                    selected.pop()
            for i in incidence[v]:
                left[i] += 1
                need[i] += bit

    visit(0)
    return counts, occupied


def lowest_risk(obs, candidates, flags, limit=20000):
    return minimum_risk_detail(obs, candidates, flags, limit)[0]


def minimum_risk_detail(obs, candidates, flags, limit=20000):
    """Return the tied cells, mine-placement count and total placement count."""
    clues = obs.reshape(81, 10).argmax(1) - 1
    remaining = 10 - len(flags)
    equations = {}
    links = defaultdict(set)
    for v in np.flatnonzero(clues >= 0):
        near = set(NEIGHBORS[v])
        group = frozenset(near & candidates)
        if group:
            equations[group] = int(clues[v]) - len(near & flags)
            for cell in group:
                links[cell].update(group)
    free = candidates - set(links)
    frontier = set(links)
    components = []
    budget = [limit]
    while frontier:
        group = set()
        pending = [min(frontier)]
        while pending:
            v = pending.pop()
            if v in group:
                continue
            group.add(v)
            pending.extend(links[v] - group)
        frontier -= group
        local = [(eq, n) for eq, n in equations.items() if eq.issubset(group)]
        components.append(assignments(group, local, remaining, budget))
    other_free = {k: comb(len(free), k) for k in range(min(len(free), remaining) + 1)}
    prefix = [Counter({0: 1})]
    for counts, _ in components:
        prefix.append(convolve(prefix[-1], counts))
    weights = {}
    if free:
        free_mine = sum(
            count * comb(len(free) - 1, remaining - k - 1)
            for k, count in prefix[-1].items()
            if 0 <= remaining - k - 1 < len(free)
        )
        weights.update(dict.fromkeys(free, free_mine))
    suffix = other_free
    for i in reversed(range(len(components))):
        counts, occupied = components[i]
        outside = convolve(prefix[i], suffix)
        for v, hist in occupied.items():
            weights[v] = sum(n * outside.get(remaining - k, 0) for k, n in hist.items())
        suffix = convolve(suffix, counts)
    if not suffix.get(remaining, 0):
        raise ValueError("Inconsistent visible constraints")
    minimum = min(weights.values())
    return {v for v, w in weights.items() if w == minimum}, minimum, suffix[remaining]
