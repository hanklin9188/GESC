"""Offline local interventions on disjoint four-layer groups."""

from statistics import mean, stdev


def solve(samples):
    # Each row contains the per-document KL changes at -1,0,+1.
    dp = {(0, False): (0.0, 0, ())}
    for row in samples:
        nxt = {}
        for change, values in zip((-1, 0, 1), row, strict=True):
            cost = mean(values) + stdev(values) / len(values) ** 0.5
            for (b, moved), (loss, moves, plan) in dp.items():
                item = (loss + cost, moves + abs(change), plan + (change,))
                key = (b + change, moved or change != 0)
                nxt[key] = min(nxt.get(key, item), item)
        dp = nxt
    return list(dp[(0, True)][2])


def expand(plan, m, delta=768):
    return [m + d * delta for d in plan for _ in range(4)]
