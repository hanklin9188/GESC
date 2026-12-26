import ctypes
import heapq
from pathlib import Path
from typing import NamedTuple

import torch as t

from .tree import gather


class Cut(NamedTuple):
    ids: t.Tensor
    upper: t.Tensor
    lower: t.Tensor
    repairs: t.Tensor
    rounds: t.Tensor


def exact(tree, C, m):
    if not 1 <= m <= tree.n:
        raise ValueError("infeasible budget")
    if not t.isfinite(C).all():
        raise ValueError("nonfinite DP input")
    lib = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "build/exact.so"))
    fn = lib.exact
    fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3
    fn.restype = None
    result = t.empty(C.size(0), m, dtype=t.long, device="cpu")
    kids = tree.children.cpu().contiguous()
    x = C.double().cpu().contiguous()
    fn(tree.n, m, C.size(0), kids.data_ptr(), x.data_ptr(), result.data_ptr())
    ids = result.to(C.device)
    upper = gather(C, ids).sum(1)
    return Cut(ids, upper, upper, upper * 0, upper * 0)


def sequential(tree, costs, m, iters=12):
    """CPU dual + one-at-a-time heap repair. I=0 gives pure greedy."""
    if not 1 <= m <= tree.n:
        raise ValueError("infeasible")
    ids = []
    bounds = []
    steps = []
    for C, L in zip(costs.total.tolist(), costs.local.tolist()):
        low, high = 0.0, C[-1] + 1
        lb = 0.0
        chosen = [len(C) - 1]
        for _ in range(iters):
            lam = (low + high) / 2
            J = [lam] * tree.n
            decisions = [False] * tree.n
            for u in range(tree.n, len(C)):
                a, b = tree.kids[u]
                split = J[a] + J[b] < C[u] + lam
                decisions.append(split)
                J.append(J[a] + J[b] if split else C[u] + lam)
            lb = max(lb, J[-1] - lam * m)
            stack = [len(C) - 1]
            front = []
            while stack:
                u = stack.pop()
                if decisions[u]:
                    stack.extend(tree.kids[u])
                else:
                    front.append(u)
            if len(front) > m:
                low = lam
            else:
                high = lam
                chosen = front
                if len(front) == m:
                    break
        steps.append(m - len(chosen))
        front = set(chosen)

        def item(u):
            return -L[u], tree.nodes[u][0], u

        heap = [item(u) for u in chosen if u >= tree.n]
        heapq.heapify(heap)
        while len(front) < m:
            u = heapq.heappop(heap)[-1]
            front.remove(u)
            for v in tree.kids[u]:
                front.add(v)
                if v >= tree.n:
                    heapq.heappush(heap, item(v))
        ids.append(sorted(front, key=lambda u: tree.nodes[u]))
        bounds.append(lb)
    C = costs.total
    idx = t.tensor(ids, device=C.device)
    repairs = C.new_tensor(steps)
    return Cut(idx, gather(C, idx).sum(1), C.new_tensor(bounds), repairs, repairs)


def parallel(tree, costs, m, iters=12):
    """No host-side reads of scores, selected lengths or repair decisions."""
    C = costs.total
    n = tree.n
    if not 1 <= m <= n:
        raise ValueError("infeasible")
    low = t.zeros_like(C[:, 0])
    high = C[:, -1] + 1
    lower = low
    J = t.empty_like(C)
    num = t.ones_like(C, dtype=t.int32)
    decision = t.zeros_like(C, dtype=t.bool)
    best = t.zeros_like(decision)
    use_cuda = C.is_cuda and C.dtype == t.float32
    if use_cuda:
        from .kernels.prune import level
    for _ in range(iters):
        lam = (low + high) / 2
        J[:, :n] = lam[:, None]
        for lo, hi in tree.levels:
            if use_cuda:
                level(tree, C, lam, J, num, decision, lo, hi)
                continue
            sl = slice(lo, hi)
            l, r = tree.left[sl], tree.right[sl]
            one = C[:, sl] + lam[:, None]
            both = J[:, l] + J[:, r]
            decision[:, sl] = both < one
            J[:, sl] = t.minimum(one, both)
            num[:, sl] = t.where(decision[:, sl], num[:, l] + num[:, r], 1)
        lower = t.maximum(lower, J[:, -1] - lam * m)
        ok = num[:, -1] <= m
        best = t.where(ok[:, None], decision, best)
        low, high = t.where(ok, low, lam), t.where(ok, lam, high)
    front = t.zeros_like(best)
    front[:, -1] = True
    for a, b in reversed(tree.levels):
        split = front[:, a:b] & best[:, a:b]
        front[:, tree.left[a:b]] = split
        front[:, tree.right[a:b]] = split
        front[:, a:b] &= ~split
    remaining = m - front.sum(1)
    repairs = remaining
    rounds = t.zeros_like(remaining)
    # Either split every available internal node or finish in the current round.
    # An all-zero tree therefore also finishes within the height bound.
    for _ in range(tree.height):
        active = front & (tree.index >= n)
        priority = costs.local.masked_fill(~active, -t.inf)
        order = tree.order[
            priority[:, tree.order].argsort(descending=True, stable=True)
        ]
        rank = t.empty_like(order).scatter_(1, order, tree.index.expand_as(order))
        selected = active & (rank < remaining[:, None])
        rounds = rounds + (remaining > 0)
        remaining = remaining - selected.sum(1)
        front &= ~selected
        front[:, tree.left[n:]] |= selected[:, n:]
        front[:, tree.right[n:]] |= selected[:, n:]
    ids = tree.start.expand_as(C).masked_fill(~front, n).topk(m, largest=False).indices
    return Cut(ids, gather(C, ids).sum(1), lower, repairs, rounds)
