"""Independent direct evaluation and exhaustive cuts, only for small trees."""

from functools import lru_cache
from itertools import product

import torch as t


def attention(q, k, v, n, mask=None):
    scores = q @ k.transpose(-1, -2) * k.size(-1) ** -0.5 + n.to(
        q.dtype
    ).log().unsqueeze(-2)
    if mask is not None:
        scores = scores.masked_fill(~mask, -t.inf)
    return scores.softmax(-1) @ v


def cuts(tree, m=None):
    @lru_cache(None)
    def visit(u):
        options = [(u,)]
        if u >= tree.n:
            a, b = tree.kids[u]
            options.extend(
                i + j
                for i, j in product(visit(a), visit(b))
                if m is None or len(i) + len(j) <= m
            )
        return options

    if tree.n > 20:
        raise ValueError("enumeration limited to 20 leaves")
    return [c for c in visit(len(tree.nodes) - 1) if m is None or len(c) == m]


def representatives(tree, cut, k, v, count):
    values = []
    for u in cut:
        i, j = tree.nodes[u]
        w = count[i:j].double()
        values.append(
            (w @ k[i:j].double() / w.sum(), w @ v[i:j].double() / w.sum(), w.sum())
        )
    return tuple(t.stack(x) for x in zip(*values))


def single(q, k, v, count):
    assert len(k) == 2
    w = count.double()
    s = q @ k.T / k.size(-1) ** 0.5
    e = (s - s.max(-1, True).values).exp()
    z = e @ w
    dz = z - w.sum() * ((s @ w) / w.sum() - s.max(-1).values).exp()
    r = w.prod() / w.sum() * (e[..., 0] - e[..., 1])[..., None] * (v[0] - v[1])
    return dz, r, z
