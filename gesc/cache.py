import math
from typing import NamedTuple

import torch as t

from .metric import energy, root, whiten
from .partition import partition


class State(NamedTuple):
    k: t.Tensor
    v: t.Tensor
    n: t.Tensor
    e: t.Tensor
    pre: t.Tensor

    def cut(self, a, b=None):
        return State(*(x[..., a:b, :] for x in self))

    def bytes(self):
        return sum(x.nbytes for x in self)


def concat(a, b):
    return b if a is None else State(*(t.cat(pair, -2) for pair in zip(a, b)))


def merge(s, ids, m):
    def reduce(x):
        y = x.new_zeros(*x.shape[:-2], m, x.size(-1), dtype=t.float32)
        return y.scatter_add_(-2, ids[..., None].expand_as(x), x.float())

    mass = reduce(s.n)

    def mean(x):
        return (reduce(x.float() * s.n) / mass.clamp_min(1)).to(x.dtype)

    return State(mean(s.k), mean(s.v), mass, mean(s.e), mean(s.pre))


def bias(s, g, mode="gesc"):
    var = (s.e - energy(s.k, g)).clamp_min(0)
    var = t.where(s.n <= 1, 0.0, var)
    x = var.sqrt()
    cap = x + t.nn.functional.softplus(-2 * x) - math.log(2)
    if mode == "quadratic":
        cap = var * 0.5
    if mode == "mass":
        cap = t.zeros_like(cap)
    if mode == "shared":
        cap = cap.mean(-1, True).expand_as(cap)
    beta = (s.n.log() + cap).transpose(-1, -2).flatten(1, 2)
    return beta.contiguous()


class Cache:
    def __init__(self, g, omega, m, window, mode="gesc", tile=256, high=None):
        if not 0 < window < m:
            raise ValueError("budget must exceed local window")
        self.g, self.l, self.m, self.w, self.mode, self.tile = (
            g,
            root(g),
            m,
            window,
            mode,
            tile,
        )
        # RoPE frequencies are descending in supported models.
        self.high = (
            (int((omega > math.pi / (2 * window)).sum()) if high is None else high)
            if mode not in ("pre", "post")
            else (omega.numel() if mode == "pre" else 0)
        )
        self.state = None
        self.empty = t.zeros((), device=g.device, dtype=t.long)
        self.slots = self.peak = 0

    def push(self, k, v, pre, track=False):
        h = self.high
        route = t.cat([a[..., :h] for a in pre.chunk(2, -1)], -1)
        new = State(
            k, v, t.ones_like(k[..., :1], dtype=t.float32), energy(k, self.g), route
        )
        s = concat(self.state, new)
        N = s.k.size(-2)
        ids = None
        self.peak = max(self.peak, s.bytes())
        if N > self.m:
            sink = 4 if self.mode == "sink4" else 0
            hist = s.cut(sink, N - self.w)
            mixed = hist.k.clone()
            if h:
                for part, source in zip(mixed.chunk(2, -1), hist.pre.chunk(2, -1)):
                    part[..., :h] = source
            m = self.m - self.w - sink
            ids = partition(
                whiten(mixed, self.l),
                whiten(hist.k, self.l),
                hist.v,
                hist.n,
                m,
                self.mode,
                self.tile,
                hist if self.mode == "triton" and not track else None,
            )
            merged = ids if isinstance(ids, State) else merge(hist, ids, m)
            self.empty += (merged.n == 0).sum()
            self.slots += merged.n.numel()
            s = concat(concat(s.cut(0, sink) if sink else None, merged), s.cut(-self.w))
        self.state = s
        if track:
            return ids

    def read(self):
        s = self.state
        return s.k, s.v, bias(s, self.g, self.mode)
