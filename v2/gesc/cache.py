from dataclasses import dataclass
from typing import NamedTuple

import torch as t

from .cost import probes, score
from .solver import exact, parallel, sequential
from .tree import gather, local_order, tree


class Pool(NamedTuple):
    k: t.Tensor
    v: t.Tensor
    n: t.Tensor

    def bytes(self):
        return sum(x.nbytes for x in self)


@dataclass(frozen=True)
class Options:
    m: int
    method: str = "dual"
    w: int = 64
    sink: int = 0
    p: int = 8
    eta: float = 0.0
    iterations: int = 12
    tile: int = 0
    topology: str = "time"
    last: bool = False
    keep: float = 0.5
    rank: str = "snap"
    seed: int = 817


def append(old, k, v):
    new = Pool(k, v, t.ones(k.shape[:-1], dtype=t.int32, device=k.device))
    return new if old is None else Pool(*(t.cat((a, b), 2) for a, b in zip(old, new)))


def write(pool, labels, m):
    k, v, n = pool
    dtype = t.float64 if k.dtype == t.float64 else t.float32
    counts = n.new_zeros(n.size(0), m).scatter_add_(1, labels, n)

    def mean(x):
        out = x.new_zeros(x.size(0), m, x.size(2), dtype=dtype)
        out.scatter_add_(1, labels[..., None].expand_as(x), x.to(dtype) * n[..., None])
        return (out / counts[..., None]).to(x.dtype)

    return Pool(mean(k), mean(v), counts)


def compact(pool, q, opt, *, audit=False):
    k, v, n = pool
    b, h, A, d = k.shape
    if A <= opt.m or opt.method in ("full", "biased"):
        return pool, None
    if opt.w < 1 or opt.sink < 0 or opt.m <= opt.sink + opt.w:
        raise ValueError("protected set exhausts budget")
    if opt.method == "hybrid":
        from .hybrid import hybrid
        return hybrid(pool,q,opt,audit)[0],None
    if opt.method == "recent":
        return Pool(*(x[:, :, -opt.m :].contiguous() for x in pool)), None
    if audit:
        if not all(t.isfinite(x).all() for x in (*pool, q)) or not (n > 0).all():
            raise ValueError("invalid pool")
        if (n.long().sum(2) > 2**31 - 1).any():
            raise OverflowError("count overflow")
    s, w = opt.sink, opt.w
    N, m = A - s - w, opt.m - s - w
    flat = Pool(*(a.flatten(0, 1) for a in pool))
    reg = Pool(*(a[:, s : A - w] for a in flat))
    if opt.method == "snap":
        last = min(w, q.size(2))
        x = q[:, :, -last:].reshape(b * h, -1, last, d).float()
        mask = (
            t.arange(A, device=q.device)
            > t.arange(A - last, A, device=q.device)[:, None]
        )
        votes = (
            (
                x @ flat.k.float()[:, None].transpose(-1, -2) * d**-0.5
                + flat.n.float().log()[:, None, None]
            )
            .masked_fill(mask, -t.inf)
            .softmax(-1)[..., s : A - w]
            .sum((1, 2))
        )
        order = (
            t.nn.functional.avg_pool1d(votes[:, None], 5, 1, 2)[:, 0]
            .topk(m)
            .indices.sort()
            .values
        )
        result = Pool(
            *(
                t.cat((a[:, :s], gather(x, order), a[:, A - w :]), 1).unflatten(
                    0, (b, h)
                )
                for a, x in zip(flat, reg)
            )
        )
        return result, None
    if opt.topology == "similar":
        order = local_order(reg.k)
        reg = Pool(*(gather(a, order) for a in reg))
        flat = Pool(
            *(t.cat((a[:, :s], x, a[:, A - w :]), 1) for a, x in zip(flat, reg))
        )
    cut = None
    if opt.method == "cosine":
        sim = t.nn.functional.cosine_similarity(
            reg.k[:, 1:].float(), reg.k[:, :-1].float(), dim=-1
        )
        cuts = t.zeros_like(sim, dtype=t.long).scatter_(
            1, sim.topk(m - 1, largest=False).indices, 1
        )
        labels = t.nn.functional.pad(cuts.cumsum(1), (1, 0))
    elif opt.method == "uniform":
        labels = (t.arange(N, device=k.device) * m // N).expand(b * h, -1)
    else:
        tile = opt.tile or (64 if opt.topology == "shift" else 0)
        tr = tree(N, k.device, tile, tile // 2 if opt.topology == "shift" else 0)
        probe, offset = probes(q, h, w, opt.p, opt.last)
        rule = opt.method if opt.method in ("key", "mass", "mix", "radius") else "bound"
        costs = score(tr, *flat, probe, sink=s, offset=offset, eta=opt.eta, rule=rule)
        if opt.method == "exact":
            cut = exact(tr, costs.total, m)
        elif opt.method in ("heap", "greedy"):
            cut = sequential(
                tr, costs, m, 0 if opt.method == "greedy" else opt.iterations
            )
        else:
            cut = parallel(tr, costs, m, opt.iterations)
        labels = t.zeros_like(reg.n).scatter_(1, tr.start[cut.ids], 1).cumsum(1) - 1
    merged = write(reg, labels, m)
    result = Pool(
        *(
            t.cat((a[:, :s], x, a[:, A - w :]), 1).unflatten(0, (b, h))
            for a, x in zip(flat, merged)
        )
    )
    if audit:
        assert (result.n > 0).all() and t.equal(result.n.sum(2), n.sum(2))
    return result, cut


class CompactGraph:
    """Per-shape reusable workspace. Copy outputs before the next layer reuses it."""

    def __init__(self, pool, q, opt):
        self.x = Pool(*(a.contiguous().clone() for a in pool))
        self.q = q.contiguous().clone()
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(2):
                compact(self.x, self.q, opt)
        t.cuda.current_stream().wait_stream(stream)
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph):
            self.result, self.cut = compact(self.x, self.q, opt)

    def __call__(self, pool, q):
        for a, b in zip(self.x, pool):
            a.copy_(b)
        self.q.copy_(q)
        self.graph.replay()
        out = Pool(*(a.clone() for a in self.result))
        return out, type(self.cut)(
            *(a.clone() for a in self.cut)
        ) if self.cut is not None else None
