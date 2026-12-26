"""One causal prefill per layer. Project each head onto its decode budget."""

import torch as t
from batch8.engine import Bounded
from v3.engine import V3
from v3.selection import probes
from gesc.cache import Pool


def output_error(p, values, candidates):
    """Probe MSE per KV head and candidate, without a probe x key x value tensor."""
    errors = []
    for ids in candidates:
        mask = p.new_zeros(p.size(0), 1, p.size(2))
        mask.scatter_(2, ids[:, None], 1.0)
        w = p * mask
        errors.append(w / w.sum(-1, keepdim=True).clamp_min(1e-30) - p)
    delta = t.bmm(t.cat(errors, 1), values.float())
    return (
        delta.view(p.size(0), len(candidates), p.size(1), -1).square().sum(-1).mean(-1)
    )


def choose(p, m, sink, tail, balance=True, values=None):
    """Compare mass with a single linearized step on squared missing mass."""
    n = p.size(-1)
    if not sink + tail < m < n:
        raise ValueError("invalid budget")

    def select(score):
        score[:, :sink] = t.inf
        score[:, n - tail :] = t.inf
        return score.topk(m, sorted=False).indices

    def missing(ids):
        kept = p.gather(2, ids[:, None].expand(-1, p.size(1), -1))
        return (1 - kept.sum(-1)).clamp_min(0)

    a = select(p.sum(1))
    if balance:
        residual = missing(a)
        b = select((residual[:, None] @ p).squeeze(1))
        if values is None:
            better = missing(b).square().sum(1) < residual.square().sum(1)
        else:
            loss = output_error(p, values, (a, b))
            better = loss[:, 1] < loss[:, 0]
        a = t.where(better[:, None], b, a)
    return a.sort(-1).values


class Projection(Bounded):
    def __init__(self, net, cfg, name, steps=128):
        baseline = name in ("full", "biased", "v3")
        if not baseline:
            cfg = cfg | dict(chunk=cfg["T"])
        m = cfg["m"] * (2 if name == "half" else 1)
        arm = dict(
            method=name if name in ("full", "biased") else "mass",
            slots=[m] * cfg["layers"],
            rounds=[0] * cfg["layers"],
        )
        self.name = name
        super().__init__(net, cfg, arm, steps=steps)

    def ingest(self, ids):
        self.multi = ids.size(0) != 1
        if self.multi:
            yield from super().ingest(ids)
        else:
            yield from V3.ingest(self, ids)

    def layer(self, *args):
        if self.multi:
            return super().layer(*args)
        return V3.layer(self, *args)

    def freeze(self):
        if self.multi:
            super().freeze()
        else:
            V3.freeze(self)

    def compress(self, x, q):
        if self.name in ("full", "biased", "v3"):
            return super().compress(x, q)
        m = self.budgets[self.active_layer]
        if x.k.size(2) <= m:
            return x
        if len(q) > 1:
            parts = [
                self.compress(Pool(*(a[j : j + 1] for a in x)), q[j : j + 1])
                for j in range(len(q))
            ]
            return Pool(*(t.cat(cols) for cols in zip(*parts)))
        start = self.start()
        _, h, n, d = x.k.shape
        p = probes(
            q.reshape(h, -1, q.size(2), d),
            x.k[0],
            self.cfg["tail"],
            self.cfg["probes"],
            False,
            0.0,
        )
        ids = choose(
            p,
            m,
            self.cfg["sink"],
            self.cfg["tail"],
            self.name != "once",
            values=x.v[0] if self.name in ("direct", "half") else None,
        )
        if x.k.is_cuda and self.cfg["triton"]:
            from v3.kernels import pack

            k, v = pack(x.k[0].contiguous(), x.v[0].contiguous(), ids)
        else:
            idx = ids[..., None].expand(-1, -1, d)
            k, v = (a[0].gather(1, idx) for a in x[:2])
        self.records.append((start, self.start(), None))
        return Pool(k[None], v[None], x.n.new_ones(1, h, m))
