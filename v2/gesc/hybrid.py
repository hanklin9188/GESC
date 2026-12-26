"""Causal singleton retention. Labels always index the current pool, never old leaves."""

from contextlib import contextmanager
import torch as t
from .cache import Pool, write
from .tree import tree, gather
from .cost import score, stable_delta, probes
from .solver import parallel


@contextmanager
def phase(log, name):
    if log is None:
        yield
        return
    a, b = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
    a.record()
    yield
    b.record()
    log.append((name, a, b))


def ranking(pool, q, opt):
    k, v, n = pool
    rows, A, d = k.shape
    s, w = opt.sink, opt.w
    last = min(w, q.size(2))
    x = q[:, :, -last:].reshape(rows, -1, last, d).flatten(1, 2).float()
    pos = t.arange(A, device=k.device)
    end = t.arange(A - last, A, device=k.device).repeat(x.size(1) // last)
    logits = (x @ k.float().transpose(1, 2)) * d**-0.5
    logits.masked_fill_(pos > end[:, None], -t.inf)
    logits -= logits.amax(-1, True)
    z = (logits.exp() * n[:, None]).sum(-1, True)
    reg = slice(s, A - w)
    mass = (logits[:, :, reg].exp() / z * n[:, None, reg]).sum(1)
    if opt.rank == "random":
        return t.rand(
            mass.shape,
            device=k.device,
            generator=t.Generator(device=k.device).manual_seed(opt.seed),
        )
    if opt.rank == "snap":
        return t.nn.functional.avg_pool1d(mass[:, None], 5, 1, 2)[:, 0]
    if opt.rank == "mass":
        return mass
    if opt.rank not in ("mix", "ell"):
        raise ValueError(opt.rank)
    a = logits[:, :, reg]
    b = n[:, None, reg].float()
    _, dz, c = stable_delta(b[:, :, :-1], b[:, :, 1:], a[:, :, :-1], a[:, :, 1:])
    mix = c * v[:, reg].float().diff(dim=1).norm(dim=-1)[:, None]
    if opt.rank == "ell":
        mix += 2 * v.float().norm(dim=-1).amax(1)[:, None, None] * dz
    edge = (mix / z).mean(1)
    pad = t.nn.functional.pad
    return t.minimum(pad(edge, (1, 0), value=t.inf), pad(edge, (0, 1), value=t.inf))


def hybrid(pool, q, opt, audit=False, events=None):
    b, h, A, d = pool.k.shape
    s, w, m = opt.sink, opt.w, opt.m
    target = round(m * opt.keep)
    if not s + w <= target <= m < A or q.size(2) < 1:
        raise ValueError("infeasible exact quota")
    flat = Pool(*(a.flatten(0, 1) for a in pool))
    with phase(events, "ranking"):
        ok = flat.n[:, s : A - w] == 1
        scores = ranking(flat, q, opt).masked_fill(~ok, -t.inf)
        order = scores.argsort(descending=True, stable=True) + s
        amount = ok.sum(1).clamp_max(target - s - w)
    with phase(events, "probe"):
        probe, offset = probes(q, h, w, opt.p)
    out = Pool(*(a[:, :m].contiguous().clone() for a in flat))
    labels = t.full_like(flat.n, -1, dtype=t.long)
    for count in amount.unique().tolist():
        rows = t.where(amount == count)[0]
        ids = t.arange(A, device=q.device).expand(len(rows), -1)
        keep = (ids < s) | (ids >= A - w)
        keep.scatter_(1, order[rows, :count], True)
        K = s + count
        # Permute only fully visible atoms. The tail and its causal mask never move.
        idx = t.cat(
            [
                ids[:, : A - w][keep[:, : A - w]].view(len(rows), K),
                ids[~keep].view(len(rows), -1),
                ids[:, A - w :],
            ],
            1,
        )
        rest = m - K - w
        lab = t.full_like(idx, -1)
        lab[:, :K] = ids[:, :K]
        lab[:, -w:] = ids[:, :w] + m - w
        if rest:
            with phase(events, "tree"):
                tr = tree(A - K - w, q.device, opt.tile)
                ordered = Pool(*(gather(a[rows], idx) for a in flat))
            with phase(events, "score"):
                costs = score(tr, *ordered, probe[rows], sink=K, offset=offset)
            with phase(events, "dual_repair"):
                cut = parallel(tr, costs, rest, opt.iterations, events)
                lab[:, K : A - w] = (
                    t.zeros_like(idx[:, K : A - w])
                    .scatter_(1, tr.start[cut.ids], 1)
                    .cumsum(1)
                    - 1
                    + K
                )
        with phase(events, "write"):
            used = idx if rest else t.cat([idx[:, :K], idx[:, -w:]], 1)
            groups = lab if rest else ids[:, :m]
            start = t.full_like(ids[:, :m], A).scatter_reduce_(1, groups, used, "amin")
            perm = start.argsort().argsort()
            groups = perm.gather(1, groups)
            labels[rows] = t.full_like(ids, -1).scatter_(1, used, groups)
            result = write(Pool(*(gather(a[rows], used) for a in flat)), groups, m)
            for a, y in zip(out, result):
                a[rows] = y
    dropped = (flat.n * (labels < 0)).sum(1)
    if audit:
        assert (out.n > 0).all() and t.equal(out.n.sum(1) + dropped, flat.n.sum(1))
        assert target == m or not dropped.any()
        assert (out.n[:, -w:] == 1).all() and (out.n[:, :s] == 1).all()
    return Pool(*(a.unflatten(0, (b, h)) for a in out)), labels, amount + s + w, dropped
