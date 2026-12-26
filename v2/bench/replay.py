"""Held-out Q never enters the compressor. All replay measurements use teacher activations."""

import torch as t

from gesc.cache import Options, append, compact, probes
from gesc.cost import score
from gesc.engine import Engine, sync
from gesc.reference import attention
from gesc.tree import tree

from .theory import diagnostics, optimize


def trace(net, ids, layers, chunk):
    data = {i: [] for i in layers}
    e = Engine(net, Options(ids.size(-1), "full"), chunk)

    def tap(i, *values):
        if i in data:
            data[i].append(tuple(a.detach().cpu() for a in values))

    e.observer = tap
    for _ in e.ingest(ids):
        pass
    return {i: tuple(t.cat(a, dim=2) for a in zip(*parts)) for i, parts in data.items()}


def read(q, x, future=None):
    k, v, n = x
    if future is not None:
        k2, v2 = future
        pool = append(x, k2, v2)
        k, v, n = pool
    b, h, A, d = k.shape
    g = q.size(1) // h
    Q = q.size(2)
    mask = None
    if future is not None:
        mask = (
            t.arange(A, device=k.device)
            <= t.arange(Q, device=k.device)[:, None] + A - Q
        )
    return attention(
        q.float().view(b, h, g, Q, d),
        k.float()[:, :, None],
        v.float()[:, :, None],
        n[:, :, None],
        mask,
    ).flatten(1, 2)


def common(q, future, original, opt, cut):
    # Recompute costs under one common unmasked history, not the causal probe masks.
    k, v, n = original
    _, h, A, d = k.shape
    g = q.size(1) // h
    tr = tree(A - opt.w - opt.sink, k.device, opt.tile)
    probe, _ = probes(q, h, opt.w, opt.p, opt.last)
    detail = score(
        tr, *(x.flatten(0, 1) for x in original), probe, sink=opt.sink, detail=True
    ).details
    label = (
        t.zeros(h, tr.n, device=k.device).scatter_(1, tr.start[cut.ids], 1).cumsum(1)
    )
    merged = label[:, tr.start] == label[:, tr.end - 1]
    bound = (detail["ell"] * merged[:, :, None]).sum(1).view(h, g, -1)
    distances = t.cdist(
        future.float().reshape(h, g, -1, d),
        probe.float().reshape(h, g, -1, d),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    D = detail["D"].view(h, 1, 1)
    lipschitz = 2 * D * k.float().norm(dim=-1).amax(2).view(h, 1, 1) / d**0.5
    pred = (bound[:, :, None, :] + lipschitz[..., None] * distances).amin(-1)
    return (
        distances.amin(-1).flatten(0, 1),
        pred.flatten(0, 1),
        (pred > D).float().mean().item(),
    )


def error_rows(out, ref, tag, distance=None, pred=None):
    abs_err = (out - ref).norm(dim=-1)[0]
    denom = ref.norm(dim=-1)[0]
    rel = abs_err / denom.clamp_min(1e-6)
    rows = []
    for i, (a, r) in enumerate(zip(abs_err.cpu(), rel.cpu())):
        metrics = {}
        for name, x in [("l2", a), ("rel", r)]:
            for j in [50, 95, 99]:
                metrics[f"{name}_{j}"] = t.quantile(x, j / 100).item()
        if distance is not None:
            metrics.update(
                distance=distance[i].tolist(),
                extension=pred[i].tolist(),
                extension_violations=int((abs_err[i] > pred[i] + 0.001).sum()),
            )
        rows.append(
            dict(
                tag,
                **metrics,
                head=i,
                near_zero=int((denom[i] < 1e-6).sum()),
                l2=a.tolist(),
                relative=r.tolist(),
                error=a.mean().item(),
            )
        )
    return rows


def replay(layer, trace, T, ratio, cfg, device, include_small=True):
    q, k, v = (x.to(device) for x in trace)
    k2, v2 = k[:, :, T:], v[:, :, T:]
    future = q[:, :, T:]
    q, k, v = q[:, :, :T], k[:, :, :T], v[:, :, :T]
    h = k.size(1)
    g = q.size(1) // h
    m = T // ratio
    w = cfg["window"]
    rows = []
    if include_small:
        for j in range(h):
            r = diagnostics(
                q[0, j * g : (j + 1) * g], k[0, j], v[0, j], cfg["seed"] + j
            )
            rows.extend(dict(a, kv=j) for a in r)
        rows.extend(optimize(q[0, :g], k[0, 0], v[0, 0]))
    orig = append(None, k, v)
    ref = read(future, orig)
    extended = read(future, orig, (k2, v2))
    cases = [
        Options(m, method, w, p=cfg["p"], iterations=cfg["iterations"])
        for method in ("uniform", "key", "recent")
    ]
    for p in cfg["probes"]:
        for eta in cfg["risk"]:
            for last in [False, True] if p > 1 else [False]:
                cases.append(
                    Options(
                        m,
                        "dual",
                        w,
                        p=p,
                        eta=eta,
                        iterations=cfg["iterations"],
                        last=last,
                    )
                )
    for opt in cases:
        start = sync(device)
        y, cut = compact(orig, q, opt)
        ms = (sync(device) - start) * 1000
        tag = dict(
            experiment="E4",
            method=opt.method,
            p=opt.p,
            eta=opt.eta,
            last=opt.last,
            compress_ms=ms,
        )
        dist = bound = None
        if opt.method == "dual":
            dist, bound, useless = common(q, future, orig, opt, cut)
            tag.update(
                uninformative=useless,
                upper=float(cut.upper.mean()),
                lower=float(cut.lower.mean()),
                gap=float((cut.upper - cut.lower).mean()),
            )
        rows.extend(
            error_rows(read(future, y), ref, dict(tag, history="fixed"), dist, bound)
        )
        rows.extend(
            error_rows(
                read(future, y, (k2, v2)), extended, dict(tag, history="appended")
            )
        )
    for topology in ("time", "shift", "similar"):
        for rounds in cfg["rounds"]:
            old = None
            history = []
            ms = 0.0
            for j in range(rounds):
                a, b = T * j // rounds, T * (j + 1) // rounds
                pool = append(old, k[:, :, a:b], v[:, :, a:b])
                start = sync(device)
                old, cut = compact(
                    pool,
                    q[:, :, a:b],
                    Options(
                        m,
                        w=w,
                        p=cfg["p"],
                        topology=topology,
                        tile=cfg["tile"],
                        iterations=cfg["iterations"],
                    ),
                )
                ms += (sync(device) - start) * 1000
                after = append(old, k[:, :, b:], v[:, :, b:]) if b < T else old
                history.append(read(future, after))
            delta = sum((y - x).norm(dim=-1) for x, y in zip([ref] + history, history))
            tag = dict(
                experiment="E5",
                method=topology,
                rounds=rounds,
                compress_ms=ms,
                common_path_length=float(delta.mean()),
            )
            if ((history[-1] - ref).norm(dim=-1) > delta + 1e-4).any():
                raise AssertionError("replay triangle")
            rows.extend(error_rows(history[-1], ref, tag))
    return [dict(r, layer=layer) for r in rows]
