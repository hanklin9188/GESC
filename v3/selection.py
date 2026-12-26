"""Causal grouped-query subset selection. No future keys, training or weight edits."""

import torch as t
import torch.nn.functional as F


def dimension(x):
    # Participation ratio of the empirical, centered residual covariance.
    a = x - x.mean(1, keepdim=True)
    gram = a @ a.transpose(1, 2)
    return gram.diagonal(dim1=-2, dim2=-1).sum(-1).square() / gram.square().sum(
        (1, 2)
    ).clamp_min(1e-30)


def probes(q, k, tail, h, manifold, eps):
    rows, g, length, d = q.shape
    last = min(length, tail)
    times = t.linspace(0, last - 1, min(last, h), device=q.device).round().long()
    query = q[:, :, -last:].index_select(2, times).float()
    end = (times + k.size(1) - last).repeat(g)
    query = query.flatten(1, 2)
    if manifold:
        a = query - query.mean(1, keepdim=True)
        # Two leading local query directions, by orthogonalized power iteration.
        dirs = []
        for _ in range(2):
            seed = a.square().sum(-1).argmax(-1)
            u = a.gather(1, seed[:, None, None].expand(-1, 1, d))
            for _ in range(4):
                u = F.normalize((u @ a.transpose(1, 2)) @ a, dim=-1)
            dirs.extend([query + eps * u, query - eps * u])
            a = a - (a * u).sum(-1, keepdim=True) * u
        query = t.cat([query, *dirs], 1)
        end = end.repeat(5)
    score = (query @ k.float().transpose(1, 2)) * d**-0.5
    return score.masked_fill(
        t.arange(k.size(1), device=k.device) > end[:, None], -t.inf
    ).softmax(-1)


def loss(r, z, weight, eps):
    e = r / z[..., None].clamp_min(1.0e-12)
    if not weight:
        return e.square().sum(-1).mean(-1)
    x, a, b, c, d = e.chunk(5, -2)
    return (
        (x.square() + weight * ((a - b).square() + (c - d).square()) / (4 * eps * eps))
        .sum(-1)
        .mean(-1)
    )


def select(k, v, q, m, method, rounds, cfg, profile=False):
    rows, n, d = k.shape
    dev = k.device
    tail = cfg["tail"]
    sink = cfg["sink"]
    width = cfg["width"]
    c = cfg["blocks"]
    take = m - tail - sink
    eps = cfg["epsilon"]
    lam = cfg["lambda"] if method == "manifold" else 0.0
    p = probes(q, k, tail, cfg["probes"], bool(lam), eps)
    base = p.chunk(5, 1)[0] if lam else p
    mass = base.sum(1)
    if method == "snap":
        mass = F.avg_pool1d(mass[:, None], 5, 1, 2)[:, 0]
    idx = mass[:, sink : n - tail].argsort(dim=-1, descending=True, stable=True) + sink
    if take <= 0 or m >= n:
        raise ValueError("invalid capacity")
    ids = t.cat(
        [
            t.arange(sink, device=dev).expand(rows, -1),
            idx[:, :take],
            t.arange(n - tail, n, device=dev).expand(rows, -1),
        ],
        1,
    )
    if not rounds:
        return ids.sort(-1).values, None
    c = min(c, take // width, (n - m) // width)
    if not c:
        return ids.sort(-1).values, None
    ar = t.arange(rows, device=dev)
    v = v.float()
    y = p @ v
    retained = t.zeros_like(mass).scatter_(1, ids, 1.0)
    pk = p * retained[:, None]
    z = pk.sum(-1)
    r = pk @ v - z[..., None] * y
    diagonal = method == "diagonal"
    if diagonal:
        energy = p.square() * (
            v.square().sum(-1)[:, None]
            + y.square().sum(-1, keepdim=True)
            - 2 * y @ v.transpose(1, 2)
        ).clamp_min(0)
        e0 = (energy * (1 - retained[:, None])).sum(-1)

    def sums(ix):
        a = (
            p.gather(2, ix[:, None].expand(-1, p.size(1), -1))
            .view(rows, p.size(1), c, width)
            .transpose(1, 2)
        )
        block = v.gather(1, ix[..., None].expand(-1, -1, d)).reshape(rows, c, width, d)
        b = a.sum(-1)
        return a @ block - b[..., None] * y[:, None], b

    size = c * width
    out = idx[:, take - size : take]
    inc = idx[:, take : take + size]
    ro, zo = sums(out)
    ri, zi = sums(inc)
    if diagonal:

        def energies(ix):
            return (
                energy.gather(2, ix[:, None].expand(-1, p.size(1), -1))
                .view(rows, p.size(1), c, width)
                .sum(-1)
                .transpose(1, 2)
            )

        eo, ei = energies(out), energies(inc)
    choices = out.reshape(rows, c, width).clone()
    used = t.zeros(rows, c, c, dtype=t.bool, device=dev)
    order = t.arange(c, device=dev)
    stats = []
    events = []
    if profile:
        stats = [dimension(r / z[..., None].clamp_min(1.0e-12)), loss(r, z, lam, eps)]
    for _ in range(rounds):
        if profile and k.is_cuda:
            start = t.cuda.Event(enable_timing=True)
            start.record()
        den = z[:, None, None] - zo[:, :, None] + zi[:, None]
        old = loss(r, z, lam, eps)
        if diagonal:
            old = (e0 / z.clamp_min(1e-12).square()).mean(-1)
            trial = e0[:, None, None] + eo[:, :, None] - ei[:, None]
            score = (trial / den.clamp_min(1e-12).square()).mean(-1)
        elif cfg["triton"] and k.is_cuda and not lam and method != "guard":
            from .kernels import fused_score

            score = fused_score(r, z, ro, zo, ri, zi)
        else:
            num = r[:, None, None] - ro[:, :, None] + ri[:, None]
            score = loss(num, den, lam, eps)
            if method == "guard":
                delta = (num / den[..., None].clamp_min(1e-12)).square().sum(-1) - (
                    r / z[..., None].clamp_min(1e-12)
                ).square().sum(-1)[:, None, None]
                score = score.masked_fill(
                    (delta[..., ::2].mean(-1) >= 0) | (delta[..., 1::2].mean(-1) >= 0),
                    t.inf,
                )
        if (
            cfg["triton"]
            and k.is_cuda
            and not diagonal
            and not lam
            and method != "guard"
        ):
            from .kernels import winner

            which, ok = winner(score, used, old)
        else:
            score = score.masked_fill(used | (den <= 1e-8).any(-1), t.inf)
            best, which = score.flatten(1).min(1)
            ok = best < old
        i, j = which // c, which % c
        if diagonal:
            e0 = t.where(ok[:, None], trial[ar, i, j], e0)
        z = t.where(ok[:, None], den[ar, i, j], z)
        r = t.where(ok[:, None, None], r - ro[ar, i] + ri[ar, j], r)
        used |= ok[:, None, None] & (
            (order[None, :, None] == i[:, None, None])
            | (order[None, None, :] == j[:, None, None])
        )
        choices[ar, i] = t.where(
            ok[:, None], inc.view(rows, c, width)[ar, j], choices[ar, i]
        )
        if profile:
            if k.is_cuda:
                stop = t.cuda.Event(enable_timing=True)
                stop.record()
                events.append((start, stop))
            stats.append(loss(r, z, lam, eps))
    if method == "random":
        # Same number of accepted blocks as a shadow exchange on this exact input.
        accepted = (choices[:, :, 0] != out.reshape(rows, c, width)[:, :, 0]).sum(-1)
        gen = t.Generator(device=dev).manual_seed(cfg["seed"])
        a, b = t.rand((2, rows, c), device=dev, generator=gen).argsort(-1).unbind()
        choices = out.reshape(rows, c, width).clone()
        choices[ar[:, None], a] = t.where(
            (order < accepted[:, None])[..., None],
            inc.reshape(rows, c, width)[ar[:, None], b],
            choices[ar[:, None], a],
        )
    ids[:, sink + take - size : sink + take] = choices.flatten(1)
    return ids.sort(-1).values, (t.stack(stats).mean(1), events) if profile else None
