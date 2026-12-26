"""Rows flatten B x KV heads. Probes flatten contiguous GQA heads x positions."""

from dataclasses import dataclass

import torch as t


def probes(q, h, w, p, last=False):
    b, hq, l, d = q.shape
    if min(w, p, l) < 1 or hq % h:
        raise ValueError("invalid probes or head mapping")
    available = min(w, l)
    p = min(p, available)
    idx = (
        t.arange(l - p, l, device=q.device)
        if last or p == 1
        else t.linspace(l - available, l - 1, p, device=q.device).round().long()
    )
    return q.index_select(2, idx).reshape(b * h, -1, d), (idx - l).repeat(hq // h)


def stable_delta(a, b, x, y):
    n = a + b
    alpha = a / n
    delta = x - y
    s = x - (b / n) * delta

    def f(u):
        small = u.clamp(-0.5, 0.5)
        return t.where(
            small.abs() < 0.01,
            small.square() * (0.5 + small * (1 / 6 + small / 24)),
            t.expm1(small) - small,
        )

    direct = a * x.exp() + b * y.exp() - n * s.exp()
    close = s.exp() * (a * f((b / n) * delta) + b * f(-alpha * delta))
    dz = t.where(delta.abs() < 0.5, close, direct)
    tol = 32 * t.finfo(dz.dtype).eps * n
    dz = t.where(dz < -tol, t.full_like(dz, t.nan), dz.clamp_min(0))
    diff = t.maximum(x, y).exp() * (-t.expm1(-delta.abs()))
    return s, dz, a * (b / n) * diff


@dataclass
class Costs:
    local: t.Tensor
    total: t.Tensor
    details: dict


def score(
    tree, k, v, count, q, *, sink=0, offset=None, eta=0.0, rule="bound", detail=False
):
    # Complete visible pool, including protected prefix and suffix.
    dtype = t.float64 if q.dtype == t.float64 else t.float32
    q, k, v, count = [a.to(dtype) for a in (q, k, v, count)]
    rows, A, d = k.shape
    n = tree.n
    if not 0 <= eta <= 1 or sink + n > A:
        raise ValueError("invalid risk or tree")
    logits = q @ k.transpose(1, 2) * d**-0.5
    visible = t.ones_like(logits, dtype=t.bool)
    if offset is not None:
        visible = (t.arange(A, device=k.device) <= A + offset[:, None]).expand_as(
            logits
        )
    logits = logits.masked_fill(~visible, -t.inf)
    shift = logits.amax(-1, True)
    s = logits - shift
    z = (s.exp() * count[:, None]).sum(-1)
    radius = v.norm(dim=-1).amax(-1, True)
    D = 2 * radius
    region = slice(sink, sink + n)
    U = 2 * n - 1

    def slots(a):
        out = a.new_empty(rows, U, *a.shape[2:])
        out[:, :n] = a[:, region]
        return out

    S = slots(s.transpose(1, 2))
    V = slots(v)
    N = slots(count)
    K = slots(k) if rule == "key" or detail else None
    total = k.new_zeros(rows, U)
    local = t.zeros_like(total)
    extra = (
        dict(z=z, D=D, shift=shift, S=S, V=V, N=N, K=K, visible=visible)
        if detail
        else {}
    )
    if (
        k.is_cuda
        and dtype == t.float32
        and not detail
        and rule == "bound"
        and v.size(-1) in (16, 32, 64, 128, 256)
    ):
        from .kernels.reduction import reduce

        reduce(tree, N, S, V, z, D, local, total, eta)
        return Costs(local, total, {})
    if detail:
        for name in ("dz", "mix", "mass", "radius", "ell"):
            extra[name] = S.new_zeros(S.shape)
    for lo, hi in tree.levels:
        sl = slice(lo, hi)
        l, r = tree.left[sl], tree.right[sl]
        a, b = N[:, l, None], N[:, r, None]
        N[:, sl] = (a + b).squeeze(-1)
        alpha = a / (a + b)
        x, y = V[:, l], V[:, r]
        V[:, sl] = y + alpha * (x - y)
        if K is not None:
            K[:, sl] = K[:, r] + alpha * (K[:, l] - K[:, r])
        su, dz, coeff = stable_delta(a, b, S[:, l], S[:, r])
        S[:, sl] = su
        mix = coeff * (x - y).norm(dim=-1, keepdim=True) / z[:, None]
        mass = D[:, None] * dz / z[:, None]
        ell = mass + mix
        if detail or rule == "radius":
            tight = (V[:, sl].norm(dim=-1, keepdim=True) + radius[:, None]) * dz / z[
                :, None
            ] + mix
            if detail:
                for key, val in [
                    ("dz", dz),
                    ("mix", mix),
                    ("mass", mass),
                    ("radius", tight),
                    ("ell", ell),
                ]:
                    extra[key][:, sl] = val
        if rule == "key":
            cost = (K[:, l] - K[:, r]).norm(dim=-1)
        else:
            if rule == "radius":
                ell = tight
            if rule == "mix":
                ell = mix
            if rule == "mass":
                ell = mass
            cost = ell.mean(-1)
            if eta:
                cost = (1 - eta) * cost + eta * ell.amax(-1)
        local[:, sl] = cost
        total[:, sl] = total[:, l] + total[:, r] + cost
    return Costs(local, total, extra)
