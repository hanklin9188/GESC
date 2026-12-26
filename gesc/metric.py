"""Split-half RoPE layout. Metrics are [KV, G, D/2, (xx,xy,yy)]."""

import math

import torch as t


def spin(w, scale, omega, kv, tau, qnorm=None, mode="laplace"):
    d = omega.numel() * 2
    x = w.float().reshape(kv, -1, d, w.shape[-1])
    if qnorm is None:
        x = x * scale.float()
    else:
        x = x * qnorm.float().view(1, 1, d, 1)
    u, v = x.chunk(2, dim=-2)
    p, r, q = [a.sum(-1) / d for a in (u * u, u * v, v * v)]
    mean, a = (p + q) / 2, (p - q) / 2
    z = 2 * omega.float() * tau
    c = 1 / (1 + z.square())
    s = z * c
    if mode == "finite":
        c = t.sinc(z / math.pi)
        s = t.sinc(z / (2 * math.pi)) * t.sin(z / 2)
    if mode == "iso":
        c = s = 0
    b = a * c - r * s
    return t.stack((mean + b, a * s + r * c, mean - b), -1)


def root(g):
    p, r, q = g.mean(1).unbind(-1)
    delta = (p * q - r * r).clamp_min(0).sqrt()
    return (
        t.stack((p + delta, r, q + delta), -1)
        / (p + q + 2 * delta).clamp_min(1e-30).sqrt()[..., None]
    )


def whiten(x, l):
    a, b = x.float().chunk(2, -1)
    p, r, q = l.unsqueeze(-3).unbind(-1)
    return t.cat((p * a + r * b, r * a + q * b), -1)


def energy(k, g):
    a, b = k.float().chunk(2, -1)
    return t.einsum("bhndc,hgdc->bhng", t.stack((a * a, 2 * a * b, b * b), -1), g)


def spectrum(g):
    p, r, q = g.double().unbind(-1)
    tr = (p + q).sum(-1)
    dim = tr.square() / (p * p + 2 * r * r + q * q).sum(-1).clamp_min(1e-30)
    return t.stack((tr.sum(), dim.mean().clamp_min(1)))


def allocate(metrics, total, lo, hi):
    n = len(metrics)
    if not 1 <= lo <= hi or not n * lo <= total <= n * hi:
        raise ValueError("infeasible layer budget")
    stats = t.stack([spectrum(g) for g in metrics]).cpu().tolist()
    left, right = -250.0, 250.0
    for _ in range(96):
        mid = (left + right) / 2
        raw = [
            max(
                lo,
                min(
                    hi, math.exp((math.log(max(2 * e / d, 1e-60)) - mid) * d / (d + 2))
                ),
            )
            for e, d in stats
        ]
        if sum(raw) > total:
            left = mid
        else:
            right = mid
    out = [int(m) for m in raw]
    for i in sorted(range(n), key=lambda i: out[i] - raw[i])[: total - sum(out)]:
        out[i] += 1
    assert sum(out) == total and max(out) <= hi
    return out
