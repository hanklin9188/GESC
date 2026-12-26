"""Vectorized balanced tiles, with exact integer budgets per tile."""

import math

import torch as t


def fwht(x):
    d = x.shape[-1]
    if d & (d - 1):
        raise ValueError("FWHT requires power of two head dimension")
    stride = 1
    while stride < d:
        a, b = x.reshape(*x.shape[:-1], -1, 2, stride).unbind(-2)
        x = t.cat((a + b, a - b), -1).flatten(-2)
        stride *= 2
    return x / math.sqrt(d)


def code(x, bits, valid=None, random=False):
    bits = min(bits, x.size(-1))
    if random:
        perm = t.randperm(x.size(-1), generator=t.Generator().manual_seed(17))[
            :bits
        ].to(x.device)
        y = x.index_select(-1, perm)
    else:
        if valid is None:
            var = x.var(-2, correction=0)
        else:
            count = valid.sum(-1, keepdim=True)
            mean = (x * valid[..., None]).sum(-2) / count
            var = ((x - mean.unsqueeze(-2)).square() * valid[..., None]).sum(-2) / count
        axes = var.topk(bits, -1).indices
        y = x.gather(-1, axes.unsqueeze(-2).expand(*x.shape[:-1], bits))
    gray = (
        (y >= 0).int() << t.arange(bits - 1, -1, -1, device=x.device, dtype=t.int32)
    ).sum(-1, dtype=t.int32)
    shift = 1
    while shift < bits:
        gray = gray ^ (gray >> shift)
        shift *= 2
    return gray


def gather(x, order):
    return x.gather(-2, order[..., None].expand(*order.shape, x.size(-1)))


def bennett(w, valid, target, naive=False):
    """target counts boundaries. Finish eight bisections with bracket interpolation
    and redistribute floating-point residual over remaining box capacity."""
    w = w * valid
    avg = w.sum(-1, True) / valid.sum(-1, True).clamp_min(1)
    a = t.where(avg > 0, w + avg * 1e-8, 1.0).pow(1 / 3) * valid
    if naive:
        return a * (target / a.sum(-1, True).clamp_min(1e-30))
    lo = t.zeros_like(avg)
    hi = 1 / t.where(valid, a, t.inf).amin(-1, True)

    def at(k):
        return (a * k).clamp_max(1)

    for _ in range(8):
        mid = (hi + lo) * 0.5
        low = at(mid).sum(-1, True) < target
        lo, hi = t.where(low, mid, lo), t.where(low, hi, mid)
    left, right = at(lo), at(hi)
    diff = right - left
    frac = ((target - left.sum(-1, True)) / diff.sum(-1, True).clamp_min(1e-30)).clamp(
        0, 1
    )
    return left + frac * diff


def macro_order(bits):
    """Stable 16-way counting scatter without a global comparison sort."""
    histogram = (bits.unsqueeze(-1) == t.arange(16, device=bits.device)).cumsum(
        1, dtype=t.int32
    )
    last = histogram[:, -1]
    base = last.cumsum(-1) - last
    rank = histogram.gather(2, bits.long().unsqueeze(-1)).squeeze(-1)
    pos = base.gather(1, bits.long()) + rank - 1
    return t.empty_like(pos).scatter_(
        1, pos, t.arange(pos.size(1), device=pos.device).expand_as(pos)
    )


def partition(z, k, v, n, m, mode="gesc", tile=256, state=None):
    # Input [batch, kv, tokens, channels]. k is whitened post-RoPE.
    h, N, d = k.numel() // (k.size(-1) * k.size(-2)), k.size(-2), k.size(-1)
    if not 1 <= m <= N:
        raise ValueError("invalid history budget")
    if m == N:
        return t.arange(N, device=k.device).expand(*k.shape[:-1])
    tiles = 1 if mode == "global" else math.ceil(N / tile)
    if m < tiles:
        raise ValueError("increase budget or reduce chunk size for tile bound")
    size = math.ceil(N / tiles)
    x = fwht(z.reshape(h, N, d))
    order = (
        macro_order(code(x, 4, random=mode == "random"))
        if tiles > 1
        else t.arange(N, device=k.device).expand(h, N)
    )
    # Distribute remainders at the front, including one budget unit per tile.
    j = t.arange(tiles, device=x.device)
    length = N // tiles + (j < N % tiles).long()
    quota = m // tiles + (j < m % tiles).long()
    col = t.arange(size, device=x.device)
    valid = col < length[:, None]
    start = length.cumsum(0) - length
    offset = quota.cumsum(0) - quota
    idx = order[:, (start[:, None] + col).clamp_max(N - 1)]

    def pick(a, i):
        return (
            gather(a.reshape(h, N, -1), i.flatten(1))
            .reshape(h, tiles, size, -1)
            .float()
        )

    keys = code(pick(x, idx), 20, valid, mode == "random").masked_fill(~valid, 2**30)
    if mode == "triton":
        from .kernels.tile import split

        return split(keys, idx, length, quota, offset, k, v, n, state, m)
    idx = idx.gather(-1, keys.argsort(stable=True))
    a, b, mass = [pick(y, idx) for y in (k, v, n)]
    ek = a.diff(dim=-2).norm(dim=-1)
    ev = b.diff(dim=-2).norm(dim=-1)
    rms = ((b.square().sum(-1) * valid).sum(-1) / length).sqrt()[..., None]
    l, r = mass[..., :-1, 0], mass[..., 1:, 0]
    w = 2 * l * r / (l + r).clamp_min(1) * ek * (rms * ek + ev)
    steps = bennett(w, valid[:, 1:], (quota - 1)[:, None], mode == "naive")
    acc = t.nn.functional.pad(steps.double().cumsum(-1), (1, 0))
    labels = t.minimum((acc + 0.5).long(), (quota - 1)[:, None]) + offset[:, None]
    # Send padding to a discard slot.
    out = t.empty((h, N + 1), dtype=t.long, device=k.device)
    out.scatter_(1, idx.masked_fill(~valid, N).flatten(1), labels.flatten(1))
    return out[:, :N].reshape(k.shape[:-1])
