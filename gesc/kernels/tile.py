"""One CTA per tile. Fuses local bitonic sort, jumps, box allocation and scan.
FWHT and routing precede the fused per-tile weighted moment reduction."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_segment(x, flag, y, reset):
    return tl.where(reset != 0, y, x + y), flag | reset


@triton.jit
def _weighted(X, Y, row, dest, mass, total, first, last, width, B: tl.constexpr):
    for j in tl.range(0, width, 8, loop_unroll_factor=1):
        col = j + tl.arange(0, 8)
        val = tl.load(
            X + row[:, None] * width + col[None, :], col[None, :] < width, 0.0
        ).to(tl.float32)
        flags = tl.broadcast_to(first[:, None], (B, 8))
        sums, _ = tl.associative_scan((val * mass[:, None], flags), 0, _sum_segment)
        tl.store(
            Y + dest[:, None] * width + col[None, :],
            sums / total[:, None],
            last[:, None] & (col[None, :] < width),
        )


@triton.jit(do_not_specialize=["T", "S", "L", "M", "P", "G"])
def _tile(
    Keys,
    Index,
    Length,
    Quota,
    Offset,
    K,
    V,
    N,
    Out,
    Raw,
    E,
    Pre,
    Yk,
    Yv,
    Yn,
    Ye,
    Ypre,
    M,
    P,
    G,
    FUSE: tl.constexpr,
    T,
    S,
    B: tl.constexpr,
    D: tl.constexpr,
    L,
):
    p = tl.program_id(0)
    i = tl.arange(0, B)
    length = tl.load(Length + p % T).to(tl.int32)
    m = tl.load(Quota + p % T).to(tl.int32) - 1
    start = tl.load(Offset + p % T)
    valid = i < length
    key = tl.load(Keys + p * S + i, valid, 0)
    packed = tl.sort(tl.where(valid, key * 256 + i, 2147483647))
    pos = tl.load(Index + p * S + (packed & 255), valid, 0)
    row = (p // T) * L + pos
    mass = tl.load(N + row).to(tl.float32)
    # Gather predecessor by its stable rank.
    prev = tl.gather(row, tl.maximum(i - 1, 0), axis=0)
    a = tl.load(N + prev).to(tl.float32)
    dk = tl.full((B,), 0.0, tl.float32)
    dv = tl.full((B,), 0.0, tl.float32)
    vv = tl.full((B,), 0.0, tl.float32)
    for block in tl.range(0, D, 8, loop_unroll_factor=1):
        j = block + tl.arange(0, 8)
        now = row[:, None] * D + j[None, :]
        old = prev[:, None] * D + j[None, :]
        k = tl.load(K + now).to(tl.float32) - tl.load(K + old).to(tl.float32)
        v = tl.load(V + now).to(tl.float32)
        delta = v - tl.load(V + old).to(tl.float32)
        dk += tl.sum(k * k, 1)
        dv += tl.sum(delta * delta, 1)
        vv += tl.sum(v * v, 1)
    rms = tl.sqrt(tl.sum(tl.where(valid, vv, 0.0), 0) / length)
    edge = valid & (i > 0)
    w = tl.where(
        edge,
        2.0 * mass * a / tl.maximum(mass + a, 1.0) * (rms * dk + tl.sqrt(dk * dv)),
        0.0,
    )
    avg = tl.sum(w, 0) / tl.maximum(length - 1, 1)
    rate = tl.where(
        edge, tl.exp(tl.log(tl.where(avg > 0, w + 1.0e-8 * avg, 1.0)) / 3.0), 0.0
    )
    high = 1.0 / tl.min(tl.where(edge, rate, 1.0e30), 0)
    low = 0.0
    for _ in tl.static_range(8):
        mid = (high + low) * 0.5
        small = tl.sum(tl.minimum(1.0, rate * mid), 0) < m
        high = tl.where(small, high, mid)
        low = tl.where(small, mid, low)
    left = tl.minimum(1.0, rate * low)
    diff = tl.minimum(1.0, rate * high) - left
    f = tl.minimum(
        1.0,
        tl.maximum(0.0, (m - tl.sum(left, 0)) / tl.maximum(tl.sum(diff, 0), 1.0e-30)),
    )
    acc = tl.cumsum((left + diff * f).to(tl.float64), 0)
    label = tl.minimum(m, (acc + 0.5).to(tl.int32))
    if FUSE:
        dest = (p // T) * M + start + label
        first = (
            (i == 0) | (tl.gather(label, tl.maximum(i - 1, 0), axis=0) != label)
        ).to(tl.int32)
        last = valid & (
            (i == length - 1)
            | (tl.gather(label, tl.minimum(i + 1, B - 1), axis=0) != label)
        )
        total, _ = tl.associative_scan((mass, first), 0, _sum_segment)
        tl.store(Yn + dest, total, last)
        _weighted(Raw, Yk, row, dest, mass, total, first, last, D, B)
        _weighted(V, Yv, row, dest, mass, total, first, last, D, B)
        _weighted(E, Ye, row, dest, mass, total, first, last, G, B)
        _weighted(Pre, Ypre, row, dest, mass, total, first, last, P, B)
    else:
        tl.store(Out + row, start + label, valid)


def split(keys, idx, length, quota, offset, k, v, n, state=None, m=0):
    h, tiles, size = idx.shape
    if not k.is_cuda or size > 256 or k.size(-1) % 8:
        raise ValueError("Triton requires CUDA, <=256 rows, D divisible by 8")
    if state is not None:
        out = type(state)(*(a.new_zeros(*a.shape[:-2], m, a.size(-1)) for a in state))
        extra = (
            None,
            state.k.contiguous(),
            state.e.contiguous(),
            state.pre.contiguous(),
            *out,
            m,
            state.pre.size(-1),
            state.e.size(-1),
            True,
        )
    else:
        out = torch.empty(k.shape[:-1], device=k.device, dtype=torch.long)
        extra = (out, *([None] * 8), 0, 0, 0, False)
    _tile[(h * tiles,)](
        keys.contiguous(),
        idx.contiguous(),
        length,
        quota,
        offset,
        k.contiguous(),
        v.contiguous(),
        n.contiguous(),
        *extra,
        tiles,
        size,
        triton.next_power_of_2(size),
        k.size(-1),
        k.size(-2),
    )
    return out
