"""Batched exchange scoring and ordered KV gather. No host reads."""

import torch as t
import triton
import triton.language as tl


@triton.jit
def _score(
    R,
    Z,
    RO,
    ZO,
    RI,
    ZI,
    OUT,
    C: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // (C * C)
    a = (row * C + pid // C % C) * P
    b = (row * C + pid % C) * P
    j = tl.arange(0, B)
    good = j < P * D
    num = (
        tl.load(R + row * P * D + j, good, 0.0)
        - tl.load(RO + a * D + j, good, 0.0)
        + tl.load(RI + b * D + j, good, 0.0)
    )
    den = (
        tl.load(Z + row * P + j // D, good, 1.0)
        - tl.load(ZO + a + j // D, good, 0.0)
        + tl.load(ZI + b + j // D, good, 0.0)
    )
    loss = tl.where(den > 1.0e-8, num * num / (den * den), float("inf"))
    tl.store(OUT + pid, tl.sum(loss, 0) / P)


def fused_score(r, z, ro, zo, ri, zi):
    rows, c, p, d = ro.shape
    out = t.empty((rows, c, c), device=r.device, dtype=t.float32)
    _score[(rows * c * c,)](
        *(x.contiguous() for x in (r, z, ro, zo, ri, zi)),
        out,
        c,
        p,
        d,
        triton.next_power_of_2(p * d),
    )
    return out


@triton.jit
def _pack(K, V, IDX, KO, VO, N: tl.constexpr, M: tl.constexpr, D: tl.constexpr):
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    row = tl.program_id(1)
    ix = tl.load(IDX + row * M + i, i < M, 0)
    j = tl.arange(0, D)
    source = (row * N + ix[:, None]) * D + j[None, :]
    dest = (row * M + i[:, None]) * D + j[None, :]
    tl.store(KO + dest, tl.load(K + source), i[:, None] < M)
    tl.store(VO + dest, tl.load(V + source), i[:, None] < M)


def pack(k, v, ids):
    rows, m = ids.shape
    n, d = k.shape[1:]
    a = k.new_empty(rows, m, d)
    b = t.empty_like(a)
    _pack[(triton.cdiv(m, 16), rows)](
        k.contiguous(), v.contiguous(), ids.contiguous(), a, b, n, m, d
    )
    return a, b


@triton.jit
def _best(S, USED, OLD, IDX, ACCEPT, C: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    pos = row * C * C + j
    used = tl.load(USED + pos, j < C * C, 1).to(tl.int1)
    scores = tl.load(S + pos, j < C * C, float("inf"))
    values = tl.where(used, float("inf"), scores)
    ix = tl.argmin(values, 0, tie_break_left=True)
    tl.store(IDX + row, ix)
    tl.store(ACCEPT + row, tl.min(values, 0) < tl.load(OLD + row))


def winner(scores, used, old):
    rows, c, _ = scores.shape
    idx = t.empty(rows, device=old.device, dtype=t.long)
    accept = t.empty_like(idx, dtype=t.bool)
    _best[(rows,)](scores, used, old, idx, accept, c, triton.next_power_of_2(c * c))
    return idx, accept
