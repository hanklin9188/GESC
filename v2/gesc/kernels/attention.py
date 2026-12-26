"""Direct shared log-count GQA decode. Each program handles one Q head."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["L"])
def _decode(Q, K, V, Bias, Y, L, G: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    h = tl.program_id(0)
    r = h // G
    col = tl.arange(0, D)
    q = tl.load(Q + h * D + col).to(tl.float32)
    acc = tl.full((D,), 0.0, tl.float32)
    mx = -float("inf")
    z = 0.0
    for lo in range(0, L, B):
        i = lo + tl.arange(0, B)
        pos = (r * L + i[:, None]) * D + col[None, :]
        k = tl.load(K + pos, i[:, None] < L, 0.0).to(tl.float32)
        v = tl.load(V + pos, i[:, None] < L, 0.0).to(tl.float32)
        s = tl.sum(k * q[None, :], 1) * (1.0 / tl.sqrt(float(D))) + tl.load(
            Bias + r * L + i, i < L, -float("inf")
        )
        nxt = tl.maximum(mx, tl.max(s, 0))
        p = tl.exp(s - nxt)
        scale = tl.exp(mx - nxt)
        acc = scale * acc + tl.sum(p[:, None] * v, 0)
        z = scale * z + tl.sum(p, 0)
        mx = nxt
    tl.store(Y + h * D + col, acc / z)


def decode(q, k, v, bias):
    b, h, _, d = q.shape
    out = torch.empty_like(q.contiguous())
    _decode[(b * h,)](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        bias.contiguous(),
        out,
        k.size(2),
        h // k.size(1),
        d,
        32,
    )
    return out
