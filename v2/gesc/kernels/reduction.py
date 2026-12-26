"""Simultaneous vector centroid and shifted scalar score reduction by tree level."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _small(u):
    return tl.where(
        tl.abs(u) < 0.01, u * u * (0.5 + u * (1 / 6 + u / 24)), libdevice.expm1(u) - u
    )


@triton.jit(do_not_specialize=["start", "U", "P"])
def _reduce(
    L, R, N, S, V, Z, D, Local, C, start, U, P, eta, B: tl.constexpr, H: tl.constexpr
):
    h = tl.program_id(1)
    u = start + tl.program_id(0)
    a = tl.load(L + u) + h * U
    b = tl.load(R + u) + h * U
    i = h * U + u
    x = tl.load(N + a)
    y = tl.load(N + b)
    n = x + y
    tl.store(N + i, n)
    j = tl.arange(0, B)
    va = tl.load(V + a * B + j)
    vb = tl.load(V + b * B + j)
    tl.store(V + i * B + j, vb + x / n * (va - vb))
    dist = tl.sqrt(tl.sum((va - vb) * (va - vb), 0))
    p = tl.arange(0, H)
    sa = tl.load(S + a * P + p, p < P, 0.0)
    sb = tl.load(S + b * P + p, p < P, 0.0)
    s = sa - y / n * (sa - sb)
    tl.store(S + i * P + p, s, p < P)
    delta = sa - sb
    small = tl.maximum(-0.5, tl.minimum(0.5, delta))
    local = tl.exp(s) * (x * _small(y / n * small) + y * _small(-x / n * small))
    dz = tl.where(
        tl.abs(delta) < 0.5, local, x * tl.exp(sa) + y * tl.exp(sb) - n * tl.exp(s)
    )
    dz = tl.where(dz < -3.82e-6 * n, float("nan"), tl.maximum(dz, 0.0))
    mix = (
        dist
        * x
        * (y / n)
        * tl.exp(tl.maximum(sa, sb))
        * (-libdevice.expm1(-tl.abs(delta)))
    )
    z = tl.load(Z + h * P + p, p < P, 1.0)
    ell = tl.where(p < P, (tl.load(D + h) * dz + mix) / z, 0.0)
    v = (1.0 - eta) * tl.sum(ell, 0) / P + eta * tl.max(ell, 0)
    tl.store(Local + i, v)
    tl.store(C + i, tl.load(C + a) + tl.load(C + b) + v)


def reduce(tree, N, S, V, z, D, local, total, eta):
    r, u, p = S.shape
    for start, end in tree.levels:
        _reduce[(end - start, r)](
            tree.left,
            tree.right,
            N,
            S,
            V,
            z,
            D,
            local,
            total,
            start,
            u,
            p,
            float(eta),
            V.size(-1),
            triton.next_power_of_2(p),
            num_warps=2,
        )
