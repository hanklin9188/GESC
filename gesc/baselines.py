"""Local reference variants. No claims of parity with external implementations."""

from typing import NamedTuple

import torch as t
import torch.nn.functional as F

from .cache import State, merge
from .partition import gather


def select(q, k, v, m, w, method):
    b, h, n, d = k.shape
    if n <= m:
        return k, v
    if method == "merge-ref":
        sim = F.cosine_similarity(
            k[..., 1:-w, :].float(), k[..., : -w - 1, :].float(), dim=-1
        )
        cuts = t.zeros_like(sim, dtype=t.long)
        cuts.scatter_(-1, sim.topk(m - w - 1, largest=False).indices, 1)
        ids = F.pad(cuts.cumsum(-1), (1, 0))
        mass = t.ones_like(k[..., :-w, :1], dtype=t.float32)
        merged = merge(
            State(k[..., :-w, :], v[..., :-w, :], mass, mass, mass), ids, m - w
        )
        return tuple(t.cat((x, y[..., -w:, :]), -2) for x, y in zip(merged[:2], (k, v)))
    last = min(w, q.size(-2))
    scores = q[..., -last:, :].reshape(b, h, -1, d) @ k.transpose(-2, -1) * d**-0.5
    mask = (
        t.arange(n, device=q.device) > t.arange(n - last, n, device=q.device)[:, None]
    )
    scores = scores.view(b, h, -1, last, n).float().masked_fill(mask, -t.inf)
    votes = scores.softmax(-1)[..., :-w].sum((2, 3))
    smoothed = F.avg_pool1d(votes, 5, 1, 2)
    ids = smoothed.topk(m - w).indices.sort().values
    return tuple(t.cat((gather(x, ids), x[..., -w:, :]), -2) for x in (k, v))


class Packed(NamedTuple):
    payload: t.Tensor
    scale: t.Tensor
    zero: t.Tensor
    bits: int
    channel: bool
    original: int

    def bytes(self):
        return sum(x.nbytes for x in self[:3])

    def unpack(self, dtype):
        q = self.payload
        if self.bits < 8:
            q = t.stack(
                [(q >> j) & ((1 << self.bits) - 1) for j in range(0, 8, self.bits)], -1
            ).flatten(-2)
        x = q.float().reshape(*self.scale.shape[:-1], -1) * self.scale + self.zero
        x = x.flatten(-2).to(dtype)
        x = x[..., : self.original]
        return x.transpose(-2, -1) if self.channel else x


def pack(x, kind, channel=False):
    x = x.transpose(-2, -1) if channel else x
    bits = {"int2": 2, "int4": 4, "int8": 8, "fp8": 8}[kind]
    original = x.size(-1)
    if bits < 8:
        group = 32
        x = F.pad(x, (0, (-original) % group))
        a = x.float().unflatten(-1, (-1, group))
        zero = a.amin(-1, True)
        scale = ((a.amax(-1, True) - zero) / (2**bits - 1)).clamp_min(1e-12)
        q = ((a - zero) / scale).round().clamp(0, 2**bits - 1).byte().flatten(-2)
        payload = sum(q[..., j :: 8 // bits] << (j * bits) for j in range(8 // bits))
    else:
        a = x.float().unsqueeze(-2)
        scale = a.abs().amax(-1, True).clamp_min(1e-12) / (
            448 if kind == "fp8" else 127
        )
        zero = a.new_zeros(())
        q = a / scale
        payload = (
            q.to(t.float8_e4m3fn) if kind == "fp8" else q.round().to(t.int8)
        ).squeeze(-2)
    return Packed(payload, scale, zero, bits, channel, original)
