"""Binary interval trees. No padded leaves. Node numbers increase by height."""

from functools import lru_cache

import torch as t


class Tree:
    def __init__(self, n, device, tile=0, shift=0):
        if n < 1 or tile < 0 or not 0 <= shift < max(1, tile):
            raise ValueError("invalid tree")
        self.n = n
        groups = {}

        def build(l, r, ends=None):
            i, j = (l, r) if ends is None else (ends[l], ends[r])
            if r - l == 1:
                if ends is not None:
                    return build(i, j)
                return 0, (i, j)
            h = (l + r) // 2
            a, x = build(l, h, ends)
            b, y = build(h, r, ends)
            level = max(a, b) + 1
            groups.setdefault(level, []).append(((i, j), x, y))
            return level, (i, j)

        if tile:
            ends = [0, *range(shift or tile, n, tile), n]
            build(0, len(ends) - 1, ends)
        else:
            build(0, n)
        ids = {(i, i + 1): i for i in range(n)}
        kids = [(i, i) for i in range(n)]
        self.levels = []
        for level in sorted(groups):
            start = len(ids)
            for u, x, y in groups[level]:
                ids[u] = len(ids)
                kids.append((ids[x], ids[y]))
            self.levels.append((start, len(ids)))
        self.nodes = list(ids)
        self.kids = kids
        self.height = len(self.levels)
        self.bounds = t.tensor(self.nodes, device=device).T.contiguous()
        self.children = t.tensor(kids, device=device).T.contiguous()
        self.left, self.right = self.children
        self.start, self.end = self.bounds
        self.index = t.arange(2 * n - 1, device=device)
        self.order = self.start.argsort(stable=True)
        assert len(ids) == 2 * n - 1


@lru_cache(maxsize=64)
def tree(n, device="cpu", tile=0, shift=0):
    return Tree(n, device, tile, shift)


def local_order(k, width=16):
    """Local key similarity routing by projection on a tile anchor."""
    import torch.nn.functional as F

    x = F.normalize(k.float(), dim=-1)
    L = x.size(1)
    anchor = x[:, t.arange(L, device=k.device) // width * width]
    rank = (x * anchor).sum(-1)
    return (4 * (t.arange(L, device=k.device) // width) - rank).argsort(stable=True)


def gather(x, idx):
    return x.gather(
        1, idx if x.ndim == 2 else idx[..., None].expand(-1, -1, x.size(-1))
    )
