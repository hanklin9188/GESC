"""Mode B, one prompt at a time into persistent pages, one eight-row decode."""
import torch as t
from gesc.cache import Pool
from gesc.engine import Pages, attend
from v3.engine import V3


class Bounded(V3):
    def layer(self, i, q, k, v, step=None):
        if step is not None or self.opt.method not in ("full", "biased"):
            return super().layer(i, q, k, v, step)
        if i == len(self.pages):
            # Broadcast a single entry for shape initialization only.
            shape = (self.batch, k.size(1), self.cfg["T"])
            a = k[:, :, :1].expand(*shape, k.size(-1))
            n = t.ones(1, dtype=t.int32, device=k.device).expand(shape)
            self.pages.append(Pages(Pool(a, a, n), self.reserve, self.g,
                                    min(self.opt.w, self.reserve)))
        p = self.pages[i]
        end = self.position + k.size(2)
        keys, values = (x[self.row:self.row+1, :, :end] for x in (p.k, p.v))
        keys[:, :, self.position:].copy_(k)
        values[:, :, self.position:].copy_(v)
        return attend(q, keys, values)

    def compress(self, x, q):
        if x.k.size(0) == 1:
            return super().compress(x, q)
        # Repack each sequence independently at the reserve boundary.
        parts = []
        for j in range(x.k.size(0)):
            row = Pool(*(a[j:j+1] for a in x))
            parts.append(super().compress(row, q[j:j+1]))
        return Pool(*(t.cat(fields) for fields in zip(*parts)))

    def ingest(self, ids):
        if self.mode != "B" or ids.shape != (8, self.cfg["T"]) or self.position:
            raise ValueError("Expected reset Mode B with eight full prompts")
        self.batch = ids.size(0)
        last = []
        for page in self.pages:
            page.log[:, :, page.m:].fill_(-t.inf)
            page.count[:, :, page.m:].zero_()
        for self.row, prompt in enumerate(ids.split(1)):
            self.position = self.live = 0
            for hidden in super().ingest(prompt):
                pass
            last.append(hidden[:, -1:].clone())
            del hidden
            for i, pool in enumerate(self.hist):
                if pool is None:
                    continue
                if i == len(self.pages):
                    template = Pool(*(x.expand(self.batch, *x.shape[1:]) for x in pool))
                    self.pages.append(Pages(template, self.reserve, self.g,
                                            min(self.opt.w, self.reserve)))
                p = self.pages[i]
                for dest, src in zip((p.k, p.v, p.count), pool):
                    dest[self.row:self.row+1, :, :p.m].copy_(src)
                p.log[self.row:self.row+1, :, :p.m].copy_(pool.n.float().log())
                self.hist[i] = None
        self.peak_payload = max(self.peak_payload, sum(p.bytes() for p in self.pages))
        yield t.cat(last)

    def freeze(self):
        self.step = t.zeros(1, device=self.device, dtype=t.long)
        self.absolute = t.full_like(self.step, self.position)
        self.filled = 0
