"""Static M+R decoding. A request owns its pages, no prefix sharing."""

import time

import torch as t
from torch.nn import functional as F

from .cache import CompactGraph, Pool, append, compact


def sync(device):
    if t.device(device).type == "cuda":
        t.cuda.synchronize(device)
    return time.perf_counter()


def rotate(x, c, s):
    a, b = x.chunk(2, -1)
    return x * c + t.cat((-b, a), -1) * s


def attend(q, k, v, n=None):
    Q, A = q.size(-2), k.size(-2)
    if q.is_cuda and n is None:
        from flash_attn import flash_attn_func

        return flash_attn_func(
            *(x.transpose(1, 2) for x in (q, k, v)), causal=Q > 1
        ).transpose(1, 2)
    log = (
        None
        if n is None
        else n.float().log().repeat_interleave(q.size(1) // k.size(1), 1).unsqueeze(-2)
    )
    parts = []
    block = max(1, min(Q, 16777216 // (q.size(0) * q.size(1) * A)))
    for i in range(0, Q, block):
        a = q[:, :, i : i + block]
        future = (
            t.arange(A, device=q.device)
            > t.arange(i, i + a.size(-2), device=q.device)[:, None] + A - Q
        )
        mask = q.new_zeros(future.shape, dtype=t.float32).masked_fill(future, -t.inf)
        parts.append(
            F.scaled_dot_product_attention(
                a, k, v, attn_mask=mask if log is None else mask + log, enable_gqa=True
            )
        )
    return t.cat(parts, 2)


class Pages:
    def __init__(self, pool, reserve, g, p):
        k, v, n = pool
        b, h, m, d = k.shape
        self.m = m
        self.k, self.v = [x.new_zeros(b, h, m + reserve, d) for x in (k, v)]
        self.count = n.new_zeros(b, h, m + reserve)
        self.log = k.new_full((b, h, m + reserve), -t.inf, dtype=t.float32)
        self.tailq = k.new_zeros(b, h * g, p, d)
        self.table = t.arange(m + reserve, device=k.device)
        self.load(pool)

    def load(self, pool):
        self.log.fill_(-t.inf)
        self.count.zero_()
        for a, x in zip((self.k, self.v, self.count), pool):
            a[:, :, : self.m].copy_(x)
        self.log[:, :, : self.m].copy_(pool.n.float().log())

    def bytes(self):
        return sum(x.nbytes for x in (self.k, self.v, self.log, self.count))

    def attention(self, q, k, v, step, method):
        ix = self.table.index_select(0, self.m + step)
        self.k.index_copy_(2, ix, k)
        self.v.index_copy_(2, ix, v)
        self.log.index_fill_(2, ix, 0.0)
        self.count.index_fill_(2, ix, 1)
        self.tailq.index_copy_(2, step % self.tailq.size(2), q)
        if q.is_cuda and method != "full":
            from .kernels.attention import decode

            return decode(q, self.k, self.v, self.log)
        bias = self.log.repeat_interleave(q.size(1) // self.k.size(1), 1)
        return F.scaled_dot_product_attention(
            q, self.k, self.v, attn_mask=bias.unsqueeze(2), enable_gqa=True
        )


class Engine:
    def __init__(self, model, opt, chunk=4096, reserve=128, mode="B", audit=False):
        self.model = model
        self.opt = opt
        self.mode = mode
        self.device = model.device
        self.chunk, self.reserve, self.audit = chunk, reserve, audit
        cfg = model.config
        if mode not in ("A", "B") or min(chunk, reserve, opt.w, opt.p) < 1:
            raise ValueError("invalid mode or length")
        if (
            cfg.model_type not in ("qwen3", "qwen2", "llama")
            or getattr(cfg, "use_sliding_window", False)
            or "dynamic" in str(getattr(cfg, "rope_scaling", None))
            or getattr(cfg, "attn_logit_softcapping", None)
        ):
            raise ValueError("unsupported attention geometry, use original model")
        self.g = cfg.num_attention_heads // cfg.num_key_value_heads
        self.d = (
            getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        )
        self.layers = model.model.layers
        self.pages = []
        self.workspaces = {}
        self.accelerate = False
        self.graph = None
        self.observer = None
        self.reset()

    def reset(self):
        self.hist = [None] * len(self.layers)
        self.recent = [None] * len(self.layers)
        self.position = 0
        self.records = []
        self.live = 0
        self.peak_payload = 0
        self.repack = 0
        self.repack_ms = 0.0
        self.capture_ms = 0.0
        self.compress_capture_ms = 0.0

    def start(self):
        if self.device.type == "cuda":
            ev = t.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def compress(self, x, q):
        if self.opt.method in ("full", "biased") or x.k.size(2) <= self.opt.m:
            return x
        start = self.start()
        if (
            self.accelerate
            and self.opt.method in ("dual", "key")
            and q.is_cuda
            and not self.audit
        ):
            q = q[:, :, -self.opt.w :]
            key = (x.k.shape, q.shape)
            if key not in self.workspaces:
                before = sync(self.device)
                self.workspaces[key] = CompactGraph(x, q, self.opt)
                self.compress_capture_ms += 1000 * (sync(self.device) - before)
            y, cut = self.workspaces[key](x, q)
        else:
            y, cut = compact(x, q, self.opt, audit=self.audit)
        stop = self.start()
        self.records.append((start, stop, cut))
        return y

    def stats(self):
        cuda = self.device.type == "cuda"
        ms = sum(
            a.elapsed_time(b) if cuda else 1000 * (b - a) for a, b, _ in self.records
        )
        cuts = [c for _, _, c in self.records if c is not None]
        row = {
            "compress_ms": ms,
            "recompact_ms": self.repack_ms,
            "recompactions": self.repack,
            "capture_ms": self.capture_ms,
            "compress_capture_ms": self.compress_capture_ms,
        }
        if cuts:
            u, l, r, d = [t.cat([c[j] for c in cuts]).float() for j in range(1, 5)]
            row.update(
                cost_upper=u.mean().item(),
                dual_lower=l.mean().item(),
                gap=(u - l).mean().item(),
                repair_steps=r.mean().item(),
                repair_rounds=d.mean().item(),
            )
        return row

    def layer(self, i, q, k, v, step=None):
        if step is not None:
            return self.pages[i].attention(q, k, v, step, self.opt.method)
        if self.observer:
            self.observer(i, q, k, v)
        self.active_layer = i
        old = self.hist[i]
        pool = append(old, k, v)
        self.peak_payload = max(self.peak_payload, self.live + pool.bytes())
        weighted = (
            old is not None
            and self.mode == "B"
            and self.position > getattr(self, "budgets", {}).get(i, self.opt.m)
            and self.opt.method not in ("full", "biased", "recent")
        )
        y = attend(q, pool.k, pool.v, pool.n if weighted else None)
        if self.mode == "B":
            pool = self.compress(pool, q)
        else:
            prev = self.recent[i]
            self.recent[i] = (q if prev is None else t.cat((prev, q), 2))[
                :, :, -self.opt.w :
            ].clone()
        self.hist[i] = pool
        self.live += pool.bytes() - (old.bytes() if old is not None else 0)
        return y

    def forward(self, ids, pos, step=None):
        if hasattr(self.model, "nano_forward"):
            return self.model.nano_forward(self, ids, pos, step)
        net = self.model.model
        x = net.embed_tokens(ids)
        c, s = net.rotary_emb(x, pos.view(1, -1))
        for i, layer in enumerate(self.layers):
            att = layer.self_attn
            u = layer.input_layernorm(x)
            q, k, v = [
                proj(u).view(*ids.shape, -1, self.d)
                for proj in (att.q_proj, att.k_proj, att.v_proj)
            ]
            if hasattr(att, "q_norm"):
                q, k = att.q_norm(q), att.k_norm(k)
            q, k = [rotate(a.transpose(1, 2), c[:, None], s[:, None]) for a in (q, k)]
            y = self.layer(i, q, k, v.transpose(1, 2), step)
            x = x + att.o_proj(y.transpose(1, 2).reshape(*ids.shape, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return net.norm(x)

    def ingest(self, ids):
        if ids.size(1) + self.position > self.model.config.max_position_embeddings:
            raise ValueError("model context exceeded")
        for part in ids.split(self.chunk, 1):
            pos = t.arange(
                self.position, self.position + part.size(1), device=self.device
            )
            out = self.forward(part, pos)
            self.position += part.size(1)
            yield out

    def freeze(self):
        for i, x in enumerate(self.hist):
            self.active_layer = i
            if self.mode == "A":
                x = self.compress(x, self.recent[i])
            if (
                not i
                and self.pages
                and (
                    self.pages[0].m != x.k.size(2)
                    or self.pages[0].k.size(0) != x.k.size(0)
                )
            ):
                self.pages = []
                self.graph = None
            if i == len(self.pages):
                self.pages.append(
                    Pages(x, self.reserve, self.g, min(self.opt.w, self.reserve))
                )
            else:
                self.pages[i].load(x)
            self.hist[i] = self.recent[i] = None
        self.step = t.zeros(1, device=self.device, dtype=t.long)
        self.absolute = t.full_like(self.step, self.position)
        self.filled = 0

    def recompact(self):
        if self.opt.method in ("full", "biased"):
            raise ValueError("full reference needs reserve >= decode length")
        before = sync(self.device)
        for self.active_layer, page in enumerate(self.pages):
            q = page.tailq.roll(-(self.reserve % page.tailq.size(2)), 2)
            pool = self.compress(Pool(page.k, page.v, page.count), q)
            if pool.k.size(2) != page.m:
                raise ValueError(
                    "cannot recompact a short bypass into a different static shape"
                )
            page.load(pool)
        self.step.zero_()
        self.filled = 0
        self.repack += 1
        self.repack_ms += 1000 * (sync(self.device) - before)

    def next_logits(self, token):
        if self.filled >= self.reserve:
            self.recompact()
        y = self.forward(token, self.absolute, self.step)
        self.absolute.add_(1)
        self.step.add_(1)
        self.filled += 1
        return self.model.lm_head(y)

    def generate(self, ids, steps, graph=False):
        if self.position + steps > self.model.config.max_position_embeddings:
            raise ValueError("decode exceeds context")
        if steps < 1:
            raise ValueError("output length")
        hit = bool(graph and self.graph is not None)
        if graph and not hit:
            before = sync(self.device)
            self.inp = ids.clone()
            self.static_step, self.static_pos = self.step, self.absolute

            def token_fn():
                hidden = self.forward(self.inp, self.static_pos, self.static_step)
                return self.model.lm_head(hidden).argmax(-1)

            stream = t.cuda.Stream()
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                for _ in range(3):
                    token_fn()
            t.cuda.current_stream().wait_stream(stream)
            self.graph = t.cuda.CUDAGraph()
            with t.cuda.graph(self.graph):
                self.next_id = token_fn()
            self.capture_ms = 1000 * (sync(self.device) - before)
        if graph:
            self.static_step.zero_()
            self.static_pos.fill_(self.position)
            self.step, self.absolute = self.static_step, self.static_pos
            self.inp.copy_(ids)
        tokens = [ids]
        for _ in range(steps - 1):
            if self.filled == self.reserve:
                self.recompact()
            if graph:
                self.graph.replay()
                tokens.append(self.next_id.clone())
                self.inp.copy_(self.next_id)
                self.step.add_(1)
                self.absolute.add_(1)
                self.filled += 1
            else:
                tokens.append(self.next_logits(tokens[-1]).argmax(-1))
        return t.cat(tokens, 1), hit
