"""White-box inference for HF Llama, Qwen2 and Qwen3. Equal-length batches."""

import time

import torch as t

from .attention import attend
from .baselines import Packed, pack, select
from .cache import Cache
from .metric import allocate, root, spin


def rotate(x, c, s):
    a, b = x.chunk(2, -1)
    return x * c + t.cat((-b, a), -1) * s


def sync(device):
    if device.type == "cuda":
        t.cuda.synchronize(device)
    return time.perf_counter()


class Engine:
    def __init__(self, model, method, budget, window, chunk, backend="sdpa", tile=256):
        self.net = model.model
        self.head = model.lm_head
        cfg = model.config
        if cfg.model_type not in ("llama", "qwen2", "qwen3") or getattr(
            cfg, "use_sliding_window", False
        ):
            raise ValueError("requires dense Llama, Qwen2 or Qwen3")
        self.device = model.device
        self.dtype = model.dtype
        self.method, self.budget, self.window, self.chunk, self.backend, self.tile = (
            method,
            budget,
            window,
            chunk,
            backend,
            tile,
        )
        self.omega = self.net.rotary_emb.inv_freq
        self.h = cfg.num_key_value_heads
        self.d = self.omega.numel() * 2
        self.g = cfg.num_attention_heads // self.h
        self.layers = self.net.layers
        self.tau = (cfg.rope_scaling or {}).get(
            "original_max_position_embeddings", cfg.max_position_embeddings
        )
        self.simple = method in (
            "full",
            "snap-ref",
            "pyramid-ref",
            "merge-ref",
            "kivi2-ref",
            "kivi4-ref",
        )
        self.metrics = [] if self.simple else self.metric(self.tau)
        L = len(self.layers)
        self.ms = [budget] * L
        if method == "pyramid-ref" and L > 1:
            for i in range(L // 2):
                delta = int((budget - window - 1) * (1 - 2 * i / (L - 1)) * 0.75)
                self.ms[i] += delta
                self.ms[-1 - i] -= delta
        elif not self.simple and method != "uniform":
            self.ms = allocate(
                self.metrics,
                budget * L,
                max(
                    window
                    + (4 if method == "sink4" else 0)
                    + max(1, (chunk + tile - 2) // (tile - 1)),
                    budget // 2,
                ),
                2 * budget,
            )
        self.high = int((self.omega > 3.14159265 / (2 * window)).sum())
        self.graph = None
        self.reset()

    def metric(self, tau):
        return [
            spin(
                l.self_attn.q_proj.weight,
                l.input_layernorm.weight,
                self.omega,
                self.h,
                tau,
                getattr(getattr(l.self_attn, "q_norm", None), "weight", None),
                self.method,
            )
            for l in self.layers
        ]

    def reset(self):
        self.caches = [
            Cache(g, self.omega, m, self.window, self.method, self.tile, self.high)
            for g, m in zip(self.metrics, self.ms)
        ]
        self.history = [None] * len(self.layers)
        self.live = [0] * len(self.layers)
        self.seen = 0
        self.peak = 0
        self.events = []
        self.decode_slots = []
        self.tax = 0.0
        self.probe = None

    def begin(self):
        if self.device.type == "cuda":
            ev = t.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def end(self, start):
        if self.device.type == "cuda":
            self.events.append((start, self.begin()))
        else:
            self.tax += time.perf_counter() - start

    def cost(self):
        return self.tax * 1000 + sum(a.elapsed_time(b) for a, b in self.events)

    def forward(self, ids, pos, step=None, all_logits=False):
        x = self.net.embed_tokens(ids)
        b, q_len = ids.shape
        cos, sin = self.net.rotary_emb(x, pos.view(1, -1))
        c, s = cos[:, None], sin[:, None]
        if step is None and self.method == "finite":
            for cache, g in zip(self.caches, self.metric(self.seen + q_len)):
                cache.g, cache.l = g, root(g)
        for i, layer in enumerate(self.layers):
            att = layer.self_attn
            u = layer.input_layernorm(x)
            q, k, v = [
                proj(u).view(b, q_len, -1, self.d)
                for proj in (att.q_proj, att.k_proj, att.v_proj)
            ]
            if hasattr(att, "q_norm"):
                q, k = att.q_norm(q), att.k_norm(k)
            pre = k.transpose(1, 2)
            q, k, v = (
                rotate(q.transpose(1, 2), c, s),
                rotate(pre, c, s),
                v.transpose(1, 2),
            )
            if step is None:
                if self.probe is not None:
                    self.probe(i, q, k, v, pre)
                y = self.prefill_layer(i, q, k, v, pre)
            else:
                y = self.decode_layer(i, q, k, v, step)
            x = x + att.o_proj(y.transpose(1, 2).reshape(b, q_len, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        if all_logits == "hidden":
            return self.net.norm(x)
        return self.head(self.net.norm(x if all_logits else x[:, -1:]))

    def prefill_layer(self, i, q, k, v, pre):
        m = self.ms[i]
        exact = self.simple or self.method == "posthoc"
        cache = None if self.simple else self.caches[i]
        bypass = not exact and self.seen <= m
        old = self.history[i] if exact or bypass else cache.state
        beta = None
        if old is None:
            K, V = k, v
        else:
            K, V = t.cat((old[0], k), -2), t.cat((old[1], v), -2)
            if bypass or self.method == "posthoc":
                pre = t.cat((old[2], pre), -2)
            if not exact and self.seen > m:
                from .cache import bias

                start = self.begin()
                beta = t.nn.functional.pad(
                    bias(old, cache.g, self.method).to(q.dtype), (0, k.size(-2))
                )
                self.end(start)
        live = sum(self.live)
        self.peak = max(self.peak, live + K.nbytes + V.nbytes)
        y = attend(q, K, V, beta, self.backend)
        start = self.begin()
        if bypass and K.size(-2) <= m:
            self.history[i] = (K, V, pre)
            self.live[i] = sum(a.nbytes for a in self.history[i])
            self.peak = max(self.peak, sum(self.live))
            return y
        if exact:
            if self.method in ("snap-ref", "pyramid-ref", "merge-ref"):
                K, V = select(q, K, V, m, self.window, self.method)
            self.history[i] = (
                (K.contiguous(), V.contiguous(), pre.contiguous())
                if self.method == "posthoc"
                else (K.contiguous(), V.contiguous())
            )
            self.live[i] = sum(a.nbytes for a in self.history[i])
        else:
            if bypass:
                cache.push(K, V, pre)
                self.history[i] = None
            else:
                cache.push(k, v, pre)
            self.live[i] = cache.state.bytes()
        self.peak = max(self.peak, sum(self.live))
        if self.method != "full":
            self.end(start)
        return y

    def ingest(self, ids, all_logits=False):
        for part in ids.split(self.chunk, 1):
            pos = t.arange(self.seen, self.seen + part.size(-1), device=ids.device)
            y = self.forward(part, pos, all_logits=all_logits)
            self.seen += part.size(-1)
            yield y

    def freeze(self, steps):
        # Destructive transition. Keep moments until all turns have arrived.
        start = self.begin()
        self.decode_slots = []
        self.empty = self.slots = 0
        for i in range(len(self.layers)):
            beta = None
            if self.simple or (self.seen <= self.ms[i] and self.method != "posthoc"):
                k, v = self.history[i][:2]
            else:
                cache = self.caches[i]
                if self.method == "posthoc":
                    cache.push(*self.history[i])
                    self.peak = max(self.peak, sum(self.live) + cache.state.bytes())
                k, v, beta = cache.read()
                beta = beta.to(k.dtype)
                self.empty = self.empty + cache.empty
                self.slots += cache.slots
                cache.state = None
            self.history[i] = None
            B, H, N, D = k.shape
            kind = {
                "int8": "int8",
                "fp8": "fp8",
                "kivi2-ref": "int2",
                "kivi4-ref": "int4",
            }.get(self.method)
            if kind and (self.simple or self.seen > self.ms[i]):
                k, v = pack(k, kind, kind in ("int2", "int4")), pack(v, kind)
            # Static decode suffix. Absolute RoPE position is independent of retained length.
            tail = t.zeros(B, H, steps, D, device=self.device, dtype=self.dtype)
            self.decode_slots.append((k, v, beta, tail, tail.clone()))
        if self.method != "full":
            self.end(start)
        self.decode_bytes = sum(
            a.bytes() if isinstance(a, Packed) else a.nbytes
            for row in self.decode_slots
            for a in row
            if a is not None
        )

    def decode_layer(self, i, q, k, v, step):
        K, V, beta, tk, tv = self.decode_slots[i]
        if isinstance(K, Packed):
            K, V = K.unpack(q.dtype), V.unpack(q.dtype)
        tk.index_copy_(2, step, k)
        tv.index_copy_(2, step, v)
        if beta is None:
            beta = q.new_zeros(q.size(0), q.size(1), K.size(-2))
        mask = q.new_zeros(tk.size(-2)).masked_fill(
            t.arange(tk.size(-2), device=q.device) > step, -t.inf
        )
        scores = t.cat((beta, mask.expand(*beta.shape[:2], -1)), -1)
        return attend(q, t.cat((K, tk), 2), t.cat((V, tv), 2), scores, self.backend)

    def decode(self, token, steps, graph=False):
        if not graph:
            out = [token]
            for j in range(steps):
                step = t.tensor([j], device=self.device)
                token = self.forward(token, self.seen + step, step).argmax(-1)
                out.append(token)
            return t.cat(out, 1), 0
        if self.device.type != "cuda":
            raise ValueError("graph requires CUDA")
        signature = (
            token.shape,
            self.seen,
            steps,
            tuple(
                tuple(
                    x.payload.shape
                    if isinstance(x, Packed)
                    else x.shape
                    if x is not None
                    else None
                    for x in row
                )
                for row in self.decode_slots
            ),
        )
        hit = self.graph is not None and signature == self.signature
        if hit:
            for old, new in zip(self.static, self.decode_slots):
                for dst, src in zip(old, new):
                    if isinstance(dst, Packed):
                        for a, b in zip(dst[:3], src[:3]):
                            a.copy_(b)
                    elif dst is not None:
                        dst.copy_(src)
            self.decode_slots = self.static
        else:
            self.static = self.decode_slots
            self.signature = signature
            self.inp = token.clone()
            self.step = t.zeros(1, dtype=t.long, device=self.device)

            def run():
                return self.forward(self.inp, self.seen + self.step, self.step).argmax(
                    -1
                )

            stream = t.cuda.Stream()
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                for _ in range(3):
                    run()
            t.cuda.current_stream().wait_stream(stream)
            self.graph = t.cuda.CUDAGraph()
            with t.cuda.graph(self.graph):
                self.next = run()
        self.inp.copy_(token)
        self.step.zero_()
        out = [token]
        for _ in range(steps):
            self.graph.replay()
            out.append(self.next.clone())
            self.inp.copy_(self.next)
            self.step.add_(1)
        return t.cat(out, 1), int(hit)
