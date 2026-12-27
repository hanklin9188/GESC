"""Llama fused projections and phase-dependent URTC weights on KVQuota pages."""

import math
from types import SimpleNamespace

import torch as t
from nanovllm.utils.context import reset_context, set_context
from phase2.precision import transform
from phase2.worker import ROOT, digest, fixed, read
from search.choose import stats
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from gesc.cache import Options, Pool
from gesc.engine import Engine, Pages, rotate


def fuse(module, dest, names):
    parts = [getattr(module, name) for name in names]
    assert all(x.bias is None for x in parts)
    w = t.cat([x.weight for x in parts])
    layer = nn.Linear(w.size(1), w.size(0), bias=False, device="meta")
    layer.weight = nn.Parameter(w, requires_grad=False)
    setattr(module, dest, layer)
    for name in names:
        delattr(module, name)


def prepare(model, plan):
    for l in model.model.layers:
        fuse(l.self_attn, "qkv_proj", ["q_proj", "k_proj", "v_proj"])
        fuse(l.mlp, "gate_up_proj", ["gate_proj", "up_proj"])
    return transform(model, plan)


class Llama(Engine):
    def forward(self, ids, pos, step=None):
        set_context(step is None)
        try:
            net = self.model.model
            x = net.embed_tokens(ids)
            c, s = net.rotary_emb(x, pos.view(1, -1))
            x = x.flatten(0, 1)
            h = self.model.config.num_key_value_heads * self.d
            for i, layer in enumerate(self.layers):
                a = layer.self_attn
                u = a.qkv_proj(layer.input_layernorm(x))
                q, k, v = [
                    z.reshape(*ids.shape, -1, self.d).transpose(1, 2)
                    for z in u.split([h * self.g, h, h], -1)
                ]
                y = self.layer(
                    i,
                    rotate(q, c[:, None], s[:, None]),
                    rotate(k, c[:, None], s[:, None]),
                    v,
                    step,
                )
                x = x + a.o_proj(y.transpose(1, 2).reshape_as(x))
                m = layer.mlp
                gate, up = m.gate_up_proj(layer.post_attention_layernorm(x)).chunk(
                    2, -1
                )
                x = x + m.down_proj(m.act_fn(gate) * up)
            return net.norm(x.view(*ids.shape, -1))
        finally:
            reset_context()

    def layer(self, i, q, k, v, step=None):
        y = super().layer(i, q, k, v, step)
        if (
            step is None
            and getattr(self, "stream_prefill", False)
            and self.position + q.size(2) == self.prompt_length
        ):
            pool = self.hist[i]
            if self.mode == "A":
                pool = self.compress(pool, self.recent[i])
            if i == len(self.pages):
                expanded = Pool(*(a.expand(self.batch, -1, *a.shape[2:]) for a in pool))
                self.pages.append(
                    Pages(expanded, self.reserve, self.g, min(self.opt.w, self.reserve))
                )
            page = self.pages[i]
            j = self.row
            page.log[j].fill_(-t.inf)
            page.count[j].zero_()
            for dst, src in zip((page.k, page.v, page.count), pool):
                dst[j, :, : page.m].copy_(src[0])
            page.log[j, :, : page.m].copy_(pool.n[0].float().log())
            self.hist[i] = self.recent[i] = None
        return y

    def batch_begin(self, ids):
        # Bound peak memory by writing each completed layer into the final
        # decode allocation. Only a single prompt needs temporary history.
        self.batch, self.prompt_length = ids.shape
        self.stream_prefill = True
        logits = []
        for self.row, one in enumerate(ids.split(1)):
            self.reset()
            for hidden in self.ingest(one):
                pass
            logits.append(self.model.lm_head(hidden[:, -1].contiguous()))
        self.stream_prefill = False
        self.step = t.zeros(1, device=self.device, dtype=t.long)
        self.absolute = t.full_like(self.step, self.position)
        self.filled = 0
        return t.cat(logits)

    def begin(self, ids):
        self.reset()
        for hidden in self.ingest(ids):
            pass
        logits = self.model.lm_head(hidden[:, -1].contiguous())
        self.freeze()
        return logits

    def advance(self, token):
        x = self.forward(token, self.absolute, self.step)
        self.step.add_(1)
        self.absolute.add_(1)
        return self.model.lm_head(x[:, 0])


class Stream:
    """Same host-visible per-token boundary as phase2.worker.fixed."""

    def __init__(self, engine):
        self.engine = engine
        self.graph = None

    def reset(self):
        self.prompts = []
        self.first = True

    def submit(self, i, prompt, length):
        assert i == len(self.prompts) and len(prompt) == 8064 and length == 128
        self.prompts.append(prompt)

    def step(self):
        e = self.engine
        if self.first:
            self.first = False
            first = e.batch_begin(t.tensor(self.prompts, device=e.device)).argmax(
                -1, keepdim=True
            )
            if self.graph is None:
                self.token = first.clone()
                self.pos, self.ix = e.absolute, e.step

                def advance():
                    self.token.copy_(e.advance(self.token).argmax(-1, keepdim=True))

                stream = t.cuda.Stream()
                stream.wait_stream(t.cuda.current_stream())
                with t.cuda.stream(stream):
                    for _ in range(3):
                        advance()
                t.cuda.current_stream().wait_stream(stream)
                self.graph = t.cuda.CUDAGraph()
                with t.cuda.graph(self.graph):
                    advance()
                # Discard cache writes from capture warmup.
                for p in e.pages:
                    p.log[:, :, p.m :].fill_(-t.inf)
                    p.count[:, :, p.m :].zero_()
            self.pos.fill_(8064)
            self.ix.zero_()
            self.token.copy_(first)
        else:
            self.graph.replay()
        return list(enumerate(self.token[:, 0].tolist()))


def teacher(adapter, prompt, gold):
    e = adapter.engine
    ids = t.tensor([prompt + gold], device=e.device)
    scores = [e.begin(ids[:, : len(prompt)])]
    for j in range(len(prompt), ids.size(1) - 1):
        scores.append(e.advance(ids[:, j : j + 1]))
    return t.cat(scores).float().log_softmax(-1).cpu()


def quality(engine, model_path, data, split, b):
    from evaluation import worker

    adapter = SimpleNamespace(
        engine=engine,
        e=SimpleNamespace(
            tokenizer=AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        ),
    )
    folder = ROOT / f"teacher-{split}-{b}"
    ref = read(folder / "reference.json")[0]
    windows, hits = [], []
    from unittest.mock import patch

    with patch.object(worker, "teacher", teacher):
        for i in range(8):
            d = data[8192 * i : 8192 * (i + 1)]
            gold = d[8064:]
            sig, x = t.load(
                folder / f"standard{i}.pt", map_location="cpu", weights_only=True
            )
            assert sig == digest(d)
            y = teacher(adapter, d[:8064], gold)
            if not t.isfinite(y).all():
                raise FloatingPointError("nonfinite logits")
            windows.append(
                [
                    -y[range(128), gold].mean().item(),
                    (x.exp() * (x - y)).sum(1).mean().item(),
                    (x.argmax(1) == y.argmax(1)).float().mean().item(),
                ]
            )
            hits.append(worker.needle(adapter, d, i))
    nll, kl, agreement = [sum(v) / 8 for v in zip(*windows)]
    result = dict(
        windows=windows, hits=hits, ppl=math.exp(nll), kl=kl, agreement=agreement
    )
    result.update(stats(result, ref))
    return result


@t.inference_mode()
def measure(job):
    t.manual_seed(17)
    b, split = job["batch"], job["split"]
    path = read(ROOT / "protocol.json")["model"]
    data = read(ROOT / (split + ".ids"))
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=t.bfloat16, local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    manifest = prepare(model, job["weights"])
    opt = Options(**job["cache"]["options"])

    def create():
        e = Llama(model, opt, 4096, 128, job["cache"]["mode"])
        e.accelerate = True
        return e

    stream = Stream(create())
    t.cuda.empty_cache()
    t.cuda.reset_peak_memory_stats()
    runs = fixed(stream, b, data, 8064, 128, 2, 5)
    peak = t.cuda.max_memory_allocated() / 2**20
    manifest["kv_mib"] = sum(p.bytes() for p in stream.engine.pages) / 2**20
    del stream
    import gc

    gc.collect()
    t.cuda.empty_cache()
    q = quality(create(), path, data, split, b)
    return dict(
        inputs=digest(data[: 8064 * b]),
        runs=runs,
        quality=[q],
        peak_mib=peak,
        manifest=manifest,
    )
