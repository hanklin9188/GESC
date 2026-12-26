"""CPU pilot only. Project real first-layer Llama inputs and test unseen probes."""

import json
import torch as t
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from gesc.engine import rotate
from .run import cfg, docs, model
from .engine import choose, output_error
from .common import OUT, write
from v3.selection import probes


@t.inference_mode()
def audit():
    config = AutoConfig.from_pretrained(model, local_files_only=True)
    mapping = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def weight(name, ids=None):
        with safe_open(model / mapping[name], framework="pt", device="cpu") as f:
            a = f.get_tensor(name)
            return (a if ids is None else a[ids]).float()

    prefix = "model.layers.0."
    norm = weight(prefix + "input_layernorm.weight")
    ws = [weight(prefix + "self_attn." + k + "_proj.weight") for k in "qkv"]
    rope = LlamaRotaryEmbedding(config)
    d = config.hidden_size // config.num_attention_heads
    h = config.num_key_value_heads
    n = cfg["T"]
    rows = []
    for key, doc in docs.items():
        if not key.startswith("pilot-"):
            continue
        x = weight("model.embed_tokens.weight", t.tensor(doc[:n]))
        x = x * t.rsqrt(x.square().mean(-1, keepdim=True) + config.rms_norm_eps) * norm
        c, s = rope(x[None], t.arange(n)[None])
        q, k, v = [
            (a @ w.T).view(len(a), -1, d).transpose(0, 1)
            for a, w in zip((x[-64:], x, x), ws)
        ]
        k = rotate(k, c, s)
        q = rotate(q, c[:, -64:], s[:, -64:]).reshape(h, -1, 64, d)
        dense = probes(q, k, 64, 64, False, 0.0).view(h, -1, 64, n)
        observed = t.linspace(0, 63, 16).round().long()
        mask = t.ones(64, dtype=t.bool)
        mask[observed] = False
        p = dense[:, :, observed].flatten(1, 2)
        unseen = dense[:, :, mask].flatten(1, 2)
        args = (p, cfg["m"], cfg["sink"], cfg["tail"])
        choices = [choose(*args, False), choose(*args), choose(*args, values=v)]
        a = output_error(p, v, choices)
        b = output_error(unseen, v, choices)
        assert (a[:, 2] <= a[:, :2].amin(1) + 1e-5).all()
        rows.append(dict(probes=a.mean(0).tolist(), heldout=b.mean(0).tolist()))
    if not rows:
        raise ValueError("No pilot documents")
    rec = dict(
        layer=0,
        precision="fp32",
        arms=["once", "v4", "direct"],
        documents=len(rows),
        rows=rows,
    )
    for name in ["probes", "heldout"]:
        rec[name] = t.tensor([r[name] for r in rows]).mean(0).tolist()
    print(rec["documents"], rec["probes"], rec["heldout"])
    write(OUT / "probe-audit.json", rec)


if __name__ == "__main__":
    audit()
