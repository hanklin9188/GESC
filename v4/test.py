import torch as t
from transformers import LlamaConfig, LlamaForCausalLM
from .engine import choose, Projection, output_error
from v3.data import ROOT, read


@t.inference_mode()
def check():
    t.manual_seed(34)
    p = t.rand(10, 16, 96).softmax(-1)

    def loss(flag):
        ix = choose(p, 32, 4, 8, flag)
        assert (
            (ix.diff() > 0).all() and (ix[:, 3] == 3).all() and (ix[:, -8] == 88).all()
        )
        return (
            (1 - p.gather(2, ix[:, None].expand(-1, 16, -1)).sum(-1)).square().sum(-1)
        )

    assert (loss(True) <= loss(False) + 1e-5).all()
    values = t.randn(10, 96, 16)
    ids = [choose(p, 32, 4, 8, flag) for flag in (False, True)] + [
        choose(p, 32, 4, 8, values=values)
    ]
    errors = output_error(p, values, ids)
    for j, index in enumerate(ids):
        att = p.gather(2, index[:, None].expand(-1, 16, -1))
        y = (att / att.sum(-1, keepdim=True)) @ values.gather(
            1, index[..., None].expand(-1, -1, 16)
        )
        t.testing.assert_close(errors[:, j], (y - p @ values).square().sum(-1).mean(1))
    assert (errors[:, 2] <= errors[:, :2].amin(1) + 1e-5).all()
    net = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
            max_position_embeddings=256,
        )
    ).eval()
    c = read(ROOT / "v3/config.json") | dict(
        T=96, m=32, chunk=48, tail=8, window=8, reserve=8, triton=False, layers=2
    )
    ids = t.randint(128, (8, 96))
    for b in (1, 8):
        for name in ("full", "biased", "v3", "once", "v4", "direct", "half"):
            e = Projection(net, c, name, 13)
            for _ in range(2):
                e.reset()
                for h in e.ingest(ids[:b]):
                    pass
                e.freeze()
                if name == "full":
                    ref = h[:, -1:]
                elif name != "v3":
                    t.testing.assert_close(h[:, -1:], ref, atol=1e-5, rtol=1e-4)
                y = e.generate(net.lm_head(h[:, -1:]).argmax(-1), 13)[0]
                assert y.shape == (b, 13)
    print("PASS projection, causal prefill, B1/B8 and repack")


check()
