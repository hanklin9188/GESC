import unittest

import torch as t

from gesc.baselines import pack
from gesc.cache import Cache, State, bias, merge
from gesc.engine import Engine
from gesc.metric import allocate, energy, root, spin
from gesc.partition import bennett, partition


def tiny(kind="llama"):
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.for_model(
        kind,
        vocab_size=128,
        hidden_size=64,
        head_dim=16,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
    )
    return AutoModelForCausalLM.from_config(cfg).eval()


class TestCore(unittest.TestCase):
    def setUp(self):
        t.manual_seed(12)
        self.x = t.randn(2, 2, 37, 16)
        self.o = t.logspace(0, -4, 8)
        self.g = spin(t.randn(64, 64), t.ones(64), self.o, 2, 4096)

    def test_metric(self):
        p, r, q = root(self.g).unbind(-1)
        t.testing.assert_close(
            t.stack([p * p + r * r, (p + q) * r, q * q + r * r], -1), self.g.mean(1)
        )
        self.assertEqual(
            sum(allocate([self.g, self.g * 2, self.g * 0], 100, 8, 50)), 100
        )

    def test_merge(self):
        x = self.x
        s = State(x, x, t.ones_like(x[..., :1]), energy(x, self.g), x)
        group = t.arange(37).expand(x.shape[:-1]) % 6
        a = merge(s, group, 6)
        b = merge(a, t.arange(6).expand(a.n.shape[:-1]) % 2, 2)
        for y, z in zip(b, merge(s, group % 2, 2)):
            t.testing.assert_close(y, z)
        t.testing.assert_close(
            b.e[..., 0, :] - energy(b.k, self.g)[..., 0, :],
            energy(x[..., ::2, :] - b.k[..., :1, :], self.g).mean(-2),
        )
        self.assertTrue(t.isfinite(bias(b, self.g)).all())

    def test_tiles(self):
        for n in [2, 17, 255, 256, 257, 513, 8192]:
            for m in set([(n + 255) // 256, n // 2, n - 1, n]):
                x = t.randn(1, 2, n, 16)
                x[:, 0] = 0
                x[:, 1, 0] *= 1e5
                ids = partition(x, x, x, t.ones_like(x[..., :1]), m)
                for a in ids[0]:
                    self.assertEqual(a.unique().numel(), m)

    def test_needle(self):
        w = t.tensor([[1.0, 1e20, 1e20, 1.0]])
        s = bennett(w, w > 0, t.tensor([[3]]))
        self.assertTrue((s[:, 1:3] == 1).all())
        self.assertAlmostEqual(s.sum().item(), 3, places=5)

    def test_stream(self):
        for mode in [
            "gesc",
            "pre",
            "post",
            "random",
            "shared",
            "quadratic",
            "mass",
            "global",
        ]:
            c = Cache(self.g, self.o, 24, 8, mode, 16)
            for j in range(4):
                c.push(self.x, self.x, self.x)
            self.assertEqual(int(c.empty), 0)
            self.assertTrue((c.state.n.sum(-2) == 148).all())
            t.testing.assert_close(c.state.k[..., -8:, :], self.x[..., -8:, :])
            self.assertEqual(c.read()[2].shape, (2, 4, 24))

    def test_quant(self):
        for kind in ["int2", "int4", "int8", "fp8"]:
            x = self.x[:, :, :32]
            packed = pack(x, kind, True)
            self.assertLess((packed.unpack(x.dtype) - x).abs().mean().item(), 0.5)

    @t.inference_mode()
    def test_hf(self):
        ids = t.randint(0, 128, (2, 32))
        for kind in ["llama", "qwen2", "qwen3"]:
            model = tiny(kind)
            expected = model(ids).logits
            for method in ["full", "gesc"]:
                e = Engine(model, method, 40, 4, 12)
                y = t.cat(list(e.ingest(ids, True)), 1)
                t.testing.assert_close(expected, y, atol=2e-6, rtol=1e-4)
                e.freeze(2)
                token, out = e.decode(y[:, -1:].argmax(-1), 2)
                self.assertTrue(
                    t.equal(
                        token[:, 1:],
                        model(t.cat([ids, token[:, :-1]], 1)).logits[:, -2:].argmax(-1),
                    )
                )

    @t.inference_mode()
    def test_variants(self):
        model = tiny()
        ids = t.randint(0, 128, (2, 64))
        for mode in "full gesc finite iso uniform posthoc post pre random naive global shared quadratic int8 fp8 snap-ref pyramid-ref merge-ref kivi2-ref kivi4-ref".split():
            e = Engine(model, mode, 16, 4, 16)
            for y in e.ingest(ids):
                self.assertTrue(t.isfinite(y).all())
            e.freeze(2)
            self.assertEqual(e.decode(y.argmax(-1), 2)[0].shape, (2, 3))

    @t.inference_mode()
    def test_ppl(self):
        from experiments.quality import ppl

        ids = t.randint(0, 128, (1, 53))
        net = tiny()
        expected = net(ids, labels=ids).loss
        loss, n = ppl(Engine(net, "full", 32, 4, 16), ids[0].tolist(), 8)
        self.assertEqual(n, 52)
        self.assertAlmostEqual(loss / n, float(expected), places=5)

    def test_sink(self):
        cache = Cache(self.g, self.o, 24, 8, "sink4")
        for _ in range(3):
            cache.push(self.x, self.x, self.x)
        self.assertEqual(cache.state.k.shape[-2], 24)
        t.testing.assert_close(cache.state.k[..., :4, :], self.x[..., :4, :])

    def test_macro(self):
        from gesc.partition import macro_order

        x = t.randint(0, 16, (4, 1537))
        t.testing.assert_close(macro_order(x), x.argsort(stable=True))

    def test_synthetic_lengths(self):
        from experiments.inputs import synthetic, turns

        for kind in ["needle", "tracking"]:
            self.assertEqual(len(synthetic(None, 256, kind, 17)[0]), 256)
        parts, answers = turns(None, 512, 17)
        self.assertEqual(sum(map(len, parts)) + sum(map(len, answers[:-1])), 512)

    def test_error_identity(self):
        # Section 4, lemma 1 and the exact split into inter- and intra-bin terms.
        k = self.x[0, 0].double()
        v = k.roll(2, 0)
        q = t.randn(5, 16, dtype=t.float64)
        idx = t.arange(k.size(0)) % 7
        membership = t.nn.functional.one_hot(idx, 7).double()
        n = membership.sum(0)
        kc = membership.T @ k / n[:, None]
        vc = membership.T @ v / n[:, None]
        a = (q @ k.T / 4).softmax(-1)
        ahat = (q @ kc.T / 4 + n.log()).softmax(-1)
        expanded = (q @ kc[idx].T / 4).softmax(-1) @ v
        t.testing.assert_close(ahat @ vc, expanded)
        between = (a @ membership - ahat) @ vc
        inside = a @ (v - vc[idx])
        t.testing.assert_close(a @ v - ahat @ vc, between + inside)
