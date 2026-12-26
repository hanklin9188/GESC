import unittest

import torch as t
from transformers import AutoConfig, AutoModelForCausalLM

from gesc.cache import Options, Pool, append, compact
from gesc.cost import probes, score
from gesc.engine import Engine
from gesc.reference import attention, cuts, representatives, single
from gesc.solver import exact, parallel, sequential
from gesc.tree import tree


def tiny():
    cfg = AutoConfig.for_model(
        "llama",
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


class TestMath(unittest.TestCase):
    def setUp(self):
        t.manual_seed(81)

    def test_example(self):
        dz, r, z = single(
            t.ones(1, 1, dtype=t.double),
            t.tensor([[0.0], [4.0]], dtype=t.double).clamp_min(1).log(),
            t.tensor([[0.0], [2.0]], dtype=t.double),
            t.ones(2),
        )
        self.assertAlmostEqual(float(r / z), 0.6)
        self.assertAlmostEqual(float(dz / z), 0.2)

    def test_all(self):
        for n in [1, 3, 5, 8, 11]:
            for tr in [tree(n), tree(n, "cpu", 3, 1)]:
                k, v = t.randn(2, n, 8, dtype=t.double)
                q = t.randn(4, 8, dtype=t.double)
                w = t.randint(1, 9, (n,))
                x = score(tr, k[None], v[None], w[None], q[None], detail=True)
                ref = attention(q, k, v, w)
                best = [float("inf")] * (n + 1)
                for cut in cuts(tr):
                    a, b, c = representatives(tr, cut, k, v, w)
                    val = attention(q, a, b, c)
                    obj = x.total[0, list(cut)].sum().item()
                    self.assertLessEqual(
                        float((ref - val).norm(dim=-1).mean()), obj + 1e-10
                    )
                    best[len(cut)] = min(obj, best[len(cut)])
                for m in range(1, n + 1):
                    self.assertAlmostEqual(
                        best[m], float(exact(tr, x.total, m).upper), places=10
                    )
                    for solve in (parallel, sequential):
                        sol = solve(tr, x, m)
                        self.assertIn(tuple(sol.ids[0].tolist()), cuts(tr, m))
                        self.assertTrue(
                            sol.lower <= best[m] + 1e-10
                            and sol.upper >= best[m] - 1e-10
                        )

    def test_visible(self):
        k = t.randn(1, 9, 8, dtype=t.double)
        q = t.randn(1, 2, 3, 8, dtype=t.double)
        probe, off = probes(q, 1, 3, 2)
        self.assertEqual(off.tolist(), [-3, -1, -3, -1])
        x = score(tree(5), k, k, t.ones(1, 9), probe, sink=1, offset=off, detail=True)
        d = x.details
        for j, last in enumerate([7, 9, 7, 9]):
            s = probe[0, j] @ k[0, :last].T / 8**0.5
            self.assertAlmostEqual(
                float(d["z"][0, j]), float((s - s.max()).exp().sum())
            )
        self.assertEqual(probes(q[:, :, :1], 1, 3, 8)[1].tolist(), [-1, -1])

    def test_conserve(self):
        k = t.randn(1, 2, 29, 8, dtype=t.double)
        v = t.randn_like(k)
        q = t.randn(1, 4, 9, 8, dtype=t.double)
        pool = append(None, k, v)
        for method in ["uniform", "dual", "exact", "heap", "key"]:
            for topo in ["time", "similar", "shift"]:
                opt = Options(14, method, 5, 2, topology=topo)
                x, _ = compact(pool, q, opt, audit=True)
                y, _ = compact(append(x, k, v), q, opt, audit=True)
                for a, b in zip(y[:2], [k, v]):
                    t.testing.assert_close(a[:, :, :2], b[:, :, :2])
                    t.testing.assert_close(a[:, :, -5:], b[:, :, -5:])
                    t.testing.assert_close((a * y.n[..., None]).sum(2), b.sum(2) * 2)
        with self.assertRaises(ValueError):
            compact(pool, q, Options(5, w=5))
        self.assertIs(compact(pool, q, Options(40))[0], pool)
        with self.assertRaises(OverflowError):
            compact(Pool(k, v, pool.n * 2**30), q, opt, audit=True)
        with self.assertRaises(ValueError):
            compact(pool, q * t.nan, opt, audit=True)

    def test_degenerate(self):
        k = t.randn(1, 2, 1, 8).expand(-1, -1, 47, -1).double()
        v = t.randn_like(k)
        q = t.randn(1, 4, 6, 8, dtype=t.double)
        y, c = compact(append(None, k, v), q, Options(21, w=5), audit=True)
        t.testing.assert_close(c.upper, t.zeros_like(c.upper))
        t.testing.assert_close((y.v * y.n[..., None]).sum(2), v.sum(2))

    @t.inference_mode()
    def test_trajectory(self):
        net = tiny()
        ids = t.randint(0, 128, (1, 49))
        ref = net(ids).logits
        for mode in ("A", "B"):
            e = Engine(net, Options(24, w=6), chunk=16, reserve=4, mode=mode)
            y = net.lm_head(t.cat(list(e.ingest(ids)), 1))
            end = 49 if mode == "A" else 32
            t.testing.assert_close(y[:, :end], ref[:, :end], atol=2e-6, rtol=1e-4)
            e.freeze()
            e.generate(y[:, -1:].argmax(-1), 11)
            self.assertEqual(e.repack, 2)
            self.assertEqual(int(e.absolute), 59)
            self.assertEqual(int(e.pages[0].count.sum(-1)[0, 0]), 59)


@unittest.skipUnless(t.cuda.is_available(), "CUDA")
class TestGpu(unittest.TestCase):
    @t.inference_mode()
    def test_compare(self):
        from gesc.kernels.attention import decode

        dev = "cuda"
        t.manual_seed(13)
        for n in (17, 127, 513):
            k, v = t.randn(2, 4, n, 128, device=dev)
            w = t.randint(1, 9, (4, n), device=dev)
            q = t.randn(4, 16, 128, device=dev)
            tr = tree(n, dev, 64)
            a = score(tr, k, v, w, q, eta=0.25)
            b = score(tr, k.double(), v.double(), w, q.double(), eta=0.25)
            t.testing.assert_close(a.total.double(), b.total, atol=2e-5, rtol=1e-4)
            sol = parallel(tr, a, n // 4)
            opt = exact(tr, a.total, n // 4)
            self.assertTrue(
                (
                    (sol.lower <= opt.upper + 1e-4) & (sol.upper + 1e-4 >= opt.upper)
                ).all()
            )
            got = decode(
                q.reshape(1, -1, 1, 128), k[None], v[None], w.float().log()[None]
            )
            t.testing.assert_close(
                got.reshape_as(q), attention(q, k, v, w), atol=1e-5, rtol=1e-4
            )

    @t.inference_mode()
    def test_graph(self):
        net = tiny().to("cuda", t.bfloat16)
        for method in ("dual", "biased", "full"):
            e = Engine(
                net,
                Options(32, method, w=8),
                chunk=32,
                reserve=4 if method == "dual" else 16,
                mode="B",
            )
            for j in range(2):
                ids = t.randint(0, 128, (2, 67), device="cuda")

                def run(graph):
                    e.reset()
                    for y in e.ingest(ids):
                        pass
                    e.freeze()
                    return e.generate(net.lm_head(y[:, -1:]).argmax(-1), 11, graph)

                eager, _ = run(False)
                got, hit = run(True)
                self.assertEqual(hit, bool(j))
                self.assertTrue(t.equal(got, eager))

    @t.inference_mode()
    def test_compressor_reuse(self):
        from gesc.cache import CompactGraph

        k = t.randn(1, 2, 513, 128, device="cuda", dtype=t.bfloat16)
        v = t.randn_like(k)
        q = t.randn(1, 4, 64, 128, device="cuda", dtype=t.bfloat16)
        opt = Options(128, tile=64)
        workspace = CompactGraph(append(None, k, v), q, opt)
        for shift in [0, 1]:
            pool = append(None, k.roll(shift, 2), v)
            a, ca = workspace(pool, q)
            b, cb = compact(pool, q, opt)
            t.testing.assert_close(a.n, b.n)
            t.testing.assert_close(ca.upper, cb.upper)
