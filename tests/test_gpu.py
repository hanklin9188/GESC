import unittest

import torch as t

from gesc.engine import Engine
from gesc.partition import partition
from tests.test_core import tiny


@unittest.skipUnless(t.cuda.is_available(), "CUDA")
class TestGPU(unittest.TestCase):
    @t.inference_mode()
    def test_tile(self):
        t.manual_seed(7)
        for n, m in [(8192, 512), (513, 39), (256, 1), (255, 254)]:
            x = t.randn(1, 2, n, 128, device="cuda")
            x[0, 0] = 0
            v = t.randn_like(x, dtype=t.bfloat16)
            mass = t.ones_like(x[..., :1])
            a = partition(x, x, v, mass, m)
            b = partition(x, x, v, mass, m, "triton")
            for head in b[0]:
                self.assertEqual(head.unique().numel(), m)
            self.assertLess((a != b).float().mean().item(), 0.005)

    @t.inference_mode()
    def test_replay(self):
        net = tiny().to("cuda", t.bfloat16)
        for mode in ["full", "gesc", "int8", "fp8", "kivi2-ref", "kivi4-ref", "triton"]:
            e = Engine(net, mode, 32, 4, 64, "fa2")
            for j in range(2):
                ids = t.randint(0, 128, (2, 128), device="cuda")
                e.reset()
                for y in e.ingest(ids):
                    pass
                e.freeze(4)
                ref = e.decode(y.argmax(-1), 4)[0]
                got, hit = e.decode(y.argmax(-1), 4, True)
                self.assertEqual(hit, j)
                self.assertTrue(t.equal(ref, got))

    @t.inference_mode()
    def test_fused(self):
        from gesc.metric import spin
        from gesc.cache import Cache

        t.manual_seed(1)
        o = t.logspace(0, -4, 64, device="cuda")
        g = spin(
            t.randn(128 * 6, 128, device="cuda"), t.ones(128, device="cuda"), o, 2, 8192
        )
        a, b = [Cache(g, o, 128, 32, x) for x in ("gesc", "triton")]
        x = t.randn(2, 2, 513, 128, device="cuda", dtype=t.bfloat16)
        for j in range(3):
            for c in (a, b):
                c.push(x, x, x)
            t.testing.assert_close(a.state.n, b.state.n)
            for u, v in zip(a.state, b.state):
                t.testing.assert_close(u, v, rtol=0.01, atol=0.005)
            self.assertEqual(int(b.empty), 0)
