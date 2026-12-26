"""Optional compilation test, run with python -m unittest tests.flex."""

import unittest
import torch as t
from gesc.attention import attend


@unittest.skipUnless(t.cuda.is_available(), "CUDA")
class TestFlex(unittest.TestCase):
    @t.inference_mode()
    def test_flex(self):
        for size in [1, 64]:
            q = t.randn(1, 4, size, 64, device="cuda", dtype=t.bfloat16)
            k, v = [
                t.randn(1, 2, 128, 64, device="cuda", dtype=t.bfloat16)
                for _ in range(2)
            ]
            beta = t.randn(1, 4, 128, device="cuda", dtype=t.bfloat16)
            a = attend(q, k, v, beta, "sdpa")
            b = attend(q, k, v, beta, "flex")
            t.testing.assert_close(a.float(), b.float(), atol=0.02, rtol=0.02)
