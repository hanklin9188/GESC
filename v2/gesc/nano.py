"""Single-rank nano-vLLM adapter. The research runner owns all private pages."""

import os
import sys
import tempfile
from pathlib import Path

import torch as t
import torch.distributed as dist


class Tap(t.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i

    def forward(self, q, k, v):
        return (
            self.engine.layer(
                self.i,
                *(a.view(*self.shape, *a.shape[1:]).transpose(1, 2) for a in (q, k, v)),
                self.step,
            )
            .transpose(1, 2)
            .flatten(0, 1)
        )


class Nano:
    def __init__(self, path):
        from transformers import AutoConfig

        sys.path.insert(
            0,
            os.getenv(
                "NANO_PATH", str(Path(__file__).resolve().parents[3] / "nano-vllm")
            ),
        )
        from nanovllm.models.qwen3 import Qwen3ForCausalLM
        from nanovllm.utils.loader import load_model

        self.config = AutoConfig.from_pretrained(path, local_files_only=True)
        if self.config.model_type != "qwen3" or self.config.rope_scaling:
            raise ValueError("adapter requires Qwen3 fixed RoPE")
        if dist.is_initialized():
            raise RuntimeError("launch in an isolated single-rank process")
        self.tmp = tempfile.TemporaryDirectory()
        dist.init_process_group(
            "gloo",
            init_method="file://" + self.tmp.name + "/init",
            world_size=1,
            rank=0,
        )
        dtype = t.get_default_dtype()
        try:
            self.device = t.device("cuda")
            t.set_default_dtype(t.bfloat16)
            with t.device(self.device):
                net = Qwen3ForCausalLM(self.config).eval()
            load_model(net, path)
            self.model = net.model
            self.lm_head = t.nn.Linear(
                self.config.hidden_size,
                self.config.vocab_size,
                bias=False,
                device="meta",
            )
            self.lm_head.weight = net.lm_head.weight
            for i, layer in enumerate(self.model.layers):
                layer.self_attn.attn = Tap(i)
                # nano-vLLM creates the rotary table in the default floating dtype.
                # Keep the table in FP32 before applying rotations.
                rope = layer.self_attn.rotary_emb
                d = self.config.head_dim
                omega = self.config.rope_theta ** (
                    -t.arange(0, d, 2, device="cuda").float() / d
                )
                angle = t.outer(
                    t.arange(
                        self.config.max_position_embeddings, device="cuda"
                    ).float(),
                    omega,
                )
                rope.cos_sin_cache = t.cat((angle.cos(), angle.sin()), 1)[:, None]
        except BaseException:
            self.close()
            raise
        finally:
            t.set_default_dtype(dtype)

    def nano_forward(self, engine, ids, pos, step):
        for l in self.model.layers:
            a = l.self_attn.attn
            a.engine, a.shape, a.step = engine, ids.shape, step
        try:
            return self.model(ids.flatten(), pos.repeat(ids.size(0))).view(
                *ids.shape, -1
            )
        finally:
            for l in self.model.layers:
                l.self_attn.attn.engine = None

    def close(self):
        if dist.is_initialized():
            dist.destroy_process_group()
        self.tmp.cleanup()
