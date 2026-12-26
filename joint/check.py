from pathlib import Path

import torch as t
from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
from bench.inputs import synthetic
from .study import policies, choose, jobs

from .backend import ROOT, Engine, Llama, Options, prepare, read


@t.inference_mode()
def test():
    cfg = read(Path("configs/all.json"))
    assert Path(cfg["model"]).resolve() == Path(read(ROOT / "protocol.json")["model"]).resolve()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    real = LlamaConfig.from_pretrained(cfg["model"], local_files_only=True)
    assert (
        real.num_hidden_layers,
        real.num_attention_heads,
        real.num_key_value_heads,
        real.head_dim,
    ) == (28, 24, 8, 128)
    assert len(synthetic(tokenizer, 8064, "needle", 817)[0]) == 8064
    assert tokenizer.encode(" ", add_special_tokens=False).__len__() == 1
    pool = {
        k: dict(status="ok", **read(jobs / f"validation-1-fixed-{k}.done"))
        for k in policies(1)
    }
    print("Validation selection check", choose(pool)["selected"])
    t.manual_seed(17)
    c = LlamaConfig(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=64,
        num_hidden_layers=28,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    m = LlamaForCausalLM(c).eval()
    ids = t.randint(0, 128, (2, 16))
    token = ids[:, :1]
    for opt in [Options(16, "biased"), Options(8, "dual", w=3, p=2)]:
        import copy

        other = copy.deepcopy(m)
        e = Engine(m, opt, chunk=8, reserve=4, mode="A")
        for x in e.ingest(ids):
            pass
        ref = m.lm_head(x[:, -1])
        e.freeze()
        next_ref = e.next_logits(token)[:, 0]
        prepare(other, {})
        f = Llama(other, opt, chunk=8, reserve=4, mode="A")
        t.testing.assert_close(f.begin(ids), ref)
        t.testing.assert_close(f.advance(token), next_ref)
        for _ in range(2):
            t.testing.assert_close(f.batch_begin(ids), ref)
            t.testing.assert_close(f.advance(token), next_ref)
        assert all(int(p.count[0, 0].sum()) == 17 for p in f.pages)
    print("Llama fused prefill, decode and compressed page checks passed")


if __name__ == "__main__":
    test()
