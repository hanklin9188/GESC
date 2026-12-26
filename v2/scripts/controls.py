"""Optional equal-input Qwen QC31 and equal-payload 8-bit quality controls.
Reconstruction runs in BF16 after packing, so no timing claims are made."""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench.model import build, quality, retrieve
from bench.runner import save
from gesc.cache import Pool
from gesc.engine import Engine


class QC(Engine):
    def freeze(self):
        from qc_measure import history

        for i, x in enumerate(self.hist):
            k, v = history(
                x.k[0].transpose(0, 1).contiguous(),
                x.v[0].transpose(0, 1).contiguous(),
                self.geometry[i],
                self.layout[i],
            )
            self.hist[i] = Pool(k.transpose(0, 1)[None], v.transpose(0, 1)[None], x.n)
        super().freeze()


class Quant(Engine):
    def freeze(self):
        super().freeze()
        self.payload = 0
        for page in self.pages:
            self.payload += page.count.nbytes + page.log.nbytes
            for x in [page.k, page.v]:
                prefix = x[:, :, : page.m]
                a = prefix.float()
                scale = a.abs().amax(-1, True).clamp_min(1e-20) / (
                    448 if self.fp else 127
                )
                code = (
                    (a / scale).to(t.float8_e4m3fn)
                    if self.fp
                    else (a / scale).round().to(t.int8)
                )
                self.payload += code.nbytes + scale.nbytes + x[:, :, page.m :].nbytes
                prefix.copy_(code.float() * scale)


@t.inference_mode()
def main(out):
    meta = json.loads((out / "manifest.json").read_text())
    cfg = meta["config"]
    root = Path(cfg["model"]).expanduser()
    model = (
        AutoModelForCausalLM.from_pretrained(
            root, local_files_only=True, dtype=t.bfloat16
        )
        .to("cuda")
        .eval()
    )
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    repo = Path(
        os.getenv(
            "KVPARETO_ROOT",
            Path(__file__).resolve().parents[3] / "URTC",
        )
    )
    package = repo / "experiments/recoverable_kv"
    sys.path[:0] = [str(repo), str(package)]
    path = repo / "artifacts/qc/geometry.pt"
    decision = package / "results/qc/decision.json"
    qc = path.exists() and decision.exists() and "Qwen3-0.6B" in str(root)
    if qc:
        geometry = t.load(path, map_location="cuda", weights_only=True)["layers"]
        plan = json.loads(decision.read_text())["robust_plan"]["layout"]
    status = out / "controls.json"
    rows = json.loads(status.read_text())["rows"] if status.exists() else []
    for T in cfg["lengths"]:
        sequences = json.loads((out / f"inputs-{T}.json").read_text())
        prompts = json.loads((out / f"retrieval-{T}.json").read_text())
        for j in range(cfg["samples"]):
            prompt, answers = prompts[j]
            ids = t.tensor([sequences[j]], device="cuda")
            ref = None
            for name, r in ([("QC31", 1)] if qc and T >= 1024 else []) + [
                (a, r)
                for r in cfg["ratios"]
                for a in ("int8-slots", "fp8-slots", "int8-budget", "fp8-budget")
            ]:
                if any(
                    x["T"] == T
                    and x["request"] == j
                    and x["ratio"] == r
                    and x["method"] == name
                    for x in rows
                ):
                    continue
                if ref is None:
                    ref = quality(build(model, cfg, T, 1, "full", "B"), ids, T)[1]
                M = T // r
                if name == "QC31":
                    e = QC(
                        model,
                        build(model, cfg, T, 1, "biased", "B").opt,
                        cfg["chunk"],
                        cfg["reserve"],
                        "A",
                    )
                    e.geometry, e.layout = geometry, plan
                    payload = None
                else:
                    d = model.config.head_dim
                    if name.endswith("budget"):
                        M = min(T, M * (4 * d + 8) // (2 * d + 16))
                    opt = replace(build(model, cfg, T, r, "dual", "A").opt, m=M)
                    e = Quant(model, opt, cfg["chunk"], cfg["reserve"], "A")
                    e.accelerate = True
                    e.fp = name.startswith("fp8")
                metrics, _ = quality(e, ids, T, ref)
                ret = retrieve(
                    e, t.tensor([prompt], device="cuda"), answers, tok, cfg["output"]
                )
                if name != "QC31":
                    payload = e.payload
                row = dict(
                    T=T,
                    request=j,
                    method=name,
                    ratio=r,
                    M=M,
                    encoded_bytes=payload,
                    **metrics,
                    **ret,
                )
                rows.append(row)
                print("paired control", name, T, j, r, flush=True)
                save(status, dict(qc31_available=qc, geometry=str(path), rows=rows))
                del e


if __name__ == "__main__":
    main(Path(sys.argv[1]))
