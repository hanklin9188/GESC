import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch as t
import transformers
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer

from gesc.engine import sync

from .inputs import encode, source
from .model import build, quality, question, retrieve, timing
from .replay import replay, trace


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def report(out):
    subprocess.run([os.environ["PLOT_PY"], "-m", "bench.report", str(out)], check=True)


@t.inference_mode()
def run(cfg, out):
    root = Path(cfg["model"]).expanduser().resolve()
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    start = time.perf_counter()
    net = (
        AutoModelForCausalLM.from_pretrained(
            root, local_files_only=True, dtype=t.bfloat16
        )
        .to("cuda")
        .eval()
    )
    load_ms = 1000 * (sync(net.device) - start)
    t.manual_seed(cfg["seed"])
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if "Llama-3.2-3B" in cfg["model"]:
        suite = Path(os.environ["PHASE2_RUN"])
        if (suite / "protocol.json").is_file():
            protocol = json.loads((suite / "protocol.json").read_text())
            if Path(protocol["model"]).resolve() != root or protocol["quick"]:
                raise ValueError("Requires the full matching Llama 3.2-3B protocol")
            text = json.loads((suite / "validation.ids").read_text())
        else:
            from bench.inputs import validation_ids
            text = validation_ids(root, Path(os.environ["DATA"]) / "wikitext-validation.arrow")
    else:
        text = encode(tok, next(source("wikitext"))["text"])
    meta = dict(
        config=cfg,
        torch=str(t.__version__),
        numpy=__import__("numpy").__version__,
        python=platform.python_version(),
        triton=triton.__version__,
        transformers=transformers.__version__,
        cuda=t.version.cuda,
        gpu=t.cuda.get_device_name(),
        model_config=net.config.to_dict(),
        weights={f.name: digest(f) for f in sorted(root.glob("*.safetensors"))},
        data_sha=hashlib.sha256(t.tensor(text).numpy().tobytes()).hexdigest(),
        source={
            str(f): digest(f)
            for folder in ["gesc", "bench", "scripts"]
            for f in sorted(Path(folder).rglob("*"))
            if f.suffix in [".py", ".cpp"] and f.name != "report.py"
        },
    )
    meta = json.loads(json.dumps(meta))
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise SystemExit(
            "Settings, weights, code or data changed. Choose a new GESC_OUT."
        )
    save(manifest, meta)
    print(
        "Model",
        root,
        "KV heads",
        net.config.num_key_value_heads,
        "head dimension",
        net.config.head_dim,
        flush=True,
    )
    (out / "environment.txt").write_text(
        f"load_ms={load_ms}\n"
        + subprocess.getoutput("nvidia-smi; git -C ../../nano-vllm rev-parse HEAD")
    )

    def job(name, tag, fn):
        path = raw / (name + ".json")
        if path.exists() and (
            not os.getenv("GESC_RETRY")
            or json.loads(path.read_text())["status"] == "ok"
        ):
            return
        start = time.perf_counter()
        print(time.strftime("%H:%M:%S"), name, flush=True)
        try:
            result = dict(status="ok", tag=tag, rows=fn())
            json.dumps(result, allow_nan=False)
        except Exception as exc:
            reason = traceback.format_exc()
            print(reason, flush=True)
            result = dict(
                tag=tag,
                status="oom" if isinstance(exc, t.cuda.OutOfMemoryError) else "error",
                reason=reason,
                rows=[],
            )
        result["elapsed"] = time.perf_counter() - start
        save(path, result)
        del result
        gc.collect()
        t.cuda.empty_cache()

    for T in cfg["lengths"]:
        if (
            T + max(cfg["output"], cfg["future"] + 1)
            > net.config.max_position_embeddings
        ):
            raise ValueError("model position limit")
        size = T + cfg["future"] + 1

        def ids(j, b=1):
            return t.tensor(
                [
                    text[((j + i) * size) % (len(text) - size + 1) :][:size]
                    for i in range(b)
                ],
                device=net.device,
            )

        if size > len(text):
            raise ValueError("not enough tokens")
        save(
            out / f"inputs-{T}.json",
            [
                ids(j)[0].tolist()
                for j in range(
                    max(
                        cfg["samples"],
                        cfg["repeats"] + max(cfg["batches"]),
                        cfg["trace_samples"],
                    )
                )
            ],
        )
        for j in range(cfg["trace_samples"]):
            layers = cfg["layers"]
            traces = None
            for ratio in cfg["ratios"]:
                for layer in layers:

                    def diagnostic():
                        nonlocal traces
                        if traces is None:
                            traces = trace(net, ids(j), layers, cfg["chunk"])
                        return replay(
                            layer,
                            traces[layer],
                            T,
                            ratio,
                            cfg,
                            net.device,
                            ratio == cfg["ratios"][0],
                        )

                    job(
                        f"trace-{T}-{j}-{ratio}-{layer}",
                        dict(T=T, ratio=ratio, request=j, layer=layer),
                        diagnostic,
                    )
            traces = None
        report(out)
        prompts = [
            question(tok, T, cfg["seed"] + j, net.device) for j in range(cfg["samples"])
        ]
        save(out / f"retrieval-{T}.json", [(x[0].tolist(), a) for x, a in prompts])
        reference = None

        def teacher():
            nonlocal reference
            if reference is None:
                e = build(net, cfg, T, 1, "full", "B")
                reference = [quality(e, ids(j), T)[1] for j in range(cfg["samples"])]
            return reference

        for ratio in cfg["ratios"]:
            for mode in cfg["modes"]:
                for method in cfg["methods"]:
                    if method in ("full", "biased") and (
                        ratio != cfg["ratios"][0] or mode != cfg["modes"][0]
                    ):
                        continue
                    if (
                        method not in ("dual", "sink4", "exact", "uniform", "key")
                        and mode == "A"
                        and "B" in cfg["modes"]
                        and method not in ("full", "biased")
                    ):
                        continue
                    r = 1 if method in ("full", "biased") else ratio
                    label = f"{T}-{r}-{mode}-{method}"
                    actual_mode = "B" if r == 1 else mode
                    tag = dict(T=T, ratio=r, mode=actual_mode, method=method, M=T // r)

                    def engine():
                        return build(
                            net,
                            cfg,
                            T,
                            r,
                            "dual" if method == "sink4" else method,
                            actual_mode,
                            sink=4 if method == "sink4" else 0,
                        )

                    def evaluate():
                        refs = teacher()
                        e = engine()
                        rows = []
                        for j, (prompt, answers) in enumerate(prompts):
                            q, _ = quality(e, ids(j), T, refs[j])
                            ret = retrieve(e, prompt, answers, tok, cfg["output"])
                            rows.append(
                                dict(experiment="E6-quality", request=j, **q, **ret)
                            )
                        return rows

                    if method != "biased":
                        job("quality-" + label, tag, evaluate)
                    for b in cfg["batches"]:
                        for graph in cfg["graphs"]:

                            def timed():
                                data = [
                                    ids(j, b)[:, :T].contiguous()
                                    for j in range(cfg["repeats"])
                                ]
                                rows = timing(engine(), data, cfg, graph)
                                return [dict(experiment="E6-speed", **x) for x in rows]

                            job(
                                f"time-{label}-b{b}-g{int(graph)}",
                                dict(tag, batch=b, graph=graph),
                                timed,
                            )
                    if method == "full":
                        report(out)
                report(out)
            if cfg.get("probe_retrieval"):
                for p in cfg["probes"]:
                    for eta in cfg["risk"]:
                        for last in [False, True] if p > 1 else [False]:

                            def probe_tasks():
                                e = build(
                                    net,
                                    cfg,
                                    T,
                                    ratio,
                                    "dual",
                                    "A",
                                    p=p,
                                    eta=eta,
                                    last=last,
                                )
                                return [
                                    dict(
                                        experiment="E4-retrieval",
                                        request=j,
                                        **retrieve(
                                            e, prompt, answers, tok, cfg["output"]
                                        ),
                                    )
                                    for j, (prompt, answers) in enumerate(prompts)
                                ]

                            job(
                                f"probe-{T}-{ratio}-{p}-{eta}-{last}",
                                dict(T=T, ratio=ratio, p=p, eta=eta, last=last),
                                probe_tasks,
                            )

            def trajectory():
                rows = []
                for rounds in cfg["rounds"]:
                    e = build(net, cfg, T, ratio, "dual", "B", chunk=T // rounds)
                    for j, (prompt, answers) in enumerate(prompts):
                        q, _ = quality(e, ids(j), T, teacher()[j])
                        ret = retrieve(e, prompt, answers, tok, cfg["output"])
                        rows.append(
                            dict(
                                experiment="E5-model",
                                request=j,
                                rounds=rounds,
                                method="time",
                                **q,
                                **ret,
                            )
                        )
                return rows

            job(f"trajectory-{T}-{ratio}", dict(T=T, ratio=ratio), trajectory)
        report(out)
    files = list(raw.glob("*.json"))
    errors = [p for p in files if json.loads(p.read_text())["status"] == "error"]
    print("Jobs", len(files), "Errors", len(errors), "Report", out / "index.html")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
