import argparse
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

from gesc.engine import Engine, sync

from .benchmark import benchmark, inputs
from .quality import evaluate, probe


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
    temp.replace(path)


def load(name, cfg):
    if name == "tiny":
        from tests.test_core import tiny

        return tiny(), None
    kw = dict(local_files_only=os.getenv("GESC_DOWNLOAD") != "1")
    tok = transformers.AutoTokenizer.from_pretrained(name, **kw)
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(name, dtype=t.bfloat16, **kw)
        .to(cfg["device"])
        .eval()
    )
    return model, tok


def candidates(cfg, n):
    for m in cfg["methods"]:
        if m in ("full", "kivi2-ref", "kivi4-ref"):
            yield m, 1
        elif m in ("int8", "fp8"):
            yield m, 8
        else:
            for ratio in cfg["ratios"]:
                yield m, ratio
    for m in cfg["ablate"]:
        yield m, 16


def tasks(cfg, n):
    for task in cfg["tasks"]:
        if task.startswith("ruler") and n > 65536:
            continue
        if task in ("dialogue", "turns") and n != max(cfg["lengths"]) and n != 65536:
            continue
        if task in ("pg19", "wikitext", "random-ppl") and n != min(cfg["lengths"]):
            continue
        yield task


def report(out):
    subprocess.run(
        [os.getenv("PLOT_PY", sys.executable), "-m", "experiments.report", str(out)],
        check=True,
    )


def release():
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()


@t.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--retry", action="store_true")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    out = args.out
    raw = out / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    cuda = cfg["device"] == "cuda"
    if cuda and not t.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    info = dict(
        config=cfg,
        torch=str(t.__version__),
        device=t.cuda.get_device_name() if cuda else "CPU",
        cuda=t.version.cuda,
        transformers=transformers.__version__,
        python=platform.python_version(),
        files={
            str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(
                [*Path("gesc").rglob("*.py"), *Path("experiments").glob("*.py")]
            )
            if f.name != "report.py"
        },
        data={
            f.name: [f.stat().st_size, f.stat().st_mtime_ns]
            for f in Path("data").glob("*.jsonl")
        },
    )
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != info:
        raise SystemExit(
            "Configuration, code or data changed. Set GESC_OUT to a new directory."
        )
    save(manifest, info)
    print("Review", out / "index.html")

    def job(tag, fn, side=None):
        path = raw / (
            tag["model"].replace("/", "_")
            + "-"
            + str(tag["length"])
            + "-"
            + tag["method"]
            + "-"
            + str(tag["ratio"])
            + "-"
            + str(tag["batch"])
            + "-"
            + tag["task"]
            + ".json"
        )
        if path.exists():
            prev = json.loads(path.read_text())
            if prev["status"] == "ok" and (side is None or side.exists()):
                return
            if prev["status"] != "ok" and not args.retry:
                return
        print(time.strftime("%H:%M:%S"), path.stem, flush=True)
        begin = time.perf_counter()
        try:
            row = dict(tag, **fn(), status="ok")
            json.dumps(row, allow_nan=False)
        except Exception as ex:
            status = (
                "oom"
                if isinstance(ex, t.cuda.OutOfMemoryError)
                else "missing"
                if isinstance(ex, FileNotFoundError)
                else "error"
            )
            row = dict(tag, status=status, reason=str(ex), trace=traceback.format_exc())
            print(status, str(ex)[:200], flush=True)
        row["elapsed"] = time.perf_counter() - begin
        save(path, row)
        release()

    for name in cfg["models"]:
        t.manual_seed(cfg["seed"])
        try:
            model, tok = load(name, cfg)
        except Exception:
            save(
                out / (name.replace("/", "_") + ".unavailable.json"),
                dict(model=name, reason=traceback.format_exc()),
            )
            print("Cannot load", name, flush=True)
            continue
        (out / (name.replace("/", "_") + ".unavailable.json")).unlink(missing_ok=True)
        for n in cfg["lengths"]:

            def tag(method, ratio, task, b=1):
                return dict(
                    model=name, length=n, method=method, ratio=ratio, task=task, batch=b
                )

            if cfg["probe"]:
                job(
                    tag("gesc", 16, "p99"),
                    lambda: dict(
                        errors=probe(
                            model, inputs(cfg, tok, n, 1, model.device), n // 16, cfg
                        )
                    ),
                )
            for method, ratio in candidates(cfg, n):

                def engine():
                    return Engine(
                        model,
                        method,
                        n // ratio,
                        cfg["window"],
                        cfg["chunk"],
                        cfg["backend"],
                        cfg["tile"],
                    )

                def bench():
                    start = sync(model.device)
                    e = engine()
                    ms = (sync(model.device) - start) * 1000
                    return dict(benchmark(e, cfg, tok, n, b), setup_ms=ms)

                for b in cfg["batches"]:
                    if b != 1 and method in cfg["ablate"]:
                        continue
                    job(tag(method, ratio, "system", b), bench)
                for task in tasks(cfg, n):
                    if (
                        task
                        not in ("needle", "tracking", "turns", "random-ppl", "wikitext")
                        and not (Path("data") / (task + ".jsonl")).exists()
                    ):
                        continue
                    turn = task in ("turns", "dialogue")
                    teacher = out / f"{name.replace('/', '_')}-{n}-{task}.pt"

                    def quality():
                        ref = None
                        if turn and method != "full":
                            if not teacher.exists():
                                raise FileNotFoundError("full teacher unavailable")
                            ref = t.load(teacher, map_location="cpu", weights_only=True)
                        row, logits = evaluate(engine(), tok, n, cfg, task, ref)
                        if turn and method == "full":
                            tmp = teacher.with_suffix(".tmp")
                            t.save(t.stack(logits), tmp)
                            tmp.replace(teacher)
                        return row

                    job(
                        tag(method, ratio, task),
                        quality,
                        teacher if turn and method == "full" else None,
                    )
                if method in ("full", "triton") or method == "gesc" and ratio == 16:
                    report(out)
            report(out)
        model, tok = None, None
        release()
    report(out)
    status = [json.loads(p.read_text())["status"] for p in raw.glob("*.json")]
    print(
        "Completed",
        status.count("ok"),
        "OOM",
        status.count("oom"),
        "Errors",
        status.count("error"),
        "Missing",
        status.count("missing"),
    )
    if "error" in status or "ok" not in status or any(out.glob("*.unavailable.json")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
