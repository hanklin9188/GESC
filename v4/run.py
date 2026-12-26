import os, sys, subprocess
from pathlib import Path
import torch as t
from transformers import AutoTokenizer, AutoModelForCausalLM
from bench.revision_engine import evaluate
from bench.model import trial
from v3.data import retrieval
from .engine import Projection
from .common import ROOT, OUT, QUICK, read, prepare, init_gpu, run_jobs

base = Path(os.environ.get("GESC_BASE", ROOT / "results/v3/full"))
cfg = read(base / "manifest.json")["config"]
arms = ["full", "biased", "v3", "once", "v4", "direct", "half"]
T = cfg["T"]
docs = read(base / "docs.json")
test = [v for k, v in docs.items() if k.startswith("test-")]
needles = [v for k, v in docs.items() if k.startswith("retrieval-")]
if len(test) != cfg["test"] or len(needles) != cfg["retrieval"]:
    raise ValueError("incomplete data")
if QUICK:
    test = test[:1]
    needles = needles[:1]
    cfg.update(outputs=[16], warmup=1, repeats=1)
model = Path(os.environ.get("MODEL_PATH", read(base / "manifest.json")["model"]))


def load():
    init_gpu(cfg["seed"])
    return (
        AutoModelForCausalLM.from_pretrained(
            model, dtype=t.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )


@t.inference_mode()
def quality():
    net = load()
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def score(task, i):
        rows = []
        if task == "quality":
            data = t.tensor([test[i]], device=net.device)
            teacher = None
            for name in arms:
                row, lp = evaluate(Projection(net, cfg, name), data, T, teacher)
                if name == "full":
                    teacher = lp
                rows.append(
                    dict(
                        arm=name,
                        i=i,
                        task=task,
                        nll=row["nll128"],
                        kl=row["kl128"],
                        top1=row["top1_match"],
                        kv=row["bytes"] / 2**20,
                        compress=row["compress_ms"],
                    )
                )
        else:
            prompt, choices, answer = retrieval(tok, needles[i], T, i, cfg["seed"])
            ids = t.tensor([prompt], device=net.device)
            for name in arms:
                e = Projection(net, cfg, name)
                for _ in e.ingest(ids[:, :-1]):
                    pass
                e.freeze()
                logits = e.next_logits(ids[:, -1:])[0, 0].float()
                rows.append(
                    dict(
                        arm=name,
                        i=i,
                        task=task,
                        hit=int(logits[choices].argmax()) == answer,
                    )
                )
                del e
        return rows

    run_jobs(
        [
            (f"{task}-{i:03}", (task, i))
            for task, data in [("quality", test), ("retrieval", needles)]
            for i in range(len(data))
        ],
        score,
    )


@t.inference_mode()
def worker(name, b, length):
    from .common import write

    try:
        net = load()
        eng = Projection(net, cfg, name, length)
        ids = t.tensor([test[i % len(test)][:T] for i in range(b)], device=net.device)
        rows = []
        for i in range(-cfg["warmup"], cfg["repeats"]):
            r = trial(eng, ids, dict(output=length), True)
            if i >= 0:
                assert r["graph_hit"] and len(r["token_ids"]) == b
                rows.append(
                    dict(
                        tps=r["tps"],
                        decode=r["decode_tps"],
                        ttft=r["ttft_ms"],
                        tpot=r["tpot_ms"],
                        peak=r["peak_allocated"] / 2**30,
                        kv=eng.memory()["bytes"] / 2**20,
                    )
                )
            print(name, b, length, i + 1, flush=True)
        result = dict(status="ok", samples=rows)
    except t.cuda.OutOfMemoryError:
        result = dict(status="OOM")
    write(OUT / "worker.json", result)


def speed(name, b, length):
    tmp = OUT / "worker.json"
    tmp.unlink(missing_ok=True)
    try:
        subprocess.run(
            [sys.executable, "-u", "-m", "v4.run", "worker", name, str(b), str(length)],
            check=True,
            timeout=1200,
        )
        row = read(tmp)
    except subprocess.TimeoutExpired:
        row = dict(status="timeout")
    return [dict(arm=name, batch=b, length=length, **row)]


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "prepare":
        paths = [base / "docs.json", base / "manifest.json"]
        for folder in ("v2/bench", "v2/gesc", "batch8", "v3"):
            paths.extend((ROOT / folder).rglob("*.py"))
        prepare(model, paths, cfg)
    elif action == "quality":
        quality()
    elif action == "worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif action == "speed":
        run_jobs(
            [
                (f"speed-{b}-{k}-{name}", (name, b, k))
                for b in cfg["batches"]
                for k in cfg["outputs"]
                for name in arms
            ],
            speed,
        )
