import os
import subprocess
import sys
from pathlib import Path

import torch as t
from bench.model import trial
from bench.revision_engine import evaluate
from transformers import AutoModelForCausalLM, AutoTokenizer

from v3.data import retrieval
from v4.engine import Projection as Base

from .allocate import expand, solve
from .common import OUT, QUICK, ROOT, init_gpu, prepare, read, run_jobs, write

base = Path(os.environ.get("GESC_BASE", ROOT / "results/v3/full"))
cfg = read(base / "manifest.json")["config"]
arms = ["full", "once", "direct", "candidate", "guarded"]
T = cfg["T"]
docs = read(base / "docs.json")
test = [v for k, v in docs.items() if k.startswith("test-")]
needles = [v for k, v in docs.items() if k.startswith("retrieval-")]
if len(test) != cfg["test"] or len(needles) != cfg["retrieval"]:
    raise ValueError("incomplete data")
pilots = [v for k, v in docs.items() if k.startswith("pilot-")]
assert len(pilots) == 6 and cfg["layers"] == 28
cfg.update(warmup=2, repeats=5, outputs=[128, 512], batches=[1, 8])
if QUICK:
    test = test[:1]
    needles = needles[:1]
    cfg.update(outputs=[16], warmup=1, repeats=1, batches=[8])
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


def build(net, name, plan, steps=128):
    e = Base(net, cfg, name, steps)
    if plan is not None:
        assert len(plan) == 28 and min(plan) > cfg["tail"] + cfg["sink"]
        e.budgets = dict(enumerate(plan))
        e.arm["slots"] = plan
    return e


def Projection(net, config, name, steps=128):
    if name in ("candidate", "guarded"):
        slots = read(OUT / "allocation.json")[name]
        return build(net, "once", slots, steps)
    return build(net, name, None, steps)


@t.inference_mode()
def calibrate():
    path = OUT / "allocation.json"
    if path.exists():
        return
    from tqdm import tqdm

    net = load()
    # Smoke uses real interventions but a short suffix.
    n = 8 if QUICK else 32
    m = cfg["m"]
    groups = 7
    costs = [[[], [], []] for _ in range(groups)]

    def losses(x, plans):
        ids = t.tensor([x[: T + n]], device=net.device)
        _, ref = evaluate(build(net, "full", None), ids, T)
        return [evaluate(build(net, "once", a), ids, T, ref)[0]["kl128"] for a in plans]

    uniform = [m] * 28
    proposals = [
        expand([d if j == i else 0 for j in range(groups)], m)
        for i in range(groups)
        for d in (-1, 1)
    ]
    for x in tqdm(pilots[:4], desc="KL calibration"):
        base, *values = losses(x, [uniform] + proposals)
        for i, row in enumerate(costs):
            for column, v in zip(
                row, [values[2 * i], base, values[2 * i + 1]], strict=True
            ):
                column.append(v - base)
    candidate = expand(solve(costs), m)
    assert sum(candidate) == sum(uniform)
    validation = [losses(x, [uniform, candidate]) for x in pilots[4:]]
    accept = sum(b - a for a, b in validation) < 0
    write(
        path,
        {
            "candidate": candidate,
            "guarded": candidate if accept else uniform,
            "accept": accept,
            "validation": validation,
            "deltas": costs,
            "suffix": n,
        },
    )
    print("Pilot gate", accept, candidate, flush=True)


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
                    {
                        "arm": name,
                        "i": i,
                        "task": task,
                        "nll": row["nll128"],
                        "kl": row["kl128"],
                        "top1": row["top1_match"],
                        "kv": row["bytes"] / 2**20,
                        "compress": row["compress_ms"],
                    }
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
                    {
                        "arm": name,
                        "i": i,
                        "task": task,
                        "hit": int(logits[choices].argmax()) == answer,
                    }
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
            r = trial(eng, ids, {"output": length}, True)
            if i >= 0:
                assert r["graph_hit"] and len(r["token_ids"]) == b
                rows.append(
                    {
                        "tps": r["tps"],
                        "decode": r["decode_tps"],
                        "ttft": r["ttft_ms"],
                        "tpot": r["tpot_ms"],
                        "peak": r["peak_allocated"] / 2**30,
                        "kv": eng.memory()["bytes"] / 2**20,
                    }
                )
            print(name, b, length, i + 1, flush=True)
        result = {"status": "ok", "samples": rows}
    except t.cuda.OutOfMemoryError:
        result = {"status": "OOM"}
    write(OUT / "worker.json", result)


def speed(name, b, length):
    tmp = OUT / "worker.json"
    tmp.unlink(missing_ok=True)
    try:
        subprocess.run(
            [sys.executable, "-u", "-m", "v5.run", "worker", name, str(b), str(length)],
            check=True,
            timeout=1200,
        )
        row = read(tmp)
    except subprocess.TimeoutExpired:
        row = {"status": "timeout"}
    return [dict(arm=name, batch=b, length=length, **row)]


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "prepare":
        paths = [base / "docs.json", base / "manifest.json"]
        for folder in ("v2/bench", "v2/gesc", "batch8", "v3"):
            paths.extend((ROOT / folder).rglob("*.py"))
        prepare(model, paths, cfg)
    elif action == "calibrate":
        calibrate()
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
                for name in (
                    ["candidate", "guarded"]
                    if QUICK
                    else ["biased", "once", "direct", "guarded", "candidate"]
                )
                if (k != 512 or (b == 8 and name != "biased"))
                and (name != "candidate" or (b == 8 and k != 512))
            ],
            speed,
        )
