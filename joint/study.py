import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from statistics import mean, median

root = Path(os.environ["OUT"])
out = Path(os.environ["JOINT"])
gesc = Path(os.environ["LLAMA_GESC"])
jobs = root / "jobs"
batches = (1, 4, 8)
full = dict(options=dict(m=8064, method="biased"), mode="A")


def read(p):
    return json.loads(p.read_text())


def save(p, d):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d, allow_nan=False, indent=2))
    t.replace(p)


def digest(data):
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def frozen(p, data):
    if p.exists() and read(p) != data:
        raise ValueError(f"Changed inputs at {p}. Use a new JOINT directory.")
    save(p, data)


def cache(method, m, mode):
    return dict(
        mode=mode,
        options=dict(
            method="dual" if method == "sink4" else method,
            m=m,
            sink=4 if method == "sink4" else 0,
            tile=64,
            w=64,
            p=8,
            iterations=12,
        ),
    )


def shortlist():
    manifest = read(gesc / "manifest.json")
    protocol = read(root / "protocol.json")
    cfg = manifest["config"]
    if (
        Path(cfg["model"]).resolve() != Path(protocol["model"]).resolve()
        or "Llama-3.2-3B" not in cfg["model"]
        or protocol["quick"]
        or manifest["gpu"] != protocol["device"]
    ):
        raise ValueError("Mismatched model, GPU or protocol")
    v = read(root / "validation.ids")
    if read(gesc / "inputs-8064.json")[:8] != [
        v[i : i + 8192] for i in range(0, 65536, 8192)
    ]:
        raise ValueError("KVQuota validation inputs mismatch")
    candidates = {}
    for path in sorted((gesc / "raw").glob("quality-8064-*.json")):
        a = read(path)
        t = a["tag"]
        if t["method"] not in ("dual", "sink4", "key") or a["status"] != "ok":
            continue
        key = path.stem[8:]
        r = read(gesc / "raw" / ("time-" + key + "-b1-g1.json"))
        if r["status"] != "ok":
            continue
        candidates[key] = dict(
            cache=cache(t["method"], t["M"], t["mode"]),
            kl=mean(x["kl"] for x in a["rows"]),
            hits=sum(x["retrieval_correct"] for x in a["rows"]),
            tps=median(x["tps"] for x in r["rows"] if not x["cold"]),
        )
    if not candidates:
        raise RuntimeError("No valid KVQuota CUDA graph candidates")
    safe = min(candidates, key=lambda k: (candidates[k]["kl"], -candidates[k]["hits"]))
    fast = max(candidates, key=lambda k: candidates[k]["tps"])
    cuts = {k: candidates[k]["cache"] for k in (safe, fast)}
    # Test milder cuts because even 4x may violate the KL constraint.
    for m in (7168, 7936):
        cuts[f"sink-{m}"] = cache("sink4", m, "A")
    return dict(
        candidates=candidates,
        cuts=cuts,
        protocol=protocol,
        validation=digest(v),
        test=digest(read(root / "test.ids")),
        weights=manifest["weights"],
        code={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), Path(__file__).with_name("backend.py")]
        },
    )


def policies(b):
    f = read(root / f"frozen-{b}.json")
    weights = {}
    for key in dict.fromkeys([f["winner"], f["fixed"], "split", "head8"]):
        p = jobs / f"validation-{b}-fixed-{key}.job"
        if not p.exists() or not p.with_suffix(".done").exists():
            continue
        plan = read(p)["plan"]
        w = {k: plan[k] for k in ["mlp", "attn", "head"] if k in plan}
        if w and w not in weights.values():
            weights[key] = w
        if len(weights) == 2:
            break
    if not weights:
        raise RuntimeError("Missing validated weight plans")
    return weights


def worker(p):
    import torch

    from .backend import measure

    try:
        data = measure(read(p))
        save(p.with_suffix(".json"), dict(status="ok", **data))
    except torch.cuda.OutOfMemoryError:
        save(p.with_suffix(".json"), dict(status="OOM", reason=traceback.format_exc()))


def run(split, b, name, w, c):
    job = dict(batch=b, split=split, name=name, weights=w, cache=c)
    path = out / "raw" / f"{split}-{b}-{name}.job"
    frozen(path, job)
    dest = path.with_suffix(".json")
    if not dest.exists() or read(dest)["status"] == "ERROR":
        print("Joint", path.stem, flush=True)
        with path.with_suffix(".log").open("w") as log:
            rc = subprocess.call(
                [sys.executable, "-m", "joint.study", str(path)], stdout=log, stderr=log
            )
        if rc:
            msg = path.with_suffix(".log").read_text()[-2500:]
            print(msg, flush=True)
            save(dest, dict(status="ERROR", reason=msg))
    return read(dest)


def metrics(d):
    q = d["quality"][0]
    runs = d["runs"]
    return dict(
        tps=median(128 * len(r["times"]) / r["seconds"] for r in runs),
        ttft_ms=median(max(a[0] for a in r["times"]) * 1000 for r in runs),
        peak_mib=d["peak_mib"],
        **{k: q[k] for k in ["robust_pct", "robust_kl", "lost"]},
    )


def choose(pool):
    from search.choose import solve

    ok = {k: metrics(d) for k, d in pool.items() if d["status"] == "ok"}
    if not ok:
        raise RuntimeError("No working validation configurations. Check raw logs.")
    k = solve(ok, 16000, 10000)
    diag = min(
        ok,
        key=lambda x: (
            max(
                ok[x]["robust_pct"] / 0.5,
                ok[x]["robust_kl"] / 0.002,
                ok[x]["lost"] / 0.05,
                ok[x]["ttft_ms"] / 10000,
                ok[x]["peak_mib"] / 16000,
            ),
            -ok[x]["tps"],
        ),
    )
    return dict(selected=k or diag, qualified=k is not None, validation=ok)


def publish():
    subprocess.run([os.environ["PLOT_PY"], "-m", "joint.report"], check=True)


def main():
    meta = shortlist()
    frozen(out / "protocol.json", meta)
    publish()
    for b in batches:
        pool = {}
        for weight, w in policies(b).items():
            for cut, c in meta["cuts"].items():
                key = weight + "--" + cut
                pool[key] = run("validation", b, key, w, c)
        decision = choose(pool)
        plan = read(out / "raw" / f"validation-{b}-{decision['selected']}.job")
        frozen(out / f"choice-{b}.json", dict(**decision, plan=plan))
        w, c = plan["weights"], plan["cache"]
        for name, weights, pages in [
            ("control", {}, full),
            ("weights", w, full),
            ("gesc", {}, c),
            ("combined", w, c),
        ]:
            run("test", b, name, weights, pages)
            publish()
    errors = [
        p.name for p in (out / "raw").glob("*.json") if read(p)["status"] == "ERROR"
    ]
    if errors:
        raise RuntimeError(f"Incomplete measurements {errors}")
    print("Review", out / "index.html")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(Path(sys.argv[1]))
    else:
        main()
