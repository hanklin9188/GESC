"""Shared, held-out host timing comparison. Never insert missing observations."""

import csv
import html
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from .study import batches, digest, gesc, jobs, out, read, root, save

labels = {
    "bf16": "BF16 CUDA Graph",
    "qc7": "QC7",
    "winner": "URTC selected",
    "combined": "URTC + KVQuota",
    "vllm": "vLLM BF16",
    "vllm-kv": "vLLM KV FP8",
    "vllm-w": "vLLM W FP8",
    "vllm-wkv": "vLLM W+KV FP8",
    "sglang": "SGLang BF16",
    "sglang-w": "SGLang W FP8",
    "trt": "TensorRT-LLM",
    "control": "Matched BF16",
    "weights": "Weights only",
    "gesc": "KVQuota only",
}
arms = ["control", "weights", "gesc", "combined"]
colors = [
    "#293957",
    "#a1845d",
    "#4165bf",
    "#008679",
    "#cc4d25",
    "#cc4d25",
    "#cc4d25",
    "#cc4d25",
    "#863c93",
    "#863c93",
    "#82792c",
    "#293957",
    "#4165bf",
    "#a1845d",
]


def row(b, key, data):
    name = key
    if key == "winner":
        f = root / f"frozen-{b}.json"
        name = read(f)["winner"] if f.exists() else None
    path = (
        out / "raw" / f"test-{b}-{name}.json"
        if key in arms
        else jobs / f"test-{b}-fixed-{name}.done"
    )
    r = dict(
        batch=b,
        system=labels[key],
        id=key,
        policy=name,
        status="pending",
        source=str(path),
    )
    if not path.exists():
        if path.with_suffix(".error").exists():
            r["status"] = read(path.with_suffix(".error"))["status"]
        return r
    d = read(path)
    r["status"] = d.get("status", "ok")
    if r["status"] != "ok":
        return r
    if d["inputs"] != digest(data[: 8064 * b]):
        raise ValueError(str(path))
    runs = d["runs"]
    if len(runs) != 5 or any(np.shape(x["times"]) != (b, 128) for x in runs):
        raise ValueError("protocol mismatch")

    def med(fn):
        return float(median(fn(np.array(x["times"]), x["seconds"]) for x in runs))

    r.update(
        tps=med(lambda t, s: b * 128 / s),
        ttft95_ms=med(lambda t, s: np.percentile(t[:, 0], 95) * 1000),
        p95_ms=med(lambda t, s: np.percentile(t[:, -1], 95) * 1000),
        tpot_ms=med(lambda t, s: np.diff(t).mean() * 1000),
        worst_gap_ms=med(lambda t, s: np.diff(t).max() * 1000),
        slo_pct=med(
            lambda t, s: 100 * ((t[:, 0] <= 1.5) & (np.diff(t).max(1) <= 0.1)).mean()
        ),
        good_rps=med(
            lambda t, s: ((t[:, 0] <= 1.5) & (np.diff(t).max(1) <= 0.1)).sum() / s
        ),
        peak_mib=max(x["peak_mib"] for x in runs),
        kv_mib=d["manifest"].get("kv_mib"),
    )
    if key in arms:
        r["policy"] = read(out / f"choice-{b}.json")["selected"]
    qs = d.get("quality", [])
    if b == 1 and not qs:
        p = jobs / f"test-1-quality-{name}.done"
        if p.exists():
            q = read(p)
            if q["inputs"] != d["inputs"]:
                raise ValueError("quality inputs")
            qs = q["quality"]
        elif p.with_suffix(".error").exists():
            r["quality_status"] = read(p.with_suffix(".error"))["status"]
    if qs:
        q = qs[0]
        if len(q["windows"]) != 8:
            raise ValueError("short quality measurement")
        r.update(ppl=q["ppl"], kl=q["kl"], agreement_pct=100 * q["agreement"])
        if q["hits"]:
            r.update(
                retrieval_pct=100 * sum(q["hits"]) / len(q["hits"]),
                lost_pct=100 * q["lost"],
                robust_pct=q["robust_pct"],
                robust_kl=q["robust_kl"],
            )
            r["quality_pass"] = (
                q["robust_pct"] <= 0.5 and q["robust_kl"] <= 0.002 and q["lost"] <= 0.05
            )
    return r


def plot(rows, keys, metrics, file):
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 4.7))
    for ax, (metric, title) in zip(axes, metrics):
        for key in keys:
            values = [r.get(metric, np.nan) for r in rows if r["id"] == key]
            if not np.isfinite(values).any():
                continue
            i = list(labels).index(key)
            ax.plot(
                batches,
                values,
                color=colors[i],
                label=labels[key],
                ls={5: "--", 6: ":", 7: "-.", 9: "--"}.get(i, "-"),
                marker="os^D"[i % 4],
                lw=2.8 if key == "combined" else 1.6,
                ms=5,
            )
        ax.set_xticks(batches)
        ax.set_xlabel("Batch size")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", color="#e1e7ef")
        ax.spines[["top", "right"]].set_visible(False)
    handles = {}
    for ax in axes:
        for line in ax.lines:
            handles[line.get_label()] = line
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.19, 1, 1])
    fig.savefig(out / file)
    plt.close(fig)


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.6g}"
    return html.escape(str(v))


def main():
    data = read(root / "test.ids")
    rows = [row(b, k, data) for b in batches for k in labels]
    for r in rows:
        base = next(x for x in rows if x["batch"] == r["batch"] and x["id"] == "bf16")
        if "tps" in r and "tps" in base:
            r["speedup"] = r["tps"] / base["tps"]
    save(out / "comparison.json", rows)
    with (out / "comparison.csv").open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)
    plot(
        rows,
        list(labels)[:11],
        [
            ("tps", "End-to-end · tok/s ↑"),
            ("ttft95_ms", "P95 first token · ms ↓"),
            ("peak_mib", "Peak NVML · MiB ↓"),
        ],
        "systems.svg",
    )
    plot(
        rows,
        arms,
        [
            ("tps", "End-to-end · tok/s ↑"),
            ("kv_mib", "KV pages · MiB ↓"),
            ("kl", "KL from BF16 ↓"),
        ],
        "ablation.svg",
    )
    page = """<!doctype html><meta charset=utf-8><title>Llama 3.2-3B | Joint study</title><style>body{font:15px/1.6 system-ui;color:#20334e;max-width:1200px;margin:3em auto;padding:0 24px}img{width:100%}table{width:100%;font:13px system-ui;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:8px;text-align:right;border-bottom:1px solid #dae3e8}tr.j{background:#e0f6ef}td:first-child{text-align:left}a{color:#00776a}</style><h1>Llama 3.2-3B · URTC × KVQuota</h1>"""
    page += f"""<p>共完成 {sum(r["status"] == "ok" for r in rows)} / {len(rows)} 組固定批次測量。空白表示無測值。<a href="comparison.csv">CSV</a> · <a href="comparison.json">JSON</a> · <a href="{root}/review/index.html">URTC</a> · <a href="{gesc}/index.html">KVQuota</a></p>
    <p>WikiText-2 test · 8,064 → 128 · greedy · 2 次暖機、5 次中位數。吞吐含預填充與壓縮。峰值為每 20 ms 取樣的整卡最大值。開源框架使用第一階段同輸入實測，品質僅 B1。</p>
    <h2>系統比較</h2><img src="systems.svg"><h2>共用後端消融</h2><img src="ablation.svg">
    <p>整合版沿用逐層權重策略，KVQuota 接管 KV。品質使用 8 段各 128 個目標 token。通過需穩健 ΔPPL ≤ 0.5%、KL ≤ 0.002、BF16 命中損失 ≤ 5%。驗證另限配置峰值 16,000 MiB 與首 token 10 秒。僅評估標準長度。</p>"""
    for b in batches:
        page += f"<h2>Batch {b}</h2>"
        p = out / f"choice-{b}.json"
        if p.exists():
            c = read(p)
            page += f"""<p><a href="{p.name}">{fmt(c["selected"])}</a> · {"驗證合格" if c["qualified"] else "驗證無合格組合，僅供診斷"}</p>"""
        cols = "system status tps speedup ttft95_ms tpot_ms peak_mib kv_mib ppl kl agreement_pct quality_pass".split()
        page += "<table><tr>" + "".join(f"<th>{k}</th>" for k in cols) + "</tr>"
        for r in rows:
            if r["batch"] == b:
                page += (
                    ("<tr class=j>" if r["id"] == "combined" else "<tr>")
                    + "".join(f"<td>{fmt(r.get(k))}</td>" for k in cols)
                    + "</tr>"
                )
        page += "</table>"
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    main()
