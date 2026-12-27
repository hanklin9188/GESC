"""Offline paper figures. Never pool different models, tasks or batch sizes."""

import csv
import html
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccd5df",
        "text.color": "#132b46",
        "axes.labelcolor": "#334d64",
        "svg.fonttype": "none",
        "figure.dpi": 140,
    }
)
colors = [
    "#536780",
    "#008978",
    "#e16f35",
    "#5376c4",
    "#913684",
    "#84a42c",
    "#a16f52",
    "#5aabc3",
    "#cb4564",
    "#b4a46a",
    "#35317c",
    "#29697e",
    "#a44926",
    "#253856",
    "#369439",
    "#c44b76",
]
esc = html.escape


def read(p):
    return json.loads(p.read_text())


def label(r):
    return r["method"] + (f" / {r['ratio']}x" if r["ratio"] > 1 else "")


def table(rows, cols):
    def fmt(x):
        return f"{x:.5g}" if isinstance(x, float) else str(x) if x is not None else "—"

    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + esc(c) + "</th>" for c in cols)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join("<td>" + esc(fmt(r.get(c))) + "</td>" for c in cols)
            + "</tr>"
            for r in rows
        )
        + "</tbody></table></div>"
    )


def main(out):
    manifest = read(out / "manifest.json")
    cfg = manifest["config"]
    rows = [read(p) for p in sorted((out / "raw").glob("*.json"))]
    profile = read(out / "profile.json") if (out / "profile.json").exists() else {}
    raw = [r for r in rows if r["status"] == "ok"]
    cols = "model length batch method ratio task status ttft_ms decode_tps e2e_tps peak_alloc_bytes live_kv_bytes decode_bytes tax_pct empty_pct graph_hit setup_ms ppl tokens accuracy trials turn_kl errors elapsed reason".split()
    with (out / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    content = [
        """<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>KVQuota | Research report</title><style>
    body{font:16px/1.65 system-ui,sans-serif;max-width:1150px;padding:3vw;margin:auto;color:#142f48}h1{font-size:36px;letter-spacing:-1px}h2{border-top:3px solid #097b72;padding-top:18px}a{color:#06766b}img{width:100%}figure{margin:26px 0}figcaption,small{color:#52687b}.scroll{overflow:auto;max-height:480px}td,th{font-size:13px;padding:7px 12px;text-align:right;white-space:nowrap;border-bottom:1px solid #e7eef4;font-variant-numeric:tabular-nums}th{position:sticky;top:0;background:#eff5f7}table{width:100%;border-collapse:collapse}aside{padding:16px;background:#eef6f5}summary{cursor:pointer;margin:16px 0}pre{white-space:pre-wrap}</style>
    <small>KVQuota &nbsp; / &nbsp; RESEARCH NOTEBOOK</small><h1>KV 壓縮的品質、延遲與容量</h1>"""
    ]

    def add(s):
        content.append(s)

    add(
        f"<p>{esc(manifest['device'])} · {cfg['backend']} · {len(raw)} / {len(rows)} 筆已記錄工作成功 · <a href='summary.csv'>CSV</a> · <a href='manifest.json'>設定與版本</a> · <a href='raw/'>原始結果</a></p>"
    )
    if cfg["models"] == ["tiny"]:
        add(
            "<aside>CPU 隨機權重流程驗證。不可據此推論實際模型品質與 GPU 效能。</aside>"
        )
    add(
        "<p>倍率表示目標 token 預算。記憶體含保留的偏置、量化尺度和輸出緩衝。Prefill KV 是活躍張量計帳，另列 PyTorch 實測峰值。Decode 不含首個 token。帶 ref 的基線為本地變體。</p>"
    )
    from scripts.architecture import draw

    draw(figs / "architecture.svg")
    add('<img src="figures/architecture.svg" alt="KVQuota compression architecture">')
    missing = set(cfg["tasks"]) - set(r["task"] for r in raw)
    add(
        "<aside>目前無有效結果的任務　"
        + esc(", ".join(sorted(missing)) or "無")
        + "<br>外部官方基線與 MANTA 未納入本地實作的比較。NCU　"
        + esc(str(profile or "尚未量測"))
        + "</aside>"
    )
    for p in out.glob("*.unavailable.json"):
        add("<pre>" + esc(read(p)["reason"]) + "</pre>")
    gates = []
    for mi, model in enumerate(cfg["models"]):
        group = [r for r in raw if r["model"] == model]
        if not group:
            continue
        add("<h2>" + esc(model) + "</h2>")

        def figsave(fig, key, caption):
            stem = f"m{mi}-{key}"
            for ext in ["svg", "png"]:
                fig.savefig(figs / (stem + "." + ext), bbox_inches="tight")
            plt.close(fig)
            add(
                f'<figure><img loading="lazy" src="figures/{stem}.svg"><figcaption>{esc(caption)} · <a href="figures/{stem}.png">PNG</a></figcaption></figure>'
            )

        def gate(name, passed, evidence):
            gates.append(
                dict(
                    model=model,
                    check=name,
                    status="待驗證"
                    if passed is None
                    else ("通過" if passed else "未達標"),
                    evidence=evidence,
                )
            )

        paired = out / "paired-ppl.json"
        if paired.exists() and model in read(paired)["config"]["models"]:
            points = read(paired)["rows"]
            add("<h3>WikiText-2 診斷 · 每個長度取前三個視窗</h3>")
            add(
                '<p>每個長度內對照相同 token，4K 與 8K 覆蓋的總字數不同。<a href="paired-ppl.json">逐窗數據與設定</a></p>'
            )
            ordered = sorted(set(r["length"] for r in points))
            fig, axes = plt.subplots(
                1, len(ordered), figsize=(11, 3.4), squeeze=False, layout="constrained"
            )
            for ax, n in zip(axes.flat, ordered):
                block = [r for r in points if r["length"] == n]
                for i, r in enumerate(block):
                    color = {"full": "#233952", "gesc": "#008978", "sink4": "#d46a36"}[
                        r["method"]
                    ]
                    ax.barh(i, r["ppl"], height=0.6, color=color)
                    ax.annotate(
                        f"{r['ppl']:.2f}",
                        (r["ppl"], i),
                        xytext=(4, 0),
                        textcoords="offset points",
                        va="center",
                        size=9,
                    )
                ax.set_yticks(range(len(block)), [label(x) for x in block])
                ax.invert_yaxis()
                ax.set_xlim(0, max(r["ppl"] for r in points) * 1.2)
                ax.set_title(f"{n:,} tokens", weight="bold")
                ax.set_xlabel("Perplexity (lower is better)")
            figsave(
                fig,
                "paired",
                "每個視窗重新建立 KV。sink4 保留開頭四個 token，總配額不變。",
            )
            add(
                table(points, ["length", "method", "ratio", "tokens", "ppl", "windows"])
            )
        system = [r for r in group if r["task"] == "system"]
        focus = [
            r
            for r in system
            if r["method"] in ["gesc", "triton", "int8", "full", "fp8", "sink4"]
        ]
        for b in cfg["batches"]:
            sub = [r for r in focus if r["batch"] == b]
            if not sub:
                continue
            if len(cfg["lengths"]) == 1:
                continue
            labels = sorted(set(map(label, sub)))
            fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
            for ax, (field, title, scale) in zip(
                axes.flat,
                [
                    ("ttft_ms", "TTFT (ms)", 1),
                    ("decode_tps", "Decode (tok/s)", 1),
                    ("e2e_tps", "End-to-end (tok/s)", 1),
                    ("decode_bytes", "Decode cache (MiB)", 2**20),
                ],
            ):
                for i, l in enumerate(labels):
                    rs = sorted(
                        [r for r in sub if label(r) == l], key=lambda r: r["length"]
                    )
                    ax.plot(
                        [r["length"] for r in rs],
                        [r[field] / scale for r in rs],
                        marker="o",
                        markersize=4,
                        label=l,
                        color=colors[i],
                    )
                ax.set_title(title, loc="left", weight="bold")
                ax.grid(axis="y", alpha=0.2)
                ax.set_xticks(
                    cfg["lengths"],
                    [
                        str(n // 1024) + "K" if n >= 1024 else str(n)
                        for n in cfg["lengths"]
                    ],
                )
                ax.set_xlabel("Prompt tokens")
            fig.legend(
                *axes.flat[0].get_legend_handles_labels(),
                loc="outside upper center",
                ncols=4,
                frameon=False,
            )
            figsave(
                fig,
                "system-" + str(b),
                f"Batch {b} · 相同輸入長度，逐項計算正式試次中位數。缺失或 OOM 不補零。",
            )
        for n in cfg["lengths"]:
            view = sorted(
                [r for r in system if r["length"] == n and r["batch"] == 1], key=label
            )
            task = "random-ppl" if model == "tiny" else "wikitext"
            ppl = {
                label(r): r["ppl"]
                for r in group
                if r["task"] == task and r["length"] == n
            }
            if view:
                specs = [
                    ("ttft_ms", "TTFT (ms)"),
                    ("e2e_tps", "End-to-end (tok/s)"),
                    ("decode_tps", "Decode (tok/s)"),
                    ("tax_pct", "Compression (%)"),
                ]
                if ppl:
                    specs.append(("ppl", "PPL"))
                fig, axes = plt.subplots(
                    1,
                    len(specs),
                    sharey=True,
                    figsize=(13, max(3, len(view) * 0.29 + 1)),
                    layout="constrained",
                )
                for ax, (field, title) in zip(axes, specs):
                    for i, r in enumerate(view):
                        val = ppl.get(label(r)) if field == "ppl" else r[field]
                        if val is None:
                            continue
                        color = {
                            "gesc": "#008978",
                            "full": "#253856",
                            "triton": "#2574ab",
                            "sink4": "#d46a36",
                        }.get(r["method"], "#94a8ba")
                        ax.barh(i, val, height=0.61, color=color)
                        ax.annotate(
                            f"{val:.3g}",
                            (val, i),
                            xytext=(3, 0),
                            textcoords="offset points",
                            va="center",
                            fontsize=8,
                        )
                    ax.set_title(title, fontsize=10, weight="bold")
                    ax.set_xlim(right=ax.get_xlim()[1] * 1.35)
                    ax.set_yticks(
                        range(len(view)), [label(r) for r in view], fontsize=9
                    )
                    ax.tick_params(left=False)
                axes[0].invert_yaxis()
                figsave(
                    fig,
                    f"ablation-{n}",
                    f"{n} tokens · Batch 1。綠色為 KVQuota，藍色為 Triton，橙色為額外的開頭保留對照。"
                    + (f" PPL 取自 {task}。" if ppl else ""),
                )
            sys1 = {label(r): r for r in system if r["length"] == n and r["batch"] == 1}
            a = [
                r
                for r in group
                if r["length"] == n
                and r["task"]
                in ("needle", "tracking", "ruler-vt", "ruler-multi", "longbench")
                and label(r) in sys1
                and r["method"] in cfg["methods"]
            ]
            if a:
                tasks = sorted(set(r["task"] for r in a))
                labels = sorted(set(map(label, a)))
                fig, axes = plt.subplots(
                    1,
                    len(tasks),
                    figsize=(max(8, 4 * len(tasks)), 4.6),
                    squeeze=False,
                    layout="constrained",
                )
                for ax, task in zip(axes.flat, tasks):
                    pts = []
                    for r in a:
                        if r["task"] != task:
                            continue
                        l = label(r)
                        x, y = sys1[l]["decode_tps"], r["accuracy"]
                        pts.append((x, y))
                        i = labels.index(l)
                        ax.scatter(
                            x,
                            y,
                            label=l,
                            color=colors[i % len(colors)],
                            marker=["o", "s", "^"][i % 3],
                            s=48,
                        )
                    front = []
                    for x, y in sorted(pts, reverse=True):
                        if not front or y > front[-1][1]:
                            front.append((x, y))
                    ax.plot(*zip(*front), linestyle="--", color="#52677a", alpha=0.6)
                    ax.set(
                        title=task,
                        xlabel="Decode (tok/s)",
                        ylabel="Answer match",
                        ylim=(-0.05, 1.05),
                    )
                    ax.grid(alpha=0.18)
                handles = {}
                for ax in axes.flat:
                    handles.update(dict(zip(*reversed(ax.get_legend_handles_labels()))))
                fig.legend(
                    handles.values(),
                    handles.keys(),
                    loc="outside upper center",
                    frameon=False,
                    ncols=4,
                )
                figsave(
                    fig,
                    f"pareto-{n}",
                    f"{n} tokens · 同配置的獨立品質與吞吐試次，虛線為非支配點。",
                )
            drift = [
                r
                for r in group
                if r["length"] == n
                and r.get("turn_kl")
                and r["method"] in ("finite", "gesc", "quadratic", "iso", "sink4")
            ]
            if drift:
                fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
                for j, r in enumerate(drift):
                    ax.plot(
                        range(1, 6), r["turn_kl"], "o-", label=label(r), color=colors[j]
                    )
                ax.axhline(0.035, ls=":", color="#c04030")
                ax.set(
                    xlabel="Turn", ylabel="KL (full || compressed)", xticks=range(1, 6)
                )
                ax.legend(frameon=False)
                figsave(
                    fig,
                    f"drift-{n}",
                    f"{n} tokens · 每輪回答首位置，固定真實答案續接。",
                )
            probe = next(
                (r["errors"] for r in group if r["task"] == "p99" and r["length"] == n),
                None,
            )
            if probe:
                fig, ax = plt.subplots(figsize=(8, 2.3), layout="constrained")
                ax.barh(list(probe), list(probe.values()), color=colors[1:5])
                ax.set_xlabel("Worst-head p99 relative L2")
                figsave(
                    fig,
                    f"p99-{n}",
                    f"{n} tokens · 16×，使用完整模型最後一塊的 Query 抽樣。",
                )
                base = probe["quadratic"]
                gate(
                    f"{n} p99 降低 50%",
                    probe["gesc"] <= base * 0.5 if base else None,
                    str(probe),
                )
            if "gesc / 16x" in sys1:
                r = sys1["gesc / 16x"]
                fig, ax = plt.subplots(figsize=(9, 2.5), layout="constrained")
                ax.bar(range(1, len(r["budgets"]) + 1), r["budgets"], color="#008978")
                ax.set(xlabel="Layer", ylabel="KV slots")
                figsave(fig, f"quota-{n}", f"{n} tokens · 固定總預算下的靜態逐層配額。")
        add(
            "<details open><summary>系統數據與消融</summary>"
            + table(system, cols[1:5] + cols[7:16])
            + "</details>"
        )
        add(
            "<details><summary>品質結果與樣本數</summary>"
            + table(
                [r for r in group if "ppl" in r or "accuracy" in r],
                cols[1:6] + cols[17:22],
            )
            + "</details>"
        )
        tr = [
            r
            for r in system
            if r["method"] == "triton" and r["ratio"] == 16 and r["slots"]
        ]
        gate(
            "切分核心 · 零空桶與零 local sector 流量",
            all(r["empty_pct"] == 0 for r in tr) and profile["local_sector_bytes"] == 0
            if tr and profile.get("status") == "ok"
            else None,
            str(profile),
        )
        gate(
            "壓縮稅 <0.8%",
            max(r["tax_pct"] for r in tr) < 0.8 if tr else None,
            str([round(r["tax_pct"], 2) for r in tr]),
        )
        drift = next(
            (
                r["turn_kl"]
                for r in group
                if r["length"] == 65536
                and r["method"] == "gesc"
                and r["ratio"] == 16
                and r["task"] == "turns"
            ),
            None,
        )
        gate("64K 五輪 KL ≤0.035", max(drift) <= 0.035 if drift else None, str(drift))
        for b in cfg["batches"]:
            z = {
                label(r): r for r in system if r["length"] == 65536 and r["batch"] == b
            }
            for l in ["gesc / 8x", "gesc / 16x", "triton / 16x"]:
                if "full" in z and l in z:
                    speed = z["full"]["ttft_ms"] / z[l]["ttft_ms"]
                    frac = z[l]["live_kv_bytes"] / z["full"]["live_kv_bytes"]
                    gate(
                        f"64K B{b} {l} TTFT ≥3×、KV 計帳 ≤25%",
                        speed >= 3 and frac <= 0.25,
                        f"{speed:.2f}× / {frac:.2%}",
                    )
                else:
                    gate(f"64K B{b} {l}", None, "缺少同批次 64K 對照")
        gate("官方基線 Pareto 包絡", None, "本地參考基線不能替代官方結果")
    add("<h2>驗收證據</h2>" + table(gates, ["model", "check", "status", "evidence"]))
    add(
        "<h2>缺失、錯誤與 OOM</h2>"
        + table([r for r in rows if r["status"] != "ok"], cols[:7] + ["reason"])
    )
    (out / "checks.json").write_text(json.dumps(gates, ensure_ascii=False, indent=2))
    tmp = out / "index.tmp"
    tmp.write_text("".join(content) + "</html>")
    tmp.replace(out / "index.html")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
