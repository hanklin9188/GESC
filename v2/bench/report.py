"""Offline, auditable HTML. Bootstrap units are entire matched requests."""

import csv
import html
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#ccdae1",
        "axes.titleweight": "bold",
        "text.color": "#103249",
        "font.size": 10,
        "svg.fonttype": "none",
    }
)
colors = ["#167a73", "#da6638", "#3567a1", "#7951a1", "#78913a", "#576671"]


def read(p):
    return json.loads(p.read_text())


def group(data, keys):
    ans = defaultdict(list)
    for row in data:
        ans[tuple(row[k] for k in keys.split())].append(row)
    return ans


def write(path, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def avg(rows, key):
    a = [r[key] for r in rows if r.get(key) is not None]
    return mean(a) if a else None


def pct(x, p):
    return np.percentile(x, p).item() if len(x) else None


def ci(samples):
    a = np.asarray(samples)
    if len(a) < 2:
        return None, None
    means = np.random.default_rng(817).choice(a, (2000, len(a))).mean(1)
    return pct(means, 2.5), pct(means, 97.5)


def table(rows):
    if not rows:
        return "<p>尚無結果</p>"

    def fmt(x):
        if x is None:
            return "—"
        if isinstance(x, float):
            return f"{x:.5g}"
        return html.escape(str(x))

    cols = list(dict.fromkeys(k for row in rows for k in row))
    return (
        '<div class="scroll"><table><tr>'
        + "".join("<th>" + fmt(c) + "</th>" for c in cols)
        + "</tr>"
        + "".join(
            "<tr>" + "".join("<td>" + fmt(r.get(c)) + "</td>" for c in cols) + "</tr>"
            for r in rows
        )
        + "</table></div>"
    )


def main(out):
    config = read(out / "manifest.json")
    cfg = config["config"]
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    body = [
        """<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>KVQuota • Hierarchical KV</title>
    <style>body{max-width:1140px;margin:auto;padding:4vw;font:16px/1.65 system-ui;color:#143249}small{color:#147469;font-weight:700;letter-spacing:.13em}h1{line-height:1.25}h2{border-top:2px solid #148777;padding-top:18px;margin-top:38px}a{color:#0a726b}.scroll{overflow:auto;max-height:390px}table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap;width:100%}td,th{padding:7px;text-align:right;border-bottom:1px solid #dae3e9}th{background:#eff6f7;position:sticky;top:0}img{width:100%}aside{padding:14px;background:#edf6f6}summary{cursor:pointer}figure{margin:22px 0}</style>
    <small>KVQuota　/　ADDITIVE ATTENTION ERROR BOUNDS</small><h1>固定 KV 預算下，哪些合併最值得避免？</h1>"""
    ]
    add = body.append
    records = defaultdict(list)
    status = []
    for path in sorted((out / "raw").glob("*.json")):
        d = read(path)
        status.append(
            dict(
                job=path.stem,
                status=d["status"],
                seconds=d["elapsed"],
                reason=d.get("reason", "").splitlines()[-1:] or "",
            )
        )
        for row in d["rows"]:
            records[row["experiment"]].append({**d["tag"], **row})
    add(
        f"<p>{html.escape(cfg['model'])} · {config['gpu']} · BF16 · {len(status)} 個已有紀錄的工作</p>"
    )
    add(
        '<p><a href="manifest.json">模型與設定</a>　<a href="jobs.csv">進度</a>　<a href="requests.csv">逐請求</a>　<a href="raw/">原始記錄</a>　<a href="figures/">圖檔</a></p>'
    )
    add(
        "<aside>各層使用相同槽位預算。A 在完整 Prefill 後壓縮，B 在每塊 Attention 結束後更新。誤差證書只約束同一層、同一輸入的指定 Query。速度與生成品質分開測量。</aside>"
    )
    for file in ["nano.json", "profile.json", "appendix.txt"]:
        if (out / file).exists():
            add(
                "<details><summary>"
                + file
                + "</summary><pre>"
                + html.escape((out / file).read_text())
                + "</pre></details>"
            )
    add(
        '<p><a href="quality.csv">品質摘要</a>　<a href="speed.csv">時間摘要</a>　<a href="paired.csv">成對區間</a>　<a href="heldout.csv">未來 Query 分位數</a></p>'
    )
    write(out / "jobs.csv", status)
    for name, rows in records.items():
        write(out / (name + ".csv"), rows)

    def figsave(fig, name, caption):
        for ext in ["png", "svg"]:
            fig.savefig(figs / f"{name}.{ext}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        add(
            f'<figure><img src="figures/{name}.svg"><figcaption>{caption} · <a href="figures/{name}.png">PNG</a></figcaption></figure>'
        )

    fig, ax = plt.subplots(figsize=(12, 2.35))
    ax.set(xlim=(0, 12), ylim=(0, 2))
    ax.axis("off")
    for i, (title, sub) in enumerate(
        [
            ("Causal probes", "Post-RoPE Q, K\nVisible prefix + tail"),
            ("Merge costs", "Mass loss + mixing\nOne bound per node"),
            ("Budgeted cut", "Exact DP or dual\nRepair to M slots"),
            ("Decode", "Mean K, V + log n\nAbsolute position"),
        ]
    ):
        ax.text(
            i * 3 + 0.12, 1.4, title, fontsize=13, fontweight="bold", color=colors[0]
        )
        ax.text(i * 3 + 0.12, 0.65, sub, fontsize=10)
        if i < 3:
            ax.text(i * 3 + 2.45, 1, "→", fontsize=18)
    figsave(fig, "architecture", "從同一請求取樣，不使用未來 Query 選切分。")
    speed = records["E6-speed"]
    quality = records["E6-quality"]
    write(out / "requests.csv", quality + speed + records["E5-model"])
    full = {(r["T"], r["request"]): r for r in quality if r["method"] == "full"}
    qs = []
    for (T, m, r, mode), rs in group(quality, "T method ratio mode").items():
        ref = [full.get((T, a["request"])) for a in rs]
        row = dict(
            T=T,
            method=m,
            ratio=r,
            mode=mode,
            N=len(rs),
            PPL=math.exp(avg(rs, "nll")),
            KL=avg(rs, "kl"),
            top1=avg(rs, "agreement"),
            retrieval=avg(rs, "retrieval_correct"),
        )
        if all(ref):
            diff = [a["nll"] - b["nll"] for a, b in zip(rs, ref)]
            lo, hi = ci(diff)
            valid = [a for a, b in zip(rs, ref) if b["retrieval_correct"]]
            row.update(
                delta_pct=100 * math.expm1(mean(diff)),
                lo_pct=100 * math.expm1(lo) if lo is not None else None,
                hi_pct=100 * math.expm1(hi) if hi is not None else None,
                lost=1 - avg(valid, "retrieval_correct") if valid else None,
                gains=sum(
                    a["retrieval_correct"] > b["retrieval_correct"]
                    for a, b in zip(rs, ref)
                ),
            )
        qs.append(row)
    add(
        "<h2>生成品質與系統成本</h2><p>PPL 與完整詞彙 KL 只計固定前綴後的教師強制續文。檢索用獨立的雙數字問題。lost 是完整模型原本答對的題目中，壓縮後答錯的比例。區間採成對請求重抽樣。</p>"
    )
    add(table(qs))
    write(out / "quality.csv", qs)
    ss = []
    warm = [r for r in speed if not r["cold"]]
    ref = {
        (r["T"], r["batch"], r["graph"], r["request"]): r
        for r in warm
        if r["method"] == "full"
    }
    for (T, b, g, m, r, mode), rs in group(
        warm, "T batch graph method ratio mode"
    ).items():
        row = dict(T=T, batch=b, graph=g, method=m, ratio=r, mode=mode, N=len(rs))
        for field in [
            "tps",
            "decode_tps",
            "ttft_ms",
            "tpot_ms",
            "compress_ms",
            "recompact_ms",
            "logical_bytes",
            "peak_allocated",
            "peak_reserved",
            "graph_hit",
            "cost_upper",
            "gap",
            "repair_steps",
        ]:
            vals = [v[field] for v in rs if field in v]
            if vals:
                row[field] = median(vals)
        refs = [ref.get((T, b, g, v["request"])) for v in rs]
        if all(refs):
            delta = [a["e2e_ms"] - z["e2e_ms"] for a, z in zip(rs, refs)]
            lo, hi = ci(delta)
            saved = median([v["tpot_ms"] for v in refs]) - row["tpot_ms"]
            row.update(
                delta_ms=mean(delta),
                lo_ms=lo,
                hi_ms=hi,
                break_even=math.ceil(
                    max(0, row["ttft_ms"] - median([v["ttft_ms"] for v in refs]))
                    / saved
                )
                if saved > 0
                else None,
            )
        ss.append(row)
    add(table(ss))
    if (out / "controls.json").exists():
        controls = read(out / "controls.json")
        add(
            "<h3>同輸入的量化與 KVPareto 對照</h3><p>slots 與 BF16 壓縮方案保留等量代表，budget 在相同歷史資料位元組預算內增加代表。兩者打包後還原做品質量測。QC31 取本機既有配置和校準幾何重新執行，不比較已展開張量的速度。</p>"
        )
        if not controls["qc31_available"]:
            add("<aside>缺少適用的 QC31 幾何或配置，略過此對照。</aside>")
        control_rows = []
        for (T, method, ratio), rs in group(controls["rows"], "T method ratio").items():
            control_rows.append(
                dict(
                    T=T,
                    method=method,
                    budget_ratio=ratio,
                    M=rs[0]["M"],
                    encoded_bytes=rs[0]["encoded_bytes"],
                    requests=len(rs),
                    PPL=math.exp(avg(rs, "nll")),
                    KL=avg(rs, "kl"),
                    retrieval=avg(rs, "retrieval_correct"),
                )
            )
        add(table(control_rows))
        write(out / "controls.csv", control_rows)
    for (T,), items in group(qs, "T").items():
        fig, axes = plt.subplots(
            1,
            3,
            sharey=True,
            figsize=(11, max(2.7, 0.32 * len(items))),
            layout="constrained",
        )
        for ax, f, label in zip(
            axes,
            ["delta_pct", "KL", "retrieval"],
            ["PPL change (%)", "Full-vocabulary KL", "Retrieval accuracy"],
        ):
            for i, item in enumerate(items):
                if item.get(f) is None:
                    continue
                color = {"dual": colors[0], "exact": colors[2], "sink4": colors[1]}.get(
                    item["method"], "#637c8b"
                )
                ax.scatter(item[f], i, color=color, s=31)
                if f == "delta_pct" and item.get("lo_pct") is not None:
                    ax.plot([item["lo_pct"], item["hi_pct"]], [i, i], color=color)
            ax.set_yticks(
                range(len(items)),
                [f"{r['method']} {r['ratio']}x {r['mode']}" for r in items],
            )
            ax.grid(axis="x", alpha=0.2)
            ax.set_title(label)
            if f == "retrieval":
                ax.set_xlim(-0.05, 1.05)
            if f == "delta_pct":
                ax.set_xscale("symlog", linthresh=10)
        axes[0].invert_yaxis()
        figsave(
            fig,
            f"quality-{T}",
            f"{T} tokens · PPL 變化超出 ±10% 採對稱對數刻度。區間需要至少兩個成對請求。",
        )
    write(out / "speed.csv", ss)
    for (T, b, g), rs in group(ss, "T batch graph").items():
        rs.sort(
            key=lambda x: (x["method"] != "full", x["ratio"], x["mode"], x["method"])
        )
        fig, axes = plt.subplots(
            1,
            4,
            figsize=(12, max(2.5, len(rs) * 0.32)),
            sharey=True,
            layout="constrained",
        )
        for ax, (field, name, scale) in zip(
            axes,
            [
                ("ttft_ms", "TTFT (ms)", 1),
                ("decode_tps", "Decode (tok/s)", 1),
                ("tps", "End-to-end (tok/s)", 1),
                ("logical_bytes", "KV payload (MiB)", 2**20),
            ],
        ):
            for j, r in enumerate(rs):
                val = r[field] / scale
                ax.barh(
                    j,
                    val,
                    color={
                        "dual": colors[0],
                        "exact": colors[2],
                        "sink4": colors[1],
                        "full": "#173148",
                    }.get(r["method"], "#93a7b7"),
                )
                ax.annotate(
                    f"{val:.3g}",
                    (val, j),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                )
            ax.set_xlim(0, ax.get_xlim()[1] * 1.37)
            ax.set_title(name)
            ax.set_yticks(
                range(len(rs)), [f"{r['method']} {r['ratio']}x {r['mode']}" for r in rs]
            )
        axes[0].invert_yaxis()
        figsave(
            fig,
            f"time-{T}-{b}-{g}",
            f"{T} tokens · B{b} · {'CUDA Graph' if g else 'eager'} · 穩態中位數，冷啟記錄另存於 CSV。",
        )
    add("<h2>E1–E3　單次合併、證書與精確解</h2>")
    e1 = [
        dict(
            method=k[0],
            spearman=avg(rs, "spearman"),
            regret=avg(rs, "regret"),
            ties=avg(rs, "ties"),
            undefined=sum(x["spearman"] is None for x in rs),
        )
        for k, rs in group(records["E1"], "method").items()
    ]
    add(table(e1))
    if e1:
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.barh(
            [r["method"] for r in e1],
            [r["spearman"] if r["spearman"] is not None else np.nan for r in e1],
            color=colors[0],
        )
        ax.set_xlabel("Mean within-head Spearman correlation")
        figsave(
            fig,
            "ranking",
            "同一批候選，逐一實際合併後直接重算 Attention。全平手不填值。",
        )
    add(
        table(
            [
                dict(
                    m=k[0],
                    N=len(rs),
                    violations=sum(r["violation"] for r in rs),
                    zero=sum(r["zero"] for r in rs),
                    median=pct([r["ratio"] for r in rs if r["ratio"] is not None], 50),
                    p95=pct([r["ratio"] for r in rs if r["ratio"] is not None], 95),
                    trivial=avg(rs, "uninformative"),
                )
                for k, rs in group(records["E2"], "m").items()
            ]
        )
    )
    add(
        table(
            [
                dict(
                    method=k[0],
                    m=k[1],
                    **{
                        f: avg(rs, f)
                        for f in [
                            "upper",
                            "lower",
                            "suboptimal",
                            "gap",
                            "repairs",
                            "error",
                            "oracle",
                            "solve_ms",
                        ]
                    },
                )
                for k, rs in group(records["E3"], "method m").items()
            ]
        )
    )
    add("<h2>E4　未來 Query 的泛化</h2>")
    held = records["E4"]
    summary = []
    for k, rs in group(held, "T ratio history method p eta last").items():
        errs = [e for r in rs for e in r["l2"]]
        summary.append(
            dict(
                zip("T ratio history method p eta last".split(), k),
                p50=pct(errs, 50),
                p95=pct(errs, 95),
                p99=pct(errs, 99),
                worst_head=max(r["error"] for r in rs),
                extension_trivial=avg(rs, "uninformative"),
                violations=sum(r.get("extension_violations", 0) for r in rs),
            )
        )
    add(table(summary))
    write(out / "heldout.csv", summary)
    paired = []
    for key, rs in group(
        [r for r in held if r["p"] == cfg["p"] and not r["eta"] and not r["last"]],
        "T ratio history",
    ).items():
        byreq = group(rs, "request")
        for control in ("key", "uniform", "recent"):
            delta = []
            for req in byreq.values():
                a, b = [
                    avg([r for r in req if r["method"] == m], "error")
                    for m in ("dual", control)
                ]
                if a is not None and b is not None:
                    delta.append(a - b)
            if delta:
                lo, hi = ci(delta)
                paired.append(
                    dict(
                        T=key[0],
                        ratio=key[1],
                        history=key[2],
                        baseline=control,
                        requests=len(delta),
                        delta=mean(delta),
                        lo=lo,
                        hi=hi,
                    )
                )
    add(
        "<p>下表為 dual 減基線的平均絕對誤差差值。負值有利於 dual，95% 區間以整份請求重抽樣。</p>"
        + table(paired)
    )
    write(out / "paired.csv", paired)
    for (T, r), rs in group(
        [
            a
            for a in held
            if a.get("distance")
            and a["p"] == cfg["p"]
            and not a["eta"]
            and not a["last"]
        ],
        "T ratio",
    ).items():
        points = np.array([(d, e) for a in rs for d, e in zip(a["distance"], a["l2"])])
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.scatter(*points.T, s=5, alpha=0.18, color=colors[2])
        segments = np.array_split(points[points[:, 0].argsort()], min(10, len(points)))
        ax.plot(*np.array([x.mean(0) for x in segments]).T, "o-", color=colors[1])
        ax.set(
            xlabel="Distance to nearest causal probe", ylabel="Held-out attention L2"
        )
        figsave(
            fig,
            f"distance-{T}-{r}",
            f"{T} tokens · {r}× · 同一歷史，橘線為等樣本數分組均值。",
        )
    if records["E2"] and records["E3"]:
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
        for i, ((m,), rs) in enumerate(group(records["E2"], "m").items()):
            a.scatter(
                [r["B"] for r in rs],
                [r["error"] for r in rs],
                s=7,
                alpha=0.35,
                color=colors[i],
                label=f"m={m}",
            )
        maximum = max(r["B"] for r in records["E2"])
        a.plot([0, maximum], [0, maximum], "--", color="#648096")
        a.set(xlabel="Additive bound", ylabel="Observed L2")
        a.legend(frameon=False)
        for i, ((method,), rs) in enumerate(group(records["E3"], "method").items()):
            b.barh(
                i, avg(rs, "error") - avg(rs, "oracle"), color=colors[i % len(colors)]
            )
        b.set_yticks(
            range(len(set(r["method"] for r in records["E3"]))),
            list(dict.fromkeys(r["method"] for r in records["E3"])),
        )
        b.set_xlabel("Excess L2 over enumerated oracle")
        figsave(
            fig,
            "certificate",
            "左圖檢查指定 Probe 誤差，右圖用 16 葉小樹枚舉最低真實誤差。",
        )
    if records["E4-retrieval"]:
        add("<h3>Probe 選擇與雙數字檢索</h3>")
        add(
            table(
                [
                    dict(
                        T=k[0],
                        ratio=k[1],
                        p=k[2],
                        eta=k[3],
                        last=k[4],
                        requests=len(rs),
                        failure=1 - avg(rs, "retrieval_correct"),
                    )
                    for k, rs in group(
                        records["E4-retrieval"], "T ratio p eta last"
                    ).items()
                ]
            )
        )
    for (T, r), items in group(records["E5"], "T ratio").items():
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.1), layout="constrained")
        for i, ((method,), rs) in enumerate(group(items, "method").items()):
            lines = sorted(
                (j[0], avg(x, "error")) for j, x in group(rs, "rounds").items()
            )
            ax.plot(*zip(*lines), "o-", label=method, color=colors[i])
        ax.set(xlabel="Prefill chunks", ylabel="Held-out L2", xticks=cfg["rounds"])
        ax.legend(frameon=False)
        traces = [v for v in records["E5-model"] if v["T"] == T and v["ratio"] == r]
        if traces:
            points = sorted(
                (j[0], avg(x, "kl")) for j, x in group(traces, "rounds").items()
            )
            ax2.plot(*zip(*points), "o-", color=colors[1])
            ax2.set(
                xlabel="Prefill chunks",
                ylabel="Teacher-forced KL",
                xticks=cfg["rounds"],
            )
        else:
            ax2.axis("off")
        figsave(
            fig,
            f"rounds-{T}-{r}",
            f"{T} tokens · {r}× · 左圖固定教師 QKV，右圖使用每塊更新後的模型狀態。",
        )
    add("<h2>E5　重複合併與真實模型軌跡</h2>")
    add(
        table(
            [
                dict(
                    T=k[0],
                    ratio=k[1],
                    topology=k[2],
                    rounds=k[3],
                    error=avg(rs, "error"),
                    path=avg(rs, "common_path_length"),
                    ms=avg(rs, "compress_ms"),
                )
                for k, rs in group(records["E5"], "T ratio method rounds").items()
            ]
        )
    )
    add(
        table(
            [
                dict(
                    T=k[0],
                    ratio=k[1],
                    rounds=k[2],
                    KL=avg(rs, "kl"),
                    early=avg(rs, "early_hit"),
                    accuracy=avg(rs, "retrieval_correct"),
                )
                for k, rs in group(records["E5-model"], "T ratio rounds").items()
            ]
        )
    )
    add("<h2>失敗與限制</h2>" + table([r for r in status if r["status"] != "ok"]))
    add(
        "<p>exact 含 CPU 往返。snap 和 cosine 是本地對照法。未測到的外部框架、跨模型品質、硬體溢寫與正式服務排程均不作結論。</p></html>"
    )
    tmp = out / "index.tmp"
    tmp.write_text("".join(body))
    tmp.replace(out / "index.html")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
