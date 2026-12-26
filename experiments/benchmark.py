import statistics as st

import torch as t

from gesc.engine import sync

from .inputs import filler


def inputs(cfg, tok, n, b, device, trial=0):
    return t.tensor(
        [filler(tok, n, cfg["seed"] + j + trial * b) for j in range(b)], device=device
    )


def benchmark(e, cfg, tok, n, b):
    device = e.device
    rows = []
    for j in range(-cfg["warmup"], cfg["repeats"]):
        ids = inputs(cfg, tok, n, b, device, j)
        e.reset()
        if device.type == "cuda":
            t.cuda.reset_peak_memory_stats()
        start = sync(device)
        for y in e.ingest(ids):
            pass
        e.freeze(cfg["output"] - 1)
        first = y.argmax(-1)
        middle = sync(device)
        peak = t.cuda.max_memory_allocated() if device.type == "cuda" else None
        output, hit = e.decode(first, cfg["output"] - 1, cfg["graph"])
        end = sync(device)
        if j < 0:
            continue
        ms = (middle - start) * 1e3
        rows.append(
            dict(
                ttft_ms=ms,
                decode_tps=b * (cfg["output"] - 1) / (end - middle),
                e2e_tps=b * cfg["output"] / (end - start),
                peak_alloc_bytes=peak,
                live_kv_bytes=e.peak,
                decode_bytes=e.decode_bytes,
                tax_pct=e.cost() / ms * 100,
                empty_pct=100 * int(e.empty) / max(1, e.slots),
                slots=e.slots,
                graph_hit=hit if cfg["graph"] else None,
                first_ids=output[0, :8].tolist(),
            )
        )
    result = {
        k: st.median(row[k] for row in rows)
        for k, v in rows[0].items()
        if isinstance(v, (int, float))
    }
    if cfg["graph"]:
        result["graph_hit"] = st.mean(row["graph_hit"] for row in rows)
    result["empty_pct"] = max(r["empty_pct"] for r in rows)
    return dict(result, runs=rows, budgets=e.ms)
