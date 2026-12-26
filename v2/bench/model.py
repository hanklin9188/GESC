"""Paired model-level quality and timing with fully separated measurement paths."""

import torch as t

from gesc.cache import Options
from gesc.engine import Engine, sync

from .inputs import synthetic


def build(net, cfg, T, ratio, method, mode, chunk=None, **changes):
    opt = Options(
        T // ratio,
        method,
        cfg["window"],
        **dict(
            dict(p=cfg["p"], iterations=cfg["iterations"], tile=cfg["tile"]), **changes
        ),
    )
    if method in ("full", "biased"):
        opt = Options(T, method, cfg["window"])
    reserve = (
        max(cfg["reserve"], cfg["output"])
        if method in ("full", "biased")
        else cfg["reserve"]
    )
    e = Engine(net, opt, chunk or cfg["chunk"], reserve, mode)
    e.accelerate = True
    return e


def prefill(e, ids):
    e.reset()
    for x in e.ingest(ids):
        pass
    first = e.model.lm_head(x[:, -1:]).argmax(-1)
    e.freeze()
    return first


def trial(e, ids, cfg, graph):
    e.reset()
    d = e.device
    t.cuda.reset_peak_memory_stats(d)
    start_evt, middle_evt, end_evt = [
        t.cuda.Event(enable_timing=True) for _ in range(3)
    ]
    begin = sync(d)
    start_evt.record()
    for x in e.ingest(ids):
        pass
    first = e.model.lm_head(x[:, -1:]).argmax(-1)
    e.freeze()
    middle_evt.record()
    middle = sync(d)
    prepeak = t.cuda.max_memory_allocated()
    y, hit = e.generate(first, cfg["output"], graph)
    end_evt.record()
    end = sync(d)
    b = ids.size(0)
    dt = (end - middle) * 1000
    f = e.filled
    if not t.isfinite(x).all():
        raise ValueError("nonfinite hidden states")
    return dict(
        e.stats(),
        ttft_ms=1000 * (middle - begin),
        gpu_prefill_ms=start_evt.elapsed_time(middle_evt),
        gpu_decode_ms=middle_evt.elapsed_time(end_evt),
        decode_ms=dt,
        tpot_ms=dt / (cfg["output"] - 1),
        decode_tps=b * (cfg["output"] - 1) * 1000 / dt,
        tps=b * cfg["output"] / (end - begin),
        e2e_ms=(end - begin) * 1000,
        logical_bytes=sum(p.bytes() for p in e.pages),
        prefill_payload_peak=e.peak_payload,
        valid_slots=e.pages[0].m + f,
        allocated=t.cuda.memory_allocated(),
        reserved=t.cuda.memory_reserved(),
        peak_allocated=t.cuda.max_memory_allocated(),
        peak_reserved=t.cuda.max_memory_reserved(),
        peak_prefill=prepeak,
        graph_hit=hit,
        token_ids=y.tolist(),
    )


def timing(e, data, cfg, graph):
    e.accelerate = graph
    rows = []
    for j in range(-cfg["warmup"], cfg["repeats"]):
        x = data[j % len(data)]
        row = trial(e, x, cfg, graph)
        if j >= 0 or j == -cfg["warmup"]:
            rows.append(
                dict(
                    row,
                    request=j,
                    cold=j < 0,
                    graph=graph,
                    batch=len(x),
                    decode_tokens=cfg["output"],
                )
            )
    return rows


def quality(e, ids, T, teacher=None):
    # Score a fixed held-out suffix, never choose a cut using those future IDs.
    prefill(e, ids[:, :T])
    scores = []
    for j in range(T, ids.size(1) - 1):
        lp = e.next_logits(ids[:, j : j + 1])[:, 0].float().log_softmax(-1)
        scores.append(lp)
    scores = t.stack(scores, 1)
    nll = -scores.gather(-1, ids[:, T + 1 :, None]).mean().item()
    assert t.isfinite(scores).all()
    row = dict(nll=nll, nll_tokens=scores.size(1), kl=0.0, agreement=1.0)
    if teacher is not None:
        ref = teacher.to(scores.device)
        row.update(
            kl=float((ref.exp() * (ref - scores)).sum(-1).mean().clamp_min(0)),
            agreement=float((scores.argmax(-1) == ref.argmax(-1)).float().mean()),
        )
    return row, scores.cpu()


def retrieve(e, prompt, answers, tok, steps):
    first = prefill(e, prompt)
    ids = e.generate(first, steps)[0][0].tolist()
    if tok.eos_token_id in ids:
        ids = ids[: ids.index(tok.eos_token_id)]
    pred = tok.decode(ids, skip_special_tokens=True)
    import re

    hits = [
        bool(re.search(r"(?<!\d)" + re.escape(a) + r"(?!\d)", pred)) for a in answers
    ]
    return dict(
        prediction=pred,
        answers=answers,
        retrieval_correct=int(all(hits)),
        hit_fraction=sum(hits) / len(hits),
        early_hit=int(hits[0]),
    )


def question(tok, T, seed, device):
    ids, answers = synthetic(tok, T, "needle", seed)
    if len(ids) != T:
        raise ValueError("retrieval input length")
    return t.tensor([ids], device=device), answers
