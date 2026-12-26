"""Teacher-forced evaluation is separate from all latency trials."""

import math
from statistics import mean

import torch as t

from gesc.engine import Engine

from .inputs import accuracy, batches, tensor


def ppl(e, seq, output):
    e.reset()
    ids = tensor(seq, e)
    loss = 0.0
    start = 0
    # Score boundary transitions too. Limit logits materialization to 128 positions.
    chunk = e.chunk
    suffix = min(output - 1, (len(seq) - 1) // 4)
    for part in ids[:, : -1 - suffix].split(chunk, 1):
        pos = t.arange(start, start + part.size(1), device=e.device)
        state = e.forward(part, pos, all_logits="hidden")
        e.seen += part.size(1)
        for a in state.split(128, 1):
            target = ids[:, start + 1 : start + 1 + a.size(1)]
            loss += t.nn.functional.cross_entropy(
                e.head(a).float().flatten(0, 1), target.flatten(), reduction="sum"
            )
            start += a.size(1)
    if suffix:
        e.freeze(suffix)
        for j in range(suffix):
            step = t.tensor([j], device=e.device)
            y = e.forward(ids[:, start : start + 1], e.seen + step, step)
            loss += t.nn.functional.cross_entropy(y[:, 0].float(), ids[:, start + 1])
            start += 1
    return float(loss), start


def answer(e, tok, seq, steps):
    e.reset()
    for y in e.ingest(tensor(seq, e)):
        pass
    e.freeze(steps - 1)
    ids = e.decode(y.argmax(-1), steps - 1)[0][0].tolist()
    if tok is None:
        return "".join(chr(i) for i in ids)
    if tok.eos_token_id in ids:
        ids = ids[: ids.index(tok.eos_token_id)]
    return tok.decode(ids, skip_special_tokens=True)


def evaluate(e, tok, n, cfg, task, teacher=None):
    scores = []
    samples = []
    logits = []
    kl = []
    loss = tokens = 0
    for j, (seq, answers) in enumerate(batches(task, tok, n, cfg)):
        if task in ("wikitext", "pg19", "random-ppl"):
            a, b = ppl(e, seq, cfg["output"])
            loss += a
            tokens += b
        elif task in ("turns", "dialogue"):
            e.reset()
            for i, part in enumerate(seq):
                for y in e.ingest(tensor(part, e)):
                    pass
                logq = y[0, 0].float().log_softmax(-1).cpu()
                if teacher is not None:
                    logp = teacher[j * 5 + i]
                    kl.append(float((logp.exp() * (logp - logq)).sum().clamp_min(0)))
                logits.append(logq)
                # Advance with a common reference continuation, keeping the same history.
                target = encode_answer(tok, answers[i])
                guess = []
                for z in target:
                    guess.append(int(y.argmax(-1)))
                    for y in e.ingest(tensor([z], e)):
                        pass
                scores.append(float(guess == target))
        else:
            pred = answer(e, tok, seq, cfg["output"])
            scores.append(accuracy(task, pred, answers))
            if j < 5:
                samples.append(dict(prediction=pred, answers=answers))
    if not tokens and not scores:
        raise FileNotFoundError(f"no eligible {task} samples for {n}")
    row = dict(samples=samples)
    if tokens:
        row.update(ppl=math.exp(loss / tokens), tokens=tokens)
    if scores:
        row.update(accuracy=mean(scores), trials=len(scores))
    if kl:
        row.update(turn_kl=[mean(kl[i::5]) for i in range(5)])
    return row, logits


def encode_answer(tok, a):
    from .inputs import encode

    return encode(tok, str(a))


def probe(model, ids, budget, cfg):
    """Counterfactual compression on FULL-context activations, sampled Q heads."""
    full = Engine(model, "full", budget, cfg["window"], cfg["chunk"], cfg["backend"])
    comp = Engine(
        model, "gesc", budget, cfg["window"], cfg["chunk"], cfg["backend"], cfg["tile"]
    )
    errors = {m: [] for m in ["gesc", "quadratic", "shared", "mass"]}

    def observe(i, q, k, v, pre):
        from gesc.cache import bias

        cache = comp.caches[i]
        cache.push(k, v, pre)
        if full.seen + k.size(-2) != ids.size(1):
            return
        old = full.history[i]
        K, V = (k, v) if old is None else (t.cat((old[0], k), 2), t.cat((old[1], v), 2))
        # Query the completed prefix using a deterministic sample of actual queries.
        query = q[:, :, :: max(1, q.size(2) // 128)]

        def read(a, b, beta=None):
            pieces = []
            for part in query.split(8, 2):
                out = t.nn.functional.scaled_dot_product_attention(
                    part,
                    a,
                    b,
                    attn_mask=None if beta is None else beta.unsqueeze(-2),
                    enable_gqa=True,
                )
                pieces.append(out.float())
            return t.cat(pieces, 2)

        ref = read(K, V)
        for mode in errors:
            st = cache.state
            y = read(st.k, st.v, bias(st, cache.g, mode).to(q.dtype))
            rel = (ref - y).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-7)
            errors[mode].append(t.quantile(rel, 0.99, dim=2).cpu())

    full.probe = observe
    for _ in full.ingest(ids):
        pass
    return {m: float(t.stack(a).max()) for m, a in errors.items()}
