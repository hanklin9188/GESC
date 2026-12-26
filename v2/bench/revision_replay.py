"""Offline interventions on one layer, aligned to a common teacher-forced suffix."""

import hashlib
import torch as t
from gesc.cache import Pool, Options, append, write
from gesc.engine import Engine, attend
from gesc.tree import tree
from gesc.cost import probes, score
from gesc.solver import parallel


def four(q, k, v, n, labels, m, visible=None, center=None):
    # [heads, positions, d]. q is unscaled. No materialized [Q, K, d].
    typ = t.float64 if k.dtype == t.float64 else t.float32
    q, k, v, n = [x.to(typ) for x in (q, k, v, n)]
    if labels.shape != n.shape or labels.min() < 0 or labels.max() >= m:
        raise ValueError("labels")
    mu, nu, count = write(Pool(k, v, n), labels, m)
    if (count <= 0).any():
        raise ValueError("empty group")
    q = q * k.shape[-1] ** -0.5
    raw = q @ k.transpose(1, 2) + n.log()[:, None]
    approx = q @ mu.transpose(1, 2) + count.log()[:, None]
    idx = labels[:, None].expand_as(raw)
    if visible is not None:
        raw = raw.masked_fill(~visible, -t.inf)
        valid = t.zeros_like(approx).scatter_add_(
            2, idx, visible.expand_as(raw).to(typ)
        )
        sizes = t.zeros_like(approx).scatter_add_(2, idx, t.ones_like(raw))
        if ((valid > 0) & (valid < sizes)).any():
            raise ValueError("mask cuts a merged group")
        approx = approx.masked_fill(valid == 0, -t.inf)
    p = raw.softmax(-1)
    ph = approx.softmax(-1)
    group = t.zeros_like(approx).scatter_add_(2, idx, p)
    maximum = t.full_like(approx, -t.inf).scatter_reduce_(2, idx, raw, "amax")
    un = (raw - maximum.gather(2, idx)).masked_fill(~t.isfinite(raw), -t.inf).exp()
    cond = un / t.zeros_like(approx).scatter_add_(2, idx, un).gather(2, idx).clamp_min(
        1
    )
    y = {
        "00": ph @ nu,
        "10": group @ nu,
        "01": (ph.gather(2, idx) * cond) @ v,
        "11": (group.gather(2, idx) * cond) @ v,
    }
    ref = p @ v
    t.testing.assert_close(
        y["11"], ref, atol=2e-5 if typ == t.float32 else 1e-11, rtol=2e-5
    )
    if center is not None:
        logw = (k * center[:, None].to(typ)).sum(-1) * k.size(-1) ** -0.5 + n.log()
        maxi = t.full_like(count, -t.inf).scatter_reduce_(1, labels, logw, "amax")
        weights = (logw - maxi.gather(1, labels)).exp()
        y["tilt"] = ph @ write(Pool(k, v, weights), labels, m).v
    return y, ref


def choose(x, past, future, opt, policy):
    h, A, d = x.k.shape
    tr = tree(A - opt.w - opt.sink, x.k.device, opt.tile)
    if policy.startswith("P"):
        probe, offset = probes(past, h, opt.w, int(policy[1:]))
        indices = offset[: probe.size(1) // (past.size(1) // h)] + A
    else:
        indices = (
            t.arange(32, device=past.device)
            if policy == "transfer"
            else t.linspace(0, future.size(2) - 1, int(policy[1:]), device=past.device)
            .round()
            .long()
        )
        probe = future.index_select(2, indices).reshape(h, -1, d)
        offset = None
    labels = []
    features = []
    for i in range(h):
        cs = score(
            tr,
            *(a[i : i + 1] for a in x),
            probe[i : i + 1],
            sink=opt.sink,
            offset=offset,
            detail=True,
        )
        cut = parallel(tr, cs, opt.m - opt.sink - opt.w, opt.iterations)
        lab = (
            t.zeros(tr.n, dtype=t.long, device=past.device)
            .scatter_(0, tr.start[cut.ids[0]], 1)
            .cumsum(0)
            - 1
        )
        merged = lab[tr.start] == lab[tr.end - 1]
        vals = [cs.details[name][0, merged].sum(0) for name in ("mass", "mix", "ell")]
        features.append(
            t.stack(
                [
                    vals[0].mean(),
                    vals[0].quantile(0.95),
                    vals[1].mean(),
                    vals[2].mean(),
                    vals[2].var(unbiased=False),
                    lab.bincount().float().max(),
                ]
            )
        )
        ids = t.arange(A, device=past.device)
        ids[opt.sink : A - opt.w] = lab + opt.sink
        ids[-opt.w :] = t.arange(opt.m - opt.w, opt.m, device=past.device)
        labels.append(ids)
        del cs
    return t.stack(labels), t.stack(features).mean(0).tolist(), indices


def losses(lp, ref, gold):
    return t.stack(
        [
            (ref.exp() * (ref - lp)).sum(-1),
            -lp.gather(-1, gold[:, None]).flatten(),
            (ref.argmax(-1) == lp.argmax(-1)).float(),
        ],
        1,
    )


def margins(d):
    z, v, w, u = [d[k] for k in ("00", "10", "01", "11")]
    return dict(
        G_Z=float((z - v + w - u) / 2),
        G_V=float((z - w + v - u) / 2),
        interaction=float(z - v - w + u),
    )


def replay(net, ids, cfg, doc, emit, extra=None):
    T = cfg["T"]
    opt = Options(
        cfg["m"], w=cfg["window"], tile=cfg["tile"], iterations=cfg["iterations"]
    )
    e = Engine(net, Options(T, "full", opt.w), cfg["chunk"], mode="A")
    for hidden in e.ingest(ids[:, :T]):
        pass
    initial = net.lm_head(hidden[:, -1]).float().log_softmax(-1)
    emit(
        "prefill",
        dict(
            doc_id=doc,
            n_tokens=1,
            nll_sum=-float(initial[0, ids[0, T]]),
            gold=int(ids[0, T]),
            prediction=int(initial.argmax()),
            first_entropy=-float((initial.exp() * initial).sum()),
        ),
    )
    gold = ids[0, T + 1 :]
    query = ids[:, T:-1]
    pos = t.arange(T, T + query.size(1), device=ids.device)
    frozen = {}

    def forward(layer=None, replacement=None, record=False):
        def tap(i, q, k, v, step=None):
            if i == layer:
                return replacement.to(q.dtype)
            pool = append(e.hist[i], k, v)
            out = attend(q, pool.k, pool.v)
            if record and i in cfg["layers"]:
                frozen[i] = (q, pool, out)
            return out

        e.layer = tap
        try:
            return net.lm_head(e.forward(query, pos))[0].float().log_softmax(-1)
        finally:
            del e.layer

    residual = {}

    def capture(i):
        def save(mod, args):
            residual[i] = args[0]

        return save

    hooks = [
        e.layers[i].input_layernorm.register_forward_pre_hook(capture(i))
        for i in cfg["layers"]
    ]
    try:
        teacher = forward(record=True)
    finally:
        for hook in hooks:
            hook.remove()
    for layer, (q, pool, original) in frozen.items():
        h = pool.k.size(1)
        g = q.size(1) // h
        x = Pool(*(a[0, :, :T] for a in pool))
        past = e.recent[layer]
        Q = q.size(2)
        tail = t.arange(Q, device=q.device)
        visible = t.arange(T + Q, device=q.device) <= T + tail[:, None]
        for policy in ("P8", "P32", "F8", "F127", "transfer"):
            labels, feat, idx = choose(x, past, q, opt, policy)
            base = dict(
                doc_id=doc,
                layer=layer,
                probe_policy=policy,
                oracle=not policy.startswith("P"),
                features=feat,
                cut_id=hashlib.sha256(labels.cpu().numpy().tobytes()).hexdigest()[:16],
                probe_ids=idx.tolist(),
            )
            all_labels = t.cat([labels, (opt.m + tail).expand(h, -1)], 1)
            parts = {}
            refs = []
            for i in range(h):
                a = slice(i * g, (i + 1) * g)
                y, ref = four(
                    q[0, a],
                    *(z[0, i : i + 1].expand(g, *z.shape[2:]) for z in pool),
                    all_labels[i : i + 1].expand(g, -1),
                    opt.m + Q,
                    visible,
                    probes(past, h, opt.w, opt.p)[0][i].float().mean(0).expand(g, -1),
                )
                refs.append(ref)
                for name, value in y.items():
                    parts.setdefault(name, []).append(value)
            ys = {k: t.cat(v)[None] for k, v in parts.items()}
            ref = t.cat(refs)[None]
            # Anchor at the actual BF16 output to avoid treating FlashAttention rounding as compression error.
            delta = {k: v - ref for k, v in ys.items()}
            if policy == "P8":
                ez = ys["10"] - ys["00"]
                ev = ref - ys["10"]
                from .revision_stats import extension

                ext = extension(x, past, q, opt, labels)
                for j in range(h * g):
                    z = ez[0, j]
                    v = ev[0, j]
                    emit(
                        "decomposition",
                        dict(
                            base,
                            kv_head=j // g,
                            query_head=j,
                            mass_l2=z.norm().item(),
                            mix_l2=v.norm().item(),
                            cross_term=2 * (z * v).sum().item(),
                            attn_l2=(z + v).norm().item(),
                            **ext[j],
                        ),
                    )
            windows = [(1, 16), (17, 32), (33, 64), (65, Q), (1, Q)]
            if policy == "transfer":
                windows = [(33, Q)]
            for rep in ys if policy == "P8" else ("00", "tilt"):
                lp = forward(layer, original.float() + delta[rep])
                vals = losses(lp, teacher, gold)
                sq = delta[rep].square().sum((0, 1, 3))
                for lo, hi in windows:
                    mask = (tail >= lo - 1) & (tail < hi)
                    for exclude in [False, True] if policy == "F8" else [False]:
                        valid = mask & ~t.isin(tail, idx) if exclude else mask
                        if not valid.any():
                            continue
                        kl, nll, acc = vals[valid].mean(0).tolist()
                        emit(
                            "replay",
                            dict(
                                base,
                                window=f"{lo}-{hi}",
                                representation=rep,
                                exclude_probes=exclude,
                                oracle=base["oracle"] or rep in ("10", "01", "11"),
                                kl=kl,
                                nll_sum=nll * int(valid.sum()),
                                n_tokens=int(valid.sum()),
                                top1_match=acc,
                                attn_sq=float(sq[valid].mean()),
                            ),
                        )
            if extra:
                forward.pool = pool
                diagnostic(
                    net,
                    e,
                    pos,
                    residual[layer],
                    emit,
                    *extra,
                    base,
                    x,
                    labels,
                    past,
                    q,
                    original,
                    delta["00"],
                    forward,
                    teacher,
                    gold,
                )


def diagnostic(
    net,
    e,
    pos,
    resid,
    emit,
    do_rank,
    do_fisher,
    base,
    x,
    labels,
    past,
    q,
    original,
    delta,
    forward,
    teacher,
    gold,
):
    from .revision_stats import spectrum
    from gesc.engine import rotate

    layer = base["layer"]
    h, A, d = x.k.shape
    g = q.size(1) // h
    if do_rank and base["probe_policy"] == "P8":
        p, _ = probes(past, h, 64, 8)
        for i in range(h):
            sizes = labels[i].bincount()
            for size in sizes.unique().tolist():
                if size < 2:
                    continue
                group = t.where(sizes == size)[0][0]
                chosen = t.where(labels[i] == group)[0]
                for rand in (False, True):
                    ids = t.randperm(A, device=q.device)[:size] if rand else chosen
                    for center in (False, True):
                        emit(
                            "spectrum",
                            dict(
                                base,
                                kv_head=i,
                                query_head=i * g,
                                random=rand,
                                **spectrum(
                                    x.k[i, ids],
                                    x.v[i, ids],
                                    p[i, :8],
                                    q[0, i * g],
                                    center,
                                ),
                            ),
                        )
    if not do_fisher or base["probe_policy"] == "transfer":
        return
    # FP32 suffix on the first four teacher positions. Freeze all earlier KVs.
    n = 4
    net0 = net.model
    c, s = net0.rotary_emb(resid[:, :n], pos[None, :n])

    def linear(mod, a):
        return t.nn.functional.linear(a, mod.weight.float())

    def norm(mod, a):
        return (
            a
            * t.rsqrt(a.square().mean(-1, True) + mod.variance_epsilon)
            * mod.weight.float()
        )

    def suffix(y):
        u = resid[:, :n].float()
        for j in range(layer, len(e.layers)):
            l = e.layers[j]
            att = l.self_attn
            if j > layer:
                r = norm(l.input_layernorm, u)
                Q, K, V = [
                    linear(mod, r).view(1, n, -1, d).transpose(1, 2)
                    for mod in (att.q_proj, att.k_proj, att.v_proj)
                ]
                Q, K = [
                    rotate(z, c[:, None].float(), s[:, None].float()) for z in (Q, K)
                ]
                K, V = [
                    t.cat([a.float(), b], 2).repeat_interleave(g, 1)
                    for a, b in zip(e.hist[j][:2], (K, V))
                ]
                logit = (Q @ K.transpose(2, 3)) * d**-0.5
                mask = (
                    t.arange(A + n, device=q.device)
                    > A + t.arange(n, device=q.device)[:, None]
                )
                y = logit.masked_fill(mask, -t.inf).softmax(-1) @ V
            u = u + linear(att.o_proj, y.transpose(1, 2).reshape(1, n, -1))
            r = norm(l.post_attention_layernorm, u)
            u = u + linear(
                l.mlp.down_proj,
                t.nn.functional.silu(linear(l.mlp.gate_proj, r))
                * linear(l.mlp.up_proj, r),
            )
        return linear(net.lm_head, norm(net0.norm, u))[0].log_softmax(-1)

    y = original[:, :, :n].float()
    ref = suffix(y)
    pair = t.where(labels[0].bincount() == 2)[0]
    variants = [("multi", delta[:, :, :n], base["features"])]
    if len(pair):
        pick = t.where(labels[0] == pair[0])[0]
        # Only this group changes. Include the full causal suffix in the denominator.
        a = pick[0]
        # Recompute using full continuation KV saved by the caller.
        full = forward.pool
        k, v = [z[0, 0].float() for z in full[:2]]
        lab = t.arange(len(k), device=k.device)
        lab[pick[1]] = a
        lab[lab > pick[1]] -= 1
        mat, truth = four(
            q[0, :g, :n],
            k.expand(g, -1, -1),
            v.expand(g, -1, -1),
            full.n[0, 0].expand(g, -1),
            lab.expand(g, -1),
            len(k) - 1,
            t.arange(len(k), device=k.device)
            <= A + t.arange(n, device=k.device)[:, None],
        )
        change = t.zeros_like(y)
        change[0, :g] = mat["00"] - truth
        order = t.cat(
            [
                pick,
                t.arange(A, device=k.device)[
                    ~t.isin(t.arange(A, device=k.device), pick)
                ],
            ]
        )
        p, off = probes(past, h, 64, 8)
        z = score(
            tree(2, k.device),
            *(b[:1, order] for b in x),
            p[:1],
            offset=off,
            detail=True,
        ).details
        variants.append(
            (
                "single",
                change,
                [
                    float(z["mass"][:, 2].mean()),
                    0,
                    float(z["mix"][:, 2].mean()),
                    float(z["ell"][:, 2].mean()),
                ],
            )
        )
    for kind, change, features in variants:
        for step in (0.01, 0.05, 0.1):
            u = (suffix(y + step * change) - suffix(y - step * change)) / (2 * step)
            prob = ref.exp()
            fisher = float(
                0.5 * ((prob * u.square()).sum(-1) - (prob * u).sum(-1).square()).mean()
            )
            for alpha in (0.1, 0.25, 0.5, 1.0):
                val = losses(suffix(y + alpha * change), ref, gold[:n]).mean(0)
                emit(
                    "fisher",
                    dict(
                        base,
                        oracle=True,
                        kind=kind,
                        step=step,
                        alpha=alpha,
                        features=features,
                        attn_l2=float(change.norm()) * alpha,
                        fisher=fisher * alpha**2,
                        kl=float(val[0]),
                        nll_sum=float(val[1]) * n,
                        n_tokens=n,
                        top1_match=float(val[2]),
                    ),
                )
