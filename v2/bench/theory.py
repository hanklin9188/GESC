"""E1-3. Same input rows for all costs, with independent recomputation in FP64."""

import torch as t

from gesc.cost import score
from gesc.engine import sync
from gesc.reference import attention, cuts, representatives
from gesc.solver import exact, parallel, sequential
from gesc.tree import tree


def rank(x):
    return (x[None] < x[:, None]).sum(1) + 0.5 * (x[None] == x[:, None]).sum(1)


def corr(x, y):
    a, b = rank(x), rank(y)
    if not a.std() or not b.std():
        return None
    return float(t.corrcoef(t.stack((a, b)))[0, 1])


def diagnostics(q, k, v, seed):
    # Last 128 candidates, 32 protected, one KV group at a time.
    k, v = k[-160:].double(), v[-160:].double()
    q = q[:, -8:].double()
    g, p, d = q.shape
    q = q.flatten(0, 1)
    w = k.new_ones(len(k))
    tr = tree(128, k.device)
    offset = t.arange(-8, 0, device=k.device).repeat(g)
    c = score(tr, k[None], v[None], w[None], q[None], offset=offset, detail=True)
    a = c.details
    mask = a["visible"][0]
    ref = attention(q, k, v, w, mask)
    pairs = t.arange(128, 192, device=k.device)
    l, r = tr.left[pairs], tr.right[pairs]
    # Materialize each single edit into a fresh pool. Only the right child is masked.
    kc = k.repeat(len(pairs), 1, 1)
    vc = v.repeat(len(pairs), 1, 1)
    wc = w.repeat(len(pairs), 1)
    i = t.arange(len(l), device=k.device)
    kc[i, l] = (k[l] + k[r]) / 2
    vc[i, l] = (v[l] + v[r]) / 2
    wc[i, l] = 2
    wc[i, r] = 0
    true = (
        (attention(q, kc, vc, wc, mask) - ref)
        .norm(dim=-1)
        .reshape(len(l), g, p)
        .mean(-1)
    )
    dk = (k[l] - k[r]).norm(dim=-1)
    dv = (v[l] - v[r]).norm(dim=-1)
    fields = {
        "random": t.rand(len(l), generator=t.Generator().manual_seed(seed)).to(
            k.device
        ),
        "key cosine": 1 - t.nn.functional.cosine_similarity(k[l], k[r]),
        "key L2": dk,
        "value L2": dv,
        "GESC-local proxy": dk * (v.square().sum(-1).mean().sqrt() * dk + dv),
    }
    rows = []
    for head in range(g):
        y = true[:, head].cpu()
        scores = {
            **fields,
            **{
                name: a[name][0, pairs].reshape(len(l), g, p)[:, head].mean(1)
                for name in ["mass", "mix", "ell", "radius"]
            },
        }
        for name, x in scores.items():
            x = x.cpu()
            rows.append(
                dict(
                    experiment="E1",
                    method=name,
                    head=head,
                    spearman=corr(x, y),
                    regret=float(y[x.argmin()] - y.min()),
                    ties=len(x) - x.unique().numel(),
                    all_zero=not bool(y.any()),
                )
            )
    for m in (16, 32):
        sol = exact(tr, c.total, m)
        cut = sol.ids[0].tolist()
        K, V, N = representatives(tr, cut, k, v, w)
        compressed = attention(
            q,
            t.cat((K, k[128:])),
            t.cat((V, v[128:])),
            t.cat((N, w[128:])),
            t.cat((mask[:, :m], mask[:, 128:]), 1),
        )
        selected = []

        def descend(u):
            if u >= tr.n:
                selected.append(u)
                for child in tr.kids[u]:
                    descend(child)

        for u in cut:
            descend(u)
        x, y = tr.left[selected], tr.right[selected]
        R = (a["S"][0, x].exp() - a["S"][0, y].exp())[:, :, None] * (
            a["V"][0, x] - a["V"][0, y]
        )[:, None, :]
        na, nb = a["N"][0, x], a["N"][0, y]
        R *= ((na * nb) / (na + nb))[:, None, None]
        term = (
            a["dz"][0, selected, :, None] * (a["V"][0, selected, None, :] - compressed)
            + R
        ) / a["z"][0, :, None]
        err = (ref - compressed).norm(dim=-1)
        post = term.norm(dim=-1).sum(0)
        bound = a["ell"][0, selected].sum(0)
        t.testing.assert_close(term.sum(0), ref - compressed, atol=1e-9, rtol=1e-8)
        D = float(a["D"].item())
        for j, (e, post_b, B) in enumerate(
            zip(err.tolist(), post.tolist(), bound.tolist())
        ):
            fail = e > post_b + 1e-9 or post_b > B + 1e-9
            if fail:
                raise AssertionError("invalid E2 certificate")
            rows.append(
                dict(
                    experiment="E2",
                    method="exact",
                    m=m,
                    head=j // p,
                    probe=j % p,
                    error=e,
                    B_post=post_b,
                    B=B,
                    D=D,
                    ratio=e / B if B > 0 else None,
                    zero=B == 0,
                    uninformative=B > D,
                    violation=fail,
                )
            )
    return rows


def optimize(q, k, v):
    q = q[:, -4:].flatten(0, 1).double()
    k, v = k[-20:-4].double(), v[-20:-4].double()
    w = k.new_ones(16)
    tr = tree(16, k.device)
    c = score(tr, k[None], v[None], w[None], q[None])
    ref = attention(q, k, v, w)
    gpu_cost = score(tr, k[None].float(), v[None].float(), w[None], q[None].float())
    rows = []
    for m in (4, 8):

        def error(cut):
            return (
                (attention(q, *representatives(tr, cut, k, v, w)) - ref)
                .norm(dim=-1)
                .mean()
                .item()
            )

        oracle = min(error(cut) for cut in cuts(tr, m))
        optimum = exact(tr, c.total, m).upper.item()
        for method in ["equal", "greedy", "exact", "heap", "batch"]:
            start = sync(k.device)
            if method == "equal":
                ids = [i for i, (a, b) in enumerate(tr.nodes) if b - a == 16 // m]
                result = None
            else:
                if method == "exact":
                    result = exact(tr, c.total, m)
                elif method == "batch":
                    result = parallel(tr, gpu_cost, m)
                else:
                    result = sequential(tr, c, m, 0 if method == "greedy" else 12)
            elapsed = (sync(k.device) - start) * 1000
            if result is not None:
                ids = result.ids[0].tolist()
            value = c.total[0, ids].sum().item()
            lb = float(result.lower) if result else 0.0
            rows.append(
                dict(
                    experiment="E3",
                    method=method,
                    m=m,
                    upper=value,
                    lower=lb,
                    optimum=optimum,
                    suboptimal=value - optimum,
                    gap=value - lb,
                    error=error(ids),
                    oracle=oracle,
                    solve_ms=elapsed,
                    repairs=int(result.repairs) if result else 0,
                )
            )
    return rows
