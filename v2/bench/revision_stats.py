import math
import numpy as np
import torch as t
from gesc.tree import tree
from gesc.cost import probes, score


def extension(x, past, future, opt, labels):
    h, A, d = x.k.shape
    g = future.size(1) // h
    tr = tree(A - opt.w, x.k.device, opt.tile)
    p, _ = probes(past, h, opt.w, opt.p)
    result = []
    for i in range(h):
        det = score(tr, *(a[i : i + 1] for a in x), p[i : i + 1], detail=True).details
        merged = labels[i, tr.start] == labels[i, tr.end - 1]
        bound = det["ell"][0, merged].sum(0).view(g, 1, -1)
        dist = t.cdist(
            future[0, i * g : (i + 1) * g].float(), p[i].reshape(g, -1, d).float()
        )
        D = det["D"].item()
        if D == 0:
            assert not x.v[i].any()
            result.extend([dict(zero_output=True)] * g)
            continue
        ratio = (
            bound / D + 2 * x.k[i].float().norm(dim=-1).max() / math.sqrt(d) * dist
        ).amin(-1)
        for r in ratio:
            result.append(
                dict(
                    ext_ratio=r.mean().item(),
                    ge1=(r >= 1).float().mean().item(),
                    gt1=(r > 1).float().mean().item(),
                )
            )
    return result


def bootstrap(diff, seed):
    x = np.asarray(diff)
    means = np.random.default_rng(seed).choice(x, (10000, len(x))).mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(
        mean=float(x.mean()),
        low=float(lo),
        high=float(hi),
        n=len(x),
        suggested_n=max(
            2, math.ceil((2.8 * x.std(ddof=1) / max(abs(x.mean()), 1e-8)) ** 2)
        )
        if len(x) > 1
        else None,
    )


def quantile(residual, alpha=0.05):
    k = math.ceil((len(residual) + 1) * (1 - alpha))
    return max(0, sorted(residual)[k - 1]) if k <= len(residual) else math.inf


def tree_fit(x, y, depth=3):
    if not depth or len(x) < 8:
        return lambda a: np.full(len(a), y.mean())
    best = None
    for j in range(x.shape[1]):
        for z in np.quantile(x[:, j], [0.2, 0.4, 0.6, 0.8]):
            mask = x[:, j] <= z
            if mask.all() or not mask.any():
                continue
            cost = sum(y[m].var() * m.sum() for m in (mask, ~mask))
            if best is None or cost < best[0]:
                best = cost, j, z, mask
    if best is None:
        return lambda a: np.full(len(a), y.mean())
    _, j, z, m = best
    l, r = [tree_fit(x[b], y[b], depth - 1) for b in (m, ~m)]
    return lambda a: np.where(a[:, j] <= z, l(a), r(a))


def risk(records, emit):
    rows = [
        r
        for r in records
        if r["window"] in ("1-16", "17-32", "33-64", "65-127") and not r["oracle"]
    ]
    x = np.array(
        [
            r["features"]
            + [
                r["layer"],
                int(r["window"].split("-")[0]),
                int(r["representation"] == "tilt"),
                int(r["probe_policy"] == "P32"),
            ]
            for r in rows
        ]
    )
    doc = np.array([r["doc_id"] for r in rows])
    train, cal, test = [np.char.startswith(doc, k) for k in ("pilot", "cal", "test")]
    for key in ("kl", "attn_sq"):
        y = np.array([r[key] for r in rows])
        threshold = 0.002 if key == "kl" else float(np.median(y[train]))
        for name in ("mass", "linear", "tree"):
            a = x[:, :1] if name == "mass" else x
            a = np.c_[a, np.ones(len(a))]
            pred = (
                tree_fit(a[train], y[train])(a)
                if name == "tree"
                else a @ np.linalg.lstsq(a[train], y[train], rcond=None)[0]
            )
            res = y - pred
            pad = quantile([max(res[doc == i]) for i in np.unique(doc[cal])])
            accept = test & (pred + pad <= threshold)
            emit(
                "risk",
                dict(
                    target=key,
                    model=name,
                    width=pad if math.isfinite(pad) else "inf",
                    threshold=threshold,
                    exceed=float(
                        np.mean(
                            [max(res[doc == i]) > pad for i in np.unique(doc[test])]
                        )
                    ),
                    fallback=1 - float(accept.sum() / test.sum()),
                    accepted_risk=float(y[accept].mean()) if accept.any() else None,
                    mae=float(np.abs(res[test]).mean()),
                ),
            )


def allocate(options, budget):
    states = {0: (0.0, [])}
    for table in options:
        new = {}
        for used, (cost, plan) in states.items():
            for slots, loss in table.items():
                n = used + slots
                if n <= budget and (n not in new or cost + loss < new[n][0]):
                    new[n] = cost + loss, plan + [slots]
        states = new
    return states[budget]


def spectrum(k, v, past, future, center):
    d = k.size(1)
    k, v = k.float(), v.float()
    p = past.float() / d**0.5
    f = future.float() / d**0.5
    q0 = p.mean(0) if center else t.zeros_like(p[0])
    w = (k @ q0).softmax(0)
    mu = w @ v
    J = ((v - mu) * w[:, None]).T @ (k - w @ k)
    truth = (f @ k.T).softmax(-1) @ v
    linear = (f - q0) @ J.T
    error = lambda est: float((truth - mu - est).square().sum(-1).mean())
    info = dict(
        atoms=len(k),
        center=center,
        constant=error(0),
        linear=error(linear),
        extra_bytes=4 * d + 4,
    )
    # Spend one more KV by dividing the group into two count-weighted means.
    pair = list(zip(k.chunk(2), v.chunk(2)))
    weight = t.stack([f @ a.mean(0) + math.log(len(a)) for a, b in pair], 1).softmax(1)
    info["split"] = error(weight @ t.stack([b.mean(0) for a, b in pair]) - mu)
    for tag, mat in [("plain", J), ("weighted", J @ (p - q0).T / len(p) ** 0.5)]:
        u, s, _ = t.linalg.svd(mat, full_matrices=False)
        info[tag + "_rank"] = int((s > s.max() * 1e-5).sum())
        for r in (1, 2, 4, 8):
            if r > 1 and info["linear"] >= info["constant"]:
                break
            if r > min(len(k) - 1, len(s)):
                continue
            projected = linear @ u[:, :r] @ u[:, :r].T
            info[tag + str(r)] = error(projected)
            info[tag + str(r) + "_increment"] = error(projected) - info["linear"]
            info[tag + str(r) + "_tail"] = float(s[r:].square().sum())
    return info
