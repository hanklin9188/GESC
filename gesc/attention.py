import torch as t
import torch.nn.functional as F


def attend(q, k, v, beta=None, backend="sdpa"):
    Q, K = q.size(-2), k.size(-2)
    if backend in ("fa2", "fa3") and beta is None:
        if backend == "fa3":
            from flash_attn_interface import flash_attn_func
        else:
            from flash_attn import flash_attn_func
        out = flash_attn_func(*(a.transpose(1, 2) for a in (q, k, v)), causal=Q > 1)
        return (out[0] if isinstance(out, tuple) else out).transpose(1, 2)
    if backend == "flex" and beta is not None:

        def score_mod(score, b, h, i, j):
            return t.where(j <= i + K - Q, score + beta[b, h, j], -float("inf"))

        return flex(q, k, v, score_mod=score_mod, enable_gqa=True)
    if beta is None and (Q == K or Q == 1):
        return F.scaled_dot_product_attention(q, k, v, is_causal=Q > 1, enable_gqa=True)
    if Q == 1:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=beta.unsqueeze(-2), enable_gqa=True
        )
    # Bound mask and fallback SDPA temporaries even for long contexts.
    part = max(1, min(Q, 8388608 // (q.size(0) * q.size(1) * K)))
    out = []
    for i in range(0, Q, part):
        a = q[..., i : i + part, :]
        mask = (
            t.arange(K, device=q.device)
            > t.arange(i, i + a.size(-2), device=q.device)[:, None] + K - Q
        )
        mask = t.zeros_like(mask, dtype=q.dtype).masked_fill(mask, -t.inf)
        if beta is not None:
            mask = mask + beta.unsqueeze(-2)
        out.append(
            F.scaled_dot_product_attention(a, k, v, attn_mask=mask, enable_gqa=True)
        )
    return t.cat(out, -2)


def flex(*args, **kw):
    global compiled
    if "compiled" not in globals():
        from torch.nn.attention.flex_attention import flex_attention

        compiled = t.compile(flex_attention, dynamic=False)
    return compiled(*args, **kw)
