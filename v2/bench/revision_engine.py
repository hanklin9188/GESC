from dataclasses import replace
import hashlib, subprocess, threading
import torch as t
from gesc.engine import Engine
from gesc.cache import Options
from gesc.hybrid import hybrid
from .model import trial, retrieve
from .inputs import synthetic, encode, filler
from .revision_replay import losses


def candidates(cfg):
    out = ["full", "biased", "snap", "dual", "sink4"]
    for rank in cfg["rankings"]:
        for pct in cfg["percentages"]:
            if round(cfg["m"] * pct / 100) >= cfg["window"] + 4:
                out.append(f"{rank}-{pct}")
    return out


class Experiment(Engine):
    def __init__(self, net, cfg, name, mode, plan=None, steps=128, audit=False):
        m = cfg["m"]
        if name in ("full", "biased"):
            m = cfg["T"]
        method = "dual" if name == "sink4" else name
        rank, pct = "snap", 50
        if "-" in name:
            method = "hybrid"
            rank, pct = name.split("-")[:2]
        self.budgets = dict(enumerate(plan or [m] * len(net.model.layers)))
        opt = Options(
            m,
            method,
            w=cfg["window"],
            sink=4 if method == "hybrid" or name == "sink4" else 0,
            p=cfg["p"],
            tile=cfg["tile"],
            iterations=cfg["iterations"],
            keep=int(pct) / 100,
            rank=rank,
            seed=cfg["seed"],
        )
        super().__init__(
            net,
            opt,
            cfg["chunk"],
            max(cfg["reserve"], steps)
            if method in ("full", "biased")
            else cfg["reserve"],
            mode,
            audit,
        )
        self.accelerate = self.device.type == "cuda"
        self.reset()

    def reset(self):
        super().reset()
        self.events = []
        self.ledger = []
        self.source = {}

    def compress(self, x, q):
        original = self.opt
        self.opt = replace(original, m=self.budgets[self.active_layer])
        try:
            if self.opt.method != "hybrid" or x.k.size(2) <= self.opt.m:
                return super().compress(x, q)
            begin = self.start()
            y, ids, exact, lost = hybrid(
                x, q, self.opt, self.audit, self.events if q.is_cuda else None
            )
            self.records.append((begin, self.start(), None))
            if self.audit:
                # Source map is diagnostic only. -1 is terminal, even after recompression.
                i = self.active_layer
                prev = self.source.get(i)
                if prev is None:
                    src = ids
                else:
                    old = ids.gather(1, prev.clamp_min(0)).masked_fill(prev < 0, -1)
                    src = t.cat((old, ids[:, self.opt.m :]), 1)
                self.source[i] = src
                counts = t.zeros_like(y.n[0]).scatter_add_(
                    1, src.clamp_min(0), (src >= 0).int()
                )
                assert t.equal(counts, y.n[0])
                self.ledger.append(
                    dict(
                        layer=i,
                        keep_target=round(self.opt.m * self.opt.keep),
                        keep_actual=exact.tolist(),
                        dropped=lost.tolist(),
                        singletons=(counts == 1).sum(1).tolist(),
                        input_mass=x.n.sum(-1).tolist(),
                        output_mass=y.n.sum(-1).tolist(),
                        cut_id=hashlib.sha256(src.cpu().numpy().tobytes()).hexdigest()[
                            :16
                        ],
                    )
                )
            return y
        finally:
            self.opt = original

    def stats(self):
        row = super().stats()
        for name, a, b in self.events:
            key = name + "_ms"
            row[key] = row.get(key, 0) + a.elapsed_time(b)
        return row

    def memory(self):
        details = {
            key: sum(getattr(p, key).untyped_storage().nbytes() for p in self.pages)
            for key in ("k", "v", "log", "count", "table", "tailq")
        }
        return dict(
            slots=sum(p.m for p in self.pages),
            bytes=sum(details.values()),
            components=details,
            effective=sum(p.bytes() * p.m // (p.m + self.reserve) for p in self.pages),
            ratio=self.position * len(self.pages) / sum(p.m for p in self.pages),
        )


def evaluate(e, ids, T, ref=None):
    e.reset()
    for hidden in e.ingest(ids[:, :T]):
        pass
    first = e.model.lm_head(hidden[:, -1:])
    e.freeze()
    memory = e.memory()
    seq = [first]
    for j in range(T, ids.size(1) - 1):
        seq.append(e.next_logits(ids[:, j : j + 1]))
    lp = t.cat(seq, 1)[0].float().log_softmax(-1)
    if not t.isfinite(lp).all():
        raise FloatingPointError("nonfinite logits")
    val = losses(lp, lp if ref is None else ref, ids[0, T:])
    if ids.is_cuda:
        t.cuda.synchronize()
    row = dict(
        memory,
        kl=float(val[1:, 0].mean()),
        first_kl=float(val[0, 0]),
        kl128=float(val[:, 0].mean()),
        nll_sum=float(val[1:, 1].sum()),
        nll128=float(val[:, 1].mean()),
        n_tokens=len(val) - 1,
        top1_match=float(val[1:, 2].mean()),
        **e.stats(),
    )
    return row, lp


def retrieval(net, tok, cfg, names, mode, plan, emit):
    for L, double in [(512, False), (cfg["T"], False), (cfg["T"], True)]:
        for j in range(cfg["retrieval"] if double else 4):
            seed = cfg["seed"] + 30000 + j
            if double:
                ids, answers = synthetic(tok, L, "needle", seed)
            else:
                answers = [str((seed * 7) % 10)]
                text = encode(tok, f" The secret digit is {answers[0]}. ")
                question = encode(tok, "\nThe secret digit is")
                rest = filler(tok, L - len(text) - len(question), seed)
                ids = rest[: L // 3] + text + rest[L // 3 :] + question
            assert len(ids) == L and all(a in tok.decode(ids) for a in answers)
            for name in names if double else ["full"]:
                engine = Experiment(net, cfg, name, mode, plan.get(name))
                result = retrieve(
                    engine, t.tensor([ids], device=net.device), answers, tok, 16
                )
                hit = result["retrieval_correct"]
                if name == "full":
                    original = hit
                emit(
                    "retrieval",
                    dict(
                        doc_id=f"needle-{j}",
                        selector=name,
                        mode=mode,
                        length=L,
                        double=double,
                        retrieval_full=original,
                        retrieval_comp=hit,
                        **result,
                    ),
                )
                del engine


def benchmark(net, cfg, name, mode, plan, ids, steps, emit):
    e = Experiment(net, cfg, name, mode, plan, steps)
    if steps > cfg["reserve"] and name not in ("full", "biased"):
        # Profile separately to keep source maps and extra synchronization out of timing.
        from .model import prefill

        probe = Experiment(net, cfg, name, mode, plan, steps)
        first = prefill(probe, ids)
        probe.generate(first, cfg["reserve"] + 1, False)
        t.cuda.synchronize()
        start = t.cuda.memory_allocated()
        t.cuda.reset_peak_memory_stats()
        probe.recompact()
        t.cuda.synchronize()
        emit(
            "workspace",
            dict(
                mode=mode,
                selector=name,
                steps=steps,
                workspace_peak_bytes=t.cuda.max_memory_allocated() - start,
            ),
        )
        del probe
    samples = []
    done = threading.Event()

    def monitor():
        try:
            proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                    "-lms",
                    "20",
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                for line in proc.stdout:
                    if done.is_set():
                        break
                    if line.strip().isdigit():
                        samples.append(int(line.strip()))
            finally:
                proc.terminate()
                proc.wait()
        except OSError:
            pass

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        for j in range(-cfg["warmup"], cfg["repeats"]):
            row = trial(e, ids, dict(output=steps), True)
            if j < 0 and j != -cfg["warmup"]:
                continue
            if j >= 0 and not row["graph_hit"]:
                raise RuntimeError("graph miss")
            row.pop("token_ids")
            emit(
                "timing",
                dict(
                    row,
                    **e.memory(),
                    selector=name,
                    mode=mode,
                    steps=steps,
                    trial=j,
                    cold=j < 0,
                    e2e_tps=row["tps"],
                    peak_bytes=row["peak_allocated"],
                ),
            )
    finally:
        done.set()
        thread.join(timeout=1)
    emit(
        "device",
        dict(
            selector=name,
            mode=mode,
            steps=steps,
            device_peak_mib=max(samples, default=None),
            samples=len(samples),
        ),
    )
