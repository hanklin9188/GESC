import torch as t
from bench.revision_engine import Experiment
from gesc.cache import Pool
from .selection import select


class V3(Experiment):
    def __init__(self, net, cfg, arm, profile=False, steps=128):
        self.cfg, self.arm, self.profile = cfg, arm, profile
        method = arm["method"]
        # All retained KV are singletons. Use the same count-aware decode as biased.
        super().__init__(
            net,
            cfg,
            method if method in ("full", "biased", "snap", "mix-100") else "exchange",
            cfg["mode"],
            arm["slots"],
            steps,
        )
        self.trace = []
        self.selector_graphs = {}

    def compress(self, x, q):
        i = self.active_layer
        method = self.arm["method"]
        if method in ("full", "biased", "snap", "mix-100"):
            return super().compress(x, q)
        m = self.budgets[i]
        if x.k.size(2) <= m:
            return x
        start = self.start()
        b, h, n, d = x.k.shape
        k, v = x.k.flatten(0, 1), x.v.flatten(0, 1)
        query = q.reshape(b * h, -1, q.size(2), d)
        rounds = self.arm["rounds"][i]
        if self.cfg.get("selector_graph") and k.is_cuda and method == "exchange":
            query = query[:, :, -self.cfg["tail"] :]
            key = (k.shape, query.shape, m, rounds)
            if key not in self.selector_graphs:
                self.selector_graphs[key] = SelectorGraph(
                    k, v, query, m, rounds, self.cfg
                )
            a, c = self.selector_graphs[key](k, v, query)
        else:
            ids, trace = select(k, v, query, m, method, rounds, self.cfg, self.profile)
            if trace is not None:
                self.trace.append((i, *trace))
            if k.is_cuda and self.cfg["triton"]:
                from .kernels import pack

                a, c = pack(k, v, ids)
            else:
                ix = ids[..., None].expand(-1, -1, d)
                a, c = k.gather(1, ix), v.gather(1, ix)
        y = Pool(a.view(b, h, m, d), c.view(b, h, m, d), x.n.new_ones(b, h, m))
        self.records.append((start, self.start(), None))
        return y

    def measurements(self):
        if self.device.type == "cuda":
            t.cuda.synchronize()
        return [
            dict(
                layer=i,
                dimension=float(s[0]),
                errors=s[1:].tolist(),
                ms=[a.elapsed_time(b) for a, b in ev] or [1.0] * (len(s) - 2),
            )
            for i, s, ev in self.trace
        ]


class SelectorGraph:
    """One static workspace per (pool shape, tail shape, capacity, rounds).
    Each page owns its result. Never retain a view into shared graph buffers.
    """

    def __init__(self, k, v, q, m, rounds, cfg):
        from .kernels import pack

        self.inputs = tuple(x.contiguous().clone() for x in (k, v, q))

        def run():
            ids, _ = select(*self.inputs, m, "exchange", rounds, cfg)
            return pack(*self.inputs[:2], ids)

        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):
                run()
        t.cuda.current_stream().wait_stream(stream)
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph):
            self.outputs = run()

    def __call__(self, k, v, q):
        for x, y in zip(self.inputs, (k, v, q)):
            x.copy_(y)
        self.graph.replay()
        return tuple(x.clone() for x in self.outputs)
