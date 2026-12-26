"""One untimed 4K pass for each local configuration. Run separately from benchmarks."""

import json
import torch as t
from experiments.run import load, candidates, release
from experiments.benchmark import inputs
from gesc.engine import Engine


@t.inference_mode()
def main():
    cfg = json.load(open("configs/local.json"))
    net, tok = load(cfg["models"][0], cfg)
    n = min(cfg["lengths"])
    ids = inputs(cfg, tok, n, 1, net.device)
    for mode, ratio in candidates(cfg, n):
        engine = Engine(
            net,
            mode,
            n // ratio,
            cfg["window"],
            cfg["chunk"],
            cfg["backend"],
            cfg["tile"],
        )
        for y in engine.ingest(ids):
            assert t.isfinite(y).all(), mode
        engine.freeze(1)
        next_token = engine.forward(
            y.argmax(-1),
            t.tensor([n], device=ids.device),
            t.tensor([0], device=ids.device),
        )
        assert t.isfinite(next_token).all(), mode
        if mode != "naive":
            assert int(engine.empty) == 0, mode
        print(mode, ratio, "empty", int(engine.empty), "OK", flush=True)
        del engine
        release()


if __name__ == "__main__":
    main()
