"""Short, paired WikiText evaluation with the local context budgets."""

import json
import math
import os
import sys
from pathlib import Path

import torch as t

from experiments.inputs import encode, source
from experiments.quality import ppl
from experiments.run import load, release, save
from gesc.engine import Engine


@t.inference_mode()
def main():
    cfg = json.load(open("configs/local.json"))
    dest = (
        Path(sys.argv[1] if len(sys.argv) > 1 else "results/check") / "paired-ppl.json"
    )
    rows = []
    if dest.exists() and os.getenv("GESC_PAIRED") != "1":
        saved = json.loads(dest.read_text())
        if saved["config"] != cfg:
            raise ValueError("local.json changed, use GESC_PAIRED=1")
        rows = saved["rows"]
    done = {(r["method"], r["length"], r["ratio"]) for r in rows}
    net = None
    for n in cfg["lengths"]:
        for method, ratio in [
            ("full", 1),
            ("gesc", 8),
            ("sink4", 8),
            ("gesc", 16),
            ("sink4", 16),
        ]:
            if (method, n, ratio) in done:
                continue
            if net is None:
                net, tok = load(cfg["models"][0], cfg)
                ids = encode(tok, next(source("wikitext"))["text"])
                if len(ids) < 3 * max(cfg["lengths"]):
                    raise ValueError("Need three full WikiText windows")
            e = Engine(
                net,
                method,
                n // ratio,
                cfg["window"],
                cfg["chunk"],
                cfg["backend"],
                cfg["tile"],
            )
            runs = [ppl(e, ids[j * n : (j + 1) * n], cfg["output"]) for j in range(3)]
            row = dict(
                method=method,
                length=n,
                ratio=ratio,
                tokens=sum(r[1] for r in runs),
                ppl=math.exp(sum(r[0] for r in runs) / sum(r[1] for r in runs)),
                windows=[math.exp(x / y) for x, y in runs],
            )
            print(row, flush=True)
            rows.append(row)
            save(dest, dict(config=cfg, rows=rows))
            del e
            release()


if __name__ == "__main__":
    main()
