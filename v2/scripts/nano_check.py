import json
import os
import sys
from pathlib import Path

import torch as t

from gesc.cache import Options
from gesc.engine import Engine
from gesc.nano import Nano


@t.inference_mode()
def main():
    net = Nano(os.path.expanduser(sys.argv[1]))
    try:
        t.manual_seed(817)
        e = Engine(net, Options(64, w=16), chunk=128, reserve=4, audit=True)
        for j in range(2):
            ids = t.randint(1, 32000, (1, 256), device="cuda")

            def run(graph):
                e.reset()
                for y in e.ingest(ids):
                    pass
                e.freeze()
                return e.generate(net.lm_head(y[:, -1:]).argmax(-1), 7, graph)

            a, _ = run(False)
            b, hit = run(True)
            assert t.equal(a, b) and hit == bool(j)
            assert int(e.pages[0].count[0, 0].sum()) == 262
        Path(sys.argv[2]).write_text(
            json.dumps(
                dict(
                    requests=2,
                    replayed=True,
                    recompress=True,
                    single_rank=True,
                    prefix_sharing=False,
                )
            )
        )
    finally:
        net.close()


if __name__ == "__main__":
    main()
