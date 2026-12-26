import hashlib, json, os
from pathlib import Path
import numpy as np
from bench.inputs import encode

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2, ensure_ascii=False))
    tmp.replace(p)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def corpus(tok, cfg, old):
    import pyarrow as pa

    root = Path(
        os.getenv("WIKI_ROOT", Path.home() / ".cache/huggingface/datasets/wikipedia")
    )
    seen = {name.split("-")[-1] for name in old}

    def key(ids):
        return digest(np.asarray(ids, dtype=np.int32).tobytes())

    hashes = {key(ids) for ids in old.values()}
    pending = [s for s in ("pilot", "test", "retrieval") for _ in range(cfg[s])]
    data = {}
    for path in sorted(root.rglob("wikipedia-train-*.arrow")):
        with pa.memory_map(str(path), "r") as f:
            for batch in pa.ipc.open_stream(f):
                for x in batch.select(["id", "text"]).to_pylist():
                    if x["id"] in seen or len(x["text"]) < 16000:
                        continue
                    ids = encode(tok, x["text"][:60000])[: cfg["T"] + 128]
                    if len(ids) < cfg["T"] + 128 or key(ids) in hashes:
                        continue
                    data[pending.pop(0) + "-" + x["id"]] = ids
                    seen.add(x["id"])
                    hashes.add(key(ids))
                    if not pending:
                        return data
    raise RuntimeError("Insufficient fresh Wikipedia documents. Check WIKI_ROOT.")


def retrieval(tok, doc, T, j, seed):
    # Single-token completion. Each distractor and gold has the same token length.
    digits = [encode(tok, str(i)) for i in range(10)]
    if not all(len(x) == 1 for x in digits):
        raise ValueError("single digit tokenizer required")
    rng = np.random.default_rng(seed + j)
    name = f"box-{j + 100}"
    answer = int(rng.integers(10))
    fact = encode(tok, f"\nThe verification digit for {name} is {answer}.\n")
    prompt = encode(tok, f"\nThe verification digit for {name} is ")
    padding = T - len(fact) - len(prompt)
    at = int(padding * (0.1 + 0.8 * ((j % 8) / 7)))
    return doc[:at] + fact + doc[at:padding] + prompt, [x[0] for x in digits], answer
