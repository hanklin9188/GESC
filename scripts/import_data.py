"""Normalize local, already licensed dataset exports. Never run dataset code."""

import argparse
import json
from pathlib import Path


def records(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            yield from batch.to_pylist()
    else:
        with path.open() as src:
            for line in src:
                if line.strip():
                    yield json.loads(line)


def normalize(task, r):
    if task in ("pg19", "wikitext"):
        return {"text": r["text"]}
    ans = next(
        (
            r[k]
            for k in ("answers", "outputs", "answer", "target", "canonical_solution")
            if k in r
        ),
        None,
    )
    if ans is None:
        raise ValueError("Missing reference answers")
    answers = [str(a) for a in ans] if isinstance(ans, list) else [str(ans)]
    if task == "dialogue":
        if len(answers) != 5 or len(r["turns"]) != 5:
            raise ValueError("Need exactly five turns")
        return dict(turns=r["turns"], answers=answers)
    prompt = r.get("prompt", r.get("input", r.get("question", r.get("problem"))))
    if not prompt:
        raise ValueError("Missing prompt")
    if "context" in r and "prompt" not in r:
        prompt = r["context"] + "\n\n" + prompt
    return dict(prompt=prompt, answers=answers)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "task",
        choices="pg19 wikitext ruler-vt ruler-multi longbench dialogue code math".split(),
    )
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--length", type=int, help="Only evaluate at this context budget")
    p.add_argument("--replace", action="store_true")
    a = p.parse_args()
    out = Path("data") / (a.task + ".jsonl")
    out.parent.mkdir(exist_ok=True)
    if out.exists() and not a.replace:
        raise FileExistsError(f"{out} exists. Supply --replace to regenerate.")
    count = 0
    tmp = out.with_suffix(".tmp")
    with tmp.open("w") as f:
        for path in a.paths:
            for r in records(path):
                row = normalize(a.task, r)
                if a.length:
                    row["length"] = a.length
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    if count == 0:
        raise ValueError("Empty dataset")
    tmp.replace(out)
    print(out, count)


if __name__ == "__main__":
    main()
