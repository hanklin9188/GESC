"""All methods share input IDs. External suites require tokenization-ready prompts."""

import json
import random
import re
from pathlib import Path

import torch as t


def encode(tok, text):
    if tok is None:
        return [ord(c) % 128 for c in text]
    return tok.encode(text, add_special_tokens=False, verbose=False)


def filler(tok, n, seed):
    rng = random.Random(seed)
    words = "oak river cloud paper stone hill lake train leaf sky".split()
    line = " ".join(rng.choices(words, k=1024)) + " "
    seq = encode(tok, line)
    return (seq * (n // len(seq) + 1))[:n]


def synthetic(tok, n, kind, seed):
    rng = random.Random(seed)
    ans = str(rng.randint(100, 999))
    second = str(rng.choice([a for a in range(100, 1000) if str(a) != ans]))
    if kind == "needle":
        snippets = [
            f" The first secret is {ans}. ",
            f" The second secret is {second}. ",
        ]
        answers = [ans, second]
        query = "\nReturn both secret numbers in order, separated by a space. No explanation."
    else:
        snippets = [f" A={ans}. ", " B=A. ", " C=B. "]
        answers = [ans]
        query = " What is C? Give the number only:"
    prefix = []
    tail = encode(tok, query)
    if tok is not None and tok.chat_template:
        prompt = tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "Read the following record and answer the question.\n<RECORD>"
                    + query,
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
            date_string="01 Jan 2025",
        )
        start, end = prompt.split("<RECORD>")
        prefix, tail = encode(tok, start), encode(tok, end)
    size = n - len(prefix) - len(tail)
    if size < 64:
        raise ValueError("context too short for prompt")
    body = filler(tok, size, seed)
    for j, s in enumerate(snippets):
        a = encode(tok, s)
        pos = int((j + rng.uniform(0.1, 0.7)) * len(body) / len(snippets))
        body[pos : pos + len(a)] = a
    return prefix + body[:size] + tail, answers


def turns(tok, n, seed):
    chunks = []
    for j in range(5):
        size = (j + 1) * n // 5 - j * n // 5
        if j:
            size -= len(encode(tok, str(seed % 700 + 100)))
        key = f" {seed % 700 + 100}" if not j else ""
        fact = encode(tok, " PIN" + key + ". ") if not j else []
        question = encode(tok, " Recall PIN: ")
        chunks.append(
            fact + filler(tok, size - len(fact) - len(question), seed + j) + question
        )
    return chunks, [str(seed % 700 + 100)] * 5


def source(task):
    path = Path("data") / (task + ".jsonl")
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        return
    if task == "wikitext":
        import pyarrow as pa

        files = list(
            Path.home().glob(
                ".cache/huggingface/datasets/wikitext/wikitext-2-raw-v1/*/*/wikitext-test.arrow"
            )
        )
        if files:
            table = pa.ipc.open_stream(str(sorted(files)[-1])).read_all()
            yield {"text": "\n\n".join(table.column("text").to_pylist())}
            return
    raise FileNotFoundError(str(path))


def batches(task, tok, n, cfg):
    count = cfg["samples"]
    if task in ("needle", "tracking", "turns", "random-ppl"):
        for j in range(count or 20):
            seed = cfg["seed"] + j
            if task == "turns":
                yield turns(tok, n, seed)
            elif task == "random-ppl":
                yield filler(tok, n, seed), []
            else:
                yield synthetic(tok, n, task, seed)
        return
    used = 0
    for r in source(task):
        if "length" in r and r["length"] != n:
            continue
        if task in ("wikitext", "pg19"):
            ids = encode(tok, r["text"])
            for start in range(0, len(ids) - 1, n):
                yield ids[start : start + n], []
                used += 1
                if count and used >= count:
                    return
            continue
        if task == "dialogue":
            seq = [encode(tok, x) for x in r["turns"]]
            if len(seq) != 5 or len(r["answers"]) != 5:
                raise ValueError("need five turns and answers")
            if sum(map(len, seq)) > n:
                continue
        else:
            seq = encode(tok, r["prompt"])
            if len(seq) > n:
                continue
        answers = r["answers"]
        if not isinstance(answers, list) or not answers:
            raise ValueError("answers must be nonempty list")
        yield seq, answers
        used += 1
        if count and used >= count:
            return


def accuracy(task, pred, answers):
    def norm(x):
        return " ".join(str(x).casefold().split())

    def contains(x):
        return bool(re.search(r"(?<!\w)" + re.escape(norm(x)) + r"(?!\w)", norm(pred)))

    if task in ("needle", "ruler-multi", "ruler-vt"):
        return sum(map(contains, answers)) / len(answers)
    return float(any(map(contains, answers)))


def tensor(ids, e):
    return t.tensor([ids], device=e.device, dtype=t.long)


def validation_ids(model, path, count=81920):
    """Reproduce the URTC validation prefix without requiring a prior GPU run."""
    import pyarrow as pa
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    ids = []
    with pa.memory_map(str(path), "r") as src:
        for line in pa.ipc.open_stream(src).read_all()["text"].to_pylist():
            if line and line.strip():
                ids.extend(tok.encode(line + "\n", add_special_tokens=False).ids)
            if len(ids) >= count:
                return ids[:count]
    raise ValueError("Insufficient WikiText validation tokens")
