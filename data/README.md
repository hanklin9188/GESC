# Evaluation data

The default setup reads models and data locally. The built-in needle, tracking and turns tests use synthetic inputs. For WikiText-2, the loader looks for `wikitext.jsonl` here before trying the local Hugging Face test Arrow file. This suite uses those data only for evaluation. Its metric and quota calculations use model weights and budgets.

Import local JSONL or Parquet files from the repository root. Each command accepts multiple files of the same type. Use `--replace` to overwrite an existing import.

```bash
PY=~/miniconda3/envs/nanovllm/bin/python
"$PY" -m scripts.import_data ruler-vt /path/to/vt.jsonl
"$PY" -m scripts.import_data ruler-multi /path/to/multi.jsonl
"$PY" -m scripts.import_data longbench /path/to/longbench/*.jsonl
"$PY" -m scripts.import_data pg19 /path/to/pg19/*.parquet
"$PY" -m scripts.import_data code /path/to/code.jsonl
"$PY" -m scripts.import_data math /path/to/math.jsonl
"$PY" -m scripts.import_data dialogue /path/to/dialogue.jsonl
```

The table shows the normalized records. Add an integer `length` to select a context budget or pass `--length 65536` during import. Without a length, the evaluator tests every budget that fits the sample. It skips oversized samples to avoid cutting off questions or evidence. Actual lengths vary by tokenizer.

| File | JSON per line |
|---|---|
| pg19, wikitext | `{"text":"..."}` |
| longbench, ruler-vt, ruler-multi, code, math | `{"prompt":"...","answers":["..."]}` |
| dialogue | `{"turns":["...","...","...","...","..."],"answers":["a","b","c","d","e"]}` |

Provide formatted prompts. RULER accepts `input` and `outputs`. For LongBench, the importer concatenates `context` followed by `input` when both are present. Multi-answer retrieval uses the fraction of answers found. Other QA tasks accept a word-boundary match for any reference. Multi-turn evaluation appends fixed reference answers one token at a time. These diagnostic scores differ from official F1, ROUGE, mathematical equivalence and code pass@k evaluations. The project never executes model-generated code.
