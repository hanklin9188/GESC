# KVQuota — Key-Value Cache Quotas for Attention-Aware Decoding

<sub>Formerly GESC</sub>

**KVQuota runs attention over the full prompt before shrinking the KV cache for decoding.** With GPU memory fixed, which positions are worth keeping? How much faster must decoding be to recover the time spent selecting them?

Llama 3.2-3B · RTX 4080 SUPER 16 GB · BF16 · 8,064 token prompt · CUDA Graph

![Full attention, two candidate masks and static decode pages above the V5 layer allocation experiment](figures/main.svg)

[Edit in draw.io](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FKVQuota%2Fmain%2Ffigures%2Fmain.drawio) · [Vector PDF](figures/main.pdf) · [LaTeX figures](figures/latex/) · [V4 results](evidence/v4/) · [V5 theory and experiments](docs/v5.md)

**The upper panel shows the V4 methods evaluated below. The lower panel shows the V5 experiment.** The blocks and vectors illustrate the selection rules and are not drawn to scale. All numbers on this page come from V4.

## Where does the speedup come from?

V3 compresses the cache in chunks, so later chunks attend to a compressed history during prefill. In V4, each layer passes its full causal attention output to the next layer. It separately writes 2,016 selected KV positions into static pages and reserves 128 slots for new tokens. Both keys and values stay in BF16. When long outputs fill the reserve, the engine compresses the cache again.

![End-to-end throughput and time to first token at batch size 8 with 128 output tokens](figures/v4-speed.png)

**At batch size 8 with 128 output tokens**, Direct cuts time to first token (TTFT) from 23.85 seconds with V3 to 6.02 seconds. End-to-end throughput rises from 39.61 to 127.65 tok/s. Both decode at about 507 tok/s, so most of the gain comes before the first token. **Once leads at 130.81 tok/s** using total attention mass alone.

| Method | End-to-end tok/s | Decode tok/s | TTFT (s) | Peak allocated (GiB) |
|---|---:|---:|---:|---:|
| Full BF16 SDPA | OOM | — | — | — |
| Full Triton | 114.05 | 293.94 | **5.52** | 13.55 |
| V3 | 39.61 | 506.68 | 23.85 | 8.79 |
| Once | **130.81** | 506.37 | 5.82 | 8.84 |
| Direct | 127.65 | 506.58 | 6.02 | 8.84 |

![Decode throughput and KV cache allocation on the same inputs](figures/v4-memory.png)

**Against full-capacity Triton on the same backend, Direct uses 73.0% less KV memory, improves decode throughput by 72.3%, and raises end-to-end throughput by 11.9%.** The first token takes about 0.49 seconds longer. At batch size 8 with 512 output tokens, both full-cache baselines ran out of memory. Once reached 286.96 tok/s and Direct reached 277.77 tok/s. A speedup over the full cache is unavailable for this setting.

## Does using the values improve fidelity?

Once ranks positions by total attention mass. The V4 control adds a second mask that gives more weight to queries that lost more attention mass. Direct compares the same two candidates per KV head and chooses the one whose renormalized attention output is closer to the full output.

$$
S^*=\arg\min_{S\in\{A,B\}}\|(P_S-P)V\|_F^2
$$

![KL divergence on 32 documents and single-digit retrieval accuracy on 64 questions](figures/v4-quality.png)

Direct and Once both scored **64/64** on ten-way digit retrieval, up from 54/64 for V3. Direct had a perplexity (PPL) of 7.9330 against 7.8101 for full SDPA. Even with twice the capacity (Half, 4,032 positions), mean KL was 0.01153.

![Paired KL differences between Direct and controls at equal and larger cache capacities](figures/v4-deltas.png)

**The local output criterion has yet to show a consistent reduction in final KL.** The paired KL difference for Direct minus Once was −0.000097, with a 95% interval of [−0.000814, 0.000550]. Compression time increased from 16.94 to 37.54 ms. Robust KL of 0.02649 and a robust PPL increase of 1.69% both exceeded the [preset limits](evidence/v4/checks.csv).

## V5 experiment · Which layers benefit most from extra KV slots?

V5 keeps the single selection pass and static decode pages of Once. It varies the capacity of groups of layers on calibration documents and measures KL at the final logits. Dynamic programming proposes a nonuniform allocation with the same total capacity. Two additional pilot documents determine whether to fall back to Once. The full evaluation checks both speed and quality. [Derivation, limitations and acceptance criteria](docs/v5.md)

## Reproduce the experiments

Follow the [setup instructions](docs/v4.md) to prepare the model and V3 snapshot. With [SpanFuse](https://github.com/hanklin9188/SpanFuse) in a sibling directory, run the following command from this repository.

```bash
./both-v5.sh full
```

Run `./v5.sh full` for KVQuota alone or `./v4.sh full` to reproduce the results above. The combined report is at `results/v5/joint-full/index.html`.

V4 prefills one request at a time and decodes the batch together. Timing results are medians of 10 runs after 5 warmups. Peak memory is the maximum PyTorch allocation. Quality evaluation uses 128-token continuations from 32 documents in separate runs. All baselines use local implementations. These measurements do not include external inference servers.

[Protocol](docs/v4.md) · [Speed](evidence/v4/speed.csv) · [Quality](evidence/v4/quality.csv) · [Paired differences](evidence/v4/paired.csv) · [Earlier effective-dimension ablation](V3.md) · [History](HISTORY.md)
