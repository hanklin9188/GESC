# LaTeX figures

The [Python generator](../../tools/paper.py) reads published data snapshots. Each TeX file compiles independently. Use vector PDFs for papers and 300 dpi PNGs for GitHub previews.

| Experiment | Data | Files |
|---|---|---|
| V4 throughput and time to first token | [v4/speed.csv](../../evidence/v4/speed.csv) | [TeX](v4-speed.tex) · [PDF](v4-speed.pdf) · [PNG](../v4-speed.png) |
| V4 quality | [v4/quality.csv](../../evidence/v4/quality.csv) | [TeX](v4-quality.tex) · [PDF](v4-quality.pdf) · [PNG](../v4-quality.png) |
| V4 paired intervals | [v4/paired.csv](../../evidence/v4/paired.csv) | [TeX](v4-deltas.tex) · [PDF](v4-deltas.pdf) · [PNG](../v4-deltas.png) |
| V4 KV memory and decode | [v4/speed.csv](../../evidence/v4/speed.csv) | [TeX](v4-memory.tex) · [PDF](v4-memory.pdf) · [PNG](../v4-memory.png) |
| V3 main experiment | [v3/speed.csv](../../evidence/v3/speed.csv) | [TeX](measured-v3.tex) · [PDF](measured-v3.pdf) · [PNG](../measured-v3.png) |
| Geometry ablation | [v3/dimension.csv](../../evidence/v3/dimension.csv) | [TeX](geometry.tex) · [PDF](geometry.pdf) · [PNG](../geometry.png) |
| Direct diagnostics | [direct-probes.json](../../evidence/direct-probes.json) | [TeX](diagnostics.tex) · [PDF](diagnostics.pdf) · [PNG](../diagnostics.png) |
| Early controls | [speed.csv](../../evidence/speed.csv) · [quality.csv](../../evidence/quality.csv) | [TeX](results.tex) · [PDF](results.pdf) · [PNG](../results.png) |

Layer data come from the full V3 run. The plot pairs `dim` with `arms.mass-id.slots` from `plan.json` and numbers layers from 1. The early controls use 8,064 tokens, batch size 1 and CUDA Graph. Dual runs in mode A.

## Rebuild

Install Tectonic or TeX Live with standalone, TikZ and PGFPlots. Run the following commands from the repository root. To generate TeX only, run `python tools/paper.py --tex-only`.

```bash
python -m pip install pymupdf
python tools/paper.py
```

Edit the [architecture diagram](../main.drawio) in draw.io Desktop. Run `./tools/export.sh` to export SVG and PDF. The original layout drew on the main path and branch in [LoRA, Figure 1](https://arxiv.org/pdf/2106.09685#page=1).

The updated diagram takes its panel layout from [PagedAttention, Figure 4](https://arxiv.org/pdf/2309.06180#page=5). The implementation, ablations and performance data are specific to this project.
