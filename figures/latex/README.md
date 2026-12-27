# LaTeX 實驗圖集

圖表由 [Python 腳本](../../tools/paper.py) 讀取公開快照產生。每份 TeX 可獨立編譯。論文排版可直接引用向量 PDF，GitHub 使用 300 dpi PNG。

| 實驗 | 來源 | 圖檔 |
|---|---|---|
| V4 端到端與首 token | [v4/speed.csv](../../evidence/v4/speed.csv) | [TeX](v4-speed.tex) · [PDF](v4-speed.pdf) · [PNG](../v4-speed.png) |
| V4 品質 | [v4/quality.csv](../../evidence/v4/quality.csv) | [TeX](v4-quality.tex) · [PDF](v4-quality.pdf) · [PNG](../v4-quality.png) |
| V4 配對區間 | [v4/paired.csv](../../evidence/v4/paired.csv) | [TeX](v4-deltas.tex) · [PDF](v4-deltas.pdf) · [PNG](../v4-deltas.png) |
| V4 KV 與解碼 | [v4/speed.csv](../../evidence/v4/speed.csv) | [TeX](v4-memory.tex) · [PDF](v4-memory.pdf) · [PNG](../v4-memory.png) |
| V3 主實驗 | [v3/speed.csv](../../evidence/v3/speed.csv) | [TeX](measured-v3.tex) · [PDF](measured-v3.pdf) · [PNG](../measured-v3.png) |
| 幾何消融 | [v3/dimension.csv](../../evidence/v3/dimension.csv) | [TeX](geometry.tex) · [PDF](geometry.pdf) · [PNG](../geometry.png) |
| Direct 診斷 | [direct-probes.json](../../evidence/direct-probes.json) | [TeX](diagnostics.tex) · [PDF](diagnostics.pdf) · [PNG](../diagnostics.png) |
| 早期對照 | [speed.csv](../../evidence/speed.csv) · [quality.csv](../../evidence/quality.csv) | [TeX](results.tex) · [PDF](results.pdf) · [PNG](../results.png) |

逐層資料取自 V3 full 的 plan.json，將 dim 與 arms.mass-id.slots 逐層配對，圖中層號從 1 開始。早期對照採用 8,064 tokens、Batch 1 與 CUDA Graph，Dual 為模式 A。

## 重建

安裝 Tectonic 或含 standalone、TikZ、PGFPlots 的 TeX Live，於專案根目錄執行下列指令。僅輸出 TeX 可使用 `python tools/paper.py --tex-only`。

```bash
python -m pip install pymupdf
python tools/paper.py
```

[架構主圖](../main.drawio) 由 draw.io 編輯。安裝 draw.io Desktop 後執行 `./tools/export.sh` 重新匯出 SVG 和 PDF。主圖的構圖參考[LoRA 圖 1](https://arxiv.org/pdf/2106.09685#page=1) 對主路徑與分支的呈現方式。

新版架構圖的分區設計參考 [PagedAttention 圖 4](https://arxiv.org/pdf/2309.06180#page=5)。圖中為本專案的實作與獨立消融，未使用該論文的效能數字。
