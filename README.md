# GESC

**壓縮 KV Cache 能加快解碼。要讓使用者更早拿到完整回答，還得算進挑選 KV 的時間。**

Llama 3.2-3B · RTX 4080 SUPER 16 GB · 8,064 token prompt · BF16 · CUDA Graph

[效能資料](evidence/v3/speed.csv) · [品質](evidence/v3/quality.csv) · [檢索](evidence/v3/retrieval.csv) · [研究歷程](HISTORY.md) · [實驗方法](docs/v4.md)

## V3 實測｜解碼加速 72.3%，端到端仍受 Prefill 限制

![Batch 8 全容量 Triton 基線與兩組壓縮的解碼及端到端吞吐](figures/measured-v3.svg)

Batch 8、輸出 128 tokens。每筆依序 Prefill，八路同步解碼，暖身 5 次、正式 10 次取中位數。完整 SDPA 在這組顯存限制下 OOM，以下對照保留全部 KV 的 Triton 核心。

[速度快照](evidence/v3/speed.csv) 收錄 29／36 組紀錄，含 26 組有效測量、2 組 OOM 與 1 組略過。Batch 8 的 512 token 壓縮組尚未納入。

| 方法 | KV GiB | 首 token 等待 | 解碼 tok/s | 端到端 tok/s |
|---|---:|---:|---:|---:|
| 全容量 Triton | 7.19 | **5.48 s** | 294.01 | **114.59** |
| Mass | **1.94** | 23.87 s | 506.52 | 39.57 |
| Snap | **1.94** | 24.04 s | **506.89** | 39.32 |

**長輸出能攤平前處理成本。** Batch 1、輸出 512 tokens 時，Mass 達到 **51.29 tok/s**，較原始 BF16 SDPA 的 21.20 快 2.42×，較全容量 Triton 的 44.68 快 14.8%。後者更能分離壓縮本身的效益。

品質另以 32 篇文件的 128 token 後綴及 64 題單數字檢索測量。全容量 Triton 的 KL 為 0.000584，檢索 64/64。Mass 的 KL 為 0.02541，檢索 54/64。14 組壓縮配置都未通過聯合品質門檻。

## V4 設計｜讓壓縮只影響之後的解碼

![每層完整 causal attention 後才挑選靜態 KV 頁面](figures/architecture-v4.svg)

圖中用三個 query 和五個位置示範選擇規則。固定保留首尾，總質量法選 K1，第三個 query 卻遺失 0.85 的注意力質量。改選 K2 後，三個 query 的平均平方損失從 0.312 降至 0.264。這是示例矩陣的計算值。 [驗算圖例](tools/check_figure.py)

[在 draw.io 編輯主圖](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FGESC%2Fmain%2Ffigures%2Farchitecture-v4.drawio) · [下載原始圖檔](figures/architecture-v4.drawio) · [SVG](figures/architecture-v4.svg)

舊版分段建立快取，後一段會讀到前一段已壓縮的歷史。V4 先讓每層以完整上下文算出 Prefill 輸出，再從同層 KV 選出供解碼使用的位置。這消除了第二段 Prefill 對已壓縮歷史的依賴。完整序列的暫存峰值可能增加，需以 GPU 實測確認。

對每個探測 query，令 $p_{ji}$ 為因果遮罩後的注意力機率。給定容量 $m$，希望減少各 query 遺失的機率質量。

$$
\min_{|S|=m}\;\frac{1}{J}\sum_{j=1}^{J}\left(1-\sum_{i\in S}p_{ji}\right)^2
$$

[選擇器](v4/engine.py) 比較兩個候選集合，只在此目標改善時替換。這個保證限於已觀測的 query。最終 KL、檢索與首 token 等待分開驗收。**V4 正式 GPU 數據待測。**

## 執行

準備 [模型與 V3 輸入](docs/v4.md) 後執行。只重畫上方圖表可直接使用已提交的 CSV。

```bash
python tools/paper.py
./v4.sh full verify
./v4.sh full
```

報告在 `results/v4/full/index.html`。與 [PairPrompt](https://github.com/hanklin9188/PairPrompt) 並排安裝時，可用 `./both-v4.sh full` 依序執行兩項獨立研究。
