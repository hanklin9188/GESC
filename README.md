# GESC

**壓縮 KV Cache 能加快解碼。要讓使用者更早拿到完整回答，還得算進挑選 KV 的時間。**

Llama 3.2-3B · RTX 4080 SUPER 16 GB · 8,064 token prompt · BF16 · CUDA Graph

[效能資料](evidence/v3/speed.csv) · [品質](evidence/v3/quality.csv) · [檢索](evidence/v3/retrieval.csv) · [研究歷程](HISTORY.md) · [實驗方法](docs/v4.md)

![完整 Prefill、候選輸出誤差與跨層殘差譜](figures/main.svg)

上排的 **V4 Direct** 比較兩組 KV 在注意力輸出空間的偏移，保留離完整輸出較近的一組。下排的 **V3 Mass-ID** 研究另一個問題，當總容量固定時，哪些層需要更多槽位？點雲和特徵值譜為示意，層號、有效維度與槽位數來自實測。 兩排是獨立實驗，Direct 推論時不估算維度。

[用 draw.io 編輯](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FGESC%2Fmain%2Ffigures%2Fmain.drawio) · [原始圖檔](figures/main.drawio) · [向量 PDF](figures/main.pdf) · [LaTeX 實驗圖集](figures/latex/)

## V3 實測｜解碼加速 72.3%，端到端仍受 Prefill 限制

![Batch 8 全容量 Triton 基線與兩組壓縮的解碼及端到端吞吐](figures/measured-v3.png)

Batch 8、輸出 128 tokens。每筆依序 Prefill，八路同步解碼，暖身 5 次、正式 10 次取中位數。完整 SDPA 在這組顯存限制下 OOM，以下對照保留全部 KV 的 Triton 核心。

[速度快照](evidence/v3/speed.csv) 收錄 30／36 組紀錄，含 27 組有效測量、2 組 OOM 與 1 組略過。Batch 8 輸出 512 tokens 時，Snap 達 125.66 tok/s，全容量 Triton 在記憶體限制下 OOM。此條件缺少同批次基線，未計算加速比。

| 方法 | KV GiB | 首 token 等待 | 解碼 tok/s | 端到端 tok/s |
|---|---:|---:|---:|---:|
| 全容量 Triton | 7.19 | **5.48 s** | 294.01 | **114.59** |
| Mass | **1.94** | 23.87 s | 506.52 | 39.57 |
| Snap | **1.94** | 24.04 s | **506.89** | 39.32 |

**長輸出能攤平前處理成本。** Batch 1、輸出 512 tokens 時，Mass 達到 **51.29 tok/s**，較原始 BF16 SDPA 的 21.20 快 2.42×，較全容量 Triton 的 44.68 快 14.8%。後者更能分離壓縮本身的效益。

品質另以 32 篇文件的 128 token 後綴及 64 題單數字檢索測量。全容量 Triton 的 KL 為 0.000584，檢索 64/64。Mass 的 KL 為 0.02541，檢索 54/64。14 組壓縮配置都未通過聯合品質門檻。

## V3 消融｜把相同的 KV 容量移到殘差方向較多的層

![28 層殘差有效維度與 KV 配額](figures/geometry.png)

在 6 篇先導文件上，將壓縮與完整注意力輸出的殘差沿 query 軸置中。令 $\lambda_i$ 為殘差協方差的特徵值，以參與率 $d=(\sum_i\lambda_i)^2/\sum_i\lambda_i^2$ 衡量能量分布在多少個方向。它描述局部線性有效維度，無法直接推得整個模型的流形維度。

每個 KV head 跨層共有 **56,448 個位置**。從維度最低的 9 層各移出 504 個位置，給最高的 9 層，其餘 10 層保持 2,016 個位置。第 1 層與第 27 層的有效維度分別為 1.93 和 4.73，對應 1,512 和 2,520 個位置。

**固定容量下，KL 下降 2.61%**。32 篇測試文件上，Mass → Mass-ID 的 KL 從 0.025408 降至 0.024745，配對差的 95% bootstrap 區間為 [−0.001437, −0.000048]，未做多重比較校正。檢索只從 54/64 增至 55/64。這支持繼續研究容量分配，尚不足以宣稱解決了檢索損失。

[逐層數值](evidence/v3/dimension.csv) · [配對差](evidence/v3/paired.csv) · [檢索](evidence/v3/retrieval.csv) · [維度計算](v3/selection.py)

## V4 Direct｜讓輸出誤差決定保留哪些 KV

<details>
<summary>展開可驗算的選擇範例</summary>

![每層完整 causal attention 後才挑選靜態 KV 頁面](figures/architecture-v4.svg)

**為什麼要讀取 V？** 圖中兩組候選都保留首尾。B 的遺失質量平方均值較低（0.264 對 0.312），但加入圖中的 Value 後，B 的輸出均方誤差反而較高（0.712 對 0.323）。Direct 因此保留 A。這是可驗算的反例。[驗算圖例](tools/check_figure.py)

[在 draw.io 編輯算例](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FGESC%2Fmain%2Ffigures%2Farchitecture-v4.drawio) · [下載原始圖檔](figures/architecture-v4.drawio) · [SVG](figures/architecture-v4.svg)

</details>

舊版分段建立快取，後一段會讀到前一段已壓縮的歷史。V4 先讓每層以完整上下文算出 Prefill 輸出，再從同層 KV 選出供解碼使用的位置。這消除了第二段 Prefill 對已壓縮歷史的依賴。完整序列的暫存峰值可能增加，需以 GPU 實測確認。

沿用相同兩組候選，**只換決策標準**。對每個 KV head，令 $P$ 為因果探測權重、$P_S$ 為保留集合後逐列重新歸一化的權重。用下式比較兩組輸出，直接計入不同 Value 方向抵銷的效果。

$$
S^*=\arg\min_{S\in\{A,B\}}\frac{1}{J}\left\|(P_S-P)V\right\|_F^2
$$

### 第一層診斷｜6 篇 pilot 文件，CPU FP32

![第一層六篇文件的保留查詢誤差](figures/diagnostics.png)

| 每個 head 保留 2,016 個位置 | 選擇用 query ↓ | 未參與選擇的 query ↓ |
|---|---:|---:|
| 總質量 | 0.000797 | 0.000928 |
| V4 遺失質量平方 | 0.000753 | 0.000836 |
| **Direct 輸出誤差** | **0.000742** | **0.000820** |

[逐篇結果](evidence/direct-probes.json) · [重算程式](v4/audit.py) · [選擇器](v4/engine.py)

同一文件尾端的 64 個位置中，16 個用於選擇，另 48 個用於檢查。Direct 在後者較 V4 降低 **2.01%**，較總質量降低 **11.69%**。此測量限於 Llama 第一層、輸出投影之前。它尚未驗證未來解碼品質、整體 KL 或新增矩陣運算的 GPU 成本。

## 執行

只需重畫實驗圖時，依 [LaTeX 圖集](figures/latex/) 安裝依賴後執行 `python tools/paper.py`，無需 GPU。

準備 [模型與 V3 輸入](docs/v4.md) 後執行。

```bash
./v4.sh full verify
./v4.sh full
```

報告在 `results/v4/full/index.html`。與 [PairPrompt](https://github.com/hanklin9188/PairPrompt) 並排安裝時，可用 `./both-v4.sh full` 依序執行兩項獨立研究。
