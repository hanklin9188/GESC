# KVQuota

<sub>原名 GESC</sub>

**先讓整段提示完成注意力計算，再縮小解碼要讀的 KV Cache。** KVQuota 研究在固定 GPU 記憶體下，哪些歷史位置值得留下，以及選擇它們的時間能否從更快的解碼中賺回來。

Llama 3.2-3B · RTX 4080 SUPER 16 GB · BF16 · 8,064 token prompt · CUDA Graph

![上方為逐層完整注意力、兩組候選與靜態解碼頁面，下方為待驗證的跨層配置](figures/main.svg)

[編輯 draw.io](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FKVQuota%2Fmain%2Ffigures%2Fmain.drawio) · [向量 PDF](figures/main.pdf) · [LaTeX 圖集](figures/latex/) · [V4 數據](evidence/v4/) · [V5 推導與實驗](docs/v5.md)

**圖上方是實測的 V4 系列，下方是待驗證的 V5。** 色塊與向量示意選擇規則，並未按真實比例縮放。以下數據全部來自 V4。

## 哪一步帶來了加速？

V3 分段壓縮，後段 Prefill 必須讀取已壓縮的歷史。V4 將每層完整的因果注意力輸出交給下一層，另選 2,016 個 KV 位置寫入靜態頁面，預留 128 個增量位置。K 和 V 都維持 BF16。長輸出填滿預留區後會再次壓縮。

![Batch 8 輸出 128 時的端到端吞吐與首 token 時間](figures/v4-speed.png)

**Batch 8，輸出 128 tokens。** Direct 相對 V3 的首 token 時間從 23.85 秒降至 6.02 秒，端到端吞吐從 39.61 升至 127.65 tok/s。兩者解碼都約 507 tok/s，主要差距來自首 token 前的工作。只按注意力總質量選取的 **Once 達 130.81 tok/s**，是這組最快的配置。

| 同批次對照 | 端到端 tok/s | 解碼 tok/s | 首 token 秒 | 峰值配置 GiB |
|---|---:|---:|---:|---:|
| 完整 BF16 SDPA | OOM | — | — | — |
| 全容量 Triton | 114.05 | 293.94 | **5.52** | 13.55 |
| V3 | 39.61 | 506.68 | 23.85 | 8.79 |
| Once | **130.81** | 506.37 | 5.82 | 8.84 |
| Direct | 127.65 | 506.58 | 6.02 | 8.84 |

![同一組輸入的解碼吞吐與 KV 配置量](figures/v4-memory.png)

**相對同後端的全容量 Triton，Direct 節省 73.0% KV，解碼提高 72.3%，端到端提高 11.9%。** 首 token 多等約 0.49 秒。Batch 8、輸出 512 時兩種全容量基準都 OOM，Once 和 Direct 分別達 286.96 與 277.77 tok/s，無法計算同組全容量加速比。

## 看見 Value，是否更能保住答案？

Once 按總注意力選位置。圖中的 V4 對照再建立一組偏向遺失質量較大 query 的候選。Direct 用同一對候選，逐個 KV head 比較重新歸一化後，哪一組最接近完整的注意力輸出。

$$
S^*=\arg\min_{S\in\{A,B\}}\|(P_S-P)V\|_F^2
$$

![32 篇文件的 KL 與 64 題單數字檢索](figures/v4-quality.png)

Direct 在十選一單數字檢索得到 **64/64**，V3 為 54/64，Once 也達 64/64。Direct PPL 為 7.9330，完整 SDPA 為 7.8101。即使把容量加倍至 4,032 個位置（Half），平均 KL 仍有 0.01153。

![Direct 相對同容量與大容量候選的配對 KL 差異](figures/v4-deltas.png)

**局部輸出比較還沒證明能穩定降低最終 KL。** Direct 減 Once 的 KL 差為 −0.000097，95% 配對區間為 [−0.000814, 0.000550]。壓縮時間卻從 16.94 增至 37.54 ms。保守 KL 0.02649 與 PPL 增幅 1.69% 均超出 [原定門檻](evidence/v4/checks.csv)。

## V5 實驗｜同樣多的 KV，放在哪些層最有效？

保留 Once 的單次選擇與靜態解碼。在校準文件上改變各層組的配額，直接量測最終 logits 的 KL 變化。動態規劃產生等總量的非均勻方案，另外兩篇先導文件決定是否退回 Once。完整測試才判定能否保住速度與品質。[數學推導、限制與驗收方式](docs/v5.md)

## 重現

依 [輸入與環境](docs/v4.md) 準備模型和 V3 快照。與 [SpanFuse](https://github.com/hanklin9188/SpanFuse) 相鄰安裝時，在本目錄執行以下指令。

```bash
./both-v5.sh full
```

只跑本專案用 `./v5.sh full`。重現上方歷史實驗用 `./v4.sh full`。聯合報告在 `results/v5/joint-full/index.html`。

V4 逐筆 Prefill 後同步解碼，暖身 5 次、測量 10 次取中位數。峰值為 PyTorch 配置量最大值。品質使用 32 篇文件的 128-token 後綴，與吞吐分開測量。所有基準均為本專案實作，未與官方推論服務對跑。

[實驗協定](docs/v4.md) · [速度](evidence/v4/speed.csv) · [品質](evidence/v4/quality.csv) · [配對差](evidence/v4/paired.csv) · [先前的有效維度消融](V3.md) · [歷程](HISTORY.md)
