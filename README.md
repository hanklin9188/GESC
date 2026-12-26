# GESC
**Budgeted Hierarchical KV Compression with Additive Attention Error Bounds**

給定固定的 KV 槽位，哪些歷史 token 可以合併？GESC 用可見的 Query 估計合併對 Attention 輸出的影響，再在樹上求解保留哪些群組。研究的核心是檢驗**局部誤差能否預測整個模型的品質**。

[研究規格](v2/docs/research.md) · [演算法與量測](v2/docs/protocol.md) · [失效案例與推導](docs/GESC-problem-analysis.md) · [數據](evidence/)

![同後端吞吐與 PPL 代價](figures/results.png)

## 8K 實測結果

Llama 3.2-3B base，RTX 4080 SUPER 16 GB，Batch 1，8,064 輸入與 128 輸出。壓縮組在 Prefill 後執行一次合併（Mode A）。速度使用 CUDA Graph，預熱 2 次後取 5 次中位數。品質使用 8 個 WikiText-2 驗證樣本，誤差棒取自品質表的重抽樣區間。

| KV 配置 | 端到端 tok/s | Decode tok/s | PPL | 相對 PPL | KL |
|---|---:|---:|---:|---:|---:|
| 完整 KV | 38.14 | 47.60 | 7.9222 | — | 0 |
| Dual 4× | 50.75 | 72.67 | 8.1190 | +2.48% | 0.03237 |
| Dual 8× | 54.65 | 80.51 | 8.4568 | +6.75% | 0.08759 |

**8× 的 Decode 加速約 69%，兩種壓縮率都超過 0.5% 的 PPL 預算。** 速度對照是同後端未壓縮的 biased kernel，品質對照是完整 BF16。4× 和 8× 表示歷史 KV 的目標槽位縮減倍數，索引、計數和工作區仍占用顯存。原始 BF16 CUDA Graph 在另一套固定批次測試達 60.16 tok/s，仍高於這裡的 54.65。

[速度含壓縮成本](evidence/speed.csv) · [各方法品質](evidence/quality.csv) · [逐筆品質](evidence/E6-quality.csv)

## 從合併誤差到模型輸出

![從 Query 取樣、合併評分、預算分配到 Attention 執行](figures/architecture.svg)

1. **估計單次合併代價。** 根據近期 Query，分別估計 Attention 權重和 Value 表示的誤差。[8K 局部實驗](evidence/E1.csv) 每種方法有 216 筆紀錄，平均 Spearman 相關係數為 Key cosine 0.312、Attention mass 0.967、GESC 上界 0.981、Mix 0.990。
2. **在固定預算下切分樹。** 以 Exact 動態規劃提供小規模對照，Dual 用對偶價格選擇切分，再修正槽位數。每組保留加權 K、V，並以群組大小的對數修正 Attention 分數。[核心程式](v2/gesc/)
3. **檢驗未來查詢。** [固定歷史 4× 測試](evidence/heldout.csv) 的 27 組 Dual 配置都出現無法區分風險的延伸上界。在分塊壓縮 Mode B 的 4× 測試，Snap 的 KL 為 0.01449，優於 Dual 的 0.03333。局部排序目前不足以保證最終 logits 品質。

## 與 URTC 結合

[聯合實驗](evidence/joint.csv) 另用共用後端做消融。Batch 8 保留 7,168 槽位且保護開頭 token 時，匹配的 BF16 對照為 97.52 tok/s，單用 GESC 為 108.33，合併權重量化為 109.11。後兩者的穩健 KL 分別為 0.00322 和 0.00326，均超過 0.002。這項結果限制了目前可以主張的部署收益。

## 重現

僅重畫首頁可執行 `python -m pip install matplotlib && python tools/figures.py`。GPU 實驗需要 Linux、Python 3.11、CUDA、支援 OpenMP 的 g++、授權模型和 WikiText-2 raw Arrow 資料。

```bash
python -m pip install -r requirements.txt
export PY="$(command -v python)" PLOT_PY="$(command -v python)"
export LARGE=/absolute/path/to/Llama-3.2-3B
export DATA=/absolute/path/to/wikitext-arrow-directory
mkdir -p v2/models
ln -s "$LARGE" v2/models/Llama-3.2-3B
./run.sh verify
./run.sh all
```

報表在 `results/llama-all/index.html`。獨立執行會從 WikiText-2 validation 產生輸入。若同層有已設定的 [URTC](https://github.com/hanklin9188/URTC)，可改用 `./pipeline.sh` 依序執行兩個專案與聯合消融。詳見 [執行指南](GUIDE.md)。本次 Nsight Compute 計數器存取受限，[狀態紀錄](evidence/profile.json) 保留於資料夾內。
