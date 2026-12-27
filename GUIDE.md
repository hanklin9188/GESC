# KVQuota · 階層式 KV Cache 壓縮

**Budgeted Hierarchical KV Compression with Additive Attention Error Bounds**

[研究規格](v2/docs/research.md) · [實作與量測](v2/docs/protocol.md) · [完整矩陣](v2/configs/all.json) · [第一代存檔](docs/v1.md)

給定 M 個槽位，以最近可見的 Query 衡量哪些合併最可能改變 Attention。每個節點的局部成本同時考慮質量損失與 Value 混合殘差。用精確樹 DP 或對偶剪枝加修復，決定需保留的子樹。每層固定容量，每個 KV head 獨立決策。新版本位於 v2/，預設啟動新版。

![KVQuota architecture](v2/docs/architecture.svg)

## Llama 3.2-3B 三階段實驗

```bash
cd ~/projects/KVQuota && ./pipeline.sh
```

依序執行 KVPareto / URTC 的 `phase2.sh --lean`、KVQuota 的 `./run.sh all` 和 `joint/run.sh`。同一台 RTX 4080 SUPER、相同本機 Llama 3.2-3B base 快照。前兩階段使用各自的快取，既有 Qwen 資料不進入比較。重新執行同一指令可續跑。

**共同報告** 在 `results/joint/index.html`，附帶 `comparison.csv`、`comparison.json`、`systems.svg` 及 `ablation.svg`。用 `tail -f results/joint/pipeline.log` 查看進度。單獨重畫用 `bash joint/run.sh report`。只執行第三階段用 `./pipeline.sh --joint-only`，前兩階段的紀錄必須已存在。

1. URTC 保留每個 batch 驗證選定的權重方案，並執行 vLLM、SGLang、TensorRT-LLM。已凍結的批次保留原搜尋空間。官方框架依各自原生執行方式計時。
2. KVQuota 在 WikiText-2 validation 進行 4,096 和 8,064 token 探索，含 4×、8×、精確 DP、近似求解、量化品質對照及消融。B1 暖機兩次、正式五次。此階段的後綴分數略過首 token，只作篩選。結果在 `results/llama-all/index.html`。可用 `./run.sh check`、`./run.sh pilot` 短測。
3. 挑出 KVQuota 可重播的 dual、sink4 和 key 中最低 KL、最高吞吐的配置，補測保留 7,168、7,936 槽的保守配置。從 URTC 勝出方案、固定方案及備選中提取最多兩組不同的 MLP、注意力投影、詞嵌入及輸出頭策略。由 KVQuota 管理 KV，去除原 KV layout，未疊加 QC7。逐批次在驗證集上實測交叉組合，MILP 選吞吐最大者。無合格解時只展示違規最小的診斷組。

共同比較使用 WikiText-2 test，輸入 8,064、greedy 輸出 128，Batch 1、4、8。使用相同輸入摘要、兩次暖機及五次正式測量，記錄主機觀察到的 token 時間。整合後端逐條預填充、整批 CUDA Graph 解碼，搭配相同後端的 BF16、僅權重、僅 KVQuota 消融。整卡記憶體為 20 ms NVML 取樣。SLO 要求首 token ≤ 1.5 秒、最長間隔 ≤ 100 ms。

品質以 BF16 教師及八個獨立視窗的 128 個目標 token 計算。驗證限制為穩健 ΔPPL ≤ 0.5%、穩健 KL ≤ 0.002、BF16 命中損失 ≤ 5%、PyTorch 峰值 ≤ 16,000 MiB、整批最慢首 token 中位數 ≤ 10 秒。穩健值取平均與刪除單一視窗後最差平均的較大值。開源品質只在 B1 測量。長續文與 Azure 額外負載見第一階段報告，未納入整合版評選。

### KVQuota 個別報告



- `index.html` 集中呈現架構、核心指標、比較、誤差和失敗工作。
- `quality.csv` 和 `speed.csv` 分開呈現品質與正式計時，`requests.csv` 含冷啟和逐次值。
- `paired.csv` 給出依完整請求重抽樣的 held-out 差異，`heldout.csv` 列出分位數與最差頭。
- `E1.csv` 至 `E5-model.csv`、`raw/` 保存逐頭或逐題記錄，`controls.csv` 保存額外品質對照。
- `manifest.json`、`environment.txt`、`inputs-*.json` 和 `retrieval-*.json` 保存權重指紋、環境和輸入。
- `jobs.csv` 記錄主實驗耗時、OOM 或錯誤。只有指令成功結束且沒有缺失工作才能宣稱完整覆蓋。

### 歷史試跑

[舊版 Qwen 試跑摘要](v2/docs/pilot.md) 僅供查閱，不列入本次 Llama 排名。
