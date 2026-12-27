# 實作、對照與驗收界線

## 從凍結權重到固定配額

1. 對支援的 split-half RoPE，將第一半和第二半的相同索引視為一對。按照實際旋轉頻率計算因果 Spin-2 區塊。Qwen3 的 q_norm 依輸出座標縮放 Wq 的列。這是先驗近似，沒有把非線性正規化當成精確的查詢分佈。
2. 每組 GQA 以區塊平均的半正定平方根做轉換。譜能量與參與比做對數域注水，最後以最大餘數法取整。平均層預算為設定的上下文預算除以 token 壓縮倍率，每層上限為兩倍平均，最低約一半，同時滿足局部視窗和 tile 數。短輸入沿用模型配額，未滿預算就直接讀原始 KV。
3. 靜態配額與輸入內容無關。各 context 測點是分開設定的部署預算。固定同一配置做多輪測試時，不會隨已見長度調整配額。finite 是故意改變度量而不重算歷史 E 的失配對照。

## 串流與算子

- 輸入張量順序為 batch、KV head、token、head dimension。保留後 W 筆，歷史只使用相同度量下的統計量。除 K、V、n、每頭 E 外，額外保存高頻 Pre-RoPE 均值。只有 Post-RoPE 均值不能重建這項資料。轉入 Decode 時釋放 E、n 與路由欄位，保留低精度 K、V、逐頭偏置和固定新 token 區域。
- 4-bit 主軸反灰碼用 16 路計數與穩定散佈，依序排入容量上限 256 的平衡 tile。相鄰巨觀桶可共用邊界 tile，避免高度偏斜時超出配額。每個 tile 至少一個輸出，餘數優先給較長的 tile。區域鍵採最多 20 個主軸位元，平手依輸入次序。
- Bennett 權重使用調和質量、白化後的實際 Key 跳躍，以及每列 Value 範數的均方根。全零權重採等比例。八步二分後對上下界已截斷的速率插值，使總邊界數吻合，最後使用 FP64 前綴和取整。這是離散數值近似。只有左右邊界都飽和才有條件式隔離，已合併的舊桶不會恢復為單一原 token。
- triton 路徑以單 CTA 完成局部 bitonic 排序、權重、二分、scan、K/V/n/E/路由均值分段歸約。白化、FWHT、跨 tile 路由及主軸選取仍在前置張量操作中，會讀寫 HBM。此實作分塊讀取向量，沒有宣稱整份規格的 136 KB 全融合 SRAM 常駐條件。
- 零漂移是固定度量下充分統計量的實數恆等式。有限精度會有捨入，重複投影會改變桶分配。Attention 誤差兩項的加法恆等式不保證兩項內積為零。log cosh 為穩定的近似修正，沒有假設它對所有分佈都是上界或等於真實自由能。

## 方法名稱

| 代碼 | 變更 |
|---|---|
| full | BF16 原始 KV，同樣分塊和逐步 Decode |
| gesc、triton | PyTorch 參考路徑與融合切分歸約路徑 |
| sink4 | 額外診斷，保留最初四個 token，從歷史配額扣除四格 |
| quadratic、mass、shared | 二次偏置、僅 log n、群組共用偏置 |
| iso、finite、uniform | 消除各向異性、有限視界失配、等層配額 |
| pre、post、random | 純旋轉前或後鍵、隨機固定主軸順序 |
| naive、global、posthoc | 取消盒限制、單一全域排序、完整 Prefill 後才壓縮 |
| int8、fp8 | 8× KVQuota 加逐列對稱 INT8 或 E4M3，Decode 每步解包 |
| snap-ref、pyramid-ref | 尾窗注意力投票加平滑，等配額或逐層遞減 |
| merge-ref | 相鄰餘弦距離切分及等權合併 |
| kivi2-ref、kivi4-ref | K 沿 token、V 沿通道做 32 元素非對稱分組，實際位元打包。保留完整 Prefill，Decode 才用量化 KV |

參考變體用來分解影響，不代表 SnapKV、PyramidKV、KVMerger、CaM、KIVI 的官方速度。未取得 MANTA 訓練程式和權重，未提供其成績。INT8 和 FP8 都是 KV 儲存格式，沒有啟用低精度 Tensor Core 算術。預設無偏置 Prefill 用 FA2，帶偏置時用分段 SDPA。可將設定中的 backend 改為 flex 測試 FlexAttention，或在有對應安裝的機器設 fa3 測試無偏置路徑。原生內核和外部框架未做等價性認證。

## 量測定義

- 相同輸入 ID、greedy、固定輸出長度。首個 token 包含分塊 Prefill、壓縮、打包和 argmax。Decode 的分子為 B 乘以剩餘 token 數。E2E 從已在裝置上的 ID 計時，排除初始化、tokenization、網路、排隊。載入時計算度量的費用記為 setup_ms。正式試次取各指標中位數。
- 相同 batch、長度、精度與配置跨請求重用 CUDA Graph。重播時包含複製新請求資料的時間。首次 capture 在暖機，命中率是正式請求重用比例。此研究引擎採等長固定批次，不含異質長度排程、PagedAttention 或動態 serving。主動換輸入的測試會比對 eager 和重播的 token。
- peak_alloc_bytes 為 PyTorch 在 Prefill 期間的整體峰值，含模型和已捕獲圖。live_kv_bytes 為逐層活躍資料加當前 K/V 的張量計帳，未計入所有暫存與重用，不能當成硬體計數器。decode_bytes 是單份壓縮資料、偏置、尺度和解碼預留的邏輯大小，不含 graph 另存副本。tax_pct 為壓縮相關區段 CUDA Event 耗時比例，包含偏置、統計更新、凍結與打包。
- PPL 以不重疊視窗計算所有窗內 next-token loss，包括 chunk 邊界和末端 teacher-forced Decode，依 token 數加權。最後一段最多輸出長度減一。多輪 KL 用完整模型對壓縮模型，每輪只比較回答前第一個位置，固定參考答案續接，尚未凍結的量化變體不反映 Decode 打包誤差。
- p99 取完整模型每層最後一塊最多約 128 個查詢，對完成的整個 prefix 做離線反事實讀取，再取各頭 p99 的最大值，不計入生成。Pareto 將同配置的獨立系統測試和任務分數配對。樣本太少時不推論整體排名。
- NCU 量測單一 tile 核心的 local load/store sectors 和 shared memory。無權限時保留錯誤。零 local 流量也不足以證明所有步驟皆無全域記憶體存取。

## 檢查

`python -m unittest tests.test_core` 覆蓋誤差分解、平方根、注水、閉包、極端輸入、打包、精確旁路、PPL 與合成輸入。GPU 額外執行 `python -m unittest tests.test_gpu tests.flex`。單獨的 `python -m scripts.preflight` 會對 local 全候選逐一跑 4K Prefill 和一次 Decode 並檢查有限值。這些指令請使用 README 指定的推論 Python。
