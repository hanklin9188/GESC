# KVQuota v2 實作與評估

依 [research.md](research.md) 進行第一階段研究。在 ~/projects/KVQuota 執行 ./run.sh all。依賴既有 nanovllm Conda 環境的 PyTorch、Triton、FlashAttention、Transformers、PyArrow，以及 base 的 Matplotlib。C++17 與 OpenMP 由 g++ 編譯。PY、PLOT_PY、NANO_PATH 和 KVPARETO_ROOT 可改成本機路徑。資料取本機 WikiText-2 raw test Arrow，亦可用 data/wikitext.jsonl。附錄重跑記錄實際 NumPy 版本，權重以 SHA-256 指紋辨識。

## 實作對照

| 位置 | 內容 |
|---|---|
| scripts/verify_gesc.py、gesc/reference.py | 獨立 NumPy 枚舉及 PyTorch 直接重算 |
| gesc/tree.py | 奇數長度平衡樹、有效葉區間、跨 tile 的上層樹、時間位移與局部相似候選 |
| gesc/cost.py | 因果 Probe、GQA、完整可見分母、共同 shift、質量與混合成本、小差值穩定計算 |
| gesc/solver.py、gesc/exact.cpp | 精確 DP、逐次貪婪、對偶加堆修復、平行修復與下界 |
| gesc/cache.py | S 和 W 保護、計數加權重建、分離寫回、可複用的壓縮 Graph |
| gesc/kernels | Triton 階層歸約、對偶剪枝、共享 log-count Decode。投影、標記、平行修復和 scatter 使用 PyTorch GPU 算子 |
| gesc/engine.py、gesc/nano.py | 模式 A/B、固定容量私有頁、absolute position、重壓、Graph、單請求 nano-vLLM 模型介面 |
| bench/theory.py、bench/replay.py | E1 至 E5 的同輸入與 held-out 檢查 |
| bench/model.py、bench/runner.py | 成對請求、E5 真實軌跡、E6 系統與任務量測、續跑 |
| scripts/controls.py | QC31 既有幾何、INT8/FP8 等槽及同預算品質對照 |
| bench/report.py | 完全離線報告與圖檔 |

同 KV head 共享切分，其他 KV head 可選不同切分。保護集合以外才進樹。舊代表是一個葉槽，保留原始 count。精確 DP 比較累積上界，平手取較小左配額。對偶下界用測過的懲罰計算，修復每輪分裂最高成本的可分裂節點。當輪剩餘預算足以分裂全部候選時，深度至少推進一層，否則該輪達標。上界差距是求解器指標。每次壓縮的 U、LB 分頭平均，不跨輪相加成模型證書。

## 實驗單位

- E1、E2 從每個抽樣層的全部 KV 組取末 160 個 token。128 個候選、32 個保護，末 8 個 Probe 依位置遮罩。E1 比較最底層 64 對，實際重算合併結果。E2 只在同一批 Probe 稽核直接誤差、事後界與可加界。
- E3 每個抽樣層第 0 組取 16 葉，窮舉真實輸出最佳值，分別用 4 和 8 槽。精確 CPU DP 使用雙精度表。實際模型的分數和局部成本用 FP32。小樹時間包含調度與同步成本。
- E4 擷取完整模型第 0、13、27 層的真實旋轉後 Q/K 與 V。只讀歷史做決策。取後續 33 個位置的 Query 比較固定歷史和逐步追加相同 KV。最近距離和條件界在共同未遮罩歷史上重算。檢索掃描另用相同 Probe 參數跑生成，沒有把不同問題的距離當成該題的失敗標籤。
- E5 比較 1、2、4、8 塊。固定 QKV 的 path 是在共同未來 Q 上逐輪追加相同未來歷史所量得的路徑長。另用真實模型評估時間樹的 KL 和早期證據檢索。
- E6 使用相同輸入、greedy 與固定輸出長度。full 是完整 KV 和 SDPA decode，biased 是完整 KV、count=1 與相同 Triton decode。dual 和 exact 都壓縮。另有 recent、uniform、key、額外保留開頭四槽的 sink4，以及本地 snap 投票和 cosine 合併對照。預設 S=0、W=64、P=8、η=0、I=12、tile=64。A 在所有分塊後壓縮，B 每塊結尾壓縮。4K 恰好一塊，8K 才能看出兩輪路徑差異。
- 品質測量在前綴之後給一個共同 token，逐步預測接下來 32 個 token。每組八個樣本。完整詞彙 FP32 log-softmax。檢索是合成雙數字題，不能等同 RULER。95% 區間按整個成對請求重抽樣 2,000 次，不把不同頭當成獨立樣本。
- 效能從已在 GPU 的輸入計時，包含 Prefill、第一 token、壓縮和後續 Decode。冷啟和穩態分開。compress_ms 包含重壓中的壓縮部分，和 recompact_ms 有重疊。取中位數，冷啟不參與。break_even 以 TTFT 差和每步節省估計，未來若新增重壓需重新測量。
- logical_bytes 含 K、V、INT32 count 和 FP32 log_count，以及 R 個新槽。頁表、Probe 暫存、樹工作區、模型和 Graph 池另看整體峰值。reserve 用完後在 Decode Graph 外重壓。check 設 R=8 觸發跨界，all 設 R=128。
- QC31 讀取 URTC/artifacts/qc/geometry.pt 和同專案 QC 決策，再用相同前綴重建。slots 等保留代表數，budget 在相同歷史位元組上限內取可容納的整數槽數，保留共同 BF16 reserve。打包後還原測品質，不能視為原生量化吞吐。原始控制組數據在 controls.json。

## 尚待擴展

正式矩陣鎖定 Qwen3-0.6B。nano-vLLM 使用單 rank、單請求、私有頁的模型介面做驗證，未替換預設服務排程器。完整實驗採獨立白盒引擎，不支援共享 prefix、多卡與動態 RoPE。未引入缺少匹配權重或後端的 RefineKV 官方實作。第二階段的多模型、B4、16K/32K、自然停止和外部長文資料需獨立設定與驗證。沒有用歷史速度或其他模型成績填空。

主流程需要 16 GB 級 CUDA 裝置。GPU 計數器若拒絕存取，profile.json 會明示，其他任務可繼續。報告不宣稱零溢寫或最優真實輸出。若 held-out 無法穩定勝過簡單基線，先檢查候選、上界與 Probe。若同品質端到端未改善，不宣稱部署加速。
