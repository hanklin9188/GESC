# 評測資料

模型與資料預設只讀本機。內建 needle、tracking、turns 是合成測試。WikiText-2 先讀此目錄的 wikitext.jsonl，找不到才使用本機 Hugging Face test Arrow。資料只用於評估，度量和配額只讀模型權重與預算。

從專案根目錄匯入本機 JSONL 或 Parquet。每條指令可接多個同類檔案。已存在時加 `--replace` 才會覆寫。

```bash
PY=~/miniconda3/envs/nanovllm/bin/python
"$PY" -m scripts.import_data ruler-vt /path/to/vt.jsonl
"$PY" -m scripts.import_data ruler-multi /path/to/multi.jsonl
"$PY" -m scripts.import_data longbench /path/to/longbench/*.jsonl
"$PY" -m scripts.import_data pg19 /path/to/pg19/*.parquet
"$PY" -m scripts.import_data code /path/to/code.jsonl
"$PY" -m scripts.import_data math /path/to/math.jsonl
"$PY" -m scripts.import_data dialogue /path/to/dialogue.jsonl
```

標準化格式如下。可手動加整數 length 指定要在哪個長度預算執行，或匯入時指定 `--length 65536`。缺少 length 時，每個容納得下的長度預算都會評估。超長樣本跳過，避免截掉題目或證據。不同模型 tokenizer 的實際長度可能不同。

| 檔案 | 每行 JSON |
|---|---|
| pg19、wikitext | `{"text":"..."}` |
| longbench、ruler-vt、ruler-multi、code、math | `{"prompt":"...","answers":["..."]}` |
| dialogue | `{"turns":["...","...","...","...","..."],"answers":["a","b","c","d","e"]}` |

請提供已格式化的 prompt。RULER 支援 input 與 outputs。LongBench 若提供 context 和 input，匯入時依序串接。多答案檢索取命中比例，其他一般 QA 取任一答案的詞邊界命中。多輪採固定參考答案逐 token 續接。這些是統一的診斷分數，不等同各官方評測器的 F1、ROUGE、數學等價判斷或程式碼 pass@k。此專案不執行模型產生的程式碼。
