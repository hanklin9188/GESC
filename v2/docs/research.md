# KVQuota｜以 Attention 合併誤差控制階層式 KV Cache 壓縮

**Budgeted Hierarchical KV Compression with Additive Attention Error Bounds**

研究規格與實作手冊 · 2026-12-25 · 繁體中文 · 主實驗平台規劃為 RTX 4080 SUPER 16 GB

> **核心問題**　在只能留下 $M$ 個 KV 的限制下，哪一次合併最值得避免？本文從一次合併對 Softmax 分子與分母的影響出發，推導可以累加的誤差上界，再用同一個上界決定樹的切分。每多給一個 KV 槽位，都能量化它在候選樹中可能節省的誤差成本。

KVQuota 沿用為專案代號。原名中的 Gibbs-Exact 容易讓讀者誤解壓縮輸出與原始 Attention 完全相同。TreeKV 已是 IJCAI 2025 論文名稱，本文採描述性標題。這份文件定義一個可驗證的研究版本，保留原始構想中的固定預算、免訓練、免外部校準與串流目標。

**證據狀態**　已完成代數推導、NumPy 參考驗證與小樹枚舉。尚未完成真實模型的品質測量、CUDA/Triton 核心、跨請求 CUDA Graph 或吞吐量測試。文中容量算例、實驗門檻和測量結果分別標明。

## 導讀

| 讀者的問題 | 位置 |
|---|---|
| 這篇論文能主張什麼？ | 第 1–2 節 |
| 公式為什麼成立？ | 第 3–5 節 |
| 最佳解與 GPU 快速解怎麼做？ | 第 6–7 節 |
| 怎麼處理 GQA、RoPE、串流與實際部署？ | 第 8–10 節 |
| 如何證明方法有效，什麼結果會推翻它？ | 第 11–13 節 |
| 如何重現已完成的測試？ | 附錄 A |

## 1. 摘要與研究定位

長上下文推論將歷史 token 的 Key 與 Value 常駐於 GPU。縮短歷史能減少每次 decode 讀取的資料量，但合併兩個語意相近的 token 仍可能改變輸出。關鍵在於某個 Query 能否區分兩個 Key，以及這種區分對所讀出的 Value 有多重要。

本文把 KV 壓縮寫成二元樹切分。每個節點代表一組原始 token，以 token 數、平均 Key 和平均 Value 表示。首先精確分離合併造成的質量損失與 Value 混合殘差。其次證明整棵樹的輸出誤差可由非負節點成本之和控制。最後以固定預算動態規劃求解該上界的最小值，並用拉格朗日鬆弛產生可平行化的近似解與可計算的次最佳差距。實際決策只用目前請求已出現的 Query，未來 Query 的效果獨立測量。

### 1.1 三項可被驗證的貢獻

1. **合併恆等式**。在使用平均代表與 log-count bias 的條件下，單次合併的質量差與混合殘差都能從兩個子節點直接計算。
2. **可加誤差上界**。同一 Query 下，任意合法切分都能追溯至同一組節點成本。多輪串流另外維護歷史損失，或明確限定成當輪增量。
3. **固定預算求解器**。精確解提供研究對照。快速解返回可行切分、誤差上界與對偶下界，讓系統能量化速度與求解品質的交換。

### 1.2 從舊版刪除的設計

| 舊版設計 | 本版處理與原因 |
|---|---|
| Spin-2、Laplace 先驗與 Zador 層間配額 | 首版固定每層預算，直接評估已旋轉的真實 Q/K。權重無法單獨決定實際 Query 二階矩。 |
| Pre/Post-RoPE 混合鍵、FWHT、Gray Code | 先使用相鄰時間樹，免去排序與重建舊桶 Pre-RoPE 的需求。非局部候選樹單獨做消融。 |
| log-cosh 自由能上界 | 改用 $\log n$。僅憑變異數無法決定 log moment-generating function。任意額外偏置都可能破壞本版質量差非負性。 |
| Bennett $1/3$ 配額與調和質量啟發式 | 使用離散樹切分。質量係數由恆等式直接產生，無需假設一維高解析度失真律。 |
| 零漂移、絕對離群隔離、零溢寫 | 分別改成統計量的精確合併、明確保護集合與實機 profiler 驗證。 |

## 2. 問題定義與適用範圍

### 2.1 一次決策的輸入

固定一層、一個 batch 樣本與一個 KV head。該 head 服務 $g=H_Q/H_{KV}$ 個 Query heads。下文先固定單一 Query，再擴展到多個 Probe。

| 符號 | 定義 |
|---|---|
| $d,d_v$ | Key 與 Value 維度 |
| $q,k_i,v_i$ | 完成模型正規化與位置處理後的 Query、Key，以及 Value |
| $n_i$ | 一個輸入原子代表的原始 token 數，初始為 1 |
| $N$ | 可壓縮的輸入原子數，可能含先前的代表 |
| $W$ | 本次完全保留的 token 數，包含近期視窗及可選的初始 token |
| $M,m$ | 總槽位與可壓縮區槽位，$m=M-W$ |
| $\mathcal T,\mathcal P$ | 候選合併樹與選出的切分。切分中每個葉子恰好被覆蓋一次 |
| $\mathcal M(\mathcal P)$ | 形成切分中各代表實際執行的全部內部合併，包含其後代 |
| $P,g$ | 每個 Query head 的 Probe 數與同組 Query head 數 |
| $Z,N_v,O$ | Softmax 未正規化分母、向量分子與輸出，$O=N_v/Z$ |

假設 $n_i>0$，所有向量有限。分數為 $s_i=q^\top k_i/\sqrt d$。每個 Probe 的候選原子必須全部可見。遮罩不同的保護區可以逐 Probe 單獨計算。若模型使用額外相對位置偏置、滑窗、非線性 logit soft cap 或隨長度重算 RoPE，須先檢查父節點分數是否仍滿足加權線性關係。未驗證時走原始路徑。

$$
Z=\sum_i n_i e^{s_i},\qquad
N_v=\sum_i n_i e^{s_i}v_i,\qquad
O(q)=N_v/Z.
$$

上式包含該 Query 可見的保護區。對照基準是這次壓縮之前的輸入。若輸入已有合併節點，記為 $O_{\rm in}$，只有從完整未壓縮歷史開始時才稱為 $O_{\rm full}$。

### 2.2 壓縮表示與可行性

每個節點存放 $u=(n_u,k_u,v_u)$。合併左右孩子 $a,b$ 時令

$$
n_u=n_a+n_b,\qquad \alpha=n_a/n_u,\qquad
k_u=\alpha k_a+(1-\alpha)k_b,\qquad
v_u=\alpha v_a+(1-\alpha)v_b.
$$

解碼時使用 $s_u+\log n_u$。若一組 Key 相同，這個表示對任何 Query 精確保留該組分子與分母。一般情況只精確保存計數以及 K、V 的一階和。依歸納法，$n_uk_u=\sum_{i\in u}n_i k_i$，Value 同理，故同一葉集合在實數算術下與合併順序無關。不同分桶仍會產生不同輸出。

當 $N+W\le M$ 時直接旁路。非空歷史的單樹要求 $1\le m\le N$。若有 $J$ 棵不可跨越的 Tile 樹，還要 $J\le m$。超出下限時應建立跨 Tile 上層樹或回報不可行。上限多出的空間用 invalid mask 處理，禁止複製有效代表湊數。

### 2.3 最終目標與可解目標

理想目標為固定預算下最小化未知未來 Query 的期望輸出誤差。本文分三次限制問題範圍。限定候選樹、用可加上界替代輸出範數、再用因果 Probe 估計 Query 風險。這三步分別產生候選限制、上界鬆弛與分布漂移。快速求解另引入最佳化差距。實驗應分別量測，避免將所有損失歸咎於壓縮率。

## 3. 定理一，單次合併的精確恆等式

### 3.1 質量損失

設 $e_i=\exp(s_i)$，$w_i=n_i e_i$。由 Key 的線性合併得 $s_u=\alpha s_a+(1-\alpha)s_b$。定義

$$
\Delta Z_u=w_a+w_b-w_u
=n_u\left[\alpha e_a+(1-\alpha)e_b-e^{\alpha s_a+(1-\alpha)s_b}\right]\ge 0.
$$

最後一步來自指數函數凸性。由嚴格凸性，正權重時等號成立若且唯若 $s_a=s_b$。這是未正規化質量差，不能直接解釋為任意其他 token 的機率下降。

### 3.2 Value 混合殘差

$$
\begin{aligned}
\Delta N_u
&=w_av_a+w_bv_b-w_uv_u\\
&=\Delta Z_u v_u+w_a(v_a-v_u)+w_b(v_b-v_u)\\
&=\Delta Z_u v_u+
\underbrace{\frac{n_an_b}{n_u}(e_a-e_b)(v_a-v_b)}_{R_u}.
\end{aligned}
$$

第二行只加減 $(w_a+w_b)v_u$。代入 $v_a-v_u=(1-\alpha)(v_a-v_b)$ 與 $v_b-v_u=-\alpha(v_a-v_b)$ 得第三行。兩項是精確加法分解，通常不正交。

### 3.3 正規化後的輸出

以 $O'$ 表示合併後的輸出。由 $N_v=ZO$ 與 $N_v-\Delta N_u=(Z-\Delta Z_u)O'$ 得

$$
\boxed{O-O'=\frac{\Delta Z_u(v_u-O')+R_u}{Z}.}
$$

當 $s_a=s_b$ 時兩項皆為零。當 $v_a=v_b$ 時只有 $R_u=0$，其餘 token 的相對權重仍可能改變。這也解釋為什麼只依 Value 距離或只依 Key 距離排序都會漏掉重要情況。

**數值例**　取兩個等重 token，分數 $0,\log 4$，Value 為 $0,2$。原始輸出 $8/5=1.6$，合併後 $v_u=1$、$w_u=4$，故 $\Delta Z_u=1$、$R_u=3$。輸出差等於 $(1(1-1)+3)/5=0.6$。有質量損失卻沒有對應的輸出偏移，顯示上界可能保守。

### 3.4 與舊版局部失真直覺的聯繫

令 $\delta=s_a-s_b$，則 $s_a=s_u+(1-\alpha)\delta$，$s_b=s_u-\alpha\delta$。對固定 $\alpha,s_u$ 及小 $\delta$ 展開：

$$
\Delta Z_u=\frac{n_an_b}{2n_u}e^{s_u}\delta^2+O(n_u e^{s_u}|\delta|^3),
$$
$$
R_u=\frac{n_an_b}{n_u}e^{s_u}[\delta+O(\delta^2)](v_a-v_b).
$$

原版的 Key 平方項與 Key–Value 乘積項出現在二階與一階近似中。本版保留 $e^{s_u}$ 所描述的 Query 重要度，直接評估原式。大分數差時不使用此展開做理論保證。

## 4. 定理二，任意合法切分的可加誤差上界

### 4.1 固定 Query 的全域恆等式

對固定的輸入原子與 Query，令 $O_\mathcal P$ 為套用切分後的輸出。把所有被執行的局部差異相加，中間節點作為父節點出現一次負號，作為孩子出現一次正號，彼此抵銷。保護區完全相同，也會抵銷。因此

$$
Z_{\rm in}-Z_\mathcal P=\sum_{u\in\mathcal M}\Delta Z_u,\qquad
N_{\rm in}-N_\mathcal P=\sum_{u\in\mathcal M}\Delta N_u.
$$

將分子差減去分母差乘以最終輸出，再除以輸入分母可得

$$
\boxed{
O_{\rm in}-O_\mathcal P=
\frac{1}{Z_{\rm in}}\sum_{u\in\mathcal M}
[\Delta Z_u(v_u-O_\mathcal P)+R_u].
}
$$

注意所有分母都是同一個 $Z_{\rm in}$。把不同合併時刻的正規化權重混在一起會破壞這個推導。

### 4.2 可計算上界

取 $D\ge\max_{i,j}\|v_i-v_j\|_2$，索引包括保護區。每個代表與最終輸出都在原始 Value 凸包內。若 $x=\sum_i p_iv_i,y=\sum_j r_jv_j$，則 $x-y=\sum_{ij}p_ir_j(v_i-v_j)$，所以 $\|x-y\|\le D$。結合三角不等式得到

$$
\ell_u(q)=\frac{D\Delta Z_u+
\frac{n_an_b}{n_u}|e_a-e_b|\|v_a-v_b\|_2}{Z_{\rm in}},
\quad
\boxed{\|O_{\rm in}-O_\mathcal P\|_2\le B_\mathcal P(q)=\sum_{u\in\mathcal M}\ell_u(q).}
$$

每個 $\ell_u$ 非負且與其他切分決策無關。若把一個已選節點分裂成左右兩個代表，上界正好減少該節點的 $\ell_u$。真實誤差可能受抵銷影響而增加，這個單調性只屬於上界。

### 4.3 更緊的局部半徑與可選事後驗算

首版取 $D=2\max_i\|v_i\|_2$，計算量線性。若一個極端 Value 讓所有節點成本過高，可固定中心 $c$，先算 $r=\max_i\|v_i-c\|_2$。由凸性，$\|O_\mathcal P-c\|\le r$，故可將每個節點的 $D$ 換成

$$
D_u=\min\{2\max_i\|v_i\|_2,\;\|v_u-c\|_2+r\}.
$$

這個替換仍可加，取 $c=0$ 只需原有節點範數。若保有完整輸入，還能對已選定的單一切分計算更緊的

$$
B_{\rm post}=\frac{\sum_{u\in\mathcal M}\|\Delta Z_u(v_u-O_\mathcal P)+R_u\|_2}{Z_{\rm in}}
\le B_\mathcal P.
$$

由於 $O_\mathcal P$ 隨解改變，事後上界只用於分析。附錄的參考版本採全域 $D$，便於獨立核對。

### 4.4 上界的範圍

- 對同一層、同一 head、給定輸入 Q/K/V 成立。多層壓縮會改變後續 hidden state，因此無法直接把此結果稱為模型 KL、PPL 或生成品質保證。
- 若各 head 在相同輸入下的界為 $B_r$，拼接後接線性投影 $W_O$ 的差距至多為 $\|W_O\|_2\sqrt{\sum_r B_r^2}$。這是一層內的推論。
- 若額外添加量化、非線性偏置或捨入，應先定義理想切分輸出，再用三角不等式另加數值誤差。FP32 的隨機測試無法替代實數證明，也無法提供逐位一致性。

## 5. 因果 Probe、GQA 與未知 Query

### 5.1 觀測規則

在前綴長度 $T$ 時，保留最近 $W_{\rm recent}$ 個 token，另外可保護最前面的 $S$ 個 token。兩者重疊時取聯集。候選區位於近期視窗之前。只從近期視窗抽 $P\le W_{\rm recent}$ 個位置，包含最後一個位置，其餘等距。若 $P=1$ 則只取最後一個。

例如 $T=8192,W_{\rm recent}=64,S=0,P=8$，以零起始索引表示，候選區為 $[0,8127]$，Probe 來自 $[8128,8191]$。位置 $t$ 的 Probe 分母只包含 $i\le t$ 可見的項目。候選區對所有 Probe 都可見。未來測試 Query 必須在壓縮決策凍結後取得。

### 5.2 統一多個 Query head 的決策

令 $\mathcal H$ 為同一 KV head 的所有 $(r,p)$，數量 $gP$。首版使用

$$
L_u=\frac{1}{gP}\sum_{h\in\mathcal H}\ell_u(q_h).
$$

交換有限求和次序得 $\operatorname{mean}_h\|O_h-O_{\mathcal P,h}\|\le\sum_{u\in\mathcal M}L_u$。一組 Query heads 共享一棵樹的切分與一組代表。不同 KV heads 可採不同切分，但輸出槽位數相同。

風險敏感版本以 $\eta\in[0,1]$ 定義

$$
L_u^{(\eta)}=(1-\eta)\operatorname{mean}_h\ell_u(q_h)+\eta\max_h\ell_u(q_h).
$$

由 $\max_h\sum_u\ell_u(q_h)\le\sum_u\max_h\ell_u(q_h)$ 得到對應的混合風險界。不同節點的最壞 Query 不一定相同，故此式偏保守。首版 $\eta=0$，再獨立比較 $0.25,1$。

### 5.3 從 Probe 到未來 Query 的條件式保證

比較時先固定同一段歷史與同一遮罩。令 $K_*=\max_i\|k_i\|_2$，$D$ 為該段 Value 直徑上界。對任一固定 cache，Softmax 的導數給出

$$
\nabla_q O=\frac{1}{\sqrt d}\sum_i p_i(v_i-O)k_i^\top,\qquad
\|\nabla_q O\|_2\le DK_*/\sqrt d.
$$

因代表位於凸包，壓縮後也滿足同一界。將兩個 Attention 映射各自沿 $q_p$ 到 $q$ 的線段積分，對任意已凍結的切分得到

$$
\boxed{
\|O(q)-O_\mathcal P(q)\|\le
\min_p\left[B_\mathcal P(q_p)+
\frac{2DK_*}{\sqrt d}\|q-q_p\|_2\right].
}
$$

這條推論不要求未來 Query 來自 Gaussian 分布。若正式 Probe 使用各自不同的 causal mask，此處須另在共同歷史上重算 $B_\mathcal P(q_p)$。不能直接挪用不同分母。若後續附加相同、未壓縮的新 KV，固定 Query 下原合併的分子差與分母差不變，分母只會變大。只要 $D$ 同時覆蓋新 Value，就可用舊歷史分母保守計算。若新 token 的向量本身因模型軌跡不同而變化，這項延伸不適用。

**操作意義**　報告 held-out Query 最近 Probe 距離與實際誤差的關係。界若大於平凡界 $D$，應報告其無資訊比例。用 $\min(D,B)$ 做單次事後報告可行，但切分目標仍維持可加形式。

## 6. 定理三，固定預算的最佳樹切分

### 6.1 候選樹與節點成本

基準樹依原始時間順序排列。區間 $[i,j)$ 在 $\lfloor(i+j)/2\rfloor$ 分裂，長度一為葉。支援奇數長度與不等質量。平衡二元樹有 $N-1$ 個內部節點。有效葉數 $s_u$ 和代表 token 數 $n_u$ 必須分開，舊代表雖然 $n_u>1$，仍只占一個可用葉槽。

合併整個子樹為一個代表的累積成本為
$$
C_u=\begin{cases}
0&u\text{ 為輸入葉},\\
C_a+C_b+L_u&u\text{ 為內部節點}.
\end{cases}
$$

任意合法切分的總成本 $U(\mathcal P)=\sum_{u\in\mathcal P} C_u$。每個被執行的合併只會被計算一次。保護 token 永遠不進入這個最佳化。

### 6.2 精確 DP 與證明

令 $F_u(j)$ 代表在子樹 $u$ 中選 $j$ 個代表的最小成本。設 $F_u(1)=C_u$，$j<1$ 或 $j>s_u$ 時為 $+\infty$。對 $2\le j\le\min(m,s_u)$，

$$
F_u(j)=\min_{\max(1,j-s_b)\le i\le\min(s_a,j-1)}
\left[F_a(i)+F_b(j-i)\right].
$$

**證明**　若只選一個代表，覆蓋全部葉的唯一合法選擇為根。若 $j>1$，不能選根，左右子樹各至少一個代表。任何合法切分都對應某個可行 $i$。若一側的切分不是該側最佳解，可用更小成本的同槽位切分替換，不影響另一側，與最優性矛盾。反向把兩側最優解拼接即得可行切分。由樹高歸納成立。

記錄最小值所選的 $i$，由根的 $m$ 往下回溯。第一版平手取較小的左側配額。輸出依區間起點排序。葉歸屬唯一，所以恰有 $m$ 個非空代表，且所有 $n$ 相加守恆。$F_{\rm root}(1)=C_{\rm root}$、$F_{\rm root}(N)=0$，增加一個槽位總可以分裂某個內部代表，因此最佳上界不增加。

**複雜度**　直接填表的寬鬆上界為 $O(Nm^2)$ 時間與 $O(Nm)$ 空間。更精確的合併工作量上界是 $\sum_u\min(m,s_a)\min(m,s_b)$。平衡樹按高度分層，子樹大小不超過 $m$ 的層合計 $O(Nm)$，較高層以 $m^2$ 乘節點數求和也為 $O(Nm)$。只配置可行狀態時，平衡樹的表與回溯索引共 $O(N(1+\log m))$。若另有跨 Tile 限制，最佳性只涵蓋該受限候選集合。

### 6.3 小例子

四個葉的左右子樹成本為 $0.02,0.30$，根的局部合併成本 $0.08$。所有數字僅作教學。

| 槽位 | 最佳切分 | 成本 |
|---:|---|---:|
| 1 | 全部合併 | 0.40 |
| 2 | 左右各一組 | 0.32 |
| 3 | 左側合併，右側分開 | 0.02 |
| 4 | 全部保留 | 0 |

從兩槽增加到三槽比一槽增加到兩槽更有用。這也顯示邊際收益不一定遞減，單靠連續注水或對偶搜尋可能跳過某些預算。

## 7. 快速解與可報告的最佳化差距

### 7.1 拉格朗日樹剪枝

固定 $\lambda\ge0$，最小化 $U(\mathcal P)+\lambda|\mathcal P|$。葉的 $J_u=\lambda$，內部節點為

$$
J_u(\lambda)=\min\{C_u+\lambda,\ J_a(\lambda)+J_b(\lambda)\}.
$$

每個節點同時回傳成本、代表數與是否分裂。平手選合併。由子樹獨立可知固定 $\lambda$ 的解精確。若 $\lambda_1<\lambda_2$，分別寫兩個最優解在兩組目標下的不等式並相加，可得 $(\lambda_2-\lambda_1)(m_2-m_1)\le0$，所以代表數不隨懲罰增加而增加。

### 7.2 對偶下界與修復

任意恰好 $m$ 個代表的可行解都滿足 $J_{\rm root}(\lambda)\le U(\mathcal P)+\lambda m$。因此

$$
LB=\max\left(0,\max_{\lambda\ {\rm tested}}[J_{\rm root}(\lambda)-\lambda m]\right)
\le F_{\rm root}(m)\le U(\mathcal P_{\rm fast}).
$$

若某次精確對偶解恰有 $m$ 個代表，則上下界相等。否則保留槽位數不超過目標的解，再分裂到目標。每次選目前可分裂節點中 $L_u$ 最大者，平手按起始位置。每次增加一個代表並減少 $L_u$，最多 $m-1$ 次必達標。若所有成本為零，也依同一規則分裂。

```text
fast_cut(root, m, I):
    lo = 0
    hi = C[root] + 1
    best = [root]
    LB = 0
    repeat I times:
        lam = (lo + hi) / 2
        objective, cut = bottom_up_dual(root, lam)
        LB = max(LB, objective - lam * m)
        if len(cut) > m:
            lo = lam
        else:
            hi = lam
            best = cut
            if len(cut) == m: break
    while len(best) < m:
        u = highest_local_cost_internal_node(best)
        replace u with its two children
    return best, LB, sum(C[u] for u in best) - LB
```

$U-LB$ 控制的是**上界目標的求解差距**，不能解釋為真實 Attention 誤差與最佳真實誤差的差。若 $LB$ 接近零，主報絕對差距，避免相對比值爆炸。FP32 下需保留數值容許值，嚴格對偶驗算先用 FP64。

### 7.3 GPU 版本如何處理剩餘預算

單輪對偶計算做 $O(N)$ 工作，平衡樹有 $O(\log N)$ 層依賴。$I$ 輪為 $O(IN)$，另計修復。CPU 可用最大堆，建堆後每次分裂 $O(\log m)$。GPU 可用每層平行選取前 $\min(m-|{\cal P}|,\#\text{可分裂代表})$ 個節點，展開後再選下一輪。批次分裂與逐次貪婪可能得到不同解，須各自報告 $U-LB$、修復輪數與時間。避免把 CPU 堆放入 GPU 熱路徑。若修復輪數過長，可對剩餘小樹做精確 DP。

## 8. 串流與長上下文

### 8.1 先分兩個實驗模式

**模式 A，完整 Prefill 後壓縮**。先完成標準因果 Prefill，再從各層捕捉 Q/K/V。凍結代表後只用於後續 decode。此版本最適合驗證公式、比較分桶與測量 decode。它仍需完整 Prefill KV，不能主張降低 Prefill 峰值或縮短 TTFT。

**模式 B，分塊 Prefill**。每輪輸入前一輪壓縮歷史與長度 $C$ 的新塊。這輪的 Query 先看完整可見歷史與塊內因果前綴，再更新 cache 給下一輪。只可改變後續 token 的路徑。若重用同一層輸入時不小心讓新代表參加當輪較早位置的計算，就有未來資訊洩漏。

```text
for chunk in request:
    x = embed(chunk)
    for layer in layers:
        q, k, v = layer.project_norm_rope(x, absolute_position)
        y = causal_attention(q, old_cache[layer], k, v, old_log_count)
        x = layer.finish_residual_and_mlp(x, y)
        pool = append(old_cache[layer], k, v, count=1)
        if pool.valid_entries <= M[layer]:
            next_cache[layer] = pool
            continue
        prefix, eligible, tail = protect(pool, sinks=S, recent=W_recent)
        probes = select_last_visible_queries(q, tail, P)
        cut = score_and_prune(eligible, probes, prefix, tail, M[layer])
        next_cache[layer] = concatenate(prefix, compact(cut), tail)
    swap(old_cache, next_cache)
```

最後一個塊小於 $P$ 時使用實際可用 Query 並遮罩多餘 Probe。若沒有合法 Probe，延後壓縮或走預先指定的基準路徑並記錄。尾端視窗只追蹤未合併的原始 token。保護集合不得要求從早已合併的舊代表拆回原始葉。

### 8.2 既有代表與歷史誤差

舊代表以原本 $n_i$ 作為下一輪葉質量，不要把所有已壓縮葉重設成 1。稱 $A_j(q)$ 為在共同歷史終點上，前 $j$ 次壓縮已執行、後續原始 token 仍完整追加的反事實 cache 輸出。若固定所有原始向量與同一個 $q$，三角不等式給出

$$
\|A_0(q)-A_R(q)\|\le\sum_{j=1}^R\|A_{j-1}(q)-A_j(q)\|.
$$

每一項必須在同一 Query 和對應可見集合下評估。過去每輪使用不同的 Probe，將當時的平均成本直接相加，無法得到未來 Query 的證書。若已釋放子節點，就無法還原任意新 Query 下的歷史局部殘差。實際部署僅輸出當輪增量指標。離線稽核模式保留原始葉、拓撲與每輪切分，在共用 held-out Query 上重播，並另報反事實實驗與真實自回歸結果。

### 8.3 Decode 成長與靜態形狀

選擇歷史容量 $M$ 和新增槽位 $R$。壓縮完成後固定分配 $M+R$，每生成一個 token 將新 KV 寫入下一個有效槽位，$n=1$。當 $R$ 滿時再壓回 $M$。若要全程遵守硬上限 $M_{\rm cap}$，需預先令 $M=M_{\rm cap}-R$。報告壓縮後、重壓前與重壓中峰值。固定地址與形狀只提供 graph capture 的條件，還要避免 host 同步、資料相依配置與 graph 內 Python 控制流。首版把重壓留在 graph 外，固定 decoder 做 replay。

### 8.4 Prefill 複雜度

固定 $C,M$ 時，每層每 head 的 Attention 主運算約 $O(T(M+C)d)$，另加每輪 Probe 評分、建樹、剪枝與寫回。每層歷史與新塊主要 KV 空間為 $O((M+C)(d+d_v))$，另計雙緩衝、分數、樹、中間 activation 和 allocator。若 $M=T/8$ 隨 $T$ 成比例，主運算對 $T$ 仍是二次成長。只有固定上限的情境可主張對長度漸近線性。

## 9. 工程實作規格

### 9.1 建議的模組邊界

以下為規劃中的相對路徑，非已安裝的 API。先建立獨立 PyTorch 版本，再依實際 nano-vLLM 分支調整接點。

| 路徑 | 介面與責任 |
|---|---|
| `gesc/reference.py` | FP64 直接 Attention、單次合併、窮舉切分與數值對照 |
| `gesc/tree.py` | interval、child index、有效葉數、原始質量、後序遍歷 |
| `gesc/cost.py` | 以 Probe 計算 score、分母、節點局部成本與累積成本 |
| `gesc/solver.py` | exact DP、greedy、dual、repair、對偶下界 |
| `gesc/kernels/` | projection、reduction、prune、scatter、biased decode |
| `gesc/cache.py` | 每層 cache、位置、槽位、雙緩衝與重壓排程 |
| `bench/` | trace、paired replay、品質、延遲、峰值與結果彙總 |
| `tests/` | identity、mask、budget、overflow、replay 與回歸測試 |

### 9.2 張量契約

令 $B$ 為 batch、$H$ 為 KV 頭數、$A=N+W$ 為當輪有效輸入槽位、$U=2N-1$ 為單棵完整候選樹節點數。下表為邏輯形狀。Paged KV 可透過索引載入，無需真正建立連續副本。

| 張量 | 形狀 | 建議型別 | 生命週期 |
|---|---|---|---|
| K, V | `[B,H,A,d]`、`[B,H,A,dv]` | BF16 / FP16 | 壓縮輸入 |
| count | `[B,H,A]` | INT32 | 跨輪保存，檢查溢位 |
| probe Q | `[B,H,g,P,d]` | BF16 / FP16 | 每層暫存 |
| leaf score | `[B,H,g,P,N]` | FP32 參考，混合精度另測 | 可分 Tile |
| shift、Z | `[B,H,g,P]` | FP32 | 全有效範圍歸約 |
| local、subtree | `[B,H,U]` | FP32 | 剪枝期間 |
| decision、slots | `[B,H,U]` | UINT8、INT32 | 每輪覆寫 |
| output K,V | `[B,H,M+R,d或dv]` | BF16 / FP16 | 解碼常駐 |
| log_count | `[B,H,M+R]` | FP32 基準，FP16 另測 | 解碼常駐或由 count 計算 |
| valid、position | 依 batch 或頁表配置 | INT32 / BOOL | 每次更新 |

若模型為連續 GQA 群組，Q-head $h$ 使用 KV-head $\lfloor h/g\rfloor$。其他排列需讀模型 mapping。每個代表只需一個共享 log-count。每個序列的實際經過 token 數需獨立追蹤，絕不可用壓縮後槽位數取代絕對位置。已做 RoPE 的 Key 在重壓與讀取時都不再旋轉。

### 9.3 Kernel A，Probe 投影與分母

1. 每個 batch、KV head 讀取 $gP$ 個有效 Probe。以小矩陣乘法計算已旋轉 $qk^\top/\sqrt d$。不得再次套用模型 scaling。
2. 計算 $a_h=\max_{i\ {\rm visible}}s_{hi}$，改用 $e_{hi}=\exp(s_{hi}-a_h)$，$Z_h=\sum_i n_i e_{hi}$。所有內部平均分數沿用相同 shift。共同縮放在比值中消去。可見保護區要進入分母。每個 Tile 獨立正規化會改變跨 Tile 成本。
3. 可重用先前 Attention 產生的 LSE，前提是 mask、縮放、log-count、基底與可見元素完全相同。若採 $\exp(s-\operatorname{LSE})$，已含全域正規化，不要再除一次 $Z$。
4. 處理無效 Probe 時直接排除，避免全遮罩產生 NaN。若輸入包含非有限值，保留原始 cache 並記錄失敗。

### 9.4 Kernel B，階層歸約

每個內部節點只要孩子的 $n,s,v$ 即可評分。計算 $s_u=\alpha s_a+(1-\alpha)s_b$，故建樹期間無需每一層重新做 $q^\top k$。對 Value 做向量均值與 $\|v_a-v_b\|_2$，每個節點只算一次，再廣播到該組 Probe。可用相鄰層 ping-pong 暫存，保留每個節點 $L_u,C_u$，避免存放全部中間 K/V。

**數值穩定性**　接近相同分數時，兩個接近的指數直接相減會抵銷。以已移位的分數計算
$$
|e_a-e_b|=e^{\max(s_a,s_b)}[-\operatorname{expm1}(-|s_a-s_b|)].
$$
此處 $s$ 已扣除共同 shift。對小 $|\delta|$，令 $f(x)=\exp(x)-1-x$，則
$$
\Delta Z_u=n_u e^{s_u}
[\alpha f((1-\alpha)\delta)+(1-\alpha)f(-\alpha\delta)].
$$
使用 $\operatorname{expm1}(x)-x$ 或極小 $x$ 的級數 $x^2/2+x^3/6+x^4/24$。大差值走已移位的直接公式，避免先算巨大正指數再乘極小數。只夾掉與數值誤差量級相符的負值，較大負值要觸發測試失敗。計數與 weighted sum 使用足夠精度，同一批每個 $Z_h$ 至少有一個最大分數有效項。

### 9.5 Kernel C，切分與跨 Tile 協調

首版每 Tile 64 或 128 葉。若 $N$ 不是 Tile 整倍數，尾端採有效長度並旁路單子節點，切勿把 padding 視為質量為零的真實葉做除法。Tile 內建下層子樹，上層用各根的 score、count、Value 與子樹成本形成小樹。對偶計算先歸約下層再合併上層，最後自頂向下標記可見代表。被上層選中的根，其後代不可再次輸出。

若只允許 Tile 內合併，求解目標變成森林。多棵樹共享同一 $\lambda$，目標值和代表數都跨根相加。初始可行解包含每個 Tile 根，要求 $m\ge J$。精確參考以額外背包 DP 配置各根預算。不要把每個 Tile 各自四捨五入後假設總和正確。

### 9.6 Kernel D，代表寫回與 Decode

將各已選區間起點標為 1，做 exclusive scan 取得唯一輸出槽位。再讀入被選區間的原始輸入原子，以 $n_i$ 加權歸約 K、V，寫出 $n_u,\log n_u$。合法切分互不重疊，故重讀工作量為 $O(N(d+d_v))$。用不同輸出 buffer 避免覆寫尚未讀取的 leaf。若額外暫存所有節點 centroid，需將該版本的峰值另列。

解碼的最小參考邏輯如下。實務上避免建立完整展開到 Query heads 的副本。

```python
# q [B,H,g,d], K [B,H,M,d], V [B,H,M,dv]
# valid [B,H,M], log_count [B,H,M]
def decode_reference(q, K, V, log_count, valid):
    import torch
    scale = q.shape[-1] ** -0.5
    logits = torch.einsum("bhgd,bhmd->bhgm", q.float(), K.float()) * scale
    logits = logits + log_count.float()[:, :, None, :]
    logits = logits.masked_fill(~valid[:, :, None, :], -torch.inf)
    weights = torch.softmax(logits, dim=-1)
    return torch.einsum("bhgm,bhmv->bhgv", weights, V.float())
```

確保每列至少一個有效槽位，padding 的 V 填零。正式核心在 Softmax 前加入 log-count。若底層 Attention API 不支援該偏置，需使用具備 score modification 的後端或自訂 kernel。不能把省略 log-count 的標準解碼稱為等價實作。若採 base-2 exponential，分數與自然對數偏置一併乘 $\log_2 e$。

### 9.7 實作順序與驗收閘門

1. 單層 FP64。先跑附錄 A，再用 PyTorch 重寫，相同輸入核對切分成本和輸出。
2. 真實 QKV replay。先做一層一頭，再涵蓋所有 GQA 組。模型 eval，關閉 dropout，固定 token ID、位置、遮罩與 dtype。
3. nano-vLLM。先在 attention 模組取得完成 RoPE 的 Q/K 與未重複的 V。新增壓縮後頁表和 count，將 scheduler 的邏輯位置和物理槽位分開。初期只支援單請求，不開 Prefix Sharing。
4. CUDA/Triton。以 FP32 累加對照 FP64。先實作 A、B、D，暫用 CPU DP 驗證品質。CPU 往返僅供除錯。完成 C 後才報 GPU 端到端時間。
5. CUDA Graph。固定容量與 workspace，先 eager 再 capture。不同 prompt 接續重播，驗證 valid length、count、頁表、position、重壓邊界與 batch slot 重用。共享頁採 copy-on-write，否則關閉共享。
6. 延伸。主線通過後才建置跨 Tile 非局部候選、量化或 KVPareto 層間配額。每次只改一個因素。

## 10. 成本帳與效能判斷

### 10.1 工作量與暫存

每個 KV head 的 Probe 投影約 $O(gPNd)$，Value 歸約 $O(Nd_v)$，父節點標量計算 $O(gPN)$，對偶搜尋 $O(IN)$，另計修復和寫回。這些額外工作能否攤平取決於生成長度。若每步 decode 節省 $\Delta t>0$，首次壓縮花費 $T_c$，忽略重壓時需生成約 $\lceil T_c/\Delta t\rceil$ 步才打平。正式比較應直接包含重壓次數與所有額外啟動。

以 64 葉、$d=d_v=128$、$g=2,P=16$ 為例，K 與 V 各 16 KiB，FP16 leaf score 4 KiB，FP32 leaf score 8 KiB。這只是輸入資料體積，尚未含 ping-pong、scan、暫存器、編譯器配置與跨 block 緩衝。記錄實際每 block shared memory、registers/thread、local load/store、occupancy 及 DRAM bytes。較低的理論資料量不保證較快。

### 10.2 可重算的容量算例

取 $B=4,L=28,H=8,T=8192,d=d_v=128$，K/V 為 BF16，每個代表的 K/V 共 512 bytes。完整 KV 為 $BLHT\times512=3584$ MiB。只保留 FP16 log-count 的唯讀解碼表示為 $BLHM\times514$ bytes。串流另保留 INT32 count 並同時儲存 FP16 log-count 時為 $BLHM\times518$ bytes。$M$ 已含保護區，未含額外 decode reserve。

| 壓縮倍率 | $M$ | 唯讀 MiB | 含 count 的串流 MiB |
|---:|---:|---:|---:|
| 2× | 4096 | 1799 | 1813 |
| 4× | 2048 | 899.5 | 906.5 |
| 8× | 1024 | 449.75 | 453.25 |
| 16× | 512 | 224.875 | 226.625 |

這些是張量容量，未計頁表、遮罩、對齊、保護區以外的預留槽位、權重、圖形池、雙緩衝與 workspace。若只存 INT32 count 再即時計算 log，改用 516 bytes。比較時分開列出 payload、allocated、reserved 與 peak。

## 11. 實驗設計

### 11.1 先做最能否定方法的實驗

**E1，局部成本是否有預測力。** 從同一個候選集合逐一執行單次合併，其餘 KV 保持不動。用直接重算的輸出差當標籤。比較 random、Key cosine、Key L2、Value L2、原版局部 $w_i$、mass only、mix only、兩項完整成本及局部半徑版。每個 head 內計算 Spearman，再跨樣本聚合。另報選擇最低評分節點後相較真正最佳合併的額外誤差。大量平手或全零時另報，不可填成相關係數 1。

**E2，證書是否足夠緊。** 記錄直接誤差 $E$、事後界 $B_{\rm post}$、可加界 $B$、平凡上界 $D$。統計 $E\le B_{\rm post}\le B$ 的違反次數、$E/B$ 的中位數及尾端、$B>D$ 比例。$B=0$ 時檢查 $E$ 是否為零，單獨報告。以同一組 Query 驗證理論，以未來 Query 評估泛化，兩者不可混用。

**E3，最佳化的實際價值。** 小樹完全枚舉，分別計算最低真實輸出誤差的切分及最低上界的切分。在相同樹上比較等長分段、逐步貪婪、精確 DP、dual + repair 和 GPU 批次修復。報告 $U_{\rm fast}-F(m)$、$U_{\rm fast}-LB$、真實輸出誤差、求解時間、修復次數。若 DP 贏上界卻輸真實輸出，先改善成本再投入 kernel。

**E4，Probe 是否代表未來。** 從完整模型教師強制前向取得同一段 prompt 與後續 token 的 post-RoPE Q/K/V。壓縮只讀 prompt 的 Probe。未來 Q 固定後分兩組，一組只讀相同歷史，另一組逐步加入相同的後續 KV。對照 $P=1,4,8,16,32$、均勻或最後位置、$\eta=0,0.25,1$。依 Probe 距離分組繪製 held-out 誤差、最差 GQA head 與檢索失敗率。任何用未來 Q 選切分的版本只標為 oracle。

**E5，樹拓撲與不可逆性。** 比較相鄰時間樹、位移半個 Tile 的樹、局部相似 Key 配對樹。固定評分函數、保護區與槽位，將排序和重排時間計入。比較一次性與 2、4、8 輪串流，分開測量固定原始 QKV 的重播誤差及真實模型軌跡。追蹤早期證據是否在第一次壓縮後永久流失。

**E6，系統與任務結果。** 先驗證 BF16 full、只保留近期視窗、等長平均加 log-count、同候選樹的 Key 距離法、本文精確與快速版本。加入可重現的強基線，如 SnapKV、合併式方法、RefineKV 和現有 KVPareto。原始 KVQuota 若只重建部分公式，應標 `KVQuota-local proxy`。INT8/FP8 與 token merging 使用相同實際 bytes 的對照，另列同 token 數比較。不可用過去不同批次的數據直接計算勝幅。

### 11.2 建議執行矩陣

| 項目 | 第一階段 | 擴展階段 |
|---|---|---|
| 模型 | Qwen3-0.6B，記錄實際 revision | Llama-3.2-1B、Qwen3-1.7B，依授權與容量 |
| 硬體 | RTX 4080 SUPER，batch 1 | batch 4，記錄 OOM |
| Prompt | 4K、8K | 16K、32K，先查模型有效長度 |
| 槽位倍率 | 4×、8× | 2×、16× |
| 初始設定 | $C=4096,W_{\rm recent}=64,S=0,P=8,I=12$ | 掃描 Tile 64/128、Probe、保護數與重壓間隔 |
| Decode | 128 個 token，固定工作量 | 32、512 個 token，另跑自然停止 |
| 任務 | 固定 trace、passage retrieval、NLL | LongBench、RULER、多輪與長距證據 |
| 執行模式 | FP64 小型參考、BF16 eager | BF16 CUDA Graph、混合精度消融 |

建議先在使用者既有 WSL 環境以 `~/huggingface/Qwen3-0.6B` 為候選模型路徑，整合前核對 config、q_norm、head_dim、RoPE 參數與權重。若 16 GB 無法同時容納完整對照與壓縮版本，分開程序執行同一份 token IDs。各層 trace 可逐層寫入 CPU 或磁碟，不要為量測解碼把所有 trace 常駐 GPU。

### 11.3 指標與公平比較

- **Attention**。主報 $\|O-\hat O\|_2$，相對量為 $\|O-\hat O\|_2/\max(\|O\|_2,\epsilon)$，預先固定 $\epsilon$。分層、分 head、分 Query 報 p50、p95、p99 與最差 head，另報接近零的分母數量。
- **語言模型**。同一批 teacher-forced token 上計算 $D_{\rm KL}(p_{\rm full}\Vert p_{\rm comp})$，對完整 vocabulary 的 log-softmax 用 FP32。PPL 為 $\exp(\sum{\rm NLL}/\#\text{有效 token})$。報 $(\text{PPL}_{c}/\text{PPL}_{f}-1)\times100\%$。檢索同時報 accuracy、原先答對後答錯的條件流失率與反向改善數。
- **時間**。固定相同 prompt、輸出長度、dtype、後端與 graph 策略。至少 10 次 warm-up 和 30 次穩態量測作為起點。CUDA events 量 GPU，牆鐘量端到端，正確同步。拆出模型載入、編譯、capture、Prefill、壓縮、第一 token、後續 decode 和重壓。冷啟與穩態分報。TTFT 自請求進入至第一個 token 可用。TPOT 為首 token 之後時間除以剩餘生成數。吞吐為全部完成的生成 token 除以對應時間窗。
- **不確定性**。固定資料版本、切分與 seed。以完整請求做成對 bootstrap，避免把同一 prompt 的 heads 視為獨立樣本。報樣本量、95% 區間與失敗案例。任何調參使用獨立開發集合，若按外部品質調參就不能無條件宣稱整個研究流程完全 data-free。
- **效能歸因**。加入 full KV + 相同自訂偏置 kernel 且所有 count=1 的控制組，區分縮短 KV 帶來的收益與換後端造成的成本。記錄同時運行的其他工作負載、驅動、CUDA、Torch、Triton、模型與程式 commit。

建議每次請求輸出一列，另存逐 head 診斷資料。

```text
run_id,method,model_revision,request_id,seed,batch,T,M,W,S,P,g,tile,I,chunk,
decode_tokens,graph,dtype,logical_bytes,peak_allocated,peak_reserved,
cost_upper,dual_lower,repair_steps,attn_l2,attn_rel_l2,kl,nll,nll_tokens,
retrieval_correct,prefill_ms,compress_ms,ttft_ms,decode_ms,recompact_ms,status
```

### 11.4 決策門檻與停止條件

以下是工程優先順序，沒有任何實測勝幅預設。

| 階段 | 通過條件 | 失敗時的處理 |
|---|---|---|
| 數學正確性 | 枚舉、恆等式、界、槽位、無重疊與計數守恆全部通過 | 先修正實作，不進行加速比較 |
| 研究價值 | 固定候選與預算後，完整成本在 held-out Query 上優於簡單基線，報成對區間 | 檢查過鬆的 $D$、Probe 漂移與候選樹限制 |
| 近似解 | 同時報精確差距、對偶下界、修復時間與品質 | 若修復昂貴則縮小局部 DP 範圍或改變 Tile |
| 部署價值 | 同品質與同工作量下端到端時間下降，峰值符合裝置預算 | 找出偏置 kernel、重壓或 cache 搬移成本 |
| 投稿說法 | 只有完成對應實驗才主張泛化、加速、低峰值與跨請求 replay | 縮小主張並揭露負結果 |

## 12. 三個頂會審稿質疑與研究修正

### 質疑一　固定 Query 的證書能預測未來嗎？

**修正**　把因果 Probe、相同歷史的 Lipschitz 延伸與真正的 held-out 評估分開。報告距離過大時的退化、不同任務與不同層的結果。若上界僅能保證當前 Probe，論文應直接限定在觀測 Query 的切分控制。

### 質疑二　上界最佳化是否比簡單規則更值得付出計算成本？

**修正**　同時提供真實誤差窮舉、上界 DP、快速解、對偶下界與實機成本。把問題分成「上界是否有用」與「求解器是否划算」。若排序較準但壓縮時間高於可節省的 decode 時間，應報打平長度。若連簡單基線都無法超越，停止加入更多機制。

### 質疑三　與既有樹形壓縮、Query-aware 方法有何差別？

**修正**　將候選貢獻限定為局部代數殘差、可跨合併累加的界、與該界直接一致的固定預算求解，以及實測可行的系統版本。單獨使用樹、近期 Query、偏置或動態規劃不足以主張首創。正式投稿前需逐篇比較定理假設、候選集合、是否重估 Value、是否提供全域可加成本、是否有對偶差距及實機結果。

| 相關工作 | 應比較的重點 |
|---|---|
| [TreeKV，IJCAI 2025](https://www.ijcai.org/proceedings/2025/899) | 既有樹結構 KV 壓縮與位置平衡，避開名稱與樹本身的新穎性主張 |
| [RefineKV](https://arxiv.org/abs/2611.28171) | Query-adaptive error bounds、群組近似與展開政策，是最需比對的理論方向 |
| [KeepKV](https://arxiv.org/abs/2504.09936) | 合併造成的輸出擾動及其補償 |
| [SelKV](https://arxiv.org/abs/2607.16213) | merge-or-drop 決策與注意力補償，對比固定 log-count 的取捨 |

以上是定位起點，未完成系統性首創性查核。本文定理由明示的 Softmax、凸性與樹遞迴自行推導。研究價值仍需最接近方法的同預算比較支持。

## 13. 已完成的數值驗證與交付邊界

使用 Python、NumPy 2.3.5、CPU FP64。附錄 A 固定使用 $N=3,5,8,11,16$，一般隨機、相同 Key、相同 Value、大 Query 四種情境，每組 10 個種子。每棵樹有 6 個 Query，葉質量為 1 到 8 的整數，維度為 8。比較時採同一棵平衡時間樹，絕對成本差超過 $10^{-10}$ 才記為次最佳。恆等式的向量比較使用程式中 `np.allclose` 的相對容許值與指定絕對容許值。

| 檢查 | 結果 |
|---|---:|
| 測試樹數 | 200 |
| Query × 合法切分檢查 | 188,160 |
| 全域恆等式或誤差界斷言失敗 | 0 |
| 預算案例 | 1,720 |
| 精確 DP 相對枚舉不一致 | 0 |
| 單純由根貪婪分裂高於最佳成本 | 360 / 1,720（20.93%） |
| 12 輪對偶搜尋加修復高於最佳成本 | 125 / 1,720（7.27%） |
| 對偶下界超過最佳成本或修復切分不合法 | 0 |

在這批合成案例，次最佳案例數減少 235，比例下降 13.66 個百分點。案例包含相同樹上的不同預算與大量退化平手，不能當作獨立隨機樣本或模型品質勝率。這項比較只回答「求解器多常錯過上界最小值」。它沒有測量模型 PPL、實際 Attention 改善幅度、TTFT、GPU 吞吐量或相對舊版 KVQuota 的勝幅。

## 附錄 A　單檔可執行驗證器

將下方區塊另存為 `verify_gesc.py`，安裝 `numpy==2.3.5` 後執行 `python verify_gesc.py`，請勿使用停用斷言的 `-O`。本程式直接從葉資料計算所有代表，刻意與 GPU 的遞迴平均分離，以提供獨立參考。`cuts` 會枚舉所有切分，只適用小樹。測試聚合所有 Query 的平均成本，未涵蓋 causal mask、真實模型與 GPU 排程。

```python
import numpy as np
from itertools import product
from functools import lru_cache

def trial(n, seed, mode):
    rng = np.random.default_rng(seed)
    d, p = 8, 6
    k, v = rng.normal(size=(2,n,d))
    if mode == 1: k[:] = k[0]
    if mode == 2: v[:] = v[0]
    q = rng.normal(size=(p,d)) * (12 if mode == 3 else 1)
    mass = rng.integers(1,9,size=n)
    shift = (q @ k.T / np.sqrt(d)).max(1)
    nodes, ch, cost, inc, residual = {}, {}, {}, {}, {}
    def build(i,j):
        u = i,j
        w = mass[i:j]
        a = np.average(k[i:j],0,weights=w)
        b = np.average(v[i:j],0,weights=w)
        e = np.exp(q@a/np.sqrt(d)-shift)
        nodes[u] = (w.sum(), b, e)
        if j-i > 1:
            h = (i+j)//2
            ch[u] = build(i,h), build(h,j)
        return u
    root = build(0,n)
    def NZ(cut):
        z = np.zeros(p)
        num = np.zeros((p,d))
        for u in cut:
            m,b,e = nodes[u]
            z += m*e
            num += (m*e)[:,None]*b
        return num,z
    num,z = NZ([(i,i+1) for i in range(n)])
    D = 2*np.linalg.norm(v,axis=1).max()
    for u,(m,b,e) in reversed(nodes.items()):
        if u not in ch:
            cost[u] = np.zeros(p)
            residual[u] = np.zeros((p,d)),np.zeros(p)
            continue
        l,r = ch[u]
        x,a,f = nodes[l]
        y,c,g = nodes[r]
        dz = x*f+y*g-m*e
        R = x*y/m*(f-g)[:,None]*(a-c)
        dn = dz[:,None]*b + R
        direct = NZ([l,r])[0]-NZ([u])[0]
        assert np.allclose(dn,direct,atol=1e-10) and dz.min()>-1e-10
        inc[u] = (D*dz.clip(0)+np.linalg.norm(R,axis=1))/z
        cost[u] = cost[l]+cost[r]+inc[u]
        residual[u] = (residual[l][0]+residual[r][0]+dn,
                       residual[l][1]+residual[r][1]+dz)
    @lru_cache(None)
    def cuts(u):
        out = [(u,)]
        if u in ch:
            l,r = ch[u]
            out += [a+b for a,b in product(cuts(l),cuts(r))]
        return out
    @lru_cache(None)
    def dp(u,m):
        if m==1: return cost[u].mean(),(u,)
        l,r = ch[u]
        candidates=[]
        for j in range(max(1,m-r[1]+r[0]),min(m-1,l[1]-l[0])+1):
            a,x = dp(l,j)
            b,y = dp(r,m-j)
            candidates.append((a+b,x+y))
        return min(candidates)
    opt = np.full(n+1,np.inf)
    for cut in cuts(root):
        val = sum(cost[u] for u in cut)
        a,b = NZ(cut)
        err = num/z[:,None]-a/b[:,None]
        exact = sum(residual[u][0]-residual[u][1][:,None]*(a/b[:,None])
                    for u in cut)/z[:,None]
        assert np.allclose(err,exact,atol=1e-10)
        assert (np.linalg.norm(err,axis=1)<=val+1e-10).all()
        opt[len(cut)] = min(opt[len(cut)],val.mean())
    gaps=[]
    def dual(u,lam):
        single = (cost[u].mean()+lam,(u,))
        if u not in ch: return single
        l,r = ch[u]
        a,x = dual(l,lam)
        b,y = dual(r,lam)
        return min(single,(a+b,x+y),key=lambda item:item[0])
    def repair(m):
        lo,hi = 0.,cost[root].mean()+1.
        front = [root]
        lower = 0.
        for _ in range(12):
            obj,chosen = dual(root,(lo+hi)/2)
            lam = (lo+hi)/2
            lower = max(lower,obj-lam*m)
            if len(chosen)>m:
                lo=lam
            else:
                hi=lam
                front=list(chosen)
                if len(front)==m: break
        while len(front)<m:
            u=max((u for u in front if u in ch),
                  key=lambda u:(inc[u].mean(),-u[0]))
            front.remove(u)
            front.extend(ch[u])
        assert tuple(sorted(front)) in cuts(root)
        return sum(cost[u].mean() for u in front),lower
    misses=0
    for m in range(1,n+1):
        best,cut = dp(root,m)
        assert len(cut)==m and abs(best-opt[m])<1e-10
        front = [root]
        while len(front)<m:
            u = max((u for u in front if u in ch),
                    key=lambda u:(inc[u].mean(),-u[0]))
            front.remove(u)
            front.extend(ch[u])
        gap = sum(cost[u].mean() for u in front)-best
        assert gap>=-1e-10
        gaps.append(gap)
        approx,lb = repair(m)
        assert lb<=best+1e-10 and best<=approx+1e-10
        misses+=int(approx>best+1e-10)
    return len(cuts(root))*p, len(gaps), sum(x>1e-10 for x in gaps),misses

if __name__=="__main__":
    runs=[trial(n,1000*mode+seed,mode) for n in (3,5,8,11,16)
          for mode in range(4) for seed in range(10)]
    print("trees, query-cuts, budgets, greedy-suboptimal, dual-suboptimal:",len(runs),*np.sum(runs,0))
```
