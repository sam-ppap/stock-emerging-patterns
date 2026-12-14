# 基於新興型樣挖掘、跨市場隔夜資訊與機器學習之台股股價預測、漲跌分類及可解釋性分析

**大數據分析期末專題｜V8.2 期末完整整合研究版**  
Emerging Patterns · CAEP · Stable CAEP · Random Forest · XGBoost · Logistic Regression · HistGradientBoosting · Regression · Selective Prediction

> 研究定位：保留 V1–V7.5 的股價迴歸、漲跌分類與型樣挖掘，並於 V8.2 延伸至開盤前跨市場資訊與五票共識。以下區分各版本實驗條件及證據來源，不將不同覆蓋率的結果視為公平對照。非交易策略或即時投資訊號。

## 最新研究成果與快速導覽

| V8.2 五票共識（第 2–4 折） | Accuracy | Balanced Accuracy | Coverage |
|---|---:|---:|---:|
| 台積電（2330） | 74.48% | 74.48% | 70.19% |
| 鴻海（2317） | 69.69% | 69.03% | 46.99% |
| 聯發科（2454） | 69.29% | 69.43% | 54.04% |
| **三股合併** | **71.53%** | **71.53%** | **57.07%** |

以上為組員提供的歷史實驗紀錄與 V8.2 Notebook 參考值，尚未取得固定輸入快照重新運算。五票共識僅對達成一致的樣本預測；並非每日均有 71.53% 的預測準確率。

- [Streamlit 研究展示平台](https://stock-emerging-patterns-6767.streamlit.app/)
- [V8.2 Colab Notebook](v82/V82_overnight_research_Colab.ipynb) ｜ [Python 主程式](v82/v82_research.py) ｜ [V8.2 研究說明](v82/V82_RESEARCH.md)
- [V7.5 更新說明](V75_更新說明.md) ｜ [V7.5 Python](v75_research.py) ｜ [V7.5 Colab](v75_colab.ipynb)
- [V7.4 Python](stock_v7_caep.py) ｜ [V7.4 Colab](stock_v7_caep_colab.ipynb) ｜ [網站部署說明](網站部署說明.md)

## 1. 研究動機、問題與目標

期中 V1–V6 已完成直接股價預測、報酬率迴歸、技術特徵擴充、大盤資訊與 1/5 日分類，以及 RF/XGBoost 比較。期末進一步研究是否能從歷史行情挖掘對未來漲跌具有辨識力的型樣，提供可解釋的預測依據，並改善跨時間區段的穩定性。

研究問題：技術指標組合能否形成新興型樣？這些型樣能否在不同時間區段維持辨識能力？台股開盤前可得的海外市場資訊是否有助於預測？模型意見不一致時，放棄預測能否改善已預測樣本的準確率，以及需付出多少覆蓋率代價？

本研究包含三個互補任務：收盤價迴歸（Regression）、漲跌分類（Classification）、可解釋新興型樣挖掘（Emerging Pattern Mining）。V8.2 主實驗專注於開盤前一日方向分類，不代表新版也重新執行了舊版全部迴歸實驗。

## 2. 版本演進

| 版本 | 核心內容 | 實驗定位 |
|---|---|---|
| V1 | 9 項特徵直接預測收盤價與分類 | V1_DirectPrice_RF / V1_RF |
| V2 | 預測報酬率再換算收盤價 | V2_Return_RF |
| V3 | 14 特徵分類 | RF、LR、HGB |
| V4 | 19 特徵（加入大盤） | RF / 19 特徵 |
| V5 | 1 日、5 日分類 | H1、H5 |
| V6 | RF 與 XGBoost | 相同特徵與日期比較 |
| V7.1 | 8 特徵 CAEP | H1_F8 / H5_F8 |
| V7.2 | 14 特徵 CAEP | H1_F14 / H5_F14 |
| V7.3 | 19 特徵 CAEP | H1_F19 / H5_F19 |
| V7.4 / V7.4.1 | 統一對照、解釋及正式資料實驗 | 多數、Persistence、RF、XGBoost、LR、HGB、CAEP |
| V7.5 | Stable CAEP 與 CAEP+RF 混合模型 | 原有 1/5 日任務、四輪時間序列驗證 |
| V7.6–V8.1 | 探索性延伸 | 型樣穩定性、海外市場時點對齊、同日期比較、籌碼特徵等；各中間版完整紀錄尚未提供 |
| V8.2 | 累積隔夜資訊、跨市場同儕、四/五票共識 | 次一交易日 08:45 預測當日收盤方向 |

V7.4 是統一實驗設計下的重建與擴充，不是 V1–V6 Notebook 的逐行復刻。保留原始檔案及期中數字，不將舊準確率直接當同條件對照。V8.2 依組員提供的原始程式模組與 Notebook 整理；不假設未提供的中間版皆已獨立重現。

## 3. 資料、目標與資訊時間

### 3.1 V7.4.1 固定資料實驗

三支個股 2330.TW、2317.TW、2454.TW，另有 ^TWII。資料期間設定為 2020-01-01 至 2026-12-08（END=2026-12-09，不含該日）。採原始 Notebook 的 `auto_adjust=False`，除權息與拆股可能造成跳空。四個 Yahoo Finance 快照 CSV 各 1683 筆，2026-12-08 收盤價均缺失，去除尾端缺值後最後有效日期為 2026-12-07。未填補缺失收盤價。Yahoo 後續修訂可能改變資料；保留原始快照。

收盤後使用當日已知行情，大盤按日期精確合併；清理非正價格、無效成交量、缺值及重複日期，保留無效行情缺口，不能偵測資料源完全缺失的交易日期。1 日及 5 日均為交易日；五日後分類比較第五日收盤與當日，非五筆每日方向預測。平盤歸非漲（0）。

- 報酬率：$r_{t,h}=C_{t+h}/C_t-1$。
- 分類：$y_{t,h}=1$ 若 $r_{t,h}>0$，否則為 0。
- V1 直接預測 $C_{t+h}$；V2 預測報酬率後換算 $\hat C_{t+h}=C_t(1+\hat r_{t,h})$。
- 價格基準：當日收盤價；分類基準：訓練多數類別、前 h 日報酬方向（Persistence）。

### 3.2 V8.2 跨市場資料與預測目標

沿用 V8.1 固定快照 `V81_input_snapshot.zip`，包含 15 份 CSV。資料涵蓋三支台股、台灣大盤、美股五項市場序列，以及三股法人與融資融券資料。Notebook 不重新下載 Yahoo Finance 或 FinMind，亦不需要 API Token。確切日期與有效樣本須由快照及正式結果核對，不能直接沿用 V7.4.1 的期間。

| 海外市場 | 用途 |
|---|---|
| NASDAQ | 美國科技股市場資訊 |
| SOX | 半導體產業市場資訊 |
| SPY | 美國大型股市場資訊（S&P 500 ETF） |
| TSM | 台積電 ADR 市場資訊 |
| VIX | 市場預期波動資訊 |

V8.2 的特徵錨點 t 為前一台股交易日，於下一交易日 08:45 進行方向預測，目標仍為 $C_{t+1}>C_t$，平盤屬非上漲。此任務與前日收盤後即預測的資訊集合不同。逐筆結果中的 `date` 是前一交易日特徵錨點，不是實際預測日。

## 4. 特徵工程（8 → 14 → 19 → 39）

### 4.1 原始台股技術特徵

V7.4.1 使用統一共同樣本與切分。V1 九特徵：Close、MA5、MA20、RSI14、Return1、Return5、VolumeRatio、Close_MA5、Close_MA20。MA 為簡單移動平均，指標只使用 t 日及之前資訊。

| 特徵 | 公式／定義 |
|---|---|
| RSI14 | 100−100/(1+平均漲幅/(平均跌幅+1e−10))，14 日簡單平均 |
| Return1、Return5 | C_t/C_(t−k)−1，k=1、5 |
| VolumeRatio | V_t/近 5 日平均成交量（與期中 app.py 一致） |
| Close_MA5、Close_MA20 | C_t/MA_k−1 |
| MA5_MA20 | MA5/MA20−1 |
| DailyRange | (High−Low)/Close |
| Return3、Return10 | C_t/C_(t−k)−1，k=3、10 |
| Volatility5、Volatility20 | 近 k 日單日報酬樣本標準差（ddof=1） |
| MA20Slope5 | MA20_t/MA20_(t−5)−1 |
| RSIChange3 | RSI14_t−RSI14_(t−3) |
| TWII_Return1、TWII_Return5 | 大盤 1、5 日報酬 |
| TWII_MA20_Diff | 大盤收盤/大盤 MA20−1 |
| TWII_Volatility10 | 大盤近 10 日單日報酬樣本標準差 |
| RelativeReturn1 | 個股 Return1−大盤 Return1 |

### 4.2 V8.2 特徵組對照

| 程式特徵組 | 項數 | 內容 |
|---|---:|---|
| Base29 | 29 | 原始 19 台股特徵＋五市場各 1/5 日報酬（10） |
| OvernightOnly | 20 | 海外 1/5 日報酬（10）＋隔夜對數報酬及新增交易日數（10） |
| BaseOvernight | 39 | Base29＋累積隔夜資訊（10） |
| CrossMarketPeer | 47 | BaseOvernight＋跨市場同儕資訊（8） |
| OvernightChip | 50 | BaseOvernight＋籌碼特徵（11） |

核心五票共識使用 Overseas/Overnight 與 BaseOvernight 等特徵，並不使用全部 50 項。跨市場同儕及籌碼特徵為對照研究，不能直接認定它們使最終共識準確率提升。

同儕特徵包括其他兩支台股各 1/5 日報酬（4 項），以及 TSM、SOX、NASDAQ、SPY 的海外 5 日報酬相對個股 Return5（4 項）。籌碼資訊包含法人及融資融券衍生特徵。

## 5. V8.2 累積隔夜資訊與時間對齊

```mermaid
flowchart LR
 A[前一台股交易日收盤] --> B[13:45 資訊截點]
 B --> C[海外市場交易資訊]
 C --> D[下一台股交易日 08:45 資訊截點]
 D --> E[共識分類]
 E --> F[當日收盤驗證真實方向]
```

海外行情以美國紐約當地 17:00 作為保守的收盤資料可用時點，轉成 UTC 後與台灣時間截點比較，自動處理夏令時間。只向後查找已可取得的海外收盤行情，1/5 日報酬的 as-of 合併容許最長 5 天差距。不得將未來開盤價加入開盤前特徵。

對每個海外市場，以前一台股交易日 13:45 可得的最新海外收盤價 $C_i$，與下一台股交易日 08:45 可得的最新海外收盤價 $C_j$ 計算：

$$R_{overnight}=\ln(C_j/C_i)$$

$$FreshSessions=j-i$$

若無新增海外交易日，兩者為 0；若台股連休而美股持續交易，累積報酬涵蓋期間新增海外交易日，而非只使用最後一日漲跌。程式以時間戳斷言驗證資料已於截點前可取得。

## 6. Emerging Patterns 與 CAEP 原理

### 6.1 V7.4 型樣挖掘

訓練資料三分位數將連續特徵轉為 bin0/bin1/bin2；重複分界合併，驗證與測試沿用訓練分界。枚舉 1–3 個不同特徵組合，以支持度和成長率篩選。19 特徵共有 19+171+969=1159 種索引組合（未含各區間組合）。

- Support_c(P) = Count_c(P) / N_c。
- GrowthRate_c(P) = Support_c(P) / Support_other(P)。分母 0 且分子正數為 JEP（無窮大）。
- Weight_c(P) = GR/(GR+1) × Support_c = Support_c²/(Support_c+Support_other)。
- RawScore_c(x) = 命中類別 c 型樣的權重加總。
- NormScore_c(x) = RawScore_c(x) / 同類訓練樣本原始分數中位數；中位數為 0 時用正分數中位數，若全 0 則用 1。
- 預測分數較高類別；同分回退訓練多數類別。分數差不是經校準的漲跌機率。
- 原版型樣 Coverage 指至少命中一條型樣的測試樣本比例；FallbackTieRate 為同分回退比例。
- 向量化直接枚舉及限制長度，並非論文 border mining 的完整重製。支持度不代表因果關係或獨立事件機率。

### 6.2 V8.2 Stable CAEP

由每次訓練資料前 40% 估計三分位數切點，再離散化全部該次訓練及測試資料。型樣由 1–2 個特徵組成，支持度至少 5%、成長率至少 1.5。將當次訓練資料依時間切成四區段，逐區檢查相同條件，缺少任一類的區段不計為通過。

$$Stability(P,c)=\frac{\text{通過支持度與成長率檢查的區段數}}{4}$$

$$StableWeight(P,c)=Weight(P,c)\times Stability(P,c)$$

最低穩定性 0.5，亦即至少兩個時間區段通過。各類別將命中型樣的穩定權重累加，再以類別訓練分數中位數正規化。V8.2 以兩類分數差決定方向，同分則回退至訓練多數類別；此訊號再進入共識機制。

例如（教學示意，非實際挖掘結果）：某型樣在上漲類支持度 0.60、非上漲類 0.20，GR=3，基本權重 0.45；若通過四區段中的三段，穩定性 0.75、穩定權重 0.3375。完整實際型樣需由訓練快照額外匯出；V8.2 主程式目前未單獨輸出規則明細 CSV。

## 7. 機器學習、迴歸與五票共識

### 7.1 歷史模型與 V7.4 公平比較

分類模型包含 Majority、Persistence、Random Forest、XGBoost、Logistic Regression、HistGradientBoosting 及 CAEP。3 股 × 2 預測天數 × 3 組特徵 × 7 方法 = 126 筆歷史分類成績；另有 3 股 × 2 天數 × 3 價格方法 = 18 筆迴歸成績及 18 筆迴歸推導方向成績。每股分別訓練。

- CAEP：支持度 2%、5%、10%；成長率 1.2、1.5、2；最長型樣 1、2、3，共 27 組。並列時優先較短型樣、較少規則、較高門檻。
- RF、XGBoost：各 3 組小型參數搜尋（含期中原參數）；LR、HGB 採期中固定參數；相同驗證集與指標，但搜尋預算不完全相等。
- V1/V2 RF Regressor：各 300 棵樹，V1 深度 8、最小葉節點 5；V2 深度 6、最小葉節點 10。此對照包含特徵、目標與參數差異，非單一因素消融。
- 最後已知交易日另重訓模型輸出未來 1/5 日預測，不將未知答案計入準確率；特徵缺失時省略該組預測，查 `status.json`。

### 7.2 V8.2 最終五票來源

| 投票訊號 | 方法及輸入 |
|---|---|
| OvernightOnly_LR | 20 項海外及隔夜特徵，StandardScaler + Logistic Regression |
| BaseOvernight_LR | 39 項核心特徵，StandardScaler + Logistic Regression |
| BaseOvernight_HGB | 39 項核心特徵，HistGradientBoosting |
| CAEP_BaseOvernight | 39 項核心特徵，Stable CAEP |
| ADR_sign | TSM ADR 最新可用 1 日報酬大於 0 時投上漲票 |

LR 使用 C=0.1、max_iter=1000；HGB 使用 max_iter=100、max_leaf_nodes=7、min_samples_leaf=30、l2_regularization=5、learning_rate=0.05；random_state=42。上述為五票策略實際使用之設定。另有 504 筆訓練視窗 LR、不同特徵組及內部驗證選擇策略作為探索性實驗。

這五票並非五個獨立模型：其中兩票是不同特徵的 LR，ADR 是方向規則，且訊號間可能高度相關。機率型模型以輸出大於 0.5 分為上漲，否則非上漲。

令 $v=\sum_{i=1}^{5}\hat y_i$ 為上漲票數。四票門檻 k=4、五票門檻 k=5。

- 若 v ≥ k：預測上漲（1）。
- 若 v ≤ 5−k：預測非上漲（0）。
- 其餘情況：拒絕預測（−1）。

```mermaid
flowchart TD
 A[開盤前可用資料] --> B[技術與海外特徵工程]
 B --> C[OvernightOnly LR]
 B --> D[BaseOvernight LR]
 B --> E[BaseOvernight HGB]
 B --> F[Stable CAEP]
 B --> G[ADR Sign]
 C --> H[四票或五票共識]
 D --> H
 E --> H
 F --> H
 G --> H
 H --> I[上漲]
 H --> J[非上漲]
 H --> K[拒絕預測]
```

## 8. 時間序列驗證與資料洩漏防範

### 8.1 V7.4.1

每股所有歷史模型使用完整 19 特徵、1/5 日均有答案的共同樣本；8 特徵模型亦受共同樣本限制。三股確切交易日期可能不同。前 70% 訓練、中間 15% 驗證、最後 15% 保留測試；按五日標籤日期清除跨界樣本。驗證集 Balanced Accuracy 選參數，重訓至測試前，測試不調參。另以開發集四折時間序列驗證（五日 gap 及標籤日期檢查），RF、XGBoost、LR、HGB、多數類別基準共 240 筆 fold 成績。V1 九特徵 RF 分類另有 6 筆保留測試結果。

### 8.2 V8.2

每股先以可用共同樣本的前 45% 為初始訓練資料，剩餘約 55% 依時間分為四折；每輪擴張歷史訓練範圍，訓練標籤結束日期須早於測試起點。各輪訓練資料再依時間分為前 80% 內訓練及後 20% 內驗證，亦清除跨界標籤。禁止隨機打亂時間或使用未來測試結果調當次模型。

內驗證用於選擇 `InnerSelectedFull` 及 `InnerSelected70` 等探索方法；固定四/五票策略則直接按票數決定。原始探索資料與先前研究有重疊，策略設計可能受既有結果影響；四折回溯測試仍非全新獨立外部驗證。

另外，V8.2 共同樣本篩選繼承 V7.8 的完整性條件，包括下一交易日開盤價是否存在以及籌碼資料完整性。最終五票不以未來開盤價為特徵，但此事後樣本篩選可能造成選擇偏差，須在未來即時驗證中修正。海外可用時點採保守假設，不是實際逐筆資料發布時間。

## 9. 評估公式與專有名詞

以漲為正類：TP 真漲預測漲；TN 真非漲預測非漲；FP 真非漲預測漲；FN 真漲預測非漲。

| 分類指標 | 公式與意義 |
|---|---|
| Accuracy（準確率） | (TP+TN)/(TP+TN+FP+FN) |
| Balanced Accuracy（平衡準確率） | (TP/(TP+FN)+TN/(TN+FP))/2，兩類召回平均 |
| Precision（精確率） | TP/(TP+FP) |
| Recall / TPR（召回率） | TP/(TP+FN) |
| Specificity / TNR（特異度） | TN/(TN+FP) |
| F1 Up | 2×Precision×Recall/(Precision+Recall) |
| Macro F1 | 兩類 F1 等權平均 |
| ROC-AUC | 連續分數區分正負類的排序能力；常數分數在兩類存在時為 0.5 |
| Prediction Coverage（預測覆蓋率） | 實際輸出 0 或 1 的樣本數 / 候選樣本數 |
| Pattern Coverage（型樣命中覆蓋率） | 至少命中一條型樣的樣本比例（原 CAEP 指標） |

V7.4 分母為零的 Precision/F1 等依 sklearn `zero_division=0` 處理，切分缺一類則不執行。V8.2 拒絕預測樣本不計入 Accuracy、BA、Macro F1 及類別 Recall 分母，但計入 Coverage 的候選樣本；無預測時分類分數為 NaN，實際預測子集缺一類時 BA 為 NaN。V8.2 主程式輸出 Accuracy、BA、Macro F1、各類 Recall、Coverage，Precision/ROC-AUC 為原研究指標或待額外計算，不宣稱已匯出新版結果。

$$BA=\frac{1}{2}\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right)$$

| 迴歸指標 | 公式 |
|---|---|
| MAE | mean(abs(y−ŷ)) |
| MSE | mean((y−ŷ)²) |
| RMSE | sqrt(MSE) |
| R² | 1−Σ(y−ŷ)²/Σ(y−ȳ)²；測試集可能為負 |
| ReturnMAE | mean(abs(r−r̂)) |

價格 MAE、MSE 不直接跨不同價格尺度股票混合比較；分類與迴歸各自解讀。

## 10. 歷史實驗成果與研究發現

### 10.1 V7.4.1 已完成正式資料實驗

依原 README 記錄：使用 Yahoo Finance 快照於 Python 正式模式執行三股全部組合，126 筆分類、18 筆迴歸、18 筆迴歸方向、6 筆 V1 分類、240 筆開發 CV；逐筆核對 Accuracy、Balanced Accuracy、MAE 一致，無執行錯誤。原完整結果為 `v741_results.zip`，摘要 `研究結果與分析.md`；網站使用 `research_summary.zip`。原報告採 2026-12-09 09:39 Colab 結果。CAEP 未穩定超越基準；五日 14 特徵平均 BA 50.18%，含零規則回退案例。本次 README 整合未重新核算舊版成績。原始行情留作私人重現，未確認再散布條款前不建議上傳公開儲存庫。

### 10.2 V7.5 與 V8.2 比較

| 比較項目 | V7.5 | V8.2 |
|---|---|---|
| 目標 | 1/5 日後漲跌 | 下一交易日收盤相對前日收盤方向 |
| 預測時點 | 前一交易日收盤後 | 下一交易日開盤前 08:45 |
| 特徵 | 8/14/19 | 39 核心，另有 20/29/47/50 特徵組 |
| 台股與大盤 | 有 | 有 |
| 海外市場及累積隔夜報酬 | 無 | 有 |
| Emerging Patterns / Stable CAEP | 有 | 有 |
| 混合方式 | CAEP+RF | 五票共識 |
| 驗證 | 四輪 | 四輪 |
| 指標對照 | RF 舊基準 | 後三折五票選擇性預測 |
| Accuracy | 51.09% | 71.53% |
| Balanced Accuracy | 50.28% | 71.53% |
| Prediction Coverage | 100% | 57.07% |

帳面 Accuracy 相差 20.44 個百分點，但時點、資料及覆蓋率不同；不能將此差距直接歸因於 CAEP 或任何單一方法，也不是同條件下的模型改善量。

### 10.3 四票與五票共識的取捨

| 策略及範圍 | Accuracy | Coverage |
|---|---:|---:|
| 三股四票，第 2–4 折 | 66.69% | 80.08% |
| 三股五票，第 2–4 折 | 71.53% | 57.07% |
| 三股五票，全部四折 | 72.76% | 54.93% |
| 台積電五票，全部四折 | 75.57% | 67.99% |

後三折三股五票共識有 2,043 筆候選樣本，1,166 筆實際預測、834 筆正確、332 筆錯誤、877 筆拒絕。若以所有候選樣本計算，正確且有預測的比例為 834/2043≈40.82%，與「有預測樣本中的 Accuracy」不同。台積電完整四折為 467/618 正確、618/909 有預測。這些均為 Notebook 參考紀錄，不是本次重新執行結果。

在同版後三折比較，四票到五票提高約 4.84 個百分點的已預測樣本準確率，同時覆蓋率下降約 23.01 個百分點，呈現 Accuracy–Coverage Trade-off。台積電後三折準確率與覆蓋率最高；跨市場產業連動是否為原因仍需消融及新資料驗證。後續應比較同一時點、同一候選樣本的全覆蓋模型，以及在相同覆蓋率下的策略；另需實際型樣與移除 CAEP 一票的實驗評估型樣挖掘貢獻。

## 11. 執行方法與專案檔案

### 11.1 V8.2 最新實驗（推薦 Colab）

1. 開啟 [V8.2 Colab Notebook](v82/V82_overnight_research_Colab.ipynb)，下載或匯入 Google Colab。
2. 使用 CPU 執行階段，執行全部儲存格；Notebook 會建立隔離的套件環境、寫入四個 Python 模組。
3. 第 3 步上傳原本 `V81_input_snapshot.zip`（15 份 CSV），不是 V81 或 V82 的結果 ZIP。程式核對 SHA-256，若非原快照仍可執行但不可宣稱完全重現。
4. 執行三股四輪實驗，實際訓練模型及挖掘型樣。第 5、6 步顯示當次 CSV 結果並與原紀錄比對。
5. 下載 `V82_full_results.zip`。若數值有差異，保留實際重跑成果，不強制改成參考值。

本機操作：使用 Notebook 內指定依賴版本，取得輸入快照後，於專案根目錄執行（快照路徑依實際檔案位置調整）：

```bash
python v82/v82_research.py --snapshot V81_input_snapshot.zip --out v82_results
```

### 11.2 V7.4.1 歷史版本

原 Notebook 自帶核心 Python、不依賴 GitHub 下載另一個 .py。預設使用上傳的 `v74_stock_data.zip`、`demo=False`、`fast=False`，每次建立新結果資料夾並於最後下載 ZIP。CPU 即可。

```bash
python -m pip install yfinance pandas numpy scikit-learn matplotlib xgboost
python stock_v7_caep.py --data-zip v74_stock_data.zip
# 若已有 v74_results，另指定輸出目錄
python stock_v7_caep.py --data-zip v74_stock_data.zip --output v74_results_new
# 快速自測（人工資料及縮小參數格，不是正式市場結果）
python stock_v7_caep.py --demo --fast
```

省略 `--data-zip` 則線上下載，資料可能因日期與修訂不同。V7.5 另見其版本說明與 Notebook；勿覆蓋歷史程式。

### 11.3 GitHub 結構

```text
stock-emerging-patterns/
├── README.md
├── app.py
├── requirements.txt
├── research_summary.zip
├── stock_v7_caep.py
├── stock_v7_caep_colab.ipynb
├── v75_research.py
├── v75_colab.ipynb
├── v75_summary.zip
├── V75_更新說明.md
├── 網站部署說明.md
├── v82_dashboard.py
├── pages/
│   └── 08_V82_研究成果.py
└── v82/
    ├── V82_RESEARCH.md
    ├── V82_overnight_research_Colab.ipynb
    ├── v76_research.py
    ├── v78_research.py
    ├── v81_chip.py
    └── v82_research.py
```

原有 `README_V82_APPEND.md` 為先前合併用摘要，可在確認無引用後移除。上圖省略 .gitignore 等非研究檔案；不要求上傳原始行情快照。

## 12. 實驗輸出與重現檢查

### 12.1 V7.4

根目錄包含 `all_classification_metrics.csv`、`all_regression_metrics.csv`、`all_regression_direction_metrics.csv`、`classification_mean_by_stock.csv`（股票等權平均及股票數）、`all_future_classification.csv`、`all_future_regression.csv`、`comparison_H1.png`、`comparison_H5.png`、`environment.json`、`errors.json`、`status.json`、`market_raw.csv`。每股另有 `v1_classification_metrics.csv`、`legacy_development_cv.csv`，並保留原始行情、特徵與標籤、切分明細。各 H/F 子資料夾包含參數驗證、規則、前十型樣、離散分界、逐筆預測與解釋、特徵重要性、混淆矩陣、比較圖及未來預測；迴歸子資料夾有價格預測圖、逐筆價格及指標。

完整正式實驗須 `complete=true`、`demo=false`、`fast=false`、126 筆分類、18 筆迴歸、errors 為空。最新預測理論上 90 筆分類及 18 筆迴歸，特徵缺漏可能較少，應查實際筆數。任一股票失敗時不可把剩餘平均當三股平均。

### 12.2 V8.2

| 輸出 | 內容 |
|---|---|
| predictions.csv | 股票、折次、前日錨點、方法、真實方向及預測（−1 為拒絕） |
| choices.csv | 內驗證策略選擇、訓練/驗證/測試筆數 |
| session_audit.csv | 海外市場無新增及多交易日的樣本統計 |
| summary.csv / pooled.csv | 完整四折個股及合併成績 |
| summary_folds_2_4.csv / pooled_folds_2_4.csv | 第 2–4 折個股及合併成績 |
| fold_metrics.csv | 各股、各折、各方法成績 |
| V82_full_results.zip | Colab 匯出的重現結果 |

合併成績依逐筆樣本合併計算，不是三股百分比直接平均。新版完整結果尚未取得，混淆矩陣、每折成績、實際重要型樣與消融分析暫不能補造。

## 13. Streamlit 研究展示平台

網站入口 `app.py`，以 `requirements.txt` 安裝依賴。舊版預設讀取 `research_summary.zip`，不重訓或下載最新行情；完整歷史行情與逐筆預測須依原網站功能上傳完整結果 ZIP。保留既有 V7.4/V7.5 研究功能。

V8.2 新增 `v82_dashboard.py` 與 `pages/08_V82_研究成果.py`，提供各股歷史成果、Accuracy/BA/Coverage、四票與五票比較、Stable CAEP 介紹、互動式手動投票與研究限制。若使用傳統 Streamlit pages 架構可從側欄進入；若原 app 使用自訂 navigation，須額外註冊該頁。檔案已上傳 GitHub main，實際網頁顯示與舊功能仍待驗收。此頁為歷史成果展示與模擬，不是即時 V8.2 推論。

本機可用 `streamlit run app.py` 啟動原網站（依原 requirements 安裝）。已部署之網址與 GitHub 分支設定不必為新版另建一個 App。

## 14. 研究限制、未來方向及結論

- V7.4.1 與 V8.2 為不同研究設計，不能直接做同條件效能比較；歷史資料重疊，尚無全新獨立期間驗證。
- 五票並非獨立訊號；選擇性預測可能提高已預測樣本準確率，但減少預測機會。尚需同覆蓋率、去除 CAEP 及各特徵組的公平消融實驗。
- 共同樣本篩選可能含事後完整性偏差；資料來源的可得時點與發布時間仍須在前瞻實驗中驗證。
- V8.2 原始輸入快照及完整結果未取得，尚未重新訓練。新聞情緒尚未納入此版，籌碼只作對照。
- 尚未納入交易成本、滑價、資金管理、可成交價格等，方向準確率不等於投資獲利。價格調整、公司事件與市場結構改變亦可能影響結果。

結論：本研究由單純股價預測，延伸至可解釋的 Emerging Patterns、時間穩定性與跨市場資訊。原版 CAEP 未穩定超越分類基準；V8.2 歷史結果顯示較嚴格的共識門檻可提高已預測樣本準確率，代價是較低覆蓋率。真正的改良幅度、型樣挖掘的獨立貢獻及未來泛化能力仍需進一步驗證。

## 15. 期末簡報與 NotebookLM

建議順序：研究動機與期中成果 → 版本演進 → 資料來源 → 8/14/19/39 特徵 → 迴歸與分類 → 海外市場時間對齊 → EP 支持度與成長率 → Stable CAEP → 五票共識 → 時間序列驗證 → 評估公式 → 舊版與新版各股結果 → Accuracy–Coverage 取捨 → Streamlit 展示 → 研究限制及結論。

搭配正式輸出 CSV、圖表、實際型樣與程式碼，將公式放圖旁、英文專有名詞放頁腳；未取得的逐筆數據不得生成假圖表。保留 CAEP 未超越基準的歷史發現，不因新版結果而省略。簡報主要呈現型樣挖掘及其與跨市場資訊、共識模型的關係。

## 16. 參考資料

- 期中簡報與講稿（第六組）；[原期中網站 app.py](https://github.com/kevinLin-snake/stock-prediction-project/blob/main/app.py)。
- Dong, G., Zhang, X., Wong, L., & Li, J. (1999). [CAEP: Classification by Aggregating Emerging Patterns](https://corescholar.libraries.wright.edu/knoesis/374/).
- [scikit-learn: Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [XGBoost documentation](https://xgboost.readthedocs.io/)
- [yfinance](https://github.com/ranaroussi/yfinance)
- [FinMind](https://finmind.github.io/)（原始籌碼快照來源相關工具；V8.2 重現不重新下載）
- [Streamlit documentation](https://docs.streamlit.io/)
- 本組 V7.4.1 原 README、V7.5 更新資料、組員提供 V8.2 Notebook、四個原始 Python 模組及歷史成果截圖。
