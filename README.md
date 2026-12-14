# 基於新興型樣挖掘與機器學習之台股股價預測、漲跌分類及可解釋性分析

**大數據分析期末專題｜V7.4.1 補全整合研究版**  
Emerging Patterns · CAEP · Random Forest · XGBoost · Logistic Regression · HistGradientBoosting · Regression

## 1. 研究動機與版本演進
期中 V1–V6 已完成直接股價預測、報酬率迴歸、技術特徵擴充、大盤資訊與 1/5 日分類，以及 RF/XGBoost 比較。期末進一步研究是否可從歷史行情挖掘對未來漲跌具有辨識力的型樣，並提供可解釋的預測依據。V7.4 是統一實驗設計下的重建與擴充，不是原 V1–V6 notebook 的逐行復刻。保留原始檔案與期中數字，不直接拿舊準確率當本版對照。

| 版本 | 核心內容 | 本版對應 |
|---|---|---|
| V1 | 9 項特徵直接預測收盤價與分類 | V1_DirectPrice_RF / V1_RF |
| V2 | 預測報酬率再換算收盤價 | V2_Return_RF |
| V3 | 14 特徵分類 | RF、Logistic Regression、HistGradientBoosting |
| V4 | 19 特徵（加入大盤） | RF / 19 特徵 |
| V5 | 1 日、5 日分類 | H1、H5 |
| V6 | RF 與 XGBoost | 相同特徵與日期比較 |
| V7.1 | 8 特徵 CAEP | H1_F8 / H5_F8 |
| V7.2 | 14 特徵 CAEP | H1_F14 / H5_F14 |
| V7.3 | 19 特徵 CAEP | H1_F19 / H5_F19 |
| V7.4 | 統一對照與解釋 | Majority、Persistence、RF、XGBoost、LogisticRegression、HistGradientBoosting、CAEP |

## 2. 操作方式
- GitHub：將本 ZIP 解壓後的 `stock_v7_caep.py`、`stock_v7_caep_colab.ipynb`、`README.md` 上傳到目前的 Repository 根目錄，覆蓋同名舊版。Git commit 可保留舊版歷史。
- Colab：上傳 notebook 或從 GitHub 開啟，CPU 即可；執行階段 → 全部執行。Notebook 自帶 Python 核心程式，不依賴 GitHub 下載另一個 .py。預設使用上傳的 `v74_stock_data.zip`、`demo=False`、`fast=False`；每次建立新結果資料夾，最後 ZIP 下載。
- 本機：`python -m pip install yfinance pandas numpy scikit-learn matplotlib xgboost`，再執行 `python stock_v7_caep.py --data-zip v74_stock_data.zip`（如省略 `--data-zip` 則線上下載）。如已存在 `v74_results`，改用 `--output v74_results_new`。
- 快速自測：`python stock_v7_caep.py --demo --fast`。此模式使用人工資料及縮小參數格，不可當正式股市實驗。

## 3. 資料、目標與設計決策
三支個股 2330.TW、2317.TW、2454.TW，另下載 ^TWII。日期 2020-01-01 至 2026-12-08（END=2026-12-09，不含該日）。採用原始 Notebook 的 `auto_adjust=False`；除權息、拆股可能造成價格跳空。本次使用使用者上傳 Yahoo Finance 快照，四個 CSV 各 1683 筆，2026-12-08 收盤價均缺失，故去除尾端缺值，最後有效日期 2026-12-07。未填補缺失收盤價。此為固定期間研究，Yahoo 後續修訂或調整可能改變資料；輸出原始下載快照。收盤後使用當日已知行情；大盤按日期精確合併，不補未來資料。清理非正價格、無效成交量、缺值、重複日期；保留無效行情缺口，不能偵測資料源完全缺失的交易日期。1 日及 5 日均指交易日；五日後分類是比較第五日收盤與當日，而非每天漲跌的五筆預測。平盤歸非漲（0）。

- $r_{t,h}=C_{t+h}/C_t-1$；分類 $y_{t,h}=1$ 若 $r_{t,h}>0$，否則 0。
- V1 直接預測 $C_{t+h}$；V2 預測 $\hat r_{t,h}$ 後換算 $\hat C_{t+h}=C_t(1+\hat r_{t,h})$。
- 價格基準：當日收盤價；分類基準：訓練多數類別、前 h 日報酬方向（Persistence）。

### 特徵工程（8 → 14 → 19）
已核對使用者提供的期中原始 Notebook（股票預測 (1).ipynb）。本版使用統一共同樣本與切分，而非重現每一版的個別資料清理流程。V1 九特徵：Close、MA5、MA20、RSI14、Return1、Return5、VolumeRatio、Close_MA5、Close_MA20。MA 為簡單移動平均；所有指標僅使用 t 日及之前資訊。

| 特徵 | 本版公式/定義 |
|---|---|
| RSI14 | 100−100/(1+平均漲幅/(平均跌幅+1e−10))，14 日簡單平均，沿用原 Notebook |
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

## 4. 分類研究與公平比較
3 股 × 2 預測天數 × 3 組特徵 × 7 方法 = 126 筆歷史分類成績；另有 3 股 × 2 天數 × 3 價格方法 = 18 筆迴歸成績，及 18 筆迴歸推導方向成績。每支股票分別訓練。為公平比較，該股所有歷史模型使用相同完整 19 特徵、1/5 日皆有答案的共同樣本；所以 8 特徵模型也會被共同樣本限制。三股的確切交易日可能不同。最後 15% 為保留測試集，前 70% 訓練、中間 15% 驗證；所有分界按五日標籤日期清除跨界樣本。驗證集 Balanced Accuracy 選參數，之後重訓至測試前；測試集不參與調參。主實驗為單次時間切分，另以開發集執行四折時間序列驗證（五日 gap 與標籤日期檢查），RF、XGBoost、Logistic Regression、HistGradientBoosting 及多數類別基準，共 240 筆 fold 成績。V1 的 9 特徵 RF 分類另有 6 筆保留測試結果。歷史資料可能與期中重疊，不是全新外部驗證。

- CAEP：支持度 2%、5%、10%；成長率 1.2、1.5、2；最長型樣 1、2、3，共 27 組。並列時優先較短型樣、較少規則，再較高門檻。
- RF、XGBoost：各 3 組小型參數搜尋（含期中原參數），Logistic Regression 與 HistGradientBoosting 採期中固定參數；以相同驗證集與指標選擇，但搜尋預算不完全相等。
- V1/V2 RF Regressor：沿用各自期中模型參數：V1 為 300 棵樹、深度 8、最小葉節點 5；V2 為 300 棵樹、深度 6、最小葉節點 10。故此對照包含特徵、目標及參數差異，不是單一因素消融。
- 最後一個已知交易日另外重訓各模型並輸出未來 1/5 日預測，不把未知答案計入準確率。若最新日特徵缺失，該組未來預測省略，檢查 status.json 的筆數。

## 5. Emerging Patterns 與 CAEP 原理
訓練資料三分位數把連續特徵轉為 bin0/bin1/bin2；重複分界合併。分界只由當次訓練資料估計，驗證及測試沿用。枚舉 1–3 個不同特徵的組合，以支持度與成長率篩選。19 特徵共有 19+171+969=1159 種特徵索引組合（不含各區間組合）。

- Support_c(P) = Count_c(P) / N_c。
- GrowthRate_c(P) = Support_c(P) / Support_other(P)。分母 0 且分子正數為 JEP（無窮大）。
- Weight_c(P) = GR/(GR+1) × Support_c = Support_c²/(Support_c+Support_other)。
- RawScore_c(x) = 所有命中類別 c 型樣的權重加總。
- NormScore_c(x) = RawScore_c(x) / 同類訓練樣本原始分數中位數。中位數為 0 時取正分數中位數，若全 0 則使用 1。
- 預測較高分的類別；同分回退至訓練多數類別。兩類分數差僅是排序分數，不是經校準的漲跌機率。
- Coverage = 至少命中一條型樣的測試樣本比例；FallbackTieRate = 同分回退比例。規則支持度不是因果關係、也不是獨立事件機率。
- 實作採向量化直接枚舉並限制長度，並非論文 border mining 的完整重製。

## 6. 評估公式與專有名詞
以漲為正類：TP 真漲預測漲；TN 真非漲預測非漲；FP 真非漲預測漲；FN 真漲預測非漲。

| 分類指標 | 公式與意義 |
|---|---|
| Accuracy | (TP+TN)/(TP+TN+FP+FN) |
| Balanced Accuracy | (TP/(TP+FN)+TN/(TN+FP))/2；兩類召回平均 |
| Precision | TP/(TP+FP) |
| Recall / TPR | TP/(TP+FN) |
| Specificity / TNR | TN/(TN+FP) |
| F1 Up | 2×Precision×Recall/(Precision+Recall) |
| Macro F1 | 兩類 F1 等權平均 |
| ROC-AUC | 連續分數區分正負類的排序能力；常數分數在兩類存在時為 0.5 |

分母為 0 的 Precision/F1 等依 sklearn zero_division=0 處理；切分缺一類則不執行。期中已使用 Balanced Accuracy，本版統一納入各分類模型。

| 迴歸指標 | 公式 |
|---|---|
| MAE | mean(abs(y−ŷ)) |
| MSE | mean((y−ŷ)²) |
| RMSE | sqrt(MSE) |
| R² | 1−Σ(y−ŷ)²/Σ(y−ȳ)²；測試集可能為負 |
| ReturnMAE | mean(abs(r−r̂)) |

價格 MAE 與 MSE 不直接跨不同價格尺度股票混合比較。分類與迴歸指標應各自解讀。

## 7. 實驗輸出
根目錄：`all_classification_metrics.csv`、`all_regression_metrics.csv`、`all_regression_direction_metrics.csv`、`classification_mean_by_stock.csv`（股票等權平均及股票數）、`all_future_classification.csv`、`all_future_regression.csv`、`comparison_H1.png`、`comparison_H5.png`、`environment.json`、`errors.json`、`status.json`、`market_raw.csv`。每股資料夾另有 `v1_classification_metrics.csv`、`legacy_development_cv.csv`；保留原始行情、全部特徵與標籤、切分明細；每個 H/F 子資料夾保留參數驗證、規則、前十型樣、離散分界、逐筆預測及解釋、模型特徵重要性、混淆矩陣、比較圖及未來預測；迴歸子資料夾另有價格預測圖、逐筆價格和指標。

完整正式實驗須 `complete=true`、`demo=false`、`fast=false`、126 筆分類、18 筆迴歸、errors 為空。最新預測理論上 90 筆分類和 18 筆迴歸，特徵缺漏時可能較少；另看實際筆數。若任何股票失敗，不可把剩餘平均當三股平均。

## 8. 期末簡報與 NotebookLM
1. 期中研究發現、研究問題；2. 股票與資料時間；3. 8/14/19 特徵；4. 迴歸與分類區別；5. EP 離散化與支持度；6. CAEP 權重與解釋；7. 時間切分與防洩漏；8. 評估公式及名詞；9. 股價預測結果；10. 1/5 日及三特徵組比較；11. 重要型樣、正確/錯誤案例；12. 未來預測與研究限制。結果圖表與數字必須使用正式輸出，不先填假數據。適合將本 README 與正式 CSV、圖表交給 NotebookLM；公式放圖旁、英文名詞放頁腳。若 CAEP 未超越基準，也要如實報告。

## 9. 資料來源與限制
- 期中簡報與講稿（第六組）；原網站 app.py：https://github.com/kevinLin-snake/stock-prediction-project/blob/main/app.py
- Dong, G., Zhang, X., Wong, L., & Li, J. (1999). CAEP: Classification by Aggregating Emerging Patterns. https://corescholar.libraries.wright.edu/knoesis/374/
- https://scikit-learn.org/stable/modules/model_evaluation.html
- https://xgboost.readthedocs.io/ ; https://github.com/ranaroussi/yfinance
- 本版未部署 Streamlit、保留期中主要模型與參數但未逐行復刻原 V1–V6 的每個切分及處理步驟、未做交易成本/回測，也未證明型樣可跨市場或未來時期泛化。非交易策略。正式結果以使用者下載之 Yahoo Finance 原始資料 ZIP 於 Python 執行。Colab 版結構及程式語法已驗證，尚未在 Colab 服務內重新執行。


## 10. 已完成正式資料實驗
使用上傳的 Yahoo Finance 快照在 Python 正式模式執行三股全部組合，126 筆分類、18 筆迴歸、18 筆迴歸方向、6 筆 V1 分類、240 筆開發 CV；逐筆核對 Accuracy、Balanced Accuracy、MAE 一致，無執行錯誤。完整結果在獨立 `v741_results.zip`，摘要 `研究結果與分析.md`。CAEP 未穩定超越基準；五日 14 特徵平均 BA 50.18%，含零規則回退案例。原始行情留作私人重現資料，未確認 Yahoo 再散布條款前不建議上傳公開儲存庫。


## Streamlit 研究展示網站

入口 `app.py`，以 `requirements.txt` 安裝網站依賴，預設讀取 `research_summary.zip`（本次 Colab 正式實驗摘要），不重訓或下載最新行情。完整歷史行情與逐筆預測須在網站側邊欄上傳完整 Colab 結果 ZIP。詳細部署步驟見 [網站部署說明](網站部署說明.md)。網站尚待實際部署及驗收。正式報告統一以 2026-12-09 09:39 Colab 結果為準。


## V8.2｜跨市場累積隔夜資訊與穩定型樣共識模型

延續 V7.5 的新興型樣挖掘（Emerging Pattern Mining）與 Stable CAEP，V8.2 新增美股市場資訊、累積隔夜對數報酬率以及五票共識機制。研究標的為台積電、鴻海、聯發科；預測時間為下一交易日 08:45，目標為該日收盤是否高於前一交易日收盤（平盤歸為非上漲）。

### 歷史實驗結果（第 2–4 折，五票共識）

| 股票 | Accuracy | Balanced Accuracy | Coverage |
|---|---:|---:|---:|
| 台積電 | 74.48% | 74.48% | 70.19% |
| 鴻海 | 69.69% | 69.03% | 46.99% |
| 聯發科 | 69.29% | 69.43% | 54.04% |
| 三股合併 | 71.53% | 71.53% | 57.07% |

三股合併共 2,043 筆候選樣本，實際預測 1,166 筆，其中 834 筆正確；其餘 877 筆拒絕預測。原 V7.5 RF 基準為 Accuracy 51.09%、Balanced Accuracy 50.28%、Coverage 100%。新舊版本預測時間、樣本及覆蓋率不同，不能將 20.44 個百分點的帳面差異解讀為同條件下的模型改善。

- [V8.2 研究說明](v82/V82_RESEARCH.md)
- [V8.2 Colab Notebook](v82/V82_overnight_research_Colab.ipynb)
- [V8.2 Python 主程式](v82/v82_research.py)

以上為組員提供的歷史實驗紀錄，尚未以本次提供的檔案重新訓練；完整重現需另取得 `V81_input_snapshot.zip`。歷史回溯成績不代表即時預測或交易獲利。
