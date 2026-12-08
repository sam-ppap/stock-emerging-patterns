# 基於新興型樣挖掘（Emerging Patterns）與 CAEP 分類模型之台股隔日漲跌趨勢預測與效能分析

**V7｜股票趨勢預測與應用：大數據分析期末研究**

## 使用方式
- Colab：到 https://colab.research.google.com/ ，上傳 `stock_v7_caep_colab.ipynb`，全部執行。CPU 即可。最後下載 `v7_results.zip`。
- 本機：在 VS Code 終端機執行 `python -m pip install yfinance pandas numpy scikit-learn matplotlib`，再執行 `python stock_v7_caep.py`。
- 自我測試：`python stock_v7_caep.py --demo`。DEMO 是人工生成資料，不能當成期末股票結果。
- 期中 V1–V6 和 Streamlit app.py 先保留。此版為獨立研究；如要網站展示 CAEP，之後另加頁面與模型共用模組即可，沒有自動修改既有 GitHub 或 Colab。

## 實驗設定與決策
三股（2330.TW、2317.TW、2454.TW）分開訓練。固定 2020-01-01 到 2026-12-08，使用調整後 OHLC、成交量與原八個特徵的本版定義；平盤列為非漲。時間切分約 70/15/15，剔除跨界標籤。特徵離散化只在訓練期擬合。用驗證期 Balanced Accuracy 選取最小支持度（2/5/10%）、成長率（1.2/1.5/2）、型樣長度上限（1/2/3），最後重訓並測試。RF 固定參數，非完全調優基準。CAEP 使用原始加權與中位數正規化；限制長度與直接枚舉屬教學實作，另明確處理零中位數和同分回退。歷史測試可能與期中研究重疊，不能當成真正全新外部資料。

## 公式與術語
- Support_c(P) = 類別 c 含型樣 P 的筆數 / 類別 c 總筆數。
- Growth Rate = Support_c / Support_other；分母為 0、分子正數時為無窮大（JEP）。
- CAEP Weight = GR/(GR+1) × Support_c；等價於 Support_c²/(Support_c+Support_other)。
- CAEP Score = 命中型樣的權重總和 / 同類訓練樣本原始分數中位數（零值處理見程式）。較大分數分類勝出，非機率。
- Accuracy = (TP+TN)/(TP+TN+FP+FN)。
- Balanced Accuracy = (TP/(TP+FN)+TN/(TN+FP))/2。
- Precision = TP/(TP+FP)；Recall = TP/(TP+FN)；Specificity = TN/(TN+FP)。
- F1 = 2×Precision×Recall/(Precision+Recall)；Macro F1 = 兩類 F1 平均。
- ROC-AUC：連續分數區分正負類的排序能力；Coverage：至少命中一條型樣的比例；Fallback：分數相同時使用訓練多數類別。
- 以「上漲」為正類：TP 正確預測漲、TN 正確預測非漲、FP 把非漲誤判成漲、FN 把漲誤判成非漲。

## 建議簡報內容（尚未填入真實數字）
1. 封面與研究問題：期中六版的限制，為何改採型樣挖掘。
2. 資料來源與三股票、八指標、預測時點、清理流程。
3. 離散化例子：訓練分位數，如何形成項目集合。
4. Emerging Patterns：支持度、成長率、JEP 與簡單例子。
5. CAEP：權重、總分、中位數正規化、同分回退。
6. 實驗設計：時間切分、驗證調參、RF 與多數類別比較。
7. 評估公式：Accuracy、Balanced Accuracy、F1、混淆矩陣；專有名詞可放頁腳。
8. 實驗結果：三股各模型成績、混淆矩陣、規則覆蓋率及重要型樣（等實跑後填入）。
9. 個案解釋：選一筆測試資料的兩類分數及命中型樣，對照真實標籤；建議也呈現錯誤案例。
10. 結論與限制：有無超越基準、型樣是否跨時間穩定、未做交易回測、後續方向。

## 輸出檔
`all_metrics.csv` 三股模型總表；每股資料夾含 `raw_ohlcv.csv`、`metrics.csv`、`validation_grid.csv`、`splits.csv`、`discretization.csv`、`patterns.csv`、`top_patterns.csv`、`predictions.csv`、`metadata.json`、`model_comparison.png`、`confusion_matrix.png`；根目錄有 `environment.json` 與 `errors.json`。NotebookLM 可使用本 Markdown 及正式實驗輸出製作簡報；不能將示例或 DEMO 當正式數據。

## 參考資料
- Dong, G., Zhang, X., Wong, L., & Li, J. (1999). CAEP: Classification by Aggregating Emerging Patterns. Discovery Science, 30–42. https://corescholar.libraries.wright.edu/knoesis/374/
- scikit-learn: https://scikit-learn.org/stable/modules/model_evaluation.html
- yfinance: https://github.com/ranaroussi/yfinance

## 驗證狀態
Python 語法及合成資料全流程已測試；Colab notebook 結構與程式區塊語法已檢查。尚未在真實 Yahoo Finance 資料或使用者 Colab 環境執行，沒有正式準確率。舊版原始程式未逐行核對，特徵公式可能不同，不能拿舊報告準確率直接當對照組。
