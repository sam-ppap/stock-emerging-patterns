"""V8.2 historical results dashboard; no retraining or live prediction."""
import pandas as pd
import streamlit as st


def render_v82():
    st.title("V8.2｜跨市場隔夜資訊與型樣共識")
    st.info("歷史回溯實驗（組員提供）；未重新訓練，非即時股價或交易訊號。")
    results = pd.DataFrame([
        ("台積電 2330",74.48,74.48,70.19), ("鴻海 2317",69.69,69.03,46.99),
        ("聯發科 2454",69.29,69.43,54.04), ("三股合併",71.53,71.53,57.07)],
        columns=["股票","Accuracy","Balanced Accuracy","Coverage"]).set_index("股票")
    t1,t2,t3 = st.tabs(["歷史實驗成果","型樣挖掘與共識示範","研究方法與限制"])
    with t1:
        st.subheader("第 2–4 折｜五票完全一致")
        chosen = st.selectbox("選擇股票",["三股合併","台積電 2330","鴻海 2317","聯發科 2454"],key="v82_stock")
        cols = st.columns(3)
        for col, metric in zip(cols, results.columns):
            col.metric(metric, f"{results.loc[chosen,metric]:.2f}%")
        st.dataframe(results.style.format("{:.2f}%"))
        st.bar_chart(results)
        st.caption("三股合併：2,043 筆候選樣本，1,166 筆預測，834 筆正確，877 筆拒絕預測。")
        st.subheader("準確率與覆蓋率的取捨")
        compare = pd.DataFrame([( "V7.5 RF（舊基準）",51.09,100.0),("V8.2 四票（後三折）",66.69,80.08),("V8.2 五票（後三折）",71.53,57.07)],columns=["策略","Accuracy","Coverage"]).set_index("策略")
        st.bar_chart(compare)
        st.warning("V7.5 與 V8.2 的資訊時點、樣本與覆蓋率不同，不是公平的同條件效能比較。")
        st.caption("完整四折：三股合併 Accuracy 72.76%、Coverage 54.93%；台積電 Accuracy 75.57%、Coverage 67.99%。")
    with t2:
        st.subheader("Emerging Pattern Mining / Stable CAEP")
        st.markdown("透過類別支持度、成長率與跨時間穩定性篩選型樣，再聚合型樣分數進行分類。")
        st.latex(r"Support(P,C)=Count(P,C)/Count(C)")
        st.latex(r"GR(P)=Support(P,C_1)/Support(P,C_0)")
        st.subheader("五票共識互動示範（手動模擬，非模型推論）")
        threshold=st.radio("共識門檻",[5,4],horizontal=True,key="v82_threshold")
        names=["OvernightOnly LR","BaseOvernight LR","BaseOvernight HGB","Stable CAEP","ADR Sign"]
        votes=[st.radio(name,["上漲","非上漲"],index=int(i==4),horizontal=True,key=f"v82_vote_{i}") for i,name in enumerate(names)]
        up=votes.count("上漲");down=5-up
        if up>=threshold: st.success(f"模擬輸出：上漲（{up} 票）")
        elif down>=threshold: st.info(f"模擬輸出：非上漲（{down} 票）")
        else: st.warning(f"模擬輸出：拒絕預測（上漲 {up} 票／非上漲 {down} 票）")
    with t3:
        st.markdown("""- 預測時間：下一交易日 08:45，目標為該日收盤相對前一交易日收盤是否上漲（平盤歸非上漲）。
- 核心特徵：39 項；另有同儕、籌碼對照實驗。
- 美國市場：NASDAQ、SOX、SPY、TSM、VIX；使用累積隔夜對數報酬率及新增交易日數。
- 四折時間序列驗證；五票不一致則拒絕預測（-1）。
- 尚缺固定歷史行情快照及完整逐筆結果，未重新訓練，也未進行全新獨立驗證。""")
        st.latex(r"Accuracy=\frac{TP+TN}{TP+TN+FP+FN}")
        st.latex(r"BA=\frac{1}{2}(\frac{TP}{TP+FN}+\frac{TN}{TN+FP})")
        st.latex(r"Coverage=N_{predicted}/N_{total}")
        st.caption("Accuracy 與 BA 只在實際預測的樣本上計算。")
