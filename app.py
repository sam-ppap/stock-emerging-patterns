from pathlib import Path
from io import BytesIO
import zipfile
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from v82_dashboard import render_v82

ROOT = Path(__file__).resolve().parent
STOCKS = {'2330.TW':'台積電','2317.TW':'鴻海','2454.TW':'聯發科'}
MODELS = ['Majority','Persistence','RF','XGBoost','LogisticRegression','HistGradientBoosting','CAEP']
LABEL = {'Majority':'多數類別基準','Persistence':'方向延續基準','RF':'Random Forest','XGBoost':'XGBoost','LogisticRegression':'Logistic Regression','HistGradientBoosting':'HistGradientBoosting','CAEP':'CAEP','PricePersistence':'當日股價基準','V1_DirectPrice_RF':'V1 直接股價迴歸','V2_Return_RF':'V2 報酬率迴歸'}
METRICS = ['Accuracy','BalancedAccuracy','Precision','RecallUp','RecallNonUp','F1Up','MacroF1','ROC_AUC']
NAMES = {'Accuracy':'準確率','BalancedAccuracy':'平衡準確率','Precision':'精確率','RecallUp':'上漲召回率','RecallNonUp':'非漲召回率','F1Up':'上漲 F1','MacroF1':'宏平均 F1','ROC_AUC':'ROC-AUC','Coverage':'型樣覆蓋率','FallbackTieRate':'回退／平手比例'}
FEATURES = {
'RSI14':('14 日相對強弱指標',r'100-100/(1+\overline G_{14}/(\overline L_{14}+10^{-10}))'), 'Return1':('一日報酬率',r'C_t/C_{t-1}-1'), 'Return5':('五日報酬率',r'C_t/C_{t-5}-1'), 'VolumeRatio':('成交量比例',r'V_t/MA_5(V)'), 'Close_MA5':('股價相對五日均線',r'C_t/MA_5-1'), 'Close_MA20':('股價相對二十日均線',r'C_t/MA_{20}-1'), 'MA5_MA20':('均線相對差異',r'MA_5/MA_{20}-1'), 'DailyRange':('日內振幅',r'(H_t-L_t)/C_t'), 'Return3':('三日報酬率',r'C_t/C_{t-3}-1'), 'Return10':('十日報酬率',r'C_t/C_{t-10}-1'), 'Volatility5':('五日波動率',r'std(r_{1,t-4:t})'), 'Volatility20':('二十日波動率',r'std(r_{1,t-19:t})'), 'MA20Slope5':('二十日均線五日變化率',r'MA_{20,t}/MA_{20,t-5}-1'), 'RSIChange3':('RSI 三日變化',r'RSI_t-RSI_{t-3}'), 'TWII_Return1':('大盤一日報酬率',r'I_t/I_{t-1}-1'), 'TWII_Return5':('大盤五日報酬率',r'I_t/I_{t-5}-1'), 'TWII_MA20_Diff':('大盤相對二十日均線',r'I_t/MA_{20}(I)-1'), 'TWII_Volatility10':('大盤十日波動率',r'std(r^I_{1,t-9:t})'), 'RelativeReturn1':('個股相對大盤報酬率',r'r_{1,t}-r^I_{1,t}')}

class Archive:
    def __init__(self, source):
        self.zip = zipfile.ZipFile(source)
        items = self.zip.infolist()
        if len(items)>1500 or sum(i.file_size for i in items)>100*1024*1024: raise ValueError('ZIP 超出檔案數量或解壓大小限制')
        # 只在記憶體讀取白名單檔名，不寫出上傳檔案。
        self.names = set(self.zip.namelist())
    def csv(self, name):
        if name not in self.names: return None
        try: return pd.read_csv(self.zip.open(name))
        except pd.errors.EmptyDataError: return pd.DataFrame()
    def js(self, name):
        return json.loads(self.zip.read(name)) if name in self.names else {}
    def has(self, name): return name in self.names

def subset(d,t,h,n=None):
    m = (d.Ticker==t)&(d.Horizon==h)
    if n is not None: m &= d.Features==n
    return d.loc[m].copy()

def show_pct(df, cols=METRICS):
    d=df.copy()
    for c in cols:
        if c in d: d[c]=d[c].map(lambda v: '—' if pd.isna(v) else f'{v*100:.2f}%')
    if 'Model' in d: d['Model']=d.Model.map(lambda v: LABEL.get(v,v))
    st.dataframe(d, hide_index=True, use_container_width=True)

def download_csv(d, name):
    st.download_button('下載目前表格 CSV', d.to_csv(index=False).encode('utf-8-sig'), file_name=name, mime='text/csv')

def figure(fig):
    fig.update_layout(margin=dict(l=12,r=12,t=35,b=12),legend_title_text='')
    st.plotly_chart(fig,use_container_width=True)

def direction(v): return '上漲' if int(v)==1 else '非漲（含平盤）'

def fmt(v): return '—' if pd.isna(v) else f'{v:.4f}'

def no_detail(): st.info('請在左側上傳你的完整 Colab 結果 ZIP，以開啟歷史行情、逐日預測與詳細解釋。公開版不內含原始日線。')

st.set_page_config(page_title='台股預測與型樣挖掘｜V8.2',page_icon='📊',layout='wide')
st.sidebar.header('V8.2 研究控制台')
st.sidebar.caption('期末完整整合版｜保留 V7.4.1、V7.5 所有研究功能')
PAGES = ['研究總覽','股票技術分析','股價迴歸預測','漲跌分類預測','新興型樣挖掘','CAEP 解釋器','模型效能比較','V7.5 穩定型樣與混合模型','V8.2 跨市場與五票共識','研究原理與公式']
page = st.sidebar.radio('功能頁面', PAGES, key='research_page')
# V8.2 使用已部署的展示模組，與舊版資料 ZIP、預測天數及特徵選擇獨立。
if page == 'V8.2 跨市場與五票共識':
    st.sidebar.caption('V8.2 不需上傳 ZIP；使用頁面內的股票及共識門檻選項。')
    render_v82()
    st.divider()
    st.caption('V8.2｜歷史研究成果與互動示範，非即時模型推論。')
    st.stop()

st.title('台股趨勢預測與新興型樣挖掘')
st.caption('大數據分析期末專題 · V8.2｜完整整合研究展示版 · Yahoo Finance / CAEP / Machine Learning')
st.sidebar.caption('以下選項適用於 V7.4.1／V7.5；V8.2 請選上方專屬頁面。')
upload = st.sidebar.file_uploader('V7.4.1 完整 Colab 結果 ZIP（選填）', type=['zip'], help='只在目前工作階段讀取，不寫入 GitHub。請勿上傳敏感資料。')
try:
    a=Archive(BytesIO(upload.getvalue()) if upload else ROOT/'research_summary.zip')
    status=a.js('status.json'); env=a.js('environment.json')
    cls=a.csv('all_classification_metrics.csv'); reg=a.csv('all_regression_metrics.csv'); avg=a.csv('classification_mean_by_stock.csv')
    if cls is None or reg is None or avg is None or not status.get('complete') or status.get('demo') or status.get('fast'): raise ValueError('非完整正式研究結果 ZIP')
    if len(cls)!=126 or len(reg)!=18: raise ValueError('正式結果筆數不符合 V7.4.1')
except Exception as e:
    st.error(f'無法讀取資料：{e}'); st.stop()
full=bool(upload)
fc=a.csv('all_future_classification.csv'); fr=a.csv('all_future_regression.csv')
asof=str(fc.AsOf.max()) if fc is not None else '2026-12-07'
st.info(f'V7.4.1 資料模式：{"上傳完整實驗" if full else "內建研究統計"}｜預測基準日 {asof}｜歷史研究快照，非即時行情或投資建議。')
t=st.sidebar.selectbox('股票',list(STOCKS),format_func=lambda v:f'{STOCKS[v]} ({v})')
h=st.sidebar.radio('預測天數',[1,5],format_func=lambda x:f'{x} 個交易日後',horizontal=True)
n=st.sidebar.radio('特徵數量',[8,14,19],horizontal=True)
base=f'{t}/H{h}_F{n}/'; rb=f'{t}/H{h}_regression/'
cc=subset(cls,t,h,n); rr=subset(reg,t,h); ca=cc.loc[cc.Model=='CAEP'].iloc[0]
st.sidebar.caption('上漲＝目標日收盤高於當日；非漲含平盤。')

if page=='研究總覽':
    st.subheader('V8.2｜最新歷史研究成果')
    st.caption('第 2–4 折，三股合併，五票完全一致；組員提供之歷史結果，尚未重新訓練。')
    k=st.columns(4)
    for c,l,v in zip(k,['Accuracy','Balanced Accuracy','Coverage','核心特徵'],['71.53%','71.53%','57.07%','39 項']): c.metric(l,v)
    latest=pd.DataFrame([('台積電',74.48,74.48,70.19),('鴻海',69.69,69.03,46.99),('聯發科',69.29,69.43,54.04)],columns=['股票','Accuracy','Balanced Accuracy','Coverage'])
    fig82=px.bar(latest,x='股票',y=['Accuracy','Balanced Accuracy','Coverage'],barmode='group',title='各股票歷史實驗表現（%）',labels={'value':'百分比 (%)','variable':'指標'})
    fig82.update_yaxes(range=[0,100]); figure(fig82)
    st.caption('2,043 筆候選樣本中，1,166 筆有預測、834 筆正確、332 筆錯誤、877 筆拒絕預測。Accuracy 與 BA 僅在有預測的樣本計算。')
    st.info('V8.2 使用下一交易日開盤前 08:45 的資訊，加入美股與累積隔夜報酬，透過 Stable CAEP、LR、HGB 與 ADR 訊號進行共識預測。請從左側「V8.2 跨市場與五票共識」查看詳細成果與互動示範。')
    st.warning('V7.5 RF 與 V8.2 的資訊時點、樣本及覆蓋率不同，不能把 51.09% 與 71.53% 視為同條件模型改善。')
    st.divider()
    st.subheader('V7.4.1｜歷史分類及迴歸實驗規模')
    k=st.columns(4)
    for c,l,v in zip(k,['研究股票','分類評估','迴歸評估','預測期間'],[len(STOCKS),len(cls),len(reg),'1 / 5 日']): c.metric(l,v)
    st.subheader('研究歷程與核心問題')
    st.info('選擇左側股票、預測天數與特徵數可查看舊版研究。V7.5 穩定型樣與 V8.2 共識成果均不需上傳 ZIP；V7.4.1 詳細行情及逐筆預測仍需完整 Colab 結果 ZIP。')
    st.markdown('V1 直接股價 → V2 報酬率迴歸 → V3 14 特徵 → V4 19 特徵 → V5 預測時間 → V6 模型比較 → V7 CAEP 新興型樣挖掘 → V7.5 Stable CAEP 與混合模型 → V8.2 跨市場隔夜資訊與五票共識。')
    with st.expander('各研究階段與預測目標'):
        st.table(pd.DataFrame([('V1–V6','股價與報酬率迴歸、分類及技術指標'),('V7.1–V7.4.1','8／14／19 特徵、新興型樣、留出測試與模型比較'),('V7.5','穩定型樣、混合模型與四輪滾動驗證'),('V8.2','開盤前資訊、39 項核心特徵、四票／五票選擇性預測')],columns=['版本','研究內容']))
    st.write('研究目標：檢驗歷史行情是否存在可解釋、具有辨識力的型樣，而非宣稱 AI 一定能預測市場。')
    g=avg[avg.Horizon==h].copy(); g['BA (%)']=g.BalancedAccuracy*100; g['特徵']=g.Features.astype(str); g['模型']=g.Model.map(LABEL)
    fig=px.bar(g,x='模型',y='BA (%)',color='特徵',barmode='group',title='V7.4.1｜三股等權平均平衡準確率'); fig.add_hline(y=50,line_dash='dash'); figure(fig)
    st.subheader('V7.4.1｜CAEP 研究發現')
    ca_all=cls[cls.Model=='CAEP']; zero=int((ca_all.Rules==0).sum()); st.write(f'{len(ca_all)} 組 CAEP 實驗中，{zero} 組最終模型沒有型樣。多數類別基準為 50% 平衡準確率（測試集兩類均存在）；不能只看一般準確率。')
    st.caption('此區 V7.4.1 模型使用同一批 Colab 結果；測試結果排名不代表未來最優模型。')
    st.json({k:env.get(k) for k in ['python','pandas','numpy','sklearn','xgboost','auto_adjust','start','end_exclusive']},expanded=False)
elif page=='股票技術分析':
    st.subheader(f'{STOCKS[t]}｜歷史行情')
    d=a.csv(f'{t}/features_and_labels.csv')
    if d is None: no_detail()
    else:
        d=d.dropna(subset=['Close']); d['Date']=pd.to_datetime(d.Date)
        days=st.slider('顯示最近交易日數',30,len(d),min(250,len(d))); d=d.tail(days)
        fig=make_subplots(rows=3,cols=1,shared_xaxes=True,row_heights=[.6,.2,.2],vertical_spacing=.05)
        fig.add_trace(go.Candlestick(x=d.Date,open=d.Open,high=d.High,low=d.Low,close=d.Close,name='K 線'),row=1,col=1)
        for f in ['MA5','MA20']: fig.add_trace(go.Scatter(x=d.Date,y=d[f],name=f),row=1,col=1)
        fig.add_trace(go.Bar(x=d.Date,y=d.Volume,name='成交量'),row=2,col=1)
        fig.add_trace(go.Scatter(x=d.Date,y=d.RSI14,name='RSI14'),row=3,col=1); fig.add_hline(y=30,row=3,col=1,line_dash='dot'); fig.add_hline(y=70,row=3,col=1,line_dash='dot'); fig.update_layout(height=650,xaxis_rangeslider_visible=False); figure(fig)
        st.write('最新有效資料日的特徵'); fs=env['features'][str(n)]; st.dataframe(d[['Date']+fs].tail(1).set_index('Date').T, use_container_width=True)
        st.caption('原始 OHLC 未自動還原，除權息或拆股可能造成跳空。')
elif page=='股價迴歸預測':
    st.subheader(f'{STOCKS[t]}｜{h} 日股價迴歸')
    st.caption('迴歸固定使用 V1 九項／V2 八項特徵，不受左側特徵切換影響。')
    show_pct(rr,[]); fig=px.bar(rr.assign(模型=rr.Model.map(LABEL)),x='模型',y='MAE',title='平均絕對誤差（元）'); figure(fig)
    st.latex(r'MAE=\frac1n\sum |y_i-\hat y_i|'); st.latex(r'\hat C_{t+h}=C_t(1+\hat r_{t,h})')
    if fr is not None:
        f=subset(fr,t,h); st.write('基準日的模型預測（不是即時報價）'); show_pct(f,['PredictedReturn'])
    d=a.csv(rb+'price_predictions.csv')
    if d is not None:
        cols=[f'Close{h}','PricePersistence','V1_DirectPrice_RF','V2_Return_RF']; fig=px.line(d,x=f'Date{h}',y=cols,title='留出測試集：真實收盤與模型預測'); figure(fig)
    else: no_detail()
elif page=='漲跌分類預測':
    st.subheader(f'{STOCKS[t]}｜{n} 特徵・{h} 日分類')
    m=st.selectbox('分類模型',MODELS,format_func=lambda v:LABEL[v]); r=cc[cc.Model==m].iloc[0]
    k=st.columns(3)
    for c,f in zip(k,['Accuracy','BalancedAccuracy','F1Up']): c.metric(NAMES[f],f'{r[f]*100:.2f}%')
    st.caption(f'留出測試集 N={int(r.N)}，並非基準日未來預測的成功機率。')
    if fc is not None:
        f=subset(fc,t,h,n); f=f[f.Model==m]
        if not f.empty:
            x=f.iloc[0]; st.write(f'基準日 {x.AsOf} 的預測：**{direction(x.Prediction)}**'); st.write('模型分數：',fmt(x.Score)); st.caption('CAEP 分數為正規化類別分數之差，不是機率。其他模型分數也不能一律解釋為已校準機率。')
        else: st.caption('基準模型未輸出獨立最新預測。')
    else: no_detail()
    d=a.csv(base+'predictions.csv')
    if d is not None:
        st.write('逐筆留出測試結果'); p=d[['FeatureDate',f'Date{h}',f'Up{h}',m]].copy(); p['Correct']=p[f'Up{h}']==p[m]; st.dataframe(p,hide_index=True,use_container_width=True); download_csv(p,'classification_predictions.csv')
    show_pct(cc[['Model']+METRICS+['N']])
elif page=='新興型樣挖掘':
    st.subheader(f'{STOCKS[t]}｜{n} 特徵・{h} 日型樣')
    k=st.columns(3); k[0].metric('型樣數',int(ca.Rules)); k[1].metric('測試覆蓋率',f'{ca.Coverage*100:.2f}%'); k[2].metric('平手／回退比例',f'{ca.FallbackTieRate*100:.2f}%')
    k=st.columns(2); k[0].metric('最終測試 Accuracy',f'{ca.Accuracy*100:.2f}%'); k[1].metric('最終測試 Balanced Accuracy',f'{ca.BalancedAccuracy*100:.2f}%')
    p=a.csv(base+'patterns.csv'); sel=a.js(base+'selected_params.json'); st.write('驗證集選出的 CAEP 參數：',sel.get('CAEP',[])); st.caption('順序：最小支持度、最小成長率、最大型樣長度；以下是最終測試模型規則。')
    if p is None or p.empty: st.warning('沒有符合門檻的型樣。模型回退至訓練資料多數類別，不能虛構解釋。')
    else:
        cl=st.radio('型樣目標類別',[1,0],format_func=direction,horizontal=True); p=p[p.Class==cl].sort_values('Weight',ascending=False)
        top=p.head(15).copy(); top['目標支持度']=top.SupportTarget*100; top['另一類支持度']=top.SupportOther*100
        if len(top): figure(px.bar(top,x=['目標支持度','另一類支持度'],y='Pattern',orientation='h',barmode='group',title='重要型樣的支持度 (%)'))
        show_pct(p,['SupportTarget','SupportOther']); download_csv(p,'patterns.csv')
    cuts=a.csv(base+'discretization.csv'); st.write('測試模型的離散化切點（bin0 低、bin1 中、bin2 高，依實際切點數而定）'); st.dataframe(cuts,hide_index=True,use_container_width=True)
    st.latex(r'GR(P)=supp_C(P)/supp_{\bar C}(P)'); st.latex(r'w_C(P)=supp_C(P)\frac{GR(P)}{1+GR(P)}')
    v=a.csv(base+'validation_caep.csv'); st.write('參數搜尋紀錄（驗證集，非最終測試集）'); show_pct(v,['Accuracy','BalancedAccuracy','Coverage'])
elif page=='CAEP 解釋器':
    st.subheader('CAEP 分類依據｜歷史測試 vs 基準日預測')
    mode=st.radio('解釋對象',['基準日預測','留出測試集個案'],horizontal=True)
    if mode=='基準日預測':
        f=subset(fc,t,h,n) if fc is not None else pd.DataFrame(); f=f[f.Model=='CAEP'] if not f.empty else f
        if f.empty: no_detail()
        else:
            r=f.iloc[0]; st.write(f'基準日 {r.AsOf}：**{direction(r.Prediction)}**'); st.metric('上漲減非漲正規化分數',fmt(r.Score))
            for col,title in [('TopUpPatterns','上漲命中型樣（最多三條）'),('TopNonUpPatterns','非漲命中型樣（最多三條）')]:
                st.write(title); val=r.get(col); st.write(val.replace(' | ','\n\n') if isinstance(val,str) and val else '無列出型樣')
            st.caption('基準日預測使用全歷史重新訓練的模型，切點與留出測試模型可能不同。只提供儲存的前三條型樣；無法據此重建全部累積分數。')
            st.dataframe(a.csv(base+'forecast_discretization.csv'),hide_index=True,use_container_width=True)
    else:
        d=a.csv(base+'predictions.csv')
        if d is None: no_detail()
        else:
            dt=st.selectbox('特徵日期（收盤後）',d.FeatureDate.tolist()); r=d[d.FeatureDate==dt].iloc[0]
            k=st.columns(3); k[0].metric('模型預測',direction(r.CAEP)); k[1].metric('實際結果',direction(r[f'Up{h}'])); k[2].metric('分數差',fmt(r.CAEP_score))
            st.write(f'目標日期：{r[f"Date{h}"]}'); figure(px.bar(x=['非漲','上漲'],y=[r.ScoreNonUp,r.ScoreUp],labels={'x':'類別','y':'正規化分數'}))
            st.write(f'命中數：上漲 {int(r.HitsUp)} 條、非漲 {int(r.HitsNonUp)} 條。');
            if bool(r.FallbackTie): st.warning('此筆回退至多數類別（沒有有效分數差或平手）。')
            for col,title in [('TopUpPatterns','上漲主要型樣'),('TopNonUpPatterns','非漲主要型樣')]:
                st.write(title); val=r.get(col); st.write(val.replace(' | ','\n\n') if isinstance(val,str) and val else '無列出型樣')
            st.caption('括號內為個別型樣權重；正規化類別分數不是機率。')
    st.latex(r'S_C(x)=\sum_{P\subseteq x}w_C(P),\quad S_C^*(x)=S_C(x)/Base_C')
    st.caption('本版為限制型樣長度 1–3 的 CAEP 實作；類別基準分數由訓練資料計算。')
elif page=='模型效能比較':
    st.subheader('留出測試集模型比較')
    scope=st.radio('比較範圍',['選定股票','三股平均'],horizontal=True); metric=st.selectbox('評估指標',['Accuracy','BalancedAccuracy','MacroF1','ROC_AUC'],index=1,format_func=lambda v:NAMES[v]); d=(cls[(cls.Ticker==t)&(cls.Horizon==h)] if scope=='選定股票' else avg[avg.Horizon==h]).copy(); d['百分比']=d[metric]*100; d['特徵']=d.Features.astype(str); d['模型']=d.Model.map(LABEL); fig=px.bar(d,x='模型',y='百分比',color='特徵',barmode='group');
    if metric in ['BalancedAccuracy','ROC_AUC']: fig.add_hline(y=50,line_dash='dash')
    figure(fig); show_pct(d.drop(columns=['百分比','特徵','模型'])); download_csv(d.drop(columns=['百分比','特徵','模型']),'model_metrics.csv')
    st.subheader('混淆矩陣（選定股票與特徵）'); m=st.selectbox('模型',MODELS,format_func=lambda v:LABEL[v]); r=cc[cc.Model==m].iloc[0]; z=[[int(r.TN),int(r.FP)],[int(r.FN),int(r.TP)]]; fig=px.imshow(z,text_auto=True,x=['非漲','上漲'],y=['非漲','上漲'],labels={'x':'預測','y':'實際','color':'筆數'},color_continuous_scale='Blues'); figure(fig)
    st.latex(r'Balanced\ Accuracy=\frac12(\frac{TP}{TP+FN}+\frac{TN}{TN+FP})'); st.caption('非漲包括平盤。不要將 50% 當作所有 Accuracy 指標的基準。')
    cv=a.csv(f'{t}/legacy_development_cv.csv'); st.subheader('四折時間序列驗證（獨立於留出測試）')
    if cv is not None: show_pct(cv[cv.Horizon==h]);
elif page=='V7.5 穩定型樣與混合模型':
    st.subheader('V7.5｜新興型樣穩定性與混合式分類')
    st.caption('固定歷史資料的探索性滾動驗證：與 V7.4.1 的留出測試結果分開，不是即時預測。')
    st.info('這一頁不需要上傳 ZIP。選左側股票、預測天數、特徵數，就能查看四輪滾動驗證結果。')
    try:
        v=Archive(ROOT/'v75_summary.zip'); vs=v.csv('v75_summary.csv'); vf=v.csv('v75_fold_metrics.csv'); vr=v.csv('v75_stable_rules.csv'); vg=v.csv('v75_validation_grid.csv')
        if not v.js('v75_status.json').get('complete') or len(vs)!=108 or len(vf)!=432: raise ValueError('V7.5 結果不完整')
    except Exception as e:
        st.error(f'無法開啟 V7.5 摘要：{e}'); st.stop()
    st.markdown('**原始 CAEP**：所有符合門檻的型樣。 **Stable CAEP**：保留跨期間方向穩定的型樣。 **Hybrid**：有充分穩定型樣才用 CAEP，否則用 RF。 **Selective CAEP**：證據不足時不預測。')
    d=subset(vs,t,h,n); hybrid=d[d.Model=='Hybrid'].iloc[0]; rfrow=d[d.Model=='RF'].iloc[0]; stable=d[d.Model=='StableCAEP'].iloc[0]; raw=d[d.Model=='CAEP'].iloc[0]; sel=d[d.Model=='SelectiveCAEP'].iloc[0]
    k=st.columns(4); k[0].metric('Hybrid 平衡準確率',f'{hybrid.BalancedAccuracy*100:.2f}%',f'{(hybrid.BalancedAccuracy-rfrow.BalancedAccuracy)*100:+.2f} pp vs RF'); k[1].metric('CAEP 實際使用率',f'{hybrid.CAEPUsage*100:.2f}%'); k[2].metric('RF 備援率',f'{hybrid.FallbackRate*100:.2f}%'); k[3].metric('穩定型樣覆蓋率',f'{stable.PatternCoverage*100:.2f}%')
    if hybrid.CAEPUsage==0: st.warning('本組混合模型沒有採用 CAEP，結果完全依賴 RF。')
    st.write('四輪合併評估（各日期只評估一次）')
    chart=d[d.Model!='SelectiveCAEP'].copy(); chart['BA (%)']=chart.BalancedAccuracy*100
    fig=px.bar(chart,x='Model',y='BA (%)',text_auto='.2f'); fig.add_hline(y=50,line_dash='dash'); figure(fig)
    show_pct(d[['Model','N','Predicted','Accuracy','BalancedAccuracy','MacroF1','PatternCoverage','PredictionCoverage','CAEPUsage','FallbackRate']],['Accuracy','BalancedAccuracy','MacroF1','PatternCoverage','PredictionCoverage','CAEPUsage','FallbackRate'])
    st.caption('Selective CAEP 的 Accuracy 與 BA 僅針對有預測的樣本；未預測或只涵蓋單一類別時，BA 顯示空值。不可直接拿選擇性準確率與全樣本準確率排名。')
    st.subheader('四輪時間序列驗證')
    f=subset(vf,t,h,n); fc=f[f.Model!='SelectiveCAEP'].copy(); fc['BA (%)']=fc.BalancedAccuracy*100; figure(px.line(fc,x='Fold',y='BA (%)',color='Model',markers=True))
    fold=st.selectbox('查看第幾輪的穩定型樣',[1,2,3,4]); fr=f[(f.Fold==fold)&(f.Model=='Hybrid')].iloc[0]
    st.write(f'訓練截止：{fr.TrainEnd}｜測試區間：{fr.TestStart} ~ {fr.TestEnd}｜穩定性門檻 {fr.StabilityThreshold:.0%}｜分數差門檻 {fr.MarginThreshold:g}')
    r=subset(vr,t,h,n); r=r[r.Fold==fold].sort_values('Weight',ascending=False)
    if r.empty: st.warning('此輪沒有通過門檻的穩定型樣。Hybrid 使用 RF 作備援，Selective 不做預測。')
    else: show_pct(r,['Support','Stability'])
    st.write('內部驗證參數選擇（不使用該輪外部測試）'); g=subset(vg,t,h,n); show_pct(g[g.Fold==fold],['ValidationBA','ValidationUsage','StabilityThreshold'])
    st.latex(r'Stability_C(P)=K_{valid}/4'); st.latex(r'w_{stable}=supp_C(P)\frac{GR(P)}{1+GR(P)}\cdot Stability_C(P)')
    st.caption('固定 Support=5%、Growth=1.5、最長 2 條件；比較 50%、75%、100% 穩定性與 0.25、0.5、1.0 分數差門檻。原始 CAEP 對照使用同切點同門檻，但不乘穩定性。這是探索性實驗，不是全新獨立測試。')
    download_csv(d,'v75_summary.csv')
else:
    st.subheader('研究方法、公式與術語')
    st.markdown('**資料流程：** OHLCV → 清理 → 特徵工程 → 時間切分 → 參數驗證 → 最終測試。離散化只用訓練資料建立切點；五日標籤不得跨越切分邊界。')
    st.latex(r'r_{t,h}=C_{t+h}/C_t-1,\quad y_{t,h}=\mathbf{1}[r_{t,h}>0]')
    for name,formula in [('Accuracy',r'(TP+TN)/(TP+TN+FP+FN)'),('Balanced Accuracy',r'(TP/(TP+FN)+TN/(TN+FP))/2'),('Precision',r'TP/(TP+FP)'),('Recall',r'TP/(TP+FN)'),('Specificity',r'TN/(TN+FP)'),('F1',r'2PR/(P+R)'),('Macro F1',r'(F1_0+F1_1)/2'),('MAE',r'\sum|y_i-\hat y_i|/n'),('MSE',r'\sum(y_i-\hat y_i)^2/n'),('RMSE',r'\sqrt{MSE}'),('R²',r'1-\sum(y_i-\hat y_i)^2/\sum(y_i-\bar y)^2'),('Support',r'count_C(P)/|D_C|'),('Growth Rate',r'supp_C(P)/supp_{\bar C}(P)'),('CAEP weight',r'supp_C(P)\cdot GR/(1+GR)')]:
        st.write(name); st.latex(formula)
    st.write('ROC-AUC：以模型分數衡量正負類別的排序區分能力。Pattern Coverage：至少命中一條規則的樣本比例。')
    with st.expander('19 項特徵公式（C 收盤、V 成交量、I 大盤收盤）'):
        for name,(desc,f) in FEATURES.items(): st.write(f'{name}｜{desc}'); st.latex(f)
    st.subheader('V7.5／V8.2 延伸研究公式')
    st.write('型樣穩定性（Stability）：通過穩定性檢查的時間區段比例。')
    st.latex(r'Stability_C(P)=K_{valid}/4')
    st.latex(r'w_{stable}=supp_C(P)\frac{GR(P)}{1+GR(P)}\cdot Stability_C(P)')
    st.write('累積隔夜對數報酬率：比較兩次資訊截點的最新可用海外收盤價格。')
    st.latex(r'R_{overnight}=\ln(C_{latest}/C_{previous})')
    st.write('預測覆蓋率（Prediction Coverage）：實際輸出分類結果的候選樣本比例，與型樣覆蓋率不同。')
    st.latex(r'Coverage=\frac{N_{predicted}}{N_{total}}')
    st.write('五票共識：全部投票一致才輸出上漲或非上漲，否則拒絕預測；四票共識為另一種門檻。分類指標僅對實際預測樣本計算。')
    st.markdown('**研究限制：** 未還原價格受公司行動影響；測試排名不代表未來最佳模型；CAEP 的零型樣或平手回退屬有效結果；未做顯著性檢定與交易成本回測。')
    st.write('參考：Dong et al. (1999), CAEP: Classification by Aggregating Emerging Patterns；scikit-learn、XGBoost、yfinance 官方文件。')
st.divider(); st.caption('V8.2 期末整合版｜V7.4.1 固定 Colab 快照 + V7.5 滾動驗證 + V8.2 歷史共識成果；僅供課程研究。')
