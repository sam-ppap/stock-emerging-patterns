# -*- coding: utf-8 -*-
"""V7.4 台股股價迴歸、漲跌分類與新興型樣挖掘整合研究；非交易策略。"""
# %% 1. 研究設定
from pathlib import Path
from itertools import combinations, product
from collections import Counter
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score)

TICKERS = ['2330.TW', '2317.TW', '2454.TW']
START, END = '2020-01-01', '2026-12-09'  # END 不包含當天
F8 = ['RSI14','Return1','Return5','VolumeRatio','Close_MA5','Close_MA20','MA5_MA20','DailyRange']
CAEP_GRID = list(product([0.02, 0.05, 0.10], [1.2, 1.5, 2.0], [1,2,3]))
SEED = 42


F14=F8+['Return3','Return10','Volatility5','Volatility20','MA20Slope5','RSIChange3']
F19=F14+['TWII_Return1','TWII_Return5','TWII_MA20_Diff','TWII_Volatility10','RelativeReturn1']
SETS={8:F8,14:F14,19:F19}
HORIZONS=(1,5)
AUTO_ADJUST=False
DATA_ZIP=None
CLASSIFIERS=('RF','XGBoost','LogisticRegression','HistGradientBoosting')
MODELS=('Majority','Persistence',*CLASSIFIERS,'CAEP')
F9=['Close','MA5','MA20',*F8[:6]]
RF_GRID=[dict(max_depth=d,min_samples_leaf=m) for d,m in [(4,15),(6,10),(None,10)]]
XGB_GRID=[dict(max_depth=3,learning_rate=.03,n_estimators=250,min_child_weight=5,subsample=.8,colsample_bytree=.8,reg_lambda=5),dict(max_depth=2,learning_rate=.05,n_estimators=150),dict(max_depth=4,learning_rate=.03,n_estimators=200)]

# %% 2. 資料與特徵
def download(ticker):
    if DATA_ZIP is not None:
        import zipfile
        with zipfile.ZipFile(DATA_ZIP) as z:
            meta=json.loads(z.read('metadata.json'))
            if meta.get('auto_adjust') != AUTO_ADJUST: raise ValueError('CSV adjustment setting mismatch')
            filename='TWII.csv' if ticker=='^TWII' else ticker+'.csv'
            raw=pd.read_csv(z.open(filename),parse_dates=['Date']).set_index('Date').sort_index()
        last=raw['Close'].last_valid_index()
        if last is None: raise ValueError(f'{ticker}: no valid Close')
        return raw.loc[:last]
    import yfinance as yf
    raw = yf.download(ticker, start=START, end=END, auto_adjust=AUTO_ADJUST, progress=False, threads=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    if raw.empty:
        raise RuntimeError(f'{ticker}: Yahoo Finance 無資料，請檢查網路或稍後重試。')
    last=raw['Close'].last_valid_index()
    if last is None: raise ValueError(f'{ticker}: no valid Close')
    return raw.loc[:last]

def prepare(raw, market):
    d = raw[['Open','High','Low','Close','Volume']].copy().sort_index()
    d = d[~d.index.duplicated(keep='last')].replace([np.inf,-np.inf],np.nan)
    valid = d.notna().all(axis=1) & (d > 0).all(axis=1) & (d.High >= d.Low)
    # 不跨越無效行情建立隔日答案；保留缺口直到特徵與標籤計算後。
    d.loc[~valid,:] = np.nan
    c = d.Close
    ma5, ma20 = c.rolling(5).mean(), c.rolling(20).mean()
    d['MA5'],d['MA20']=ma5,ma20
    delta = c.diff()
    # RSI 採 14 日簡單平均（非 Wilder 平滑）。
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d['RSI14'] = 100 - 100/(1 + gain/(loss+1e-10))
    d['Return1'] = c.pct_change(1,fill_method=None)
    d['Return5'] = c.pct_change(5,fill_method=None)
    d['VolumeRatio'] = d.Volume/d.Volume.rolling(5).mean()
    d['Close_MA5'] = c/ma5 - 1
    d['Close_MA20'] = c/ma20 - 1
    d['MA5_MA20'] = ma5/ma20 - 1
    d['DailyRange'] = (d.High-d.Low)/c
    for k in (3,10): d[f'Return{k}']=c.pct_change(k,fill_method=None)
    for k in (5,20): d[f'Volatility{k}']=d.Return1.rolling(k).std(ddof=1)
    d['MA20Slope5']=ma20/ma20.shift(5)-1
    d['RSIChange3']=d.RSI14-d.RSI14.shift(3)
    m=market[['Close']].copy().sort_index(); m=m[~m.index.duplicated(keep='last')]; mc=m.Close.where(m.Close>0)
    m['TWII_Return1']=mc.pct_change(fill_method=None); m['TWII_Return5']=mc.pct_change(5,fill_method=None)
    m['TWII_MA20_Diff']=mc/mc.rolling(20).mean()-1; m['TWII_Volatility10']=m.TWII_Return1.rolling(10).std(ddof=1)
    d=d.join(m[F19[-5:-1]],how='left'); d['RelativeReturn1']=d.Return1-d.TWII_Return1
    for h in HORIZONS:
        valid=pd.concat([c.shift(-i).notna() for i in range(h+1)],axis=1).all(axis=1)
        d[f'Close{h}']=c.shift(-h).where(valid); d[f'Date{h}']=pd.Series(d.index,index=d.index).shift(-h).where(valid)
        d[f'Ret{h}']=d[f'Close{h}']/c-1; d[f'Up{h}']=np.where(d[f'Ret{h}'].notna(),(d[f'Ret{h}']>0).astype(int),np.nan)
    return d.replace([np.inf,-np.inf],np.nan)

def split(d):
    # 相同 19 特徵有效且兩種目標皆有答案的共同樣本；用最長五日標籤清除邊界。
    d=d.dropna(subset=F19+['Ret1','Ret5','Date5']); n=len(d); a,b=int(n*.70),int(n*.85)
    if n<350: raise ValueError('共同樣本不足 350 筆')
    tr=d.iloc[:a]; va=d.iloc[a:b]; te=d.iloc[b:]; tr=tr[tr.Date5<va.index[0]]; va=va[va.Date5<te.index[0]]
    fit=d.iloc[:b]; fit=fit[fit.Date5<te.index[0]]
    for part in (tr,va,fit,te):
        for h in HORIZONS:
            if part[f'Up{h}'].nunique()!=2: raise ValueError('切分缺少一種類別')
    return tr,va,fit,te

# %% 3. CAEP 向量化型樣挖掘
class Miner:
    def __init__(self,X,y):
        self.features=list(X.columns); self.y=np.asarray(y,dtype=int); self.majority=int(self.y.mean()>.5)
        self.n=np.bincount(self.y,minlength=2)
        if not self.n.all(): raise ValueError('CAEP 需要兩類')
        self.cuts={f:np.unique(X[f].quantile([1/3,2/3]).to_numpy()) for f in self.features}
        self.combos=[np.array(list(combinations(range(len(self.features)),k)),dtype=int) for k in (1,2,3)]
        self.train=self.codes(X); self.supports=[]
        for k,codes in enumerate(self.train,1):
            width=3**k; offset=np.arange(len(codes))[:,None]*width
            self.supports.append(np.stack([np.bincount((codes[:,self.y==c]+offset).ravel(),minlength=len(codes)*width).reshape(-1,width)/self.n[c] for c in (0,1)]))
    def codes(self,X):
        z=np.column_stack([np.searchsorted(self.cuts[f],X[f].to_numpy(),side='right') for f in self.features])
        return [sum(z[:,combo[:,j]].T*3**j for j in range(k)) for k,combo in enumerate(self.combos,1)]
    def weight(self,s,gr):
        return [np.where((p>=s)&(p>=gr*p[::-1]),np.divide(p*p,p+p[::-1],out=np.zeros_like(p),where=(p+p[::-1])>0),0.) for p in self.supports]
    @staticmethod
    def inc(w,codes):
        v=w[:,np.arange(len(codes))[:,None],codes]
        return v.sum(axis=1).T,(v>0).sum(axis=1).T
    def base(self,raw):
        b=[]
        for c in (0,1):
            v=raw[self.y==c,c]; m=np.median(v)
            if m<=0: m=np.median(v[v>0]) if (v>0).any() else 1.
            b.append(m)
        return np.array(b)
    def predict(self,raw,base):
        s=raw/base; tie=np.isclose(s[:,0],s[:,1],rtol=1e-12,atol=1e-12)
        return np.where(tie,self.majority,(s[:,1]>s[:,0]).astype(int)),s,tie
    def tune(self,Xv,yv,grid):
        codes=self.codes(Xv); rows=[]
        for s,g in sorted({(s,g) for s,g,l in grid}):
            w=self.weight(s,g); tr=np.zeros((len(self.y),2)); va=np.zeros((len(Xv),2)); hits=np.zeros_like(va); count=0
            for k,(ww,tc,vc) in enumerate(zip(w,self.train,codes),1):
                tr+=self.inc(ww,tc)[0]; v,h=self.inc(ww,vc); va+=v; hits+=h; count+=np.count_nonzero(ww)
                if (s,g,k) in grid:
                    p,_,_=self.predict(va,self.base(tr)); rows.append(dict(Support=s,Growth=g,MaxLength=k,BalancedAccuracy=balanced_accuracy_score(yv,p),Accuracy=accuracy_score(yv,p),Rules=count,Coverage=(hits.sum(axis=1)>0).mean()))
        return pd.DataFrame(rows).sort_values(['BalancedAccuracy','MaxLength','Rules','Support','Growth'],ascending=[False,True,True,False,False])
    def select(self,s,g,l):
        self.weights=self.weight(s,g)[:l]; self.params=(s,g,l)
        self.baseline=self.base(sum(self.inc(w,c)[0] for w,c in zip(self.weights,self.train))); return self
    def describe(self,combo,code):
        return ' & '.join(f'{self.features[i]}=bin{code//3**j%3}' for j,i in enumerate(combo))
    def details(self,X):
        codes=self.codes(X); raw=np.zeros((len(X),2)); hits=np.zeros_like(raw,dtype=int)
        for w,c in zip(self.weights,codes):
            v,h=self.inc(w,c); raw+=v; hits+=h
        p,s,tie=self.predict(raw,self.baseline)
        out=pd.DataFrame(dict(Prediction=p,ScoreNonUp=s[:,0],ScoreUp=s[:,1],HitsNonUp=hits[:,0],HitsUp=hits[:,1],FallbackTie=tie),index=X.index)
        for label,name in [(0,'NonUp'),(1,'Up')]:
            texts=[]
            for j in range(len(X)):
                matches=[]
                for w,c,combo in zip(self.weights,codes,self.combos):
                    ids=c[:,j]; vals=w[label,np.arange(len(ids)),ids]; good=np.flatnonzero(vals>0); top=good[np.argsort(-vals[good],kind='stable')[:3]]
                    matches.extend((float(vals[i]),self.describe(combo[i],int(ids[i]))) for i in top)
                matches.sort(key=lambda p:(-p[0],p[1])); texts.append(' | '.join(f'{p} ({w:.5f})' for w,p in matches[:3]))
            out['Top'+name+'Patterns']=texts
        return out
    def rules(self):
        rows=[]
        for k,(w,p,combos) in enumerate(zip(self.weights,self.supports,self.combos),1):
            for label,i,code in np.argwhere(w>0):
                a,b=p[label,i,code],p[1-label,i,code]
                rows.append(dict(Class=label,Pattern=self.describe(combos[i],code),Length=k,SupportTarget=a,SupportOther=b,GrowthRate=a/b if b else np.inf,Weight=w[label,i,code],CountTarget=round(a*self.n[label]),CountOther=round(b*self.n[1-label])))
        return pd.DataFrame(rows,columns=['Class','Pattern','Length','SupportTarget','SupportOther','GrowthRate','Weight','CountTarget','CountOther']).sort_values(['Class','Weight'],ascending=[True,False])
    def cuts_frame(self):
        return pd.DataFrame([dict(Feature=f,Cuts=json.dumps(c.tolist())) for f,c in self.cuts.items()])

# %% 4. 評估指標與模型
def metrics(y,pred,score=None):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(Accuracy=accuracy_score(y,pred),BalancedAccuracy=balanced_accuracy_score(y,pred),
        Precision=precision_score(y,pred,zero_division=0),RecallUp=recall_score(y,pred,zero_division=0),
        RecallNonUp=recall_score(y,pred,pos_label=0,zero_division=0),
        F1Up=f1_score(y,pred,zero_division=0),MacroF1=f1_score(y,pred,average='macro',zero_division=0),
        ROC_AUC=roc_auc_score(y,score) if score is not None else np.nan,
        TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),N=len(y))

def demo_data(seed=42):
    r=np.random.default_rng(seed); n=480; c=100*np.exp(np.cumsum(r.normal(0,.015,n))); o=c*np.exp(r.normal(0,.004,n))
    return pd.DataFrame(dict(Open=o,High=np.maximum(o,c)*1.01,Low=np.minimum(o,c)*.99,Close=c,Volume=r.integers(1000,5000,n)),index=pd.bdate_range('2020-01-01',periods=n))

def classifier(name,params):
    if name=='RF': return RandomForestClassifier(n_estimators=300,random_state=SEED,n_jobs=1,**params)
    if name=='V1_RF': return RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=5,random_state=SEED,n_jobs=1)
    if name=='LogisticRegression':
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=SEED,**params))
    if name=='HistGradientBoosting':
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=150,learning_rate=.04,max_leaf_nodes=7,min_samples_leaf=20,l2_regularization=2.,early_stopping=False,random_state=SEED,**params)
    from xgboost import XGBClassifier
    return XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=SEED,n_jobs=1,**params)

def regressor(): return RandomForestRegressor(n_estimators=300,max_depth=6,min_samples_leaf=10,random_state=SEED,n_jobs=1)

def plot_class(rows,out,title):
    fig,ax=plt.subplots(figsize=(9,4)); rows.set_index('Model')[['Accuracy','BalancedAccuracy','MacroF1']].plot.bar(ax=ax,rot=12); ax.set_ylim(0,1); ax.axhline(.5,color='gray',ls='--'); ax.set_title(title); fig.tight_layout(); fig.savefig(out/'model_comparison.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,len(rows),figsize=(3*len(rows),3.4),squeeze=False)
    for ax,(_,r) in zip(axes[0],rows.iterrows()):
        cm=np.array([[r.TN,r.FP],[r.FN,r.TP]],dtype=int); ax.imshow(cm,cmap='Blues')
        for i,j in product(range(2),repeat=2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Non-up','Up'],yticklabels=['Non-up','Up'],xlabel='Predicted',ylabel='Actual',title=r.Model)
    fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=150); plt.close(fig)

# %% 5. 分類：相同資料比較 8/14/19 特徵及 1/5 日

def classification(ticker,d,tr,va,fit,te,features,h,out,fast=False):
    out.mkdir(parents=True,exist_ok=True); n=len(features); y=lambda a:a[f'Up{h}'].astype(int); X=lambda a:a[features]
    grid=CAEP_GRID if not fast else [(.05,1.5,k) for k in (1,2,3)]
    tune=Miner(X(tr),y(tr)).tune(X(va),y(va),grid); tune.to_csv(out/'validation_caep.csv',index=False)
    best=tune.iloc[0]; selected={'CAEP':(float(best.Support),float(best.Growth),int(best.MaxLength))}; tree_rows=[]
    for name,pg in [('RF',RF_GRID),('XGBoost',XGB_GRID),('LogisticRegression',[{}]),('HistGradientBoosting',[{}])]:
        scores=[]
        for i,params in enumerate(pg if not fast else pg[:1]):
            model=classifier(name,params).fit(X(tr),y(tr)); p=model.predict(X(va)); b=balanced_accuracy_score(y(va),p)
            scores.append((b,-i,params)); tree_rows.append(dict(Model=name,Params=json.dumps(params),BalancedAccuracy=b,Accuracy=accuracy_score(y(va),p)))
        selected[name]=max(scores,key=lambda x:x[:2])[2]
    pd.DataFrame(tree_rows).to_csv(out/'validation_trees.csv',index=False); (out/'selected_params.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    miner=Miner(X(fit),y(fit)).select(*selected['CAEP']); det=miner.details(X(te)); rules=miner.rules()
    rules.to_csv(out/'patterns.csv',index=False); rules.groupby('Class').head(10).to_csv(out/'top_patterns.csv',index=False); miner.cuts_frame().to_csv(out/'discretization.csv',index=False)
    preds={'Majority':(np.full(len(te),miner.majority),np.full(len(te),float(miner.majority))), 'Persistence':((te[f'Return{h}']>0).astype(int),te[f'Return{h}']), 'CAEP':(det.Prediction,det.ScoreUp-det.ScoreNonUp)}
    for name in CLASSIFIERS:
        model=classifier(name,selected[name]).fit(X(fit),y(fit)); preds[name]=(model.predict(X(te)),model.predict_proba(X(te))[:,1])
        if hasattr(model,'feature_importances_'): pd.DataFrame(dict(Feature=features,Importance=model.feature_importances_)).sort_values('Importance',ascending=False).to_csv(out/f'{name}_importance.csv',index=False)
    pred=te[['Close',f'Date{h}',f'Ret{h}',f'Up{h}']].copy(); pred.index.name='FeatureDate'; rows=[]
    for name in MODELS:
        p,s=preds[name]; pred[name]=p; pred[name+'_score']=s
        rows.append(dict(Ticker=ticker,Features=n,Horizon=h,Model=name,**metrics(y(te),p,s),Coverage=float((det.HitsNonUp+det.HitsUp>0).mean()) if name=='CAEP' else np.nan,Rules=len(rules) if name=='CAEP' else np.nan,FallbackTieRate=float(det.FallbackTie.mean()) if name=='CAEP' else np.nan))
    pred.join(det.drop(columns='Prediction')).to_csv(out/'predictions.csv'); summary=pd.DataFrame(rows); summary.to_csv(out/'metrics.csv',index=False); plot_class(summary,out,f'{ticker} | {n} features | {h} day(s)')
    # 最新已知交易日預測，另行重訓，不納入歷史成績。
    latest=d.iloc[[-1]]; future=[]
    if latest[features].notna().to_numpy().all():
        known=d.dropna(subset=features+[f'Up{h}',f'Date{h}']); known=known[known[f'Date{h}']<=latest.index[0]]
        if y(known).nunique()==2:
            live=Miner(X(known),y(known)).select(*selected['CAEP']); dd=live.details(X(latest)).iloc[0]; live.cuts_frame().to_csv(out/'forecast_discretization.csv',index=False)
            meta=dict(Ticker=ticker,Features=n,Horizon=h,AsOf=str(latest.index[0].date()),Close=float(latest.Close.iloc[0])); future.append(dict(**meta,Model='CAEP',Prediction=int(dd.Prediction),Score=float(dd.ScoreUp-dd.ScoreNonUp),TopUpPatterns=dd.TopUpPatterns,TopNonUpPatterns=dd.TopNonUpPatterns))
            for name in CLASSIFIERS:
                model=classifier(name,selected[name]).fit(X(known),y(known)); future.append(dict(**meta,Model=name,Prediction=int(model.predict(X(latest))[0]),Score=float(model.predict_proba(X(latest))[0,1])))
    pd.DataFrame(future).to_csv(out/'future_classification.csv',index=False)
    (out/'caep_metadata.json').write_text(json.dumps(dict(base_nonup=float(miner.baseline[0]),base_up=float(miner.baseline[1]),majority=miner.majority,params=miner.params),indent=2))
    return summary,future

# %% 6. 迴歸：直接股價、報酬率換算與價格基準

def regression(ticker,d,fit,te,h,out):
    out.mkdir(parents=True,exist_ok=True); c=te.Close.to_numpy(); actual=te[f'Close{h}'].to_numpy(); y=te[f'Up{h}'].astype(int)
    m1=RandomForestRegressor(n_estimators=300,max_depth=8,min_samples_leaf=5,random_state=SEED,n_jobs=1).fit(fit[F9],fit[f'Close{h}']); m2=regressor().fit(fit[F8],fit[f'Ret{h}'])
    preds={'PricePersistence':c,'V1_DirectPrice_RF':m1.predict(te[F9]),'V2_Return_RF':c*(1+m2.predict(te[F8]))}
    rows=[]; dirs=[]; pred=te[['Close',f'Date{h}',f'Close{h}',f'Ret{h}',f'Up{h}']].copy(); pred.index.name='FeatureDate'
    for name,p in preds.items():
        pred[name]=p; s=p/c-1; mse=mean_squared_error(actual,p); meta=dict(Ticker=ticker,Horizon=h,Features=9 if name=='V1_DirectPrice_RF' else (0 if name=='PricePersistence' else 8),Model=name)
        rows.append(dict(**meta,MAE=mean_absolute_error(actual,p),MSE=mse,RMSE=np.sqrt(mse),R2=r2_score(actual,p),ReturnMAE=mean_absolute_error(actual/c-1,s),N=len(actual)))
        dirs.append(dict(**meta,**metrics(y,(s>0).astype(int),s)))
    pred.to_csv(out/'price_predictions.csv'); summary=pd.DataFrame(rows); summary.to_csv(out/'regression_metrics.csv',index=False); directions=pd.DataFrame(dirs); directions.to_csv(out/'regression_direction_metrics.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,4)); dates=pd.to_datetime(te[f'Date{h}']); ax.plot(dates,actual,label='Actual',color='black')
    for name,p in preds.items(): ax.plot(dates,p,label=name,alpha=.8)
    ax.set(title=f'{ticker} | {h} day(s) | held-out prices',ylabel='Adjusted TWD' if AUTO_ADJUST else 'TWD'); ax.legend(fontsize=8); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out/'price_comparison.png',dpi=150); plt.close(fig)
    latest=d.iloc[[-1]]; future=[]
    if latest[F8].notna().to_numpy().all():
        known=d.dropna(subset=F8+[f'Ret{h}',f'Date{h}']); known=known[known[f'Date{h}']<=latest.index[0]]; price=float(latest.Close.iloc[0]); xx=latest[F8]
        for name,p in [('PricePersistence',price),('V1_DirectPrice_RF',float(RandomForestRegressor(n_estimators=300,max_depth=8,min_samples_leaf=5,random_state=SEED,n_jobs=1).fit(known[F9],known[f'Close{h}']).predict(latest[F9])[0])),('V2_Return_RF',price*(1+float(regressor().fit(known[F8],known[f'Ret{h}']).predict(xx)[0])))]:
            future.append(dict(Ticker=ticker,Horizon=h,AsOf=str(latest.index[0].date()),Close=price,Model=name,PredictedPrice=p,PredictedReturn=p/price-1,Prediction=int(p>price)))
    pd.DataFrame(future).to_csv(out/'future_regression.csv',index=False)
    return summary,directions,future

# %% 7. 期中模型補充實驗（同一切分；CV 僅開發資料）
def legacy_comparison(ticker,fit,te,out):
    from sklearn.model_selection import TimeSeriesSplit
    rows=[]; cv=[]
    for h in HORIZONS:
        y=lambda a:a[f'Up{h}'].astype(int)
        m=classifier('V1_RF',{}).fit(fit[F9],y(fit)); p=m.predict(te[F9]); score=m.predict_proba(te[F9])[:,1]
        rows.append(dict(Ticker=ticker,Horizon=h,Features=9,Model='V1_RF',**metrics(y(te),p,score)))
        for n in (14,19):
            features=SETS[n]
            for fold,(ti,vi) in enumerate(TimeSeriesSplit(n_splits=4,gap=5).split(fit),1):
                a,b=fit.iloc[ti],fit.iloc[vi]; a=a[a.Date5<b.index[0]]
                for name,params in [('Majority',{}),('RF',dict(max_depth=6,min_samples_leaf=10)),('XGBoost',XGB_GRID[0]),('LogisticRegression',{}),('HistGradientBoosting',{})]:
                    if name=='Majority': p=np.full(len(b),int(y(a).mean()>.5)); score=p
                    else:
                        m=classifier(name,params).fit(a[features],y(a)); p=m.predict(b[features]); score=m.predict_proba(b[features])[:,1]
                    cv.append(dict(Ticker=ticker,Horizon=h,Features=n,Fold=fold,Model=name,**metrics(y(b),p,score)))
    pd.DataFrame(rows).to_csv(out/'v1_classification_metrics.csv',index=False)
    pd.DataFrame(cv).to_csv(out/'legacy_development_cv.csv',index=False)

# %% 8. 完整執行與總表

def run_all(output=None,demo=False,fast=False,tickers=None):
    import platform,sklearn,xgboost
    out=Path(output or ('v74_demo_results' if demo else 'v74_results'))
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'{out} 已有結果，請改用新資料夾，避免混用')
    out.mkdir(parents=True,exist_ok=True); tickers=['DEMO'] if demo else list(tickers or TICKERS)
    env=dict(demo=demo,fast=fast,python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,start=START,end_exclusive=END,auto_adjust=AUTO_ADJUST,seed=SEED,tickers=tickers,features=SETS,horizons=HORIZONS)
    if not demo and DATA_ZIP is None:
        import yfinance as yf
        env['yfinance']=yf.__version__
    if DATA_ZIP is not None:
        import zipfile,hashlib
        with zipfile.ZipFile(DATA_ZIP) as z: env['source_metadata']=json.loads(z.read('metadata.json'))
        env['source_sha256']=hashlib.sha256(Path(DATA_ZIP).read_bytes()).hexdigest()
    (out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    market=demo_data(99) if demo else download('^TWII'); market.to_csv(out/'market_raw.csv')
    cls=[]; regs=[]; dirs=[]; fc=[]; fr=[]; errors={}
    for i,t in enumerate(tickers):
        dest=out/t; dest.mkdir(exist_ok=True)
        try:
            raw=demo_data(SEED+i) if demo else download(t); raw.to_csv(dest/'raw_ohlcv.csv'); d=prepare(raw,market); d.to_csv(dest/'features_and_labels.csv'); tr,va,fit,te=split(d)
            pd.DataFrame([dict(Split=name,Start=str(p.index.min().date()),End=str(p.index.max().date()),LastTarget5=str(p.Date5.max().date()),N=len(p),Up1=int(p.Up1.sum()),Up5=int(p.Up5.sum())) for name,p in [('Train',tr),('Validation',va),('FinalFit',fit),('Test',te)]]).to_csv(dest/'splits.csv',index=False)
            for h in HORIZONS:
                print(f'{t} | {h}d | regression',flush=True); r,di,f=regression(t,d,fit,te,h,dest/f'H{h}_regression'); regs.append(r); dirs.append(di); fr.extend(f)
                for n,features in SETS.items():
                    print(f'{t} | {h}d | {n} features',flush=True); r,f=classification(t,d,tr,va,fit,te,features,h,dest/f'H{h}_F{n}',fast); cls.append(r); fc.extend(f)
            print(f'{t} | supplementary V1 + 4-fold CV',flush=True); legacy_comparison(t,fit,te,dest)
        except Exception as e:
            errors[t]=repr(e); print(f'ERROR {t}: {e}',flush=True)
    (out/'errors.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2),encoding='utf-8')
    for frames,name in [(cls,'all_classification_metrics.csv'),(regs,'all_regression_metrics.csv'),(dirs,'all_regression_direction_metrics.csv')]:
        if frames: pd.concat(frames,ignore_index=True).to_csv(out/name,index=False,encoding='utf-8-sig')
    pd.DataFrame(fc).to_csv(out/'all_future_classification.csv',index=False); pd.DataFrame(fr).to_csv(out/'all_future_regression.csv',index=False)
    expected=len(tickers)*len(HORIZONS)*len(SETS)*len(MODELS); count=sum(len(x) for x in cls); complete=not errors and count==expected and sum(len(x) for x in regs)==len(tickers)*len(HORIZONS)*3
    (out/'status.json').write_text(json.dumps(dict(complete=complete,expected_classification_rows=expected,actual_classification_rows=count,demo=demo,fast=fast,expected_future_classification_rows=len(tickers)*len(HORIZONS)*len(SETS)*(len(CLASSIFIERS)+1),actual_future_classification_rows=len(fc),expected_future_regression_rows=len(tickers)*len(HORIZONS)*3,actual_future_regression_rows=len(fr)),indent=2),encoding='utf-8')
    if not cls: raise RuntimeError(f'無成功分類實驗：{errors}')
    scores=pd.concat(cls,ignore_index=True); prices=pd.concat(regs,ignore_index=True)
    agg=scores.groupby(['Horizon','Features','Model'],as_index=False).agg(Stocks=('Ticker','nunique'),Accuracy=('Accuracy','mean'),BalancedAccuracy=('BalancedAccuracy','mean'),MacroF1=('MacroF1','mean'),ROC_AUC=('ROC_AUC','mean')); agg.to_csv(out/'classification_mean_by_stock.csv',index=False)
    for h in HORIZONS:
        fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
        for ax,n in zip(axes,SETS):
            p=agg[(agg.Horizon==h)&(agg.Features==n)].set_index('Model').BalancedAccuracy.reindex(MODELS); p.plot.bar(ax=ax,rot=25); ax.set_ylim(0,1); ax.axhline(.5,color='gray',ls='--'); ax.set_title(f'{n} features'); ax.set_ylabel('Mean Balanced Accuracy')
        fig.suptitle(f'{h} day(s) | equal-weight mean across available stocks'); fig.tight_layout(); fig.savefig(out/f'comparison_H{h}.png',dpi=160); plt.close(fig)
    if not complete: warnings.warn('實驗不完整；檢查 errors.json 與 status.json，不可視為三股完整比較')
    print(scores[['Ticker','Horizon','Features','Model','Accuracy','BalancedAccuracy','MacroF1']].round(4).to_string(index=False)); print(prices.round(5).to_string(index=False)); print(f'Complete={complete}, demo={demo}, fast={fast}')
    return scores,prices

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--demo',action='store_true'); p.add_argument('--fast',action='store_true'); p.add_argument('--output'); p.add_argument('--data-zip'); p.add_argument('--ticker',choices=TICKERS); a=p.parse_args(); DATA_ZIP=a.data_zip; run_all(a.output,a.demo,a.fast,[a.ticker] if a.ticker else None)
