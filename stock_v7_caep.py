# -*- coding: utf-8 -*-
"""V7：基於新興型樣挖掘（Emerging Patterns）與 CAEP 分類模型之台股隔日漲跌趨勢預測與效能分析
獨立研究程式；不覆蓋 V1–V6。預測收盤後下一交易日方向（漲=1，非漲=0）。
參考 Dong et al. (1999), CAEP: https://corescholar.libraries.wright.edu/knoesis/374/
採用原論文加權與類別分數正規化；限制型樣長度 1–3，非原論文 border mining 的完整重製。
本程式不是交易策略，也不保證預測有效。
"""
# %% 1. 環境與設定
from pathlib import Path
from itertools import combinations, product
from collections import Counter
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, roc_auc_score)

TICKERS = ['2330.TW', '2317.TW', '2454.TW']
START, END = '2020-01-01', '2026-12-09'  # END 不包含當天
FEATURES = ['RSI14','Return1','Return5','VolumeRatio','Close_MA5','Close_MA20','MA5_MA20','DailyRange']
GRID = list(product([0.02, 0.05, 0.10], [1.2, 1.5, 2.0], [1,2,3]))
SEED = 42

# %% 2. 資料下載與前處理
# 調整後 OHLC 避免拆股/除權息造成非市場變動；與期中未調整行情不一定相同。
def download(ticker):
    import yfinance as yf
    raw = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False, threads=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    if raw.empty:
        raise RuntimeError(f'{ticker}: Yahoo Finance 無資料，請檢查網路或稍後重試。')
    return raw

def prepare(raw):
    d = raw[['Open','High','Low','Close','Volume']].copy().sort_index()
    d = d[~d.index.duplicated(keep='last')].replace([np.inf,-np.inf],np.nan)
    valid = d.notna().all(axis=1) & (d > 0).all(axis=1) & (d.High >= d.Low)
    # 不跨越無效行情建立隔日答案；保留缺口直到特徵與標籤計算後。
    d.loc[~valid,:] = np.nan
    c = d.Close
    ma5, ma20 = c.rolling(5).mean(), c.rolling(20).mean()
    delta = c.diff()
    # RSI 採 14 日簡單平均（非 Wilder 平滑）。
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d['RSI14'] = 100 - 100/(1 + gain/loss)
    d.loc[(gain==0)&(loss==0),'RSI14'] = 50
    d['Return1'] = c.pct_change(1,fill_method=None)
    d['Return5'] = c.pct_change(5,fill_method=None)
    d['VolumeRatio'] = d.Volume/d.Volume.rolling(20).mean()
    d['Close_MA5'] = c/ma5 - 1
    d['Close_MA20'] = c/ma20 - 1
    d['MA5_MA20'] = ma5/ma20 - 1
    d['DailyRange'] = (d.High-d.Low)/c
    d['NextReturn'] = c.shift(-1)/c - 1
    d['TargetDate'] = pd.Series(d.index,index=d.index).shift(-1)
    d = d.replace([np.inf,-np.inf],np.nan).dropna(subset=FEATURES+['NextReturn','TargetDate']).copy()
    d['TargetUp'] = (d.NextReturn > 0).astype(int)
    return d

def split(d):
    # 時間切分 70/15/15；邊界前若答案日期碰到下個集合，剔除該筆。
    a,b = int(len(d)*.70),int(len(d)*.85)
    if a < 100 or b-a < 20 or len(d)-b < 20:
        raise ValueError('可用歷史資料不足。')
    tr = d.iloc[:a].loc[lambda x:x.TargetDate < d.index[a]]
    va = d.iloc[a:b].loc[lambda x:x.TargetDate < d.index[b]]
    te = d.iloc[b:]
    for part in (tr,va,te):
        if part.TargetUp.nunique()!=2:
            raise ValueError('某個切分缺少一個類別，無法公平計算 Balanced Accuracy。')
    return tr,va,te

# %% 3. 離散化與新興型樣挖掘
class CAEP:
    def __init__(self, min_support=.05, min_growth=1.5, max_len=2):
        self.min_support,self.min_growth,self.max_len=min_support,min_growth,max_len

    def encode(self, X):
        # 0=Low, 1=Mid, 2=High；同一指標只會取一個區間。
        return np.column_stack([np.searchsorted(self.cuts[f], X[f].to_numpy(), side='right') for f in FEATURES])

    def fit(self, X, y):
        y = np.asarray(y,dtype=int)
        self.majority = int(y.mean()>.5)  # 完全平手選非漲
        self.cuts = {f:np.unique(X[f].quantile([1/3,2/3]).to_numpy()) for f in FEATURES}
        z = self.encode(X)
        n = np.bincount(y,minlength=2)
        if not n.all(): raise ValueError('CAEP 訓練需要兩類。')
        counts = [Counter(), Counter()]
        for row, label in zip(z,y):
            items=tuple(enumerate(map(int,row)))
            for k in range(1,self.max_len+1):
                counts[label].update(combinations(items,k))
        self.rules = []
        for label in (0,1):
            for pat, num in counts[label].items():
                s = num/n[label]
                other = counts[1-label][pat]/n[1-label]
                gr = s/other if other else np.inf
                if s>=self.min_support and gr>=self.min_growth:
                    # GR/(GR+1)*s = s*s/(s+other)，亦正確處理無窮大。
                    self.rules.append((label,pat,s,other,gr,s*s/(s+other),num,counts[1-label][pat]))
        self.rules.sort(key=lambda r:(r[0],-r[5],r[1]))
        self.weights=[{},{}]
        for label,pat,s,o,g,w,n1,n0 in self.rules: self.weights[label][pat]=w
        scores,_=self.raw_scores(X)
        self.base=np.array([np.median(scores[y==c,c]) for c in (0,1)])
        # 實作補充：median=0 時取正分數中位數；若全零用 1，保留零分。
        for c in (0,1):
            if self.base[c]<=0:
                positive=scores[y==c,c]; positive=positive[positive>0]
                self.base[c]=np.median(positive) if len(positive) else 1.
        return self

    def raw_scores(self,X):
        z=self.encode(X); scores=np.zeros((len(z),2)); hits=np.zeros((len(z),2),dtype=int)
        for i,row in enumerate(z):
            items=tuple(enumerate(map(int,row)))
            for k in range(1,self.max_len+1):
                for pat in combinations(items,k):
                    for c in (0,1):
                        w=self.weights[c].get(pat,0.)
                        if w: scores[i,c]+=w; hits[i,c]+=1
        return scores,hits

    def predict_details(self,X):
        raw,hits=self.raw_scores(X); s=raw/self.base
        tied=np.isclose(s[:,0],s[:,1],rtol=1e-12,atol=1e-12)
        pred=np.where(tied,self.majority,(s[:,1]>s[:,0]).astype(int))
        return pred,s,hits

    def describe(self,pat):
        # 以區間代碼表示；精確邊界另輸出 discretization.csv。
        return ' & '.join(f'{FEATURES[i]}=bin{v}' for i,v in pat)

    def rules_frame(self):
        return pd.DataFrame([dict(Class=c,Pattern=self.describe(p),Length=len(p),SupportTarget=s,
            SupportOther=o,GrowthRate=g,Weight=w,CountTarget=n,CountOther=m)
            for c,p,s,o,g,w,n,m in self.rules],columns=['Class','Pattern','Length','SupportTarget','SupportOther','GrowthRate','Weight','CountTarget','CountOther'])

    def explain(self,X,limit=3):
        z=self.encode(X); output=[]
        for row in z:
            result=[]
            for c in (0,1):
                matched=[(w,p) for p,w in self.weights[c].items() if all(row[i]==v for i,v in p)]
                matched.sort(reverse=True)
                result.append(' | '.join(f'{self.describe(p)} ({w:.4f})' for w,p in matched[:limit]))
            output.append(result)
        return output

# %% 4. 評估指標（全部以同一測試資料計算）
def metrics(y,pred,score=None):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(Accuracy=accuracy_score(y,pred),BalancedAccuracy=balanced_accuracy_score(y,pred),
        Precision=precision_score(y,pred,zero_division=0),RecallUp=recall_score(y,pred,zero_division=0),
        RecallNonUp=recall_score(y,pred,pos_label=0,zero_division=0),
        F1Up=f1_score(y,pred,zero_division=0),MacroF1=f1_score(y,pred,average='macro',zero_division=0),
        ROC_AUC=roc_auc_score(y,score) if score is not None else np.nan,
        TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),N=len(y))

# %% 5. 驗證集調參、最終測試與結果匯出
def experiment(ticker,raw,out):
    out.mkdir(parents=True,exist_ok=True)
    raw.to_csv(out/'raw_ohlcv.csv',encoding='utf-8-sig')
    d=prepare(raw); tr,va,te=split(d)
    X=lambda a:a[FEATURES]
    y=lambda a:a.TargetUp.to_numpy()
    tuning=[]
    for support,growth,length in GRID:
        model=CAEP(support,growth,length).fit(X(tr),y(tr))
        pred,_,hits=model.predict_details(X(va))
        tuning.append(dict(Support=support,Growth=growth,MaxLength=length,
            BalancedAccuracy=balanced_accuracy_score(y(va),pred),Coverage=(hits.sum(axis=1)>0).mean(),Rules=len(model.rules)))
    # 分數相同優先較短型樣、較少規則；測試集不參與選擇。
    tune=pd.DataFrame(tuning).sort_values(['BalancedAccuracy','MaxLength','Rules','Support','Growth'],ascending=[False,True,True,False,False])
    tune.to_csv(out/'validation_grid.csv',index=False)
    best=tune.iloc[0]
    # 最終用所有在測試開始前已有答案的資料重訓（可收回 train/validation 邊界）。
    fit=d.loc[(d.index<te.index[0])&(d.TargetDate<te.index[0])]
    caep=CAEP(float(best.Support),float(best.Growth),int(best.MaxLength)).fit(X(fit),y(fit))
    pred,s,hits=caep.predict_details(X(te))
    rf=RandomForestClassifier(n_estimators=300,max_depth=6,min_samples_leaf=10,random_state=SEED,n_jobs=-1).fit(X(fit),y(fit))
    majority=np.full(len(te),caep.majority)
    rf_pred=rf.predict(X(te)); rf_score=rf.predict_proba(X(te))[:,1]
    rows=[]
    for name,p,score in [('Majority',majority,None),('RandomForest',rf_pred,rf_score),('CAEP',pred,s[:,1]-s[:,0])]:
        rows.append(dict(Ticker=ticker,Model=name,**metrics(y(te),p,score)))
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'metrics.csv',index=False)
    rules=caep.rules_frame(); rules.to_csv(out/'patterns.csv',index=False,encoding='utf-8-sig')
    rules.groupby('Class',group_keys=False).head(10).to_csv(out/'top_patterns.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([dict(Feature=f,Cut1=cuts[0],Cut2=cuts[1] if len(cuts)>1 else np.nan) for f,cuts in caep.cuts.items()]).to_csv(out/'discretization.csv',index=False)
    predictions=te[['TargetDate','TargetUp','NextReturn']].copy()
    predictions['Majority']=majority; predictions['RandomForest']=rf_pred; predictions['CAEP']=pred
    predictions['ScoreNonUp']=s[:,0]; predictions['ScoreUp']=s[:,1]
    predictions['HitsNonUp']=hits[:,0]; predictions['HitsUp']=hits[:,1]
    predictions['FallbackTie']=np.isclose(s[:,0],s[:,1],rtol=1e-12,atol=1e-12)
    predictions[['TopNonUpPatterns','TopUpPatterns']]=pd.DataFrame(caep.explain(X(te)),index=te.index)
    predictions.to_csv(out/'predictions.csv',encoding='utf-8-sig')
    splits=pd.DataFrame([dict(Split=name,Start=str(a.index.min().date()),End=str(a.index.max().date()),LastTarget=str(a.TargetDate.max().date()),N=len(a),Up=int(a.TargetUp.sum()),NonUp=int((1-a.TargetUp).sum())) for name,a in [('Train',tr),('Validation',va),('FinalFit',fit),('Test',te)]])
    splits.to_csv(out/'splits.csv',index=False)
    meta=dict(ticker=ticker,start=START,end_exclusive=END,raw_rows=len(raw),labeled_rows=len(d),
        selected_support=caep.min_support,selected_growth=caep.min_growth,max_length=caep.max_len,
        base_nonup=float(caep.base[0]),base_up=float(caep.base[1]),rules_nonup=len(caep.weights[0]),rules_up=len(caep.weights[1]),
        coverage=float((hits.sum(axis=1)>0).mean()),fallback_tie_rate=float(predictions.FallbackTie.mean()),majority_class=caep.majority,
        validation_balanced_accuracy=float(best.BalancedAccuracy))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,4)); summary.set_index('Model')[['Accuracy','BalancedAccuracy','MacroF1']].plot.bar(ax=ax,rot=0); ax.set_ylim(0,1); ax.axhline(.5,ls='--',color='gray'); ax.set_title(ticker+' | Held-out test'); ax.set_ylabel('Score'); fig.tight_layout(); fig.savefig(out/'model_comparison.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4)); cm=confusion_matrix(y(te),pred,labels=[0,1]); ax.imshow(cm,cmap='Blues');
    for i,j in product(range(2),repeat=2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Non-up','Up'],yticklabels=['Non-up','Up'],xlabel='Predicted',ylabel='Actual',title=ticker+' | CAEP confusion matrix'); fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=180); plt.close(fig)
    print('\n',ticker,'\n',splits.to_string(index=False),'\n',summary.round(4).to_string(index=False),'\n',meta)
    return summary

# %% 6. 主程式
# --demo 僅驗證程式；假資料的數字絕不可放入期末報告。
def demo_data(seed=42):
    r=np.random.default_rng(seed); n=1000; c=100*np.exp(np.cumsum(r.normal(0,.015,n))); o=c*np.exp(r.normal(0,.004,n))
    return pd.DataFrame(dict(Open=o,High=np.maximum(o,c)*1.01,Low=np.minimum(o,c)*.99,Close=c,Volume=r.integers(1000,5000,n)),index=pd.bdate_range('2020-01-01',periods=n))

def run_all(output='v7_results',demo=False):
    import platform, sklearn
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    versions=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,sklearn=sklearn.__version__,demo=demo)
    if not demo:
        import yfinance as yf
        versions['yfinance']=yf.__version__
    (out/'environment.json').write_text(json.dumps(versions,indent=2),encoding='utf-8')
    results=[]; errors={}
    for t in (['DEMO'] if demo else TICKERS):
        try: results.append(experiment(t,demo_data() if demo else download(t),out/t))
        except Exception as e:
            errors[t]=str(e); print(f'{t}: {e}')
    if not results: raise RuntimeError(f'沒有任何成功實驗：{errors}')
    all_results=pd.concat(results,ignore_index=True); all_results.to_csv(out/'all_metrics.csv',index=False)
    (out/'errors.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2),encoding='utf-8')
    if errors: warnings.warn('部分股票失敗，請勿將結果當作完整三股比較。')
    return all_results

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--demo',action='store_true'); p.add_argument('--output',default=None); args=p.parse_args()
    run_all(args.output or ('v7_demo_results' if args.demo else 'v7_results'),demo=args.demo)
