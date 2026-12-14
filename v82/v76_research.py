"""V7.6 experimental prototype, not a byte-for-byte reproduction of V7.5.
Input: one CSV per ticker or a ZIP containing such CSVs. Date + OHLCV required.
Optional news: ticker,published_at,sentiment (-1..1); timestamps must be timezone-aware.
All comparisons use common dates within each ticker/horizon/feature group.
"""
import argparse, io, zipfile, re, warnings
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from numpy.lib.stride_tricks import sliding_window_view

F8=['RSI14','Return1','Return5','VolumeRatio','Close_MA5','Close_MA20','MA5_MA20','DailyRange']
F14=F8+['Return3','Return10','Volatility5','Volatility20','MA20Slope5','RSIChange3']
F19=F14+['TWII_Return1','TWII_Return5','TWII_MA20_Diff','TWII_Volatility10','RelativeReturn1']
NEWS=['NewsCount','NewsMean','NewsNegativeShare','NewsMean3','NewsCount5']
TICKERS=['2330','2317','2454','TWII']

def read_price(raw):
    # Supports normal CSV and yfinance's two-level-column CSV.
    d=pd.read_csv(io.BytesIO(raw))
    d.columns=[str(c).strip().lower() for c in d.columns]
    if not {'open','high','low','close','volume'}.issubset(d.columns):
        d=pd.read_csv(io.BytesIO(raw),header=[0,1],index_col=0).reset_index()
        d.columns=[str(c[0]).strip().lower() for c in d.columns]
    date=next((x for x in d.columns if x in ['date','datetime','price','index','unnamed: 0']),d.columns[0])
    d=d.rename(columns={date:'date'})
    d['date']=pd.to_datetime(d['date'],errors='coerce').dt.tz_localize(None).dt.normalize()
    for c in ['open','high','low','close','volume']:
        d[c]=pd.to_numeric(d[c].astype(str).str.replace(',','',regex=False),errors='coerce')
    d=d.dropna(subset=['date','open','high','low','close','volume']).sort_values('date').drop_duplicates('date',keep='last')
    return d[(d[['open','high','low','close']]>0).all(axis=1)&(d.volume>0)].set_index('date')

def load(path):
    p=Path(path); files=[]
    if p.suffix.lower()=='.zip':
        with zipfile.ZipFile(p) as z:
            files=[(n,z.read(n)) for n in z.namelist() if n.lower().endswith('.csv') and not n.startswith('__MACOSX')]
    elif p.is_dir(): files=[(str(f),f.read_bytes()) for f in p.rglob('*.csv')]
    else: files=[(p.name,p.read_bytes())]
    out={}
    for n,b in files:
        ticker=next((t for t in TICKERS if (t.lower() in Path(n).stem.lower() if t=='TWII' else re.search(r'(?<!\d)'+t+r'(?!\d)',Path(n).stem))),None)
        if ticker is None: continue
        if ticker in out: raise ValueError(f'Multiple CSVs for {ticker}; use one per ticker')
        out[ticker]=read_price(b)
    if not any(t in out for t in TICKERS[:3]): raise ValueError('No price CSVs named with 2330/2317/2454')
    return out

def features(d):
    c=d.close; r=c.pct_change(); ma5=c.rolling(5).mean(); ma20=c.rolling(20).mean()
    delta=c.diff(); up=delta.clip(lower=0).rolling(14).mean(); dn=(-delta.clip(upper=0)).rolling(14).mean()
    f=pd.DataFrame(index=d.index)
    f['RSI14']=100-100/(1+up/(dn+1e-10)); f['Return1']=r; f['Return5']=c.pct_change(5)
    f['VolumeRatio']=d.volume/d.volume.rolling(5).mean(); f['Close_MA5']=c/ma5-1; f['Close_MA20']=c/ma20-1
    f['MA5_MA20']=ma5/ma20-1; f['DailyRange']=(d.high-d.low)/c
    f['Return3']=c.pct_change(3); f['Return10']=c.pct_change(10)
    f['Volatility5']=r.rolling(5).std(); f['Volatility20']=r.rolling(20).std()
    f['MA20Slope5']=ma20/ma20.shift(5)-1; f['RSIChange3']=f.RSI14.diff(3)
    # Shapelets use 10 past daily returns including the current close.
    for i in range(10): f[f'lag{i}']=r.shift(9-i)
    return f

def news_features(path,ticker,dates,start,end):
    n=pd.read_csv(path,dtype={'ticker':str}); required={'ticker','published_at','sentiment'}
    if not required.issubset(n): raise ValueError('news CSV requires ticker,published_at,sentiment')
    n=n[n.ticker.str.replace('.TW','',regex=False)==ticker].copy()
    # Reject ambiguous timestamps, rather than silently assume an exchange timezone.
    if not n.published_at.map(lambda s: bool(re.search(r'(Z|[+-]\d\d:?\d\d)$',str(s)))).all():
        raise ValueError('Use timezone-aware ISO 8601 news timestamps')
    n['published_at']=pd.to_datetime(n.published_at,utc=True,errors='raise')
    local=n.published_at.dt.tz_convert('Asia/Taipei').dt.tz_localize(None).dt.normalize()
    n=n[(local>=pd.Timestamp(start)) & (local<=pd.Timestamp(end))].copy()
    if n.empty: raise ValueError(f'No scored news rows for {ticker} in the declared archive period. Select only stocks with verified coverage.')
    n['sentiment']=pd.to_numeric(n.sentiment,errors='raise')
    if not n.sentiment.between(-1,1).all(): raise ValueError('sentiment must be in [-1,1]')
    if 'article_id' in n: n=n.drop_duplicates('article_id')
    elif 'title' in n: n=n.drop_duplicates(['published_at','title'])
    # If article IDs/titles are unavailable, keep all records; duplicates need upstream review.
    cut=(dates.tz_localize('Asia/Taipei')+pd.Timedelta(hours=13,minutes=30)).tz_convert('UTC')
    # Equality is permitted only if timestamp truly represents public availability.
    # A one-minute conservative embargo avoids rounding ambiguity at the close.
    # Compare actual datetime64[ns] values regardless of pandas datetime resolution.
    ix=np.searchsorted(cut.tz_localize(None).to_numpy(dtype='datetime64[ns]'),(n.published_at+pd.Timedelta(minutes=1)).dt.tz_localize(None).to_numpy(dtype='datetime64[ns]'),side='left')
    n=n.loc[ix<len(dates)].copy(); ix=ix[ix<len(dates)]; n['session']=dates[ix]
    n['neg']=(n.sentiment<0).astype(float)
    agg=n.groupby('session').agg(NewsCount=('sentiment','size'),NewsMean=('sentiment','mean'),NewsNegativeShare=('neg','mean')).reindex(dates).fillna(0)
    # Do not fill dates outside the user-attested archive coverage with zero.
    agg.loc[(agg.index<pd.Timestamp(start))|(agg.index>pd.Timestamp(end)),:]=np.nan
    agg['NewsMean3']=(agg.NewsMean*agg.NewsCount).rolling(3).sum()/agg.NewsCount.rolling(3).sum().replace(0,np.nan)
    ok=agg.NewsCount.rolling(3).count()==3
    agg.loc[ok & agg.NewsMean3.isna(),'NewsMean3']=0
    agg['NewsCount5']=agg.NewsCount.rolling(5).sum()
    return agg

def build(stock, market, h, news=None):
    f=features(stock)
    if market is not None:
        mf=features(market); f['TWII_Return1']=mf.Return1; f['TWII_Return5']=mf.Return5
        f['TWII_MA20_Diff']=mf.Close_MA20; f['TWII_Volatility10']=mf.Return1.rolling(10).std(); f['RelativeReturn1']=f.Return1-f.TWII_Return1
    f['end']=stock.index.to_series().shift(-h)
    fut=stock.close.shift(-h); f['y']=(fut>stock.close).astype(int); f.loc[fut.isna(),'y']=np.nan
    if news is not None: f=f.join(news)
    return f.replace([np.inf,-np.inf],np.nan)

def ba(y,p):
    return balanced_accuracy_score(y,p) if len(np.unique(y))==2 else np.nan

def score_metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    return dict(n=len(y),accuracy=accuracy_score(y,p),BA=ba(y,p),macro_f1=f1_score(y,p,labels=[0,1],average='macro',zero_division=0),recall_up=recall_score(y,p,zero_division=0) if (y==1).any() else np.nan,recall_notup=recall_score(y,p,pos_label=0,zero_division=0) if (y==0).any() else np.nan)

def z(a):
    return (a-a.mean(axis=-1,keepdims=True))/np.maximum(a.std(axis=-1,keepdims=True),1e-8)

def distance(x,pat):
    win=z(sliding_window_view(x,len(pat),axis=1)); return np.sqrt(np.mean((win-pat)**2,axis=-1)).min(axis=-1)

def shapelets(x,y,k=4):
    # Restricted candidate search, inspired by shapelet transform, not exact STC.
    # Rank by absolute point-biserial correlation on inner training only.
    rng=np.random.default_rng(42); candidates=[]
    for length in [3,5,8]:
        pool=z(sliding_window_view(x,length,axis=1)).reshape(-1,length)
        for i in rng.choice(len(pool),min(40,len(pool)),replace=False):
            pat=pool[i]; d=distance(x,pat)
            q=abs(np.corrcoef(d,y)[0,1]) if d.std()>1e-10 and np.std(y)>0 else 0
            candidates.append((float(np.nan_to_num(q)),pat.copy()))
    candidates.sort(key=lambda v:v[0],reverse=True)
    selected=[]
    for _,p in candidates:
        if not any(len(p)==len(q) and np.sqrt(np.mean((p-q)**2))<0.15 for q in selected): selected.append(p)
        if len(selected)==k: break
    return selected

def extra_shape(f, pats):
    x=f[[f'lag{i}' for i in range(10)]].to_numpy(float)
    return np.column_stack([distance(x,p) for p in pats]) if pats else np.empty((len(f),0))

def cut_fit(x):
    return np.quantile(x,[1/3,2/3],axis=0)

def disc(x,cuts):
    return ((x>cuts[0]).astype(np.int8)+(x>cuts[1]).astype(np.int8))

def rules_fit(x,y):
    # Enumerate 1-2 item patterns, calculate support, GR and stability across 4 chronological blocks.
    rules=[]; y=np.asarray(y,int); n=len(y); cls=[int((y==c).sum()) for c in (0,1)]
    if min(cls)==0: return rules
    blocks=np.empty(n,int)
    for b,idx in enumerate(np.array_split(np.arange(n),4)): blocks[idx]=b
    totals=np.bincount(blocks*2+y,minlength=8).reshape(4,2)
    for length in (1,2):
        for cols in combinations(range(x.shape[1]),length):
            code=x[:,cols[0]].astype(int)
            if length==2: code=code*3+x[:,cols[1]]
            k=3**length
            counts=np.bincount(y*k+code,minlength=2*k).reshape(2,k)
            bc=np.bincount((blocks*2+y)*k+code,minlength=8*k).reshape(4,2,k)
            supports=counts/np.array(cls)[:,None]
            bs=np.divide(bc,totals[:,:,None],out=np.zeros_like(bc,float),where=totals[:,:,None]>0)
            valid=(totals>0).all(axis=1)
            for c in (0,1):
                a,b=supports[c],supports[1-c]
                ok=(a>=.05)&(a>=1.5*b)
                stab=((bs[:,c,:]>=.05)&(bs[:,c,:]>=1.5*bs[:,1-c,:])&valid[:,None]).sum(axis=0)/4
                for j in np.flatnonzero(ok):
                    # w=support*GR/(1+GR), algebraic equivalent including zero opposite support.
                    w=a[j]*a[j]/(a[j]+b[j]); vals=(j,) if length==1 else (j//3,j%3)
                    rules.append((cols,vals,c,float(w),float(stab[j])))
    return rules

def raw_scores(x,rules,s):
    out=np.zeros((len(x),2)); hits=np.zeros(len(x),int)
    for cols,vals,c,w,st in rules:
        if st<s: continue
        m=x[:,cols[0]]==vals[0]
        if len(cols)==2: m=m&(x[:,cols[1]]==vals[1])
        out[m,c]+=w*st; hits[m]+=1
    return out,hits

def rule_scores(tr,yt,te,rules,s):
    a,_=raw_scores(tr,rules,s); b,hits=raw_scores(te,rules,s)
    scale=[]
    for c in (0,1):
        v=a[yt==c,c]; med=np.median(v) if len(v) else 0
        if med<=0: med=np.median(v[v>0]) if (v>0).any() else 1
        scale.append(med)
    return b/scale,hits

def predict(scores,hits,rf,major,margin):
    d=scores[:,1]-scores[:,0]; st=np.where(d==0,major,(d>0).astype(int))
    use=(hits>0)&(np.abs(d)>=margin)&(d!=0)
    return st,np.where(use,st,rf),use

def rf_model(x,y):
    return RandomForestClassifier(n_estimators=100,max_depth=6,min_samples_leaf=10,random_state=42,n_jobs=1).fit(x,y)

def experiment(train,test,columns,variant):
    if variant=='Recent504': train=train.tail(504)
    # Internal chronological split; labels must mature before the validation boundary.
    vstart=max(1,int(len(train)*.8)); val=train.iloc[vstart:]; inner=train.iloc[:vstart]
    if len(val): inner=inner[inner.end<val.index[0]]
    if len(inner)<2: inner=train.iloc[:max(1,len(train)//2)]
    # In pilot if inner is too small, do not select parameters using the outer test.
    tune=len(inner)>=8 and len(val)>=2 and inner.end.max()<val.index[0] and val.y.nunique()==2 and inner.y.nunique()==2
    xs=train[columns].to_numpy(float); xt=test[columns].to_numpy(float); yi=train.y.to_numpy(int); yv=val.y.to_numpy(int)
    # Fix all shapelets from pre-validation history; use same transform in refit.
    pats=[]
    if variant in ('Shapelet','NewsShapelet'):
        pats=shapelets(inner[[f'lag{i}' for i in range(10)]].to_numpy(float),inner.y.to_numpy(int))
        xs=np.column_stack([xs,extra_shape(train,pats)]); xt=np.column_stack([xt,extra_shape(test,pats)])
    inner_ix=train.index.get_indexer(inner.index); val_ix=train.index.get_indexer(val.index)
    cuts=cut_fit(xs[inner_ix[:max(1,int(len(inner_ix)*.4))]])
    ds=disc(xs,cuts); dt=disc(xt,cuts); stab,margin=.5,.5; guarded=False
    if tune:
        a,b=ds[inner_ix],ds[val_ix]; y=yi[inner_ix]; rf=rf_model(xs[inner_ix],y).predict(xs[val_ix]); rules=rules_fit(a,y); major=int(y.mean()>.5)
        choices=[]
        for s in [.5,.75,1.]:
            scores,hits=rule_scores(a,y,b,rules,s)
            for m in [.25,.5,1.]:
                _,p,use=predict(scores,hits,rf,major,m); choices.append((ba(yv,p),s,m))
        # Higher stability and larger margin win exact ties, a predeclared conservative convention.
        best_ba,stab,margin=max(choices)
        # RF-only is a genuine comparator. Switch on the pattern router only if
        # the inner validation has >=10 routed observations, both target classes,
        # and a predeclared >=1 percentage point whole-validation BA advantage.
        scores,hits=rule_scores(a,y,b,rules,stab)
        _,_,uv=predict(scores,hits,rf,major,margin)
        guarded=bool(uv.sum()>=10 and len(np.unique(yv[uv]))==2 and best_ba>=ba(yv,rf)+.01)
    rules=rules_fit(ds,yi); scores,hits=rule_scores(ds,yi,dt,rules,stab)
    rf=rf_model(xs,yi).predict(xt); major=int(yi.mean()>.5)
    stable,hybrid,use=predict(scores,hits,rf,major,margin)
    return dict(rf=rf,stable=stable,hybrid=hybrid,use=use,guard=np.where(guarded,hybrid,rf),guard_use=use & guarded,major=np.full(len(test),major),hits=hits,stability=stab,margin=margin,rule_count=sum(r[-1]>=stab for r in rules),n_train=len(train),tuned=tune,guard_enabled=guarded,selected_rules=[r for r in rules if r[-1]>=stab],shapelets=pats,feature_names=columns+[f'ShapeletDist{i+1}' for i in range(len(pats))])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',required=True); p.add_argument('--news'); p.add_argument('--news-start'); p.add_argument('--news-end'); p.add_argument('--pilot',action='store_true'); p.add_argument('--tickers',default='2330,2317,2454',help='Comma-separated ticker IDs'); args=p.parse_args()
    if args.news and not(args.news_start and args.news_end): p.error('news requires attested archive start and end dates')
    if args.news and pd.Timestamp(args.news_start)>pd.Timestamp(args.news_end): p.error('news-start must not exceed news-end')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); prices=load(args.data); rows=[]; predictions=[]; rule_records=[]; shapelet_records=[]; data_records=[]
    for ticker in TICKERS[:3]:
        if ticker not in prices or ticker not in args.tickers.split(','): continue
        stock=prices[ticker]; market=prices.get('TWII'); nf=news_features(args.news,ticker,stock.index,args.news_start,args.news_end) if args.news else None
        for h in [1,5]:
            f=build(stock,market,h,nf); groups=[(8,F8),(14,F14)]+([(19,F19)] if market is not None else [])
            # Full experiment uses same dates for 8/14/19, optional news and shapelets.
            common=groups[-1][1]+[f'lag{i}' for i in range(10)]+['y','end']+(NEWS if nf is not None else [])
            f=f.dropna(subset=common)
            data_records.append(dict(ticker=ticker,h=h,raw_clean_rows=len(stock),common_rows=len(f),first_date=str(f.index.min()),last_date=str(f.index.max()),news_days=int((f.NewsCount>0).sum()) if nf is not None else np.nan,news_count=int(f.NewsCount.sum()) if nf is not None else np.nan))
            if len(f)<(18 if args.pilot else 150): print('SKIP',ticker,h,len(f)); continue
            start=int(len(f)*.45); splits=np.array_split(np.arange(start,len(f)),4)
            for nftr,cols in groups:
                for fold,ix in enumerate(splits,1):
                    if not len(ix): continue
                    test=f.iloc[ix]; train=f.iloc[:ix[0]]; train=train[train.end<test.index[0]]
                    if len(train)<4: continue
                    y=test.y.to_numpy(int)
                    for variant in ['Base','Shapelet','Recent504']+(['News','NewsShapelet'] if nf is not None else []):
                        c=cols+NEWS if variant in ('News','NewsShapelet') else cols
                        result=experiment(train,test,c,variant)
                        methods={'Majority':result['major'],'RF':result['rf'],'StableCAEP':result['stable'],'Hybrid':result['hybrid'],'Hybrid_Guarded':result['guard']} if variant=='Base' else {f'RF_{variant}':result['rf'],f'Hybrid_{variant}':result['hybrid']}
                        for ri,(ids,vals,target,w,st) in enumerate(result['selected_rules']):
                            rule_records.append(dict(ticker=ticker,h=h,features=nftr,fold=fold,variant=variant,pattern=' & '.join(f'{result["feature_names"][i]}=bin{v}' for i,v in zip(ids,vals)),target=target,base_weight=w,stability=st,stable_weight=w*st))
                        for si,pat in enumerate(result['shapelets'],1):
                            shapelet_records.append(dict(ticker=ticker,h=h,features=nftr,fold=fold,variant=variant,shapelet=f'ShapeletDist{si}',length=len(pat),normalized_returns=';'.join(map(str,pat))))
                        for name,pred in methods.items():
                            use=result['guard_use'] if name=='Hybrid_Guarded' else (result['use'] if 'Hybrid' in name else np.zeros(len(test),bool))
                            rows.append(dict(ticker=ticker,h=h,features=nftr,fold=fold,method=name,**score_metrics(y,pred),caep_usage=float(use.mean()) if 'Hybrid' in name else np.nan,pattern_coverage=float((result['hits']>0).mean()) if ('CAEP' in name or 'Hybrid' in name) else np.nan,train_n=result['n_train'],rules=result['rule_count'],stability=result['stability'],margin=result['margin'],tuned=result['tuned'],guard_enabled=result['guard_enabled'] if name=='Hybrid_Guarded' else np.nan,start=str(test.index[0].date()),end=str(test.index[-1].date())))
                            predictions.extend(dict(ticker=ticker,h=h,features=nftr,fold=fold,method=name,date=str(d.date()),y=int(a),pred=int(b),used_caep=int(u)) for d,a,b,u in zip(test.index,y,pred,use))
            print('Done',ticker,h,'common rows',len(f),flush=True)
    if not rows: raise RuntimeError('No eligible samples')
    df=pd.DataFrame(rows); pred=pd.DataFrame(predictions); summary=[]
    for key,g in pred.groupby(['ticker','h','features','method']):
        summary.append(dict(zip(['ticker','h','features','method'],key),**score_metrics(g.y,g.pred),caep_usage=g.used_caep.mean() if 'Hybrid' in key[-1] else np.nan))
    summary=pd.DataFrame(summary); df.to_csv(out/'fold_metrics.csv',index=False); pred.to_csv(out/'predictions.csv',index=False); summary.to_csv(out/'summary.csv',index=False)
    pd.DataFrame(data_records).to_csv(out/'data_summary.csv',index=False); pd.DataFrame(rule_records).to_csv(out/'stable_rules.csv',index=False); pd.DataFrame(shapelet_records).to_csv(out/'shapelets.csv',index=False)
    avg=summary.groupby('method')[['accuracy','BA','macro_f1','caep_usage']].mean(); avg.to_csv(out/'method_mean.csv'); print(avg.round(4).to_string())

if __name__=='__main__': main()
