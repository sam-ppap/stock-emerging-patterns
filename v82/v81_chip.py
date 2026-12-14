"""V8.1 proposed pre-open matched-date chip-data experiment. No formal results bundled.
Historical revised daily data are not point-in-time archives; lag by one extra TW session.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from v76_research import load
from v78_research import read_external, make_frame, fit, choose, scores

TICKERS=['2330','2317','2454']
API='https://api.finmindtrade.com/api/v4/data'
DATASETS={'institution':'TaiwanStockInstitutionalInvestorsBuySell','margin':'TaiwanStockMarginPurchaseShortSale'}

def fetch_chip(ticker,start,end,folder,token=''):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    start=pd.Timestamp(start);end=pd.Timestamp(end)
    for name,dataset in DATASETS.items():
        path=folder/f'{ticker}_{name}.csv'; chunks=[]
        # Year slices avoid relying on undocumented long-response row caps.
        for year in range(start.year,end.year+1):
            lo=max(start,pd.Timestamp(f'{year}-01-01'));hi=min(end,pd.Timestamp(f'{year}-12-31'))
            params=dict(dataset=dataset,data_id=ticker,start_date=lo.date().isoformat(),end_date=hi.date().isoformat())
            r=requests.get(API,params=params,headers={'Authorization':f'Bearer {token}'} if token else {},timeout=90)
            if r.status_code!=200:raise RuntimeError(f'FinMind {ticker} {dataset} {year} HTTP {r.status_code}; check access/token/quota. No data fabricated.')
            body=r.json()
            if body.get('status')!=200 or not body.get('data'):raise RuntimeError(f'FinMind {ticker} {dataset} {year}: no successful nonempty response; check token/coverage.')
            q=pd.DataFrame(body['data']);q['date']=pd.to_datetime(q.date,errors='raise').dt.normalize()
            if not q.date.between(lo,hi).all() or not q.stock_id.astype(str).eq(ticker).all():raise ValueError('Returned dates or ticker inconsistent with query')
            chunks.append(q)
        pd.concat(chunks,ignore_index=True).to_csv(path,index=False)
        print(ticker,name,sum(len(x) for x in chunks),flush=True)

def chip_features(stock,institution,margin):
    ix=stock.index
    i=institution.copy();m=margin.copy()
    for d in [i,m]:d['date']=pd.to_datetime(d.date,errors='raise').dt.normalize()
    if i.duplicated(['date','name']).any() or m.date.duplicated().any():raise ValueError('Duplicate daily chip rows; inspect source')
    for col in ['buy','sell']:i[col]=pd.to_numeric(i[col],errors='raise')
    if (i[['buy','sell']]<0).any().any():raise ValueError('Negative buy/sell amounts')
    buy=i.pivot(index='date',columns='name',values='buy').reindex(ix);sell=i.pivot(index='date',columns='name',values='sell').reindex(ix)
    group={'Foreign':['Foreign_Investor'],'Trust':['Investment_Trust'],'Dealer':['Dealer_self','Dealer_Hedging']}
    a=pd.DataFrame(index=ix);b=pd.DataFrame(index=ix)
    for name,cols in group.items():
        if not set(cols).issubset(buy.columns):raise ValueError(f'Missing institution type {cols}; inspect source')
        buys=buy[cols].sum(axis=1,min_count=len(cols));sells=sell[cols].sum(axis=1,min_count=len(cols));net=buys-sells;gross=buys+sells
        a[f'{name}_net_intensity']=(net/(gross+1))
        a[f'{name}_net_intensity5']=net.rolling(5).sum()/(gross.rolling(5).sum()+1)
    m=m.set_index('date').reindex(ix)
    for name,col in [('Margin','MarginPurchaseTodayBalance'),('Short','ShortSaleTodayBalance')]:
        v=pd.to_numeric(m[col],errors='raise')
        if (v<0).any():raise ValueError('Negative balances')
        log=np.log1p(v);b[f'{name}_balance_change1']=log.diff();b[f'{name}_balance_change5']=log.diff(5)
    b['ShortMarginLogRatio']=np.log1p(pd.to_numeric(m.ShortSaleTodayBalance))-np.log1p(pd.to_numeric(m.MarginPurchaseTodayBalance))
    # Anchor t is yesterday at prediction 08:45 on t+1. Use chip data <= t-1.
    # No same-day fill from missing rows; no imputation of missing investor records.
    return a.shift(1),b.shift(1)

def run(data,external,chip,out,min_n=500):
    prices=load(data);ext=read_external(external);out=Path(out);out.mkdir(parents=True,exist_ok=True);chip=Path(chip)
    results=[];audit=[];choices=[];sizes=[]
    for t in TICKERS:
        if t not in prices or 'TWII' not in prices:raise ValueError('Missing full Taiwan stock/index history')
        i=pd.read_csv(chip/f'{t}_institution.csv',dtype={'stock_id':str});m=pd.read_csv(chip/f'{t}_margin.csv',dtype={'stock_id':str})
        assert i.stock_id.eq(t).all() and m.stock_id.eq(t).all()
        inst,mar=chip_features(prices[t],i,m)
        f,g=make_frame(prices[t],prices['TWII'],ext,1)
        base=g['Pre_US'];allf=f.join(inst).join(mar)
        ic=list(inst.columns);mc=list(mar.columns)
        groups={'Base_Pre_US':base,'Institution':base+ic,'Margin':base+mc,'AllChip':base+ic+mc}
        common=allf.dropna(subset=base+ic+mc).copy()
        sizes.append(dict(ticker=t,n_base=len(f),n_common=len(common),common_fraction=len(common)/len(f),first=common.index.min(),last=common.index.max()))
        if len(common)<min_n or len(common)<.8*len(f):raise ValueError(f'{t}: insufficient common coverage {len(common)}/{len(f)}; inspect missing chip data')
        # Keep original base-data chronological boundaries; common dates shared by all groups.
        idxs=np.array_split(np.arange(int(.45*len(f)),len(f)),4)
        for fold,idx in enumerate(idxs,1):
            lo,hi=f.index[idx[0]],f.index[idx[-1]];te=common.loc[lo:hi];tr=common.loc[common.index<lo];tr=tr[tr.end<lo]
            if len(te)<30 or len(tr)<100:raise ValueError('Insufficient fold size')
            k=int(.8*len(tr));va=tr.iloc[k:];it=tr.iloc[:k];it=it[it.end<va.index[0]]
            assert it.end.max()<va.index.min() and tr.end.max()<te.index.min()
            # Actual source timestamps absent for historical chip rows, so audit conservative source session date only.
            src=prices[t].index.to_series().shift(1).reindex(te.index);assert (src<te.index.to_series()).all()
            for dt,sd,nd in zip(te.index,src,te.next_date):audit.append(dict(ticker=t,fold=fold,anchor=dt,chip_source_session=sd,target_session=nd,train_last_label=tr.end.max()))
            for name,cols in groups.items():
                ps=fit(tr,te,cols);ip=fit(it,va,cols);p={x:(v>.5).astype(int) for x,v in ps.items()};p['ADR_sign']=(te.pre_TSM_r1>0).astype(int).to_numpy()
                votes=np.sum([p[x] for x in ['LR','GB','RF','Stable_CAEP','ADR_sign']],axis=0)
                for n in [4,5]:p[f'Agree{n}of5']=np.where(votes>=n,1,np.where(votes<=5-n,0,-1))
                v=np.sum([p[x] for x in ['LR','GB','RF']],axis=0);p['Agree3of3']=np.where(v==3,1,np.where(v==0,0,-1))
                c=choose(va.y.to_numpy(int),ip);p['Selective70']=np.full(len(te),-1,int)
                if c:
                    model,threshold,cov,ba,acc=c;q=ps[model];mask=np.maximum(q,1-q)>=threshold;p['Selective70'][mask]=(q[mask]>.5).astype(int)
                    choices.append(dict(ticker=t,group=name,fold=fold,model=model,threshold=threshold,validation_accuracy=acc,validation_BA=ba,validation_coverage=cov))
                for method,pred in p.items():
                    for dt,y,pv in zip(te.index,te.y,pred):results.append(dict(ticker=t,group=name,fold=fold,date=dt,method=method,actual=int(y),prediction=int(pv)))
            print(t,fold,len(tr),len(te),flush=True)
    p=pd.DataFrame(results)
    assert not p.duplicated(['ticker','group','date','method']).any()
    def summarize(keys):return pd.DataFrame([dict(zip(keys,key if isinstance(key,tuple) else (key,)),**scores(g.actual,g.prediction)) for key,g in p.groupby(keys)])
    summary=summarize(['ticker','group','method']);pooled=summarize(['group','method']);folds=summarize(['ticker','fold','group','method'])
    # Verify same dates and actual labels in baseline and treatment. Compare full-coverage predictions directly;
    # selection results have potentially different covered subsets.
    for _,g in p.groupby(['ticker','method']):assert g.groupby('group').date.nunique().nunique()==1
    for name,q in [('predictions',p),('summary',summary),('pooled',pooled),('fold_metrics',folds),('chip_date_audit',pd.DataFrame(audit)),('data_summary',pd.DataFrame(sizes)),('selective_choices',pd.DataFrame(choices))]:q.to_csv(out/f'{name}.csv',index=False)
    return pooled
