"""V7.8 external US closes, as-of joins, chronological ablations.
Not original V7.5 code. Postclose is original task; preopen/open-update separate timing.
All metrics on same dates per stock/horizon; 70% is a target, not a guarantee.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from v76_research import load, build, F14, F19, cut_fit, disc, rules_fit, rule_scores

SEED=42

def local_time(dates, zone, hours, minutes):
    return (pd.DatetimeIndex(dates).normalize()+pd.Timedelta(hours=hours,minutes=minutes)).tz_localize(zone).tz_convert('UTC')

def read_external(folder):
    out={}
    for p in sorted(Path(folder).glob('*.csv')):
        d=pd.read_csv(p); d.columns=d.columns.str.strip().str.lower()
        if not {'date','close'}.issubset(d): raise ValueError(f'{p}: requires Date,Close (daily US session dates)')
        d['date']=pd.to_datetime(d.date,errors='raise')
        if d.date.dt.tz is not None or not (d.date==d.date.dt.normalize()).all(): raise ValueError('use naive US exchange session dates, daily only')
        d['close']=pd.to_numeric(d.close,errors='raise'); d=d.sort_values('date')
        if d.date.duplicated().any() or (d.close<=0).any() or d.close.isna().any(): raise ValueError(f'bad data: {p}')
        d=d.set_index('date'); d['r1']=d.close.pct_change(); d['r5']=d.close.pct_change(5)
        # NYSE/Nasdaq regular close <=16:00 America/New_York; 17:00 conservative availability.
        # Do NOT supply FX/24h instruments, whose daily close convention is different.
        d['available']=local_time(d.index,'America/New_York',17,0)
        out[p.stem]=d
    if not out: raise ValueError('no external CSVs')
    return out

def external_asof(d, cut, index):
    left=pd.DataFrame({'cut':cut,'anchor':index}).sort_values('cut')
    right=d[['available','r1','r5']].sort_values('available')
    a=pd.merge_asof(left,right,left_on='cut',right_on='available',direction='backward',tolerance=pd.Timedelta(days=5))
    assert ((a.available<=a.cut)|a.available.isna()).all()
    return a.set_index('anchor').reindex(index)

def make_frame(stock, market, ext, h):
    f=build(stock,market,h)
    base=F19 if market is not None else F14
    f['next_date']=stock.index.to_series().shift(-1)
    f=f.dropna(subset=['next_date','end','y']).copy()
    post=local_time(f.index,'Asia/Taipei',13,45)
    pre=local_time(f.next_date,'Asia/Taipei',8,45)
    assert (pre>post).all()
    cols={'post':[],'pre':[]}
    for name,d in ext.items():
        for phase,cut in [('post',post),('pre',pre)]:
            a=external_asof(d,cut,f.index)
            for x in ['r1','r5']:
                k=f'{phase}_{name}_{x}'; f[k]=a[x]; cols[phase].append(k)
            f[f'{phase}_{name}_available']=a.available
    # Gap is NOT available pre-open. Only in separate after-opening update.
    f['next_open_gap']=stock.open.shift(-1)/stock.close-1
    # same outcome C(t+h)>C(t), even when prediction time is delayed
    groups={'Tech':base,'Post_US':base+cols['post'],'Pre_US':base+cols['pre'], 'OpenUpdate_US':base+cols['pre']+['next_open_gap']}
    f=f.replace([np.inf,-np.inf],np.nan).dropna(subset=list(dict.fromkeys(sum(groups.values(),[]))))
    return f,groups

def ba(y,p): return balanced_accuracy_score(y,p) if len(np.unique(y))==2 else np.nan

def scores(y,p):
    y=np.asarray(y,int); p=np.asarray(p,int); m=p>=0; n=int(m.sum())
    if not n: return dict(n=len(y),n_pred=0,correct=0,coverage=0,accuracy=np.nan,BA=np.nan,macro_f1=np.nan,recall_up=np.nan,recall_notup=np.nan)
    a,b=y[m],p[m]
    return dict(n=len(y),n_pred=n,correct=int((a==b).sum()),coverage=n/len(y),accuracy=accuracy_score(a,b),BA=ba(a,b),macro_f1=f1_score(a,b,labels=[0,1],average='macro',zero_division=0),recall_up=recall_score(a,b,zero_division=0) if (a==1).any() else np.nan,recall_notup=recall_score(a,b,pos_label=0,zero_division=0) if (a==0).any() else np.nan)

def fit(train,test,cols):
    x=train[cols].to_numpy(float); z=test[cols].to_numpy(float); y=train.y.to_numpy(int)
    major=int(y.mean()>.5); n=len(y); leaf=max(2,min(10,n//12))
    out={'Majority':np.full(len(z),major,dtype=float)}
    if len(np.unique(y))<2: return out
    models={'LR':make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=SEED)),
            'GB':GradientBoostingClassifier(n_estimators=80,max_depth=2,min_samples_leaf=leaf,learning_rate=.03,random_state=SEED),
            'RF':RandomForestClassifier(n_estimators=100,max_depth=6,min_samples_leaf=10,n_jobs=1,random_state=SEED)}
    for name,m in models.items():
        m.fit(x,y); out[name]=m.predict_proba(z)[:,list(m.classes_).index(1)]
    out['Ensemble']=np.mean([out[k] for k in ['LR','GB','RF']],axis=0)
    # Original V7.5-inspired 1-2 item stable EP rules; fixed parameters, not exact replication.
    cuts=cut_fit(x[:max(1,int(.4*n))]); a,b=disc(x,cuts),disc(z,cuts); rules=rules_fit(a,y)
    s,hits=rule_scores(a,y,b,rules,.5); dif=s[:,1]-s[:,0]
    q=(dif>0).astype(float); q[dif==0]=major
    out['Stable_CAEP']=q; out['Hybrid']=np.where((hits>0)&(np.abs(dif)>=.5)&(dif!=0),q,out['RF'])
    return out

def choose(y,probs):
    # Candidate scores only from probability-producing models. Not calibrated.
    choices=[]
    for name in ('LR','GB','RF','Ensemble'):
        if name not in probs: continue
        p=probs[name]; pred=(p>.5).astype(int); conf=np.maximum(p,1-p)
        for threshold in [.5,.55,.6,.65,.7,.75,.8,.85,.9]:
            mask=conf>=threshold
            if mask.sum()<30 or mask.mean()<.2 or len(np.unique(y[mask]))<2: continue
            a=accuracy_score(y[mask],pred[mask]); b=ba(y[mask],pred[mask])
            if a>=.7 and b>=.6: choices.append((mask.mean(),b,a,-threshold,name))
    if not choices: return None
    cov,b,a,neg,name=max(choices); return name,-neg,cov,b,a

def run(data,external,out,pilot=False):
    prices=load(data); ext=read_external(external); out=Path(out); out.mkdir(exist_ok=True,parents=True)
    preds=[]; foldrows=[]; sizes=[]; choices=[]; audits=[]; diagnostics=[]
    for ticker in ['2330','2317','2454']:
        if ticker not in prices: continue
        for h in [1,5]:
            f,groups=make_frame(prices[ticker],prices.get('TWII'),ext,h)
            sizes.append(dict(ticker=ticker,h=h,n=len(f),first=str(f.index.min()),last=str(f.index.max()),external='+'.join(ext),pilot=pilot))
            if len(f)<(18 if pilot else 250): continue
            # Same dates across protocols. Chronological outer folds, never optimize on outer results.
            first=int(.45*len(f)); segments=np.array_split(np.arange(first,len(f)),4)
            for k,idx in enumerate(segments,1):
                if not len(idx): continue
                te=f.iloc[idx]; tr=f.iloc[:idx[0]]; tr=tr[tr.end<te.index[0]]
                if len(tr)<4 or tr.y.nunique()<2: continue
                # Audit actual source timestamps for both information cutoffs.
                for date,row in te.iterrows():
                    audit=dict(ticker=ticker,h=h,fold=k,anchor=str(date.date()),next_session=str(row.next_date.date()),label_end=str(row.end.date()),post_cut=str(local_time([date],'Asia/Taipei',13,45)[0]),pre_cut=str(local_time([row.next_date],'Asia/Taipei',8,45)[0]))
                    for name in ext:
                        for phase in ['post','pre']:
                            audit[f'{phase}_{name}_available']=str(row[f'{phase}_{name}_available'])
                    audits.append(audit)
                if h==1:
                    stock=prices[ticker]
                    for date,row in te.iterrows():
                        nxt=row.next_date; opening=stock.at[nxt,'open']; ending=stock.at[nxt,'close']; yesterday=stock.at[date,'close']
                        diagnostics.append(dict(ticker=ticker,fold=k,anchor=date.date().isoformat(),next_session=nxt.date().isoformat(),previous_close=yesterday,opening_price=opening,ending_close=ending,gap_sign=int(opening>yesterday),close_to_close_actual=int(ending>yesterday),open_to_close_actual=int(ending>opening)))
                for group,cols in groups.items():
                    ps=fit(tr,te,cols); pred={name:(v>.5).astype(int) for name,v in ps.items()}
                    phase='post' if group=='Post_US' else 'pre'
                    if group!='Tech' and 'TSM' in ext: pred['ADR_sign']=(te[f'{phase}_TSM_r1']>0).astype(int).to_numpy()
                    if group=='OpenUpdate_US': pred['Gap_sign']=(te.next_open_gap>0).astype(int).to_numpy()
                    # Full model selection and abstention use inner validation only; pilot too short.
                    split=int(.8*len(tr)); va=tr.iloc[split:]; it=tr.iloc[:split]; it=it[it.end<va.index[0]]
                    chosen=None
                    if len(it)>=100 and len(va)>=50 and it.y.nunique()==2 and va.y.nunique()==2:
                        ip=fit(it,va,cols); chosen=choose(va.y.to_numpy(int),ip)
                        candidate=[(ba(va.y,(v>.5).astype(int)),name) for name,v in ip.items() if name in ('LR','GB','RF','Ensemble','Stable_CAEP','Hybrid')]
                        if candidate: pred['InnerSelected_Full']=pred[max(candidate)[1]]
                    else: pred['InnerSelected_Full']=pred['RF']
                    selected=np.full(len(te),-1,int)
                    if chosen:
                        name,threshold,cov,b,a=chosen; q=ps[name]; m=np.maximum(q,1-q)>=threshold; selected[m]=(q[m]>.5).astype(int)
                        choices.append(dict(ticker=ticker,h=h,fold=k,group=group,model=name,threshold=threshold,valid_accuracy=a,valid_BA=b,valid_coverage=cov))
                    pred['Selective70']=selected
                    for name,p in pred.items():
                        foldrows.append(dict(ticker=ticker,h=h,group=group,method=name,fold=k,train_n=len(tr),**scores(te.y,p)))
                        for date,actual,yp in zip(te.index,te.y,p):
                            preds.append(dict(ticker=ticker,h=h,group=group,method=name,fold=k,date=date.date().isoformat(),actual=int(actual),prediction=int(yp)))
    if not preds: raise ValueError('No valid outer predictions; check coverage or input history')
    p=pd.DataFrame(preds); folds=pd.DataFrame(foldrows); summary=[]
    for key,g in p.groupby(['ticker','h','group','method']):
        assert not g.date.duplicated().any()
        summary.append(dict(zip(['ticker','h','group','method'],key),folds=g.fold.nunique(),**scores(g.actual,g.prediction)))
    s=pd.DataFrame(summary); p.to_csv(out/'predictions.csv',index=False); folds.to_csv(out/'fold_metrics.csv',index=False); s.to_csv(out/'summary.csv',index=False)
    pd.DataFrame(sizes).to_csv(out/'data_summary.csv',index=False)
    pd.DataFrame(audits).to_csv(out/'timestamp_audit.csv',index=False)
    d=pd.DataFrame(diagnostics); d.to_csv(out/'open_gap_diagnostic.csv',index=False)
    if not d.empty:
        dr=[]
        for ticker,g in d.groupby('ticker'):
            for target in ['close_to_close_actual','open_to_close_actual']:
                dr.append(dict(ticker=ticker,target=target,method='Gap_sign',**scores(g[target],g.gap_sign)))
        pd.DataFrame(dr).to_csv(out/'open_gap_metrics.csv',index=False)
    pd.DataFrame(choices,columns=['ticker','h','fold','group','model','threshold','valid_accuracy','valid_BA','valid_coverage']).to_csv(out/'selective_choices.csv',index=False)
    # Average only complete scenarios; never interpret selective metrics as full coverage.
    means=s[s.folds==4].groupby(['group','method']).agg(scenarios=('accuracy','size'),n=('n','sum'),n_pred=('n_pred','sum'),coverage=('coverage','mean'),accuracy=('accuracy','mean'),BA=('BA','mean'),macro_f1=('macro_f1','mean')).reset_index()
    means.to_csv(out/'method_mean.csv',index=False)
    print(means.to_string(index=False,float_format=lambda x:f'{x:.4f}'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--external',required=True); ap.add_argument('--out',required=True); ap.add_argument('--pilot',action='store_true'); a=ap.parse_args(); run(a.data,a.external,a.out,a.pilot)
