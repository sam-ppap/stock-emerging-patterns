"""V8.2 exploratory matched-date experiment: cumulative overseas return between Taiwan close and next pre-open."""
import argparse, tempfile, zipfile
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from v76_research import load,cut_fit,disc,rules_fit,rule_scores
from v78_research import read_external,make_frame,local_time,scores
from v81_chip import chip_features
T=['2330','2317','2454']
def predict(tr,te,cols,kind,window=0):
    if window:tr=tr.iloc[-window:]
    x=tr[cols].to_numpy(float);z=te[cols].to_numpy(float);y=tr.y.to_numpy(int)
    if kind=='LR':m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=42))
    elif kind=='HGB':m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=30,l2_regularization=5,learning_rate=.05,random_state=42)
    else:
        cuts=cut_fit(x[:int(.4*len(x))]);a,b=disc(x,cuts),disc(z,cuts);s,h=rule_scores(a,y,b,rules_fit(a,y),.5);dif=s[:,1]-s[:,0];q=(dif>0).astype(float);q[dif==0]=float(y.mean()>.5);return q
    m.fit(x,y);return m.predict_proba(z)[:,1]
def run(snapshot,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];choices=[];audit=[]
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(snapshot) as z:z.extractall(tmp)
        root=Path(tmp);prices=load(root/'tw_prices');ext=read_external(root/'external_prices')
        for t in T:
            f,g=make_frame(prices[t],prices['TWII'],ext,1);base=g['Pre_US'];chip=root/'chip_data'
            i,m=chip_features(prices[t],pd.read_csv(chip/f'{t}_institution.csv'),pd.read_csv(chip/f'{t}_margin.csv'));chips=list(i.columns)+list(m.columns);f=f.join(i).join(m).dropna(subset=base+chips).copy()
            post=local_time(f.index,'Asia/Taipei',13,45);pre=local_time(f.next_date,'Asia/Taipei',8,45);ov=[]
            for name,d in ext.items():
                times=pd.DatetimeIndex(d.available).asi8;i=np.searchsorted(times,post.asi8,side='right')-1;j=np.searchsorted(times,pre.asi8,side='right')-1
                assert (i>=0).all() and (j>=i).all() and (times[j]<=pre.asi8).all() and (times[i]<=post.asi8).all()
                c=d.close.to_numpy();k=f'overnight_{name}';f[k]=np.log(c[j]/c[i]);ov.append(k);k=f'fresh_{name}';f[k]=j-i;ov.append(k)
                audit.append(dict(ticker=t,market=name,n=len(f),no_new=int((j==i).sum()),multiple_sessions=int((j-i>1).sum())))
            peer=[]
            for other in T:
                if other==t:continue
                for h in [1,5]:
                    k=f'peer_{other}_r{h}';f[k]=prices[other].close.pct_change(h).reindex(f.index).ffill().fillna(0);peer.append(k)
            for name in ['TSM','SOX','NASDAQ','SPY']:
                k=f'rel_{name}_5';f[k]=f[f'pre_{name}_r5']-f.Return5;peer.append(k)
            groups={'Base29':base,'OvernightOnly':ov+[k for k in base if k.startswith('pre_')],'BaseOvernight':base+ov,'OvernightChip':base+ov+chips,'CrossMarketPeer':base+ov+peer}
            for fold,idx in enumerate(np.array_split(np.arange(int(.45*len(f)),len(f)),4),1):
                te=f.iloc[idx];tr=f.iloc[:idx[0]];tr=tr[tr.end<te.index[0]];split=int(.8*len(tr));va=tr.iloc[split:];it=tr.iloc[:split];it=it[it.end<va.index[0]];assert it.end.max()<va.index[0] and tr.end.max()<te.index[0]
                iv={};tv={}
                for name,cols in groups.items():
                    for kind,w in [('LR',0),('LR',504),('HGB',0)]:
                        k=f'{name}_{kind}'+('_504' if w else '');iv[k]=predict(it,va,cols,kind,w);tv[k]=predict(tr,te,cols,kind,w)
                for part in ['BaseOvernight','CrossMarketPeer']:
                    k='CAEP_'+part;iv[k]=predict(it,va,groups[part],'CAEP');tv[k]=predict(tr,te,groups[part],'CAEP')
                for pp,dd in [(iv,va),(tv,te)]:
                    pp['ADR_sign']=(dd.pre_TSM_r1>0).astype(float).to_numpy();pp['ADR_overnight_sign']=(dd.overnight_TSM>0).astype(float).to_numpy();pp['OvernightEnsemble']=np.mean([pp[k] for k in ['OvernightOnly_LR','BaseOvernight_LR','CrossMarketPeer_LR','BaseOvernight_HGB']],axis=0)
                names=[k for k in iv if not k.startswith(('CAEP','ADR'))];best=max(names,key=lambda k:(scores(va.y,(iv[k]>.5).astype(int))['BA'],k));pred={k:(v>.5).astype(int) for k,v in tv.items()};pred['InnerSelectedFull']=pred[best];opts=[]
                for k in names:
                    for threshold in [.50,.52,.55,.58,.60,.62,.65,.70,.75,.80]:
                        v=iv[k];a=np.where(np.maximum(v,1-v)>=threshold,(v>.5).astype(int),-1);q=scores(va.y,a)
                        if q['n_pred']>=60 and q['accuracy']>=.70 and q['BA']>=.65:opts.append((q['coverage'],q['BA'],q['accuracy'],k,threshold))
                pred['InnerSelected70']=np.full(len(te),-1,int);selected=None
                if opts:
                    cov,ba,acc,k,threshold=max(opts);v=tv[k];pred['InnerSelected70']=np.where(np.maximum(v,1-v)>=threshold,(v>.5).astype(int),-1);selected=(k,threshold,cov,ba,acc)
                v=sum(pred[k] for k in ['OvernightOnly_LR','BaseOvernight_LR','BaseOvernight_HGB','CAEP_BaseOvernight','ADR_sign'])
                for n in [4,5]:pred[f'NewAgree{n}of5']=np.where(v>=n,1,np.where(v<=5-n,0,-1))
                choices.append(dict(ticker=t,fold=fold,full_choice=best,selective_choice=str(selected),train_n=len(tr),valid_n=len(va),test_n=len(te)))
                for k,p in pred.items():rows.extend(dict(ticker=t,fold=fold,date=date,method=k,actual=int(y),prediction=int(a)) for date,y,a in zip(te.index,te.y,p))
                print(t,fold,best,selected,flush=True)
    p=pd.DataFrame(rows);p.to_csv(out/'predictions.csv',index=False);pd.DataFrame(choices).to_csv(out/'choices.csv',index=False);pd.DataFrame(audit).to_csv(out/'session_audit.csv',index=False)
    for name,q,keys in [('summary',p,['ticker','method']),('pooled',p,['method']),('summary_folds_2_4',p[p.fold>=2],['ticker','method']),('pooled_folds_2_4',p[p.fold>=2],['method']),('fold_metrics',p,['ticker','fold','method'])]:
        pd.DataFrame([dict(zip(keys,k if isinstance(k,tuple) else (k,)),**scores(g.actual,g.prediction)) for k,g in q.groupby(keys)]).to_csv(out/f'{name}.csv',index=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--snapshot',required=True);a.add_argument('--out',required=True);x=a.parse_args();run(x.snapshot,x.out)
