"""V7.5 exploratory walk-forward stability and hybrid research."""
import argparse,json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score,accuracy_score,f1_score
import stock_v7_caep as old
SUPPORT,GROWTH=.05,1.5
THRESHOLDS=(.5,.75,1.)
MARGINS=(.25,.5,1.)
MODELS=('Majority','RF','CAEP','StableCAEP','Hybrid','SelectiveCAEP')
class StableMiner(old.Miner):
    def __init__(self,X,y,anchor,dates):
        self.features=list(X.columns);self.y=np.asarray(y,dtype=int);self.majority=int(self.y.mean()>.5);self.n=np.bincount(self.y,minlength=2)
        if not self.n.all():raise ValueError('two classes required')
        self.cuts={f:np.unique(anchor[f].quantile([1/3,2/3]).to_numpy()) for f in self.features}
        self.combos=[np.array(list(combinations(range(len(self.features)),k)),dtype=int) for k in (1,2)]
        self.train=self.codes(X);self.supports=self.get_support(np.arange(len(X)))
        blocks=np.array_split(np.arange(len(X)),4);passes=[np.zeros_like(p) for p in self.supports]
        for j,idx in enumerate(blocks):
            if j<3:idx=idx[np.asarray(dates.iloc[idx]<X.index[blocks[j+1][0]])]
            if len(np.unique(self.y[idx]))<2:continue
            for q,p in enumerate(self.get_support(idx)):passes[q]+=(p>=SUPPORT)&(p>=GROWTH*p[::-1])
        self.stability=[p/4 for p in passes];self.raw=self.weight(SUPPORT,GROWTH)
    def get_support(self,idx):
        yy=self.y[idx];ns=np.bincount(yy,minlength=2);out=[]
        for k,codes in enumerate(self.train,1):
            c=codes[:,idx];width=3**k;offset=np.arange(len(c))[:,None]*width
            out.append(np.stack([np.bincount((c[:,yy==v]+offset).ravel(),minlength=len(c)*width).reshape(-1,width)/ns[v] for v in (0,1)]))
        return out
    def set_mode(self,s=0):
        self.weights=[w*np.where(z>=s,z,0) if s else w.copy() for w,z in zip(self.raw,self.stability)]
        self.baseline=self.base(sum(self.inc(w,c)[0] for w,c in zip(self.weights,self.train)));return self
    def infer(self,X):
        raw=np.zeros((len(X),2));hits=np.zeros((len(X),2),int)
        for w,c in zip(self.weights,self.codes(X)):
            v,h=self.inc(w,c);raw+=v;hits+=h
        p,s,tie=self.predict(raw,self.baseline);return p,s[:,1]-s[:,0],hits.sum(axis=1),tie
    def rule_table(self):
        for w,p,s,comb in zip(self.weights,self.supports,self.stability,self.combos):
            for label,i,code in np.argwhere(w>0):
                a,b=p[label,i,code],p[1-label,i,code]
                yield dict(Class=int(label),Pattern=self.describe(comb[i],int(code)),Support=a,Growth=a/b if b else np.inf,Stability=s[label,i,code],Weight=w[label,i,code])
def score(y,p):
    y=np.asarray(y);p=np.asarray(p);hit=p>=0;yt,pt=y[hit],p[hit]
    return dict(N=len(y),Predicted=int(hit.sum()),Correct=int((yt==pt).sum()),PredictionCoverage=hit.mean(),Accuracy=accuracy_score(yt,pt) if hit.any() else np.nan,BalancedAccuracy=balanced_accuracy_score(yt,pt) if len(np.unique(yt))==2 else np.nan,MacroF1=f1_score(yt,pt,labels=[0,1],average='macro',zero_division=0) if hit.any() else np.nan,TP=int(((yt==1)&(pt==1)).sum()),TN=int(((yt==0)&(pt==0)).sum()),FP=int(((yt==0)&(pt==1)).sum()),FN=int(((yt==1)&(pt==0)).sum()))
def rf(X,y):return RandomForestClassifier(n_estimators=100,max_depth=6,min_samples_leaf=10,random_state=42,n_jobs=1).fit(X,y)
def run(data,output):
    old.DATA_ZIP=str(data);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Use empty output directory')
    market=old.download('^TWII');folds=[];choices=[];predictions=[];rules=[];cuts=[]
    for ticker in old.TICKERS:
        d=old.prepare(old.download(ticker),market).dropna(subset=old.F19+['Ret1','Ret5','Date5']);edges=np.linspace(int(len(d)*.45),len(d),5,dtype=int)
        for h in old.HORIZONS:
            target=f'Up{h}';dt=f'Date{h}'
            for n,features in old.SETS.items():
                print(ticker,h,n,flush=True)
                for fold,(a,b) in enumerate(zip(edges[:-1],edges[1:]),1):
                    te=d.iloc[a:b];fit=d.iloc[:a];fit=fit[fit.Date5<te.index[0]]
                    ix=int(len(fit)*.8);va=fit.iloc[ix:];tr=fit.iloc[:ix];tr=tr[tr.Date5<va.index[0]]
                    anchor=tr[features].iloc[:max(1,int(len(tr)*.4))]
                    assert tr.Date5.max()<va.index.min() and fit.Date5.max()<te.index.min()
                    ytr=tr[target].astype(int);yv=va[target].astype(int);yf=fit[target].astype(int);yt=te[target].astype(int).to_numpy()
                    if any(z.nunique()!=2 for z in (ytr,yv,yf)) or len(np.unique(yt))!=2:raise ValueError('fold lacks both classes')
                    m=StableMiner(tr[features],ytr,anchor,tr[dt]);pv_rf=rf(tr[features],ytr).predict(va[features]);grid=[]
                    for s in THRESHOLDS:
                        p,margin,hit,tie=m.set_mode(s).infer(va[features])
                        for g in MARGINS:
                            use=(hit>0)&~tie&(np.abs(margin)>=g);hybrid=np.where(use,p,pv_rf)
                            grid.append((balanced_accuracy_score(yv,hybrid),s,g,float(use.mean())))
                    _,s,g,_=max(grid,key=lambda q:(q[0],q[1],q[2]));meta=dict(Ticker=ticker,Horizon=h,Features=n,Fold=fold)
                    for ba,ss,gg,usage in grid:choices.append(dict(**meta,StabilityThreshold=ss,MarginThreshold=gg,ValidationBA=ba,ValidationUsage=usage,Selected=(ss==s and gg==g)))
                    model=StableMiner(fit[features],yf,anchor,fit[dt]);rawp,_,rawhit,_=model.set_mode().infer(te[features]);rawcount=sum(np.count_nonzero(w) for w in model.weights)
                    sp,margin,hit,tie=model.set_mode(s).infer(te[features]);stablecount=sum(np.count_nonzero(w) for w in model.weights);rp=rf(fit[features],yf).predict(te[features]);use=(hit>0)&~tie&(np.abs(margin)>=g)
                    pp={'Majority':np.full(len(te),model.majority),'RF':rp,'CAEP':rawp,'StableCAEP':sp,'Hybrid':np.where(use,sp,rp),'SelectiveCAEP':np.where(use,sp,-1)}
                    for name,p in pp.items():
                        folds.append(dict(**meta,Model=name,TrainEnd=str(fit.index.max().date()),TestStart=str(te.index.min().date()),TestEnd=str(te.index.max().date()),**score(yt,p),Rules=rawcount if name=='CAEP' else stablecount if name in ('StableCAEP','Hybrid','SelectiveCAEP') else np.nan,PatternCoverage=float((rawhit>0).mean()) if name=='CAEP' else float((hit>0).mean()) if name in ('StableCAEP','Hybrid','SelectiveCAEP') else np.nan,CAEPUsage=float(use.mean()) if name in ('Hybrid','SelectiveCAEP') else np.nan,FallbackRate=float((~use).mean()) if name=='Hybrid' else np.nan,StabilityThreshold=s,MarginThreshold=g))
                    for r in model.rule_table():rules.append(dict(**meta,**r))
                    for f,c in model.cuts.items():cuts.append(dict(**meta,Feature=f,Cuts=json.dumps(c.tolist())))
                    for i,date in enumerate(te.index):predictions.append(dict(**meta,Date=str(date.date()),TargetDate=str(te.iloc[i][dt].date()),Actual=int(yt[i]),**{k:int(v[i]) for k,v in pp.items()},RawHits=int(rawhit[i]),StableHits=int(hit[i]),StableMargin=float(margin[i]),UseCAEP=bool(use[i])))
    f=pd.DataFrame(folds);p=pd.DataFrame(predictions);f.to_csv(out/'v75_fold_metrics.csv',index=False);p.to_csv(out/'v75_predictions.csv',index=False)
    pd.DataFrame(choices).to_csv(out/'v75_validation_grid.csv',index=False);pd.DataFrame(rules,columns=['Ticker','Horizon','Features','Fold','Class','Pattern','Support','Growth','Stability','Weight']).to_csv(out/'v75_stable_rules.csv',index=False);pd.DataFrame(cuts).to_csv(out/'v75_cuts.csv',index=False)
    rows=[]
    for (t,h,n),df in p.groupby(['Ticker','Horizon','Features']):
        for m in MODELS:
            sub=f[(f.Ticker==t)&(f.Horizon==h)&(f.Features==n)&(f.Model==m)]
            rows.append(dict(Ticker=t,Horizon=h,Features=n,Model=m,**score(df.Actual,df[m]),MeanRules=sub.Rules.mean(),PatternCoverage=(df.RawHits>0).mean() if m=='CAEP' else (df.StableHits>0).mean() if m in ('StableCAEP','Hybrid','SelectiveCAEP') else np.nan,CAEPUsage=df.UseCAEP.mean() if m in ('Hybrid','SelectiveCAEP') else np.nan,FallbackRate=(~df.UseCAEP).mean() if m=='Hybrid' else np.nan))
    pd.DataFrame(rows).to_csv(out/'v75_summary.csv',index=False)
    assert len(f)==432 and len(rows)==108 and len(choices)==648
    assert not p.duplicated(['Ticker','Horizon','Features','Date']).any()
    assert (p.Hybrid==np.where(p.UseCAEP,p.StableCAEP,p.RF)).all()
    assert (p.SelectiveCAEP==np.where(p.UseCAEP,p.StableCAEP,-1)).all()
    (out/'v75_status.json').write_text(json.dumps(dict(complete=True,study='exploratory retrospective walk-forward; previously viewed history, not new holdout',fold_rows=len(f),summary_rows=len(rows),prediction_rows=len(p),support=SUPPORT,growth=GROWTH,max_length=2,thresholds=THRESHOLDS,margins=MARGINS),indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--output',default='v75_results');args=ap.parse_args();run(args.data,args.output)
