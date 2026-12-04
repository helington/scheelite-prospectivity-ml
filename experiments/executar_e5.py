"""E5: threshold selection on inner OOF scores only, for E3/E4 winners."""
import argparse, hashlib, json
from pathlib import Path
from caminhos import E3, E4, E5, code_hashes
from concurrent.futures import ProcessPoolExecutor, as_completed
from executar_e3 import X,y,df,outer,modelos,prep,fit_model,atomic,AMBIENTE,IDENTIDADE_DADOS,StratifiedKFold
from executar_e4 import OUTER,splits_for
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix

RULES=['original','F1','F2','orcamento30']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def choose(parts):
    # Macro average: each validation fold has equal weight, as in E3/E4.
    grid=np.unique(np.r_[0.,.5,1.,np.nextafter(1.,2.),*[s for _,s in parts]])
    f1=[];f2=[];rates=[]
    for yy,s in parts:
        pred=s[:,None]>=grid[None,:]; tp=(pred & (yy[:,None]==1)).sum(0); n=pred.sum(0); pos=yy.sum()
        f1.append(2*tp/(pos+n)); f2.append(5*tp/(4*pos+n));rates.append(n/len(yy))
    f1=np.mean(f1,axis=0);f2=np.mean(f2,axis=0);rates=np.mean(rates,axis=0)
    # Deterministic ties: prefer higher threshold (fewer investigations).
    a=np.lexsort((-grid,-f1))[0]; b=np.lexsort((-grid,-f2))[0]
    # Budget is a target, not a guaranteed cap in unseen regions; prefer <=30% internally.
    c=np.lexsort((-grid,np.abs(rates-.30),rates>.30))[0]
    return {rule:dict(threshold=float(grid[i]),inner_f1=float(f1[i]),inner_f2=float(f2[i]),inner_rate=float(rates[i])) for rule,i in [('F1',a),('F2',b),('orcamento30',c)]}

def run(task):
    protocol,name,fold,pid,params,out,previous=task
    path=Path(out)/f'{protocol}_{name}_f{fold:02d}.json'
    if path.exists():
        r=json.loads(path.read_text()); assert len(r['metrics'])==4 and len(r['predictions'])==len(previous)*4; return path.name
    tr,te=(outer if protocol=='E3' else OUTER)[fold]
    splits=([(tr[a],tr[b]) for a,b in StratifiedKFold(n_splits=5,shuffle=True,random_state=42+fold).split(X.iloc[tr],y.iloc[tr])] if protocol=='E3' else splits_for(fold))
    parts=[]; internal=[]; original=[]
    for i,(a,b) in enumerate(splits):
        assert not set(a)&set(b) and not set(te)&(set(a)|set(b))
        aa,bb,yt,yv=prep(pid,a,b); pr,s,_,_=fit_model(name,params,aa,bb,yt,yv)
        assert np.isfinite(s).all() and ((s>=0)&(s<=1)).all()
        parts.append((yv,s)); original.append((yv,pr)); internal.extend(dict(inner=i,row=int(j),y=int(v),score=float(q),pred=int(p)) for j,v,q,p in zip(b,yv,s,pr))
    assert sorted(r['row'] for r in internal)==sorted(tr.tolist())
    choices=choose(parts)
    # Use recorded outer predictions, unchanged, to isolate threshold effect and avoid a second fit.
    # Inner fits must be run in the same environment as E3/E4 for comparability.
    prev=pd.DataFrame(previous).set_index('row').loc[te]; yy=y.iloc[te].to_numpy(); assert np.array_equal(prev.y.to_numpy(),yy)
    s=prev.score.to_numpy(); assert np.isfinite(s).all() and ((s>=0)&(s<=1)).all()
    # Refit once to detect numerical/model-version drift before combining inner and saved outer scores.
    aa,bb,yt,yv=prep(pid,tr,te); pr,check,_,_=fit_model(name,params,aa,bb,yt,yv)
    if not np.allclose(check,s,rtol=1e-5,atol=1e-7) or not np.array_equal(pr,prev.pred.to_numpy()):
        raise RuntimeError(f'{protocol} {name} fold {fold}: escores externos não reproduzidos; confira ambiente e versões originais (max diff {np.max(np.abs(check-s)):.6g}).')
    def stats(v,p):
        tn,fp,fn,tp=map(int,confusion_matrix(v,p,labels=[0,1]).ravel()); n=len(v); pos=tp+fn; sel=tp+fp
        return dict(tn=tn,fp=fp,fn=fn,tp=tp,f1=2*tp/(pos+sel) if pos+sel else 0.,f2=5*tp/(4*pos+sel) if 4*pos+sel else 0.,precisao=tp/sel if sel else 0.,revocacao=tp/pos if pos else 0.,acuracia=(tp+tn)/n,taxa_indicacao=sel/n)
    orig=[stats(v,p) for v,p in original]; choices['original']=dict(threshold=None,inner_f1=float(np.mean([r['f1'] for r in orig])),inner_f2=float(np.mean([r['f2'] for r in orig])),inner_rate=float(np.mean([r['taxa_indicacao'] for r in orig])))
    metrics=[];preds=[]
    for rule in RULES:
        c=choices[rule]; p=prev.pred.to_numpy() if rule=='original' else (s>=c['threshold']).astype(int)
        common=dict(protocolo=protocol,modelo=name,fold=fold,regra=rule)
        metrics.append(dict(**common,**c,**stats(yy,p),auc=float(roc_auc_score(yy,s)),ap=float(average_precision_score(yy,s))))
        preds.extend(dict(**common,row=int(j),folha=str(df.FOLHA.iloc[j]),y=int(v),pred=int(z),score=float(q)) for j,v,z,q in zip(te,yy,p,s))
    atomic(path,dict(metrics=metrics,predictions=preds,inner=internal));return path.name

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--models',nargs='+',choices=list(modelos));p.add_argument('--protocols',nargs='+',choices=['E3','E4'],default=['E3','E4']);p.add_argument('--folds',nargs='+',type=int);p.add_argument('--out',default=E5);p.add_argument('--e3-dir',default=E3);p.add_argument('--e4-dir',default=E4);args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);tasks=[]; hashes={}
    # Always fingerprint both source sets, allowing staged execution to resume.
    for protocol,folder,folds in [('E3',args.e3_dir,outer),('E4',args.e4_dir,OUTER)]:
        m=Path(folder)/f'{protocol}_resultados_externos.csv'; q=Path(folder)/f'{protocol}_predicoes.csv'
        hashes[str(m)]=sha(m);hashes[str(q)]=sha(q); d=pd.read_csv(m);pred=pd.read_csv(q)
        assert len(d)==9*len(folds) and not d.duplicated(['modelo','fold']).any() and set(d.modelo)==set(modelos)
        assert len(pred)==9*len(X) and not pred.duplicated(['modelo','row']).any()
        for r in d.itertuples():
            tr,te=folds[r.fold]; prev=pred[(pred.modelo==r.modelo)&(pred.fold==r.fold)]
            assert sorted(prev.row.tolist())==sorted(te.tolist()) and np.array_equal(prev.y.to_numpy(),y.iloc[prev.row].to_numpy())
            if protocol=='E4': assert set(df.FOLHA.iloc[te])=={r.folha}
            if protocol in args.protocols and (not args.models or r.modelo in args.models) and (args.folds is None or r.fold in args.folds): tasks.append((protocol,r.modelo,int(r.fold),int(r.pipeline[3:]),json.loads(r.params),str(out),prev[['row','y','pred','score']].to_dict('records')))
    manifest=dict(data=IDENTIDADE_DADOS,env=AMBIENTE,hashes=hashes,code=code_hashes('executar_e5.py','executar_e4.py','executar_e3.py','executar_e2.py'),budget=.30)
    path=out/'protocolo.json'
    if path.exists() and json.loads(path.read_text())!=manifest: raise RuntimeError('Protocolo mudou; use outro --out.')
    atomic(path,manifest);assert tasks,'Nenhuma tarefa selecionada'
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(run,t) for t in tasks]),1): print(f'{i}/{len(tasks)}',f.result(),flush=True)
if __name__=='__main__': main()
