"""E4: nested spatial validation."""
from executar_e3 import (X,y,df,modelos,prep,fit_model,candidate_list,atomic,normalize,IDENTIDADE_DADOS,AMBIENTE)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.metrics import f1_score,roc_auc_score,accuracy_score,precision_score,recall_score,average_precision_score,confusion_matrix
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,time
from pathlib import Path
from caminhos import E4, code_hashes
import numpy as np
import pandas as pd
G=df['FOLHA'].to_numpy()
OUTER=list(LeaveOneGroupOut().split(X,y,G))

def splits_for(fold):
    tr,te=OUTER[fold]
    splits=[(tr[a],tr[b]) for a,b in StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42+fold).split(X.iloc[tr],y.iloc[tr],G[tr])]
    for a,b in splits:
        assert not set(G[a]) & set(G[b]) and not set(G[b]) & set(G[te]) and not set(G[a]) & set(G[te])
        assert y.iloc[a].nunique()==y.iloc[b].nunique()==2 and y.iloc[a].value_counts().min()>5
    return splits

def run(task):
    name,fold,out=task; out=Path(out); path=out/f'{name}_f{fold:02d}.json'; tr,te=OUTER[fold]
    if path.exists():
        r=json.loads(path.read_text()); assert len(r['pipelines'])==72 and len(r['search'])==50 and len(r['predictions'])==len(te); return name,fold,'checkpoint'
    splits=splits_for(fold); cache={}; pipelines=[]
    def evaluate(pid,params,prepared):
        fs=[];au=[];elapsed=0
        for a,b,yt,yv in prepared:
            pr,s,fit,infer=fit_model(name,params,a,b,yt,yv);fs.append(float(f1_score(yv,pr,zero_division=0)));au.append(float(roc_auc_score(yv,s)));elapsed+=fit+infer
        return dict(pid=pid,params=params,f1=float(np.mean(fs)),auc=float(np.mean(au)),f1_folds=fs,auc_folds=au,fit_predict_seconds=elapsed)
    ppath=out/f'{name}_f{fold:02d}_pipelines.json'
    if ppath.exists(): pipelines=json.loads(ppath.read_text()); assert len(pipelines)==72
    else:
        for pid in range(72):
            prepared=[prep(pid,a,b) for a,b in splits]; pipelines.append(evaluate(pid,{},prepared))
        atomic(ppath,pipelines)
    ids=[r['pid'] for r in sorted(pipelines,key=lambda r:(-r['f1'],-r['auc'],r['pid']))[:5]]
    cache={pid:[prep(pid,a,b) for a,b in splits] for pid in ids}
    search=[]
    for cid,(pid,params) in enumerate(candidate_list(name,fold,ids)):
        search.append(dict(candidate=cid,**evaluate(pid,params,cache[pid])))
    best=min(search,key=lambda r:(-r['f1'],-r['auc'],r['pid'],r['candidate']))
    t=time.perf_counter();a,b,yt,yv=prep(best['pid'],tr,te);prep_seconds=time.perf_counter()-t
    pr,s,fit,infer=fit_model(name,best['params'],a,b,yt,yv);tn,fp,fn,tp=map(int,confusion_matrix(yv,pr,labels=[0,1]).ravel()); folha=str(G[te][0])
    metrics=dict(modelo=name,fold=fold,folha=folha,n=len(te),positivos=int(sum(yv)),pipeline=f"EXP{best['pid']:03d}",params=best['params'],candidate=best['candidate'],f1=float(f1_score(yv,pr,zero_division=0)),auc=float(roc_auc_score(yv,s)),acuracia=float(accuracy_score(yv,pr)),precisao=float(precision_score(yv,pr,zero_division=0)),revocacao=float(recall_score(yv,pr,zero_division=0)),ap=float(average_precision_score(yv,s)),tn=tn,fp=fp,fn=fn,tp=tp,fit_seconds=fit,preprocess_seconds=prep_seconds,predict_seconds=infer)
    preds=[dict(modelo=name,fold=fold,folha=folha,row=int(j),y=int(v),pred=int(p),score=float(q)) for j,v,p,q in zip(te,yv,pr,s)]
    atomic(path,dict(metrics=metrics,predictions=preds,search=search,pipelines=pipelines));return name,fold,folha,'concluído'

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--models',nargs='+',choices=list(modelos));p.add_argument('--folds',nargs='+',type=int,choices=range(9));p.add_argument('--out',default=E4);args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    folds=[]
    for i,(tr,te) in enumerate(OUTER):
        folds.append(dict(fold=i,folha=str(G[te][0]),test=te.tolist(),inner=[dict(train=a.tolist(),validation=b.tolist()) for a,b in splits_for(i)]))
    protocol=dict(data=IDENTIDADE_DADOS,env=AMBIENTE,outer='LeaveOneGroupOut',inner='StratifiedGroupKFold',folds=folds,pipelines=72,candidates=50,seed=42,hashes=code_hashes('executar_e4.py','executar_e3.py','executar_e2.py'))
    manifest=out/'protocolo.json'
    if manifest.exists() and json.loads(manifest.read_text())!=protocol: raise RuntimeError('Protocolo/ambiente mudou. Use outro --out.')
    atomic(manifest,protocol)
    tasks=[(n,f,str(out)) for n in (args.models or list(modelos)) for f in (args.folds or range(9))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(run,t) for t in tasks]),1): print(f'{i}/{len(tasks)}',*f.result(),flush=True)
if __name__=='__main__':main()
