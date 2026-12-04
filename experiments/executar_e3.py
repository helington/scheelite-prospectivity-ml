"""E3: otimização aninhada com os cinco pipelines selecionados em E2."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import argparse, hashlib, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from caminhos import E2, E3, code_hashes
import numpy as np
import pandas as pd
# Reutiliza exatamente os modelos, espaços e pipelines da E2.
from executar_e2 import X,y,df,outer,modelos,COMBINACOES,montar_pipeline,clone,StratifiedKFold,ParameterSampler, f1_score,roc_auc_score,accuracy_score,precision_score,recall_score,average_precision_score,confusion_matrix,AMBIENTE,IDENTIDADE_DADOS
def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False,indent=2));tmp.replace(path)

def signature(obj): return json.dumps(obj,sort_keys=True)

def normalize(v):
    if isinstance(v,np.generic): return v.item()
    if isinstance(v,tuple): return [normalize(x) for x in v]
    return v

def prep(pid,tr,te):
    p=montar_pipeline(*COMBINACOES[pid],modelo=modelos['NB'][0])
    a,b=X.iloc[tr],X.iloc[te]; yt=y.iloc[tr].to_numpy();yv=y.iloc[te].to_numpy()
    for _,step in p.steps[:-2]:
        if step!='passthrough':
            a=step.fit_transform(a,yt);b=step.transform(b)
    sampler=p.steps[-2][1]
    if sampler!='passthrough': a,yt=sampler.fit_resample(a,yt)
    return a,b,yt,yv

def candidate_list(name,fold,ids):
    model,space=modelos[name]
    base={k:normalize(model.get_params()[k]) for k in space}
    incumbent=(ids[0],base)
    # Sortear sem reposição e remover eventual duplicata da referência.
    raw=list(ParameterSampler({'pid':ids,**space},n_iter=50,random_state=42+fold))
    result=[incumbent];seen={signature(incumbent)}
    for c in raw:
        pid=int(c.pop('pid'));params={k:normalize(v) for k,v in c.items()}; key=signature((pid,params))
        if key not in seen: result.append((pid,params));seen.add(key)
        if len(result)==50: break
    if len(result)!=50: raise RuntimeError('Busca com menos de 50 candidatos')
    return result

def fit_model(name,params,a,b,yt,yv):
    m=clone(modelos[name][0]);params=params.copy()
    if 'hidden_layer_sizes' in params: params['hidden_layer_sizes']=tuple(params['hidden_layer_sizes'])
    m.set_params(**params);t=time.perf_counter();m.fit(a,yt);fit=time.perf_counter()-t
    t=time.perf_counter();pr=m.predict(b);s=m.predict_proba(b)[:,list(m.classes_).index(1)];infer=time.perf_counter()-t
    return pr,s,fit,infer

def run(task):
    name,fold,ids,out=task;path=Path(out)/f'{name}_f{fold:02d}.json'
    if path.exists():
        r=json.loads(path.read_text());assert len(r['search'])==50 and len(r['predictions'])==len(outer[fold][1]);return name,fold,'checkpoint'
    tr,te=outer[fold];splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42+fold).split(X.iloc[tr],y.iloc[tr]))
    cache={pid:[prep(pid,tr[a],tr[b]) for a,b in splits] for pid in ids}
    search=[]
    for cid,(pid,params) in enumerate(candidate_list(name,fold,ids)):
        fs=[];au=[];times=[]
        for a,b,yt,yv in cache[pid]:
            pr,s,fit,infer=fit_model(name,params,a,b,yt,yv);fs.append(float(f1_score(yv,pr,zero_division=0)));au.append(float(roc_auc_score(yv,s)));times.append(fit+infer)
        search.append(dict(candidate=cid,pid=pid,params=params,f1=float(np.mean(fs)),auc=float(np.mean(au)),f1_folds=fs,auc_folds=au,fit_predict_seconds=sum(times)))
    best=min(search,key=lambda r:(-r['f1'],-r['auc'],r['pid'],r['candidate']))
    t=time.perf_counter();a,b,yt,yv=prep(best['pid'],tr,te);prep_seconds=time.perf_counter()-t
    pr,s,fit,infer=fit_model(name,best['params'],a,b,yt,yv)
    tn,fp,fn,tp=map(int,confusion_matrix(yv,pr,labels=[0,1]).ravel())
    metrics=dict(modelo=name,fold=fold,pipeline=f"EXP{best['pid']:03d}",params=best['params'],candidate=best['candidate'],f1=float(f1_score(yv,pr,zero_division=0)),auc=float(roc_auc_score(yv,s)),acuracia=float(accuracy_score(yv,pr)),precisao=float(precision_score(yv,pr,zero_division=0)),revocacao=float(recall_score(yv,pr,zero_division=0)),ap=float(average_precision_score(yv,s)),tn=tn,fp=fp,fn=fn,tp=tp,fit_seconds=fit,preprocess_seconds=prep_seconds,predict_seconds=infer)
    preds=[dict(modelo=name,fold=fold,row=int(j),y=int(v),pred=int(p),score=float(q)) for j,v,p,q in zip(te,yv,pr,s)]
    atomic(path,dict(metrics=metrics,predictions=preds,search=search));return name,fold,'concluído'

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--models',nargs='+',choices=list(modelos));p.add_argument('--folds',nargs='+',type=int,choices=range(10));p.add_argument('--out',default=E3);p.add_argument('--top',type=Path,default=E2/'E2_top5_por_fold.csv');args=p.parse_args()
    top=pd.read_csv(args.top);assert len(top)==450 and not top.duplicated(['modelo','fold','pid']).any();assert set(top.modelo)==set(modelos) and set(top.fold)==set(range(10)) and (top.n==5).all() and top.pid.between(0,71).all();assert (top.groupby(['modelo','fold']).size()==5).all()
    top=top.sort_values(['modelo','fold','f1','auc','pid'],ascending=[True,True,False,False,True]);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    protocol=dict(data=IDENTIDADE_DADOS,env=AMBIENTE,top_sha256=hashlib.sha256(args.top.read_bytes()).hexdigest(),code=code_hashes('executar_e3.py','executar_e2.py'),outer=10,inner=5,candidates=50,seed=42)
    manifest=out/'protocolo.json'
    if manifest.exists() and json.loads(manifest.read_text())!=protocol: raise RuntimeError('Protocolo/ambiente mudou. Use outro --out.')
    atomic(manifest,protocol)
    tasks=[(name,fold,top[(top.modelo==name)&(top.fold==fold)].pid.astype(int).tolist(),str(out)) for name in (args.models or list(modelos)) for fold in (args.folds or range(10))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(run,t) for t in tasks]),1): print(f'{i}/{len(tasks)}',*f.result(),flush=True)
if __name__=='__main__': main()
