"""E6.8: exploratory nested comparison of reduced feature sets."""
from executar_e3 import (X,y,df,outer,modelos,COMBINACOES,montar_pipeline,clone,atomic,normalize,AMBIENTE,IDENTIDADE_DADOS,fit_model,StratifiedKFold,ParameterSampler)
from executar_e4 import OUTER,splits_for
from executar_e2 import TratarCensura, SimpleImputer, mutual_info_classif, StandardScaler, MinMaxScaler, RobustScaler, SMOTE, RandomUnderSampler
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score,precision_score,recall_score,accuracy_score
from pathlib import Path
from caminhos import E3, E4, E68, code_hashes
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse, hashlib, json, time
import numpy as np
import pandas as pd

FEATURES=list(X.columns); BI=FEATURES.index('BI_PPM')
STRATEGIES=['S1_Bi','S2_Bi_Ca','S3_Bi_Mo','S4_Bi_MI','S5_todos','S6_MI']
RAW={s:TratarCensura(s)._converter(X) for s in ['ld_metade','ld_raiz2']}
PIDS=[i for i,p in enumerate(COMBINACOES) if p[2]=='nenhuma']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def splits(protocol,fold):
    tr,te=(outer if protocol=='E3' else OUTER)[fold]
    inner=[(tr[a],tr[b]) for a,b in StratifiedKFold(n_splits=5,shuffle=True,random_state=42+fold).split(X.iloc[tr],y.iloc[tr])] if protocol=='E3' else splits_for(fold)
    assert sorted(np.concatenate([b for a,b in inner]).tolist())==sorted(tr.tolist())
    for a,b in inner:
        assert not set(a)&set(b) and not set(a)&set(te) and not set(b)&set(te)
    return tr,te,inner

def select(strategy,k,a,yt):
    if strategy=='S1_Bi': return [BI]
    if strategy=='S2_Bi_Ca': return [BI,FEATURES.index('CA_PCT')]
    if strategy=='S3_Bi_Mo': return [BI,FEATURES.index('MO_PPM')]
    if strategy=='S5_todos': return list(range(len(FEATURES)))
    mi=mutual_info_classif(a,yt,random_state=42)
    ranked=sorted(range(len(FEATURES)),key=lambda j:(-mi[j],j))
    return sorted(([BI]+[j for j in ranked if j!=BI][:k-1]) if strategy=='S4_Bi_MI' else ranked[:k])

def prepare(pid,strategy,k,tr,te,cache):
    key=(pid,strategy,k,tuple(tr),tuple(te))
    if key in cache: return cache[key]
    treatment,norm,_,bal=COMBINACOES[pid]
    yt=y.iloc[tr].to_numpy(); yy=y.iloc[te].to_numpy()
    imp=SimpleImputer(strategy='median'); a=imp.fit_transform(RAW[treatment][tr]); b=imp.transform(RAW[treatment][te])
    cols=select(strategy,k,a,yt); a,b=a[:,cols],b[:,cols]
    scaler={'nenhuma':None,'standard':StandardScaler(),'minmax':MinMaxScaler(),'robust':RobustScaler()}[norm]
    if scaler is not None: a,b=scaler.fit_transform(a),scaler.transform(b)
    sampler={'nenhum':None,'smote':SMOTE(random_state=42,k_neighbors=5),'undersampling':RandomUnderSampler(random_state=42)}[bal]
    if sampler is not None: a,yt=sampler.fit_resample(a,yt)
    result=(a,b,yt,yy,[FEATURES[j] for j in cols]);cache[key]=result;return result

def metrics(yy,pr,s):
    return dict(auc=float(roc_auc_score(yy,s)),ap=float(average_precision_score(yy,s)),f1=float(f1_score(yy,pr,zero_division=0)),recall=float(recall_score(yy,pr,zero_division=0)),precision=float(precision_score(yy,pr,zero_division=0)),accuracy=float(accuracy_score(yy,pr)))

def candidates(name,strategy,fold,n):
    model,space=modelos[name]; sizes={'S1_Bi':[1],'S2_Bi_Ca':[2],'S3_Bi_Mo':[2],'S4_Bi_MI':[2,3,5,7],'S5_todos':[13],'S6_MI':[1,2,3,5,7,13]}[strategy]
    # Same candidate budget per strategy; baseline plus random configurations.
    base=dict(pid=0,k=sizes[0],params={k:normalize(model.get_params()[k]) for k in space}); result=[base]; seen={json.dumps(base,sort_keys=True)}
    for r in ParameterSampler({'pid':PIDS,'k':sizes,**space},n_iter=n,random_state=4200+fold):
        c=dict(pid=int(r.pop('pid')),k=int(r.pop('k')),params={k:normalize(v) for k,v in r.items()}); key=json.dumps(c,sort_keys=True)
        if key not in seen: result.append(c);seen.add(key)
        if len(result)==n: break
    assert len(result)==n
    return result

def run(task):
    protocol,name,fold,strategy,n,out=task; path=Path(out)/f'{protocol}_{name}_{strategy}_f{fold:02d}.json';tr,te,inner=splits(protocol,fold)
    if path.exists():
        r=json.loads(path.read_text());assert len(r['search'])==n and len(r['predictions'])==len(te);return path.name+' checkpoint'
    cache={}; search=[]
    for cid,c in enumerate(candidates(name,strategy,fold,n)):
        results=[]; selected=[]
        for a,b in inner:
            aa,bb,yt,yy,cols=prepare(c['pid'],strategy,c['k'],a,b,cache)
            pr,s,_,_=fit_model(name,c['params'],aa,bb,yt,yy);results.append(metrics(yy,pr,s));selected.append(cols)
        search.append(dict(candidate=cid,**c,**{k:float(np.mean([r[k] for r in results])) for k in results[0]},inner_metrics=results,inner_features=selected))
    best=min(search,key=lambda r:(-r['auc'],-r['ap'],-r['f1'],r['candidate']))
    aa,bb,yt,yy,cols=prepare(best['pid'],strategy,best['k'],tr,te,{})
    pr,s,fit,infer=fit_model(name,best['params'],aa,bb,yt,yy)
    common=dict(protocolo=protocol,modelo=name,fold=fold,cenario=strategy,folha=str(df.FOLHA.iloc[te[0]]) if protocol=='E4' else 'mista')
    row=dict(**common,**metrics(yy,pr,s),pid=best['pid'],k=len(cols),features=cols,params=best['params'],candidate=best['candidate'],fit_seconds=fit,predict_seconds=infer)
    preds=[dict(**common,row=int(j),y=int(v),pred=int(p),score=float(q)) for j,v,p,q in zip(te,yy,pr,s)]
    atomic(path,dict(metrics=row,predictions=preds,search=[dict(**common,**r) for r in search]));return path.name

def raw_bi(protocol,fold,out):
    tr,te,inner=splits(protocol,fold);path=Path(out)/f'{protocol}_Bi_bruto_f{fold:02d}.json'
    if path.exists(): return
    # Fixed LD/2; concentration is a ranking score, not a probability.
    def get(a,b):
        imp=SimpleImputer(strategy='median').fit(RAW['ld_metade'][a,BI:BI+1]);return imp.transform(RAW['ld_metade'][b,BI:BI+1]).ravel()
    s=np.concatenate([get(a,b) for a,b in inner]); yy=np.concatenate([y.iloc[b].to_numpy() for a,b in inner]); thresholds=np.unique(s)
    threshold=max(thresholds,key=lambda t:(f1_score(yy,s>=t,zero_division=0),t))
    s=get(tr,te);yy=y.iloc[te].to_numpy();pr=s>=threshold
    common=dict(protocolo=protocol,modelo='Bi_bruto',fold=fold,cenario='S0_Bi_bruto',folha=str(df.FOLHA.iloc[te[0]]) if protocol=='E4' else 'mista')
    atomic(path,dict(metrics=dict(**common,**metrics(yy,pr,s),pid=0,k=1,features=['BI_PPM'],params={'threshold_ppm':float(threshold)},candidate=-1,fit_seconds=0.,predict_seconds=0.),predictions=[dict(**common,row=int(j),y=int(v),pred=int(p),score=float(q)) for j,v,p,q in zip(te,yy,pr,s)],search=[]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--models',nargs='+',choices=list(modelos));p.add_argument('--protocols',nargs='+',choices=['E3','E4'],default=['E3','E4']);p.add_argument('--strategies',nargs='+',choices=STRATEGIES,default=STRATEGIES);p.add_argument('--folds',nargs='+',type=int);p.add_argument('--candidates',type=int,default=24);p.add_argument('--out',default=E68);p.add_argument('--e3-dir',default=E3);p.add_argument('--e4-dir',default=E4);args=p.parse_args();assert 2<=args.candidates<=240 and args.workers>0
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True); hashes={}
    for protocol,folder,folds in [('E3',args.e3_dir,outer),('E4',args.e4_dir,OUTER)]:
        path=Path(folder)/f'{protocol}_predicoes.csv'; hashes[protocol]=sha(path); d=pd.read_csv(path);assert len(d)==len(X)*len(modelos) and not d.duplicated(['modelo','row']).any()
        for f,(_,te) in enumerate(folds):
            for name in modelos:
                q=d[(d.modelo==name)&(d.fold==f)].sort_values('row');assert np.array_equal(q.row.to_numpy(),np.sort(te)) and np.array_equal(q.y.to_numpy(),y.iloc[q.row].to_numpy())
    manifest=dict(data=IDENTIDADE_DADOS,env=AMBIENTE,previous=hashes,candidates=args.candidates,criterion='auc,ap,f1',code=code_hashes('executar_e68.py','executar_e3.py','executar_e4.py','executar_e2.py'));path=out/'protocolo.json'
    if path.exists() and json.loads(path.read_text())!=manifest: raise RuntimeError('Protocolo mudou; use outro --out.')
    atomic(path,manifest);tasks=[]
    for protocol in args.protocols:
        for f in range(len(outer if protocol=='E3' else OUTER)):
            if args.folds is not None and f not in args.folds: continue
            raw_bi(protocol,f,out)
            tasks.extend((protocol,name,f,strategy,args.candidates,str(out)) for name in (args.models or list(modelos)) for strategy in args.strategies)
    assert tasks
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(run,t) for t in tasks]),1): print(f'{i}/{len(tasks)}',f.result(),flush=True)
if __name__=='__main__': main()
