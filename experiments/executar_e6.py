"""E6: held-out permutation importance, conditional ablation, LR and DT explanations.
Use o mesmo ambiente de E3/E4.
"""
from executar_e3 import X,y,df,outer,modelos,montar_pipeline,COMBINACOES,clone,atomic,AMBIENTE,IDENTIDADE_DADOS
from executar_e4 import OUTER
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from caminhos import E3, E4, E6, code_hashes
import argparse,json,hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score
from sklearn.tree import export_text

FEATURES=list(X.columns)
SHAP_MODELS={'LR','MLP','Bagging','XGBoost'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(name,pid,params,cols):
    m=clone(modelos[name][0]); params=params.copy()
    if 'hidden_layer_sizes' in params: params['hidden_layer_sizes']=tuple(params['hidden_layer_sizes'])
    m.set_params(**params); p=montar_pipeline(*COMBINACOES[pid],modelo=m)
    if COMBINACOES[pid][2]=='select_kbest' and len(cols)<7: p.set_params(reducao_selecao__k=len(cols))
    return p

def scores(p,x): return p.predict_proba(x)[:,list(p.classes_).index(1)]
def metrics(yy,pr,s): return dict(auc=float(roc_auc_score(yy,s)),ap=float(average_precision_score(yy,s)),f1=float(f1_score(yy,pr,zero_division=0)))
def drops(base,other): return {'delta_'+k:base[k]-other[k] for k in base}
def shap_mc(p,a,b,rng,reps=16,n=20):
    # Marginal/interventional Shapley Monte Carlo on positive-class score.
    # One training background row per explained row and permutation; common path telescopes.
    ids=rng.choice(len(b),size=min(n,len(b)),replace=False); target=b.iloc[ids]; vals=target.to_numpy(); raw=a.to_numpy(); d=len(FEATURES); acc=np.zeros((len(ids),d)); baseline=np.zeros(len(ids)); actual=scores(p,target)
    for _ in range(reps):
        z=raw[rng.integers(len(raw),size=len(ids))].copy(); order=rng.permutation(d); blocks=[z.copy()]
        for j in order: z[:,j]=vals[:,j]; blocks.append(z.copy())
        s=scores(p,pd.DataFrame(np.concatenate(blocks),columns=FEATURES)).reshape(d+1,len(ids)); baseline+=s[0]
        for k,j in enumerate(order): acc[:,j]+=s[k+1]-s[k]
    acc/=reps; baseline/=reps; assert np.allclose(acc.sum(1)+baseline,actual,atol=1e-6)
    return [dict(row=int(row),atributo=f,phi=float(acc[i,j]),base_score=float(baseline[i]),score=float(actual[i]),repeticoes=reps) for i,row in enumerate(target.index) for j,f in enumerate(FEATURES)]

def run(task):
    protocol,name,fold,pid,params,previous,out,repeats,do_shap=task
    path=Path(out)/f'{protocol}_{name}_f{fold:02d}.json'
    if path.exists():
        r=json.loads(path.read_text()); assert len(r['permutation'])==13*repeats and len(r['ablation'])==15; return path.name
    tr,te=(outer if protocol=='E3' else OUTER)[fold]; a,b=X.iloc[tr],X.iloc[te]; yt=y.iloc[tr]; yy=y.iloc[te]; prev=pd.DataFrame(previous).set_index('row').loc[te]
    common=dict(protocolo=protocol,modelo=name,fold=fold,pipeline=f'EXP{pid:03d}',folha=str(df.FOLHA.iloc[te[0]]) if protocol=='E4' else 'mista')
    p=build(name,pid,params,FEATURES); p.fit(a,yt); s=scores(p,b); pr=p.predict(b)
    if not np.allclose(s,prev.score,rtol=1e-5,atol=1e-7) or not np.array_equal(pr,prev.pred): raise RuntimeError(f'{protocol} {name} {fold}: reprodução externa falhou (max diff {np.max(np.abs(s-prev.score))}); use ambiente original')
    base=metrics(yy,pr,s); rng=np.random.default_rng(42000+fold); perm=[]; ab=[]
    # Permute raw input, including censoring tokens, before the fitted pipeline.
    for f in FEATURES:
        for rep in range(repeats):
            z=b.copy(); z[f]=rng.permutation(b[f].to_numpy()); m=metrics(yy,p.predict(z),scores(p,z));perm.append(dict(**common,atributo=f,repeticao=rep,**m,**drops(base,m)))
    ab.append(dict(**common,cenario='todos',atributo='nenhum',**base,**drops(base,base)))
    for label,feat,cols in [('sem_'+f,f,[c for c in FEATURES if c!=f]) for f in FEATURES]+[('somente_Bi','BI_PPM',['BI_PPM'])]:
        q=build(name,pid,params,cols);q.fit(a[cols],yt);m=metrics(yy,q.predict(b[cols]),scores(q,b[cols]));ab.append(dict(**common,cenario=label,atributo=feat,**m,**drops(base,m)))
    coef=[]; trees=[]; red=p.named_steps['reducao_selecao']; scale=p.named_steps['normalizacao']; names=FEATURES.copy()
    if red!='passthrough': names=[FEATURES[i] for i in red.get_support(indices=True)] if hasattr(red,'get_support') else [f'PC{i+1}' for i in range(red.n_components_)]
    if name=='LR':
        w=p.named_steps['modelo'].coef_[0]; v=w.copy()
        if red!='passthrough':
            if hasattr(red,'get_support'):
                v=np.zeros(len(FEATURES));v[red.get_support(indices=True)]=w
            else: v=red.components_.T@w
        if scale!='passthrough':
            if COMBINACOES[pid][1]=='minmax': v=v*scale.scale_
            else: v=v/scale.scale_
        sd=p.named_steps['tratamento'].transform(a).std(axis=0)
        coef=[dict(**common,atributo=f,coef_unidade=float(v[j]),coef_por_dp_treino=float(v[j]*sd[j])) for j,f in enumerate(FEATURES)]
    if name=='DT':
        m=p.named_steps['modelo'];trees=[dict(**common,depth=int(m.get_depth()),leaves=int(m.get_n_leaves()),espaco='PCA' if COMBINACOES[pid][2]=='pca95' else COMBINACOES[pid][1],regras=export_text(m,feature_names=names,max_depth=4))]
    shap=[dict(**common,**r) for r in shap_mc(p,a,b,np.random.default_rng(84000+fold))] if do_shap and name in SHAP_MODELS else []
    atomic(path,dict(permutation=perm,ablation=ab,coefficients=coef,trees=trees,shap=shap));return path.name

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--models',nargs='+',choices=list(modelos));p.add_argument('--protocols',nargs='+',choices=['E3','E4'],default=['E3','E4']);p.add_argument('--folds',nargs='+',type=int);p.add_argument('--out',default=E6);p.add_argument('--e3-dir',default=E3);p.add_argument('--e4-dir',default=E4);p.add_argument('--repeats',type=int,default=10);p.add_argument('--no-shap',action='store_true');args=p.parse_args(); assert args.repeats>0
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);tasks=[];hashes={}
    for protocol,folder,folds in [('E3',args.e3_dir,outer),('E4',args.e4_dir,OUTER)]:
        m=Path(folder)/f'{protocol}_resultados_externos.csv';q=Path(folder)/f'{protocol}_predicoes.csv';hashes[str(m)]=sha(m);hashes[str(q)]=sha(q);d=pd.read_csv(m);pred=pd.read_csv(q)
        assert len(d)==9*len(folds) and not d.duplicated(['modelo','fold']).any() and set(d.modelo)==set(modelos)
        assert len(pred)==9*len(X) and not pred.duplicated(['modelo','row']).any()
        for r in d.itertuples():
            tr,te=folds[r.fold];prev=pred[(pred.modelo==r.modelo)&(pred.fold==r.fold)];assert sorted(prev.row.tolist())==sorted(te.tolist()) and np.array_equal(prev.y.to_numpy(),y.iloc[prev.row].to_numpy())
            if protocol=='E4': assert set(df.FOLHA.iloc[te])=={r.folha}
            if protocol in args.protocols and (not args.models or r.modelo in args.models) and (args.folds is None or r.fold in args.folds): tasks.append((protocol,r.modelo,int(r.fold),int(r.pipeline[3:]),json.loads(r.params),prev[['row','y','pred','score']].to_dict('records'),str(out),args.repeats,not args.no_shap))
    manifest=dict(data=IDENTIDADE_DADOS,env=AMBIENTE,hashes=hashes,repeats=args.repeats,shap=not args.no_shap,code=code_hashes('executar_e6.py','executar_e4.py','executar_e3.py','executar_e2.py'));path=out/'protocolo.json'
    if path.exists() and json.loads(path.read_text())!=manifest: raise RuntimeError('Protocolo mudou; use outro --out.')
    atomic(path,manifest);assert tasks
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(run,t) for t in tasks]),1): print(f'{i}/{len(tasks)}',f.result(),flush=True)
if __name__=='__main__':main()
