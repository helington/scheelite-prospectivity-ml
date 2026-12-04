"""Consolidate spatial results, no retraining."""
import argparse,json
from pathlib import Path
from caminhos import E3, E4
import pandas as pd
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score
p=argparse.ArgumentParser();p.add_argument('--out',default=E4);p.add_argument('--e3',default=E3/'E3_resumo.csv');a=p.parse_args();out=Path(a.out)
records=[json.loads(f.read_text()) for f in sorted(out.glob('*_f[0-9][0-9].json'))];assert records,'Nenhum checkpoint completo'
d=pd.DataFrame([r['metrics'] for r in records]);pred=pd.DataFrame([p for r in records for p in r['predictions']]);search=pd.DataFrame([dict(modelo=r['metrics']['modelo'],fold=r['metrics']['fold'],**s) for r in records for s in r['search']]);pipes=pd.DataFrame([dict(modelo=r['metrics']['modelo'],fold=r['metrics']['fold'],**s) for r in records for s in r['pipelines']]);assert not d.duplicated(['modelo','fold']).any() and not pred.duplicated(['modelo','row']).any();assert (search.groupby(['modelo','fold']).size()==50).all() and (pipes.groupby(['modelo','fold']).size()==72).all()
for frame in [d,search,pipes]: frame['params']=frame.params.map(json.dumps)
for name,frame in [('resultados_externos',d),('predicoes',pred),('busca_interna',search),('pipelines',pipes)]: frame.to_csv(out/f'E4_{name}.csv',index=False)
cols=['f1','auc','acuracia','precisao','revocacao','ap','fit_seconds','preprocess_seconds','predict_seconds'];s=d.groupby('modelo')[cols].agg(['mean','std']);s.columns=['_'.join(c) for c in s.columns];s['n_folds']=d.groupby('modelo').size();s['n_predicoes']=pred.groupby('modelo').size()
for n,g in pred.groupby('modelo'):
    s.loc[n,'f1_acumulado']=f1_score(g.y,g.pred,zero_division=0);s.loc[n,'recall_acumulado']=recall_score(g.y,g.pred,zero_division=0);s.loc[n,'precisao_acumulada']=precision_score(g.y,g.pred,zero_division=0);s.loc[n,'acuracia_acumulada']=accuracy_score(g.y,g.pred)
s.to_csv(out/'E4_resumo.csv');d.groupby('modelo')[['tn','fp','fn','tp']].mean().to_csv(out/'E4_matrizes_confusao.csv');d.groupby('modelo')[['tn','fp','fn','tp']].sum().to_csv(out/'E4_matrizes_acumuladas.csv')
if Path(a.e3).exists():
    e3=pd.read_csv(a.e3).set_index('modelo'); c=s[s.n_folds==9][['f1_mean','auc_mean','revocacao_mean']].join(e3[['f1_mean','auc_mean','revocacao_mean']],lsuffix='_espacial',rsuffix='_aleatoria');
    for m in ['f1','auc','revocacao']: c[m+'_delta']=c[m+'_mean_espacial']-c[m+'_mean_aleatoria']
    c.to_csv(out/'E4_comparacao_E3.csv')
print(s.to_string());print(f'{len(d)}/81 folds completos; {len(pipes)*5}/29160 ajustes de pipelines; {len(search)*5}/20250 ajustes de hiperparâmetros; {len(pred)}/18189 predições')
