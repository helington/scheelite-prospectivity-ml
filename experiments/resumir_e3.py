"""Consolida checkpoints E3, sem retreinar modelos."""
import argparse,json
from pathlib import Path
from caminhos import E3
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--out',default=E3);a=p.parse_args();out=Path(a.out)
records=[json.loads(f.read_text()) for f in sorted(out.glob('*_f[0-9][0-9].json'))]
assert records,'Nenhum checkpoint encontrado'
d=pd.DataFrame([r['metrics'] for r in records]);pred=pd.DataFrame([p for r in records for p in r['predictions']]);search=pd.DataFrame([dict(modelo=r['metrics']['modelo'],fold=r['metrics']['fold'],**s) for r in records for s in r['search']]);
assert not d.duplicated(['modelo','fold']).any() and not pred.duplicated(['modelo','row']).any() and not search.duplicated(['modelo','fold','candidate']).any();assert (search.groupby(['modelo','fold']).size()==50).all()
for col in ['params']: 
    for frame in [d,search]: frame[col]=frame[col].map(json.dumps)
search.to_csv(out/'E3_busca_interna.csv',index=False);d.to_csv(out/'E3_resultados_externos.csv',index=False);pred.to_csv(out/'E3_predicoes.csv',index=False)
cols=['f1','auc','acuracia','precisao','revocacao','ap','fit_seconds','preprocess_seconds','predict_seconds'];s=d.groupby('modelo')[cols].agg(['mean','std']);s.columns=['_'.join(c) for c in s.columns];s['n_folds']=d.groupby('modelo').size();s.to_csv(out/'E3_resumo.csv');d.groupby('modelo')[['tn','fp','fn','tp']].mean().to_csv(out/'E3_matrizes_confusao.csv');print(s.to_string());print(f'{len(d)}/90 folds; {len(search)*5}/22500 ajustes internos; {len(pred)}/18189 predições')
