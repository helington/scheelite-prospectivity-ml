import argparse,json
from pathlib import Path
from caminhos import E5
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--out',default=E5);p.add_argument('--partial',action='store_true');a=p.parse_args();out=Path(a.out)
r=[json.loads(f.read_text()) for f in sorted(out.glob('E[34]_*_f[0-9][0-9].json'))];assert r,'Sem checkpoints'
d=pd.DataFrame([m for v in r for m in v['metrics']]);q=pd.DataFrame([m for v in r for m in v['predictions']]);inner=pd.DataFrame([dict(protocolo=v['metrics'][0]['protocolo'],modelo=v['metrics'][0]['modelo'],fold=v['metrics'][0]['fold'],**m) for v in r for m in v['inner']]);keys=['protocolo','modelo','regra'];assert not d.duplicated(keys+['fold']).any() and not q.duplicated(keys+['row']).any()
if not a.partial: assert len(d)==684 and len(q)==145512 and len(r)==171,'Execução incompleta; use --partial apenas para piloto'
cols=['f1','f2','auc','ap','acuracia','precisao','revocacao','taxa_indicacao'];s=d.groupby(keys)[cols].agg(['mean','std']);s.columns=['_'.join(c) for c in s.columns];s['n_folds']=d.groupby(keys).size();c=d.groupby(keys)[['tn','fp','fn','tp']].sum();s=s.join(c);s['f1_acumulado']=2*s.tp/(2*s.tp+s.fp+s.fn);s['f2_acumulado']=5*s.tp/(5*s.tp+s.fp+4*s.fn);s['recall_acumulado']=s.tp/(s.tp+s.fn);s['precisao_acumulada']=(s.tp/(s.tp+s.fp)).fillna(0);s['taxa_indicacao_acumulada']=(s.tp+s.fp)/(s.tp+s.fp+s.tn+s.fn)
base=s.xs('original',level='regra')[['f1_mean','f2_mean','revocacao_mean','taxa_indicacao_mean']];comp=s.reset_index().merge(base.reset_index(),on=['protocolo','modelo'],suffixes=('','_original')); 
for col in base.columns: comp[col+'_delta']=comp[col]-comp[col+'_original']
for name,frame in [('resultados_externos',d),('predicoes',q),('predicoes_internas',inner),('resumo',s.reset_index()),('comparacao',comp)]: frame.to_csv(out/f'E5_{name}.csv',index=False)
print(s[['f1_mean','f2_mean','revocacao_mean','taxa_indicacao_mean','n_folds']].to_string());print(f'{len(r)}/171 tarefas concluídas')
