import argparse
import time
from pathlib import Path

from caminhos import E2
from executar_e2 import (
    COMBINACOES, X, y, modelos, montar_pipeline, outer, pd, confusion_matrix,
    f1_score, roc_auc_score, accuracy_score, precision_score, recall_score,
    average_precision_score,
)

parser = argparse.ArgumentParser(description='Consolida os checkpoints de E2.')
parser.add_argument('--out', type=Path, default=E2)
out = parser.parse_args().out
files=sorted(out.glob('*_f*_i*.csv'))
if not files:
    parser.error(f'Sem checkpoints em {out}')
r=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);r.to_csv(out/'E2_busca_interna.csv',index=False)
agg=r.groupby(['modelo','fold','pid']).agg(f1=('f1','mean'),auc=('auc','mean'),n=('inner','nunique')).reset_index();agg=agg[agg.n==5]; agg=agg.sort_values(['modelo','fold','f1','auc','pid'],ascending=[True,True,False,False,True]); top=agg.groupby(['modelo','fold']).head(5);top.to_csv(out/'E2_top5_por_fold.csv',index=False)
if agg.empty:
    parser.error('São necessários cinco folds internos para consolidar um fold externo.')
rows=[];preds=[]
for (nome,fold),g in agg.groupby(['modelo','fold']):
 if len(g)!=72:continue
 pid=int(g.iloc[0].pid);tr,te=outer[fold];p=montar_pipeline(*COMBINACOES[pid],modelo=modelos[nome][0]);t=time.perf_counter();p.fit(X.iloc[tr],y.iloc[tr]);fit=time.perf_counter()-t;pr=p.predict(X.iloc[te]);s=p.predict_proba(X.iloc[te])[:,1];yt=y.iloc[te];tn,fp,fn,tp=confusion_matrix(yt,pr,labels=[0,1]).ravel();rows.append(dict(modelo=nome,fold=fold,pipeline=f'EXP{pid:03d}',f1=f1_score(yt,pr,zero_division=0),auc=roc_auc_score(yt,s),acuracia=accuracy_score(yt,pr),precisao=precision_score(yt,pr,zero_division=0),revocacao=recall_score(yt,pr,zero_division=0),ap=average_precision_score(yt,s),tn=tn,fp=fp,fn=fn,tp=tp,fit_seconds=fit));preds.extend(dict(modelo=nome,fold=fold,row=int(j),y=int(a),pred=int(b),score=float(c)) for j,a,b,c in zip(te,yt,pr,s))
d=pd.DataFrame(rows);d.to_csv(out/'E2_resultados_externos.csv',index=False);pd.DataFrame(preds).to_csv(out/'E2_predicoes.csv',index=False);summary=d.groupby('modelo').agg(n=('fold','size'),f1=('f1','mean'),f1_dp=('f1','std'),auc=('auc','mean'),recall=('revocacao','mean'),precision=('precisao','mean'),acc=('acuracia','mean'));summary.to_csv(out/'E2_resumo.csv');print(summary);print(r.groupby('modelo').size());print(d.groupby(['modelo','pipeline']).size())
