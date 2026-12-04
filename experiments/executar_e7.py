"""E7: priorização dentro de cada fold externo, sem retreinamento.
Empates exatos: esperança sob desempate uniforme, limites mínimo/máximo.
"""
import argparse
from pathlib import Path
from caminhos import E3, E4, E68, E7, RESULTS
import numpy as np
import pandas as pd

def prediction_path(root, folder, protocol):
    filename = f'{protocol}_predicoes.csv'
    nested = root / folder.name / filename
    return nested if nested.is_file() else root / filename


def run(root, out, *, e3_dir=None, e4_dir=None, e68_dir=None):
    out.mkdir(parents=True,exist_ok=True)
    frames=[]
    for prot, folder, override in [('E3', E3, e3_dir), ('E4', E4, e4_dir)]:
        path = override / f'{prot}_predicoes.csv' if override else prediction_path(root, folder, prot)
        d=pd.read_csv(path,float_precision='round_trip')
        d['protocolo']=prot; d['cenario']='original_13'; frames.append(d)
    path = e68_dir / 'E68_predicoes.csv' if e68_dir else prediction_path(root, E68, 'E68')
    frames.append(pd.read_csv(path,float_precision='round_trip'))
    d=pd.concat(frames,ignore_index=True)
    keys=['protocolo','modelo','cenario','fold']
    assert not d.duplicated(keys+['row']).any()
    assert np.isfinite(d.score).all() and d.y.isin([0,1]).all()
    refs={}; rows=[]
    for key,g in d.groupby(keys,sort=True):
        p,m,c,f=key; ident=g.set_index('row').y.sort_index()
        if (p,f) in refs: assert ident.equals(refs[p,f]),key
        else: refs[p,f]=ident
        n=len(g); P=int(g.y.sum()); assert 0<P<n
        t=g.groupby('score').y.agg(['size','sum']).sort_index(ascending=False)
        ends=t['size'].cumsum().to_numpy(); ps=t['sum'].cumsum().to_numpy(); sizes=t['size'].to_numpy(); pos=t['sum'].to_numpy()
        for b in range(101):
            k=n*b//100
            if k==0: hit=lo=hi=0.; tied=0
            else:
                i=np.searchsorted(ends,k); prev=ends[i]-sizes[i]; h=ps[i]-pos[i]; r=k-prev
                hit=h+r*pos[i]/sizes[i]; lo=h+max(0,r-(sizes[i]-pos[i])); hi=h+min(r,pos[i]); tied=int(sizes[i]) if r<sizes[i] else 0
            rows.append((*key,b,n,P,k,hit,lo,hi,tied,k*P/n))
    x=pd.DataFrame(rows,columns=keys+['budget_pct','n','positivos','k','tp_esperado','tp_min','tp_max','empate_cortado','tp_aleatorio'])
    assert len(refs)==19
    for p in ['E3','E4']:
        a=pd.concat([v for (pr,f),v in refs.items() if pr==p]); assert len(a)==2021 and a.index.is_unique and a.sum()==294
    # baseline aleatório analítico, mesmos folds e cotas
    r=x[x.modelo.eq('Bi_bruto')].copy(); r['modelo']='Aleatorio';r['cenario']='aleatorio';r['tp_esperado']=r.tp_aleatorio;r['tp_min']=np.maximum(0,r.k-(r.n-r.positivos));r['tp_max']=np.minimum(r.k,r.positivos);r['empate_cortado']=0
    x=pd.concat([x,r],ignore_index=True)
    def metrics(a):
        a['recall']=a.tp_esperado/a.positivos;a['precision']=a.tp_esperado/a.k.replace(0,np.nan);a['lift']=a.tp_esperado/a.tp_aleatorio.replace(0,np.nan);a['recall_min']=a.tp_min/a.positivos;a['recall_max']=a.tp_max/a.positivos;a['fracao_real']=a.k/a.n;return a
    x=metrics(x); x.to_csv(out/'E7_por_fold.csv',index=False)
    group=keys[:3]+['budget_pct']; sums=['n','positivos','k','tp_esperado','tp_min','tp_max','tp_aleatorio']; a=x.groupby(group)[sums].sum().reset_index(); a=metrics(a)
    macro=x.groupby(group).agg(recall_macro=('recall','mean'),recall_std=('recall','std'),precision_macro=('precision','mean'),lift_macro=('lift','mean'),folds_com_empate=('empate_cortado',lambda z:(z>0).sum())).reset_index()
    a=a.merge(macro,on=group);a.to_csv(out/'E7_curvas.csv',index=False); a[a.budget_pct.isin([5,10,20,30,40,50])].to_csv(out/'E7_orcamentos.csv',index=False)
    inv=[]
    for key,g in a.groupby(keys[:3]):
        for target in [.25,.5,.75,.9]:
            row=g[g.recall>=target].sort_values('budget_pct').iloc[0];inv.append((*key,target,row.budget_pct,row.k,row.recall))
    pd.DataFrame(inv,columns=keys[:3]+['recall_alvo','budget_pct','k','recall']).to_csv(out/'E7_recuperacao.csv',index=False)
    print('OK',len(x),len(a),len(inv))
    return a
if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=RESULTS)
    parser.add_argument('--out', type=Path, default=E7)
    parser.add_argument('--e3-dir', type=Path)
    parser.add_argument('--e4-dir', type=Path)
    parser.add_argument('--e68-dir', type=Path)
    args = parser.parse_args()
    run(args.root, args.out, e3_dir=args.e3_dir, e4_dir=args.e4_dir, e68_dir=args.e68_dir)
