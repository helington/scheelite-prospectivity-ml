"""Consolidate E6.8 without retraining; explicitly reports partial coverage."""
import argparse,json
from pathlib import Path
from caminhos import E68
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default=E68);args=p.parse_args();out=Path(args.out)
    results=[];preds=[];search=[]
    for f in sorted(out.glob('*_f*.json')):
        r=json.loads(f.read_text());results.append(r['metrics']);preds.extend(r['predictions']);search.extend(r['search'])
    assert results,'Sem checkpoints'
    d=pd.DataFrame(results);q=pd.DataFrame(preds);s=pd.DataFrame(search);keys=['protocolo','modelo','cenario','fold'];assert not d.duplicated(keys).any() and not q.duplicated(keys+['row']).any()
    summary=d.groupby(keys[:3])[['auc','ap','f1','recall','precision','accuracy','k','fit_seconds']].agg(['mean','std','count']);summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index()
    base=d[d.cenario=='S5_todos'][['protocolo','modelo','fold','auc','ap','f1']].rename(columns={m:m+'_todos' for m in ['auc','ap','f1']});comp=d.merge(base,on=['protocolo','modelo','fold'],how='inner');
    for m in ['auc','ap','f1']: comp['delta_'+m]=comp[m]-comp[m+'_todos']
    for name,table in [('resultados_externos',d),('predicoes',q),('busca_interna',s),('resumo',summary),('comparacao',comp)]:
        tmp=out/f'E68_{name}.tmp';table.to_csv(tmp,index=False);tmp.replace(out/f'E68_{name}.csv')
    print(f'{len(d)}/1045 tarefas (inclui Bi bruto), {len(s)} candidatos, {len(q)} predições. Resultados parciais se abaixo do total.')
    print(summary[['protocolo','modelo','cenario','auc_mean','auc_count']].to_string(index=False))
if __name__=='__main__':main()
