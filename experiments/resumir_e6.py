"""Consolidate E6 checkpoints without refitting."""
import argparse,json
from pathlib import Path
from caminhos import E6
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default=E6);a=p.parse_args();out=Path(a.out);files=sorted(out.glob('E[34]_*_f[0-9][0-9].json'));assert files,'Sem checkpoints';data=[json.loads(f.read_text()) for f in files]
    names={'permutation':'permutacao','ablation':'ablacao','coefficients':'coeficientes_LR','trees':'arvores_DT','shap':'shap'}
    frames={k:pd.DataFrame([r for d in data for r in d[k]]) for k in names}
    for k,v in frames.items():
        if not v.empty:v.to_csv(out/f'E6_{names[k]}.csv',index=False)
    keys=['protocolo','modelo','atributo']; metrics=['delta_auc','delta_ap','delta_f1']
    # Average repetitions within fold first: SD measures fold variability, not pseudo-replicates.
    perm=frames['permutation'].groupby(keys+['fold','folha'],as_index=False)[metrics].mean();perm.to_csv(out/'E6_permutacao_por_fold.csv',index=False)
    def summarize(d,keys,metrics,file):
        t=d.groupby(keys)[metrics].agg(['mean','std','count']);t.columns=['_'.join(c) for c in t.columns];t.reset_index().to_csv(out/file,index=False)
    summarize(perm,keys,metrics,'E6_permutacao_resumo.csv');summarize(frames['ablation'],keys+['cenario'],metrics+['auc','ap','f1'],'E6_ablacao_resumo.csv')
    if not frames['coefficients'].empty:summarize(frames['coefficients'],keys,['coef_unidade','coef_por_dp_treino'],'E6_coeficientes_resumo.csv')
    if not frames['shap'].empty:
        d=frames['shap'].assign(abs_phi=lambda d:d.phi.abs()).groupby(keys+['fold'],as_index=False)[['phi','abs_phi']].mean();summarize(d,keys,['phi','abs_phi'],'E6_shap_resumo.csv')
    print(f'{len(files)}/171 tarefas concluídas; resultados em {out.resolve()}')
if __name__=='__main__':main()
