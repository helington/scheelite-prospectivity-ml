from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import argparse
ROOT = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser(description='Gera as curvas de utilidade prática de E7.')
ap.add_argument('--dir', type=Path, default=ROOT/'results'/'E7_utilidade_pratica')
ap.add_argument('--out', type=Path, default=ROOT/'figures'/'utilidade_pratica')
args = ap.parse_args()
out = args.out
out.mkdir(parents=True, exist_ok=True)
x = pd.read_csv(args.dir/'E7_curvas.csv')
series=[('Aleatorio','aleatorio','Aleatório'),('Bi_bruto','S0_Bi_bruto','Bi bruto'),('LR','original_13','LR original'),('NB','S3_Bi_Mo','NB: Bi + Mo'),('Bagging','S6_MI','Bagging: seleção MI'),('MLP','S4_Bi_MI','MLP: Bi + MI')]
for p in ['E3','E4']:
 for metric,label in [('recall','Recall acumulado (%)'),('lift','Lift em relação ao aleatório')]:
  fig,ax=plt.subplots(figsize=(7,4.2))
  for m,c,n in series:
   g=x[(x.protocolo==p)&(x.modelo==m)&(x.cenario==c)&(x.budget_pct>0)]
   ax.plot(g.fracao_real*100,g[metric]*(100 if metric=='recall' else 1),label=n,linestyle='--' if m=='Aleatorio' else '-')
  ax.set(xlabel='Estações investigadas (%)',ylabel=label,xlim=(0,100) if metric=='recall' else (0,50));ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'E7_{metric}_{p}.png',dpi=200);plt.close(fig)
