# Reprodutibilidade

O ambiente registrado nos manifestos de E3 a E6.8 usa Python 3.15.2, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, imbalanced-learn 0.14.2 e XGBoost 3.4.1. Instale [requirements.txt](../requirements.txt) em um ambiente virtual e selecione esse interpretador como kernel para abrir os notebooks.

A planilha e os resultados históricos de E2 a E7 preservam os bytes originais. Os manifestos dessas rodadas retêm os caminhos antigos e os hashes registrados antes da reorganização. O ranking `results/E2_preprocessamento/E2_top5_por_fold.csv` confere com o SHA-256 do manifesto de E3.

## Começar pelos cadernos

- [01_Analise_Exploratoria.ipynb](../notebooks/01_Analise_Exploratoria.ipynb) lê a planilha e grava as figuras em `figures/eda/`.
- [02_Pre_Processamento.ipynb](../notebooks/02_Pre_Processamento.ipynb) executa a comparação exploratória dos pipelines com kNN. Cada rodada escreve tabelas em `results/E2_preprocessamento/notebook/<RUN_ID>/` e figuras em `figures/preprocessamento/<RUN_ID>/`. As três figuras na raiz dessa pasta vieram das saídas salvas do notebook original.
- [03_Modelagem_Otimizacao.ipynb](../notebooks/03_Modelagem_Otimizacao.ipynb) gera os baselines em `results/E1_baselines/` ao executar até a seção E1. A parte restante do caderno executa a busca experimental E2/E3 e grava em subpastas `notebook` ou `notebook_teste`. Para repetir a rodada histórica de E3, use o script, que fixa 50 candidatos incluindo a configuração inicial. O notebook tem seu próprio laço de busca.

## Nova rodada dos experimentos

Os exemplos abaixo são executados na raiz. Use uma pasta nova para preservar os resultados históricos. E3 a E6.8 validam o manifesto ao retomar a execução. Diferenças de código, dataset, ambiente ou entradas exigem uma nova pasta.

```bash
python experiments/executar_e2.py --out runs/e2
python experiments/resumir_e2.py --out runs/e2

python experiments/executar_e3.py --top runs/e2/E2_top5_por_fold.csv --out runs/e3
python experiments/resumir_e3.py --out runs/e3

python experiments/executar_e4.py --out runs/e4
python experiments/resumir_e4.py --out runs/e4 --e3 runs/e3/E3_resumo.csv

python experiments/executar_e5.py --e3-dir runs/e3 --e4-dir runs/e4 --out runs/e5
python experiments/resumir_e5.py --out runs/e5

python experiments/executar_e6.py --e3-dir runs/e3 --e4-dir runs/e4 --out runs/e6
python experiments/resumir_e6.py --out runs/e6

python experiments/executar_e68.py --e3-dir runs/e3 --e4-dir runs/e4 --out runs/e68
python experiments/resumir_e68.py --out runs/e68

python experiments/executar_e7.py --e3-dir runs/e3 --e4-dir runs/e4 --e68-dir runs/e68 --out runs/e7
python experiments/executar_e8.py --e3-dir runs/e3 --e4-dir runs/e4 --e68-dir runs/e68 --out runs/e8
```

Execute E7 e os gráficos diretamente sobre o acervo com os comandos abaixo. Para usar um novo conjunto, indique os diretórios individuais como no exemplo anterior. A opção `--root` também aceita uma pasta com os três CSVs `E3_predicoes.csv`, `E4_predicoes.csv` e `E68_predicoes.csv`, ou com a mesma estrutura de `results/`. Em seguida, passe o diretório de saída de E7 em `--dir` ao script de figuras.

```bash
python experiments/executar_e7.py --out runs/e7
python figures/scripts/gerar_figuras_e7.py --dir runs/e7 --out runs/figuras_e7
python figures/scripts/gerar_figuras_resultados.py --out runs/figuras
```

E2 tem 300 tarefas de busca, com quatro modelos compartilhando cada arquivo do grupo inicial. E3 e E4 esperam, respectivamente, 90 e 81 combinações externas de modelo e fold. Os testes reduzidos podem usar `executar_e2.py 1 --out runs/diagnostico_e2` ou `executar_e3.py --models NB --folds 0 --workers 1 --out runs/diagnostico_e3`. Guarde esses testes em uma pasta própria. A consolidação de E2 exige cinco folds internos por configuração, e os scripts E5 a E7 usam as entradas externas completas de suas etapas anteriores. Tempos de ajuste e inferência variam conforme o ambiente.
