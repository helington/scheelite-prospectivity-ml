# scheelite-prospectivity-ml

Classificação da ocorrência de scheelita na Província Mineral do Seridó (RN–PB) com dados geoquímicos de sedimentos de corrente. A base reúne 2.021 estações, das quais 294 tiveram scheelita identificada na análise mineralométrica do concentrado de bateia pareado. O projeto é da disciplina CIN0144 — Aprendizado de Máquina e Ciência de Dados.

| Pasta | Conteúdo |
|---|---|
| [data/](data/) | Planilha oficial, fonte e verificação de integridade |
| [notebooks/](notebooks/) | Análise exploratória, pré-processamento e desenvolvimento da modelagem |
| [experiments/](experiments/) | Execução e consolidação dos experimentos |
| [results/](results/) | Métricas, predições, checkpoints e manifestos de E1 a E8, incluindo E6.8 |
| [figures/](figures/) | Figuras por etapa e scripts de geração |
| [reports/](reports/) | Materiais das entregas e síntese acadêmica |
| [docs/](docs/) | Metodologia, dicionário, reprodução e interpretação dos resultados |

## Primeiros passos

Use o Python 3.15.2 e instale as dependências a partir da raiz.

```bash
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

As tabelas e figuras já geradas podem ser consultadas sem reexecutar os treinamentos. Para regenerar a análise estatística descritiva e as curvas de priorização a partir das tabelas do projeto:

```bash
python experiments/executar_e8.py
python figures/scripts/gerar_figuras_e7.py
```

- [Procedimento de reprodução](docs/reprodutibilidade.md)
- [Protocolo experimental](docs/protocolo_experimental.md)
- [Dicionário de dados](docs/dicionario_de_dados.md)
- [Principais resultados](docs/resultados_principais.md)
