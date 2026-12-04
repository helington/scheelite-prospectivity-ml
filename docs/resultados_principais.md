# Resultados principais

Os valores da tabela são médias entre os folds externos. Em E4, cada folha tem o mesmo peso na média, embora o número de estações e a prevalência variem entre folhas.

| Etapa | F1 positivo mais alto na rodada | ROC-AUC mais alta na rodada |
|---|---|---|
| E1 · Baselines | Naive Bayes, 0,297 | AdaBoost, 0,700 |
| E2 · Pipelines | Regressão logística, 0,348 | MLP, 0,707 |
| E3 · Otimização estratificada | Bagging, 0,360 | MLP, 0,701 |
| E4 · Validação espacial | Árvore de decisão, 0,245 | Regressão logística, 0,637 |

- **Transferência espacial.** Todos os nove classificadores apresentaram F1 médio menor em E4 do que em E3. A regressão logística passou de 0,351 para 0,222 em F1 e de 0,686 para 0,637 em ROC-AUC. [Comparação E3–E4](../results/E4_validacao_espacial/E4_comparacao_E3.csv).
- **Escolha de limiar.** Na regressão logística de E4, o limiar selecionado por F2 elevou a revocação média por folha de 35,3% para 69,1%. A taxa acumulada de estações indicadas subiu de 28,1% para 60,1%. [Resumo E5](../results/E5_limiares/E5_resumo.csv).
- **Papel do bismuto.** Permutar `BI_PPM` produziu a maior queda média de ROC-AUC nos dois protocolos, com 0,162 em E3 e 0,099 em E4 na média dos nove classificadores. O ranqueamento por Bi bruto alcançou ROC-AUC média de 0,713 em E3 e 0,655 em E4. [Permutação E6](../results/E6_interpretabilidade/E6_permutacao_resumo.csv), [modelos reduzidos E6.8](../results/E68_modelos_reduzidos/E68_resumo.csv).
- **Cota de 30%.** Em E4, a MLP com Bi e seleção por informação mútua recuperou 44,6% dos positivos, com lift 1,50. Bi bruto recuperou 43,2%, com lift 1,45. A seleção aleatória espera 29,8% de recuperação, considerando o arredondamento da cota em cada folha. [Orçamentos E7](../results/E7_utilidade_pratica/E7_orcamentos.csv).
- **Variação por fold.** Na E8 espacial, a mesma MLP teve diferença média de ROC-AUC de +0,071 sobre `S5_todos` da MLP, com cinco vitórias em nove folhas. Em relação a Bi bruto, a diferença média foi −0,044, também com cinco vitórias em nove folhas. As magnitudes das diferenças por folha explicam a divergência entre as contagens e a média. [Resumo E8](../results/E8_analise_estatistica/E8_resumo.csv).

Os resultados caracterizam o comportamento na base pareada disponível. A utilidade operacional em novas campanhas depende de validação prospectiva independente.
