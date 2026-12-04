# Protocolo experimental

A unidade de análise é a estação. O índice `row` nos CSVs corresponde à posição da linha na planilha oficial, começando em zero. Os modelos usam os 13 atributos geoquímicos. Folha, coordenadas e identificador servem à auditoria e à definição das partições espaciais.

## Partições e pré-processamento

E1 a E3 usam 10 folds externos estratificados com embaralhamento e semente 42. A seleção de E2 e E3 usa cinco folds estratificados internos com semente `42 + fold`. E4 reserva uma folha por vez entre as nove folhas, com `LeaveOneGroupOut`, e usa cinco folds internos de `StratifiedGroupKFold` agrupados por folha, também com semente `42 + fold`. E5 a E8 reaproveitam as partições externas dos protocolos indicados em cada resultado.

Os 72 pipelines combinam duas substituições para valores censurados (LD/2 e LD/√2), quatro opções de escala (nenhuma, padrão, min–max e robusta), três opções de redução (nenhuma, seleção de sete atributos por informação mútua e PCA para 95% da variância) e três de balanceamento (nenhum, SMOTE e subamostragem aleatória). Imputação, escala e redução são ajustadas no treino de cada fold. O balanceamento é aplicado ao treino.

| Etapa | Procedimento |
|---|---|
| E1 | Nove classificadores com parâmetros iniciais e `DummyClassifier` de classe majoritária, todos com `EXP000`. |
| E2 | Busca pelos 72 pipelines com cada classificador inicial. A média interna de F1 positivo ordena as configurações, com desempate por ROC-AUC e ID do pipeline. O primeiro segue para avaliação externa, e os cinco primeiros alimentam E3. |
| E3 | Busca de pipeline e hiperparâmetros entre os cinco de E2. São 50 candidatos por modelo e fold, incluindo a configuração inicial do melhor pipeline de E2. |
| E4 | Repete a seleção de 72 pipelines e a busca de 50 candidatos dentro de cada partição espacial. Uma folha inteira fica reservada para avaliação externa. |
| E5 | Compara a regra original a limiares escolhidos com predições internas fora da amostra para F1, F2 ou taxa de indicação próxima de 30%. A taxa observada externamente pode variar. |
| E6 | Importância por permutação no teste externo, ablação com reajuste, coeficientes da regressão logística, regras de árvore e estimativas de Shapley por Monte Carlo para modelos selecionados. |
| E6.8 | Baseline Bi bruto e seis estratégias com conjuntos fixos ou seleção por informação mútua. São 24 candidatos por estratégia ajustada, ordenados por ROC-AUC, AP e F1 internos. `S5_todos` usa os 13 atributos com o mesmo orçamento de busca dessa etapa. |
| E7 | Curvas de recuperação e lift por cota de investigação de 0% a 100% em cada fold, com referência aleatória analítica e desempate uniforme nos escores idênticos. |
| E8 | Diferenças pareadas de ROC-AUC, average precision (AP) e F1 por fold e protocolo. Compara modelos originais e variantes com Bi bruto, e estratégias reduzidas com `S5_todos` do mesmo modelo. |

A E8 registra média, desvio-padrão, mediana, quartis e contagens de vitórias, empates e derrotas. Um empate admite diferença absoluta de até `1e-12`. A cobertura é apresentada por protocolo. As comparações são descritivas, pois há sobreposição dos conjuntos de treino e heterogeneidade entre folhas. O estudo reutiliza uma base já explorada e carece de validação prospectiva independente.
