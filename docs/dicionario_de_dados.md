# Dicionário de dados

Cada linha da [planilha oficial](../data/dataset_oficial_scheelita_serido.xlsx) corresponde a uma estação pareada. Os 13 preditores são teores geoquímicos medidos em sedimentos de corrente. O rótulo vem da análise mineralométrica do concentrado de bateia correspondente.

| Coluna | Papel | Descrição e unidade |
|---|---|---|
| `SAMPLE_ID` | Identificador | Código único da estação/amostra |
| `FOLHA` | Metadado espacial | Folha cartográfica usada como grupo em E4 |
| `LATITUDE` | Metadado espacial | Latitude em graus |
| `LONGITUDE` | Metadado espacial | Longitude em graus |
| `MO_PPM` | Preditor | Molibdênio, ppm |
| `BI_PPM` | Preditor | Bismuto, ppm |
| `SN_PPM` | Preditor | Estanho, ppm |
| `NB_PPM` | Preditor | Nióbio, ppm |
| `ZN_PPM` | Preditor | Zinco, ppm |
| `CU_PPM` | Preditor | Cobre, ppm |
| `CD_PPM` | Preditor | Cádmio, ppm |
| `CA_PCT` | Preditor | Cálcio, % |
| `FE_PCT` | Preditor | Ferro, % |
| `MG_PCT` | Preditor | Magnésio, % |
| `PB_PPM` | Preditor | Chumbo, ppm |
| `CO_PPM` | Preditor | Cobalto, ppm |
| `NI_PPM` | Preditor | Níquel, ppm |
| `SCHEELITE_PRESENT` | Alvo | 1 se a scheelita foi identificada e 0 se não foi identificada na análise pareada |

A classe positiva corresponde a 294 estações (14,55%). O rótulo 0 registra ausência de identificação pelo procedimento amostral. Células no formato `<LD`, por exemplo `<0.1`, indicam concentrações abaixo do limite de detecção. O arquivo conserva essas medições como texto. Os pipelines aplicam LD/2 ou LD/√2 e imputam valores ausentes pela mediana do treino. O tungstênio (W) foi excluído dos preditores, conforme a documentação da planilha.
