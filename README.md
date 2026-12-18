# Tennis Point-by-Point Predictor

**Predição de resultados em tênis com modelagem ponto a ponto**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn 1.9](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![TCC aprovado](https://img.shields.io/badge/TCC-aprovado-2EA44F)
![Dados CC BY-NC-SA 4.0](https://img.shields.io/badge/dados-CC%20BY--NC--SA%204.0-lightgrey)

- **Autor:** Rivando Bezerra Cavalcanti Neto
- **Orientador:** Prof. Dr. Leonardo Vidal Batista
- **Banca:** Adriel dos Santos Araujo Cabral e Cassiano Sabino
- **Curso:** Engenharia de Computação, Centro de Informática, Universidade Federal da Paraíba (UFPB)
- **Defesa:** 17 de dezembro de 2026, aprovado

> Partindo de 50%, sem saber quem está jogando, quanto se consegue prever do
> vencedor de uma partida de tênis só com o que acontece em quadra, e como essa
> previsão evolui ponto a ponto?

![Probabilidade de vitória do campeão ao longo das quatro finais de Grand Slam de 2025](saidas/figuras/pos_partidas.png)

*Probabilidade de vitória do campeão, ponto a ponto, nas quatro finais de Grand
Slam de 2025 (conjunto de teste). Em Roland Garros, a chance de Alcaraz chega a
2% no 0-40 do 5-3 do quarto set; ele salvou os três match points e venceu.*

## Resultados

Circuito masculino, jan/2020 a mai/2026: 3.255 partidas e 535.697 pontos do
[Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject).
A partição é cronológica, e o teste (744 partidas, jan/2025 a mai/2026) foi
aberto uma única vez.

| Modelo | Brier no teste | Redução × Markov |
|---|---:|---:|
| Sempre 50% | 0,2500 | |
| Elo (constante na partida) | 0,1947 | |
| Markov (só placar) | 0,1560 | referência |
| Markov recalibrado | 0,1481 | 5,0% |
| *Gradient boosting* só com o placar | 0,1461 | 6,4% |
| Regressão logística | 0,1454 | 6,8% |
| ***Gradient boosting* (escolhido)** | **0,1443** | **7,5%** |

- **H1 aceita.** O *gradient boosting* simétrico entre os jogadores reduz o
  Brier score em **7,5%** (IC95% 5,2 a 9,8) em relação ao Markov que usa só o
  placar. O critério (redução de pelo menos 5%) e o modelo foram fixados antes do
  teste, na tag [`pre-teste`](https://github.com/RivandoNeto/TennisPointByPointPredictor/tree/pre-teste).
- **Quase todo o ganho vem do placar.** O mesmo modelo só com as variáveis de
  placar já reduz 6,4%; as variáveis do jogo (momentum, fadiga, ritmo, saque e
  pressão) acrescentam 1,2% (IC95% −0,2 a 2,7), sem significância.
- **Alcança o Elo em um terço da partida.** O Elo conhece o histórico dos
  jogadores; o modelo, que não conhece, passa a superá-lo entre 30% e 40% da
  partida.

O texto completo está na monografia (`monografia/`), e os números de cada etapa,
nos relatórios em `saidas/`.

## Estrutura

| Arquivo | O que faz |
|---|---|
| `src/01_diagnostico.py` | Diagnóstico da base bruta do MCP |
| `src/02_parser.py` | Etapa 1: parser da notação do MCP e validação de integridade |
| `src/03_features.py` | Etapa 2: rótulos, 33 variáveis sem vazamento e partição cronológica |
| `src/04_confere_atp.py` | Confere os vencedores contra os resultados oficiais da ATP |
| `src/05_elo.py` | Elo pré-partida a partir dos resultados da ATP |
| `src/06_markov.py` | Modelo de Markov só com o placar (módulo usado pelos seguintes) |
| `src/07_logistica.py` | Etapa 3: regressão logística simétrica, Markov e Elo na validação |
| `src/08_boosting.py` | Etapa 4: *gradient boosting*, calibração e escolha do modelo |
| `src/09_teste.py` | Teste da H1 (recusa rodar de novo, ver abaixo) |
| `src/10_pos_teste.py` | Pós-teste: janelas, variáveis relativas, SHAP e regra do líder |
| `src/11_matriz_confusao.py` | Pós-teste: matrizes de confusão por favorito do Elo |
| `src/12_partidas_exemplo.py` | Pós-teste: probabilidade ponto a ponto nas finais de 2025 |
| `testes/` | Testes do parser, das variáveis (vazamento) e do Markov |
| `saidas/` | Relatórios `.md`, figuras, modelo escolhido e previsões do teste |
| `monografia/` | Monografia em LaTeX (abnTeX2, template do CI) |

## Como reproduzir

### 1. Ambiente

Requer Python 3.12. Os scripts encontram as pastas a partir da própria
localização e podem ser chamados de qualquer diretório.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Dados

Os dados não ficam no Git. As cópias exatas usadas no trabalho estão na release
[`dados-brutos-2026-10-05`](https://github.com/RivandoNeto/TennisPointByPointPredictor/releases/tag/dados-brutos-2026-10-05):

```bash
mkdir -p dados
gh release download dados-brutos-2026-10-05 -R RivandoNeto/TennisPointByPointPredictor -D dados
unzip dados/mcp-charting-m-2020s-bruto.zip -d dados
unzip dados/tennis-sackmann-archive-8ac86f7.zip -d dados
```

Sem o `gh`, os dois zips podem ser baixados pela página da release. Os SHA-256
dos CSVs do MCP estão em `saidas/relatorio_qualidade_etapa1.md`.

### 3. Pipeline

```bash
.venv/bin/python src/02_parser.py        # saidas/pontos.parquet, partidas.parquet
.venv/bin/python src/03_features.py      # saidas/features.parquet
.venv/bin/python src/04_confere_atp.py
.venv/bin/python src/05_elo.py           # saidas/elo.parquet
.venv/bin/python src/07_logistica.py
.venv/bin/python src/08_boosting.py --figuras
.venv/bin/python src/09_teste.py --ensaio
.venv/bin/python src/10_pos_teste.py
.venv/bin/python src/11_matriz_confusao.py
.venv/bin/python src/12_partidas_exemplo.py
```

> [!WARNING]
> - `08_boosting.py` **sem** `--figuras` refaz a escolha do modelo e reescreve
>   `saidas/modelo_escolhido.json`, o modelo congelado antes do teste. Com
>   `--figuras`, só redesenha as figuras.
> - `09_teste.py` recusa rodar enquanto `saidas/relatorio_teste.md` existir: o
>   teste foi aberto uma única vez, em 27/10/2026. Com `--ensaio`, executa o mesmo
>   procedimento na validação. As previsões do teste estão versionadas em
>   `saidas/predicoes_teste.parquet`, e os scripts 11 e 12 partem delas.

### 4. Testes

Rodam sem pytest; os dois últimos usam os `.parquet` gerados pelo pipeline.

```bash
.venv/bin/python testes/test_parser.py
.venv/bin/python testes/test_features.py
.venv/bin/python testes/test_markov.py
```

### 5. Monografia

Compilada com [Tectonic](https://tectonic-typesetting.github.io):

```bash
cd monografia && tectonic tcc.tex
```

## Dados e créditos

O Match Charting Project e o `tennis_atp` são de Jeff Sackmann, sob licença
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Como o
repositório `tennis_atp` original saiu do ar em 2026, foi usada a cópia publicada
em [Aneeshers/tennis-sackmann-archive](https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive)
(revisão `8ac86f7`).
