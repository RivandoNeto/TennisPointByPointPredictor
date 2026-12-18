# Predição de resultados em tênis com modelagem ponto a ponto

Trabalho de Conclusão de Curso em Engenharia de Computação, Centro de Informática
da UFPB. Autor: Rivando Bezerra Cavalcanti Neto. Orientador: Prof. Dr. Leonardo
Vidal Batista. Defendido e aprovado em 17/12/2026.

**Pergunta:** partindo de 50%, sem saber quem está jogando, quanto se consegue
prever do vencedor de uma partida de tênis só com o que acontece em quadra, e
como essa previsão evolui ponto a ponto?

## Resultados

Circuito masculino, jan/2020 a mai/2026, 3.255 partidas e 535.697 pontos do
[Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject).
Partição cronológica; o teste (744 partidas, jan/2025 a mai/2026) foi aberto uma
única vez.

- **H1 aceita.** O *gradient boosting* simétrico entre os jogadores reduz o
  Brier score em **7,5%** (IC95% 5,2 a 9,8) em relação a um modelo de Markov que
  usa só o placar. O critério (redução de pelo menos 5%) e o modelo foram fixados
  antes do teste, na tag [`pre-teste`](https://github.com/RivandoNeto/tcc2/tree/pre-teste).
- Quase todo o ganho vem de aproveitar melhor o placar: o mesmo modelo só com as
  variáveis de placar já reduz 6,4%; as variáveis do jogo (momentum, fadiga,
  ritmo, saque e pressão) acrescentam 1,2%, sem significância.
- O modelo supera o Elo, que conhece o histórico dos jogadores, a partir de 30% a
  40% da partida.

Texto completo na monografia (`monografia/`); números e tabelas de cada etapa
nos relatórios em `saidas/`.

## Estrutura

| Pasta / arquivo | Conteúdo |
|---|---|
| `src/01_diagnostico.py` | Diagnóstico da base bruta do MCP |
| `src/02_parser.py` | Etapa 1: parser da notação do MCP e validação de integridade |
| `src/03_features.py` | Etapa 2: rótulos, 33 variáveis sem vazamento e partição cronológica |
| `src/04_confere_atp.py` | Confere os vencedores contra os resultados oficiais da ATP |
| `src/05_elo.py` | Elo pré-partida a partir dos resultados da ATP |
| `src/06_markov.py` | Modelo de Markov só com o placar (módulo, usado pelos seguintes) |
| `src/07_logistica.py` | Etapa 3: regressão logística simétrica, Markov e Elo na validação |
| `src/08_boosting.py` | Etapa 4: *gradient boosting*, calibração e escolha do modelo |
| `src/09_teste.py` | Teste da H1 (recusa rodar de novo, ver abaixo) |
| `src/10_pos_teste.py` | Análises pós-teste: janelas, variáveis relativas, SHAP, regra do líder |
| `src/11_matriz_confusao.py` | Matrizes de confusão por favorito do Elo (pós-teste) |
| `src/12_partidas_exemplo.py` | Probabilidade ponto a ponto nas finais de Grand Slam de 2025 |
| `testes/` | Testes do parser, das variáveis (vazamento) e do Markov |
| `saidas/` | Relatórios `.md`, figuras, modelo escolhido e previsões do teste |
| `monografia/` | Monografia em LaTeX (abnTeX2, template do CI) |

## Como reproduzir

Requer Python 3.12. Os scripts acham as pastas a partir da própria localização,
então podem ser chamados de qualquer diretório.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**Dados.** Não ficam no Git (`dados/` está no `.gitignore`). As cópias exatas
usadas no trabalho estão na release
[`dados-brutos-2026-10-05`](https://github.com/RivandoNeto/tcc2/releases/tag/dados-brutos-2026-10-05):

```bash
mkdir -p dados
gh release download dados-brutos-2026-10-05 -R RivandoNeto/tcc2 -D dados
unzip dados/mcp-charting-m-2020s-bruto.zip -d dados
unzip dados/tennis-sackmann-archive-8ac86f7.zip -d dados
```

Sem o `gh`, os dois zips podem ser baixados pela página da release. Os SHA-256
dos CSVs do MCP estão em `saidas/relatorio_qualidade_etapa1.md`.

**Pipeline**, em ordem:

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

Cuidados:

- `08_boosting.py` **sem** `--figuras` refaz a escolha do modelo e reescreve
  `saidas/modelo_escolhido.json`, que é o modelo congelado antes do teste. Com
  `--figuras`, só redesenha as figuras.
- `09_teste.py` recusa rodar enquanto `saidas/relatorio_teste.md` existir: o
  teste foi aberto uma única vez, em 27/10/2026. `--ensaio` executa o mesmo
  procedimento na validação. As previsões do teste estão versionadas em
  `saidas/predicoes_teste.parquet`, e os scripts 11 e 12 partem delas.

**Testes** (rodam sem pytest; os dois últimos usam os `.parquet` gerados pelo
pipeline):

```bash
.venv/bin/python testes/test_parser.py
.venv/bin/python testes/test_features.py
.venv/bin/python testes/test_markov.py
```

**Monografia** (com [Tectonic](https://tectonic-typesetting.github.io)):

```bash
cd monografia && tectonic tcc.tex
```

## Dados e créditos

Match Charting Project e `tennis_atp` são de Jeff Sackmann, sob licença
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Como o
repositório `tennis_atp` original saiu do ar em 2026, foi usada a cópia publicada
em [Aneeshers/tennis-sackmann-archive](https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive)
(revisão `8ac86f7`).
