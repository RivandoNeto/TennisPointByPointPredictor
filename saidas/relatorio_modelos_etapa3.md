# Etapa 3 - Markov só-placar, Elo e regressão logística 50/50

Ajuste no treino (até 2023), leitura na validação (2024). Teste intocado.

- p de saque (treino, igual para os dois jogadores): **0.6424**
- validação: 746 partidas, 117,911 pontos
- primeiro ponto de cada partida, LR in-match: média 0.5058, faixa [0.5058, 0.5058]; Markov: 0.5000

## Partida inteira (peso igual por partida)

| modelo | Brier | log-loss | acurácia |
|---|---:|---:|---:|
| Sempre 50% | 0.2500 | 0.6931 | 50.0% |
| Markov (só placar) | 0.1553 | 0.4731 | 78.1% |
| Markov recalibrado | 0.1486 | 0.4520 | 78.1% |
| LR in-match 50/50 | 0.1458 | 0.4440 | 78.5% |
| Elo constante | 0.1961 | 0.5720 | 68.8% |

Redução relativa do Brier da LR in-match (IC95% por bootstrap de partidas, 2000 reamostras):

- sobre Markov: **6.2%** [3.9%, 8.6%]
- sobre Markov recalibrado: **1.9%** [0.4%, 3.4%]

## Por décimo da partida

Brier por décimo (peso igual por partida dentro de cada décimo):

| décimo | Markov (só placar) | Markov recalibrado | LR in-match 50/50 | Elo constante | redução LR x Markov [IC95%] |
|---|---:|---:|---:|---:|---:|
| 0-10% | 0.2436 | 0.2427 | 0.2463 | 0.1961 | -1.1% [-4.2, 1.9] |
| 10-20% | 0.2319 | 0.2307 | 0.2277 | 0.1961 | 1.8% [-1.5, 5.0] |
| 20-30% | 0.2160 | 0.2131 | 0.2057 | 0.1961 | 4.8% [1.9, 7.9] |
| 30-40% | 0.1987 | 0.1933 | 0.1850 | 0.1961 | 6.9% [4.2, 9.9] |
| 40-50% | 0.1782 | 0.1700 | 0.1640 | 0.1961 | 8.0% [5.2, 11.0] |
| 50-60% | 0.1482 | 0.1362 | 0.1328 | 0.1961 | 10.4% [7.4, 13.4] |
| 60-70% | 0.1218 | 0.1104 | 0.1083 | 0.1961 | 11.1% [8.0, 14.6] |
| 70-80% | 0.0988 | 0.0888 | 0.0873 | 0.1961 | 11.7% [8.8, 14.9] |
| 80-90% | 0.0750 | 0.0660 | 0.0654 | 0.1961 | 12.8% [9.9, 16.1] |
| 90-100% | 0.0345 | 0.0281 | 0.0287 | 0.1961 | 16.9% [13.3, 21.0] |

Acurácia por décimo:

| décimo | Markov (só placar) | LR in-match 50/50 | Elo constante |
|---|---:|---:|---:|
| 0-10% | 57.8% | 58.5% | 68.8% |
| 10-20% | 63.5% | 63.9% | 68.8% |
| 20-30% | 68.7% | 69.7% | 68.8% |
| 30-40% | 73.4% | 74.6% | 68.8% |
| 40-50% | 77.7% | 78.1% | 68.8% |
| 50-60% | 81.9% | 82.2% | 68.8% |
| 60-70% | 85.0% | 84.7% | 68.8% |
| 70-80% | 87.4% | 87.6% | 68.8% |
| 80-90% | 90.7% | 90.7% | 68.8% |
| 90-100% | 96.3% | 96.4% | 68.8% |

Markov (só placar) supera o Elo constante (Brier) a partir do décimo 40-50%.
LR in-match 50/50 supera o Elo constante (Brier) a partir do décimo 30-40%.

Figuras: `figuras/etapa3_brier_por_decil.pdf`, `figuras/etapa3_acc_por_decil.pdf`.

## Coeficientes da LR (variáveis padronizadas)

Como o treino é espelhado, cada par j1/j2 tem coeficientes simétricos; vale ler o tamanho, não o sinal isolado.

| variável | coeficiente |
|---|---:|
| `logit_markov` | +1.480 |
| `f_sq_ganhou_j1` | +0.224 |
| `f_sq_ganhou_j2` | -0.224 |
| `f_dif_sets` | +0.154 |
| `f_dif_games` | +0.153 |
| `f_sq_ace_j1` | +0.137 |
| `f_sq_ace_j2` | -0.137 |
| `f_sets_j1` | +0.096 |
| `f_sets_j2` | -0.096 |
| `f_mom_pts_j1` | -0.082 |
| `f_games_j1` | +0.062 |
| `f_games_j2` | -0.062 |
| `f_match_point_j2` | +0.053 |
| `f_match_point_j1` | -0.053 |
| `f_sq_df_j2` | -0.048 |
| `f_sq_df_j1` | +0.048 |
| `f_sq_1in_j1` | +0.031 |
| `f_sq_1in_j2` | -0.031 |
| `f_dif_pts` | +0.028 |
| `f_saca_j1` | +0.023 |
| `f_break_point_j1` | +0.018 |
| `f_break_point_j2` | -0.018 |
| `f_press_j1` | -0.014 |
| `f_pts_j1` | +0.013 |
| `f_pts_j2` | -0.013 |
| `f_fad_rede_j1` | -0.012 |
| `f_fad_rede_j2` | +0.012 |
| `f_set_point_j1` | +0.010 |
| `f_set_point_j2` | -0.010 |
| `f_ritmo_ralis_longos` | -0.000 |
| `f_fad_rally` | -0.000 |
| `f_pt_idx` | +0.000 |
| `f_tiebreak` | +0.000 |
| `f_melhor_de` | +0.000 |
