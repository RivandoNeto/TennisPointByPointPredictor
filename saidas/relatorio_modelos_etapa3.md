# Etapa 3 - Markov só-placar, Elo e regressão logística 50/50

Ajuste no treino (até 2023), leitura na validação (2024). Teste intocado.

- p de saque (treino, igual para os dois jogadores): **0.6424**
- validação: 746 partidas, 117,911 pontos
- primeiro ponto de cada partida, LR in-match: média 0.5005, faixa [0.5005, 0.5005]; Markov: 0.5000

## Partida inteira (peso igual por partida)

| modelo | Brier | log-loss | acurácia |
|---|---:|---:|---:|
| Sempre 50% | 0.2500 | 0.6931 | 50.0% |
| Markov (só placar) | 0.1553 | 0.4731 | 78.1% |
| Markov recalibrado | 0.1515 | 0.4609 | 78.1% |
| LR in-match 50/50 | 0.1476 | 0.4510 | 78.5% |
| Elo constante | 0.1961 | 0.5720 | 68.8% |

Redução relativa do Brier da LR in-match (IC95% por bootstrap de partidas, 2000 reamostras):

- sobre Markov: **4.9%** [3.2%, 6.8%]
- sobre Markov recalibrado: **2.5%** [1.1%, 4.0%]

## Por décimo da partida

Brier por décimo (peso igual por partida dentro de cada décimo):

| décimo | Markov (só placar) | Markov recalibrado | LR in-match 50/50 | Elo constante | redução LR x Markov [IC95%] |
|---|---:|---:|---:|---:|---:|
| 0-10% | 0.2436 | 0.2431 | 0.2447 | 0.1961 | -0.4% [-3.2, 2.3] |
| 10-20% | 0.2319 | 0.2309 | 0.2253 | 0.1961 | 2.9% [0.1, 5.5] |
| 20-30% | 0.2160 | 0.2141 | 0.2048 | 0.1961 | 5.2% [2.9, 7.6] |
| 30-40% | 0.1987 | 0.1955 | 0.1862 | 0.1961 | 6.3% [4.3, 8.4] |
| 40-50% | 0.1782 | 0.1736 | 0.1662 | 0.1961 | 6.8% [4.9, 8.7] |
| 50-60% | 0.1482 | 0.1417 | 0.1368 | 0.1961 | 7.7% [5.9, 9.6] |
| 60-70% | 0.1218 | 0.1154 | 0.1126 | 0.1961 | 7.6% [5.8, 9.5] |
| 70-80% | 0.0988 | 0.0932 | 0.0917 | 0.1961 | 7.2% [5.5, 9.1] |
| 80-90% | 0.0750 | 0.0700 | 0.0699 | 0.1961 | 6.8% [5.0, 8.8] |
| 90-100% | 0.0345 | 0.0310 | 0.0319 | 0.1961 | 7.6% [5.3, 10.1] |

Acurácia por décimo:

| décimo | Markov (só placar) | LR in-match 50/50 | Elo constante |
|---|---:|---:|---:|
| 0-10% | 57.8% | 58.4% | 68.8% |
| 10-20% | 63.5% | 63.6% | 68.8% |
| 20-30% | 68.7% | 69.6% | 68.8% |
| 30-40% | 73.4% | 74.7% | 68.8% |
| 40-50% | 77.7% | 77.9% | 68.8% |
| 50-60% | 81.9% | 82.4% | 68.8% |
| 60-70% | 85.0% | 84.7% | 68.8% |
| 70-80% | 87.4% | 87.6% | 68.8% |
| 80-90% | 90.7% | 90.6% | 68.8% |
| 90-100% | 96.3% | 96.4% | 68.8% |

Markov (só placar) supera o Elo constante (Brier) a partir do décimo 40-50%.
LR in-match 50/50 supera o Elo constante (Brier) a partir do décimo 30-40%.

Figuras: `figuras/etapa3_brier_por_decil.pdf`, `figuras/etapa3_acc_por_decil.pdf`.

## Coeficientes da LR (variáveis padronizadas)

Como o treino é espelhado, cada par j1/j2 tem coeficientes simétricos; vale ler o tamanho, não o sinal isolado.

| variável | coeficiente |
|---|---:|
| `logit_markov` | +1.409 |
| `f_sq_ganhou_j1` | +0.217 |
| `f_sq_ganhou_j2` | -0.217 |
| `f_sq_ace_j1` | +0.108 |
| `f_sq_ace_j2` | -0.108 |
| `f_mom_pts_j1` | -0.060 |
| `f_sq_df_j2` | -0.046 |
| `f_sq_df_j1` | +0.046 |
| `f_dif_games` | +0.046 |
| `f_match_point_j2` | +0.040 |
| `f_match_point_j1` | -0.040 |
| `f_sq_1in_j1` | +0.037 |
| `f_sq_1in_j2` | -0.037 |
| `f_dif_sets` | +0.033 |
| `f_press_j1` | -0.022 |
| `f_sets_j1` | +0.021 |
| `f_sets_j2` | -0.021 |
| `f_games_j1` | +0.019 |
| `f_games_j2` | -0.019 |
| `f_fad_rede_j1` | -0.011 |
| `f_fad_rede_j2` | +0.011 |
| `f_dif_pts` | +0.009 |
| `f_break_point_j1` | +0.008 |
| `f_break_point_j2` | -0.008 |
| `f_pts_j1` | +0.004 |
| `f_pts_j2` | -0.004 |
| `f_set_point_j1` | +0.004 |
| `f_set_point_j2` | -0.004 |
| `f_saca_j1` | +0.002 |
| `f_pt_idx` | +0.000 |
| `f_tiebreak` | +0.000 |
| `f_ritmo_ralis_longos` | -0.000 |
| `f_fad_rally` | -0.000 |
| `f_melhor_de` | +0.000 |
