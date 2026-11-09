# Análises pós-teste (pedidas pelo orientador em 06/11/2026)

Exploratórias, feitas depois do teste da H1. O modelo congelado e a H1 não mudam. Hiperparâmetros do modelo congelado em tudo: 15 folhas, 105 árvores.

## 1. Janelas das variáveis do jogo (validação)

Redução do Brier sobre o boosting só com o placar (IC95%). (20, 30) = modelo congelado, reproduzido.

| Momentum | Demais janelas | Brier | Redução × só placar |
|---|---|---|---|
| 10 | 10 | 0.1447 | 1.05% [-0.42; 2.37] |
| 20 | 20 | 0.1445 | 1.15% [-0.22; 2.53] |
| 20 | 30 | 0.1443 | 1.32% [-0.10; 2.68] |
| 30 | 30 | 0.1445 | 1.18% [-0.17; 2.48] |
| 50 | 50 | 0.1443 | 1.31% [-0.11; 2.64] |

## 2. Variáveis relativas no lugar das do jogo

Cada indicador vira (taxa nos últimos w pontos) − (taxa nos w anteriores). Validação, reduções do Brier com IC95%:

| w | Brier | × só placar | × modelo congelado |
|---|---|---|---|
| 10 | 0.1459 | 0.20% [0.03; 0.36] | -1.14% [-2.44; 0.25] |
| 20 | 0.1458 | 0.27% [0.06; 0.48] | -1.07% [-2.46; 0.24] |
| 30 | 0.1460 | 0.12% [-0.06; 0.31] | -1.21% [-2.63; 0.14] |
| 50 | 0.1462 | 0.02% [-0.13; 0.18] | -1.31% [-2.73; 0.02] |

w escolhido na validação: **20**. Teste (exploratório, medido uma vez):

- Brier 0.1459, acurácia 77.8%
- × só placar: 0.08% [-0.10; 0.27]
- × modelo congelado: -1.16% [-2.68; 0.22]
- × Markov: 6.42% [4.59; 8.28]

## 3. Correlação com o placar (treino)

Pares j1/j2 entram como j1 − j2 e são correlacionados com o logit do Markov; variáveis iguais para os dois jogadores, com |logit|.

| Original | r | Relativa | r |
|---|---|---|---|
| f_fad_rede | -0.232 | r_rede | -0.024 |
| f_sq_1in | +0.100 | r_sq_1in | +0.011 |
| f_sq_ace | +0.200 | r_sq_ace | +0.019 |
| f_sq_df | -0.094 | r_sq_df | -0.011 |
| f_sq_ganhou | +0.527 | r_sq_ganhou | +0.058 |
| f_mom_pts_j1 | +0.434 | r_pt_j1 | +0.054 |
| f_press_j1 | +0.263 | r_press_j1 | +0.027 |
| f_fad_rally | +0.006 | r_rally | -0.016 |
| f_ritmo_ralis_longos | -0.001 | r_rali_longo | -0.012 |

## 4. SHAP do modelo congelado (validação)

Média de |SHAP| em log-odds, peso igual por partida. Grupos: |soma dos SHAP do grupo|.

| Grupo | Média de |SHAP| | % da soma |
|---|---|---|
| logit do Markov | 1.2884 | 76.2% |
| saque | 0.3368 | 19.9% |
| placar (demais) | 0.0332 | 2.0% |
| fadiga | 0.0207 | 1.2% |
| pressão | 0.0114 | 0.7% |
| momentum | 0.0000 | 0.0% |
| ritmo | 0.0000 | 0.0% |

| Variável | Média de |SHAP| |
|---|---|
| logit_markov (logit do Markov) | 1.2884 |
| f_sq_ganhou_j1 (pontos no saque (j1)) | 0.2146 |
| f_sq_ganhou_j2 (pontos no saque (j2)) | 0.2009 |
| f_sq_ace_j1 (aces (j1)) | 0.0754 |
| f_sq_ace_j2 (aces (j2)) | 0.0674 |
| f_pt_idx (número do ponto) | 0.0316 |
| f_sq_1in_j2 (1º saque dentro (j2)) | 0.0302 |
| f_sq_1in_j1 (1º saque dentro (j1)) | 0.0285 |
| f_sq_df_j1 (duplas faltas (j1)) | 0.0158 |
| f_sq_df_j2 (duplas faltas (j2)) | 0.0152 |
| f_fad_rede_j1 (erros na rede (j1)) | 0.0148 |
| f_fad_rede_j2 (erros na rede (j2)) | 0.0138 |
| f_press_j1 (pressão) | 0.0114 |
| f_melhor_de (melhor de 3 ou 5) | 0.0028 |
| f_sets_j2 (sets (j2)) | 0.0013 |
| f_sets_j1 (sets (j1)) | 0.0012 |
| f_games_j2 (games (j2)) | 0.0004 |
| f_fad_rally (rali médio) | 0.0004 |
| f_games_j1 (games (j1)) | 0.0002 |
| f_match_point_j2 (match point (j2)) | 0.0000 |
| f_match_point_j1 (match point (j1)) | 0.0000 |
| f_tiebreak (tiebreak) | 0.0000 |
| f_pts_j1 (pontos no game (j1)) | 0.0000 |
| f_mom_pts_j1 (momentum) | 0.0000 |
| f_saca_j1 (jogador 1 saca) | 0.0000 |
| f_pts_j2 (pontos no game (j2)) | 0.0000 |
| f_dif_pts (diferença de pontos no game) | 0.0000 |
| f_dif_games (diferença de games) | 0.0000 |
| f_dif_sets (diferença de sets) | 0.0000 |
| f_break_point_j1 (break point (j1)) | 0.0000 |
| f_break_point_j2 (break point (j2)) | 0.0000 |
| f_set_point_j1 (set point (j1)) | 0.0000 |
| f_set_point_j2 (set point (j2)) | 0.0000 |
| f_ritmo_ralis_longos (ralis longos) | 0.0000 |

## 5. Quem está na frente no placar vence

Acurácia com peso igual por partida. Empate (sets, games e pontos iguais) vale 0,5, a acurácia esperada de um sorteio. "Só sets e games" ignora os pontos do game.

| Conjunto | Líder | Líder (só sets e games) | Markov | Boosting | Elo | Pontos empatados |
|---|---|---|---|---|---|---|
| validacao | 78.1% | 76.9% | 78.1% | 78.5% | 68.8% | 6.0% |
| teste | 77.6% | 76.6% | 77.7% | 77.8% | 71.2% | 6.2% |

Teste, acurácia por décimo:

| Décimo | Líder | Markov | Regressão logística | Boosting | Elo |
|---|---|---|---|---|---|
| 0–10% | 56.1% | 56.2% | 56.5% | 57.1% | 71.2% |
| 10–20% | 65.3% | 65.6% | 63.7% | 64.0% | 71.2% |
| 20–30% | 68.0% | 68.3% | 68.1% | 68.2% | 71.2% |
| 30–40% | 73.7% | 74.0% | 74.3% | 74.3% | 71.2% |
| 40–50% | 76.4% | 76.5% | 77.6% | 77.6% | 71.2% |
| 50–60% | 80.0% | 80.1% | 81.2% | 81.3% | 71.2% |
| 60–70% | 84.1% | 84.2% | 85.1% | 84.7% | 71.2% |
| 70–80% | 87.7% | 87.7% | 87.6% | 87.2% | 71.2% |
| 80–90% | 90.5% | 90.5% | 90.7% | 90.3% | 71.2% |
| 90–100% | 94.8% | 94.8% | 94.7% | 94.6% | 71.2% |

Figuras: `figuras/pos_shap.pdf`, `figuras/pos_acc_lider.pdf`.
