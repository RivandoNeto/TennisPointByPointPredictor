# Teste da H1

Modelo congelado: `{"modelo": "gb", "folhas": 15, "arvores": 105, "calibracao": null, "p_saque": 0.6424047431149963}`

- teste: 744 partidas, 121,272 pontos
- primeiro ponto, escolhido: média 0.5000, faixa [0.5000, 0.5000]
- ECE do escolhido (10 faixas, peso por partida): 0.0200

**H1**: redução do Brier do escolhido sobre o Markov só-placar = **7.5%** (IC95% 5.2% a 9.8%). Critério: pelo menos 5%. H1 **aceita**.

Comparador alternativo (não é a H1): redução sobre o escolhido só com o placar = **1.2%** (IC95% -0.2% a 2.7%). Critério de 5% não atingido; IC não acima de zero.

## Partida inteira (peso igual por partida)

| modelo | Brier | log-loss | acurácia |
|---|---:|---:|---:|
| Sempre 50% | 0.2500 | 0.6931 | 50.0% |
| Elo constante | 0.1947 | 0.5732 | 71.2% |
| Markov (só placar) | 0.1560 | 0.4761 | 77.7% |
| Markov recalibrado | 0.1481 | 0.4520 | 77.7% |
| Escolhido só com o placar | 0.1461 | 0.4455 | 77.7% |
| LR 50/50 | 0.1454 | 0.4432 | 77.9% |
| Gradient boosting 50/50 **(escolhido)** | 0.1443 | 0.4409 | 77.8% |

Redução relativa do Brier do escolhido (Gradient boosting 50/50), IC95% por bootstrap de partidas (2000 reamostras):

- sobre Markov (só placar): **7.5%** [5.2%, 9.8%]
- sobre Markov recalibrado: **2.6%** [1.0%, 4.3%]
- sobre Escolhido só com o placar: **1.2%** [-0.2%, 2.7%]
- sobre LR 50/50: **0.8%** [0.0%, 1.6%]

## Por décimo da partida

| décimo | Markov (só placar) | LR 50/50 | Gradient boosting 50/50 | Elo constante | redução x Markov [IC95%] |
|---|---:|---:|---:|---:|---:|
| 0-10% | 0.2442 | 0.2524 | 0.2453 | 0.1947 | -0.4% [-2.8, 1.9] |
| 10-20% | 0.2244 | 0.2169 | 0.2186 | 0.1947 | 2.6% [-0.4, 5.7] |
| 20-30% | 0.2131 | 0.2009 | 0.2041 | 0.1947 | 4.2% [0.8, 7.6] |
| 30-40% | 0.1944 | 0.1793 | 0.1785 | 0.1947 | 8.2% [4.8, 11.7] |
| 40-50% | 0.1767 | 0.1616 | 0.1575 | 0.1947 | 10.9% [7.7, 14.3] |
| 50-60% | 0.1532 | 0.1377 | 0.1310 | 0.1947 | 14.5% [11.4, 17.8] |
| 60-70% | 0.1240 | 0.1073 | 0.1039 | 0.1947 | 16.2% [13.3, 19.3] |
| 70-80% | 0.1009 | 0.0859 | 0.0870 | 0.1947 | 13.8% [10.9, 16.6] |
| 80-90% | 0.0794 | 0.0680 | 0.0706 | 0.1947 | 11.1% [8.0, 14.2] |
| 90-100% | 0.0435 | 0.0380 | 0.0402 | 0.1947 | 7.5% [4.0, 11.4] |

Acurácia por décimo:

| décimo | Markov (só placar) | Gradient boosting 50/50 | Elo constante |
|---|---:|---:|---:|
| 0-10% | 56.2% | 57.1% | 71.2% |
| 10-20% | 65.6% | 64.0% | 71.2% |
| 20-30% | 68.3% | 68.2% | 71.2% |
| 30-40% | 74.0% | 74.3% | 71.2% |
| 40-50% | 76.5% | 77.6% | 71.2% |
| 50-60% | 80.1% | 81.3% | 71.2% |
| 60-70% | 84.2% | 84.7% | 71.2% |
| 70-80% | 87.7% | 87.2% | 71.2% |
| 80-90% | 90.5% | 90.3% | 71.2% |
| 90-100% | 94.8% | 94.6% | 71.2% |

O escolhido supera o Elo constante (Brier) a partir do décimo 30-40%.

Figuras: `figuras/teste_brier_por_decil.pdf`, `figuras/teste_acc_por_decil.pdf`.
