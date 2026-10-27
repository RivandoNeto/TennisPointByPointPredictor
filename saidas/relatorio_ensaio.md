# Ensaio do script do teste (na validação)

Modelo congelado: `{"modelo": "gb", "folhas": 15, "arvores": 105, "calibracao": null, "p_saque": 0.6424047431149963}`

- validacao: 746 partidas, 117,911 pontos
- primeiro ponto, escolhido: média 0.5000, faixa [0.5000, 0.5000]
- ECE do escolhido (10 faixas, peso por partida): 0.0159

**H1**: redução do Brier do escolhido sobre o Markov só-placar = **7.1%** (IC95% 4.9% a 9.4%). Critério: pelo menos 5%. H1 **aceita**.

Comparador alternativo (não é a H1): redução sobre o escolhido só com o placar = **1.3%** (IC95% -0.1% a 2.7%). Critério de 5% não atingido; IC não acima de zero.

## Partida inteira (peso igual por partida)

| modelo | Brier | log-loss | acurácia |
|---|---:|---:|---:|
| Sempre 50% | 0.2500 | 0.6931 | 50.0% |
| Elo constante | 0.1961 | 0.5720 | 68.8% |
| Markov (só placar) | 0.1553 | 0.4731 | 78.1% |
| Markov recalibrado | 0.1486 | 0.4520 | 78.1% |
| Escolhido só com o placar | 0.1462 | 0.4443 | 78.2% |
| LR 50/50 | 0.1458 | 0.4440 | 78.5% |
| Gradient boosting 50/50 **(escolhido)** | 0.1443 | 0.4399 | 78.5% |

Redução relativa do Brier do escolhido (Gradient boosting 50/50), IC95% por bootstrap de partidas (2000 reamostras):

- sobre Markov (só placar): **7.1%** [4.9%, 9.4%]
- sobre Markov recalibrado: **2.9%** [1.3%, 4.4%]
- sobre Escolhido só com o placar: **1.3%** [-0.1%, 2.7%]
- sobre LR 50/50: **1.0%** [0.3%, 1.8%]

## Por décimo da partida

| décimo | Markov (só placar) | LR 50/50 | Gradient boosting 50/50 | Elo constante | redução x Markov [IC95%] |
|---|---:|---:|---:|---:|---:|
| 0-10% | 0.2436 | 0.2463 | 0.2406 | 0.1961 | 1.2% [-1.1, 3.4] |
| 10-20% | 0.2319 | 0.2277 | 0.2308 | 0.1961 | 0.5% [-2.6, 3.9] |
| 20-30% | 0.2160 | 0.2057 | 0.2080 | 0.1961 | 3.7% [0.4, 7.1] |
| 30-40% | 0.1987 | 0.1850 | 0.1842 | 0.1961 | 7.3% [4.1, 10.5] |
| 40-50% | 0.1782 | 0.1640 | 0.1587 | 0.1961 | 11.0% [7.9, 14.2] |
| 50-60% | 0.1482 | 0.1328 | 0.1263 | 0.1961 | 14.8% [11.6, 18.1] |
| 60-70% | 0.1218 | 0.1083 | 0.1039 | 0.1961 | 14.7% [11.7, 18.1] |
| 70-80% | 0.0988 | 0.0873 | 0.0864 | 0.1961 | 12.6% [9.7, 15.6] |
| 80-90% | 0.0750 | 0.0654 | 0.0671 | 0.1961 | 10.6% [7.9, 13.3] |
| 90-100% | 0.0345 | 0.0287 | 0.0307 | 0.1961 | 11.1% [7.6, 14.8] |

Acurácia por décimo:

| décimo | Markov (só placar) | Gradient boosting 50/50 | Elo constante |
|---|---:|---:|---:|
| 0-10% | 57.8% | 58.9% | 68.8% |
| 10-20% | 63.5% | 62.8% | 68.8% |
| 20-30% | 68.7% | 69.5% | 68.8% |
| 30-40% | 73.4% | 74.2% | 68.8% |
| 40-50% | 77.7% | 78.0% | 68.8% |
| 50-60% | 81.9% | 82.4% | 68.8% |
| 60-70% | 85.0% | 84.8% | 68.8% |
| 70-80% | 87.4% | 87.6% | 68.8% |
| 80-90% | 90.7% | 91.0% | 68.8% |
| 90-100% | 96.3% | 96.4% | 68.8% |

O escolhido supera o Elo constante (Brier) a partir do décimo 30-40%.

Figuras: `figuras/ensaio_brier_por_decil.pdf`, `figuras/ensaio_acc_por_decil.pdf`.
