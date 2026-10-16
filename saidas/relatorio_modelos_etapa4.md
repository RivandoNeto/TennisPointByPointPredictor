# Etapa 4 - gradient boosting, calibração e escolha do modelo

Ajuste no treino (até 2023), escolha na validação (2024). Teste intocado.

- validação: 746 partidas, 117,911 pontos
- primeiro ponto, modelo escolhido: média 0.5000, faixa [0.5000, 0.5000]

## Boosting: tamanho da árvore e número de árvores

Taxa de aprendizado 0,05, mínimo de 1000 pontos por folha. O número de árvores é o que minimiza o Brier na validação (figura `etapa4_arvores.pdf`).

| folhas | árvores | Brier |
|---:|---:|---:|
| 4 | 574 | 0.14452 |
| 7 | 141 | 0.14458 |
| 15 | 105 | 0.14429 |

## Partida inteira (peso igual por partida)

| modelo | Brier | log-loss | acurácia |
|---|---:|---:|---:|
| Sempre 50% | 0.2500 | 0.6931 | 50.0% |
| Elo constante | 0.1961 | 0.5720 | 68.8% |
| Markov (só placar) | 0.1553 | 0.4731 | 78.1% |
| Markov recalibrado | 0.1486 | 0.4520 | 78.1% |
| Escolhido só com o placar | 0.1462 | 0.4443 | 78.2% |
| LR 50/50 | 0.1458 | 0.4440 | 78.5% |
| LR 50/50 com interações | 0.1447 | 0.4396 | 78.5% |
| Gradient boosting 50/50 **(escolhido)** | 0.1443 | 0.4399 | 78.5% |

Redução relativa do Brier do escolhido (Gradient boosting 50/50), IC95% por bootstrap de partidas (2000 reamostras):

- sobre Markov (só placar): **7.1%** [4.9%, 9.3%]
- sobre Markov recalibrado: **2.9%** [1.3%, 4.5%]
- sobre Escolhido só com o placar: **1.3%** [-0.1%, 2.7%]
- sobre LR 50/50: **1.0%** [0.3%, 1.7%]
- sobre LR 50/50 com interações: **0.3%** [-0.4%, 1.0%]

## Por décimo da partida

| décimo | Markov (só placar) | LR 50/50 | Gradient boosting 50/50 | Elo constante | redução x Markov [IC95%] |
|---|---:|---:|---:|---:|---:|
| 0-10% | 0.2436 | 0.2463 | 0.2406 | 0.1961 | 1.2% [-1.2, 3.5] |
| 10-20% | 0.2319 | 0.2277 | 0.2308 | 0.1961 | 0.5% [-3.0, 3.7] |
| 20-30% | 0.2160 | 0.2057 | 0.2080 | 0.1961 | 3.7% [0.4, 7.1] |
| 30-40% | 0.1987 | 0.1850 | 0.1842 | 0.1961 | 7.3% [3.9, 10.9] |
| 40-50% | 0.1782 | 0.1640 | 0.1587 | 0.1961 | 11.0% [8.0, 14.4] |
| 50-60% | 0.1482 | 0.1328 | 0.1263 | 0.1961 | 14.8% [11.7, 18.0] |
| 60-70% | 0.1218 | 0.1083 | 0.1039 | 0.1961 | 14.7% [11.8, 18.1] |
| 70-80% | 0.0988 | 0.0873 | 0.0864 | 0.1961 | 12.6% [9.9, 15.7] |
| 80-90% | 0.0750 | 0.0654 | 0.0671 | 0.1961 | 10.6% [7.9, 13.4] |
| 90-100% | 0.0345 | 0.0287 | 0.0307 | 0.1961 | 11.1% [7.8, 14.7] |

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

## Calibração

Erro de calibração esperado (ECE, 10 faixas, peso por partida) do escolhido: **0.0159**. O mesmo boosting treinado contando pontos tem ECE 0.0383, Brier 0.14660 e pede temperatura 1.269 (tímido): as partidas longas, mais equilibradas, dominam o ajuste por ponto (figura `etapa4_calibracao.pdf`).

| faixa | prevista | observada | peso |
|---|---:|---:|---:|
| 0.0-0.1 | 0.050 | 0.037 | 0.124 |
| 0.1-0.2 | 0.148 | 0.145 | 0.118 |
| 0.2-0.3 | 0.245 | 0.254 | 0.072 |
| 0.3-0.4 | 0.354 | 0.361 | 0.061 |
| 0.4-0.5 | 0.454 | 0.470 | 0.090 |
| 0.5-0.6 | 0.545 | 0.569 | 0.117 |
| 0.6-0.7 | 0.648 | 0.683 | 0.077 |
| 0.7-0.8 | 0.753 | 0.778 | 0.070 |
| 0.8-0.9 | 0.856 | 0.860 | 0.121 |
| 0.9-1.0 | 0.951 | 0.975 | 0.151 |

Ganho de calibrar, por validação cruzada em duas metades de partidas:

- temperatura: 0.03% [-0.18%, 0.27%]
- isotonica: -0.02% [-0.23%, 0.21%]

Temperatura ajustada na validação inteira: a = 1.059.

Decisão: **sem calibração** (nenhum ganho com IC95% acima de zero).

## Ablação: quanto cada família acrescenta

Redução do Brier do escolhido completo sobre o mesmo modelo retreinado sem a família (positivo = a família ajuda).

| sem | redução [IC95%] |
|---|---:|
| saque | 0.71% [-0.53, 1.84] |
| momentum | 0.00% [0.00, 0.00] |
| pressão | 0.14% [-0.02, 0.30] |
| fadiga | 0.24% [0.12, 0.39] |
| ritmo | 0.00% [0.00, 0.00] |
| todas as do jogo | 1.32% [-0.05, 2.70] |

Modelo congelado em `modelo_escolhido.json`.
