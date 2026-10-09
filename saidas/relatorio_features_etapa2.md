# Etapa 2 - features in-match e partição cronológica

Entrada: `pontos.parquet` da etapa 1. Saída: `features.parquet`.

## Rotulagem e descarte

O vencedor da partida vem do último ponto anotado, aceito apenas quando esse ponto era match point de quem o venceu. Contar sets não basta: um abandono com o vencedor parcial a um set do fim fecha a conta sem o ponto encerrar nada. Partida cujo último ponto não é match point está truncada — abandono ou anotação interrompida — e sai do conjunto, porque sem desfecho confiável não há rótulo.

| | partidas | pontos |
|---|---:|---:|
| etapa 1 | 3,336 | 547,009 |
| com rótulo | 3,255 | 535,697 |
| descartado | 81 | 11,312 |

## Partição cronológica

Corte por data de partida, nunca por ponto: todos os pontos de uma partida caem no mesmo conjunto. O teste é estritamente posterior ao treino, como no uso real.

| conjunto | período | partidas | pontos | jogador 1 venceu |
|---|---|---:|---:|---:|
| treino | 2020-01-03 a 2023-12-31 | 1,765 | 296,514 | 50.7% |
| validacao | 2024-01-01 a 2024-12-31 | 746 | 117,911 | 52.8% |
| teste | 2025-01-01 a 2026-05-21 | 744 | 121,272 | 51.6% |

Baseline trivial (prever sempre 51.6%): Brier = 0.2497 por partida no teste. Qualquer modelo tem de bater isso antes de se comparar ao Elo.

## Features

33 variáveis, todas na ótica do jogador 1.

| variável | grupo | faltantes | média | desvio |
|---|---|---:|---:|---:|
| `f_tiebreak` | estado do placar | 0.00% | 0.038 | 0.190 |
| `f_sets_j1` | estado do placar | 0.00% | 0.500 | 0.635 |
| `f_sets_j2` | estado do placar | 0.00% | 0.479 | 0.633 |
| `f_games_j1` | estado do placar | 0.00% | 2.441 | 1.802 |
| `f_games_j2` | estado do placar | 0.00% | 2.322 | 1.810 |
| `f_pts_j1` | estado do placar | 0.00% | 1.461 | 1.328 |
| `f_pts_j2` | estado do placar | 0.00% | 1.452 | 1.327 |
| `f_dif_sets` | estado do placar | 0.00% | 0.020 | 0.798 |
| `f_dif_games` | estado do placar | 0.00% | 0.119 | 1.477 |
| `f_dif_pts` | estado do placar | 0.00% | 0.009 | 1.282 |
| `f_saca_j1` | estado do placar | 0.00% | 0.505 | 0.500 |
| `f_pt_idx` | estado do placar | 0.00% | 94.817 | 68.029 |
| `f_melhor_de` | estado do placar | 0.00% | 3.680 | 0.948 |
| `f_break_point_j1` | estado do placar | 0.00% | 0.042 | 0.200 |
| `f_break_point_j2` | estado do placar | 0.00% | 0.042 | 0.201 |
| `f_set_point_j1` | estado do placar | 0.00% | 0.016 | 0.124 |
| `f_set_point_j2` | estado do placar | 0.00% | 0.015 | 0.120 |
| `f_match_point_j1` | estado do placar | 0.00% | 0.006 | 0.076 |
| `f_match_point_j2` | estado do placar | 0.00% | 0.006 | 0.075 |
| `f_mom_pts_j1` | momentum (20 pts) | 0.61% | 0.509 | 0.126 |
| `f_fad_rally` | fadiga (30 pts) | 0.61% | 4.716 | 1.275 |
| `f_ritmo_ralis_longos` | ritmo (30 pts) | 0.61% | 0.296 | 0.132 |
| `f_fad_rede_j1` | fadiga (30 pts) | 0.61% | 0.117 | 0.074 |
| `f_fad_rede_j2` | fadiga (30 pts) | 0.61% | 0.121 | 0.078 |
| `f_sq_1in_j1` | saque (acumulado) | 0.61% | 0.630 | 0.118 |
| `f_sq_ace_j1` | saque (acumulado) | 0.61% | 0.088 | 0.086 |
| `f_sq_df_j1` | saque (acumulado) | 0.61% | 0.034 | 0.046 |
| `f_sq_ganhou_j1` | saque (acumulado) | 0.61% | 0.654 | 0.124 |
| `f_sq_1in_j2` | saque (acumulado) | 4.30% | 0.626 | 0.119 |
| `f_sq_ace_j2` | saque (acumulado) | 4.30% | 0.081 | 0.079 |
| `f_sq_df_j2` | saque (acumulado) | 4.30% | 0.036 | 0.046 |
| `f_sq_ganhou_j2` | saque (acumulado) | 4.30% | 0.648 | 0.125 |
| `f_press_j1` | pressão (acumulado) | 9.15% | 0.513 | 0.200 |

Os faltantes se concentram no início da partida, onde ainda não há histórico para a janela — e nos pontos de saque, onde a taxa de um jogador só existe depois do primeiro game de saque dele. Imputação é decisão da etapa 3, junto com o modelo.

## Sanidade: probabilidade empírica por estado

Se as features carregam sinal, a taxa observada de vitória tem de variar com elas. Frequências no treino, para não gastar o teste.

diferença de sets:

| dif. sets | pontos | jogador 1 venceu |
|---:|---:|---:|
| -2 | 8,114 | 11.9% |
| -1 | 60,636 | 20.4% |
| +0 | 155,807 | 49.5% |
| +1 | 63,378 | 79.1% |
| +2 | 8,579 | 93.1% |

momentum (parcela dos últimos 20 pontos vencidos pelo jogador 1):

| faixa | pontos | jogador 1 venceu |
|---|---:|---:|
| (0.0, 0.3] | 14,572 | 17.8% |
| (0.3, 0.4] | 47,251 | 29.6% |
| (0.4, 0.5] | 107,692 | 46.4% |
| (0.5, 0.6] | 81,124 | 61.3% |
| (0.6, 0.7] | 31,000 | 72.8% |
| (0.7, 1.0] | 12,145 | 70.9% |

saque em jogo:

| situação | pontos | jogador 1 venceu |
|---|---:|---:|
| demais | 283,947 | 49.6% |
| break point do j1 | 12,567 | 63.1% |

## Vazamento

Toda estatística acumulada ou móvel passa por `por_partida()`, que desloca a série em um ponto dentro da partida: a feature do ponto k resume os pontos 1..k-1 e nada mais. O estado de placar não é deslocado de propósito — ele descreve a situação anterior à disputa do ponto, que é a informação disponível a quem observasse a partida ali.

`testes/test_features.py` fixa a garantia sobre partidas reais da própria base: inverte o vencedor do último ponto e exige que nenhuma feature de nenhum ponto mude; inverte um ponto do meio e exige que os pontos até ali fiquem idênticos e os posteriores mudem. Os casos de break/set/match point são conferidos à mão.
