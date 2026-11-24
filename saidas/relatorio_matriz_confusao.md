# Matriz de confusão do gradient boosting no teste (pós-teste, descritiva)

744 partidas. Classes pelo favorito pré-jogo do Elo; uma previsão por partida no ponto em que a fração indicada dos pontos já foi disputada. O Elo, constante, aponta sempre o favorito: acerta 530 e erra todas as vitórias do azarão (214).

| Fração | Fav. real, prev. fav. | Fav. real, prev. azarão | Azarão real, prev. fav. | Azarão real, prev. azarão | Acurácia | Vitórias do azarão previstas |
|---|---|---|---|---|---|---|
| 25% | 387 | 143 | 97 | 117 | 67,7% | 54,7% |
| 50% | 438 | 92 | 51 | 163 | 80,8% | 76,2% |
| 75% | 482 | 48 | 45 | 169 | 87,5% | 79,0% |

Figura: `figuras/pos_confusao.pdf`.
