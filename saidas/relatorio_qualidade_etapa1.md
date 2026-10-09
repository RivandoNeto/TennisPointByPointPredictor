# Etapa 1 - qualidade e integridade da base

Base: Match Charting Project, circuito masculino, recorte 2020s.

## Arquivos de origem (SHA-256)

- `charting-m-points-2020s.csv`: `2cd43f73e0530a47ea4c02b99dae40177ca6d58a8ccf9189358eb05dffb4be9a`
- `charting-m-matches.csv`: `d8dce1ad8d12c04efa01da587441b54ece8e8100530660528312244f632efe80`

## Achados

| ocorrência | qtd |
|---|---:|
| linhas de metadados malformadas (nº de campos != cabeçalho) | 2 |
| match_id duplicado nos metadados | 0 |
| pontos em dupla anotação (mantida a 1ª cópia) | 280 |
| partidas com dupla anotação | 2 |
| partidas com Pt faltando na sequência | 0 |
| transições de placar verificáveis | 543,671 |
| divergências placar x PtWinner | 0 |
| anomalia de saque (falta no 1º sem 2º anotado) | 1 |

## Volume

| | partidas | pontos |
|---|---:|---:|
| bruto | 3,337 | 547,478 |
| após limpeza | 3,336 | 547,009 |
| descartado | 1 | 469 |

## Distribuições após o parsing (sanidade)

- aces: 8.35% dos pontos
- duplas faltas: 3.38%
- 1º saque dentro: 63.11%
- saque não devolvido: 12.29%
- rali médio (pontos com rali): 4.89 golpes
- ponto vencido pelo sacador: 64.29%

desfecho do ponto:

- erro_forcado: 32.91%
- erro_nao_forcado: 32.23%
- winner: 31.20%
- nan: 3.66%

## Metadados do recorte

- período: 2020-01-03 a 2026-05-21
- jogadores distintos: 470
- anotadores distintos: 66

superfície:

- Hard: 64.7%
- Clay: 26.5%
- Grass: 8.8%

melhor de:

- 3 sets: 75.9%
- 5 sets: 24.1%
- (ausente) sets: 0.0%

viés de seleção — os 5 maiores anotadores respondem por 82.4% das partidas:

- Ludo: 835
- Zindaras: 723
- BG: 625
- Carrie: 358
- Edo: 208

os 5 jogadores mais anotados respondem por 18.2% das participações:

- Hubert Hurkacz: 281 partidas
- Jannik Sinner: 279 partidas
- Daniil Medvedev: 239 partidas
- Carlos Alcaraz: 219 partidas
- Novak Djokovic: 197 partidas

## Ressalva metodológica

A ausência de divergências entre o placar e o `PtWinner` **não** demonstra que a anotação do vencedor de cada ponto esteja correta. No software do Match Charting Project o placar é derivado automaticamente da sequência de vencedores, de modo que os dois campos não são observações independentes. O teste comprova integridade estrutural — ausência de truncamento, deslocamento de colunas e concatenação indevida —, não acurácia da anotação.

Sobre o ruído da anotação manual, a base oferece uma amostra pequena e de leitura delicada. Duas partidas aparecem anotadas em duplicata, mas apenas uma delas traz duas versões de fato distintas; na outra as cópias são idênticas em todos os campos e de todos os pontos, isto é, um bloco repetido e não uma segunda anotação. Os metadados registram um único nome em `Charted by` para cada uma, de modo que não é possível afirmar pela base que se trate de anotadores diferentes.

- `20220812-M-Canada_Masters-QF-Hubert_Hurkacz-Nick_Kyrgios` — 204 pontos comparáveis; idênticos em todos os campos: 7. Concordância: `PtWinner` 99.51%, placar 100.00%, tamanho do rali 85.3%, notação do 1º saque 43.1%, `Notes` 5.4%. Códigos de profundidade por cópia: 0 e 115.
- `20230227-M-Dubai-R32-Alejandro_Davidovich_Fokina-Malek_Jaziri` — 76 pontos comparáveis; idênticos em todos os campos: 76. Concordância: `PtWinner` 100.00%, placar 100.00%, tamanho do rali 100.0%, notação do 1º saque 100.0%, `Notes` 100.0%. Códigos de profundidade por cópia: 50 e 50.

A leitura correta desses números é que a divergência se concentra no nível de detalhe da anotação, não no que aconteceu em quadra: o vencedor do ponto e o placar praticamente não divergem, o tamanho do rali diverge pouco, e a queda na comparação da string bruta vem sobretudo de uma cópia registrar profundidade de bola e observações em texto livre enquanto a outra não registra. Contar apenas os pontos idênticos em todos os campos superestima o ruído. Com uma única partida útil e sem garantia de que os anotadores sejam distintos, a amostra é indício, não medida: a quantificação do ruído entre anotadores depende de um desenho de dupla anotação controlada, inexistente nesta base.
