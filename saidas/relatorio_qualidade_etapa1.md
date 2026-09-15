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

O ruído de anotação manual é atestado por outra via: as duas partidas anotadas em duplicata por voluntários diferentes concordam integralmente em apenas 14 de 408 pontos na partida de Toronto 2022, o que indica baixa concordância no detalhe do rali ainda que o vencedor do ponto coincida. Esse par serve como amostra de concordância entre anotadores.
