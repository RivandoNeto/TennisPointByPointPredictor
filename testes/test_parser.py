"""Checagem do parser da notacao do Match Charting Project. Roda com: python testes/test_parser.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import importlib
P = importlib.import_module('02_parser')


def test_notacao():
    a = P.parse_ponto('4*', '')                       # ace aberto
    assert a['ace'] and a['rally_len'] == 1 and a['desfecho'] == 'winner'
    assert not a['segundo_saque'] and not a['dupla_falta']

    b = P.parse_ponto('4w', '6b2b3s2n#')              # falta wide, ponto no 2o saque
    assert b['segundo_saque'] and not b['dupla_falta']
    assert b['rally_len'] == 4                        # saque + b + b + s
    assert b['desfecho'] == 'erro_forcado' and b['erro_local'] == 'n'

    c = P.parse_ponto('6n', '4w')                     # dupla falta
    assert c['dupla_falta'] and c['rally_len'] == 0 and c['desfecho'] is None

    d = P.parse_ponto('cc4b27f3*', '')                # dois lets antes do saque
    assert d['lets'] == 2 and d['rally_len'] == 3 and d['desfecho'] == 'winner'
    assert not d['ace']                               # houve devolucao: nao e ace

    e = P.parse_ponto('S', '')                        # ponto concedido ao sacador
    assert e['especial'] == 'ponto_ao_sacador' and e['rally_len'] == 0

    f = P.parse_ponto('0n', '5f3d@')                  # 1o saque sem direcao anotada
    assert f['saque_direcao'] == '5' and f['rally_len'] == 2   # vale o saque jogado: o 2o
    assert f['desfecho'] == 'erro_nao_forcado' and f['erro_local'] == 'd'

    g = P.parse_ponto('6+b27v1w@', '')                # modificadores nao contam como golpe
    assert g['rally_len'] == 3                        # saque + b + v


def test_placar():
    # Pts vem na otica do sacador
    assert P.pts_por_jogador('40-15', '1') == ('40', '15')
    assert P.pts_por_jogador('40-15', '2') == ('15', '40')

    v = P._vencedor_pelo_placar
    assert v(('30', '30'), ('40', '30'), False) == '1'
    assert v(('40', '40'), ('40', 'AD'), False) == '2'
    assert v(('AD', '40'), ('40', '40'), False) == '2'   # perdeu a vantagem
    assert v(('40', '40'), ('40', '40'), False) is None  # ambiguo: nao verificavel
    assert v(('5', '6'), ('6', '6'), True) == '1'        # tiebreak
    assert P._tiebreak(['0-0', '6-5']) and not P._tiebreak(['0-0', '40-30'])


def test_validador_pega_erro():
    import pandas as pd
    # game em que o jogador 1 (sacador) vence 4 pontos seguidos
    linhas = [('0', '0', '0', '0', '0-0', '1', '1', '1'),
              ('0', '0', '0', '0', '15-0', '1', '1', '1'),
              ('0', '0', '0', '0', '30-0', '1', '1', '1'),
              ('0', '0', '0', '0', '40-0', '1', '1', '1'),
              ('0', '0', '1', '0', '0-0', '2', '2', '2')]
    cols = ['Set1', 'Set2', 'Gm1', 'Gm2', 'Pts', 'Gm#', 'Svr', 'PtWinner']
    g = pd.DataFrame(linhas, columns=cols)
    verif, div = P.valida_partida(g)
    assert (verif, div) == (4, 0), (verif, div)

    ruim = g.copy()
    ruim.loc[1, 'PtWinner'] = '2'          # anotacao mentindo sobre quem ganhou
    assert P.valida_partida(ruim)[1] == 1


if __name__ == '__main__':
    test_notacao()
    test_placar()
    test_validador_pega_erro()
    print('ok - parser, placar e validador')
