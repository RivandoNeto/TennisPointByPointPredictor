"""Garantias do Markov só-placar. Roda direto: `python testes/test_markov.py`."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('markov', RAIZ / 'src' / '06_markov.py')
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)


def test_game_fechado():
    # fórmula fechada do game (BARNETT; CLARKE, 2005)
    for p in (0.5, 0.6, 0.64, 0.7):
        q = 1 - p
        g = p**4 * (1 + 4*q + 10*q*q) + 20 * p**3 * q**3 * p*p / (p*p + q*q)
        assert abs(mk.modelo(p).game(0, 0, False) - g) < 1e-12
    assert abs(mk.modelo(0.6).game(0, 0, False) - 0.7357) < 1e-4
    print('ok  game confere com a fórmula fechada')


def test_comeca_em_50():
    prob = mk.modelo(0.64)
    for cod in ('1', 'A', '0', 'T', 'S', 'N'):
        for mb in (3, 5):
            for saca1 in (True, False):
                assert abs(prob(0, 0, 0, 0, 0, 0, saca1, False, mb, cod) - 0.5) < 1e-12
    for r in [(6, 6, 7, False), (6, 6, 10, False), (6, None, 7, False), (4, 3, 7, True)]:
        assert abs(prob.set_(0, 0, True, *r) - 0.5) < 1e-12
        assert abs(prob.set_(0, 0, False, *r) - 0.5) < 1e-12
    print('ok  partida e set começam em 50%, saque inicial não importa')


def estados():
    f = pd.read_parquet(RAIZ / 'saidas' / 'features.parquet', columns=['match_id', 'Pt'] + mk.COLUNAS)
    pts = pd.read_parquet(RAIZ / 'saidas' / 'pontos.parquet', columns=['match_id', 'Pt', 'PtWinner'])
    cod = pd.read_parquet(RAIZ / 'saidas' / 'partidas.parquet').set_index('match_id')['Final TB?']
    f = f.merge(pts, on=['match_id', 'Pt']).sort_values(['match_id', 'Pt']).reset_index(drop=True)
    return f, f.match_id.map(cod)


def test_antissimetria_e_monotonia():
    f, cod = estados()
    p = np.array(mk.p_markov(f, cod, 0.64))

    esp = f.copy()
    for a, b in (('f_sets_j1', 'f_sets_j2'), ('f_games_j1', 'f_games_j2'), ('f_pts_j1', 'f_pts_j2')):
        esp[a], esp[b] = f[b], f[a]
    esp['f_saca_j1'] = 1 - f.f_saca_j1
    assert np.abs(p + np.array(mk.p_markov(esp, cod, 0.64)) - 1).max() < 1e-12

    # ganhar o ponto nunca diminui a chance de vencer (e perder nunca aumenta)
    mesmo = f.match_id.eq(f.match_id.shift(-1)).to_numpy()
    dif = np.roll(p, -1) - p
    ganhou = f.PtWinner.eq('1').to_numpy()
    assert (dif[mesmo & ganhou] > -1e-12).all()
    assert (dif[mesmo & ~ganhou] < 1e-12).all()
    assert ((p > 0) & (p < 1)).all()
    print(f'ok  antissimetria e monotonia em {len(f):,} estados reais')


if __name__ == '__main__':
    test_game_fechado()
    test_comeca_em_50()
    test_antissimetria_e_monotonia()
