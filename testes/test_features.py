"""Garantias da etapa 2. Roda direto: `python testes/test_features.py`.

O teste central é o de vazamento: alterar o desfecho de um ponto não pode mexer
em nenhuma feature de nenhum ponto anterior nem do próprio ponto.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('feat', RAIZ / 'src' / '03_features.py')
feat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feat)


def amostra(n_partidas=3):
    pts = pd.read_parquet(RAIZ / 'saidas' / 'pontos.parquet')
    mat = pd.read_parquet(RAIZ / 'saidas' / 'partidas.parquet').set_index('match_id')
    ids = sorted(pts.match_id.unique())[:n_partidas]
    d = pts[pts.match_id.isin(ids)].sort_values(['match_id', 'Pt']).reset_index(drop=True)
    d['melhor_de'] = d.match_id.map(mat['Best of'])
    return d


def calcula(d):
    est = feat.estado_placar(d)
    return pd.concat([est, feat.features_moveis(d, est)], axis=1)


def inverte(d, pos):
    """Troca o vencedor dos pontos em `pos` e mexe no erro e no rali que os acompanham."""
    d = d.copy()
    pos = pd.Index(pd.Series(pos).to_numpy().ravel())
    d.loc[pos, 'PtWinner'] = d.loc[pos, 'PtWinner'].map({'1': '2', '2': '1'})
    d.loc[pos, 'erro_local'] = np.where(d.loc[pos, 'erro_local'] == 'n', 'd', 'n')
    d.loc[pos, 'rally_len'] = d.loc[pos, 'rally_len'] + 7
    return d


def test_ultimo_ponto_nao_vaza():
    d = amostra()
    fim = d.groupby('match_id').tail(1).index
    a = calcula(d)
    b = calcula(inverte(d, fim))
    pd.testing.assert_frame_equal(a, b)
    print('ok  desfecho do último ponto não entra em nenhuma feature')


def test_ponto_do_meio_nao_vaza_para_tras():
    d = amostra()
    pos = len(d) // 2
    a, b = calcula(d), calcula(inverte(d, [pos]))
    mid = d.loc[pos, 'match_id']
    ate_agora = d.index[(d.match_id == mid) & (d.index <= pos)]
    pd.testing.assert_frame_equal(a.loc[ate_agora], b.loc[ate_agora])
    depois = d.index[(d.match_id == mid) & (d.index > pos)]
    assert not a.loc[depois].equals(b.loc[depois]), 'ponto alterado tem de afetar os seguintes'
    print('ok  alteração num ponto só afeta os pontos posteriores da mesma partida')


def test_primeiro_ponto_sem_historico():
    d = amostra()
    f = calcula(d)
    ini = d.groupby('match_id').head(1).index
    moveis = [c for c in f.columns if c.startswith(('f_mom', 'f_fad', 'f_ritmo', 'f_sq', 'f_press'))]
    assert f.loc[ini, moveis].isna().all().all(), 'janela móvel não pode ter valor no 1º ponto'
    print('ok  features de janela são nulas no primeiro ponto da partida')


def test_estado_placar():
    casos = pd.DataFrame([
        # Set1 Set2 Gm1 Gm2 pts_j1 pts_j2 Svr  descrição
        ('0', '0', '3', '4', '30', '40', '1'),   # break point do j2
        ('0', '0', '5', '3', '40', '30', '1'),   # set point do j1 no saque dele
        ('1', '0', '5', '4', '40', '15', '2'),   # match point do j1 (melhor de 3) e break point
        ('0', '0', '6', '6', '6', '5', '1'),     # tiebreak, set point do j1
        ('0', '0', '2', '2', '40', '40', '1'),   # deuce: apertado, ninguém com game point
    ], columns=['Set1', 'Set2', 'Gm1', 'Gm2', 'pts_j1', 'pts_j2', 'Svr'])
    casos['match_id'] = 'm'
    casos['Gm#'] = range(len(casos))
    casos['Pt'] = range(1, len(casos) + 1)
    casos['melhor_de'] = '3'
    f = feat.estado_placar(casos)

    assert list(f.f_break_point_j2) == [1, 0, 0, 0, 0], list(f.f_break_point_j2)
    assert list(f.f_break_point_j1) == [0, 0, 1, 0, 0], list(f.f_break_point_j1)
    assert list(f.f_set_point_j1) == [0, 1, 1, 1, 0], list(f.f_set_point_j1)
    assert list(f.f_match_point_j1) == [0, 0, 1, 0, 0], list(f.f_match_point_j1)
    assert list(f.f_tiebreak) == [0, 0, 0, 1, 0], list(f.f_tiebreak)
    assert list(f.f_apertado) == [1, 0, 1, 1, 1], list(f.f_apertado)
    print('ok  break point, set point, match point e tiebreak')


def test_rotulo_exige_match_point():
    pts = pd.read_parquet(RAIZ / 'saidas' / 'pontos.parquet')
    mat = pd.read_parquet(RAIZ / 'saidas' / 'partidas.parquet').set_index('match_id')
    normal = '20240908-M-US_Open-F-Taylor_Fritz-Jannik_Sinner'
    abandono = '20250707-M-Wimbledon-R16-Grigor_Dimitrov-Jannik_Sinner'  # 2-0 em sets e abandonou
    d = pts[pts.match_id.isin([normal, abandono])].sort_values(['match_id', 'Pt']).reset_index(drop=True)
    d['melhor_de'] = d.match_id.map(mat['Best of'])
    rot = feat.rotula_partidas(d, feat.estado_placar(d))
    assert rot.completa[normal] and rot.alvo[normal] == 0, rot.loc[normal]
    assert not rot.completa[abandono], 'abandono a um set do fim não pode ganhar rótulo'
    print('ok  rótulo só quando o último ponto é match point de quem o venceu')


if __name__ == '__main__':
    falhas = 0
    for nome, fn in list(globals().items()):
        if nome.startswith('test_'):
            try:
                fn()
            except AssertionError as e:
                falhas += 1
                print(f'FALHOU  {nome}: {e}')
    sys.exit(1 if falhas else 0)
