"""Etapa 3 - Elo pré-partida a partir dos resultados oficiais da ATP.

Entrada : dados/tennis-sackmann-archive/ (via 04_confere_atp.carrega_atp), saidas/partidas.parquet
Saída   : saidas/elo.parquet (uma linha por partida do MCP)

Elo como em Kovalchik (2016), a versão do FiveThirtyEight: todo jogador começa
em 1500 e o fator K encolhe com a experiência, K = 250 / (n + 5)^0.4, onde n é
o número de partidas que o jogador já tinha disputado. Histórico desde 2010,
circuito principal + qualifying + challengers; walkover não conta (não houve
jogo), abandono conta.

Para cada partida do MCP, o Elo é o de imediatamente antes da partida casada na
ATP (já inclui as rodadas anteriores do mesmo torneio). Partida sem casamento
(1,8%: quali de Slam, juvenis, exibições) usa o último rating de cada jogador
antes da data do torneio; jogador nunca visto fica com 1500.

O Elo é a referência que sabe quem está jogando. No desenho 50/50 ele não entra
no modelo: é uma linha constante ao longo da partida, para ver a partir de que
momento o modelo que só olha o jogo passa a superá-lo.
"""
import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SAIDAS = RAIZ / 'saidas'
spec = importlib.util.spec_from_file_location('atp', RAIZ / 'src' / '04_confere_atp.py')
atp_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(atp_mod)

INICIO = 2010
ORDEM_RODADA = {'Q1': 0, 'Q2': 1, 'Q3': 2, 'Q4': 3, 'R128': 4, 'R64': 5, 'R32': 6,
                'RR': 7, 'R16': 7, 'QF': 8, 'SF': 9, 'BR': 10, 'F': 11}


def prob_elo(r1, r2):
    return 1 / (1 + 10 ** ((r2 - r1) / 400))


def calcula_elo(atp):
    """Percorre as partidas em ordem e anota o rating de cada lado antes do jogo."""
    atp = atp[atp.score.notna() & ~atp.score.str.contains('W/O|Walkover|DEF', case=False, na=False)]
    atp = atp.assign(ordem=atp['round'].map(ORDEM_RODADA).fillna(7))
    atp = atp.sort_values(['data', 'tourney_id', 'ordem', 'match_num'], kind='stable')

    r, n = defaultdict(lambda: 1500.0), defaultdict(int)
    rw, rl, nw, nl = [], [], [], []
    for w, l in zip(atp.winner_id.to_numpy(), atp.loser_id.to_numpy()):
        a, b = r[w], r[l]
        rw.append(a), rl.append(b), nw.append(n[w]), nl.append(n[l])
        e = prob_elo(a, b)
        r[w] = a + 250 / (n[w] + 5) ** 0.4 * (1 - e)
        r[l] = b - 250 / (n[l] + 5) ** 0.4 * (1 - e)
        n[w] += 1
        n[l] += 1
    return atp.assign(elo_w=rw, elo_l=rl, n_w=nw, n_l=nl)


def historico(atp):
    """Rating de cada jogador DEPOIS de cada partida, para o caso sem casamento."""
    e = prob_elo(atp.elo_w, atp.elo_l)
    lados = []
    for lado, sinal in (('w', 1), ('l', -1)):
        k = 250 / (atp[f'n_{lado}'] + 5) ** 0.4
        lados.append(pd.DataFrame({
            'nome': atp[f'{"winner" if lado == "w" else "loser"}_name'].map(atp_mod.norm),
            'data': atp.data,
            'elo': atp[f'elo_{lado}'] + sinal * k * (1 - e),
            'n': atp[f'n_{lado}'] + 1}))
    return pd.concat(lados).sort_values('data', kind='stable')


def elo_mcp(mcp, atp):
    m = atp_mod.casa(mcp, atp).set_index('match_id')
    lin = atp.loc[m.atp_idx]
    j1_venceu = (m.w == m.p1).to_numpy()
    out = pd.DataFrame({
        'elo_j1': np.where(j1_venceu, lin.elo_w, lin.elo_l),
        'elo_j2': np.where(j1_venceu, lin.elo_l, lin.elo_w),
        'n_j1': np.where(j1_venceu, lin.n_w, lin.n_l),
        'n_j2': np.where(j1_venceu, lin.n_l, lin.n_w),
    }, index=m.index)
    out['casou'] = True

    # sem casamento: último rating estritamente antes da data do torneio
    resto = mcp[~mcp.match_id.isin(out.index)].sort_values('Date')
    h = historico(atp)
    for j in ('1', '2'):
        q = pd.DataFrame({'match_id': resto.match_id, 'Date': resto.Date,
                          'nome': resto[f'Player {j}'].map(atp_mod.norm)})
        q = pd.merge_asof(q, h, left_on='Date', right_on='data', by='nome',
                          allow_exact_matches=False)
        resto = resto.assign(**{f'elo_j{j}': q.elo.fillna(1500).to_numpy(),
                                f'n_j{j}': q.n.fillna(0).astype(int).to_numpy()})
    resto = resto.set_index('match_id')[['elo_j1', 'elo_j2', 'n_j1', 'n_j2']].assign(casou=False)

    out = pd.concat([out, resto])
    out['p_elo'] = prob_elo(out.elo_j1, out.elo_j2)
    return out.rename_axis('match_id').reset_index()


def main():
    atp = calcula_elo(atp_mod.carrega_atp(desde=INICIO))
    mcp = pd.read_parquet(SAIDAS / 'partidas.parquet')
    rot = (pd.read_parquet(SAIDAS / 'features.parquet', columns=['match_id', 'alvo', 'split'])
           .groupby('match_id').first())
    mcp = mcp[mcp.match_id.isin(rot.index)]

    e = elo_mcp(mcp, atp).join(rot, on='match_id')
    assert e.match_id.is_unique and len(e) == len(rot)
    e.to_parquet(SAIDAS / 'elo.parquet', index=False)

    print(f'ATP desde {INICIO}: {len(atp):,} partidas, {atp.winner_id.nunique():,} vencedores distintos')
    print(f'MCP: {len(e)} partidas, {e.casou.mean():.1%} casadas com a ATP')
    print(f'participações com <= 5 partidas ATP anteriores: '
          f'{(pd.concat([e.n_j1, e.n_j2]) <= 5).mean():.1%}')
    for s in ('treino', 'validacao'):   # teste fica intocado até a etapa 4
        g = e[e.split == s]
        acc = np.where(g.p_elo == 0.5, 0.5, (g.p_elo > 0.5) == g.alvo).mean()
        print(f'{s:10s} Brier {((g.p_elo - g.alvo) ** 2).mean():.4f}  acurácia {acc:.1%}  (n={len(g)})')


if __name__ == '__main__':
    main()
