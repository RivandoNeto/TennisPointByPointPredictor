"""Etapa 2 - features in-match em janelas móveis + partição cronológica.

Entrada : saidas/pontos.parquet, saidas/partidas.parquet  (etapa 1)
Saída   : saidas/features.parquet, saidas/relatorio_features_etapa2.md

Regra que governa o arquivo inteiro: **nenhuma feature enxerga o ponto corrente
nem qualquer ponto posterior.** Toda estatística acumulada ou móvel passa por
`por_partida()`, que desloca a série em um ponto dentro da partida. O estado de
placar é a única exceção legítima: ele descreve a situação *antes* da disputa do
ponto, que é exatamente a informação disponível a quem fosse apostar ali.

O alvo (`alvo` = jogador 1 venceu a partida) é constante dentro da partida, então
a partição treino/validação/teste é feita por partida e por data, nunca por ponto:
pontos de uma mesma partida jamais caem em conjuntos diferentes.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SAIDAS = RAIZ / 'saidas'

RANK_GAME = {'0': 0, '15': 1, '30': 2, '40': 3, 'AD': 4}
ESCALA_GAME = {'0', '15', '30', '40'}

JANELA_CURTA = 20   # momentum: últimos 20 pontos (~3 games)
JANELA_LONGA = 30   # fadiga e ritmo: últimos 30 pontos

CORTE_VALIDACAO = pd.Timestamp('2024-01-01')
CORTE_TESTE = pd.Timestamp('2025-01-01')


def por_partida(df, cols, janela=None):
    """Média acumulada (janela=None) ou móvel dentro da partida, deslocada 1 ponto.

    O `shift(1)` é o que impede o vazamento: a feature do ponto k resume os pontos
    1..k-1 e nada mais. Colunas mascaradas com NaN (ex.: só os pontos de saque do
    jogador 1) entram com a média calculada sobre os valores não nulos da janela.
    """
    g = df.groupby('match_id', sort=False)[cols]
    r = (g.rolling(janela, min_periods=1) if janela else g.expanding()).mean()
    assert len(r) == len(df)
    r.index = df.index
    return r.groupby(df['match_id'], sort=False).shift(1)


def rotula_partidas(pts, est):
    """Vencedor da partida pelo último ponto, aceito só se esse ponto a encerrar.

    Numa partida que terminou normalmente, o último ponto é match point de quem
    o venceu. Contar sets não basta: num abandono com o vencedor parcial a um set
    do fim (Dimitrov x Sinner, Wimbledon 2025: Dimitrov 2-0 em sets, 2-2 no 3º)
    a soma fecha sem o ponto encerrar nada. Quando o último ponto não é match
    point, o registro está truncado (abandono, anotação interrompida) e a partida
    sai do conjunto: sem desfecho confiável não há rótulo.
    """
    ult = pts.groupby('match_id', sort=False).tail(1).index
    v1 = pts.loc[ult, 'PtWinner'].eq('1').to_numpy()
    v2 = pts.loc[ult, 'PtWinner'].eq('2').to_numpy()
    mp1 = est.loc[ult, 'f_match_point_j1'].astype(bool).to_numpy()
    mp2 = est.loc[ult, 'f_match_point_j2'].astype(bool).to_numpy()
    return pd.DataFrame({'alvo': v1.astype('int8'),
                         'completa': (v1 & mp1) | (v2 & mp2)},
                        index=pts.loc[ult, 'match_id'])


def estado_placar(d):
    """Situação do placar imediatamente antes da disputa do ponto."""
    f = pd.DataFrame(index=d.index)

    # tiebreak: o game inteiro é tiebreak se algum placar dele sair da escala
    # 0/15/30/40 (mesmo critério de `_tiebreak` na etapa 1, aqui vetorizado).
    fora = ((d.pts_j1.str.isdigit() & ~d.pts_j1.isin(ESCALA_GAME))
            | (d.pts_j2.str.isdigit() & ~d.pts_j2.isin(ESCALA_GAME)))
    f['f_tiebreak'] = fora.groupby([d.match_id, d['Gm#']]).transform('max').astype('int8')
    tb = f.f_tiebreak.astype(bool)

    num1, num2 = pd.to_numeric(d.pts_j1, errors='coerce'), pd.to_numeric(d.pts_j2, errors='coerce')
    r1 = np.where(tb, num1, d.pts_j1.map(RANK_GAME))
    r2 = np.where(tb, num2, d.pts_j2.map(RANK_GAME))

    f['f_sets_j1'] = pd.to_numeric(d.Set1, errors='coerce')
    f['f_sets_j2'] = pd.to_numeric(d.Set2, errors='coerce')
    f['f_games_j1'] = pd.to_numeric(d.Gm1, errors='coerce')
    f['f_games_j2'] = pd.to_numeric(d.Gm2, errors='coerce')
    f['f_pts_j1'], f['f_pts_j2'] = r1, r2
    f['f_dif_sets'] = f.f_sets_j1 - f.f_sets_j2
    f['f_dif_games'] = f.f_games_j1 - f.f_games_j2
    f['f_dif_pts'] = f.f_pts_j1 - f.f_pts_j2
    f['f_saca_j1'] = (d.Svr == '1').astype('int8')
    f['f_pt_idx'] = d.Pt
    f['f_melhor_de'] = pd.to_numeric(d.melhor_de, errors='coerce')

    # ponto de game: um ponto de vencer o game corrente
    gp1 = np.where(tb, (r1 >= 6) & (r1 - r2 >= 1), (r1 == 4) | ((r1 == 3) & (r2 < 3)))
    gp2 = np.where(tb, (r2 >= 6) & (r2 - r1 >= 1), (r2 == 4) | ((r2 == 3) & (r1 < 3)))
    f['f_break_point_j1'] = (gp1 & (d.Svr == '2')).astype('int8')
    f['f_break_point_j2'] = (gp2 & (d.Svr == '1')).astype('int8')

    # ponto de set: vencer este game fecha o set (inclui o próprio tiebreak)
    g1, g2 = f.f_games_j1, f.f_games_j2
    fecha1 = tb | ((g1 + 1 >= 6) & (g1 + 1 - g2 >= 2))
    fecha2 = tb | ((g2 + 1 >= 6) & (g2 + 1 - g1 >= 2))
    f['f_set_point_j1'] = (gp1 & fecha1).astype('int8')
    f['f_set_point_j2'] = (gp2 & fecha2).astype('int8')

    exigido = f.f_melhor_de.map({3: 2, 5: 3})
    f['f_match_point_j1'] = (f.f_set_point_j1.astype(bool) & (f.f_sets_j1 + 1 == exigido)).astype('int8')
    f['f_match_point_j2'] = (f.f_set_point_j2.astype(bool) & (f.f_sets_j2 + 1 == exigido)).astype('int8')

    f['f_apertado'] = (f.f_break_point_j1 | f.f_break_point_j2 | f.f_tiebreak
                       | ((f.f_pts_j1 >= 3) & (f.f_pts_j2 >= 3) & ~tb)).astype('int8')
    return f


def indicadores(d, est):
    """Indicadores de cada ponto (sem deslocamento) que as janelas resumem."""
    venceu1 = (d.PtWinner == '1')
    # o erro é de quem perdeu o ponto
    erro = d.desfecho.isin(['erro_forcado', 'erro_nao_forcado'])
    rede1 = (erro & (d.erro_local == 'n') & ~venceu1).astype(float)
    rede2 = (erro & (d.erro_local == 'n') & venceu1).astype(float)

    base = pd.DataFrame({
        'pt_j1': venceu1.astype(float),
        'rally': d.rally_len.astype(float),
        'rali_longo': (d.rally_len > 5).astype(float),
        'rede_j1': rede1,
        'rede_j2': rede2,
    }, index=d.index)
    base['match_id'] = d.match_id

    # saque: cada coluna só existe nos pontos em que aquele jogador sacou
    for j in ('1', '2'):
        saca = d.Svr == j
        base[f'sq_1in_j{j}'] = np.where(saca, ~d.segundo_saque, np.nan)
        base[f'sq_ace_j{j}'] = np.where(saca, d.ace, np.nan)
        base[f'sq_df_j{j}'] = np.where(saca, d.dupla_falta, np.nan)
        base[f'sq_ganhou_j{j}'] = np.where(saca, d.PtWinner == j, np.nan)

    # pressão: aproveitamento nos pontos apertados disputados até aqui
    ap = est.f_apertado.astype(bool)
    base['press_j1'] = np.where(ap, venceu1, np.nan)
    return base


def features_moveis(d, est):
    """Momentum, fadiga, ritmo, saque e pressão — tudo deslocado em um ponto."""
    base = indicadores(d, est)
    curta = por_partida(base, ['pt_j1'], JANELA_CURTA)
    longa = por_partida(base, ['rally', 'rali_longo', 'rede_j1', 'rede_j2'], JANELA_LONGA)
    acum = por_partida(base, [c for c in base.columns if c.startswith(('sq_', 'press_'))])

    f = pd.DataFrame(index=d.index)
    f['f_mom_pts_j1'] = curta.pt_j1
    f['f_fad_rally'] = longa.rally
    f['f_ritmo_ralis_longos'] = longa.rali_longo
    f['f_fad_rede_j1'] = longa.rede_j1
    f['f_fad_rede_j2'] = longa.rede_j2
    for c in acum.columns:
        f['f_' + c] = acum[c]   # press_j1: >0.5 = jogador 1 melhor sob pressão
    return f


def main():
    pts = pd.read_parquet(SAIDAS / 'pontos.parquet')
    mat = pd.read_parquet(SAIDAS / 'partidas.parquet')
    pts = pts.sort_values(['match_id', 'Pt'], kind='stable').reset_index(drop=True)

    meta = mat.set_index('match_id')
    pts['melhor_de'] = pts.match_id.map(meta['Best of'])

    est = estado_placar(pts)
    rot = rotula_partidas(pts, est)
    mov = features_moveis(pts, est)

    d = pd.concat([pts[['match_id', 'Pt']], est, mov], axis=1)
    d['Date'] = pts.match_id.map(meta['Date'])
    d['Surface'] = pts.match_id.map(meta['Surface'])
    d['alvo'] = pts.match_id.map(rot.alvo)

    n_par0, n_pts0 = d.match_id.nunique(), len(d)
    completas = set(rot.index[rot.completa])
    d = d[d.match_id.isin(completas)].reset_index(drop=True)

    d['split'] = np.select([d.Date < CORTE_VALIDACAO, d.Date < CORTE_TESTE],
                           ['treino', 'validacao'], 'teste')
    d.drop(columns=['f_apertado']).to_parquet(SAIDAS / 'features.parquet', index=False)
    relatorio(d, n_par0, n_pts0)


def relatorio(d, n_par0, n_pts0):
    cols = [c for c in d.columns if c.startswith('f_') and c != 'f_apertado']
    with open(SAIDAS / 'relatorio_features_etapa2.md', 'w') as f:
        w = f.write
        w('# Etapa 2 - features in-match e partição cronológica\n\n')
        w('Entrada: `pontos.parquet` da etapa 1. Saída: `features.parquet`.\n\n')

        w('## Rotulagem e descarte\n\n')
        w('O vencedor da partida vem do último ponto anotado, aceito apenas quando esse ponto '
          'era match point de quem o venceu. Contar sets não basta: um abandono com o vencedor '
          'parcial a um set do fim fecha a conta sem o ponto encerrar nada. Partida cujo último '
          'ponto não é match point está truncada — abandono ou anotação interrompida — e sai do '
          'conjunto, porque sem desfecho confiável não há rótulo.\n\n')
        w('| | partidas | pontos |\n|---|---:|---:|\n')
        w(f'| etapa 1 | {n_par0:,} | {n_pts0:,} |\n')
        w(f'| com rótulo | {d.match_id.nunique():,} | {len(d):,} |\n')
        w(f'| descartado | {n_par0 - d.match_id.nunique():,} | {n_pts0 - len(d):,} |\n')

        w('\n## Partição cronológica\n\n')
        w('Corte por data de partida, nunca por ponto: todos os pontos de uma partida caem no '
          'mesmo conjunto. O teste é estritamente posterior ao treino, como no uso real.\n\n')
        w('| conjunto | período | partidas | pontos | jogador 1 venceu |\n|---|---|---:|---:|---:|\n')
        for s in ('treino', 'validacao', 'teste'):
            g = d[d.split == s]
            par = g.groupby('match_id').first()
            w(f'| {s} | {g.Date.min().date()} a {g.Date.max().date()} | {len(par):,} '
              f'| {len(g):,} | {100*par.alvo.mean():.1f}% |\n')

        base = d[d.split == 'teste'].groupby('match_id').first().alvo.mean()
        w(f'\nBaseline trivial (prever sempre {100*base:.1f}%): '
          f'Brier = {base*(1-base):.4f} por partida no teste. '
          'Qualquer modelo tem de bater isso antes de se comparar ao Elo.\n')

        w('\n## Features\n\n')
        w(f'{len(cols)} variáveis, todas na ótica do jogador 1.\n\n')
        w('| variável | grupo | faltantes | média | desvio |\n|---|---|---:|---:|---:|\n')
        grupo = {'f_mom': 'momentum (20 pts)', 'f_fad': 'fadiga (30 pts)',
                 'f_ritmo': 'ritmo (30 pts)', 'f_sq': 'saque (acumulado)',
                 'f_press': 'pressão (acumulado)'}
        for c in cols:
            g = next((v for k, v in grupo.items() if c.startswith(k)), 'estado do placar')
            w(f'| `{c}` | {g} | {100*d[c].isna().mean():.2f}% | {d[c].mean():.3f} | {d[c].std():.3f} |\n')
        w('\nOs faltantes se concentram no início da partida, onde ainda não há histórico para a '
          'janela — e nos pontos de saque, onde a taxa de um jogador só existe depois do primeiro '
          'game de saque dele. Imputação é decisão da etapa 3, junto com o modelo.\n')

        w('\n## Sanidade: probabilidade empírica por estado\n\n')
        w('Se as features carregam sinal, a taxa observada de vitória tem de variar com elas. '
          'Frequências no treino, para não gastar o teste.\n\n')
        tr = d[d.split == 'treino']
        w('diferença de sets:\n\n| dif. sets | pontos | jogador 1 venceu |\n|---:|---:|---:|\n')
        for k, g in tr.groupby('f_dif_sets'):
            w(f'| {k:+.0f} | {len(g):,} | {100*g.alvo.mean():.1f}% |\n')
        w('\nmomentum (parcela dos últimos 20 pontos vencidos pelo jogador 1):\n\n')
        w('| faixa | pontos | jogador 1 venceu |\n|---|---:|---:|\n')
        for k, g in tr.groupby(pd.cut(tr.f_mom_pts_j1, [0, .3, .4, .5, .6, .7, 1.0])):
            w(f'| {k} | {len(g):,} | {100*g.alvo.mean():.1f}% |\n')
        w('\nsaque em jogo:\n\n| situação | pontos | jogador 1 venceu |\n|---|---:|---:|\n')
        for k, g in tr.groupby('f_break_point_j1'):
            w(f'| {"break point do j1" if k else "demais"} | {len(g):,} | {100*g.alvo.mean():.1f}% |\n')

        w('\n## Vazamento\n\n')
        w('Toda estatística acumulada ou móvel passa por `por_partida()`, que desloca a série em '
          'um ponto dentro da partida: a feature do ponto k resume os pontos 1..k-1 e nada mais. '
          'O estado de placar não é deslocado de propósito — ele descreve a situação anterior à '
          'disputa do ponto, que é a informação disponível a quem observasse a partida ali.\n\n')
        w('`testes/test_features.py` fixa a garantia sobre partidas reais da própria base: '
          'inverte o vencedor do último ponto e exige que nenhuma feature de nenhum ponto mude; '
          'inverte um ponto do meio e exige que os pontos até ali fiquem idênticos e os '
          'posteriores mudem. Os casos de break/set/match point são conferidos à mão.\n')
    print(open(SAIDAS / 'relatorio_features_etapa2.md').read())


if __name__ == '__main__':
    main()
