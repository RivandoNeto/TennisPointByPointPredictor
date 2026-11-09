"""Análises pedidas pelo orientador em 06/11/2026, feitas depois do teste da H1.

Nada aqui muda o modelo congelado nem a H1; tudo é exploratório e posterior ao teste.
1. Sensibilidade das janelas das variáveis do jogo (20 e 30 pontos), na validação.
2. Variáveis relativas: a evolução de cada indicador (taxa nos últimos w pontos menos
   a taxa nos w pontos anteriores) no lugar das variáveis do jogo. Mesmos
   hiperparâmetros do modelo congelado; w escolhido na validação; o teste é medido
   uma vez, como análise exploratória declarada.
3. Correlação de cada variável do jogo com o placar (logit do Markov), no treino.
4. SHAP do modelo congelado, na validação.
5. Referência "quem está na frente no placar vence" (acurácia), validação e teste.

Saída: saidas/relatorio_pos_teste.md, saidas/figuras/pos_*.pdf/png
"""
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

RAIZ = Path(__file__).resolve().parent.parent


def modulo(nome, arquivo):
    spec = importlib.util.spec_from_file_location(nome, RAIZ / 'src' / arquivo)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ft = modulo('features', '03_features.py')
gb = modulo('boosting', '08_boosting.py')
lg = gb.lg
SAIDAS, FIGURAS = gb.SAIDAS, gb.FIGURAS

ESC = json.load(open(SAIDAS / 'modelo_escolhido.json'))
VAR0 = list(lg.VARIAVEIS)                       # entradas do modelo congelado
PLACAR = [c for c in VAR0 if c not in gb.DO_JOGO]
JANELAS = (10, 20, 30, 50)
JANELAS_ORIG = ((10, 10), (20, 20), (20, 30), (30, 30), (50, 50))   # (momentum, demais)

# Variáveis relativas e como mudam no espelho. O 07 lê PARES, NEGA e VARIAVEIS do
# módulo na hora do ajuste, então basta estendê-los (com lista nova: o default de
# gb.constroi continua apontando para as 34 entradas do modelo congelado).
REL_PARES = [(f'r_{v}_j1', f'r_{v}_j2') for v in ('rede', 'sq_1in', 'sq_ace', 'sq_df', 'sq_ganhou')]
REL_NEGA = ['r_pt_j1', 'r_press_j1']
REL_IGUAIS = ['r_rally', 'r_rali_longo']
RELATIVAS = [c for p in REL_PARES for c in p] + REL_NEGA + REL_IGUAIS
lg.PARES = lg.PARES + REL_PARES
lg.NEGA = lg.NEGA + REL_NEGA
lg.VARIAVEIS = lg.VARIAVEIS + RELATIVAS

GRUPOS = {'logit do Markov': ['logit_markov'],
          'placar (demais)': [c for c in PLACAR if c != 'logit_markov'], **gb.FAMILIAS}


def pontos():
    pts = pd.read_parquet(SAIDAS / 'pontos.parquet').sort_values(['match_id', 'Pt'], kind='stable')
    pts = pts.reset_index(drop=True)
    pts['melhor_de'] = pts.match_id.map(pd.read_parquet(SAIDAS / 'partidas.parquet').set_index('match_id')['Best of'])
    return pts, ft.estado_placar(pts)


def originais(pts, est, curta, longa):
    ft.JANELA_CURTA, ft.JANELA_LONGA = curta, longa
    mov = ft.features_moveis(pts, est)
    centrar = [c for c in lg.COMPLEMENTO if c in mov]
    mov[centrar] -= 0.5                         # como em lg.carrega()
    return mov


def relativas(pts, est, w):
    """Taxa nos últimos w pontos menos a taxa nos w anteriores (as duas sem o ponto corrente)."""
    base = ft.indicadores(pts, est)
    cols = [c for c in base.columns if c != 'match_id']
    ult = ft.por_partida(base, cols, w)
    ant = ult.groupby(base.match_id, sort=False).shift(w)
    return (ult - ant).add_prefix('r_')


def junta(f, pts, novas):
    novas = pd.concat([pts[['match_id', 'Pt']], novas], axis=1)
    g = f.drop(columns=[c for c in novas if c in f and c not in ('match_id', 'Pt')])
    g = g.merge(novas, on=['match_id', 'Pt'], how='left', validate='one_to_one')
    assert len(g) == len(f)
    return g


def ajusta(g, cols, parte):
    tr, al = g[g.split == 'treino'], g[g.split == parte].copy()
    m = gb.constroi(ESC, cols).fit(tr, tr.alvo.to_numpy())
    al['p'] = m.predict(al)
    assert np.allclose(m.predict(lg.espelho(al)), 1 - al.p)
    return m, al


def salvas(prefixo, al):
    s = pd.read_parquet(SAIDAS / f'predicoes_{prefixo}.parquet')
    s = al[['match_id', 'Pt', 'p', 'f_dif_sets', 'f_dif_games', 'f_dif_pts']].merge(
        s, on=['match_id', 'Pt'], validate='one_to_one')
    assert len(s) == len(al)
    return s


def lider(d, com_pontos=True):
    """1 se o jogador 1 está na frente (sets, depois games, depois pontos), 0 se atrás, 0,5 se empatado."""
    s = np.sign(d.f_dif_sets.to_numpy())
    s = np.where(s == 0, np.sign(d.f_dif_games), s)
    if com_pontos:
        s = np.where(s == 0, np.sign(d.f_dif_pts), s)
    return 0.5 + 0.5 * s   # empate vale 0,5: a acurácia esperada de um sorteio


def reducao(d, a, b, rng):
    return lg.boot_reducao(gb.por_partida_brier(d, a), gb.por_partida_brier(d, b), rng)


def acc(d, col, por_decil=False):
    return lg.resumo(lg.por_partida(d, col), 'decil' if por_decil else None)['acc']


def correlacoes(g, prefixo):
    """Correlação com o placar: pares entram como j1 - j2; simétricas contra |logit|."""
    tr = g[g.split == 'treino']
    lm = tr.logit_markov
    out = {}
    pares = lg.PARES if prefixo == 'r_' else [p for p in lg.PARES if p[0] in gb.DO_JOGO]
    for a, b in pares:
        if a.startswith(prefixo):
            out[a[:-3]] = (tr[a] - tr[b]).corr(lm)
    sinal = REL_NEGA if prefixo == 'r_' else ['f_mom_pts_j1', 'f_press_j1']
    for c in sinal:
        out[c] = tr[c].corr(lm)
    for c in (REL_IGUAIS if prefixo == 'r_' else ['f_fad_rally', 'f_ritmo_ralis_longos']):
        out[c] = tr[c].corr(lm.abs())
    return out


def main():
    rng = np.random.default_rng(0)
    f, _ = lg.carrega()
    pts, est = pontos()
    f = junta(f, pts, relativas(pts, est, 30))   # colunas r_ precisam existir em todo ajuste

    # 1. janelas das variáveis originais; (20, 30) tem de reproduzir o modelo congelado
    jan = {}
    for c, l in JANELAS_ORIG:
        g = junta(f, pts, originais(pts, est, c, l))
        m, feat = ajusta(g, VAR0, 'validacao')
        al = salvas('ensaio', feat)
        if (c, l) == (20, 30):
            assert all(np.allclose(g[k], f[k], equal_nan=True) for k in gb.DO_JOGO)
            assert np.allclose(al.p, al.p_esc), 'não reproduziu o modelo congelado'
            congelado, va_feat, va = m, feat, al
        jan[(c, l)] = (gb.por_partida_brier(al, 'p').mean(), *reducao(al, 'p', 'p_placar', rng))
        print('janelas', c, l, jan[(c, l)], flush=True)

    # 2. variáveis relativas no lugar das do jogo; w escolhido na validação
    rel = {}
    for w in JANELAS:
        _, al = ajusta(junta(f, pts, relativas(pts, est, w)), PLACAR + RELATIVAS, 'validacao')
        al = salvas('ensaio', al)
        rel[w] = (gb.por_partida_brier(al, 'p').mean(), *reducao(al, 'p', 'p_placar', rng),
                  *reducao(al, 'p', 'p_esc', rng))
        print('relativas', w, rel[w], flush=True)
    w_est = min(rel, key=lambda w: rel[w][0])
    g_rel = junta(f, pts, relativas(pts, est, w_est))
    _, te = ajusta(g_rel, PLACAR + RELATIVAS, 'teste')
    te = salvas('teste', te)
    teste_rel = {k: reducao(te, 'p', k, rng) for k in ('p_placar', 'p_esc', 'p_markov')}
    teste_rel['brier'] = gb.por_partida_brier(te, 'p').mean()
    teste_rel['acc'] = acc(te, 'p')

    # 3. quanto cada variável do jogo carrega do placar
    corr_orig, corr_rel = correlacoes(f, 'f_'), correlacoes(g_rel, 'r_')

    # 4. SHAP do modelo congelado (modelo m, na ótica do jogador 1, em log-odds)
    X = congelado._prep(va_feat)
    phi = shap.TreeExplainer(congelado.est).shap_values(X)
    assert phi.shape == X.shape
    w = lg.pesos(va_feat)
    por_var = pd.Series((w[:, None] * np.abs(phi)).sum(0) / w.sum(), index=X.columns).sort_values(ascending=False)
    idx = {c: i for i, c in enumerate(X.columns)}
    por_grupo = pd.Series({k: (w * np.abs(phi[:, [idx[c] for c in cols]].sum(1))).sum() / w.sum()
                           for k, cols in GRUPOS.items()}).sort_values(ascending=False)

    # 5. quem está na frente vence
    lid = {}
    for nome, d in (('validacao', va), ('teste', te)):
        d['p_lider'], d['p_lider_games'] = lider(d), lider(d, com_pontos=False)
        lid[nome] = {k: acc(d, k) for k in ('p_lider', 'p_lider_games', 'p_markov', 'p_esc', 'p_elo')}
        lid[nome]['empate'] = np.average(d.p_lider == 0.5, weights=lg.pesos(d))
    dec = {k: acc(te, k, True) for k in ('p_elo', 'p_markov', 'p_lr', 'p_esc', 'p_lider')}

    figuras(por_var, dec)
    relatorio(jan, rel, w_est, teste_rel, corr_orig, corr_rel, por_var, por_grupo, lid, dec)


NOME_VAR = {
    'logit_markov': 'logit do Markov', 'f_dif_sets': 'diferença de sets', 'f_dif_games': 'diferença de games',
    'f_dif_pts': 'diferença de pontos no game', 'f_saca_j1': 'jogador 1 saca', 'f_pt_idx': 'número do ponto',
    'f_melhor_de': 'melhor de 3 ou 5', 'f_tiebreak': 'tiebreak',
    'f_mom_pts_j1': 'momentum', 'f_press_j1': 'pressão', 'f_fad_rally': 'rali médio',
    'f_ritmo_ralis_longos': 'ralis longos',
}


def nome_var(c):
    if c in NOME_VAR:
        return NOME_VAR[c]
    base, j = c[2:-3], c[-1]
    rot = {'sets': 'sets', 'games': 'games', 'pts': 'pontos no game', 'break_point': 'break point',
           'set_point': 'set point', 'match_point': 'match point', 'fad_rede': 'erros na rede',
           'sq_1in': '1º saque dentro', 'sq_ace': 'aces', 'sq_df': 'duplas faltas', 'sq_ganhou': 'pontos no saque'}
    return f'{rot.get(base, base)} (j{j})'


def figuras(por_var, dec):
    top = por_var.head(15)[::-1]
    jogo = [c in gb.DO_JOGO for c in top.index]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.barh([nome_var(c) for c in top.index], top, color=['C3' if j else 'C0' for j in jogo])
    ax.set_xlabel('Média de |SHAP| (log-odds)')
    ax.bar_label(ax.containers[0], fontsize=7, padding=2,
                 labels=[f'{v:.3f}'.replace('.', ',') for v in top])
    ax.grid(axis='x', alpha=0.3)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color='C0'), plt.Rectangle((0, 0), 1, 1, color='C3')],
              labels=['Placar', 'Jogo'], fontsize=8, frameon=False, loc='lower right')
    ax.xaxis.set_major_formatter(gb.FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',')))
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURAS / f'pos_shap.{ext}', dpi=200)
    plt.close(fig)

    x = np.arange(10) * 10 + 5
    estilo = {'p_elo': ('Elo constante', '0.4', '--', None), 'p_markov': ('Markov (só placar)', 'C0', '-', None),
              'p_lr': ('Regressão logística', 'C2', '-', None), 'p_esc': ('Gradient boosting', 'C3', '-', 'o'),
              'p_lider': ('Quem está na frente', 'C1', ':', 'x')}
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for k, (rot, cor, ls, mk) in estilo.items():
        ax.plot(x, dec[k], color=cor, ls=ls, lw=1.6, marker=mk, ms=4, label=rot)
    ax.set_xlabel('Parte da partida já disputada (%)')
    ax.set_ylabel('Acurácia')
    ax.set_xticks(range(0, 101, 10))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    gb.virgula(ax)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURAS / f'pos_acc_lider.{ext}', dpi=200)
    plt.close(fig)


def pct(r):
    return f'{100 * r[0]:.2f}% [{100 * r[1]:.2f}; {100 * r[2]:.2f}]'


def relatorio(jan, rel, w_est, teste_rel, corr_orig, corr_rel, por_var, por_grupo, lid, dec):
    with open(SAIDAS / 'relatorio_pos_teste.md', 'w') as arq:
        w = arq.write
        w('# Análises pós-teste (pedidas pelo orientador em 06/11/2026)\n\n')
        w('Exploratórias, feitas depois do teste da H1. O modelo congelado e a H1 não mudam. '
          f'Hiperparâmetros do modelo congelado em tudo: {ESC["folhas"]} folhas, {ESC["arvores"]} árvores.\n\n')

        w('## 1. Janelas das variáveis do jogo (validação)\n\n')
        w('Redução do Brier sobre o boosting só com o placar (IC95%). (20, 30) = modelo congelado, reproduzido.\n\n')
        w('| Momentum | Demais janelas | Brier | Redução × só placar |\n|---|---|---|---|\n')
        for (c, l), r in jan.items():
            w(f'| {c} | {l} | {r[0]:.4f} | {pct(r[1:])} |\n')

        w('\n## 2. Variáveis relativas no lugar das do jogo\n\n')
        w('Cada indicador vira (taxa nos últimos w pontos) − (taxa nos w anteriores). '
          'Validação, reduções do Brier com IC95%:\n\n')
        w('| w | Brier | × só placar | × modelo congelado |\n|---|---|---|---|\n')
        for k, r in rel.items():
            w(f'| {k} | {r[0]:.4f} | {pct(r[1:4])} | {pct(r[4:7])} |\n')
        w(f'\nw escolhido na validação: **{w_est}**. Teste (exploratório, medido uma vez):\n\n')
        w(f'- Brier {teste_rel["brier"]:.4f}, acurácia {100 * teste_rel["acc"]:.1f}%\n')
        w(f'- × só placar: {pct(teste_rel["p_placar"])}\n')
        w(f'- × modelo congelado: {pct(teste_rel["p_esc"])}\n')
        w(f'- × Markov: {pct(teste_rel["p_markov"])}\n')

        w('\n## 3. Correlação com o placar (treino)\n\n')
        w('Pares j1/j2 entram como j1 − j2 e são correlacionados com o logit do Markov; '
          'variáveis iguais para os dois jogadores, com |logit|.\n\n')
        w('| Original | r | Relativa | r |\n|---|---|---|---|\n')
        for (a, ra), (b, rb) in zip(corr_orig.items(), corr_rel.items()):
            w(f'| {a} | {ra:+.3f} | {b} | {rb:+.3f} |\n')

        w('\n## 4. SHAP do modelo congelado (validação)\n\n')
        w('Média de |SHAP| em log-odds, peso igual por partida. Grupos: |soma dos SHAP do grupo|.\n\n')
        w('| Grupo | Média de |SHAP| | % da soma |\n|---|---|---|\n')
        for k, v in por_grupo.items():
            w(f'| {k} | {v:.4f} | {100 * v / por_grupo.sum():.1f}% |\n')
        w('\n| Variável | Média de |SHAP| |\n|---|---|\n')
        for k, v in por_var.items():
            w(f'| {k} ({nome_var(k)}) | {v:.4f} |\n')

        w('\n## 5. Quem está na frente no placar vence\n\n')
        w('Acurácia com peso igual por partida. Empate (sets, games e pontos iguais) vale 0,5, '
          'a acurácia esperada de um sorteio. "Só sets e games" ignora os pontos do game.\n\n')
        w('| Conjunto | Líder | Líder (só sets e games) | Markov | Boosting | Elo | Pontos empatados |\n'
          '|---|---|---|---|---|---|---|\n')
        for k, r in lid.items():
            w(f'| {k} | {100 * r["p_lider"]:.1f}% | {100 * r["p_lider_games"]:.1f}% | {100 * r["p_markov"]:.1f}% '
              f'| {100 * r["p_esc"]:.1f}% | {100 * r["p_elo"]:.1f}% | {100 * r["empate"]:.1f}% |\n')
        w('\nTeste, acurácia por décimo:\n\n| Décimo | Líder | Markov | Regressão logística | Boosting | Elo |\n'
          '|---|---|---|---|---|---|\n')
        for d in range(10):
            w(f'| {10 * d}–{10 * d + 10}% | ' + ' | '.join(
                f'{100 * dec[k][d]:.1f}%' for k in ('p_lider', 'p_markov', 'p_lr', 'p_esc', 'p_elo')) + ' |\n')
        w('\nFiguras: `figuras/pos_shap.pdf`, `figuras/pos_acc_lider.pdf`.\n')
    print(open(SAIDAS / 'relatorio_pos_teste.md').read())


if __name__ == '__main__':
    main()
