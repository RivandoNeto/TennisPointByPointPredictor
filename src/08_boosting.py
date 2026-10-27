"""Etapa 4 - gradient boosting começando em 50%, calibração e escolha do modelo.

Entrada : as mesmas da etapa 3 (via 07_logistica.carrega)
Saída   : saidas/relatorio_modelos_etapa4.md, saidas/modelo_escolhido.json,
          saidas/figuras/etapa4_*.pdf/png

- Candidatos, todos com o truque do espelho da etapa 3 (Modelo5050): a LR, a LR
  com interações logit(Markov) x variáveis simétricas, e o gradient boosting
  (HistGradientBoosting), que acha interações sozinho.
- Boosting: grade pequena de tamanho de árvore; o número de árvores sai da curva
  na validação. Sem early stopping interno, que sortearia pontos (e espelhos) da
  mesma partida para os dois lados da divisão.
- Escolhido = menor Brier na validação, partida inteira, peso igual por partida.
- Treino com peso igual por partida (Modelo5050). O mesmo boosting treinado
  contando pontos entra só como diagnóstico de calibração.
- Calibração: temperatura antissimétrica p' = s(a logit p) e isotônica espelhada,
  avaliadas por validação cruzada em duas metades de partidas da validação. Só
  entra se o IC95% do ganho ficar acima de zero.
- Ablação: o escolhido é retreinado sem cada família de variáveis do jogo.
- A escolha fica congelada em modelo_escolhido.json, lido por 09_teste.py. O
  teste não é tocado aqui.
"""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

RAIZ = Path(__file__).resolve().parent.parent
SAIDAS = RAIZ / 'saidas'
FIGURAS = SAIDAS / 'figuras'
spec = importlib.util.spec_from_file_location('logistica', RAIZ / 'src' / '07_logistica.py')
lg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lg)

GRADE_FOLHAS = (4, 7, 15)
MAX_ARVORES = 1500
FAMILIAS = {
    'saque': ['f_sq_1in_j1', 'f_sq_1in_j2', 'f_sq_ace_j1', 'f_sq_ace_j2',
              'f_sq_df_j1', 'f_sq_df_j2', 'f_sq_ganhou_j1', 'f_sq_ganhou_j2'],
    'momentum': ['f_mom_pts_j1'],
    'pressão': ['f_press_j1'],
    'fadiga': ['f_fad_rede_j1', 'f_fad_rede_j2', 'f_fad_rally'],
    'ritmo': ['f_ritmo_ralis_longos'],
}
DO_JOGO = [c for cols in FAMILIAS.values() for c in cols]


def boosting(folhas, arvores):
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=arvores, max_leaf_nodes=folhas, min_samples_leaf=1000,
        early_stopping=False, random_state=0)


def constroi(esc, cols=lg.VARIAVEIS):
    """Modelo5050 a partir da especificação de modelo_escolhido.json."""
    if esc['modelo'] == 'gb':
        return lg.Modelo5050(cols, boosting(esc['folhas'], esc['arvores']))
    inter = [v for v in lg.IGUAIS if v in cols] if esc['modelo'] == 'lr_inter' else ()
    return lg.Modelo5050(cols, inter=inter)


def aplica(cal, p):
    if cal is None:
        return p
    if cal['tipo'] == 'temperatura':
        return expit(cal['a'] * logit(np.clip(p, lg.EPS, 1 - lg.EPS)))
    g = lambda x: np.interp(x, cal['x'], cal['y'])
    return (g(p) + 1 - g(1 - p)) / 2


def ajusta_cal(tipo, p, y, w):
    """Calibração que preserva p(x) + p(espelho(x)) = 1."""
    if tipo == 'temperatura':
        a = minimize_scalar(lambda a: (w * (aplica({'tipo': tipo, 'a': a}, p) - y) ** 2).sum(),
                            bounds=(0.2, 5), method='bounded').x
        return {'tipo': tipo, 'a': float(a)}
    iso = IsotonicRegression(out_of_bounds='clip').fit(np.r_[p, 1 - p], np.r_[y, 1 - y], np.r_[w, w])
    return {'tipo': tipo, 'x': iso.X_thresholds_.tolist(), 'y': iso.y_thresholds_.tolist()}


def por_partida_brier(df, col):
    return lg.por_partida(df, col).groupby('match_id').brier.mean().to_numpy()


def calibracao_curva(p, y, w, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    soma = np.bincount(b, w, bins)
    medio = np.bincount(b, w * p, bins) / soma
    freq = np.bincount(b, w * y, bins) / soma
    return medio, freq, soma, (soma * np.abs(medio - freq)).sum() / soma.sum()


def main():
    f, p_saque = lg.carrega()
    tr, va = f[f.split == 'treino'], f[f.split == 'validacao'].copy()
    y_tr, y, w = tr.alvo.to_numpy(), va.alvo.to_numpy(), lg.pesos(va)
    brier = lambda p: (w * (p - y) ** 2).sum()

    # boosting: curva do Brier na validação a cada árvore, para cada tamanho de árvore
    Xa, Xb = va[lg.VARIAVEIS], lg.espelho(va[lg.VARIAVEIS])
    grade = []
    for folhas in GRADE_FOLHAS:
        m = constroi({'modelo': 'gb', 'folhas': folhas, 'arvores': MAX_ARVORES}).fit(tr, y_tr)
        curva = [brier((a[:, 1] + 1 - b[:, 1]) / 2) for a, b in
                 zip(m.est.staged_predict_proba(m._prep(Xa)), m.est.staged_predict_proba(m._prep(Xb)))]
        i = int(np.argmin(curva))
        grade.append({'folhas': folhas, 'arvores': i + 1, 'brier': curva[i], 'curva': curva})
        print(f'gb {folhas} folhas: {i + 1} árvores, Brier {curva[i]:.5f}', flush=True)
    g = min(grade, key=lambda r: r['brier'])

    candidatos = {'lr': {'modelo': 'lr'}, 'lr_inter': {'modelo': 'lr_inter'},
                  'gb': {'modelo': 'gb', 'folhas': g['folhas'], 'arvores': g['arvores']}}
    modelos = {k: constroi(e).fit(tr, y_tr) for k, e in candidatos.items()}
    for k, m in modelos.items():
        va['p_' + k] = m.predict(va)
    rec = lg.Modelo5050(['logit_markov']).fit(tr, y_tr)
    va['p_rec'], va['p_trivial'] = rec.predict(va), 0.5
    escolhido = min(candidatos, key=lambda k: brier(va['p_' + k]))
    so_placar = constroi(candidatos[escolhido], [c for c in lg.VARIAVEIS if c not in DO_JOGO])
    va['p_placar'] = so_placar.fit(tr, y_tr).predict(va)
    p = va['p_' + escolhido].to_numpy()
    assert np.allclose(modelos[escolhido].predict(lg.espelho(va)), 1 - p)

    # calibração: ajusta numa metade das partidas, mede na outra, e vice-versa
    rng = np.random.default_rng(0)
    ids = va.match_id.unique()
    metade = va.match_id.isin(rng.choice(ids, len(ids) // 2, replace=False)).to_numpy()
    cal_cv, cal = {}, {}
    for tipo in ('temperatura', 'isotonica'):
        q = p.copy()
        for parte in (metade, ~metade):
            c = ajusta_cal(tipo, p[~parte], y[~parte], w[~parte])
            q[parte] = aplica(c, p[parte])
        va['p_cal'] = q
        cal_cv[tipo] = lg.boot_reducao(por_partida_brier(va, 'p_cal'),
                                       por_partida_brier(va, 'p_' + escolhido), rng)
        cal[tipo] = ajusta_cal(tipo, p, y, w)
    melhor_cal = max(cal_cv, key=lambda t: cal_cv[t][0])
    cal_final = cal[melhor_cal] if cal_cv[melhor_cal][1] > 0 else None
    curva_cal = calibracao_curva(p, y, w)
    por_ponto = lg.Modelo5050(lg.VARIAVEIS, boosting(g['folhas'], g['arvores']), peso_partida=False)
    p_ponto = por_ponto.fit(tr, y_tr).predict(va)
    curva_ponto = calibracao_curva(p_ponto, y, w)
    diag = {'brier': brier(p_ponto), 'temperatura': ajusta_cal('temperatura', p_ponto, y, w)['a']}

    # ablação: retreina o escolhido sem cada família
    bp_esc = por_partida_brier(va, 'p_' + escolhido)
    ablacao = {}
    for fam, cols in FAMILIAS.items():
        m = constroi(candidatos[escolhido], [c for c in lg.VARIAVEIS if c not in cols]).fit(tr, y_tr)
        va['p_abl'] = m.predict(va)
        ablacao[fam] = lg.boot_reducao(bp_esc, por_partida_brier(va, 'p_abl'), rng)
        print(f'sem {fam}: {100 * ablacao[fam][0]:.1f}%', flush=True)
    ablacao['todas as do jogo'] = lg.boot_reducao(bp_esc, por_partida_brier(va, 'p_placar'), rng)

    nomes = {'p_trivial': 'Sempre 50%', 'p_elo': 'Elo constante', 'p_markov': 'Markov (só placar)',
             'p_rec': 'Markov recalibrado', 'p_placar': 'Escolhido só com o placar', 'p_lr': 'LR 50/50',
             'p_lr_inter': 'LR 50/50 com interações', 'p_gb': 'Gradient boosting 50/50'}
    comp = compara(va, nomes, 'p_' + escolhido, rng)

    esc = dict(candidatos[escolhido], calibracao=cal_final, p_saque=float(p_saque))
    json.dump(esc, open(SAIDAS / 'modelo_escolhido.json', 'w'), indent=1, ensure_ascii=False)

    figuras_decil(comp[1], nomes, 'p_' + escolhido, 'etapa4')
    graficos(grade, curva_cal, curva_ponto)
    relatorio(va, nomes, escolhido, grade, comp, cal_cv, cal, cal_final, curva_cal, curva_ponto, diag, ablacao)


def compara(df, nomes, k_esc, rng):
    """Métricas da partida inteira e por décimo; reduções do escolhido com IC95%."""
    met = {k: lg.por_partida(df, k) for k in nomes}
    geral = pd.DataFrame({nomes[k]: lg.resumo(m) for k, m in met.items()}).T
    dec = {k: lg.resumo(m, 'decil') for k, m in met.items()}
    bp = {k: m.groupby('match_id').brier.mean().to_numpy() for k, m in met.items()}
    red = {nomes[k]: lg.boot_reducao(bp[k_esc], bp[k], rng)
           for k in nomes if k not in (k_esc, 'p_trivial', 'p_elo')}
    red_dec = []
    for d in range(10):
        a, b = (met[k][met[k].decil == d].groupby('match_id').brier.mean().to_numpy() for k in (k_esc, 'p_markov'))
        red_dec.append(lg.boot_reducao(a, b, rng))
    cruza = next((d for d in range(10) if dec[k_esc].brier[d] < dec['p_elo'].brier[d]), None)
    return geral, dec, red, red_dec, cruza


def virgula(ax):
    """Vírgula decimal nos eixos, como no texto da monografia."""
    fmt = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)


def figuras_decil(dec, nomes, k_esc, prefixo):
    FIGURAS.mkdir(exist_ok=True)
    x = np.arange(10) * 10 + 5
    estilo = {'p_trivial': ('0.7', ':'), 'p_elo': ('0.4', '--'), 'p_markov': ('C0', '-'),
              'p_lr': ('C2', '-'), k_esc: ('C3', '-')}
    for met, rot in (('brier', 'Brier score (menor é melhor)'), ('acc', 'Acurácia')):
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        for k, (cor, ls) in estilo.items():
            ax.plot(x, dec[k][met], color=cor, ls=ls, marker='o' if k == k_esc else None,
                    ms=3.5, lw=1.6, label=nomes[k])
        ax.set_xlabel('Parte da partida já disputada (%)')
        ax.set_ylabel(rot)
        ax.set_xticks(range(0, 101, 10))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        virgula(ax)
        fig.tight_layout()
        for ext in ('pdf', 'png'):
            fig.savefig(FIGURAS / f'{prefixo}_{met}_por_decil.{ext}', dpi=200)
        plt.close(fig)


def graficos(grade, curva_cal, curva_ponto):
    figura_calibracao(curva_cal, curva_ponto)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for r in grade:
        ax.plot(np.arange(1, len(r['curva']) + 1), r['curva'], lw=1.3, label=f"{r['folhas']} folhas")
    ax.set_xlabel('Número de árvores')
    ax.set_ylabel('Brier na validação')
    ax.set_ylim(min(r['brier'] for r in grade) - 0.0005, 0.150)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    virgula(ax)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURAS / f'etapa4_arvores.{ext}', dpi=200)
    plt.close(fig)


def figura_calibracao(curva_cal, curva_ponto):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], color='0.6', ls=':', lw=1)
    for (medio, freq, _, _), cor, rot in ((curva_ponto, '0.5', 'treino contando pontos'),
                                          (curva_cal, 'C3', 'treino com peso por partida')):
        ax.plot(medio, freq, color=cor, marker='o', ms=4, lw=1.6, label=rot)
    ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel('Probabilidade prevista')
    ax.set_ylabel('Frequência observada de vitória')
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    virgula(ax)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURAS / f'etapa4_calibracao.{ext}', dpi=200)
    plt.close(fig)


def escreve_comparacao(w, nomes, k_esc, comp):
    geral, dec, red, red_dec, cruza = comp
    w('## Partida inteira (peso igual por partida)\n\n')
    w('| modelo | Brier | log-loss | acurácia |\n|---|---:|---:|---:|\n')
    for nome, r in geral.iterrows():
        marca = ' **(escolhido)**' if nome == nomes[k_esc] else ''
        w(f'| {nome}{marca} | {r.brier:.4f} | {r.logloss:.4f} | {100 * r.acc:.1f}% |\n')
    w(f'\nRedução relativa do Brier do escolhido ({nomes[k_esc]}), IC95% por bootstrap de '
      f'partidas ({lg.N_BOOT} reamostras):\n\n')
    for k, (r, lo, hi) in red.items():
        w(f'- sobre {k}: **{100 * r:.1f}%** [{100 * lo:.1f}%, {100 * hi:.1f}%]\n')

    w('\n## Por décimo da partida\n\n')
    cols = ['p_markov'] + (['p_lr'] if k_esc != 'p_lr' else []) + [k_esc, 'p_elo']
    cab = ['décimo'] + [nomes[k] for k in cols] + ['redução x Markov [IC95%]']
    w('| ' + ' | '.join(cab) + ' |\n|' + '---|' + '---:|' * (len(cab) - 1) + '\n')
    for d in range(10):
        r, lo, hi = red_dec[d]
        w(f'| {10 * d}-{10 * d + 10}% | ' + ' | '.join(f'{dec[k].brier[d]:.4f}' for k in cols)
          + f' | {100 * r:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] |\n')
    w('\nAcurácia por décimo:\n\n| décimo | ' + ' | '.join(nomes[k] for k in ('p_markov', k_esc, 'p_elo'))
      + ' |\n|---|---:|---:|---:|\n')
    for d in range(10):
        w(f'| {10 * d}-{10 * d + 10}% | ' + ' | '.join(f'{100 * dec[k].acc[d]:.1f}%' for k in
                                                   ('p_markov', k_esc, 'p_elo')) + ' |\n')
    txt = f'a partir do décimo {10 * cruza}-{10 * cruza + 10}%' if cruza is not None else 'em nenhum décimo'
    w(f'\nO escolhido supera o Elo constante (Brier) {txt}.\n')


def relatorio(va, nomes, escolhido, grade, comp, cal_cv, cal, cal_final, curva_cal, curva_ponto, diag, ablacao):
    k_esc = 'p_' + escolhido
    with open(SAIDAS / 'relatorio_modelos_etapa4.md', 'w') as arq:
        w = arq.write
        w('# Etapa 4 - gradient boosting, calibração e escolha do modelo\n\n')
        w('Ajuste no treino (até 2023), escolha na validação (2024). Teste intocado.\n\n')
        w(f'- validação: {va.match_id.nunique():,} partidas, {len(va):,} pontos\n')
        p1 = va[va.Pt == va.groupby('match_id').Pt.transform('min')][k_esc]
        w(f'- primeiro ponto, modelo escolhido: média {p1.mean():.4f}, faixa [{p1.min():.4f}, {p1.max():.4f}]\n\n')

        w('## Boosting: tamanho da árvore e número de árvores\n\n')
        w('Taxa de aprendizado 0,05, mínimo de 1000 pontos por folha. O número de árvores é o '
          'que minimiza o Brier na validação (figura `etapa4_arvores.pdf`).\n\n')
        w('| folhas | árvores | Brier |\n|---:|---:|---:|\n')
        for r in grade:
            w(f"| {r['folhas']} | {r['arvores']} | {r['brier']:.5f} |\n")

        w('\n')
        escreve_comparacao(w, nomes, k_esc, comp)

        w('\n## Calibração\n\n')
        medio, freq, soma, ece = curva_cal
        w(f'Erro de calibração esperado (ECE, 10 faixas, peso por partida) do escolhido: **{ece:.4f}**. '
          f'O mesmo boosting treinado contando pontos tem ECE {curva_ponto[3]:.4f}, Brier '
          f"{diag['brier']:.5f} e pede temperatura {diag['temperatura']:.3f} (tímido): as partidas longas, "
          'mais equilibradas, dominam o ajuste por ponto (figura `etapa4_calibracao.pdf`).\n\n')
        w('| faixa | prevista | observada | peso |\n|---|---:|---:|---:|\n')
        for i in range(10):
            w(f'| {i / 10:.1f}-{(i + 1) / 10:.1f} | {medio[i]:.3f} | {freq[i]:.3f} | {soma[i]:.3f} |\n')
        w('\nGanho de calibrar, por validação cruzada em duas metades de partidas:\n\n')
        for t, (r, lo, hi) in cal_cv.items():
            w(f'- {t}: {100 * r:.2f}% [{100 * lo:.2f}%, {100 * hi:.2f}%]\n')
        if 'a' in cal['temperatura']:
            w(f"\nTemperatura ajustada na validação inteira: a = {cal['temperatura']['a']:.3f}.\n")
        w('\nDecisão: ' + (f"calibrar com **{cal_final['tipo']}** (ajustada na validação inteira)."
                           if cal_final else '**sem calibração** (nenhum ganho com IC95% acima de zero).') + '\n')

        w('\n## Ablação: quanto cada família acrescenta\n\n')
        w('Redução do Brier do escolhido completo sobre o mesmo modelo retreinado sem a família '
          '(positivo = a família ajuda).\n\n| sem | redução [IC95%] |\n|---|---:|\n')
        for fam, (r, lo, hi) in ablacao.items():
            w(f'| {fam} | {100 * r:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}] |\n')
        w('\nModelo congelado em `modelo_escolhido.json`.\n')
    print(open(SAIDAS / 'relatorio_modelos_etapa4.md').read())


def refaz_calibracao():
    """Só a figura de calibração, com o modelo congelado; não reescreve modelo_escolhido.json."""
    esc = json.load(open(SAIDAS / 'modelo_escolhido.json'))
    f, _ = lg.carrega()
    tr, va = f[f.split == 'treino'], f[f.split == 'validacao']
    y_tr, y, w = tr.alvo.to_numpy(), va.alvo.to_numpy(), lg.pesos(va)
    p = constroi(esc).fit(tr, y_tr).predict(va)
    por_ponto = lg.Modelo5050(lg.VARIAVEIS, boosting(esc['folhas'], esc['arvores']), peso_partida=False)
    curvas = calibracao_curva(p, y, w), calibracao_curva(por_ponto.fit(tr, y_tr).predict(va), y, w)
    print(f'ECE com peso por partida {curvas[0][3]:.4f}, contando pontos {curvas[1][3]:.4f}')
    figura_calibracao(*curvas)


if __name__ == '__main__':
    refaz_calibracao() if '--figuras' in sys.argv else main()
