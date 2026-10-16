"""Etapa 3 - regressão logística começando em 50%, contra o Markov e o Elo.

Entrada : saidas/features.parquet, saidas/elo.parquet, saidas/pontos.parquet, saidas/partidas.parquet
Saída   : saidas/relatorio_modelos_etapa3.md, saidas/figuras/etapa3_*.pdf/png, saidas/predicoes_validacao.parquet

Pergunta (sugestão do orientador): partindo de 50%, sem saber quem joga, quanto
se prevê só com o que acontece na partida, e como isso evolui ao longo do jogo?

- 50% por construção: o treino vê cada ponto dos dois lados (o espelho troca
  jogador 1 e 2 e inverte o rótulo) e a previsão é a média antissimétrica
  p = [m(x) + 1 - m(espelho(x))] / 2. Assim p(x) + p(espelho(x)) = 1 sempre.
- Adversário: Markov só-placar (06_markov.py). A LR recebe logit(Markov) como
  entrada, então a pergunta vira "as variáveis do jogo acrescentam algo ao
  placar?". O Markov recalibrado (LR só com logit(Markov)) separa o ganho das
  variáveis do ganho de simplesmente recalibrar o Markov.
- Elo constante (05_elo.py): referência externa que sabe quem joga desde o
  primeiro ponto. Não entra no modelo.
- Treino e avaliação com peso igual por partida. Contando pontos, as partidas
  longas (mais equilibradas) dominam o ajuste e o modelo sai tímido nas curtas.
- Avaliação por décimo da partida, com peso igual por partida. A fração jogada
  usa o total de pontos da partida, então serve só para agrupar, nunca como
  variável.

O conjunto de teste não é tocado aqui: só treino (ajuste) e validação (leitura).
"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
SAIDAS = RAIZ / 'saidas'
FIGURAS = SAIDAS / 'figuras'
spec = importlib.util.spec_from_file_location('markov', RAIZ / 'src' / '06_markov.py')
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)

# como cada variável muda quando os jogadores trocam de lugar
PARES = [('f_sets_j1', 'f_sets_j2'), ('f_games_j1', 'f_games_j2'), ('f_pts_j1', 'f_pts_j2'),
         ('f_break_point_j1', 'f_break_point_j2'), ('f_set_point_j1', 'f_set_point_j2'),
         ('f_match_point_j1', 'f_match_point_j2'), ('f_fad_rede_j1', 'f_fad_rede_j2'),
         ('f_sq_1in_j1', 'f_sq_1in_j2'), ('f_sq_ace_j1', 'f_sq_ace_j2'),
         ('f_sq_df_j1', 'f_sq_df_j2'), ('f_sq_ganhou_j1', 'f_sq_ganhou_j2')]
NEGA = ['f_dif_sets', 'f_dif_games', 'f_dif_pts', 'logit_markov']
COMPLEMENTO = ['f_saca_j1', 'f_mom_pts_j1', 'f_press_j1']   # frações do j1, entram centradas (x - 0,5)
IGUAIS = ['f_tiebreak', 'f_pt_idx', 'f_melhor_de', 'f_fad_rally', 'f_ritmo_ralis_longos']
VARIAVEIS = [c for par in PARES for c in par] + NEGA + COMPLEMENTO + IGUAIS

N_BOOT = 2000
EPS = 1e-6


def espelho(X):
    E = X.copy()
    for a, b in PARES:
        E[a], E[b] = X[b], X[a]
    E[NEGA + COMPLEMENTO] = -X[NEGA + COMPLEMENTO]
    return E


class Modelo5050:
    """Classificador treinado nos dois lados de cada ponto; previsão antissimétrica.

    `est` é qualquer classificador do scikit-learn (padrão: LR padronizada).
    `inter` lista variáveis simétricas que entram também multiplicadas pelo
    logit do Markov; o produto troca de sinal no espelho, então nada se quebra.
    `peso_partida=False` volta ao treino contando pontos (só para diagnóstico).
    """

    def __init__(self, cols, est=None, inter=(), peso_partida=True):
        self.cols, self.inter, self.peso_partida = cols, list(inter), peso_partida
        self.est = est if est is not None else make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000))

    def _prep(self, X):
        Z = X[self.cols].fillna(self.medias[self.cols])
        for v in self.inter:
            Z['ix_' + v] = Z.logit_markov * Z[v]
        return Z

    def fit(self, X, y):
        peso = pesos(X) if self.peso_partida else np.ones(len(X))
        peso = np.r_[peso, peso] / peso.mean()
        X = X[VARIAVEIS]
        A = pd.concat([X, espelho(X)], ignore_index=True)
        self.medias = A.mean()   # simétricas por construção: imputar não quebra o espelho
        chave = self.est.steps[-1][0] + '__sample_weight' if hasattr(self.est, 'steps') else 'sample_weight'
        self.est.fit(self._prep(A), np.r_[y, 1 - y], **{chave: peso})
        return self

    def _m(self, X):
        return self.est.predict_proba(self._prep(X))[:, 1]

    def predict(self, X):
        X = X[VARIAVEIS]
        return (self._m(X) + 1 - self._m(espelho(X))) / 2


def pesos(df):
    """Peso de cada ponto = 1 / (pontos da partida x partidas): soma 1, igual por partida."""
    return 1 / df.groupby('match_id').Pt.transform('size').to_numpy() / df.match_id.nunique()


def carrega():
    f = pd.read_parquet(SAIDAS / 'features.parquet')
    pts = pd.read_parquet(SAIDAS / 'pontos.parquet', columns=['match_id', 'Pt', 'Svr', 'PtWinner'])
    cod = pd.read_parquet(SAIDAS / 'partidas.parquet').set_index('match_id')['Final TB?']
    elo = pd.read_parquet(SAIDAS / 'elo.parquet').set_index('match_id')

    tr = pts[pts.match_id.isin(f.match_id[f.split == 'treino'])]
    p_saque = (tr.Svr == tr.PtWinner).mean()

    f['p_markov'] = mk.p_markov(f, f.match_id.map(cod), p_saque)
    f['logit_markov'] = np.log(f.p_markov / (1 - f.p_markov))
    f['p_elo'] = f.match_id.map(elo.p_elo)
    # centradas, o espelho dessas frações é só trocar o sinal: exato em ponto flutuante,
    # ao contrário de 1 - (1 - x), que às vezes muda o último bit e o lado de um corte da árvore
    f[COMPLEMENTO] -= 0.5
    n = f.groupby('match_id').Pt.transform('size')
    f['decil'] = np.minimum(((f.groupby('match_id').cumcount()) / n * 10).astype(int), 9)
    return f, p_saque


def por_partida(df, col):
    """Brier, log-loss e acurácia por partida (média dos pontos dela)."""
    p, y = df[col].clip(EPS, 1 - EPS), df.alvo
    m = pd.DataFrame({
        'match_id': df.match_id, 'decil': df.decil,
        'brier': (p - y) ** 2,
        'logloss': -(y * np.log(p) + (1 - y) * np.log(1 - p)),
        'acc': np.where(np.isclose(p, 0.5), 0.5, (p > 0.5) == y)})
    return m


def resumo(m, chave=None):
    g = m.groupby(['match_id'] + ([chave] if chave else []))[['brier', 'logloss', 'acc']].mean()
    return g.groupby(chave).mean() if chave else g.mean()


def boot_reducao(a, b, rng):
    """IC95% da redução relativa do Brier de `a` sobre `b` (vetores por partida)."""
    idx = rng.integers(0, len(a), (N_BOOT, len(a)))
    r = 1 - a[idx].mean(1) / b[idx].mean(1)
    return 1 - a.mean() / b.mean(), *np.percentile(r, [2.5, 97.5])


def main():
    f, p_saque = carrega()
    tr, va = f[f.split == 'treino'], f[f.split == 'validacao'].copy()

    lr = Modelo5050(VARIAVEIS).fit(tr, tr.alvo.to_numpy())
    rec = Modelo5050(['logit_markov']).fit(tr, tr.alvo.to_numpy())
    va['p_lr'] = lr.predict(va)
    va['p_rec'] = rec.predict(va)
    va['p_trivial'] = 0.5
    assert np.allclose(lr.predict(espelho(va)), 1 - va.p_lr)
    va[['match_id', 'Pt', 'decil', 'alvo', 'p_markov', 'p_rec', 'p_lr', 'p_elo']].to_parquet(
        SAIDAS / 'predicoes_validacao.parquet', index=False)

    nomes = {'p_trivial': 'Sempre 50%', 'p_markov': 'Markov (só placar)',
             'p_rec': 'Markov recalibrado', 'p_lr': 'LR in-match 50/50', 'p_elo': 'Elo constante'}
    met = {k: por_partida(va, k) for k in nomes}
    geral = pd.DataFrame({nomes[k]: resumo(m) for k, m in met.items()}).T
    dec = {k: resumo(m, 'decil') for k, m in met.items()}

    rng = np.random.default_rng(0)
    bp = {k: m.groupby('match_id').brier.mean().to_numpy() for k, m in met.items()}
    red = {'Markov': boot_reducao(bp['p_lr'], bp['p_markov'], rng),
           'Markov recalibrado': boot_reducao(bp['p_lr'], bp['p_rec'], rng)}
    red_dec = []
    for d in range(10):
        a = met['p_lr'][met['p_lr'].decil == d].groupby('match_id').brier.mean().to_numpy()
        b = met['p_markov'][met['p_markov'].decil == d].groupby('match_id').brier.mean().to_numpy()
        red_dec.append(boot_reducao(a, b, rng))

    cruza = {k: next((d for d in range(10) if dec[k].brier[d] < dec['p_elo'].brier[d]), None)
             for k in ('p_markov', 'p_lr')}
    p1 = va[va.Pt == va.groupby('match_id').Pt.transform('min')]

    coef = pd.Series(lr.est[-1].coef_[0], index=VARIAVEIS)
    graficos(dec, nomes)
    relatorio(f, va, p_saque, geral, dec, nomes, red, red_dec, cruza, p1, coef)


def graficos(dec, nomes):
    FIGURAS.mkdir(exist_ok=True)
    x = np.arange(10) * 10 + 5
    estilo = {'p_markov': ('C0', '-'), 'p_rec': ('C0', ':'), 'p_lr': ('C3', '-'),
              'p_elo': ('0.4', '--'), 'p_trivial': ('0.7', ':')}
    for met, rot in (('brier', 'Brier score (menor é melhor)'), ('acc', 'Acurácia')):
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        for k in ('p_trivial', 'p_elo', 'p_markov', 'p_rec', 'p_lr'):
            cor, ls = estilo[k]
            ax.plot(x, dec[k][met], color=cor, ls=ls, marker='o' if k == 'p_lr' else None,
                    ms=3.5, lw=1.6, label=nomes[k])
        ax.set_xlabel('Parte da partida já disputada (%)')
        ax.set_ylabel(rot)
        ax.set_xticks(range(0, 101, 10))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        for ext in ('pdf', 'png'):
            fig.savefig(FIGURAS / f'etapa3_{met}_por_decil.{ext}', dpi=200)
        plt.close(fig)


def relatorio(f, va, p_saque, geral, dec, nomes, red, red_dec, cruza, p1, coef):
    with open(SAIDAS / 'relatorio_modelos_etapa3.md', 'w') as arq:
        w = arq.write
        w('# Etapa 3 - Markov só-placar, Elo e regressão logística 50/50\n\n')
        w('Ajuste no treino (até 2023), leitura na validação (2024). Teste intocado.\n\n')
        w(f'- p de saque (treino, igual para os dois jogadores): **{p_saque:.4f}**\n')
        w(f'- validação: {va.match_id.nunique():,} partidas, {len(va):,} pontos\n')
        w(f'- primeiro ponto de cada partida, LR in-match: média {p1.p_lr.mean():.4f}, '
          f'faixa [{p1.p_lr.min():.4f}, {p1.p_lr.max():.4f}]; Markov: {p1.p_markov.mean():.4f}\n\n')

        w('## Partida inteira (peso igual por partida)\n\n')
        w('| modelo | Brier | log-loss | acurácia |\n|---|---:|---:|---:|\n')
        for nome, r in geral.iterrows():
            w(f'| {nome} | {r.brier:.4f} | {r.logloss:.4f} | {100 * r.acc:.1f}% |\n')
        w('\nRedução relativa do Brier da LR in-match (IC95% por bootstrap de partidas, '
          f'{N_BOOT} reamostras):\n\n')
        for k, (r, lo, hi) in red.items():
            w(f'- sobre {k}: **{100 * r:.1f}%** [{100 * lo:.1f}%, {100 * hi:.1f}%]\n')

        w('\n## Por décimo da partida\n\n')
        w('Brier por décimo (peso igual por partida dentro de cada décimo):\n\n')
        cab = ['décimo'] + [nomes[k] for k in ('p_markov', 'p_rec', 'p_lr', 'p_elo')] + ['redução LR x Markov [IC95%]']
        w('| ' + ' | '.join(cab) + ' |\n|' + '---|' + '---:|' * (len(cab) - 1) + '\n')
        for d in range(10):
            r, lo, hi = red_dec[d]
            w(f'| {10 * d}-{10 * d + 10}% | ' + ' | '.join(f'{dec[k].brier[d]:.4f}' for k in
                                                       ('p_markov', 'p_rec', 'p_lr', 'p_elo'))
              + f' | {100 * r:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] |\n')
        w('\nAcurácia por décimo:\n\n| décimo | ' + ' | '.join(nomes[k] for k in ('p_markov', 'p_lr', 'p_elo'))
          + ' |\n|---|---:|---:|---:|\n')
        for d in range(10):
            w(f'| {10 * d}-{10 * d + 10}% | ' + ' | '.join(f'{100 * dec[k].acc[d]:.1f}%' for k in
                                                       ('p_markov', 'p_lr', 'p_elo')) + ' |\n')
        for k, d in cruza.items():
            txt = f'a partir do décimo {10 * d}-{10 * d + 10}%' if d is not None else 'em nenhum décimo'
            w(f'\n{nomes[k]} supera o Elo constante (Brier) {txt}.')
        w('\n\nFiguras: `figuras/etapa3_brier_por_decil.pdf`, `figuras/etapa3_acc_por_decil.pdf`.\n')

        w('\n## Coeficientes da LR (variáveis padronizadas)\n\n')
        w('Como o treino é espelhado, cada par j1/j2 tem coeficientes simétricos; vale ler o '
          'tamanho, não o sinal isolado.\n\n| variável | coeficiente |\n|---|---:|\n')
        for c, v in coef.reindex(coef.abs().sort_values(ascending=False).index).items():
            w(f'| `{c}` | {v:+.3f} |\n')
    print(open(SAIDAS / 'relatorio_modelos_etapa3.md').read())


if __name__ == '__main__':
    main()
