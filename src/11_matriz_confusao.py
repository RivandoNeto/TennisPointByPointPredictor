"""Matriz de confusão do modelo escolhido no teste (análise descritiva pós-teste).

O modelo é simétrico entre os jogadores, então "jogador 1 / jogador 2" seria um rótulo
arbitrário. As classes são definidas pelo favorito pré-jogo do Elo (que o modelo não
conhece): venceu o favorito ou o azarão. Cada partida entra uma vez, com a
previsão no ponto em que 25%, 50% e 75% dos pontos já foram disputados; o vencedor
previsto é quem tem probabilidade acima de 0,5. Só lê saidas/predicoes_teste.parquet.

Saída: saidas/relatorio_matriz_confusao.md, saidas/figuras/pos_confusao.pdf/png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SAIDAS, FIGURAS = RAIZ / 'saidas', RAIZ / 'saidas' / 'figuras'
FRACOES = (0.25, 0.50, 0.75)
CLASSES = ('Favorito', 'Azarão')


def br(v, casas=1):
    return f'{v:.{casas}f}'.replace('.', ',')


def matriz(d, f, col='p_esc'):
    """Linhas: vencedor real (favorito, azarão); colunas: vencedor previsto."""
    d = d.sort_values(['match_id', 'Pt'])
    pos = d.groupby('match_id').cumcount()
    n = d.groupby('match_id').Pt.transform('size')
    s = d[pos == np.ceil(f * n) - 1]
    assert s.match_id.is_unique and (s[col] != 0.5).all()
    fav1 = s.p_elo > 0.5                       # jogador 1 é o favorito do Elo
    real_azarao = fav1 != (s.alvo == 1)
    prev_azarao = fav1 != (s[col] > 0.5)
    m = pd.crosstab(real_azarao, prev_azarao).reindex(index=[False, True], columns=[False, True], fill_value=0)
    return m.to_numpy()


def main():
    d = pd.read_parquet(SAIDAS / 'predicoes_teste.parquet')
    assert (d.p_elo != 0.5).all()
    ms = {f: matriz(d, f) for f in FRACOES}
    n = ms[FRACOES[0]].sum()
    assert all(m.sum() == n == d.match_id.nunique() for m in ms.values())

    fig, axs = plt.subplots(1, len(FRACOES), figsize=(7.4, 2.9), sharey=True)
    for ax, (f, m) in zip(axs, ms.items()):
        lin = m / m.sum(axis=1, keepdims=True)
        ax.imshow(lin, cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{m[i, j]}\n({br(100 * lin[i, j])}%)', ha='center', va='center',
                        fontsize=8, color='white' if lin[i, j] > 0.6 else 'black')
        ax.set_title(f'{int(100 * f)}% da partida\nacurácia {br(100 * np.trace(m) / m.sum())}%', fontsize=9)
        ax.set_xticks([0, 1], CLASSES, fontsize=8)
        ax.set_yticks([0, 1], CLASSES, fontsize=8)
        ax.set_xlabel('Vencedor previsto', fontsize=8)
    axs[0].set_ylabel('Vencedor real', fontsize=8)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURAS / f'pos_confusao.{ext}', dpi=200)
    plt.close(fig)

    with open(SAIDAS / 'relatorio_matriz_confusao.md', 'w') as arq:
        w = arq.write
        w('# Matriz de confusão do gradient boosting no teste (pós-teste, descritiva)\n\n')
        w(f'{n} partidas. Classes pelo favorito pré-jogo do Elo; uma previsão por partida '
          'no ponto em que a fração indicada dos pontos já foi disputada. O Elo, constante, '
          f'aponta sempre o favorito: acerta {ms[FRACOES[0]][0].sum()} e erra todas as '
          f'vitórias do azarão ({ms[FRACOES[0]][1].sum()}).\n\n')
        w('| Fração | Fav. real, prev. fav. | Fav. real, prev. azarão | Azarão real, prev. fav. '
          '| Azarão real, prev. azarão | Acurácia | Vitórias do azarão previstas |\n|---|---|---|---|---|---|---|\n')
        for f, m in ms.items():
            w(f'| {int(100 * f)}% | {m[0, 0]} | {m[0, 1]} | {m[1, 0]} | {m[1, 1]} | '
              f'{br(100 * np.trace(m) / n)}% | {br(100 * m[1, 1] / m[1].sum())}% |\n')
        w('\nFigura: `figuras/pos_confusao.pdf`.\n')
    print(open(SAIDAS / 'relatorio_matriz_confusao.md').read())


if __name__ == '__main__':
    main()
