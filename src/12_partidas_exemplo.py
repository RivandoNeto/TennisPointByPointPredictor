"""Probabilidade de vitória ponto a ponto em partidas do teste (ilustração, pós-teste).

As quatro finais de Grand Slam de 2025, todas no conjunto de teste. Mostra a
probabilidade do campeão segundo o modelo escolhido, o Markov e o Elo, com o fim de
cada set marcado. Só lê saidas/predicoes_teste.parquet e saidas/pontos.parquet;
não roda o teste nem toca o modelo congelado.

Saída: saidas/figuras/pos_partidas.pdf/png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

RAIZ = Path(__file__).resolve().parent.parent
SAIDAS, FIGURAS = RAIZ / 'saidas', RAIZ / 'saidas' / 'figuras'
PARTIDAS = [
    '20250126-M-Australian_Open-F-Jannik_Sinner-Alexander_Zverev',
    '20250608-M-Roland_Garros-F-Jannik_Sinner-Carlos_Alcaraz',
    '20250713-M-Wimbledon-F-Carlos_Alcaraz-Jannik_Sinner',
    '20250907-M-US_Open-F-Jannik_Sinner-Carlos_Alcaraz',
]
ESTILO = {'p_esc': ('Gradient boosting', 'C3', '-', 1.6),
          'p_markov': ('Markov (só placar)', 'C0', '-', 1.0),
          'p_elo': ('Elo constante', '0.4', '--', 1.0)}


def sets(p):
    """Placar de cada set (games do j1, games do j2) e índice do último ponto dele."""
    p = p.sort_values('Pt').reset_index(drop=True)
    num = p.Set1.astype(int) + p.Set2.astype(int)
    out = []
    for _, g in p.groupby(num, sort=True):
        u = g.iloc[-1]
        g1, g2 = int(u.Gm1) + (u.PtWinner == '1'), int(u.Gm2) + (u.PtWinner == '2')
        out.append((g1, g2, g.index[-1]))
    return out


def main():
    pred = pd.read_parquet(SAIDAS / 'predicoes_teste.parquet')
    pts = pd.read_parquet(SAIDAS / 'pontos.parquet', columns=['match_id', 'Pt', 'Set1', 'Set2', 'Gm1', 'Gm2', 'PtWinner'])

    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=True, sharey=True)
    for ax, mid in zip(axs.flat, PARTIDAS):
        d = pred[pred.match_id == mid].sort_values('Pt').reset_index(drop=True)
        p = pts[pts.match_id == mid]
        assert len(d) == len(p) > 0, mid
        venceu1 = d.alvo.iloc[0] == 1
        j1, j2 = (n.split('_')[-1] for n in mid.split('-')[-2:])
        campeao, vice = (j1, j2) if venceu1 else (j2, j1)

        x = 100 * np.arange(1, len(d) + 1) / len(d)   # parte da partida já disputada
        for col, (rot, cor, ls, lw) in ESTILO.items():
            y = d[col] if venceu1 else 1 - d[col]
            ax.plot(x, y, color=cor, ls=ls, lw=lw, label=rot)
        placar = []
        for g1, g2, i in sets(p)[:-1]:
            ax.axvline(x[i], color='0.75', lw=0.7, ls=':')
        for g1, g2, _ in sets(p):
            placar.append(f'{g1}-{g2}' if venceu1 else f'{g2}-{g1}')
        ax.axhline(0.5, color='0.85', lw=0.7)

        torneio = mid.split('-')[2].replace('_', ' ')
        ax.set_title(f'{torneio} {mid[:4]}\n{campeao} {" ".join(placar)} {vice}', fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 20))
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
        fmt = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)

        i = int(np.argmin(d.p_esc if venceu1 else 1 - d.p_esc))
        print(f'{mid}: {len(d)} pts, sets {placar}, mínimo do campeão {(d.p_esc if venceu1 else 1 - d.p_esc)[i]:.4f} '
              f'no ponto {d.Pt[i]} ({x[i]:.0f}%), Elo do campeão {(d.p_elo if venceu1 else 1 - d.p_elo)[0]:.3f}')

    for ax in axs[1]:
        ax.set_xlabel('Parte da partida já disputada (%)', fontsize=8)
    for ax in axs[:, 0]:
        ax.set_ylabel('Probabilidade de vitória\ndo campeão', fontsize=8)
    axs[0, 0].legend(fontsize=7, frameon=False, loc='lower right')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURAS / f'pos_partidas.{ext}', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
