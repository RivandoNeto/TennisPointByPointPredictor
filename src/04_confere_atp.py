"""Confere o vencedor rotulado na etapa 2 contra os resultados oficiais da ATP.

Fonte: `tennis_atp` de Jeff Sackmann. O repositório original saiu do ar
(404 em set/2026); os CSVs vêm do espelho
https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive (snapshot de
25/06/2026), copiado inteiro em dados/tennis-sackmann-archive/ (proveniência e
hashes no PROVENIENCIA.md de lá). Só simples: atp_matches_AAAA e qual_chall.

Casamento: par de jogadores (nome sem acento nem pontuação) + torneio iniciado
até 21 dias antes da data do MCP, preferindo o que começou antes dela (quali de
Slam aparece até 3 dias antes da data do torneio). Um par com mais de um
candidato na janela (ex.: fase de grupos e final do ATP Finals) é ambíguo.
"""
import glob
import re
import unicodedata
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SAIDAS = RAIZ / 'saidas'


def norm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z]', '', s)


def main():
    pasta = RAIZ / 'dados/tennis-sackmann-archive/atp'
    arquivos = glob.glob(str(pasta / 'atp_matches_[12][0-9][0-9][0-9].csv')) \
        + glob.glob(str(pasta / 'atp_matches_qual_chall_*.csv'))
    atp = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(arquivos)])
    atp['data'] = pd.to_datetime(atp.tourney_date.astype(str), format='%Y%m%d')
    atp['w'] = atp.winner_name.map(norm)
    atp['par'] = [tuple(sorted(x)) for x in zip(atp.w, atp.loser_name.map(norm))]

    mcp = pd.read_parquet(SAIDAS / 'partidas.parquet')
    rot = pd.read_parquet(SAIDAS / 'features.parquet', columns=['match_id', 'alvo']).groupby('match_id').first()
    mcp = mcp.join(rot, on='match_id', how='inner')
    mcp['p1'] = mcp['Player 1'].map(norm)
    mcp['par'] = [tuple(sorted(x)) for x in zip(mcp.p1, mcp['Player 2'].map(norm))]

    m = mcp.merge(atp[['par', 'data', 'w']], on='par')
    m['gap'] = (m.Date - m.data).dt.days
    m = m[m.gap.between(-3, 21)]
    m['n_cand'] = m.groupby('match_id').gap.transform('size')
    m = m.assign(k=m.gap.where(m.gap >= 0, 100 - m.gap)).sort_values('k').drop_duplicates('match_id')
    m['concorda'] = (m.w == m.p1).astype(int) == m.alvo

    u = m[m.n_cand == 1]
    print(f'partidas rotuladas: {len(mcp)}')
    print(f'casadas com a ATP: {len(m)} ({len(m) / len(mcp):.1%})')
    print(f'sem ambiguidade: {len(u)}  concordância do vencedor: {u.concorda.mean():.2%}')
    print(f'ambíguas: {len(m) - len(u)}  concordância: {m[m.n_cand > 1].concorda.mean():.2%}')
    print('não casadas por torneio:')
    print(mcp[~mcp.match_id.isin(m.match_id)].Tournament.value_counts().head(8).to_string())


if __name__ == '__main__':
    main()
