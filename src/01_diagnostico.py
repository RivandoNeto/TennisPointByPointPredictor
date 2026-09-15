"""Diagnóstico de integridade da base bruta (Match Charting Project, circuito masculino 2020s).

Não corrige nada: só mede. O que sai daqui vira a seção de qualidade de dados
da monografia e define as regras de exclusão da etapa 1.
"""
import pandas as pd
from pathlib import Path

DADOS = Path(__file__).resolve().parent.parent / 'dados'
SUPERFICIES = {'Hard', 'Clay', 'Grass', 'Carpet'}


def linha(t):
    print(f'\n{"="*60}\n{t}\n{"="*60}')


pts = pd.read_csv(DADOS / 'charting-m-points-2020s.csv', dtype=str, keep_default_na=False)
mat = pd.read_csv(DADOS / 'charting-m-matches.csv', dtype=str, keep_default_na=False)

linha('VOLUME')
print(f'pontos           {len(pts):>8,}')
print(f'partidas (pontos){pts.match_id.nunique():>8,}')
print(f'partidas (meta)  {len(mat):>8,}')

linha('CHAVEAMENTO pontos <-> metadados')
ids_p, ids_m = set(pts.match_id), set(mat.match_id)
print(f'pontos sem metadados : {len(ids_p - ids_m):>6,} partidas')
print(f'meta sem pontos      : {len(ids_m - ids_p):>6,} partidas (outras décadas/feminino)')
print(f'match_id duplicado no meta: {mat.match_id.duplicated().sum()}')

linha('DUPLICATAS DE PONTO')
d = pts.duplicated(subset=['match_id', 'Pt']).sum()
print(f'(match_id, Pt) repetido: {d:,}')

linha('CAMPOS CATEGÓRICOS - detecção de colunas deslocadas')
m = mat[mat.match_id.isin(ids_p)]
print(f'partidas do recorte: {len(m):,}\n')
sup = m.Surface.value_counts()
print('Surface (top 12):')
print(sup.head(12).to_string())
ruim = m[~m.Surface.isin(SUPERFICIES)]
print(f'\n-> Surface fora do vocabulário: {len(ruim):,} partidas ({100*len(ruim)/len(m):.2f}%)')
print('exemplos:', list(ruim.Surface.unique()[:8]))

print('\nBest of:')
print(m['Best of'].value_counts().head(8).to_string())

linha('COLUNAS-CHAVE DOS PONTOS')
for c in ['Svr', 'PtWinner']:
    vc = pts[c].value_counts()
    ok = vc.reindex(['1', '2']).fillna(0).astype(int).sum()
    print(f'{c}: validos(1/2)={ok:,}  invalidos={len(pts)-ok:,}  valores={list(vc.index[:6])}')

vazio = ((pts['1st'] == '') & (pts['2nd'] == '')).sum()
print(f'\nsequência de golpes vazia (1st e 2nd): {vazio:,} pontos ({100*vazio/len(pts):.2f}%)')

linha('PLACAR (Pts)')
vc = pts.Pts.value_counts()
print(f'valores distintos: {len(vc)}')
print(vc.head(15).to_string())
print('\ncauda (possível lixo):', list(vc.index[-10:]))

linha('DATA')
dt = pd.to_datetime(m.Date, format='%Y%m%d', errors='coerce')
print(f'datas inválidas: {dt.isna().sum()}')
print(f'intervalo: {dt.min().date()} .. {dt.max().date()}')
print('\npor ano:')
print(dt.dt.year.value_counts().sort_index().to_string())
