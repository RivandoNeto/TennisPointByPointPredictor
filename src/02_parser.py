"""Etapa 1 - parser em escala da notacao do Match Charting Project + validacao de integridade.

Entrada : dados/charting-m-points-2020s.csv, dados/charting-m-matches.csv
Saida   : saidas/pontos.parquet, saidas/partidas.parquet,
          saidas/exclusoes.csv, saidas/relatorio_qualidade_etapa1.md

O parser converte cada string de notacao em variaveis primitivas (tamanho do rali,
desfecho, tipo e local do erro, saque). Features com janela movel sao da etapa 2:
aqui nada agrega informacao entre pontos, para nao criar vazamento antes da hora.
"""
import hashlib
import re
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DADOS, SAIDAS = RAIZ / 'dados', RAIZ / 'saidas'

# --- vocabulario da notacao (levantado empiricamente sobre a base, nao de memoria) ---
GOLPES = set('fbrsvzopuylmhijktq')   # codigos de golpe
DIRECAO_SAQUE = set('456')           # 4 wide, 5 body, 6 T ('0' ou ausente = nao anotada)
FALTA_SAQUE = set('nwdxge')          # rede, wide, longo, wide+longo, pe, indefinida
TERMINADOR = {'*': 'winner', '@': 'erro_nao_forcado', '#': 'erro_forcado'}
LOCAL_ERRO = set('nwdxg')
ESPECIAIS = {'S': 'ponto_ao_sacador', 'R': 'ponto_ao_recebedor', 'Q': 'penalidade',
             'P': 'interferencia', 'V': 'violacao_tempo'}
SUPERFICIES = {'Hard', 'Clay', 'Grass', 'Carpet'}
RANK_GAME = {'0': 0, '15': 1, '30': 2, '40': 3, 'AD': 4}


# ------------------------------------------------------------------ parser
def parse_saque(seq):
    """Traduz uma string de notacao de um saque. Retorna dict de primitivas."""
    r = {'lets': 0, 'especial': None, 'saque_direcao': None, 'falta_saque': False,
         'falta_local': None, 'rally_len': 0, 'desfecho': None, 'erro_local': None}
    if not seq:
        return r

    r['lets'] = len(seq) - len(seq.lstrip('c'))
    seq = seq.lstrip('c')
    if not seq:
        return r

    if seq[0] in ESPECIAIS:
        r['especial'] = ESPECIAIS[seq[0]]
        return r

    if seq[0] in DIRECAO_SAQUE or seq[0] == '0':
        r['saque_direcao'] = seq[0] if seq[0] != '0' else None
        resto = seq[1:]
    else:
        resto = seq  # direcao omitida

    if resto and resto[0] in FALTA_SAQUE:
        r['falta_saque'] = True
        r['falta_local'] = resto[0] if resto[0] in LOCAL_ERRO else None
        return r

    r['rally_len'] = 1 + sum(1 for ch in resto if ch in GOLPES)  # saque conta como golpe 1
    for ch in reversed(resto):
        if ch in TERMINADOR:
            r['desfecho'] = TERMINADOR[ch]
            break
    m = re.search(r'([nwdxg])[*@#]*$', resto)
    if m and r['desfecho'] in ('erro_nao_forcado', 'erro_forcado'):
        r['erro_local'] = m.group(1)
    return r


def concordancia_copias(sub):
    """Compara as duas anotacoes de uma partida anotada em duplicata.

    Amostra de ruido entre anotadores: mede em que nivel as duas copias
    divergem. Devolve concordancia por campo, concordancia do tamanho do
    rali e quantos codigos de profundidade cada copia usa -- copias feitas
    em niveis de detalhe diferentes divergem na string bruta sem discordar
    do que aconteceu no ponto.
    """
    sub = sub.copy()
    sub['copia'] = sub.groupby('Pt').cumcount()
    a = sub[sub.copia == 0].set_index('Pt').sort_index()
    b = sub[sub.copia == 1].set_index('Pt').sort_index()
    comuns = a.index.intersection(b.index)
    a, b = a.loc[comuns], b.loc[comuns]
    campos = [c for c in sub.columns if c not in ('match_id', 'Pt', 'copia')]

    rally = lambda d: [parse_ponto(x, y)['rally_len'] for x, y in zip(d['1st'], d['2nd'])]
    prof = lambda d: sum(bool(re.search(r'[fbrsl][123][789]', str(x) + str(y)))
                         for x, y in zip(d['1st'], d['2nd']))
    return {
        'n_pontos': len(comuns),
        'por_campo': {c: float((a[c] == b[c]).mean()) for c in campos},
        'identicos': int(pd.concat([a[c] == b[c] for c in campos], axis=1).all(axis=1).sum()),
        'rally_len': float((pd.Series(rally(a)) == pd.Series(rally(b))).mean()),
        'profundidade': (prof(a), prof(b)),
    }


def parse_ponto(primeiro, segundo):
    """Combina 1o e 2o saque em um unico registro de ponto."""
    p1, p2 = parse_saque(primeiro), parse_saque(segundo)
    jogado = p2 if segundo else p1          # o ponto de fato disputado
    r = dict(jogado)
    r['segundo_saque'] = bool(segundo)
    r['lets'] = p1['lets'] + p2['lets']
    r['dupla_falta'] = bool(segundo) and p2['falta_saque']
    r['ace'] = (not r['falta_saque'] and r['rally_len'] == 1
                and r['desfecho'] == 'winner' and r['especial'] is None)
    r['saque_nao_devolvido'] = (not r['falta_saque'] and r['rally_len'] == 1
                                and r['desfecho'] is not None and r['especial'] is None)
    # falta no 1o saque sem 2o saque anotado = registro incompleto
    r['anomalia_saque'] = p1['falta_saque'] and not segundo
    return r


# --------------------------------------------------- validacao de placar
def _tiebreak(pts_do_game):
    """Um game e tiebreak se algum token de placar for numero fora da escala 0/15/30/40."""
    for p in pts_do_game:
        for t in p.split('-'):
            if t.isdigit() and t not in ('0', '15', '30', '40'):
                return True
    return False


def _int(v):
    """Placar como inteiro; None se o campo vier vazio ou nao numerico."""
    return int(v) if v.isdigit() else None


def _rank(tok, tb):
    if tb:
        return int(tok) if tok.isdigit() else None
    return RANK_GAME.get(tok)


def _vencedor_pelo_placar(anterior, atual, tb):
    """Deduz quem venceu o ponto pela variacao do placar dentro do mesmo game."""
    pa, pb = anterior
    ca, cb = atual
    if not tb:  # volta de vantagem para iguais
        if (pa, pb) == ('40', 'AD') and (ca, cb) == ('40', '40'):
            return '1'
        if (pa, pb) == ('AD', '40') and (ca, cb) == ('40', '40'):
            return '2'
    ra, rb, rc, rd = (_rank(pa, tb), _rank(pb, tb), _rank(ca, tb), _rank(cb, tb))
    if None in (ra, rb, rc, rd):
        return None
    if rc > ra and rd == rb:
        return '1'
    if rd > rb and rc == ra:
        return '2'
    return None  # 40-40 -> 40-40 e outros casos ambiguos: nao verificavel


def _subiu(a, b, c, d):
    """Qual dos dois jogadores teve o contador aumentado entre dois placares."""
    a, b, c, d = _int(a), _int(b), _int(c), _int(d)
    if None in (a, b, c, d):
        return None
    return '1' if c > a else '2' if d > b else None


def pts_por_jogador(pts, svr):
    """Pts vem anotado como sacador-recebedor. Devolve na ordem jogador 1 - jogador 2.

    Verificado empiricamente: sob esta hipotese a divergencia placar x PtWinner cai
    de 41,8% para 0,02%.
    """
    a, b = pts.split('-')
    return (a, b) if svr == '1' else (b, a)


def valida_partida(g):
    """Confere PtWinner contra a variacao do placar. Retorna (verificaveis, divergencias)."""
    tb_por_game = {gm: _tiebreak(sub) for gm, sub in g.groupby('Gm#')['Pts']}
    linhas = list(zip(g['Set1'], g['Set2'], g['Gm1'], g['Gm2'], g['Pts'],
                      g['Gm#'], g['Svr'], g['PtWinner']))
    verif = div = 0
    for (s1, s2, g1, g2, pts, gm, svr, w), (n1, n2, h1, h2, npts, ngm, nsvr, _) in zip(linhas, linhas[1:]):
        if (s1, s2) != (n1, n2):
            esperado = _subiu(s1, s2, n1, n2)
        elif (g1, g2) != (h1, h2):
            esperado = _subiu(g1, g2, h1, h2)
        elif gm == ngm:
            esperado = _vencedor_pelo_placar(pts_por_jogador(pts, svr),
                                             pts_por_jogador(npts, nsvr),
                                             tb_por_game.get(gm, False))
        else:
            esperado = None
        if esperado is not None:
            verif += 1
            div += (esperado != w)
    return verif, div


# ------------------------------------------------------------------ pipeline
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for bloco in iter(lambda: f.read(1 << 20), b''):
            h.update(bloco)
    return h.hexdigest()


def main():
    SAIDAS.mkdir(exist_ok=True)
    log, exclusoes = [], []

    f_pts, f_mat = DADOS / 'charting-m-points-2020s.csv', DADOS / 'charting-m-matches.csv'
    hashes = {f.name: sha256(f) for f in (f_pts, f_mat)}

    pts = pd.read_csv(f_pts, dtype=str, keep_default_na=False)
    n0_pts, n0_par = len(pts), pts.match_id.nunique()

    # --- metadados: descarta linhas malformadas, depois deduplica por match_id ---
    cab = open(f_mat).readline().rstrip('\n').split(',')
    brutas = [l.rstrip('\n') for l in open(f_mat).readlines()[1:]]
    ok = [l for l in brutas if len(next(iter([l.split(',')]))) == len(cab)]
    malformadas = len(brutas) - len(ok)
    mat = pd.DataFrame([l.split(',') for l in ok], columns=cab)
    dups_meta = mat.match_id.duplicated().sum()
    mat = mat.drop_duplicates(subset='match_id', keep='first')

    ids_pts = set(pts.match_id)
    perdidas = sorted(ids_pts - set(mat.match_id))
    for mid in perdidas:
        exclusoes.append((mid, 'metadados malformados no CSV de origem'))
    log.append(('linhas de metadados malformadas (nº de campos != cabeçalho)', malformadas))
    log.append(('match_id duplicado nos metadados', dups_meta))

    # --- pontos: dupla anotacao da mesma partida ---
    dup_mask = pts.duplicated(subset=['match_id', 'Pt'], keep=False)
    partidas_dup = sorted(pts.loc[dup_mask, 'match_id'].unique())
    n_dup_linhas = int(dup_mask.sum())
    concord = {mid: concordancia_copias(pts[pts.match_id == mid]) for mid in partidas_dup}
    pts = pts.drop_duplicates(subset=['match_id', 'Pt'], keep='first')
    log.append(('pontos em dupla anotação (mantida a 1ª cópia)', n_dup_linhas // 2))
    log.append(('partidas com dupla anotação', len(partidas_dup)))

    # --- exclusao das partidas sem metadados integros ---
    pts = pts[~pts.match_id.isin(perdidas)]

    # --- parsing da notacao ---
    campos = [parse_ponto(a, b) for a, b in zip(pts['1st'], pts['2nd'])]
    pts = pd.concat([pts.reset_index(drop=True), pd.DataFrame(campos)], axis=1)
    pts['Pt'] = pts['Pt'].astype(int)
    pts = pts.sort_values(['match_id', 'Pt'], kind='stable').reset_index(drop=True)
    pts['dupla_anotacao'] = pts.match_id.isin(partidas_dup)

    # placar de pontos normalizado para a otica de cada jogador
    par = [pts_por_jogador(p, s_) for p, s_ in zip(pts['Pts'], pts['Svr'])]
    pts['pts_j1'], pts['pts_j2'] = zip(*par)
    pts['sacador_venceu'] = pts['Svr'] == pts['PtWinner']

    # --- validacao de integridade ---
    seq_quebrada, verif_tot, div_tot, por_partida = [], 0, 0, []
    for mid, g in pts.groupby('match_id', sort=False):
        if set(g['Pt']) != set(range(1, len(g) + 1)):
            seq_quebrada.append(mid)
        v, d = valida_partida(g)
        verif_tot += v
        div_tot += d
        por_partida.append((mid, len(g), v, d, d / v if v else 0.0))

    val = pd.DataFrame(por_partida, columns=['match_id', 'pontos', 'verificaveis',
                                             'divergencias', 'taxa_divergencia'])
    log.append(('partidas com Pt faltando na sequência', len(seq_quebrada)))
    log.append(('transições de placar verificáveis', verif_tot))
    log.append(('divergências placar x PtWinner', div_tot))
    log.append(('anomalia de saque (falta no 1º sem 2º anotado)', int(pts.anomalia_saque.sum())))

    # regra de exclusao: partida cuja anotacao de placar nao fecha
    LIMITE = 0.02
    ruins = val[(val.taxa_divergencia > LIMITE) | val.match_id.isin(seq_quebrada)]
    for mid in ruins.match_id:
        exclusoes.append((mid, f'anotação inconsistente (divergência > {LIMITE:.0%} ou Pt não contíguo)'))
    pts = pts[~pts.match_id.isin(set(ruins.match_id))]
    mat = mat[mat.match_id.isin(set(pts.match_id))]

    # --- metadados: superficie e formato ---
    mat['superficie_valida'] = mat.Surface.isin(SUPERFICIES)
    mat['Date'] = pd.to_datetime(mat.Date, format='%Y%m%d', errors='coerce')

    pts.to_parquet(SAIDAS / 'pontos.parquet', index=False)
    mat.to_parquet(SAIDAS / 'partidas.parquet', index=False)
    val.to_csv(SAIDAS / 'validacao_por_partida.csv', index=False)
    pd.DataFrame(exclusoes, columns=['match_id', 'motivo']).to_csv(SAIDAS / 'exclusoes.csv', index=False)

    # --- relatorio ---
    with open(SAIDAS / 'relatorio_qualidade_etapa1.md', 'w') as f:
        w = f.write
        w('# Etapa 1 - qualidade e integridade da base\n\n')
        w('Base: Match Charting Project, circuito masculino, recorte 2020s.\n\n')
        w('## Arquivos de origem (SHA-256)\n\n')
        for k, v in hashes.items():
            w(f'- `{k}`: `{v}`\n')
        w('\n## Achados\n\n| ocorrência | qtd |\n|---|---:|\n')
        for k, v in log:
            w(f'| {k} | {v:,} |\n')
        w('\n## Volume\n\n| | partidas | pontos |\n|---|---:|---:|\n')
        w(f'| bruto | {n0_par:,} | {n0_pts:,} |\n')
        w(f'| após limpeza | {pts.match_id.nunique():,} | {len(pts):,} |\n')
        w(f'| descartado | {n0_par - pts.match_id.nunique():,} | {n0_pts - len(pts):,} |\n')
        w('\n## Distribuições após o parsing (sanidade)\n\n')
        w(f'- aces: {100*pts.ace.mean():.2f}% dos pontos\n')
        w(f'- duplas faltas: {100*pts.dupla_falta.mean():.2f}%\n')
        w(f'- 1º saque dentro: {100*(1-pts.segundo_saque.mean()):.2f}%\n')
        w(f'- saque não devolvido: {100*pts.saque_nao_devolvido.mean():.2f}%\n')
        w(f'- rali médio (pontos com rali): {pts.loc[pts.rally_len>0,"rally_len"].mean():.2f} golpes\n')
        w(f'- ponto vencido pelo sacador: {100*(pts.Svr==pts.PtWinner).mean():.2f}%\n\n')
        w('desfecho do ponto:\n\n')
        for k, v in pts.desfecho.value_counts(dropna=False, normalize=True).items():
            w(f'- {k}: {100*v:.2f}%\n')

        w('\n## Metadados do recorte\n\n')
        w(f'- período: {mat.Date.min().date()} a {mat.Date.max().date()}\n')
        w(f'- jogadores distintos: {len(set(mat["Player 1"]) | set(mat["Player 2"])):,}\n')
        w(f'- anotadores distintos: {mat["Charted by"].nunique():,}\n\n')
        w('superfície:\n\n')
        for k, v in mat.Surface.value_counts(normalize=True).items():
            w(f'- {k or "(ausente)"}: {100*v:.1f}%\n')
        w('\nmelhor de:\n\n')
        for k, v in mat['Best of'].value_counts(normalize=True).items():
            w(f'- {k or "(ausente)"} sets: {100*v:.1f}%\n')
        top = mat['Charted by'].value_counts()
        w(f'\nviés de seleção — os 5 maiores anotadores respondem por '
          f'{100*top.head(5).sum()/len(mat):.1f}% das partidas:\n\n')
        for k, v in top.head(5).items():
            w(f'- {k or "(ausente)"}: {v:,}\n')
        jog = pd.concat([mat['Player 1'], mat['Player 2']]).value_counts()
        w(f'\nos 5 jogadores mais anotados respondem por '
          f'{100*jog.head(5).sum()/(2*len(mat)):.1f}% das participações:\n\n')
        for k, v in jog.head(5).items():
            w(f'- {k}: {v:,} partidas\n')

        w('\n## Ressalva metodológica\n\n')
        w('A ausência de divergências entre o placar e o `PtWinner` **não** demonstra que a '
          'anotação do vencedor de cada ponto esteja correta. No software do Match Charting '
          'Project o placar é derivado automaticamente da sequência de vencedores, de modo que '
          'os dois campos não são observações independentes. O teste comprova integridade '
          'estrutural — ausência de truncamento, deslocamento de colunas e concatenação '
          'indevida —, não acurácia da anotação.\n\n')
        w('Sobre o ruído da anotação manual, a base oferece uma amostra pequena e de leitura '
          'delicada. Duas partidas aparecem anotadas em duplicata, mas apenas uma delas traz '
          'duas versões de fato distintas; na outra as cópias são idênticas em todos os campos '
          'e de todos os pontos, isto é, um bloco repetido e não uma segunda anotação. Os '
          'metadados registram um único nome em `Charted by` para cada uma, de modo que não é '
          'possível afirmar pela base que se trate de anotadores diferentes.\n\n')
        for mid, c in concord.items():
            pc = c['por_campo']
            w(f'- `{mid}` — {c["n_pontos"]} pontos comparáveis; '
              f'idênticos em todos os campos: {c["identicos"]}. '
              f'Concordância: `PtWinner` {100*pc["PtWinner"]:.2f}%, '
              f'placar {100*min(pc[k] for k in ("Set1","Set2","Gm1","Gm2","Pts","Svr")):.2f}%, '
              f'tamanho do rali {100*c["rally_len"]:.1f}%, '
              f'notação do 1º saque {100*pc["1st"]:.1f}%, `Notes` {100*pc["Notes"]:.1f}%. '
              f'Códigos de profundidade por cópia: {c["profundidade"][0]} e {c["profundidade"][1]}.\n')
        w('\nA leitura correta desses números é que a divergência se concentra no nível de '
          'detalhe da anotação, não no que aconteceu em quadra: o vencedor do ponto e o placar '
          'praticamente não divergem, o tamanho do rali diverge pouco, e a queda na comparação '
          'da string bruta vem sobretudo de uma cópia registrar profundidade de bola e '
          'observações em texto livre enquanto a outra não registra. Contar apenas os pontos '
          'idênticos em todos os campos superestima o ruído. Com uma única partida útil e sem '
          'garantia de que os anotadores sejam distintos, a amostra é indício, não medida: a '
          'quantificação do ruído entre anotadores depende de um desenho de dupla anotação '
          'controlada, inexistente nesta base.\n')

    print(open(SAIDAS / 'relatorio_qualidade_etapa1.md').read())


if __name__ == '__main__':
    main()
