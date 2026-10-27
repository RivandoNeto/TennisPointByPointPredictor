"""Etapa 4 - teste da H1, aberto uma única vez.

Entrada : saidas/modelo_escolhido.json (congelado por 08_boosting.py) e as bases da etapa 3
Saída   : saidas/relatorio_teste.md, saidas/figuras/teste_*.pdf/png, saidas/predicoes_teste.parquet

H1 (fixada antes do teste, cap. 3 da monografia): o modelo escolhido na validação
reduz o Brier em pelo menos 5% sobre o Markov só-placar, na partida inteira, com
peso igual por partida. Secundários: Markov recalibrado, escolhido só com o
placar, LR, curvas por décimo e o ponto em que o escolhido supera o Elo.

Os modelos são retreinados no treino (até 2023) exatamente como na validação;
nada é ajustado no teste. O script se recusa a rodar de novo se o relatório já
existir. `--ensaio` roda o mesmo código na validação, para conferir o script sem
abrir o teste. `--figuras` só redesenha as figuras a partir das previsões salvas.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('boosting', RAIZ / 'src' / '08_boosting.py')
gb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gb)
lg = gb.lg

LIMIAR = 0.05
NOME = {'gb': 'Gradient boosting', 'lr': 'Regressão logística', 'lr_inter': 'Regressão logística com interações'}


def nomes_de(esc):
    nomes = {'p_trivial': 'Sempre 50%', 'p_elo': 'Elo constante', 'p_markov': 'Markov (só placar)',
             'p_rec': 'Markov recalibrado', 'p_placar': 'Escolhido só com o placar'}
    if esc['modelo'] != 'lr':
        nomes['p_lr'] = NOME['lr']
    nomes['p_esc'] = NOME[esc['modelo']]
    return nomes


def figuras(prefixo):
    """Redesenha as figuras por décimo das previsões salvas: não retreina nem reabre o teste."""
    te = pd.read_parquet(gb.SAIDAS / f'predicoes_{prefixo}.parquet')
    nomes = nomes_de(json.load(open(gb.SAIDAS / 'modelo_escolhido.json')))
    gb.figuras_decil(gb.compara(te, nomes, 'p_esc', np.random.default_rng(0))[1], nomes, 'p_esc', prefixo)


def main(ensaio):
    parte, prefixo = ('validacao', 'ensaio') if ensaio else ('teste', 'teste')
    saida = gb.SAIDAS / f'relatorio_{prefixo}.md'
    if saida.exists() and not ensaio:
        sys.exit(f'{saida.name} já existe: o teste só é aberto uma vez.')
    esc = json.load(open(gb.SAIDAS / 'modelo_escolhido.json'))

    f, p_saque = lg.carrega()
    assert p_saque == esc['p_saque']
    tr, te = f[f.split == 'treino'], f[f.split == parte].copy()
    y_tr = tr.alvo.to_numpy()
    te['p_esc'] = gb.aplica(esc['calibracao'], gb.constroi(esc).fit(tr, y_tr).predict(te))
    placar = [c for c in lg.VARIAVEIS if c not in gb.DO_JOGO]
    te['p_placar'] = gb.constroi(esc, placar).fit(tr, y_tr).predict(te)
    te['p_rec'] = lg.Modelo5050(['logit_markov']).fit(tr, y_tr).predict(te)
    te['p_trivial'] = 0.5
    if esc['modelo'] != 'lr':
        te['p_lr'] = lg.Modelo5050(lg.VARIAVEIS).fit(tr, y_tr).predict(te)
    nomes = nomes_de(esc)

    comp = gb.compara(te, nomes, 'p_esc', np.random.default_rng(0))
    r, lo, hi = comp[2][nomes['p_markov']]
    gb.figuras_decil(comp[1], nomes, 'p_esc', prefixo)
    *_, ece = gb.calibracao_curva(te.p_esc.to_numpy(), te.alvo.to_numpy(), lg.pesos(te))
    p1 = te[te.Pt == te.groupby('match_id').Pt.transform('min')].p_esc
    te[['match_id', 'Pt', 'decil', 'alvo', *nomes]].to_parquet(gb.SAIDAS / f'predicoes_{prefixo}.parquet', index=False)

    with open(saida, 'w') as arq:
        w = arq.write
        w('# Teste da H1\n\n' if not ensaio else '# Ensaio do script do teste (na validação)\n\n')
        w(f"Modelo congelado: `{json.dumps(esc, ensure_ascii=False)}`\n\n")
        w(f'- {parte}: {te.match_id.nunique():,} partidas, {len(te):,} pontos\n')
        w(f'- primeiro ponto, escolhido: média {p1.mean():.4f}, faixa [{p1.min():.4f}, {p1.max():.4f}]\n')
        w(f'- ECE do escolhido (10 faixas, peso por partida): {ece:.4f}\n\n')
        w(f'**H1**: redução do Brier do escolhido sobre o Markov só-placar = **{100 * r:.1f}%** '
          f'(IC95% {100 * lo:.1f}% a {100 * hi:.1f}%). Critério: pelo menos {100 * LIMIAR:.0f}%. '
          f"H1 **{'aceita' if r >= LIMIAR else 'rejeitada'}**.\n\n")
        # comparador perguntado ao orientador em 16/10, sem resposta antes do teste; não substitui a H1
        r2, lo2, hi2 = comp[2][nomes['p_placar']]
        w(f'Comparador alternativo (não é a H1): redução sobre o escolhido só com o placar = '
          f'**{100 * r2:.1f}%** (IC95% {100 * lo2:.1f}% a {100 * hi2:.1f}%). '
          f"Critério de {100 * LIMIAR:.0f}% {'atingido' if r2 >= LIMIAR else 'não atingido'}; "
          f"IC {'acima' if lo2 > 0 else 'não acima'} de zero.\n\n")
        gb.escreve_comparacao(w, nomes, 'p_esc', comp)
        w(f'\nFiguras: `figuras/{prefixo}_brier_por_decil.pdf`, `figuras/{prefixo}_acc_por_decil.pdf`.\n')
    print(open(saida).read())


if __name__ == '__main__':
    if '--figuras' in sys.argv:
        figuras('ensaio' if '--ensaio' in sys.argv else 'teste')
    else:
        main('--ensaio' in sys.argv)
