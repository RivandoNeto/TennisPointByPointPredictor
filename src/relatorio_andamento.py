# -*- coding: utf-8 -*-
"""Gera o Relatório de Andamento do TCC2 em PDF (A4, Helvetica), no formato do de TCC1.

Volumes, partição e frequências vêm de saidas/features.parquet. Os números da
etapa 1 vêm de saidas/relatorio_qualidade_etapa1.md e os da conferência com a
ATP de `python src/04_confere_atp.py` (snapshot de 05/10/2026).
"""
from pathlib import Path

import pandas as pd
from fpdf import FPDF

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = Path.home() / 'Desktop' / 'Relatorio_TCC2_Andamento.pdf'

CINZA = (90, 90, 90)
PRETO = (0, 0, 0)
AZUL = (30, 70, 140)


def br(x, casas=1):
    """Número no formato brasileiro: 3.255 / 98,2."""
    s = f'{x:,.{casas}f}'
    return s.replace(',', 'X').replace('.', ',').replace('X', '.')


class Relatorio(FPDF):
    def mc(self, h, txt, indent=0, align='J'):
        self.set_x(self.l_margin + indent)
        self.multi_cell(0, h, txt, new_x='LMARGIN', new_y='NEXT', align=align)

    def titulo_secao(self, txt):
        self.ln(3)
        self.set_font('Helvetica', 'B', 12)
        self.set_text_color(*PRETO)
        self.mc(6, txt)
        self.ln(1)

    def corpo(self, txt):
        self.set_font('Helvetica', '', 10.5)
        self.set_text_color(*PRETO)
        self.mc(5.2, txt)
        self.ln(1.6)

    def item(self, txt):
        self.set_font('Helvetica', '', 10.5)
        self.mc(5.2, txt, indent=4)
        self.ln(1)

    def tabela(self, cabecalho, linhas, larguras):
        self.set_font('Helvetica', 'B', 9.5)
        self.set_fill_color(238, 238, 238)
        for t, w in zip(cabecalho, larguras):
            self.cell(w, 6.5, t, border=0, align='C', fill=True)
        self.ln()
        self.set_font('Helvetica', '', 9.5)
        for i, linha in enumerate(linhas):
            self.set_fill_color(248, 248, 248)
            for j, (t, w) in enumerate(zip(linha, larguras)):
                self.cell(w, 6, t, border=0, align='L' if j == 0 else 'C', fill=bool(i % 2))
            self.ln()
        self.ln(3)

    def legenda(self, txt):
        self.set_font('Helvetica', 'I', 8.5)
        self.set_text_color(*CINZA)
        self.mc(4.5, txt)
        self.set_text_color(*PRETO)
        self.ln(2)


def grafico_momentum(pdf, faixas):
    """Barras: taxa de vitória do jogador 1 por faixa de momentum (treino)."""
    if pdf.get_y() > 200:
        pdf.add_page()
    x0, y0, larg, alt = pdf.l_margin + 14, pdf.get_y() + 4, 150, 46
    pdf.set_draw_color(150, 150, 150)
    pdf.set_line_width(0.3)
    pdf.line(x0, y0, x0, y0 + alt)
    pdf.line(x0, y0 + alt, x0 + larg, y0 + alt)

    y50 = y0 + alt / 2
    pdf.set_draw_color(190, 190, 190)
    pdf.set_line_width(0.2)
    for xi in range(int(x0), int(x0 + larg), 4):
        pdf.line(xi, y50, xi + 2, y50)

    passo = larg / len(faixas)
    pdf.set_fill_color(*AZUL)
    pdf.set_font('Helvetica', '', 7.5)
    for i, (rot, taxa) in enumerate(faixas):
        h = alt * taxa
        x = x0 + i * passo + passo * 0.2
        pdf.rect(x, y0 + alt - h, passo * 0.6, h, style='F')
        pdf.set_text_color(*PRETO)
        pdf.set_xy(x, y0 + alt - h - 4.5)
        pdf.cell(passo * 0.6, 4, f'{br(100 * taxa, 0)}%', align='C')
        pdf.set_text_color(*CINZA)
        pdf.set_xy(x0 + i * passo, y0 + alt + 1)
        pdf.cell(passo, 4, rot, align='C')

    for rot, yy in (('100%', y0), ('50%', y50), ('0%', y0 + alt)):
        pdf.set_xy(x0 - 13, yy - 2)
        pdf.cell(11, 4, rot, align='R')
    pdf.set_xy(x0, y0 + alt + 5)
    pdf.cell(larg, 4, 'parcela dos últimos 20 pontos vencida pelo jogador 1', align='C')
    pdf.set_xy(pdf.l_margin, y0 + alt + 11)


def dados():
    f = pd.read_parquet(RAIZ / 'saidas' / 'features.parquet',
                        columns=['match_id', 'Date', 'alvo', 'split', 'f_dif_sets', 'f_mom_pts_j1'])
    par = f.groupby('match_id').agg(Date=('Date', 'first'), alvo=('alvo', 'first'), split=('split', 'first'))

    ordem = ['treino', 'validacao', 'teste']
    nomes = {'treino': 'Treino', 'validacao': 'Validação', 'teste': 'Teste'}
    particao = []
    for s in ordem:
        p, pts = par[par.split == s], f[f.split == s]
        particao.append((nomes[s], f'{p.Date.min():%m/%Y} a {p.Date.max():%m/%Y}',
                         br(len(p), 0), br(len(pts), 0), f'{br(100 * p.alvo.mean())}%'))

    tr = f[f.split == 'treino']
    sets = [(f'{int(d):+d}'.replace('+0', '0'), br((tr.f_dif_sets == d).sum(), 0),
             f'{br(100 * tr.alvo[tr.f_dif_sets == d].mean())}%') for d in (-2, -1, 0, 1, 2)]

    cortes = [0, .3, .4, .5, .6, .7, 1]
    rot = ['até 0,3', '0,3-0,4', '0,4-0,5', '0,5-0,6', '0,6-0,7', 'acima 0,7']
    faixa = pd.cut(tr.f_mom_pts_j1, cortes, include_lowest=True)
    mom = tr.groupby(faixa, observed=True).alvo.mean().tolist()

    return dict(n_par=len(par), taxa=par.alvo.mean(), particao=particao, sets=sets,
                momentum=list(zip(rot, mom)))


def main():
    d = dados()
    pdf = Relatorio(format='A4')
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_margins(20, 18, 20)
    pdf.add_page()

    # ---------- cabeçalho ----------
    pdf.set_font('Helvetica', 'B', 16)
    pdf.mc(8, 'Relatório de Andamento - TCC2')
    pdf.set_font('Helvetica', '', 11.5)
    pdf.set_text_color(*CINZA)
    pdf.mc(5.6, 'Predição de resultados em tênis com modelagem ponto a ponto')
    pdf.ln(1)
    pdf.set_font('Helvetica', '', 10)
    pdf.mc(5, 'Aluno: Rivando Bezerra Cavalcanti Neto\n'
              'Orientador: Prof. Dr. Leonardo Vidal Batista\n'
              'Engenharia de Computação - UFPB | 5 de outubro de 2026')
    pdf.set_text_color(*PRETO)
    pdf.ln(4)

    # ---------- 1 ----------
    pdf.titulo_secao('1. Contexto')
    pdf.corpo(
        'Este relatório resume o que foi feito no TCC2 até agora. As duas primeiras etapas do '
        'cronograma já estão concluídas: a montagem e validação da base e a criação das '
        'variáveis, com a divisão dos dados em treino, validação e teste.')
    pdf.corpo(
        'Desde o último e-mail, aconteceram duas coisas que vale contar. O repositório tennis_atp, '
        'que eu ia usar para calcular o Elo, saiu do ar, mas encontrei uma cópia completa dele. E, '
        'conferindo essa cópia com as nossas partidas, achei um erro na rotulagem de algumas '
        'partidas que terminaram antes do fim. Já está corrigido, mas alguns números mudaram um '
        'pouco em relação ao que eu tinha mandado. No final, trago a proposta para a etapa 3, já '
        'seguindo a sugestão do orientador de começar em 50% e acompanhar como a previsão evolui '
        'durante a partida.')

    # ---------- 2 ----------
    pdf.titulo_secao('2. Situação do cronograma')
    pdf.tabela(['Etapa', 'Período previsto', 'Situação'], [
        ('1. Parser e validação da base', '03/09 a 20/09', 'concluída em 07/09'),
        ('2. Variáveis e partição cronológica', '21/09 a 11/10', 'concluída em 15/09'),
        ('3. Baseline Elo e regressão logística', '12/10 a 01/11', 'a iniciar'),
        ('4. Gradient boosting, calibração, H1', '02/11 a 15/11', '-'),
        ('5. Redação da monografia e defesa', '16/11 a 30/11', 'defesa até 16/12'),
    ], [72, 44, 54])

    # ---------- 3 ----------
    pdf.titulo_secao('3. Etapa 1 - montagem e validação da base')
    pdf.corpo(
        'No TCC1, o parser da notação do Match Charting Project tinha sido testado em uma única '
        'partida. Nesta etapa, ele passou a rodar sobre todo o recorte: circuito masculino, de '
        'janeiro de 2020 a maio de 2026. Antes de limpar qualquer coisa, fiz um diagnóstico só '
        'para medir os problemas, e a base se mostrou bem mais limpa do que eu esperava. Só uma '
        'partida precisou sair, porque a linha dela no arquivo de metadados tinha campos a menos. '
        'Era isso que causava as colunas deslocadas que tinham aparecido no TCC1.')
    pdf.tabela(['', 'Partidas', 'Pontos'], [
        ('Bruto', '3.337', '547.478'),
        ('Após a limpeza', '3.336', '547.009'),
    ], [70, 50, 50])
    pdf.corpo(
        'O achado mais importante foi no placar. Validando a base, deu para perceber que o placar '
        'não fechava em praticamente metade dos pontos. Vendo mais a fundo, vi que ele é anotado '
        'na ótica de quem saca, e não do jogador 1. Corrigindo isso, a divergência melhorou muito: '
        'foi de 41,82% para 0,02%. É o tipo de erro que não trava nada, o código roda normalmente, '
        'mas estragaria metade das variáveis sem ninguém perceber.')
    pdf.corpo(
        'Sobre o ruído da anotação manual, que foi uma das perguntas do orientador no TCC1, a base '
        'ajuda pouco. Só uma partida aparece anotada duas vezes de forma independente (Hurkacz x '
        'Kyrgios, Masters do Canadá 2022). Comparando as duas versões, o vencedor do ponto coincide '
        'em 99,5% dos casos e o placar em 100%. O que muda é o nível de detalhe: uma das cópias '
        'anota a profundidade da bola e a outra não. É um bom sinal para o que interessa ao '
        'trabalho, mas não dá para medir o ruído a partir de uma partida só.')
    pdf.corpo(
        'Também vale registrar que a seleção das partidas é bem concentrada: dos 66 voluntários '
        'que anotam, cinco fizeram 82,4% das partidas. Isso precisa entrar na hora de interpretar '
        'os resultados.')
    pdf.corpo(
        'Por fim, as estatísticas que o parser extrai batem com o que se conhece do circuito '
        'profissional:')
    pdf.tabela(['Medida', 'Valor na base'], [
        ('Aces (% dos pontos)', '8,35%'),
        ('Duplas faltas (% dos pontos)', '3,38%'),
        ('Primeiro saque dentro', '63,11%'),
        ('Pontos vencidos pelo sacador', '64,29%'),
        ('Rali médio', '4,89 golpes'),
    ], [100, 70])
    pdf.corpo(
        'Uma ressalva: o software do projeto calcula o placar a partir do vencedor de cada ponto. '
        'Então, essa concordância mostra que a base está íntegra, mas não garante que cada ponto '
        'foi anotado corretamente.')

    # ---------- 4 ----------
    pdf.titulo_secao('4. Etapa 2 - variáveis e divisão dos dados')
    pdf.corpo(
        'Cada ponto virou uma linha da tabela, sempre do ponto de vista do jogador 1. No Match '
        'Charting Project, o jogador 1 é sempre quem saca primeiro, o que é decidido no sorteio. '
        f'Por isso ele vence praticamente metade das partidas ({br(100 * d["taxa"])}%), e o rótulo '
        'não carrega vantagem de um jogador sobre o outro.')
    pdf.corpo(
        'Criei 33 variáveis (no e-mail eu tinha falado em 34, mas uma saiu por ser redundante). A '
        'maior parte, 19, descreve o placar: sets, games e pontos, quem está sacando, tiebreak, '
        'break point, set point e match point. As outras tentam capturar o que acontece no jogo: '
        'o momentum, pelos pontos vencidos nos últimos 20; a fadiga e o ritmo, pelo tamanho dos '
        'ralis e pelos erros na rede nos últimos 30; o desempenho no saque de cada jogador; e a '
        'pressão, pelo aproveitamento em pontos apertados.')
    pdf.corpo(
        'O cuidado principal foi não deixar o modelo ver o futuro. Toda média é calculada só com '
        'os pontos anteriores, e deixei testes automáticos verificando isso em partidas reais: se '
        'o resultado de um ponto muda, nenhuma variável daquele ponto ou dos anteriores pode '
        'mudar. Por causa disso, as variáveis que dependem de histórico ficam vazias no começo da '
        'partida. Como tratar esses vazios fica para a etapa 3.')
    pdf.corpo(
        'A divisão dos dados seguiu a ordem do tempo, e cada partida fica inteira em um só '
        'conjunto. O conjunto de teste ainda não foi usado.')
    pdf.tabela(['Conjunto', 'Período', 'Partidas', 'Pontos', 'Jogador 1 venceu'],
               d['particao'], [28, 42, 28, 32, 40])
    pdf.corpo(
        'Para ver se as variáveis carregam informação, olhei a taxa de vitória no treino de acordo '
        'com o estado da partida. A diferença de sets se comporta como esperado:')
    pdf.tabela(['Diferença de sets', 'Pontos', 'Jogador 1 venceu'], d['sets'], [60, 50, 60])
    pdf.corpo(
        'Com o momentum acontece algo parecido: quanto mais pontos recentes o jogador 1 venceu, '
        'maior a chance de ele ganhar a partida, pelo menos até a faixa de 0,6 a 0,7 (Figura 1). '
        'A última faixa quebra um pouco a tendência, provavelmente por ter menos pontos. Vou '
        'checar isso na etapa 3.')
    grafico_momentum(pdf, d['momentum'])
    pdf.legenda('Figura 1 - Taxa de vitória do jogador 1 por faixa de momentum, no conjunto de '
                'treino. A linha tracejada marca 50%.')

    # ---------- 5 ----------
    pdf.titulo_secao('5. A fonte do Elo e o erro na rotulagem')
    pdf.corpo(
        'O tennis_atp, do mesmo autor do Match Charting Project, reúne os resultados oficiais da '
        'ATP e seria a base para calcular o Elo. Quando fui baixar, o repositório tinha saído do ar '
        'no GitHub. Procurando, encontrei uma cópia completa no Hugging Face '
        '(Aneeshers/tennis-sackmann-archive), feita em junho de 2026, com a mesma licença e o '
        'crédito ao autor original. Ela tem os resultados de 1968 até maio de 2026, então cobre '
        'todo o período do trabalho, inclusive o teste.')
    pdf.corpo(
        'Como não é a fonte oficial, conferi antes de usar, cruzando cada partida nossa com o '
        'resultado registrado na ATP. Encontrei 98,2% delas; as que ficaram de fora são de '
        'qualifying de Grand Slam, juvenis e exibições. Entre as que encontrei sem ambiguidade, o '
        'vencedor bateu em 100% dos casos.')
    pdf.corpo(
        'Só que esse 100% veio depois de uma correção. Na primeira conferência, apareceram três '
        'partidas com o vencedor trocado, e em todas o registro terminava antes do fim. A regra '
        'que eu usava para definir o vencedor só olhava a contagem de sets, e isso deixava passar '
        'casos como Dimitrov x Sinner, em Wimbledon 2025: Dimitrov ganhava por dois sets a zero '
        'quando abandonou, e a partida tinha ficado como vitória dele. Agora, o vencedor só é '
        'aceito se o último ponto anotado era match point. Com isso, saíram mais 41 partidas, e a '
        'base foi de 3.296 para 3.255 partidas. Todos os números deste relatório já estão '
        'corrigidos.')

    # ---------- 6 ----------
    pdf.titulo_secao('6. Proposta para a etapa 3')
    pdf.corpo(
        'No último e-mail, eu tinha proposto usar o Elo como uma das variáveis do modelo. Seguindo '
        'a sugestão do orientador, a pergunta mudou: começando em 50%, sem saber quem está '
        'jogando, quanto dá para prever só com o que acontece na partida? E como essa previsão vai '
        'melhorando ao longo do jogo?')
    pdf.corpo(
        'Para começar exatamente em 50%, o modelo vai ser treinado vendo cada ponto dos dois '
        'lados, do jogador 1 e do jogador 2, e a previsão final é a média das duas visões. Assim, '
        'no primeiro ponto, ele não tem como favorecer ninguém.')
    pdf.corpo(
        'Para saber se as variáveis do jogo realmente ajudam, a comparação vai ser com um modelo '
        'de Markov que olha só o placar (BARNETT; CLARKE, 2005; KLAASSEN; MAGNUS, 2003). Ele também '
        'começa em 50% e calcula a chance de vitória a partir do placar, tratando os dois '
        'jogadores como iguais. A pergunta passa a ser se momentum, fadiga, ritmo, saque e pressão '
        'acrescentam alguma coisa ao que o placar já diz.')
    pdf.corpo(
        'A avaliação vai acompanhar a partida: cada partida é dividida em dez partes, e o Brier score '
        'e a acurácia são calculados em cada uma. O Elo (KOVALCHIK, 2016) entra como uma linha de '
        'referência fixa, já que ele sabe quem está jogando desde o início. Assim, dá para ver em '
        'que momento o modelo que começou em 50% passa a superar o Elo. Usar o Elo como variável, '
        'como fazem Kovalchik e Reid (2019), pode ficar como extensão.')
    pdf.corpo(
        'Com isso, a hipótese H1 fica assim: o modelo que começa em 50% reduz o Brier score em '
        'pelo menos 5% em relação ao modelo de Markov, no conjunto de teste.')
    pdf.corpo(
        'Fiz um teste preliminar no conjunto de validação, ainda antes de corrigir os rótulos. A '
        'regressão logística melhorou o Brier em 4,7% em relação ao Markov, quase no limite dos '
        '5%. O ganho foi praticamente zero no começo das partidas e apareceu do meio para o fim. '
        'Vou refazer esse teste com os dados corrigidos.')

    # ---------- 7 ----------
    pdf.titulo_secao('7. Pontos para decidir')
    pdf.corpo('Antes de começar a etapa 3, gostaria de definir três pontos com o orientador:')
    pdf.item(
        '1. Se o desenho acima faz sentido: começar em 50%, comparar com o Markov e usar o Elo '
        'como referência.')
    pdf.item(
        '2. Se a H1 deve ser avaliada na partida inteira ou só a partir de certo momento. Como no '
        'começo nenhum modelo tem informação, olhar a partida inteira tende a diluir o ganho. Isso '
        'precisa ser decidido antes de usar o conjunto de teste.')
    pdf.item('3. Se vale incluir o Elo como variável numa extensão do trabalho.')

    # ---------- 8 ----------
    pdf.titulo_secao('8. Próximos passos')
    pdf.item('1. Calcular o Elo com os dados do tennis_atp, usando o histórico desde 2010.')
    pdf.item('2. Implementar o modelo de Markov baseado no placar.')
    pdf.item('3. Treinar a regressão logística começando em 50%.')
    pdf.item('4. Montar as curvas de Brier e acurácia ao longo da partida, na validação.')

    # ---------- referências ----------
    pdf.titulo_secao('Referências bibliográficas')
    pdf.set_font('Helvetica', '', 9)
    refs = [
        'BARNETT, T.; CLARKE, S. R. Combining player statistics to predict outcomes of tennis '
        'matches. IMA Journal of Management Mathematics, v. 16, n. 2, p. 113-120, 2005.',
        'KLAASSEN, F. J. G. M.; MAGNUS, J. R. Forecasting the winner of a tennis match. European '
        'Journal of Operational Research, v. 148, n. 2, p. 257-267, 2003.',
        'KOVALCHIK, S. A. Searching for the GOAT of tennis win prediction. Journal of Quantitative '
        'Analysis in Sports, v. 12, n. 3, p. 127-138, 2016.',
        'KOVALCHIK, S.; REID, M. A calibration method with dynamic updates for within-match '
        'forecasting of wins in tennis. International Journal of Forecasting, v. 35, n. 2, '
        'p. 756-766, 2019.',
    ]
    for r in refs:
        pdf.mc(4.6, r, align='L')
        pdf.ln(1)
    pdf.titulo_secao('Fontes de dados')
    pdf.set_font('Helvetica', '', 9)
    for r in [
        'SACKMANN, J. Tennis Match Charting Project. Disponível em: '
        'github.com/JeffSackmann/tennis_MatchChartingProject.',
        'SACKMANN, J. tennis_atp: ATP tennis rankings, results and stats. Repositório original '
        'fora do ar. Cópia utilizada: ANEESHERS. tennis-sackmann-archive. Hugging Face, 2026. '
        'Disponível em: huggingface.co/datasets/Aneeshers/tennis-sackmann-archive.',
    ]:
        pdf.mc(4.6, r, align='L')
        pdf.ln(1)

    pdf.output(str(SAIDA))
    print(SAIDA, pdf.page_no(), 'páginas')

if __name__ == '__main__':
    main()
