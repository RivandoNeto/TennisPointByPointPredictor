"""Etapa 3 - modelo de Markov só com o placar (BARNETT; CLARKE, 2005; KLAASSEN; MAGNUS, 2003).

Cada ponto é vencido pelo sacador com a mesma probabilidade p, seja quem for o
sacador. A partir do placar antes do ponto, a chance de o jogador 1 vencer a
partida sai exata, encadeando game -> tiebreak -> set -> partida. Com sacadores
iguais o modelo não sabe quem joga: parte de 50% e só se move com o placar.
É o adversário justo da H1, porque responde "o que o placar sozinho já diz".

Formato do set final pela coluna `Final TB?` do MCP:
  1 tiebreak até 7 em 6-6 (padrão; vale para todos os sets não finais)
  A tiebreak até 10 em 6-6 (Slams desde 2022, AO 2019-21, quali de Slam)
  0 sem tiebreak, vence por dois games (RG até 2021)
  T tiebreak em 12-12 (Wimbledon 2019-21)
  S match tiebreak até 10 no lugar do set final
  N Next Gen: sets até 4, tiebreak em 3-3, ponto decisivo no 40-40
"""
from functools import lru_cache


def regras(cod, final):
    """(games para vencer o set, tiebreak em, tiebreak até, sem vantagem) do set corrente."""
    cod = str(cod).strip()
    if cod == 'N':
        return 4, 3, 7, True
    if not final or cod not in ('A', '0', 'T', 'S'):
        return 6, 6, 7, False
    if cod == 'A':
        return 6, 6, 10, False
    if cod == 'S':
        return 1, 0, 10, False
    # ponytail: 'T' (tiebreak em 12-12) tratado como set de vantagem. Com sacadores
    # iguais dá o mesmo número: de qualquer empate a partir de 5-5 a chance é 50%.
    return 6, None, 7, False


def modelo(p):
    """Devolve prob(...) = chance de o jogador 1 vencer a partida, dado o placar."""
    q = 1 - p

    @lru_cache(None)
    def game(a, b, sem_vant):
        """Sacador vence o game a partir de a x b pontos (0..3 = 0/15/30/40, 4 = vantagem)."""
        if a >= 3 and b >= 3:
            d = p if sem_vant else p * p / (p * p + q * q)   # a partir do 40-40
            return d if a == b else (p + q * d if a > b else p * d)
        if a == 4:
            return 1.0
        if b == 4:
            return 0.0
        return p * game(a + 1, b, sem_vant) + q * game(a, b + 1, sem_vant)

    @lru_cache(None)
    def tiebreak(a, b, saca1, alvo):
        """Jogador 1 vence o tiebreak a partir de a x b, com saca1 = ele saca este ponto."""
        if a >= alvo and a - b >= 2:
            return 1.0
        if b >= alvo and b - a >= 2:
            return 0.0
        if a == b >= alvo - 1:
            return 0.5   # empatado no fim: os dois próximos pontos são um saque de cada
        w = p if saca1 else q
        prox = (not saca1) if (a + b) % 2 == 0 else saca1   # troca depois do 1º, 3º, 5º... ponto
        return w * tiebreak(a + 1, b, prox, alvo) + (1 - w) * tiebreak(a, b + 1, prox, alvo)

    @lru_cache(None)
    def set_(g1, g2, saca1, gmax, tb_em, tb_alvo, sem_vant):
        """Jogador 1 vence o set no início de um game com g1 x g2, saca1 = ele saca o game."""
        if g1 >= gmax and g1 - g2 >= 2:
            return 1.0
        if g2 >= gmax and g2 - g1 >= 2:
            return 0.0
        if tb_em is not None and g1 == g2 == tb_em:
            return tiebreak(0, 0, saca1, tb_alvo)
        if tb_em is None and g1 == g2 >= gmax - 1:
            return 0.5   # set de vantagem empatado: os dois próximos games são um saque de cada
        g = game(0, 0, sem_vant)
        w = g if saca1 else 1 - g
        r = (gmax, tb_em, tb_alvo, sem_vant)
        return w * set_(g1 + 1, g2, not saca1, *r) + (1 - w) * set_(g1, g2 + 1, not saca1, *r)

    @lru_cache(None)
    def partida(s1, s2, exigido, cod):
        """Jogador 1 vence a partida no início de um set com s1 x s2."""
        if s1 == exigido:
            return 1.0
        if s2 == exigido:
            return 0.0
        # quem saca primeiro no set não muda a chance de vencê-lo (NEWTON; KELLER, 2005)
        x = set_(0, 0, True, *regras(cod, s1 == s2 == exigido - 1))
        return x * partida(s1 + 1, s2, exigido, cod) + (1 - x) * partida(s1, s2 + 1, exigido, cod)

    @lru_cache(None)
    def prob(s1, s2, g1, g2, a, b, saca1, tb, melhor_de, cod):
        exigido = melhor_de // 2 + 1
        r = regras(cod, s1 == s2 == exigido - 1)
        if tb:
            ps = tiebreak(a, b, saca1, r[2])
        else:
            pg = game(a, b, r[3]) if saca1 else 1 - game(b, a, r[3])
            ps = pg * set_(g1 + 1, g2, not saca1, *r) + (1 - pg) * set_(g1, g2 + 1, not saca1, *r)
        return ps * partida(s1 + 1, s2, exigido, cod) + (1 - ps) * partida(s1, s2 + 1, exigido, cod)

    prob.game, prob.tiebreak, prob.set_ = game, tiebreak, set_
    return prob


COLUNAS = ['f_sets_j1', 'f_sets_j2', 'f_games_j1', 'f_games_j2', 'f_pts_j1', 'f_pts_j2',
           'f_saca_j1', 'f_tiebreak', 'f_melhor_de']


def p_markov(df, cod_final, p):
    """Chance do jogador 1 em cada ponto. `cod_final`: série alinhada com `Final TB?`."""
    prob = modelo(p)
    cols = [df[c].astype(int).to_numpy() for c in COLUNAS]
    return [prob(s1, s2, g1, g2, a, b, bool(sv), bool(tb), mb, c)
            for s1, s2, g1, g2, a, b, sv, tb, mb, c in zip(*cols, cod_final.astype(str).str.strip())]
