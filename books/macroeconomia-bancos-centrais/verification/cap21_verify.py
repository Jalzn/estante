"""Verificação computacional dos exemplos e exercícios do Capítulo 21.

Cobre:
- Exemplo 21.1: Aritmética da deflação de dívidas (debt deflation de Fisher) em 1929–1933;
- Exemplo 21.2: Alavancagem de balanço 30:1 e desalavancagem forçada em 2008;
- Exercício 21.1 (warmup): Taxa real de juros ex post sob deflação (1932) vs. inflação (2021);
- Exercício 21.2 (fading): Queda de preços, salto de haircut no mercado repo e déficit de liquidez;
- Exercício 21.3 (application): Choque híbrido na Curva de Phillips e Regra de Taylor (2021–2023);
- Exercício 21.5 (interleaved cap07 + cap15 + cap20): Impacto do aperto monetário sobre balanço bancário.
"""

import math
import numpy as np


def real_rate_exact(i: float, pi: float) -> float:
    """Relação exata de Fisher: r = (1 + i) / (1 + pi) - 1."""
    return (1.0 + i) / (1.0 + pi) - 1.0


def ex_21_1():
    """Exemplo 21.1: Aritmética da deflação de dívidas (debt deflation)."""
    P0 = 1.00
    pi = -0.25  # deflação acumulada de -25%
    P1 = P0 * (1.0 + pi)  # 0,75
    i_nom = 0.02

    A0 = 140.0
    D0 = 100.0
    E0 = A0 - D0  # 40,0

    # Ativos reais caem na proporção do nível de preços: A1 = A0 * (P1/P0) = 105,0
    A1 = A0 * (P1 / P0)
    # Produtor amortiza 15% da dívida nominal: D1 = 85,0
    D1 = D0 * (1.0 - 0.15)
    E1 = A1 - D1  # 20,0

    r_exact = real_rate_exact(i_nom, pi)  # (1,02 / 0,75) - 1 = 0,36 (36,0%)
    r_approx = i_nom - pi                 # 0,27 (27,0%)

    D0_real = D0 / P0                     # 100,0
    D1_real = D1 / P1                     # 85 / 0,75 = 113,3333...
    var_D_real_pct = (D1_real / D0_real - 1.0) * 100.0  # +13,3333%

    E0_real = E0 / P0                     # 40,0
    E1_real = E1 / P1                     # 20 / 0,75 = 26,6667...
    var_E_real_pct = (E1_real / E0_real - 1.0) * 100.0  # -33,3333%

    # Alavancagem sobe de 140/40 = 3,5 para 105/20 = 5,25
    L0 = A0 / E0
    L1 = A1 / E1

    assert math.isclose(P1, 0.75, abs_tol=1e-12)
    assert math.isclose(r_exact, 0.36, abs_tol=1e-12)
    assert math.isclose(r_approx, 0.27, abs_tol=1e-12)
    assert math.isclose(D1_real, 113.333333, abs_tol=1e-5)
    assert math.isclose(var_D_real_pct, 13.333333, abs_tol=1e-5)
    assert math.isclose(E1_real, 26.666667, abs_tol=1e-5)
    assert math.isclose(var_E_real_pct, -33.333333, abs_tol=1e-5)
    assert math.isclose(L0, 3.5, abs_tol=1e-12)
    assert math.isclose(L1, 5.25, abs_tol=1e-12)

    print(
        f"[ex_21_1] OK: r_exact={r_exact*100:.2f}%, D1_real={D1_real:.2f} (+{var_D_real_pct:.2f}%), "
        f"E1_real={E1_real:.2f} ({var_E_real_pct:.2f}%), L: {L0:.2f}->{L1:.2f}"
    )


def ex_21_2():
    """Exemplo 21.2: Alavancagem 30:1 e desalavancagem pró-cíclica em 2008."""
    A0 = 600.0
    D0 = 580.0
    E0 = A0 - D0  # 20,0
    L0 = A0 / E0  # 30,0

    # Perda crítica de ativos para insolvência: 1 / L0
    delta_insolv = 1.0 / L0  # 0,033333... (3,33%)

    # Choque de -2,5% no valor dos ativos
    shock = -0.025
    A1 = A0 * (1.0 + shock)  # 585,0
    E1 = A1 - D0             # 5,0
    delta_E_pct = (E1 - E0) / E0  # -0,75 (-75%)
    L1 = A1 / E1             # 585 / 5 = 117,0

    assert math.isclose(L0, 30.0, abs_tol=1e-12)
    assert math.isclose(delta_insolv * 100.0, 3.333333, abs_tol=1e-5)
    assert math.isclose(A1, 585.0, abs_tol=1e-12)
    assert math.isclose(E1, 5.0, abs_tol=1e-12)
    assert math.isclose(delta_E_pct, L0 * shock, abs_tol=1e-12)
    assert math.isclose(delta_E_pct, -0.75, abs_tol=1e-12)
    assert math.isclose(L1, 117.0, abs_tol=1e-12)

    # Passo faded: venda forçada para restaurar alavancagem alvo L0 = 30 mantendo E1 = 5
    A_alvo = L0 * E1         # 150,0
    venda_ativos = A1 - A_alvo  # 435,0
    frac_vendida = venda_ativos / A1  # 435 / 585 = 0,74359... (74,36%)
    D_final = D0 - venda_ativos       # 145,0

    assert math.isclose(A_alvo, 150.0, abs_tol=1e-12)
    assert math.isclose(venda_ativos, 435.0, abs_tol=1e-12)
    assert math.isclose(frac_vendida * 100.0, 74.358974, abs_tol=1e-5)
    assert math.isclose(A_alvo - D_final, E1, abs_tol=1e-12)
    assert math.isclose(A_alvo / E1, L0, abs_tol=1e-12)

    print(
        f"[ex_21_2] OK: delta_insolv={delta_insolv*100:.2f}%, E1={E1:.2f} (-75%), "
        f"L1={L1:.1f}, venda_ativos={venda_ativos:.2f} ({frac_vendida*100:.2f}%)"
    )


def ex_21_1_exercicio():
    """Exercício 1 (warmup): Taxa real ex post sob deflação (1932) vs. inflação (2021)."""
    # Cenário A (1932 estilizado): i = 1,0%, pi = -10,0%
    r_1932_exact = real_rate_exact(0.01, -0.10)  # 1,01/0,90 - 1 = 0,122222... (+12,22%)
    r_1932_approx = 0.01 - (-0.10)               # +11,00%

    # Cenário B (2021 estilizado): i = 0,25%, pi = +7,0%
    r_2021_exact = real_rate_exact(0.0025, 0.07)  # 1,0025/1,07 - 1 = -0,063084... (-6,31%)
    r_2021_approx = 0.0025 - 0.07                 # -6,75%

    assert math.isclose(r_1932_exact * 100.0, 12.222222, abs_tol=1e-5)
    assert math.isclose(r_1932_approx * 100.0, 11.0, abs_tol=1e-12)
    assert math.isclose(r_2021_exact * 100.0, -6.308411, abs_tol=1e-5)
    assert math.isclose(r_2021_approx * 100.0, -6.75, abs_tol=1e-12)

    # Diferença de juro real entre os dois regimes (quase 18,5 p.p. apesar de i quase igual!)
    diff_real = (r_1932_exact - r_2021_exact) * 100.0
    assert math.isclose(diff_real, 18.530633, abs_tol=1e-5)

    print(
        f"[ex_21_1_exercicio] OK: r_1932={r_1932_exact*100:.2f}% (aprox {r_1932_approx*100:.2f}%), "
        f"r_2021={r_2021_exact*100:.2f}% (aprox {r_2021_approx*100:.2f}%), diff={diff_real:.2f} p.p."
    )


def ex_21_2_exercicio():
    """Exercício 2 (fading): Queda de preço + salto de haircut no mercado repo."""
    A0 = 400.0
    D0 = 384.0
    E0 = A0 - D0  # 16,0
    L0 = A0 / E0  # 25,0
    h0 = 1.0 - D0 / A0  # 0,04 (haircut inicial de 4%)

    # Queda de 2% no preço dos ativos
    A1 = A0 * 0.98  # 392,0
    E1 = A1 - D0    # 8,0
    L1 = A1 / E1    # 49,0

    # Novo haircut de 10%: credores financiam no máximo (1 - 0,10) * A1 = 352,8
    h1 = 0.10
    D_max = (1.0 - h1) * A1   # 352,8
    deficit_caixa = D0 - D_max  # 384,0 - 352,8 = 31,2

    # Se o dealer tentar cobrir o déficit vendendo ativos (cada 1,00 vendido libera apenas h1 = 0,10 de caixa livre,
    # pois 0,90 já estava financiado em repo): venda necessária = 31,2 / 0,10 = 312,0!
    # Conferência: sobram ativos A2 = 392 - 312 = 80, que suportam repo de 0,90 * 80 = 72;
    # como D2 = 384 - 312 = 72 e E2 = 80 - 72 = 8, a alavancagem cai para 80/8 = 10 (= 1/h1)!
    venda_sem_desagio = deficit_caixa / h1  # 312,0
    A2 = A1 - venda_sem_desagio             # 80,0
    D2 = D0 - venda_sem_desagio             # 72,0
    assert math.isclose(h0, 0.04, abs_tol=1e-12)
    assert math.isclose(L0, 25.0, abs_tol=1e-12)
    assert math.isclose(A1, 392.0, abs_tol=1e-12)
    assert math.isclose(E1, 8.0, abs_tol=1e-12)
    assert math.isclose(L1, 49.0, abs_tol=1e-12)
    assert math.isclose(D_max, 352.8, abs_tol=1e-12)
    assert math.isclose(deficit_caixa, 31.2, abs_tol=1e-12)
    assert math.isclose(venda_sem_desagio, 312.0, abs_tol=1e-12)
    assert math.isclose(D2, (1.0 - h1) * A2, abs_tol=1e-12)
    assert math.isclose(A2 / E1, 1.0 / h1, abs_tol=1e-12)

    print(
        f"[ex_21_2_exercicio] OK: L0={L0:.1f}->L1={L1:.1f}, D_max={D_max:.1f}, "
        f"deficit_caixa={deficit_caixa:.1f}, venda_necessaria={venda_sem_desagio:.1f}"
    )


def ex_21_3_exercicio():
    """Exercício 3 (application): Choque híbrido na Curva de Phillips e Regra de Taylor."""
    pi_star = 0.02
    r_star = 0.01
    pi_e = 0.02
    kappa = 0.30
    x1 = 0.04   # hiato de +4%
    nu1 = 0.03  # choque de oferta de +3 p.p.

    # Curva de Phillips: pi1 = pi_e + kappa * x1 + nu1
    pi1 = pi_e + kappa * x1 + nu1  # 0,02 + 0,012 + 0,03 = 0,062 (6,2%)

    # Regra de Taylor: i = r* + pi + 0,5*(pi - pi*) + 0,5*x
    i_taylor = r_star + pi1 + 0.5 * (pi1 - pi_star) + 0.5 * x1
    # = 0,01 + 0,062 + 0,5*(0,042) + 0,5*(0,04) = 0,072 + 0,021 + 0,020 = 0,113 (11,3%)
    r_taylor_ex_ante = i_taylor - pi_e   # 9,3%
    r_taylor_vs_pi1 = i_taylor - pi1     # 5,1%

    # Cenário inerte ("100% transitório"): i_inerte = 0,25%
    i_inerte = 0.0025
    r_inerte_vs_pi_e = i_inerte - pi_e   # -1,75%
    r_inerte_vs_pi1 = i_inerte - pi1     # -5,95%

    assert math.isclose(pi1 * 100.0, 6.2, abs_tol=1e-12)
    assert math.isclose(i_taylor * 100.0, 11.3, abs_tol=1e-12)
    assert math.isclose(r_taylor_ex_ante * 100.0, 9.3, abs_tol=1e-12)
    assert math.isclose(r_taylor_vs_pi1 * 100.0, 5.1, abs_tol=1e-12)
    assert math.isclose(r_inerte_vs_pi_e * 100.0, -1.75, abs_tol=1e-12)
    assert math.isclose(r_inerte_vs_pi1 * 100.0, -5.95, abs_tol=1e-12)

    print(
        f"[ex_21_3_exercicio] OK: pi1={pi1*100:.2f}%, i_taylor={i_taylor*100:.2f}%, "
        f"r_taylor(vs pi1)={r_taylor_vs_pi1*100:.2f}%, r_inerte(vs pi1)={r_inerte_vs_pi1*100:.2f}%"
    )


def ex_21_5_exercicio():
    """Exercício 5 (interleaved cap07 + cap15 + cap20): Aperto monetário e marcação a mercado."""
    # Banco central sobe juros de 0,25% para 5,25% (+5,0 p.p. em 18 meses, estilo 2022–2023)
    # para conter inflação persistente. Suponha que a taxa longa de títulos suba delta_i_long = +2,5 p.p.
    # Banco comercial com ativos A0 = 100 (carteira de títulos longos com D_mod = 5 anos) e capital E0 = 9 (9% dos ativos).
    A0 = 100.0
    E0 = 9.0
    D_mod = 5.0
    delta_i_long = 0.025  # +2,5 p.p.

    perda_ativos_pct = -D_mod * delta_i_long   # -0,125 (-12,5%)
    perda_ativos = A0 * perda_ativos_pct       # -12,5
    E_mkt = E0 + perda_ativos                  # -3,5 (insolvente a mercado se não houver hedge!)
    # Queda percentual no capital próprio (antes de zerar): -12,5 / 9 = -138,89%
    perda_capital_pct = (perda_ativos / E0) * 100.0
    # Se o banco tiver apenas metade dos ativos (50) em títulos longos (D_mod = 5) e o resto em crédito pós-fixado (D_mod = 0):
    perda_parcial = 50.0 * (-D_mod * delta_i_long)  # -6,25
    E_mkt_parcial = E0 + perda_parcial              # +2,75 (perda de 69,44% do capital, mas ainda solvente!)
    perda_capital_parcial_pct = (perda_parcial / E0) * 100.0

    assert math.isclose(perda_ativos, -12.5, abs_tol=1e-12)
    assert math.isclose(E_mkt, -3.5, abs_tol=1e-12)
    assert math.isclose(perda_capital_pct, -138.888889, abs_tol=1e-5)
    assert math.isclose(perda_parcial, -6.25, abs_tol=1e-12)
    assert math.isclose(E_mkt_parcial, 2.75, abs_tol=1e-12)
    assert math.isclose(perda_capital_parcial_pct, -69.444444, abs_tol=1e-5)

    # Conferência de alavancagem inicial L0 = 100 / 9 = 11,11
    L0 = A0 / E0
    assert math.isclose(L0, 11.111111, abs_tol=1e-5)

    print(
        f"[ex_21_5_exercicio] OK: perda_total={perda_ativos:.2f} (E_mkt={E_mkt:.2f}), "
        f"perda_parcial={perda_parcial:.2f} (E_mkt_parcial={E_mkt_parcial:.2f}, {perda_capital_parcial_pct:.2f}%)"
    )


if __name__ == "__main__":
    ex_21_1()
    ex_21_2()
    ex_21_1_exercicio()
    ex_21_2_exercicio()
    ex_21_3_exercicio()
    ex_21_5_exercicio()
    print("Todas as verificações do cap21 passaram com sucesso!")
