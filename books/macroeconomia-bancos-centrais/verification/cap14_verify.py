"""Verificação computacional do Capítulo 14:
Dominância fiscal, senhoriagem, aritmética desagradável de Sargent-Wallace e FTPL.

Compatível com Python 3.9.6 e NumPy 2.0.2 (sem sintaxe 3.10+ e sem pytest).
"""

import math
import numpy as np


def _bisect(func, a, b, tol=1e-12, max_iter=200):
    """Método da bissecção simples sem dependências externas."""
    fa = func(a)
    fb = func(b)
    assert fa * fb <= 0.0, "Intervalo sem troca de sinal."
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fmid = func(mid)
        if abs(fmid) < tol or 0.5 * (b - a) < tol:
            return mid
        if fa * fmid <= 0.0:
            b, fb = mid, fmid
        else:
            a, fa = mid, fmid
    return 0.5 * (a + b)


def ex_14_1():
    """Exemplo 14.1: Curva de Laffer da senhoriagem (m_bar = 0,15, eta = 2,0)."""
    m_bar = 0.15
    eta = 2.0

    def se(pi):
        return pi * m_bar * math.exp(-eta * pi)

    pi_max = 1.0 / eta
    se_max = m_bar / (math.e * eta)
    assert math.isclose(pi_max, 0.50, rel_tol=1e-12)
    assert math.isclose(se_max, se(pi_max), rel_tol=1e-12)
    assert math.isclose(se_max, 0.02759095808785818, rel_tol=1e-12)  # ~2,76% do PIB

    # Inflação composta equivalente a pi_max = 0,50 contínuo
    pi_max_comp = math.exp(pi_max) - 1.0
    assert math.isclose(pi_max_comp, 0.6487212707001282, rel_tol=1e-12)  # 64,87%

    # Verificar máximo numérico em grade fina
    grid = np.linspace(0.0, 3.0, 30001)
    vals = grid * m_bar * np.exp(-eta * grid)
    assert math.isclose(grid[int(np.argmax(vals))], pi_max, abs_tol=1e-4)

    # Dois equilíbrios para déficit d = 2,0% do PIB (0,020)
    target = 0.020
    pi_low = _bisect(lambda x: se(x) - target, 0.0, pi_max)
    pi_high = _bisect(lambda x: se(x) - target, pi_max, 5.0)

    assert math.isclose(se(pi_low), target, abs_tol=1e-10)
    assert math.isclose(se(pi_high), target, abs_tol=1e-10)
    assert math.isclose(pi_low, 0.198192000206, abs_tol=1e-8)   # ~19,82% contínuo
    assert math.isclose(pi_high, 1.014794647335, abs_tol=1e-8)  # ~101,48% contínuo

    # Déficit d = 3,5% do PIB > se_max => sem solução estacionária
    assert 0.035 > se_max


def sargent_wallace_ilustracao():
    """Ilustração numérica de Sargent-Wallace: adiar senhoriagem eleva a carga permanente."""
    b0 = 0.60
    r = 0.06
    g = 0.02
    s = -0.02  # déficit primário de 2% do PIB
    factor = (1.0 + r) / (1.0 + g)
    r_eff = (r - g) / (1.0 + g)

    # Caso 1: Estabilizar a dívida em b0 = 60% desde t=0 via senhoriagem
    se_imediata = r_eff * b0 - s
    assert math.isclose(se_imediata, 0.04352941176470588, rel_tol=1e-12)  # 4,35% do PIB

    # Caso 2: BC aperta moeda (se = 0) por 5 anos; dívida cresce até b5 e é estabilizada lá
    b = b0
    for _ in range(5):
        b = factor * b - s
    se_futura = r_eff * b - s
    assert math.isclose(b, 0.8354000711095784, rel_tol=1e-12)  # ~83,54% do PIB
    assert math.isclose(se_futura, 0.05276078710233641, rel_tol=1e-12)  # ~5,28% do PIB
    assert se_futura > se_imediata


def ex_14_2():
    """Exemplo 14.2: Equação de valoração da FTPL com e sem respaldo fiscal."""
    b_t = 100.0
    beta = 0.96
    s_0 = 4.0

    v_0 = s_0 / (1.0 - beta)
    p_0 = b_t / v_0
    assert math.isclose(v_0, 100.0, rel_tol=1e-12)
    assert math.isclose(p_0, 1.00, rel_tol=1e-12)

    # Choque fiscal: B_t' = 120 sem alterar s_0 = 4,0
    b_new = 120.0
    p_unbacked = b_new / v_0
    infl_unbacked = (p_unbacked / p_0) - 1.0
    assert math.isclose(p_unbacked, 1.20, rel_tol=1e-12)
    assert math.isclose(infl_unbacked, 0.20, rel_tol=1e-12)
    assert math.isclose(b_new / p_unbacked, 100.0, rel_tol=1e-12)

    # Com respaldo fiscal: s' = 4,8
    s_backed = 4.8
    v_backed = s_backed / (1.0 - beta)
    p_backed = b_new / v_backed
    assert math.isclose(v_backed, 120.0, rel_tol=1e-12)
    assert math.isclose(p_backed, 1.00, rel_tol=1e-12)


def ex_14_ex_01():
    """Exercício 14.1 (warmup): Decomposição da senhoriagem com crescimento real g > 0."""
    m = 0.10
    pi = 0.08
    g = 0.02
    se_total = (pi + g) * m
    imp_infl = pi * m
    parc_cresc = g * m
    assert math.isclose(se_total, 0.010, rel_tol=1e-12)  # 1,0% do PIB
    assert math.isclose(imp_infl, 0.008, rel_tol=1e-12)  # 0,8% do PIB
    assert math.isclose(parc_cresc, 0.002, rel_tol=1e-12)  # 0,2% do PIB


def ex_14_ex_02():
    """Exercício 14.2 (fading): Sargent-Wallace em dois períodos (r=8%, g=2%)."""
    b0 = 0.50
    r = 0.08
    g = 0.02
    s = -0.03  # déficit primário de 3% do PIB em t=1 e t=2
    factor = (1.0 + r) / (1.0 + g)
    r_eff = (r - g) / (1.0 + g)

    # Política A: BC gera se1 = 0,03 em t=1 (cobre déficit primário)
    b1_a = factor * b0 - s - 0.03
    se2_a = r_eff * b1_a - s  # senhoriagem permanente para estabilizar b1_a

    # Política B: BC aperta moeda em t=1 (se1 = 0,00)
    b1_b = factor * b0 - s - 0.00
    se2_b = r_eff * b1_b - s

    assert math.isclose(b1_a, 0.5294117647058824, rel_tol=1e-12)  # 52,94% do PIB
    assert math.isclose(se2_a, 0.06114186851211073, rel_tol=1e-12)  # 6,11% do PIB
    assert math.isclose(b1_b, 0.5594117647058824, rel_tol=1e-12)  # 55,94% do PIB
    assert math.isclose(se2_b, 0.06290657439446367, rel_tol=1e-12)  # 6,29% do PIB
    assert math.isclose(se2_b - se2_a, r_eff * 0.03, rel_tol=1e-12)


def ex_14_ex_03():
    """Exercício 14.3 (application): Choque na taxa de desconto na FTPL (Regime F)."""
    b_t = 125.0
    s = 5.0
    beta_0 = 0.96
    v_0 = s / (1.0 - beta_0)
    p_0 = b_t / v_0
    assert math.isclose(v_0, 125.0, rel_tol=1e-12)
    assert math.isclose(p_0, 1.00, rel_tol=1e-12)

    # Taxa real de desconto sobe => beta cai para 0,94
    beta_1 = 0.94
    v_1 = s / (1.0 - beta_1)
    p_1 = b_t / v_1
    infl = (p_1 / p_0) - 1.0
    assert math.isclose(v_1, 5.0 / 0.06, rel_tol=1e-12)  # 83,333...
    assert math.isclose(p_1, 1.50, rel_tol=1e-12)
    assert math.isclose(infl, 0.50, rel_tol=1e-12)  # +50% no nível de preços


def ex_14_ex_04():
    """Exercício 14.4 (proof): Máximo da Curva de Laffer com crescimento real g >= 0."""
    m_bar = 0.14
    eta = 2.0
    g = 0.03
    pi_star = (1.0 / eta) - g
    assert math.isclose(pi_star, 0.47, rel_tol=1e-12)

    def se(pi):
        return (pi + g) * m_bar * math.exp(-eta * pi)

    # Derivada primeira nula e derivada segunda negativa
    eps = 1e-6
    d1 = (se(pi_star + eps) - se(pi_star - eps)) / (2.0 * eps)
    d2 = (se(pi_star + eps) - 2.0 * se(pi_star) + se(pi_star - eps)) / (eps ** 2)
    assert abs(d1) < 1e-7
    assert d2 < 0.0
    # Fórmula fechada de se_max: (m_bar / eta) * exp(-(1 - eta * g))
    se_max_closed = (m_bar / eta) * math.exp(-(1.0 - eta * g))
    assert math.isclose(se(pi_star), se_max_closed, rel_tol=1e-12)


def ex_14_ex_05():
    """Exercício 14.5 (interleaved cap09 + cap12 + cap14): Teto de dívida e Laffer."""
    b0 = 0.70
    r = 0.06
    g = 0.02
    s = -0.015  # déficit primário de 1,5% do PIB
    b_bar = 0.85
    m_bar = 0.12
    eta = 2.5

    r_eff = (r - g) / (1.0 + g)
    factor = (1.0 + r) / (1.0 + g)

    # (a) Superávit necessário para estabilizar b0 em Regime M
    s_star_0 = r_eff * b0
    assert math.isclose(s_star_0, 0.027450980392156862, rel_tol=1e-12)  # ~2,75% do PIB

    # (b) Anos até atingir b_bar = 85% com se = 0
    b = b0
    years = 0
    while b < b_bar:
        b = factor * b - s
        years += 1
    assert years == 4  # b3 = 0,8379 < 0,85; b4 = 0,8858 >= 0,85
    # Verificar valores exatos em t=3 e t=4
    b_check = b0
    for _ in range(3):
        b_check = factor * b_check - s
    assert math.isclose(b_check, 0.8324124582551207, rel_tol=1e-12)
    b4_check = factor * b_check - s
    assert math.isclose(b4_check, 0.880056084069047, rel_tol=1e-12)

    # (c) Senhoriagem requerida exatamente em b_bar = 0,85 vs. máximo da curva de Laffer (g=0,02)
    se_req = r_eff * b_bar - s
    assert math.isclose(se_req, 0.04833333333333334, rel_tol=1e-12)  # ~4,83% do PIB

    # Máximo da curva de Laffer sem g e com g = 0,02:
    se_max_nog = m_bar / (math.e * eta)
    se_max_withg = (m_bar / eta) * math.exp(-(1.0 - eta * g))
    assert math.isclose(se_max_nog, 0.017658213176229236, rel_tol=1e-12)  # ~1,77% do PIB
    assert math.isclose(se_max_withg, 0.01856356912581606, rel_tol=1e-12)  # ~1,86% do PIB
    assert se_req > se_max_withg  # Impossível estabilizar só com senhoriagem!


if __name__ == "__main__":
    ex_14_1()
    sargent_wallace_ilustracao()
    ex_14_2()
    ex_14_ex_01()
    ex_14_ex_02()
    ex_14_ex_03()
    ex_14_ex_04()
    ex_14_ex_05()
    print("cap14_verify.py: TODAS AS VERIFICAÇÕES PASSARAM.")
