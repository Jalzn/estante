"""Verificação computacional do Capítulo 04 (cap04).

Valida todos os cálculos numéricos de:
- Gráfico sintético da convergência dinâmica do multiplicador em rodadas;
- Exemplo trabalhado 4.1 (equilíbrio, multiplicador e saldo fiscal);
- Checkpoint 4.1 (paradoxo da parcimônia com tributação proporcional);
- Exemplo trabalhado 4.2 (Equação de Euler e choque temporário vs. permanente);
- Checkpoint 4.2 (custo de uso do capital de Jorgenson e estoque ótimo);
- Exercícios 4.1 a 4.5 (soluções completas).

Compatível com Python 3.9.6 e NumPy 2.0.2 (sem pytest e sem sintaxe 3.10+).
"""

import math
import numpy as np


def verify_chart_multiplier_rounds():
    """Séries sintéticas da convergência acumulada do multiplicador em rodadas."""
    c = 0.75
    dG = 100.0
    rounds = np.arange(0, 9)  # n = 0, 1, ..., 8

    # Série 1: t = 0 -> razão r1 = c = 0.75, k_G = 4.0
    r1 = c
    k1 = 1.0 / (1.0 - r1)
    assert math.isclose(k1, 4.0, rel_tol=1e-12)
    cum_no_tax = dG * (1.0 - r1 ** (rounds + 1)) / (1.0 - r1)

    # Série 2: t = 0.20 -> razão r2 = c * (1 - t) = 0.60, k_G = 2.5
    t = 0.20
    r2 = c * (1.0 - t)
    k2 = 1.0 / (1.0 - r2)
    assert math.isclose(r2, 0.60, rel_tol=1e-12)
    assert math.isclose(k2, 2.5, rel_tol=1e-12)
    cum_with_tax = dG * (1.0 - r2 ** (rounds + 1)) / (1.0 - r2)

    expected_no_tax = [100.0, 175.0, 231.25, 273.44, 305.08, 328.81, 346.61, 359.95, 369.97]
    expected_with_tax = [100.0, 160.0, 196.0, 217.6, 230.56, 238.34, 243.0, 245.8, 247.48]

    for got, exp in zip(cum_no_tax, expected_no_tax):
        assert math.isclose(round(float(got), 2), exp, abs_tol=1e-9), (got, exp)
    for got, exp in zip(cum_with_tax, expected_with_tax):
        assert math.isclose(round(float(got), 2), exp, abs_tol=1e-9), (got, exp)

    # Fração do efeito total atingida na rodada 8
    frac1 = float(cum_no_tax[-1]) / (k1 * dG)
    frac2 = float(cum_with_tax[-1]) / (k2 * dG)
    assert math.isclose(round(frac1 * 100.0, 1), 92.5, abs_tol=1e-9)
    assert math.isclose(round(frac2 * 100.0, 1), 99.0, abs_tol=1e-9)


def ex_4_1():
    """Exemplo 4.1: Equilíbrio, multiplicador com tributo proporcional e saldo fiscal."""
    C0 = 120.0
    c = 0.75
    T0 = 20.0
    t = 0.20
    I_bar = 180.0
    G0 = 200.0

    k_G = 1.0 / (1.0 - c * (1.0 - t))
    assert math.isclose(k_G, 2.5, rel_tol=1e-12)

    A0 = C0 - c * T0 + I_bar + G0
    assert math.isclose(A0, 485.0, rel_tol=1e-12)

    Y0 = k_G * A0
    assert math.isclose(Y0, 1212.5, rel_tol=1e-12)

    T_ini = T0 + t * Y0
    assert math.isclose(T_ini, 262.5, rel_tol=1e-12)
    bal_ini = T_ini - G0
    assert math.isclose(bal_ini, 62.5, rel_tol=1e-12)

    # Verificação da identidade Z = Y no equilíbrio inicial
    C_ini = C0 + c * (Y0 - T_ini)
    assert math.isclose(C_ini, 832.5, rel_tol=1e-12)
    assert math.isclose(C_ini + I_bar + G0, Y0, rel_tol=1e-12)

    # Impulso fiscal dG = +40
    dG = 40.0
    G1 = G0 + dG
    dY = k_G * dG
    Y1 = Y0 + dY
    assert math.isclose(dY, 100.0, rel_tol=1e-12)
    assert math.isclose(Y1, 1312.5, rel_tol=1e-12)

    T_fin = T0 + t * Y1
    dT = T_fin - T_ini
    bal_fin = T_fin - G1
    d_bal = bal_fin - bal_ini
    assert math.isclose(T_fin, 282.5, rel_tol=1e-12)
    assert math.isclose(dT, 20.0, rel_tol=1e-12)
    assert math.isclose(bal_fin, 42.5, rel_tol=1e-12)
    assert math.isclose(d_bal, -20.0, rel_tol=1e-12)


def chk_4_1():
    """Checkpoint 4.1: Paradoxo da parcimônia com tributo proporcional."""
    c = 0.75
    t = 0.20
    k_G = 1.0 / (1.0 - c * (1.0 - t))
    dC0 = -20.0
    dY = k_G * dC0
    dT = t * dY
    # Pela identidade S_priv + (T - G) = I_bar -> dS_priv + dT = 0 -> dS_priv = -dT
    dS_priv = -dT
    # Verificação direta: dS_priv = d(Y - T) - dC = (1-t)dY - (dC0 + c(1-t)dY)
    dC = dC0 + c * (1.0 - t) * dY
    dS_priv_direct = (1.0 - t) * dY - dC
    assert math.isclose(dY, -50.0, rel_tol=1e-12)
    assert math.isclose(dT, -10.0, rel_tol=1e-12)
    assert math.isclose(dS_priv, 10.0, rel_tol=1e-12)
    assert math.isclose(dS_priv_direct, 10.0, rel_tol=1e-12)
    # Poupança nacional total S_nac = S_priv + (T - G) permanece inalterada (= I_bar)
    assert math.isclose(dS_priv + dT, 0.0, abs_tol=1e-12)


def ex_4_2():
    """Exemplo 4.2: Equação de Euler com utilidade logarítmica (choque transitório vs. permanente)."""
    beta = 0.96
    r = 0.05
    Y1 = 100.0
    Y2 = 105.0

    W = Y1 + Y2 / (1.0 + r)
    assert math.isclose(W, 200.0, rel_tol=1e-12)

    C1 = W / (1.0 + beta)
    C2 = beta * (1.0 + r) * C1
    assert math.isclose(round(C1, 2), 102.04, abs_tol=1e-9)
    assert math.isclose(round(C2, 2), 102.86, abs_tol=1e-9)
    # Restrição intertemporal satisfeita
    assert math.isclose(C1 + C2 / (1.0 + r), W, rel_tol=1e-12)
    # Euler satisfeita: 1/C1 == beta * (1+r) * (1/C2)
    assert math.isclose(1.0 / C1, beta * (1.0 + r) / C2, rel_tol=1e-12)

    # Choque transitório: dY1 = +10, dY2 = 0
    dY_temp = 10.0
    dC1_temp = dY_temp / (1.0 + beta)
    pmc_temp = dC1_temp / dY_temp
    assert math.isclose(round(dC1_temp, 2), 5.10, abs_tol=1e-9)
    assert math.isclose(round(pmc_temp, 4), 0.5102, abs_tol=1e-9)

    # Choque permanente: dY1 = dY2 = +10
    dW_perm = 10.0 + 10.0 / (1.0 + r)
    dC1_perm = dW_perm / (1.0 + beta)
    pmc_perm = dC1_perm / 10.0
    assert math.isclose(round(dW_perm, 2), 19.52, abs_tol=1e-9)
    assert math.isclose(round(dC1_perm, 2), 9.96, abs_tol=1e-9)
    assert math.isclose(round(pmc_perm, 4), 0.9961, abs_tol=1e-9)


def chk_4_2():
    """Checkpoint 4.2: Custo de uso do capital de Jorgenson e K*."""
    alpha = 1.0 / 3.0
    delta = 0.07
    r_old = 0.03
    r_new = 0.06
    u_old = r_old + delta  # 0.10
    u_new = r_new + delta  # 0.13
    assert math.isclose(u_old, 0.10, rel_tol=1e-12)
    assert math.isclose(u_new, 0.13, rel_tol=1e-12)
    ratio_u = u_new / u_old
    assert math.isclose(ratio_u, 1.30, rel_tol=1e-12)
    # PMgK = alpha * A * (K/L)^(alpha - 1) = u -> K* proporcional a u^(-1/(1-alpha)) = u^(-1.5)
    ratio_K = ratio_u ** (-1.0 / (1.0 - alpha))
    pct_change_K = (ratio_K - 1.0) * 100.0
    assert math.isclose(round(ratio_K, 4), 0.6747, abs_tol=1e-9)
    assert math.isclose(round(pct_change_K, 1), -32.5, abs_tol=1e-9)


def ex_4_exercise_1():
    """Exercício 4.1 (warmup): Multiplicador sem e com tributação proporcional."""
    c = 0.80
    dG = 50.0
    # Caso A: t = 0
    k_A = 1.0 / (1.0 - c)
    dY_A = k_A * dG
    assert math.isclose(k_A, 5.0, rel_tol=1e-12)
    assert math.isclose(dY_A, 250.0, rel_tol=1e-12)
    # Caso B: t = 0.25
    t = 0.25
    k_B = 1.0 / (1.0 - c * (1.0 - t))
    dY_B = k_B * dG
    dT_B = t * dY_B
    d_bal_B = dT_B - dG
    assert math.isclose(k_B, 2.5, rel_tol=1e-12)
    assert math.isclose(dY_B, 125.0, rel_tol=1e-12)
    assert math.isclose(dT_B, 31.25, rel_tol=1e-12)
    assert math.isclose(d_bal_B, -18.75, rel_tol=1e-12)


def ex_4_exercise_2():
    """Exercício 4.2 (fading): Multiplicador do orçamento equilibrado com t > 0."""
    c = 0.80
    t = 0.20
    dG = 60.0
    dT0 = 60.0
    denom = 1.0 - c * (1.0 - t)  # 1 - 0.64 = 0.36
    assert math.isclose(denom, 0.36, rel_tol=1e-12)
    # dY = (dG - c * dT0) / denom = ((1 - c) / (1 - c(1-t))) * dG
    k_eq = (1.0 - c) / denom
    dY = k_eq * dG
    dT_total = dT0 + t * dY
    d_bal = dT_total - dG
    assert math.isclose(round(k_eq, 4), 0.5556, abs_tol=1e-9)
    assert math.isclose(dY, 100.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(round(dY, 2), 33.33, abs_tol=1e-9)
    assert math.isclose(round(dT_total, 2), 66.67, abs_tol=1e-9)
    assert math.isclose(round(d_bal, 2), 6.67, abs_tol=1e-9)


def ex_4_exercise_3():
    """Exercício 4.3 (application): Restrição de liquidez vs. consumidor irrestrito."""
    beta = 0.95
    r = 0.04
    Y1 = 50.0
    Y2 = 156.0
    W = Y1 + Y2 / (1.0 + r)
    assert math.isclose(W, 200.0, rel_tol=1e-12)

    # Consumidor irrestrito
    C1_unconst = W / (1.0 + beta)
    C2_unconst = beta * (1.0 + r) * C1_unconst
    borrow = C1_unconst - Y1
    assert math.isclose(round(C1_unconst, 2), 102.56, abs_tol=1e-9)
    assert math.isclose(round(C2_unconst, 2), 101.33, abs_tol=1e-9)
    assert math.isclose(round(borrow, 2), 52.56, abs_tol=1e-9)

    # Transferência transitória dY1 = +10
    dY1 = 10.0
    dC1_unconst = dY1 / (1.0 + beta)
    pmc_unconst = dC1_unconst / dY1
    assert math.isclose(round(dC1_unconst, 2), 5.13, abs_tol=1e-9)
    assert math.isclose(round(pmc_unconst, 4), 0.5128, abs_tol=1e-9)

    # Consumidor com restrição de liquidez (C1 <= Y1): como C1_unconst > Y1 + dY1 (102.56 > 60),
    # fica no canto antes (C1 = 50) e depois (C1 = 60) -> dC1 = 10 -> PMC = 1.00
    assert C1_unconst > Y1 + dY1
    C1_const_before = Y1
    C1_const_after = Y1 + dY1
    dC1_const = C1_const_after - C1_const_before
    assert math.isclose(dC1_const, 10.0, rel_tol=1e-12)
    assert math.isclose(dC1_const / dY1, 1.0, rel_tol=1e-12)


def ex_4_exercise_4():
    """Exercício 4.4 (proof): Verificação numérica da Equação de Euler CRRA."""
    beta = 0.96
    r = 0.05
    for gamma in [0.5, 1.0, 2.0, 4.0]:
        eis = 1.0 / gamma
        gross_growth = (beta * (1.0 + r)) ** eis
        # Checar condição de primeira ordem u'(C1) = beta * (1+r) * u'(C2)
        C1 = 100.0
        C2 = C1 * gross_growth
        u_prime_1 = C1 ** (-gamma)
        u_prime_2 = C2 ** (-gamma)
        assert math.isclose(u_prime_1, beta * (1.0 + r) * u_prime_2, rel_tol=1e-12)
    # Caso numérico ilustrativo na checagem de sanidade: gamma = 2, beta = 0.96, r = 0.05
    g_gamma2 = ((0.96 * 1.05) ** 0.5 - 1.0) * 100.0
    assert math.isclose(round(g_gamma2, 3), 0.399, abs_tol=1e-9)


def ex_4_exercise_5():
    """Exercício 4.5 (interleaved cap01 + cap03 + cap04): Poupança no curto prazo vs. Solow."""
    # Parte A (curto prazo, cap04): economia fechada sem governo (t = 0, G = T = 0),
    # C = 100 + 0.8 Y, I_bar = 200 -> Y0 = 1500, S0 = I_bar = 200.
    C0_old = 100.0
    c = 0.80
    I_bar = 200.0
    Y0 = (C0_old + I_bar) / (1.0 - c)
    assert math.isclose(Y0, 1500.0, rel_tol=1e-12)
    # Famílias reduzem consumo autônomo em 30 (C0_new = 70)
    C0_new = 70.0
    Y1 = (C0_new + I_bar) / (1.0 - c)
    S1 = Y1 - (C0_new + c * Y1)
    assert math.isclose(Y1, 1350.0, rel_tol=1e-12)
    assert math.isclose(S1, 200.0, rel_tol=1e-12)  # Paradoxo da parcimônia: S não sobe!

    # Parte B (longo prazo de Solow, cap03): y = k^(1/3), delta = 0.05, n = 0.01, g_A = 0
    alpha = 1.0 / 3.0
    delta_n = 0.06
    s_old = 0.18
    s_new = 0.24
    k_old = (s_old / delta_n) ** (1.0 / (1.0 - alpha))  # 3^(1.5)
    y_old = k_old ** alpha  # 3^(0.5)
    k_new = (s_new / delta_n) ** (1.0 / (1.0 - alpha))  # 4^(1.5) = 8
    y_new = k_new ** alpha  # 4^(0.5) = 2
    assert math.isclose(round(k_old, 4), 5.1962, abs_tol=1e-9)
    assert math.isclose(round(y_old, 4), 1.7321, abs_tol=1e-9)
    assert math.isclose(k_new, 8.0, rel_tol=1e-12)
    assert math.isclose(y_new, 2.0, rel_tol=1e-12)
    pct_y = (y_new / y_old - 1.0) * 100.0
    assert math.isclose(round(pct_y, 2), 15.47, abs_tol=1e-9)


if __name__ == "__main__":
    verify_chart_multiplier_rounds()
    ex_4_1()
    chk_4_1()
    ex_4_2()
    chk_4_2()
    ex_4_exercise_1()
    ex_4_exercise_2()
    ex_4_exercise_3()
    ex_4_exercise_4()
    ex_4_exercise_5()
    print("cap04_verify.py: ALL CHECKS PASSED")
