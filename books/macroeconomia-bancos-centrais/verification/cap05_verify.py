"""Verificação computacional do Capítulo 05 (cap05).

Valida todos os cálculos numéricos de:
- Exemplo trabalhado 5.1 (derivação da curva IS em nível e em hiato);
- Exemplo trabalhado 5.2 (expansão fiscal e crowding out sob MP horizontal vs. inclinada);
- Exercícios 5.1 a 5.5 (soluções completas).

Compatível com Python 3.9.6 e NumPy 2.0.2 (sem pytest e sem sintaxe 3.10+).
"""

import math
import numpy as np


def ex_5_1():
    """Exemplo 5.1: Derivação da curva IS em nível e em hiato do produto."""
    C0 = 200.0
    c = 0.75
    T0 = 40.0
    t = 0.20
    I_bar = 310.0
    b = 1000.0
    G_bar = 200.0
    Y_star = 1600.0

    k_G = 1.0 / (1.0 - c * (1.0 - t))
    assert math.isclose(k_G, 2.5, rel_tol=1e-12)

    A_bar = C0 - c * T0 + I_bar + G_bar
    assert math.isclose(A_bar, 680.0, rel_tol=1e-12)

    intercept = k_G * A_bar
    slope_r = k_G * b
    assert math.isclose(intercept, 1700.0, rel_tol=1e-12)
    assert math.isclose(slope_r, 2500.0, rel_tol=1e-12)

    # Taxa real neutra r* que gera Y = Y*
    r_star = (intercept - Y_star) / slope_r
    assert math.isclose(r_star, 0.04, rel_tol=1e-12)

    # Sensibilidade do hiato sigma = (k_G * b) / Y*
    sigma = slope_r / Y_star
    assert math.isclose(sigma, 1.5625, rel_tol=1e-12)

    # Verificação em r = 0.06 (6%)
    r_high = 0.06
    Y_high = intercept - slope_r * r_high
    x_high = (Y_high - Y_star) / Y_star
    x_formula = -sigma * (r_high - r_star)
    assert math.isclose(Y_high, 1550.0, rel_tol=1e-12)
    assert math.isclose(x_high, -0.03125, rel_tol=1e-12)
    assert math.isclose(x_formula, x_high, rel_tol=1e-12)


def ex_5_2():
    """Exemplo 5.2: Expansão fiscal e crowding out sob MP horizontal vs. inclinada."""
    k_G = 2.5
    b = 1000.0
    Y_star = 1600.0
    r_star = 0.04
    sigma = 1.5625
    dG = 32.0

    # Choque de demanda em proporção do PIB potencial
    eps_d = (k_G * dG) / Y_star
    assert math.isclose(eps_d, 0.05, rel_tol=1e-12)

    # Cenário A: MP horizontal (lambda = 0)
    x_A = eps_d
    dY_A = x_A * Y_star
    dr_A = 0.0
    dI_A = -b * dr_A
    mult_A = dY_A / dG
    assert math.isclose(x_A, 0.05, rel_tol=1e-12)
    assert math.isclose(dY_A, 80.0, rel_tol=1e-12)
    assert math.isclose(dI_A, 0.0, abs_tol=1e-12)
    assert math.isclose(mult_A, 2.5, rel_tol=1e-12)

    # Cenário B: MP inclinada (lambda = 0.4)
    lam = 0.40
    denom = 1.0 + sigma * lam
    assert math.isclose(denom, 1.625, rel_tol=1e-12)

    x_B = eps_d / denom
    dY_B = x_B * Y_star
    dr_B = lam * x_B
    r_B = r_star + dr_B
    dI_B = -b * dr_B
    mult_B = dY_B / dG

    assert math.isclose(round(x_B * 100.0, 2), 3.08, abs_tol=1e-9)
    assert math.isclose(round(dY_B, 2), 49.23, abs_tol=1e-9)
    assert math.isclose(round(dr_B * 100.0, 2), 1.23, abs_tol=1e-9)
    assert math.isclose(round(r_B * 100.0, 2), 5.23, abs_tol=1e-9)
    assert math.isclose(round(dI_B, 2), -12.31, abs_tol=1e-9)
    assert math.isclose(round(mult_B, 2), 1.54, abs_tol=1e-9)

    # Verificação independente via curva IS em nível: dY_B == k_G * (dG + dI_B)
    assert math.isclose(dY_B, k_G * (dG + dI_B), rel_tol=1e-12)


def ex_5_exercise_1():
    """Exercício 5.1 (warmup): Curva IS em nível, taxa neutra r* e forma em hiato."""
    C0 = 150.0
    c = 0.80
    T0 = 50.0
    t = 0.25
    I_bar = 290.0
    b = 1200.0
    G_bar = 200.0
    Y_star = 1400.0

    k_G = 1.0 / (1.0 - c * (1.0 - t))
    assert math.isclose(k_G, 2.5, rel_tol=1e-12)

    A_bar = C0 - c * T0 + I_bar + G_bar
    assert math.isclose(A_bar, 600.0, rel_tol=1e-12)

    intercept = k_G * A_bar  # 1500
    slope_r = k_G * b        # 3000
    assert math.isclose(intercept, 1500.0, rel_tol=1e-12)
    assert math.isclose(slope_r, 3000.0, rel_tol=1e-12)

    r_star = (intercept - Y_star) / slope_r
    sigma = slope_r / Y_star
    assert math.isclose(round(r_star * 100.0, 2), 3.33, abs_tol=1e-9)
    assert math.isclose(round(sigma, 4), 2.1429, abs_tol=1e-9)

    # Produto quando r = 0.05 (5%)
    Y_5 = intercept - slope_r * 0.05
    x_5 = (Y_5 - Y_star) / Y_star
    assert math.isclose(Y_5, 1350.0, rel_tol=1e-12)
    assert math.isclose(round(x_5 * 100.0, 2), -3.57, abs_tol=1e-9)


def ex_5_exercise_2():
    """Exercício 5.2 (fading): Choque negativo de investimento e reação do BC."""
    Y_star = 2000.0
    k_G = 2.0
    b = 1500.0
    r_star = 0.03
    sigma = (k_G * b) / Y_star  # 1.5
    assert math.isclose(sigma, 1.5, rel_tol=1e-12)

    dI_bar = -40.0
    eps_d = (k_G * dI_bar) / Y_star  # -0.04 (-4%)
    assert math.isclose(eps_d, -0.04, rel_tol=1e-12)

    # Com MP inclinada: r = r* + 0.5 x
    lam = 0.5
    x_eq = eps_d / (1.0 + sigma * lam)  # -0.04 / 1.75
    dr_eq = lam * x_eq
    r_eq = r_star + dr_eq
    dY_eq = x_eq * Y_star
    assert math.isclose(round(x_eq * 100.0, 2), -2.29, abs_tol=1e-9)
    assert math.isclose(round(dr_eq * 100.0, 2), -1.14, abs_tol=1e-9)
    assert math.isclose(round(r_eq * 100.0, 2), 1.86, abs_tol=1e-9)
    assert math.isclose(round(dY_eq, 2), -45.71, abs_tol=1e-9)

    # Corte de juros necessário para zerar integralmente o hiato (x = 0)
    dr_zero = eps_d / sigma  # -0.04 / 1.5 = -0.026667 (-2.67 p.p.)
    r_zero = r_star + dr_zero
    assert math.isclose(round(dr_zero * 100.0, 2), -2.67, abs_tol=1e-9)
    assert math.isclose(round(r_zero * 100.0, 2), 0.33, abs_tol=1e-9)


def ex_5_exercise_3():
    """Exercício 5.3 (application): Neutralização de expansão fiscal e relação de Fisher."""
    sigma = 1.5
    eps_d = 0.03
    r_star = 0.025  # 2.5%
    pi_e = 0.03     # 3.0%

    # Para zerar x = -sigma * (r - r*) + eps_d = 0 -> dr = eps_d / sigma
    dr = eps_d / sigma
    r_new = r_star + dr
    assert math.isclose(dr, 0.02, rel_tol=1e-12)
    assert math.isclose(r_new, 0.045, rel_tol=1e-12)

    # Taxa nominal pela aproximação de Fisher e pela relação exata
    i_approx_old = r_star + pi_e
    i_approx_new = r_new + pi_e
    i_exact_old = (1.0 + r_star) * (1.0 + pi_e) - 1.0
    i_exact_new = (1.0 + r_new) * (1.0 + pi_e) - 1.0
    di_exact = i_exact_new - i_exact_old

    assert math.isclose(i_approx_old, 0.055, rel_tol=1e-12)
    assert math.isclose(i_approx_new, 0.075, rel_tol=1e-12)
    assert math.isclose(round(i_exact_old * 100.0, 3), 5.575, abs_tol=1e-9)
    assert math.isclose(round(i_exact_new * 100.0, 3), 7.635, abs_tol=1e-9)
    assert math.isclose(round(di_exact * 100.0, 2), 2.06, abs_tol=1e-9)


def ex_5_exercise_5():
    """Exercício 5.5 (interleaved cap02 + cap04 + cap05): Erro de projeção do multiplicador."""
    k_G_static = 2.0
    sigma = 1.2
    lam = 0.6
    damping = 1.0 / (1.0 + sigma * lam)
    k_G_effective = k_G_static * damping
    overestimate_pct = (k_G_static / k_G_effective - 1.0) * 100.0

    assert math.isclose(1.0 + sigma * lam, 1.72, rel_tol=1e-12)
    assert math.isclose(round(damping, 4), 0.5814, abs_tol=1e-9)
    assert math.isclose(round(k_G_effective, 2), 1.16, abs_tol=1e-9)
    assert math.isclose(round(overestimate_pct, 1), 72.0, abs_tol=1e-9)

    # Verificação com sistema linear matricial NumPy (IS e MP em desvios)
    # x + sigma * dr = eps_d  e  -lam * x + dr = 0
    A_mat = np.array([[1.0, sigma], [-lam, 1.0]])
    eps_d = 0.04  # exemplo: k_G * dG / Y* = 0.04
    sol = np.linalg.solve(A_mat, np.array([eps_d, 0.0]))
    assert math.isclose(float(sol[0]), eps_d * damping, rel_tol=1e-12)
    assert math.isclose(float(sol[1]), lam * eps_d * damping, rel_tol=1e-12)


if __name__ == "__main__":
    ex_5_1()
    ex_5_2()
    ex_5_exercise_1()
    ex_5_exercise_2()
    ex_5_exercise_3()
    ex_5_exercise_5()
    print("cap05_verify.py: ALL CHECKS PASSED")
