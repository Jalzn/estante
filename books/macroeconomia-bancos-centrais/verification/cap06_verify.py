"""Verificação computacional do Capítulo 06 (cap06).

Valida todos os cálculos numéricos de:
- Exemplo trabalhado 6.1 (WS–PS, NAIRU e Lei de Okun);
- Checkpoint 6.1 (choque transitório de oferta sob expectativas ancoradas vs. adaptativas);
- Exemplo trabalhado 6.2 (desinflação, taxa de sacrifício e ancoragem parcial);
- Exercícios 6.1 a 6.5 (soluções completas).

Compatível com Python 3.9.6 e NumPy 2.0.2 (sem pytest e sem sintaxe 3.10+).
"""

import math
import numpy as np


def ex_6_1():
    """Exemplo 6.1: Fixação de salários e preços (WS–PS), NAIRU e Lei de Okun."""
    # F(u, z) = 1 + z - gamma_u * u, W/P = 1 / (1 + mu)
    z = 0.04
    gamma_u = 4.0
    mu = 0.25
    w_ps = 1.0 / (1.0 + mu)
    assert math.isclose(w_ps, 0.80, rel_tol=1e-12)

    u_star = (1.0 + z - w_ps) / gamma_u
    assert math.isclose(u_star, 0.06, rel_tol=1e-12)

    # Aumento de markup para mu' = 0.28
    mu_new = 0.28
    w_ps_new = 1.0 / (1.0 + mu_new)
    u_star_new = (1.0 + z - w_ps_new) / gamma_u
    assert math.isclose(w_ps_new, 0.78125, rel_tol=1e-12)
    assert math.isclose(round(u_star_new * 100.0, 2), 6.47, abs_tol=1e-9)

    # Lei de Okun com omega = 0.5 e hiato x = -3.0% (sobre u* inicial = 6.0%)
    omega = 0.5
    x = -0.03
    u_curr = u_star - omega * x
    assert math.isclose(u_curr, 0.075, rel_tol=1e-12)


def chk_6_1():
    """Checkpoint 6.1: Choque transitório de oferta sob ancoragem vs. adaptativas."""
    pi_star = 3.0
    pi_0 = 3.0
    nu_1 = 2.0
    nu_2 = 0.0
    # x_1 = x_2 = 0
    # Regime 1: expectativas ancoradas (pi_t^e = pi*)
    pi_1_anc = pi_star + nu_1
    pi_2_anc = pi_star + nu_2
    assert math.isclose(pi_1_anc, 5.0, rel_tol=1e-12)
    assert math.isclose(pi_2_anc, 3.0, rel_tol=1e-12)

    # Regime 2: expectativas adaptativas (pi_t^e = pi_{t-1})
    pi_1_ada = pi_0 + nu_1
    pi_2_ada = pi_1_ada + nu_2
    assert math.isclose(pi_1_ada, 5.0, rel_tol=1e-12)
    assert math.isclose(pi_2_ada, 5.0, rel_tol=1e-12)


def ex_6_2():
    """Exemplo 6.2: Desinflação gradual, taxa de sacrifício e ancoragem parcial."""
    pi_0 = 8.0
    pi_star = 3.0
    kappa = 0.5
    omega = 0.5
    alpha_p = kappa / omega  # 1.0
    assert math.isclose(alpha_p, 1.0, rel_tol=1e-12)

    # Taxas de sacrifício sob expectativas adaptativas
    ts_x = 1.0 / kappa    # 2.0 pontos de PIB-ano por 1 p.p. de inflação
    ts_u = 1.0 / alpha_p  # 1.0 ponto-ano de desemprego por 1 p.p. de inflação
    delta_pi_target = pi_0 - pi_star  # 5.0 p.p.
    cum_x = ts_x * delta_pi_target    # 10.0% de PIB-ano
    cum_u = ts_u * delta_pi_target    # 5.0 pontos-ano de desemprego
    assert math.isclose(ts_x, 2.0, rel_tol=1e-12)
    assert math.isclose(ts_u, 1.0, rel_tol=1e-12)
    assert math.isclose(cum_x, 10.0, rel_tol=1e-12)
    assert math.isclose(cum_u, 5.0, rel_tol=1e-12)

    # Trajetória gradual em 4 anos com x_t = -2.5% ao ano
    pi_path = [pi_0]
    for _ in range(4):
        pi_next = pi_path[-1] + kappa * (-2.5)
        pi_path.append(pi_next)
    assert np.allclose(pi_path, [8.0, 6.75, 5.50, 4.25, 3.00], atol=1e-12)

    # Passo final (faded): ancoragem parcial pi_1^e = 0.5 * pi* + 0.5 * pi_0
    pi_1_e_partial = 0.5 * pi_star + 0.5 * pi_0  # 5.5%
    pi_1_partial = pi_1_e_partial + kappa * (-2.5)  # 4.25%
    drop_partial = pi_0 - pi_1_partial              # 3.75 p.p.
    drop_adapt = pi_0 - pi_path[1]                  # 1.25 p.p.
    assert math.isclose(pi_1_e_partial, 5.5, rel_tol=1e-12)
    assert math.isclose(pi_1_partial, 4.25, rel_tol=1e-12)
    assert math.isclose(drop_partial / drop_adapt, 3.0, rel_tol=1e-12)


def ex_6_exercise_1():
    """Exercício 6.1 (warmup): NAIRU, Lei de Okun e inflação de curto prazo."""
    z = 0.01
    gamma_u = 3.0
    mu = 0.25
    w_ps = 1.0 / (1.0 + mu)  # 0.80
    u_star = (1.0 + z - w_ps) / gamma_u  # 0.21 / 3 = 0.07 (7.0%)
    assert math.isclose(u_star, 0.07, rel_tol=1e-12)

    omega = 0.4
    kappa = 0.4
    x_t = 2.5   # +2.5%
    pi_e = 4.0  # 4.0%
    u_t = u_star * 100.0 - omega * x_t  # 7.0 - 1.0 = 6.0%
    pi_t = pi_e + kappa * x_t           # 4.0 + 1.0 = 5.0%
    assert math.isclose(u_t, 6.0, rel_tol=1e-12)
    assert math.isclose(pi_t, 5.0, rel_tol=1e-12)


def ex_6_exercise_2():
    """Exercício 6.2 (fading): Desinflação de 9% para 3% em 3 anos sob adaptativas."""
    pi_0 = 9.0
    pi_star = 3.0
    kappa = 0.6
    delta_pi = pi_0 - pi_star  # 6.0 p.p.
    ts_x = 1.0 / kappa         # 1.6667
    cum_x = delta_pi / kappa   # 10.0% PIB-ano
    x_per_year = -cum_x / 3.0  # -3.3333% ao ano

    assert math.isclose(round(ts_x, 2), 1.67, abs_tol=1e-9)
    assert math.isclose(cum_x, 10.0, rel_tol=1e-12)
    assert math.isclose(round(x_per_year, 2), -3.33, abs_tol=1e-9)

    pi_path = [pi_0]
    for _ in range(3):
        pi_path.append(pi_path[-1] + kappa * x_per_year)
    assert np.allclose(pi_path, [9.0, 7.0, 5.0, 3.0], atol=1e-12)


def ex_6_exercise_3():
    """Exercício 6.3 (application): Estagflação e dilema diante de choque adverso de oferta."""
    pi_0 = 2.0
    pi_star = 2.0
    kappa = 0.5
    omega = 0.5
    nu_1 = 3.0

    # Opção A: acomodar (x_1 = 0)
    pi_1_accom = pi_0 + nu_1  # 5.0%
    assert math.isclose(pi_1_accom, 5.0, rel_tol=1e-12)
    # Em t = 2 (nu_2 = 0, x_2 = 0): ancoradas -> 2.0%; adaptativas -> 5.0%
    assert math.isclose(pi_star + 0.0, 2.0, rel_tol=1e-12)
    assert math.isclose(pi_1_accom + 0.0, 5.0, rel_tol=1e-12)

    # Opção B: neutralizar integralmente a inflação em t = 1 (pi_1 = 2.0%)
    # 2.0 = 2.0 + 0.5 * x_1 + 3.0 -> x_1 = -6.0%
    x_1_tight = -nu_1 / kappa
    du_1_tight = -omega * x_1_tight  # +3.0 p.p. de desemprego acima de u*
    assert math.isclose(x_1_tight, -6.0, rel_tol=1e-12)
    assert math.isclose(du_1_tight, 3.0, rel_tol=1e-12)


def ex_6_exercise_4():
    """Exercício 6.4 (proof): Verificação da espiral inflacionária sob u_t = u* - du."""
    pi_0 = 2.0
    alpha_p = 0.8
    du = 1.5  # manter desemprego 1.5 p.p. abaixo de u*
    pi = pi_0
    for t in range(1, 11):
        pi = pi + alpha_p * du
        assert math.isclose(pi, pi_0 + t * alpha_p * du, rel_tol=1e-12)
    assert math.isclose(pi, 14.0, rel_tol=1e-12)


def ex_6_exercise_5():
    """Exercício 6.5 (interleaved cap05 + cap06): Equilíbrio IS–MP + Curva de Phillips."""
    sigma = 1.5
    lam = 0.5
    kappa = 0.4
    omega = 0.5
    pi_star = 3.0
    eps_d = 3.5  # +3.5% do PIB potencial

    # Passo 1: Equilíbrio IS–MP com r - r* = lam * x
    denom = 1.0 + sigma * lam  # 1.75
    x_1 = eps_d / denom        # 3.5 / 1.75 = 2.0%
    dr_1 = lam * x_1           # 1.0 p.p.
    du_1 = -omega * x_1        # -1.0 p.p.
    pi_1 = pi_star + kappa * x_1  # 3.0 + 0.8 = 3.8%

    assert math.isclose(denom, 1.75, rel_tol=1e-12)
    assert math.isclose(x_1, 2.0, rel_tol=1e-12)
    assert math.isclose(dr_1, 1.0, rel_tol=1e-12)
    assert math.isclose(du_1, -1.0, rel_tol=1e-12)
    assert math.isclose(pi_1, 3.8, rel_tol=1e-12)

    # Passo 2: Aumento total de juros necessário para manter pi_1 = pi* (ou seja, x_1 = 0)
    dr_total_zero = eps_d / sigma  # 3.5 / 1.5 = 2.3333 p.p.
    dr_extra = dr_total_zero - dr_1  # 1.3333 p.p. além da regra MP original
    assert math.isclose(round(dr_total_zero, 2), 2.33, abs_tol=1e-9)
    assert math.isclose(round(dr_extra, 2), 1.33, abs_tol=1e-9)


if __name__ == "__main__":
    ex_6_1()
    chk_6_1()
    ex_6_2()
    ex_6_exercise_1()
    ex_6_exercise_2()
    ex_6_exercise_3()
    ex_6_exercise_4()
    ex_6_exercise_5()
    print("cap06_verify.py: ALL CHECKS PASSED")
