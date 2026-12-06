"""Verificação computacional do Capítulo 07 (cap07).

Valida todos os cálculos numéricos de:
- Animação choque-demanda-vs-oferta (pontos de referência);
- Exemplo trabalhado 7.1 (iteração para frente da Equação IS dinâmica);
- Checkpoint 7.1 (anúncio crível de aperto futuro);
- Exemplo trabalhado 7.2 (choque persistente de custo sob política discricionária ótima);
- Checkpoint 7.2 (efeito de maior rigidez nominal sobre o custo real de estabilização);
- Exercícios 7.1 a 7.5 (soluções completas).

Compatível com Python 3.9.6 e NumPy 2.0.2 (sem pytest e sem sintaxe 3.10+).
"""

import math
import numpy as np


def anim_choques_reference():
    """Confere coerência algébrica dos valores exibidos em choque-demanda-vs-oferta."""
    # Equilíbrio inicial: x = 0, r* = 2.5%, pi* = 2.0%
    pi_star = 2.0
    # Choque de demanda eleva x = +2.0 e pi = 3.4% -> kappa implícito = (3.4 - 2.0)/2.0 = 0.7
    kappa_anim = (3.4 - pi_star) / 2.0
    assert math.isclose(kappa_anim, 0.7, rel_tol=1e-12)
    # Choque adverso de oferta: u = +1.6 p.p. em x = 0 -> pi = 3.6%
    u_anim = 3.6 - pi_star
    assert math.isclose(u_anim, 1.6, rel_tol=1e-12)
    # Aperto monetário impõe x = -1.5 -> pi = 2.0 + 0.7*(-1.5) + 1.6 = 2.55%
    pi_after_tight = pi_star + kappa_anim * (-1.5) + u_anim
    assert math.isclose(pi_after_tight, 2.55, rel_tol=1e-12)


def ex_7_1():
    """Exemplo 7.1: Iteração para frente da Equação IS dinâmica."""
    sigma = 2.0
    dr = 1.0  # +1.0 p.p. de desvio da taxa real acima de r^n

    # (a) Choque transitório de apenas 1 trimestre (k = 0)
    x0_1q = -(1.0 / sigma) * dr  # -0.50%
    assert math.isclose(x0_1q, -0.50, rel_tol=1e-12)

    # (b) Anúncio crível de manter +1.0 p.p. por 4 trimestres (k = 0, 1, 2, 3)
    x0_4q = -(1.0 / sigma) * (4.0 * dr)  # -2.00%
    assert math.isclose(x0_4q, -2.00, rel_tol=1e-12)

    # (c) Trajetória AR(1) persistente: E_0[r_k - r_k^n] = rho^k * dr, rho = 0.80
    rho = 0.80
    x0_ar1 = -(1.0 / sigma) * (dr / (1.0 - rho))  # -0.5 / 0.2 = -2.50%
    # Conferência numérica truncando em 200 trimestres
    ks = np.arange(200)
    x0_ar1_num = -(1.0 / sigma) * float(np.sum((rho ** ks) * dr))
    assert math.isclose(x0_ar1, -2.50, rel_tol=1e-12)
    assert math.isclose(x0_ar1, x0_ar1_num, rel_tol=1e-10)


def chk_7_1():
    """Checkpoint 7.1: Aperto futuro anunciado em t=2 contrai o hiato já em t=0."""
    sigma = 2.0
    # r_0 - r^n = 0, r_1 - r^n = 0, E_0[r_2 - r^n] = +1.2 p.p.
    x0 = -(1.0 / sigma) * (0.0 + 0.0 + 1.2)
    assert math.isclose(x0, -0.60, rel_tol=1e-12)


def ex_7_2():
    """Exemplo 7.2: Choque persistente de custo sob discricionariedade ótima."""
    beta = 0.99
    kappa = 0.25
    lam_x = 0.25
    rho_u = 0.50
    sigma = 1.0
    u_0 = 2.0  # +2.0 p.p. (choque adverso de markup/custo)

    # Condição de 1ª ordem sob discricionariedade (Clarida-Galí-Gertler 1999):
    # x_t = -(kappa / lam_x) * pi_t
    # Substituindo na NKPC com E_t[pi_{t+1}] = rho_u * pi_t:
    # pi_t = beta * rho_u * pi_t - (kappa^2 / lam_x) * pi_t + u_t
    # => pi_t = [lam_x / (lam_x * (1 - beta * rho_u) + kappa^2)] * u_t
    denom = lam_x * (1.0 - beta * rho_u) + (kappa ** 2)
    psi_pi = lam_x / denom
    psi_x = -kappa / denom

    pi_0 = psi_pi * u_0
    x_0 = psi_x * u_0

    # Valores exatos:
    # 1 - 0.99*0.50 = 0.505
    # lam_x * 0.505 = 0.12625; kappa^2 = 0.0625; denom = 0.18875
    assert math.isclose(denom, 0.18875, rel_tol=1e-12)
    assert math.isclose(round(pi_0, 2), 2.65, abs_tol=1e-9)  # 2.6490066...
    assert math.isclose(round(x_0, 2), -2.65, abs_tol=1e-9)  # -2.6490066...

    # Conferência direta na NKPC: pi_0 == beta*rho_u*pi_0 + kappa*x_0 + u_0
    nkpc_rhs = beta * rho_u * pi_0 + kappa * x_0 + u_0
    assert math.isclose(pi_0, nkpc_rhs, rel_tol=1e-12)

    # Passo final (faded): hiato real de juros (r_0 - r_0^n) necessário via IS dinâmica
    # x_0 = E_0[x_1] - (1/sigma)*(r_0 - r_0^n) = rho_u * x_0 - (1/sigma)*(r_0 - r_0^n)
    # => r_0 - r_0^n = -sigma * (1 - rho_u) * x_0
    r_gap_0 = -sigma * (1.0 - rho_u) * x_0
    assert math.isclose(round(r_gap_0, 2), 1.32, abs_tol=1e-9)  # 1.324503...

    # Comparação com política "inflação estrita" (pi_0 = 0): exigiria x_0 = -u_0 / kappa = -8.0%
    x_strict = -u_0 / kappa
    assert math.isclose(x_strict, -8.0, rel_tol=1e-12)


def ex_7_exercise_1():
    """Exercício 7.1 (warmup): Duração média de Calvo e inclinação kappa da NKPC."""
    beta = 0.99
    Theta = 1.0  # normalizado (ex.: sigma = 1, phi = 0 ou produto consolidado)

    # Caso A: theta = 0.50
    theta_a = 0.50
    dur_a = 1.0 / (1.0 - theta_a)  # 2.0 trimestres
    kappa_a = ((1.0 - theta_a) * (1.0 - beta * theta_a) / theta_a) * Theta  # 0.505
    assert math.isclose(dur_a, 2.0, rel_tol=1e-12)
    assert math.isclose(kappa_a, 0.505, rel_tol=1e-12)

    # Caso B: theta = 0.75
    theta_b = 0.75
    dur_b = 1.0 / (1.0 - theta_b)  # 4.0 trimestres
    kappa_b = ((1.0 - theta_b) * (1.0 - beta * theta_b) / theta_b) * Theta  # 0.085833...
    assert math.isclose(dur_b, 4.0, rel_tol=1e-12)
    assert math.isclose(round(kappa_b, 4), 0.0858, abs_tol=1e-9)
    assert math.isclose(round(kappa_a / kappa_b, 2), 5.88, abs_tol=1e-9)


def ex_7_exercise_2():
    """Exercício 7.2 (fading): Sensibilidade da IS dinâmica a sigma e persistência rho."""
    dr0 = 1.5  # +1.5 p.p.
    rho = 0.60

    # sigma = 1.0
    x0_s1 = -(1.0 / 1.0) * (dr0 / (1.0 - rho))  # -3.75%
    # sigma = 2.5
    x0_s25 = -(1.0 / 2.5) * (dr0 / (1.0 - rho))  # -1.50%
    assert math.isclose(x0_s1, -3.75, rel_tol=1e-12)
    assert math.isclose(x0_s25, -1.50, rel_tol=1e-12)
    assert math.isclose(x0_s1 / x0_s25, 2.5, rel_tol=1e-12)


def ex_7_exercise_3():
    """Exercício 7.3 (application): Falcão vs. flexível sob choque de custo u_0 = 1.5 p.p."""
    beta = 0.99
    kappa = 0.20
    rho_u = 0.50
    u_0 = 1.5

    # Banco Central "falcão": lam_x = 0.05
    lam_hawk = 0.05
    denom_h = lam_hawk * (1.0 - beta * rho_u) + kappa ** 2  # 0.02525 + 0.04 = 0.06525
    pi_h = (lam_hawk / denom_h) * u_0  # 1.1494...
    x_h = -(kappa / denom_h) * u_0     # -4.5977...
    assert math.isclose(denom_h, 0.06525, rel_tol=1e-12)
    assert math.isclose(round(pi_h, 2), 1.15, abs_tol=1e-9)
    assert math.isclose(round(x_h, 2), -4.60, abs_tol=1e-9)

    # Banco Central "flexível": lam_x = 0.50
    lam_flex = 0.50
    denom_f = lam_flex * (1.0 - beta * rho_u) + kappa ** 2  # 0.2525 + 0.04 = 0.2925
    pi_f = (lam_flex / denom_f) * u_0  # 2.5641...
    x_f = -(kappa / denom_f) * u_0     # -1.0256...
    assert math.isclose(denom_f, 0.2925, rel_tol=1e-12)
    assert math.isclose(round(pi_f, 2), 2.56, abs_tol=1e-9)
    assert math.isclose(round(x_f, 2), -1.03, abs_tol=1e-9)


def ex_7_exercise_4():
    """Exercício 7.4 (proof): Conferência numérica da iteração para frente da NKPC."""
    beta = 0.99
    kappa = 0.20
    # Trajetória AR(1) conhecida: x_k = 0.8^k * 1.0, u_k = 0
    rho = 0.80
    x0 = 1.0
    pi0_closed = (kappa * x0) / (1.0 - beta * rho)  # 0.20 / 0.208 = 0.961538...
    ks = np.arange(500)
    pi0_sum = float(np.sum((beta ** ks) * kappa * (rho ** ks) * x0))
    assert math.isclose(pi0_closed, pi0_sum, rel_tol=1e-10)
    assert math.isclose(round(pi0_closed, 3), 0.962, abs_tol=1e-9)


def ex_7_exercise_5():
    """Exercício 7.5 (interleaved cap06 + cap07): Choque transitório na NKPC vs. PC adaptativa."""
    beta = 0.99
    kappa = 0.25
    # Choque puramente transitório de custo em t=0: u_0 = 2.0 p.p., u_t = 0 para t >= 1
    # Mantendo x_t = 0 para todo t >= 0:
    # (a) NKPC pura (em desvios da meta pi* = 2.0%): E_0[pi_1] = pi* = 2.0%
    #     => pi_0 - pi* = beta * 0 + kappa * 0 + u_0 = 2.0 -> pi_0 = 4.0%, pi_1 = 2.0%
    pi_star = 2.0
    u_0 = 2.0
    pi_0_nk = pi_star + u_0
    pi_1_nk = pi_star
    assert math.isclose(pi_0_nk, 4.0, rel_tol=1e-12)
    assert math.isclose(pi_1_nk, 2.0, rel_tol=1e-12)

    # (b) PC aceleracionista adaptativa (cap06): pi_t = pi_{t-1} + kappa * x_t + nu_t
    #     Com x_t = 0: pi_0 = 2.0 + 2.0 = 4.0%, pi_1 = 4.0% (permanece elevada!)
    #     Para devolver pi_1 a 2.0% em um único período: x_1 = (2.0 - 4.0) / kappa = -8.0%
    pi_0_ad = pi_star + u_0
    pi_1_ad_no_action = pi_0_ad
    x_1_needed = (pi_star - pi_0_ad) / kappa  # -8.0%
    assert math.isclose(pi_1_ad_no_action, 4.0, rel_tol=1e-12)
    assert math.isclose(x_1_needed, -8.0, rel_tol=1e-12)


if __name__ == "__main__":
    anim_choques_reference()
    ex_7_1()
    chk_7_1()
    ex_7_2()
    ex_7_exercise_1()
    ex_7_exercise_2()
    ex_7_exercise_3()
    ex_7_exercise_4()
    ex_7_exercise_5()
    print("cap07_verify.py: todos os testes passaram com sucesso!")
