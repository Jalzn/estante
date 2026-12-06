"""Verificação computacional do Capítulo 08 (cap08).

Valida todos os cálculos numéricos de:
- Exemplo trabalhado 8.1 (taxa nominal vs. real sob phi_pi = 1.5 e phi_pi = 0.7, alinhado à animação);
- Proposição 8.1 e Checkpoint 8.1 (estabilidade IS–MP–PC adaptativo, alinhado ao widget);
- Teorema 8.1 e Exemplo trabalhado 8.2 (matriz A_T, autovalores de Blanchard–Kahn e determinância NK);
- Exercícios 8.1 a 8.5 (soluções completas).

Compatível com Python 3.9.6 e NumPy 2.0.2 (sem pytest e sem sintaxe 3.10+).
"""

import math
import numpy as np


def nk_matrix_A_T(beta, sigma, kappa, phi_pi, phi_x):
    """Retorna a matriz A_T em [x_t, pi_t]^T = A_T * E_t[x_{t+1}, pi_{t+1}]^T."""
    omega = sigma + phi_x + kappa * phi_pi
    A_T = np.array(
        [
            [sigma / omega, (1.0 - beta * phi_pi) / omega],
            [(kappa * sigma) / omega, (beta * (sigma + phi_x) + kappa) / omega],
        ],
        dtype=float,
    )
    return A_T, omega


def ex_8_1():
    """Exemplo 8.1: Regra de Taylor ativa (phi_pi = 1.5) vs. passiva (phi_pi = 0.7)."""
    r_star = 2.0
    pi_star = 2.0
    i_eq = r_star + pi_star  # 4.0%
    pi_t = 4.0               # choque de +2.0 p.p. acima da meta
    x_t = 0.0
    phi_x = 0.5

    # Regime ativo: phi_pi = 1.5
    phi_pi_active = 1.5
    i_active = r_star + pi_star + phi_pi_active * (pi_t - pi_star) + phi_x * x_t  # 7.0%
    r_active = i_active - pi_t  # 3.0% (aproximação com pi^e = pi_t)
    di_active = i_active - i_eq  # +3.0 p.p.
    dr_active = r_active - r_star  # +1.0 p.p.
    assert math.isclose(i_active, 7.0, rel_tol=1e-12)
    assert math.isclose(r_active, 3.0, rel_tol=1e-12)
    assert math.isclose(di_active, 3.0, rel_tol=1e-12)
    assert math.isclose(dr_active, 1.0, rel_tol=1e-12)

    # Regime passivo: phi_pi = 0.7
    phi_pi_passive = 0.7
    i_passive = r_star + pi_star + phi_pi_passive * (pi_t - pi_star) + phi_x * x_t  # 5.4%
    r_passive = i_passive - pi_t  # 1.4%
    di_passive = i_passive - i_eq  # +1.4 p.p.
    dr_passive = r_passive - r_star  # -0.6 p.p.
    assert math.isclose(i_passive, 5.4, rel_tol=1e-12)
    assert math.isclose(r_passive, 1.4, rel_tol=1e-12)
    assert math.isclose(di_passive, 1.4, rel_tol=1e-12)
    assert math.isclose(dr_passive, -0.6, rel_tol=1e-12)


def prop_8_1_and_chk_8_1():
    """Proposição 8.1 e Checkpoint 8.1: Autovalor de estabilidade adaptativa."""
    sigma = 1.0
    kappa = 0.5
    phi_x = 0.5

    def lam(phi_pi):
        a = 1.0 + sigma * phi_x
        return (a + kappa * sigma) / (a + kappa * sigma * phi_pi)

    lam_15 = lam(1.5)  # 2.0 / 2.25 = 8/9 ≈ 0.8889
    lam_10 = lam(1.0)  # 2.0 / 2.00 = 1.0000
    lam_07 = lam(0.7)  # 2.0 / 1.85 = 40/37 ≈ 1.0811
    assert math.isclose(lam_15, 8.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(lam_10, 1.0, rel_tol=1e-12)
    assert math.isclose(lam_07, 40.0 / 37.0, rel_tol=1e-12)
    assert lam_15 < 1.0 and lam_07 > 1.0


def ex_8_2():
    """Exemplo 8.2: Determinância de Blanchard–Kahn no modelo NK de 3 equações."""
    beta = 0.99
    sigma = 1.0
    kappa = 0.25
    phi_x = 0.50

    # Caso (a): Taylor clássico (phi_pi = 1.5, phi_x = 0.5)
    phi_pi_a = 1.5
    A_a, omega_a = nk_matrix_A_T(beta, sigma, kappa, phi_pi_a, phi_x)
    # omega_a = 1.0 + 0.5 + 0.25*1.5 = 1.875
    assert math.isclose(omega_a, 1.875, rel_tol=1e-12)
    det_a = float(np.linalg.det(A_a))
    tr_a = float(np.trace(A_a))
    assert math.isclose(det_a, beta * sigma / omega_a, rel_tol=1e-12)
    assert math.isclose(round(det_a, 4), 0.5280, abs_tol=1e-9)
    assert math.isclose(round(tr_a, 4), 1.4587, abs_tol=1e-9)

    eigs_a = np.sort(np.real(np.linalg.eigvals(A_a)))
    # Autovalores reais de A_T: ambos estritamente dentro do círculo unitário (2/3 e 0.792)
    assert np.all(np.abs(eigs_a) < 1.0)
    assert math.isclose(float(eigs_a[0]), 2.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(float(eigs_a[1]), 0.792, rel_tol=1e-12)
    # Autovalores de M = A_T^{-1} estão ambos fora do círculo unitário (1/0.792 ≈ 1.2626 e 1.5000)
    eigs_M_a = np.sort(np.real(np.linalg.eigvals(np.linalg.inv(A_a))))
    assert np.all(np.abs(eigs_M_a) > 1.0)
    assert math.isclose(round(float(eigs_M_a[0]), 4), 1.2626, abs_tol=1e-9)
    assert math.isclose(float(eigs_M_a[1]), 1.5, rel_tol=1e-12)

    # Condição de Taylor generalizada: phi_pi + ((1-beta)/kappa)*phi_x > 1
    taylor_lhs_a = phi_pi_a + ((1.0 - beta) / kappa) * phi_x  # 1.5 + 0.02 = 1.52
    assert math.isclose(taylor_lhs_a, 1.52, rel_tol=1e-12)

    # Caso (b) — passo faded: política passiva (phi_pi = 0.7, phi_x = 0.5)
    phi_pi_b = 0.7
    A_b, omega_b = nk_matrix_A_T(beta, sigma, kappa, phi_pi_b, phi_x)
    # omega_b = 1.0 + 0.5 + 0.25*0.7 = 1.675
    assert math.isclose(omega_b, 1.675, rel_tol=1e-12)
    det_b = float(np.linalg.det(A_b))
    tr_b = float(np.trace(A_b))
    assert math.isclose(round(det_b, 4), 0.5910, abs_tol=1e-9)
    assert math.isclose(round(tr_b, 4), 1.6328, abs_tol=1e-9)
    taylor_lhs_b = phi_pi_b + ((1.0 - beta) / kappa) * phi_x  # 0.7 + 0.02 = 0.72 < 1
    assert math.isclose(taylor_lhs_b, 0.72, rel_tol=1e-12)

    eigs_b = np.sort(np.real(np.linalg.eigvals(A_b)))
    # Autovalores reais: um < 1 (≈ 0.5417), outro > 1 (≈ 1.0912) -> indeterminância!
    assert eigs_b[0] < 1.0 and eigs_b[1] > 1.0
    assert math.isclose(round(float(eigs_b[0]), 4), 0.5417, abs_tol=1e-9)
    assert math.isclose(round(float(eigs_b[1]), 4), 1.0912, abs_tol=1e-9)
    # Em M = A_T^{-1}: um autovalor está dentro do círculo unitário (≈ 0.9164 < 1) -> sunspots!
    eigs_M_b = np.sort(np.real(np.linalg.eigvals(np.linalg.inv(A_b))))
    assert eigs_M_b[0] < 1.0 and eigs_M_b[1] > 1.0
    assert math.isclose(round(float(eigs_M_b[0]), 4), 0.9164, abs_tol=1e-9)
    assert math.isclose(round(float(eigs_M_b[1]), 4), 1.8462, abs_tol=1e-9)


def ex_8_exercise_1():
    """Exercício 8.1 (warmup): Taxas nominais e reais pela Regra de Taylor de 1993."""
    r_star = 2.0
    pi_star = 2.0

    # Cenário A (superaquecimento): pi = 5.0%, x = +2.0%
    i_a = r_star + pi_star + 1.5 * (5.0 - pi_star) + 0.5 * 2.0  # 4 + 4.5 + 1.0 = 9.5%
    r_a = i_a - 5.0  # 4.5% (+2.5 p.p. acima de r*)
    assert math.isclose(i_a, 9.5, rel_tol=1e-12)
    assert math.isclose(r_a, 4.5, rel_tol=1e-12)

    # Cenário B (recessão): pi = 1.0%, x = -3.0%
    i_b = r_star + pi_star + 1.5 * (1.0 - pi_star) + 0.5 * (-3.0)  # 4 - 1.5 - 1.5 = 1.0%
    r_b = i_b - 1.0  # 0.0% (-2.0 p.p. abaixo de r*)
    assert math.isclose(i_b, 1.0, rel_tol=1e-12)
    assert math.isclose(r_b, 0.0, rel_tol=1e-12)


def ex_8_exercise_2():
    """Exercício 8.2 (fading): Autovalor adaptativo e meia-vida de um choque inflacionário."""
    sigma = 1.0
    kappa = 0.4
    phi_x = 0.5

    def lam(phi_pi):
        return (1.0 + sigma * phi_x + kappa * sigma) / (1.0 + sigma * phi_x + kappa * sigma * phi_pi)

    l_15 = lam(1.5)  # 1.9 / 2.1 ≈ 0.9048
    l_10 = lam(1.0)  # 1.0
    l_08 = lam(0.8)  # 1.9 / 1.82 ≈ 1.0440
    assert math.isclose(l_15, 1.9 / 2.1, rel_tol=1e-12)
    assert math.isclose(l_10, 1.0, rel_tol=1e-12)
    assert math.isclose(l_08, 1.9 / 1.82, rel_tol=1e-12)
    assert math.isclose(round(l_15, 4), 0.9048, abs_tol=1e-9)
    assert math.isclose(round(l_08, 4), 1.0440, abs_tol=1e-9)

    # Meia-vida sob phi_pi = 1.5: t_1/2 = ln(0.5) / ln(l_15) ≈ 6.93 períodos
    t_half = math.log(0.5) / math.log(l_15)
    assert math.isclose(round(t_half, 2), 6.93, abs_tol=1e-9)


def ex_8_exercise_3():
    """Exercício 8.3 (application): Erro de medição em tempo real de x_t e r*."""
    # Verdade: r* = 2.5%, x_t = +2.0%, pi_t = 3.0%, pi* = 2.0%, phi_pi = 1.5, phi_x = 0.5
    i_true = 2.5 + 2.0 + 1.5 * (3.0 - 2.0) + 0.5 * 2.0  # 4.5 + 1.5 + 1.0 = 7.0%
    # Estimativa errada do BC: r*_hat = 1.5% (-1.0 p.p.), x_hat = 0.0% (-2.0 p.p.)
    i_mistake = 1.5 + 2.0 + 1.5 * (3.0 - 2.0) + 0.5 * 0.0  # 3.5 + 1.5 + 0 = 5.0%
    bias = i_mistake - i_true  # -2.0 p.p. (política excessivamente frouxa!)
    r_mistake = i_mistake - 3.0  # 2.0%, que está -0.5 p.p. ABAIXO do verdadeiro r* = 2.5%!
    assert math.isclose(i_true, 7.0, rel_tol=1e-12)
    assert math.isclose(i_mistake, 5.0, rel_tol=1e-12)
    assert math.isclose(bias, -2.0, rel_tol=1e-12)
    assert math.isclose(r_mistake, 2.0, rel_tol=1e-12)
    assert r_mistake < 2.5


def ex_8_exercise_4():
    """Exercício 8.4 (proof): Verificação numérica da fronteira de determinância NK."""
    beta = 0.99
    sigma = 1.0
    kappa = 0.15

    # Se phi_pi = 0, quanto phi_x seria necessário para determinância?
    # ((1 - beta) / kappa) * phi_x > 1 => phi_x > kappa / (1 - beta) = 0.15 / 0.01 = 15.0!
    phi_x_min = kappa / (1.0 - beta)
    assert math.isclose(phi_x_min, 15.0, rel_tol=1e-12)

    # Testa logo abaixo (phi_x = 14.5) e logo acima (phi_x = 15.5) com phi_pi = 0
    A_below, _ = nk_matrix_A_T(beta, sigma, kappa, 0.0, 14.5)
    A_above, _ = nk_matrix_A_T(beta, sigma, kappa, 0.0, 15.5)
    assert float(np.max(np.abs(np.linalg.eigvals(A_below)))) > 1.0
    assert float(np.max(np.abs(np.linalg.eigvals(A_above)))) < 1.0


def ex_8_exercise_5():
    """Exercício 8.5 (interleaved cap06/cap07 + cap08): Rigidez de Calvo e fronteira de Taylor."""
    beta = 0.99
    phi_x = 0.50

    # Economia 1: kappa_1 = 0.20 -> limiar phi_pi_min = 1 - ((1-beta)/kappa_1)*phi_x
    kappa_1 = 0.20
    phi_pi_min_1 = 1.0 - ((1.0 - beta) / kappa_1) * phi_x  # 1 - 0.025 = 0.975
    # Economia 2 (preços mais rígidos): kappa_2 = 0.10 (metade)
    kappa_2 = 0.10
    phi_pi_min_2 = 1.0 - ((1.0 - beta) / kappa_2) * phi_x  # 1 - 0.050 = 0.950
    assert math.isclose(phi_pi_min_1, 0.975, rel_tol=1e-12)
    assert math.isclose(phi_pi_min_2, 0.950, rel_tol=1e-12)

    # Custo em produto (recessão) para anular choque u_0 = 1.0 p.p. na NKPC (pi_0 = 0):
    x_cost_1 = -1.0 / kappa_1  # -5.0%
    x_cost_2 = -1.0 / kappa_2  # -10.0% (dobra o custo real!)
    assert math.isclose(x_cost_1, -5.0, rel_tol=1e-12)
    assert math.isclose(x_cost_2, -10.0, rel_tol=1e-12)


if __name__ == "__main__":
    ex_8_1()
    prop_8_1_and_chk_8_1()
    ex_8_2()
    ex_8_exercise_1()
    ex_8_exercise_2()
    ex_8_exercise_3()
    ex_8_exercise_4()
    ex_8_exercise_5()
    print("cap08_verify.py: todos os testes passaram com sucesso!")
