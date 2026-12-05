"""Verificacao computacional de todos os exemplos, codewalk, tabelas e exercicios do cap22.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def expm_scaling_squaring(A, order=12):
    """Calcula e^A via scaling and squaring com serie de Taylor truncada."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    norm_inf = float(np.linalg.norm(A, np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm_inf / 0.5, 1.0)))))
    A_scaled = A / (2.0 ** s)

    E = np.eye(n, dtype=float)
    term = np.eye(n, dtype=float)
    for k in range(1, order + 1):
        term = (term @ A_scaled) / float(k)
        E = E + term

    for _ in range(s):
        E = E @ E
    return E


def verify_non_commuting_pitfall():
    """Contraexemplo para e^{A+B} != e^A e^B quando AB != BA."""
    A = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=float)
    B = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float)
    eA = np.eye(2) + A
    eB = np.eye(2) + B
    eA_eB = eA @ eB  # [[2, 1], [1, 1]]
    # A + B = [[0, 1], [1, 0]] -> e^{A+B} = [[cosh 1, sinh 1], [sinh 1, cosh 1]]
    e_ApB_exact = np.array(
        [[math.cosh(1.0), math.sinh(1.0)], [math.sinh(1.0), math.cosh(1.0)]],
        dtype=float,
    )
    e_ApB_num = expm_scaling_squaring(A + B)
    assert np.allclose(eA_eB, np.array([[2.0, 1.0], [1.0, 1.0]]), atol=1e-14)
    assert np.allclose(e_ApB_num, e_ApB_exact, atol=1e-12)
    assert not np.allclose(eA_eB, e_ApB_exact)
    return eA_eB, e_ApB_exact


def verify_ex_22_1_jordan_expm():
    """Exemplo 22.1: e^{At} para matriz nao diagonalizavel A = [[-1, 1], [-1, -3]] (autovalor duplo -2)."""
    A = np.array([[-1.0, 1.0], [-1.0, -3.0]], dtype=float)
    # P = [[1, 0], [-1, 1]], P^{-1} = [[1, 0], [1, 1]], P^{-1} A P = [[-2, 1], [0, -2]] = J_2(-2)
    P = np.array([[1.0, 0.0], [-1.0, 1.0]], dtype=float)
    P_inv = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=float)
    J = P_inv @ A @ P
    assert np.allclose(J, np.array([[-2.0, 1.0], [0.0, -2.0]]), atol=1e-14)

    def expAt_closed(t):
        return math.exp(-2.0 * t) * np.array(
            [[1.0 + t, t], [-t, 1.0 - t]], dtype=float
        )

    for t in [0.0, 0.5, 1.0, 2.0]:
        E_num = expm_scaling_squaring(A * t)
        E_exact = expAt_closed(t)
        assert np.allclose(E_num, E_exact, atol=1e-12)

    # Condicao inicial x(0) = [1, 3]^T -> x(t) = e^{-2t} [1 + 4t, 3 - 4t]^T
    x0 = np.array([1.0, 3.0], dtype=float)
    # Pico de x_1(t) = (1 + 4t) e^{-2t}: derivada (4 - 2 - 8t) e^{-2t} = 0 => t = 1/4 = 0.25
    t_peak = 0.25
    x_peak = expAt_closed(t_peak) @ x0
    assert math.isclose(x_peak[0], 2.0 * math.exp(-0.5), rel_tol=1e-12)
    assert math.isclose(x_peak[1], 2.0 * math.exp(-0.5), rel_tol=1e-12)
    x_t1 = expAt_closed(1.0) @ x0
    assert np.allclose(x_t1, math.exp(-2.0) * np.array([5.0, -1.0]), atol=1e-12)
    return {"x_peak": x_peak, "x_t1": x_t1}


def verify_ex_22_2_markov_3x3():
    """Exemplo 22.2: Cadeia de Markov 3x3 estritamente positiva e taxa de Perron-Frobenius."""
    # Matriz estocastica por colunas (colunas somam 1)
    P = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.2, 0.5, 0.3],
            [0.1, 0.3, 0.6],
        ],
        dtype=float,
    )
    assert np.allclose(P.sum(axis=0), np.ones(3), atol=1e-14)
    # Matriz simetrica! Logo distribuicao estacionaria eh uniforme pi* = [1/3, 1/3, 1/3]^T?
    # Melhor usar uma matriz NAO simetrica para que pi* nao seja trivial!
    P = np.array(
        [
            [0.7, 0.2, 0.2],
            [0.2, 0.6, 0.3],
            [0.1, 0.2, 0.5],
        ],
        dtype=float,
    )
    assert np.allclose(P.sum(axis=0), np.ones(3), atol=1e-14)

    # Resolvendo (P - I) pi = 0 com sum(pi) = 1:
    # Linha 1: -0.3 pi1 + 0.2 pi2 + 0.2 pi3 = 0 => -0.3 pi1 + 0.2(1 - pi1) = 0 => pi1 = 0.2/0.5 = 0.4!
    # Linha 3: 0.1 pi1 + 0.2 pi2 - 0.5 pi3 = 0 => 0.04 + 0.2(0.6 - pi3) - 0.5 pi3 = 0
    #        => 0.16 - 0.7 pi3 = 0 => pi3 = 16/70 = 8/35; pi2 = 3/5 - 8/35 = 13/35!
    pi_exact = np.array([14.0 / 35.0, 13.0 / 35.0, 8.0 / 35.0], dtype=float)
    assert np.allclose(P @ pi_exact, pi_exact, atol=1e-14)
    assert math.isclose(float(pi_exact.sum()), 1.0, rel_tol=1e-14)

    # Autovalores de P:
    # tr(P) = 1.8 -> 1 + l2 + l3 = 1.8 => l2 + l3 = 0.8
    # (1 - l) sai; vamos conferir via eigvals:
    eigs = np.sort(np.linalg.eigvals(P).real)[::-1]
    # Note que coluna 2 - coluna 3 = [0, 0.3, -0.3], e linha 1 tem 0.2 na col 2 e 0.2 na col 3!
    # Logo v = [0, 1, -1]^T -> P v = [0, 0.3, -0.3]^T = 0.3 v! Autovalor exato l3 = 0.3!
    # Portanto l2 = 0.8 - 0.3 = 0.5! Autovalores EXATOS: 1, 0.5 e 0.3!!
    assert np.allclose(eigs, np.array([1.0, 0.5, 0.3]), atol=1e-12)
    spectral_gap = 1.0 - 0.5

    # Evolucao a partir de p0 = [1, 0, 0]^T
    p0 = np.array([1.0, 0.0, 0.0], dtype=float)
    p5 = np.linalg.matrix_power(P, 5) @ p0
    p10 = np.linalg.matrix_power(P, 10) @ p0
    err0 = float(np.linalg.norm(p0 - pi_exact, 1))
    err5 = float(np.linalg.norm(p5 - pi_exact, 1))
    err10 = float(np.linalg.norm(p10 - pi_exact, 1))
    assert err10 < 1.5e-3

    # Verifica contracao de Dobrushin (delta = min P_ij = 0.1 -> 1 - 3*0.1 = 0.7)
    delta = float(np.min(P))
    assert math.isclose(delta, 0.1, rel_tol=1e-14)
    w = p0 - pi_exact
    assert float(np.linalg.norm(P @ w, 1)) <= (1.0 - 3.0 * delta) * float(np.linalg.norm(w, 1)) + 1e-14

    return {
        "pi_exact": pi_exact,
        "eigs": eigs,
        "spectral_gap": spectral_gap,
        "err0": err0,
        "err5": err5,
        "err10": err10,
        "p10": p10,
    }


def verify_codewalk_cap22():
    """Verifica o codewalk executavel do cap22."""
    # Teste 1: matriz nao normal de Jordan
    A = np.array([[-1.0, 1.0], [-1.0, -3.0]], dtype=float)
    E = expm_scaling_squaring(A)
    E_exact = math.exp(-2.0) * np.array([[2.0, 1.0], [-1.0, 0.0]], dtype=float)
    assert np.allclose(E, E_exact, atol=1e-12)

    # Teste 2: convergencia de Markov
    P = np.array(
        [[0.7, 0.2, 0.2], [0.2, 0.6, 0.3], [0.1, 0.2, 0.5]], dtype=float
    )
    p = np.array([1.0, 0.0, 0.0], dtype=float)
    for _ in range(30):
        p = P @ p
    pi_star = np.array([14.0, 13.0, 8.0], dtype=float) / 35.0
    assert np.allclose(p, pi_star, atol=1e-9)
    return float(np.linalg.norm(E - E_exact, "fro")), float(np.linalg.norm(p - pi_star, 1))


def verify_exercises_cap22():
    """Verifica todos os exercicios do cap22."""
    # Exercicio 1 (warmup): A = [[-1, -2], [2, -1]] -> e^{At} = e^{-t} [[cos 2t, -sin 2t], [sin 2t, cos 2t]]
    A1 = np.array([[-1.0, -2.0], [2.0, -1.0]], dtype=float)
    t1 = math.pi / 2.0
    E1_num = expm_scaling_squaring(A1 * t1)
    E1_exact = math.exp(-t1) * np.array([[-1.0, 0.0], [0.0, -1.0]], dtype=float)
    assert np.allclose(E1_num, E1_exact, atol=1e-12)

    # Exercicio 2 (fading): cadeia de Markov 2x2 P = [[1 - a, b], [a, 1 - b]] com a = 0.3, b = 0.2
    a, b = 0.3, 0.2
    P2 = np.array([[1.0 - a, b], [a, 1.0 - b]], dtype=float)
    pi2 = np.array([b / (a + b), a / (a + b)], dtype=float)  # [0.4, 0.6]
    lam2 = 1.0 - a - b  # 0.5
    assert np.allclose(P2 @ pi2, pi2, atol=1e-14)
    # P^k = pi * 1^T + lam2^k * (I - pi * 1^T)
    for k in [1, 4, 8]:
        Pk_exact = np.outer(pi2, np.ones(2)) + (lam2 ** k) * (np.eye(2) - np.outer(pi2, np.ones(2)))
        assert np.allclose(np.linalg.matrix_power(P2, k), Pk_exact, atol=1e-13)
    p4_from_e1 = np.linalg.matrix_power(P2, 4) @ np.array([1.0, 0.0])
    # [0.4 + 0.6*(0.5)^4, 0.6 - 0.6*(0.5)^4] = [0.4375, 0.5625]
    assert np.allclose(p4_from_e1, np.array([0.4375, 0.5625]), atol=1e-14)

    # Exercicio 3 (proof): det(e^A) = e^{tr(A)} checagem numerica em matriz nao diagonalizavel
    A3 = np.array([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, -1.0]], dtype=float)
    E3 = expm_scaling_squaring(A3)
    assert math.isclose(float(np.linalg.det(E3)), math.exp(float(np.trace(A3))), rel_tol=1e-11)

    # Exercicio 4 (interleaved): matriz antissimetrica K gerando rotacao e^{Kt} em SO(3)
    K = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float
    )
    theta = math.pi / 3.0
    R = expm_scaling_squaring(K * theta)
    R_exact = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    assert np.allclose(R, R_exact, atol=1e-12)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert math.isclose(float(np.linalg.det(R)), 1.0, rel_tol=1e-12)

    return {"E1_t_pi2_diag": -math.exp(-t1), "p4_ex2": p4_from_e1}


def main():
    eA_eB, e_ApB = verify_non_commuting_pitfall()
    ex1 = verify_ex_22_1_jordan_expm()
    ex2 = verify_ex_22_2_markov_3x3()
    cw = verify_codewalk_cap22()
    ex_res = verify_exercises_cap22()

    print("Pitfall e^A e^B =", eA_eB.tolist(), "e^{A+B} =", np.round(e_ApB, 6).tolist())
    print("Ex 22.1:", {k: np.round(v, 6).tolist() for k, v in ex1.items()})
    print("Ex 22.2: pi* =", np.round(ex2["pi_exact"], 6), "eigs =", ex2["eigs"],
          f"err0={ex2['err0']:.4f}, err5={ex2['err5']:.5f}, err10={ex2['err10']:.6f}")
    print("Codewalk errors:", cw)
    print("Exercises:", ex_res)
    print("CAP22_VERIFY_OK")


if __name__ == "__main__":
    main()
