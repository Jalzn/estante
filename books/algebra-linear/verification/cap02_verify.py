"""Verificacao computacional de todos os exemplos, checkpoints, codewalk e exercicios do cap02.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import numpy as np


def lu_no_pivot(A):
    """Fatoracao A = LU sem pivoteamento (para demonstracao didatica)."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    L = np.eye(n, dtype=float)
    U = A.copy()
    for k in range(n - 1):
        pivot = U[k, k]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / pivot
            U[i, k:] = U[i, k:] - L[i, k] * U[k, k:]
    return L, U


def lu_partial_pivot(A):
    """Fatoracao PA = LU com pivoteamento parcial do zero."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    U = A.copy()
    L = np.eye(n, dtype=float)
    P = np.eye(n, dtype=float)
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if p != k:
            U[[k, p], :] = U[[p, k], :]
            P[[k, p], :] = P[[p, k], :]
            if k > 0:
                L[[k, p], :k] = L[[p, k], :k]
        if abs(U[k, k]) == 0.0:
            continue
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] = U[i, k:] - L[i, k] * U[k, k:]
    return P, L, U


def forward_substitution(L, b):
    """Resolve L c = b com L triangular inferior."""
    n = L.shape[0]
    c = np.zeros(n, dtype=float)
    for i in range(n):
        c[i] = (b[i] - np.dot(L[i, :i], c[:i])) / L[i, i]
    return c


def backward_substitution(U, c):
    """Resolve U x = c com U triangular superior."""
    n = U.shape[0]
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - np.dot(U[i, i + 1 :], x[i + 1 :])) / U[i, i]
    return x


def solve_pa_lu(P, L, U, b):
    """Resolve Ax = b a partir da fatoracao PA = LU."""
    c = forward_substitution(L, P @ b)
    return backward_substitution(U, c)


def verify_worked_example_2_1():
    """Exemplo 2.1: Eliminacao gaussiana, matrizes elementares, A = LU e A = LDU."""
    A = np.array([[2.0, 1.0, 1.0], [4.0, -6.0, 0.0], [-2.0, 7.0, 2.0]])
    b = np.array([5.0, -2.0, 9.0])

    E21 = np.array([[1.0, 0.0, 0.0], [-2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    E31 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    E32 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]])

    U_expected = np.array([[2.0, 1.0, 1.0], [0.0, -8.0, -2.0], [0.0, 0.0, 1.0]])
    L_expected = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [-1.0, -1.0, 1.0]])

    assert np.allclose(E32 @ E31 @ E21 @ A, U_expected)
    L_from_inv = np.linalg.inv(E21) @ np.linalg.inv(E31) @ np.linalg.inv(E32)
    assert np.allclose(L_from_inv, L_expected)
    assert np.allclose(L_expected @ U_expected, A)

    # Fatoracao LDU
    D = np.diag([2.0, -8.0, 1.0])
    U_tilde = np.array([[1.0, 0.5, 0.5], [0.0, 1.0, 0.25], [0.0, 0.0, 1.0]])
    assert np.allclose(L_expected @ D @ U_tilde, A)

    # Substituicao direta e retroativa
    c = forward_substitution(L_expected, b)
    assert np.allclose(c, np.array([5.0, -12.0, 2.0]))
    x = backward_substitution(U_expected, c)
    assert np.allclose(x, np.array([1.0, 1.0, 2.0]))
    assert np.allclose(A @ x, b)
    print("[OK] verify_worked_example_2_1")


def verify_worked_example_2_2():
    """Exemplo 2.2: Instabilidade de pivo pequeno (1e-17) e PA = LU com duas trocas."""
    # Parte A: sistema 2x2 com pivo 1e-17 em IEEE-754 float64
    eps = 1e-17
    A_eps = np.array([[eps, 1.0], [1.0, 1.0]], dtype=float)
    b_eps = np.array([1.0, 2.0], dtype=float)
    x_exact = np.array([1.0 / (1.0 - eps), (1.0 - 2.0 * eps) / (1.0 - eps)])

    L_no, U_no = lu_no_pivot(A_eps)
    x_no = backward_substitution(U_no, forward_substitution(L_no, b_eps))
    assert np.isclose(x_no[0], 0.0, atol=1e-15)
    assert np.isclose(x_no[1], 1.0, atol=1e-15)
    rel_err_no = np.linalg.norm(x_no - x_exact) / np.linalg.norm(x_exact)
    assert np.isclose(rel_err_no, 1.0 / np.sqrt(2.0), rtol=1e-6)

    P_p, L_p, U_p = lu_partial_pivot(A_eps)
    x_p = solve_pa_lu(P_p, L_p, U_p, b_eps)
    assert np.allclose(x_p, np.array([1.0, 1.0]), atol=1e-15)
    assert np.linalg.norm(P_p @ A_eps - L_p @ U_p, ord="fro") < 1e-15

    # Parte B: matriz 3x3 com duas permutacoes e troca de multiplicadores em L
    B = np.array([[1.0, 2.0, 3.0], [4.0, 8.0, 5.0], [2.0, 7.0, 4.0]])
    P, L, U = lu_partial_pivot(B)

    P_expected = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    L_expected = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.25, 0.0, 1.0]])
    U_expected = np.array([[4.0, 8.0, 5.0], [0.0, 3.0, 1.5], [0.0, 0.0, 1.75]])

    assert np.allclose(P, P_expected)
    assert np.allclose(L, L_expected)
    assert np.allclose(U, U_expected)
    assert np.allclose(P @ B, L @ U)
    assert np.linalg.norm(P @ B - L @ U, ord="fro") < 1e-15
    print("[OK] verify_worked_example_2_2")


def verify_checkpoints():
    """Checkpoints 2.1 e 2.2."""
    # Checkpoint 2.1: E32 E21 vs E21^{-1} E32^{-1} com l21 = 2, l31 = 0, l32 = 3
    E21 = np.array([[1.0, 0.0, 0.0], [-2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    E32 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -3.0, 1.0]])
    E_prod = E32 @ E21
    assert np.isclose(E_prod[2, 0], 6.0)
    L_prod = np.linalg.inv(E21) @ np.linalg.inv(E32)
    assert np.isclose(L_prod[2, 0], 0.0)
    assert np.isclose(L_prod[1, 0], 2.0)
    assert np.isclose(L_prod[2, 1], 3.0)

    # Checkpoint 2.2: FLOPs para n = 1000, m = 50 lados direitos
    n = 1000
    m = 50
    flops_lu_reuse = (2.0 / 3.0) * (n ** 3) + m * 2.0 * (n ** 2)
    flops_inv_reuse = 2.0 * (n ** 3) + m * 2.0 * (n ** 2)
    flops_naive = m * (2.0 / 3.0) * (n ** 3)
    assert np.isclose(flops_lu_reuse / 1e6, 766.6666667, rtol=1e-4)
    assert np.isclose(flops_inv_reuse / 1e6, 2100.0, rtol=1e-4)
    assert np.isclose(flops_naive / 1e9, 33.3333333, rtol=1e-4)
    assert flops_lu_reuse < flops_inv_reuse < flops_naive
    print("[OK] verify_checkpoints")


def verify_exercise_1():
    """Exercicio 1: Eliminacao, Gauss-Jordan (inversa) e A = LU em 3x3."""
    A = np.array([[1.0, 2.0, 0.0], [3.0, 7.0, 2.0], [-2.0, -5.0, 1.0]])
    L, U = lu_no_pivot(A)
    L_exp = np.array([[1.0, 0.0, 0.0], [3.0, 1.0, 0.0], [-2.0, -1.0, 1.0]])
    U_exp = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 2.0], [0.0, 0.0, 3.0]])
    assert np.allclose(L, L_exp)
    assert np.allclose(U, U_exp)
    assert np.allclose(L @ U, A)

    A_inv_exp = (1.0 / 3.0) * np.array(
        [[17.0, -2.0, 4.0], [-7.0, 1.0, -2.0], [-1.0, 1.0, 1.0]]
    )
    assert np.allclose(A @ A_inv_exp, np.eye(3))
    assert np.allclose(A_inv_exp @ A, np.eye(3))
    print("[OK] verify_exercise_1")


def verify_exercise_2():
    """Exercicio 2 (fading): PA = LU, LDU e resolucao para dois lados direitos."""
    A = np.array([[0.0, 1.0, 4.0], [2.0, 4.0, -2.0], [1.0, 5.0, 5.0]])
    P, L, U = lu_partial_pivot(A)
    P_exp = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    L_exp = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 1.0 / 3.0, 1.0]])
    U_exp = np.array([[2.0, 4.0, -2.0], [0.0, 3.0, 6.0], [0.0, 0.0, 2.0]])
    assert np.allclose(P, P_exp)
    assert np.allclose(L, L_exp)
    assert np.allclose(U, U_exp)
    assert np.allclose(P @ A, L @ U)

    # Fatoracao P A = L D U_tilde
    D = np.diag([2.0, 3.0, 2.0])
    U_tilde = np.array([[1.0, 2.0, -1.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
    assert np.allclose(P @ A, L @ D @ U_tilde)

    # Dois lados direitos com solucoes inteiras
    x1_true = np.array([1.0, 2.0, -1.0])
    b1 = np.array([-2.0, 12.0, 6.0])
    assert np.allclose(A @ x1_true, b1)
    assert np.allclose(solve_pa_lu(P, L, U, b1), x1_true)

    x2_true = np.array([-1.0, 0.0, 3.0])
    b2 = np.array([12.0, -8.0, 14.0])
    assert np.allclose(A @ x2_true, b2)
    assert np.allclose(solve_pa_lu(P, L, U, b2), x2_true)
    print("[OK] verify_exercise_2")


def verify_exercise_3():
    """Exercicio 3 (proof): Conferencia numerica de (AB)^{-1}, triangulares unitarias e unicidade de LU."""
    rng = np.random.default_rng(42)
    A = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])
    B = np.array([[1.0, -1.0, 2.0], [0.0, 2.0, 1.0], [1.0, 0.0, 3.0]])
    assert np.allclose(np.linalg.inv(A @ B), np.linalg.inv(B) @ np.linalg.inv(A))

    L1 = np.tril(rng.normal(size=(4, 4)), -1) + np.eye(4)
    L2 = np.tril(rng.normal(size=(4, 4)), -1) + np.eye(4)
    L12 = L1 @ L2
    assert np.allclose(np.triu(L12, 1), 0.0)
    assert np.allclose(np.diag(L12), np.ones(4))

    L, U = lu_no_pivot(A)
    assert np.allclose(L @ U, A)
    print("[OK] verify_exercise_3")


def verify_exercise_4():
    """Exercicio 4 (interleaved): Pivo 1e-12 e 1e-17, erro ||x - x_hat||_2 vs. residuo ||b - A x_hat||_2."""
    b = np.array([1.0, 2.0], dtype=float)

    # Caso 1: eps = 1e-12 (angulo geometrico 45 graus, mas perda de ~12 digitos sem pivoteamento)
    eps1 = 1e-12
    A1 = np.array([[eps1, 1.0], [1.0, 1.0]], dtype=float)
    r1, r2 = A1[0, :], A1[1, :]
    cos_theta = np.dot(r1, r2) / (np.linalg.norm(r1) * np.linalg.norm(r2))
    theta_deg = np.degrees(np.arccos(cos_theta))
    assert np.isclose(cos_theta, np.sqrt(2.0) / 2.0, atol=1e-10)
    assert np.isclose(theta_deg, 45.0, atol=1e-8)
    x1_exact = np.array([1.0 / (1.0 - eps1), (1.0 - 2.0 * eps1) / (1.0 - eps1)])
    L1_no, U1_no = lu_no_pivot(A1)
    x1_no = backward_substitution(U1_no, forward_substitution(L1_no, b))
    err1_no = np.linalg.norm(x1_no - x1_exact)
    res1_no = np.linalg.norm(b - A1 @ x1_no)
    assert 1e-5 < err1_no < 1e-4
    assert 1e-5 < res1_no < 1e-4

    P1_p, L1_p, U1_p = lu_partial_pivot(A1)
    x1_p = solve_pa_lu(P1_p, L1_p, U1_p, b)
    err1_p = np.linalg.norm(x1_p - x1_exact)
    res1_p = np.linalg.norm(b - A1 @ x1_p)
    assert err1_p < 1e-15
    assert res1_p < 1e-15

    # Caso 2: eps = 1e-17 (colapso total: x1_hat = 0, erro absoluto = 1.0, residuo = 1.0)
    eps2 = 1e-17
    A2 = np.array([[eps2, 1.0], [1.0, 1.0]], dtype=float)
    L2_no, U2_no = lu_no_pivot(A2)
    x2_no = backward_substitution(U2_no, forward_substitution(L2_no, b))
    assert np.isclose(x2_no[0], 0.0, atol=1e-15)
    assert np.isclose(x2_no[1], 1.0, atol=1e-15)
    assert np.isclose(np.linalg.norm(b - A2 @ x2_no), 1.0, atol=1e-12)
    print(
        f"[OK] verify_exercise_4 (eps=1e-12: err_no={err1_no:.3e}, res_no={res1_no:.3e}, "
        f"err_p={err1_p:.3e})"
    )


if __name__ == "__main__":
    verify_worked_example_2_1()
    verify_worked_example_2_2()
    verify_checkpoints()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    print("Todas as verificacoes do cap02 passaram com sucesso!")
