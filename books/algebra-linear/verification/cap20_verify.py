"""Verificacao computacional de todos os exemplos, codewalk, checkpoints e exercicios do cap20.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def assert_penrose_equations(A, X, atol=1e-12):
    """Verifica as 4 equacoes axiomaticas de Moore-Penrose para X = A^+."""
    assert np.allclose(A @ X @ A, A, atol=atol)
    assert np.allclose(X @ A @ X, X, atol=atol)
    assert np.allclose((A @ X).conj().T, A @ X, atol=atol)
    assert np.allclose((X @ A).conj().T, X @ A, atol=atol)


def verify_worked_example_20_1():
    """Exemplo 20.1: Pseudoinversa e minimos quadrados de norma minima em matriz 3x3 de posto 2."""
    A = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    b = np.array([5.0, 1.0, 2.0])

    # SVD exata: sigma_1 = 2, sigma_2 = 1, sigma_3 = 0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    u1 = np.array([inv_sqrt2, inv_sqrt2, 0.0])
    u2 = np.array([0.0, 0.0, 1.0])
    u3 = np.array([inv_sqrt2, -inv_sqrt2, 0.0])
    v1 = np.array([inv_sqrt2, 0.0, inv_sqrt2])
    v2 = np.array([0.0, 1.0, 0.0])
    v3 = np.array([inv_sqrt2, 0.0, -inv_sqrt2])

    U = np.column_stack([u1, u2, u3])
    V = np.column_stack([v1, v2, v3])
    Sigma = np.diag([2.0, 1.0, 0.0])
    assert np.allclose(U @ Sigma @ V.T, A)

    # Pseudoinversa A^+ = V Sigma^+ U^T
    Sigma_plus = np.diag([0.5, 1.0, 0.0])
    A_plus = V @ Sigma_plus @ U.T
    A_plus_expected = np.array(
        [[0.25, 0.25, 0.0], [0.0, 0.0, 1.0], [0.25, 0.25, 0.0]]
    )
    assert np.allclose(A_plus, A_plus_expected)
    assert np.allclose(A_plus, np.linalg.pinv(A))
    assert_penrose_equations(A, A_plus)

    # Projetores ortogonais A A^+ (sobre Im A) e A^+ A (sobre Im A^T)
    P_imA = A @ A_plus
    P_imAt = A_plus @ A
    assert np.allclose(P_imA, np.outer(u1, u1) + np.outer(u2, u2))
    assert np.allclose(P_imAt, np.outer(v1, v1) + np.outer(v2, v2))

    # Solucao de norma minima x_hat = A^+ b = [3/2, 2, 3/2]^T
    x_hat = A_plus @ b
    assert np.allclose(x_hat, np.array([1.5, 2.0, 1.5]))
    assert np.isclose(np.linalg.norm(x_hat) ** 2, 8.5)

    p = A @ x_hat
    e = b - p
    assert np.allclose(p, np.array([3.0, 3.0, 2.0]))
    assert np.allclose(e, np.array([2.0, -2.0, 0.0]))
    assert np.allclose(A.T @ e, np.zeros(3))
    assert np.isclose(np.linalg.norm(e), 2.0 * math.sqrt(2.0))

    # Passo faded: familia de minimizadores x(t) = x_hat + t * [1, 0, -1]^T
    for t in [-2.0, -0.5, 0.0, 1.5, 3.0]:
        x_t = np.array([1.5 + t, 2.0, 1.5 - t])
        assert np.allclose(A @ x_t, p)
        assert np.isclose(float(x_t @ v3), t * math.sqrt(2.0))
        assert np.isclose(np.linalg.norm(x_t) ** 2, 8.5 + 2.0 * t * t)
    print("[OK] verify_worked_example_20_1")


def verify_worked_example_20_2():
    """Exemplo 20.2: Teorema de Eckart-Young-Mirsky e aproximacao otima de posto 1 e 2."""
    U = np.array([[2.0, 2.0, 1.0], [2.0, -1.0, -2.0], [1.0, -2.0, 2.0]]) / 3.0
    V = np.array([[3.0, -4.0, 0.0], [4.0, 3.0, 0.0], [0.0, 0.0, 5.0]]) / 5.0
    assert np.allclose(U.T @ U, np.eye(3))
    assert np.allclose(V.T @ V, np.eye(3))

    sigmas = np.array([60.0, 15.0, 3.0])
    A = U @ np.diag(sigmas) @ V.T
    # Matriz inteira exata:
    # 60 u1 v1^T = [[24, 32, 0], [24, 32, 0], [12, 16, 0]]
    # 15 u2 v2^T = [[-8, 6, 0], [4, -3, 0], [8, -6, 0]]
    #  3 u3 v3^T = [[0, 0, 1], [0, 0, -2], [0, 0, 2]]
    A1 = np.array([[24.0, 32.0, 0.0], [24.0, 32.0, 0.0], [12.0, 16.0, 0.0]])
    R2 = np.array([[-8.0, 6.0, 0.0], [4.0, -3.0, 0.0], [8.0, -6.0, 0.0]])
    R3 = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -2.0], [0.0, 0.0, 2.0]])
    A_expected = np.array([[16.0, 38.0, 1.0], [28.0, 29.0, -2.0], [20.0, 10.0, 2.0]])

    assert np.allclose(A, A_expected)
    assert np.allclose(A1, sigmas[0] * np.outer(U[:, 0], V[:, 0]))
    assert np.allclose(R2, sigmas[1] * np.outer(U[:, 1], V[:, 1]))
    assert np.allclose(R3, sigmas[2] * np.outer(U[:, 2], V[:, 2]))
    assert np.allclose(A1 + R2 + R3, A)

    # Erros de A1 e A2 = A1 + R2
    A2 = A1 + R2
    assert np.isclose(np.linalg.norm(A - A1, 2), 15.0)
    assert np.isclose(np.linalg.norm(A - A1, "fro"), math.sqrt(234.0))
    assert np.isclose(math.sqrt(234.0), 3.0 * math.sqrt(26.0))
    assert np.isclose(np.linalg.norm(A - A2, 2), 3.0)
    assert np.isclose(np.linalg.norm(A - A2, "fro"), 3.0)

    # Energia retida: ||A||_F^2 = 3600 + 225 + 9 = 3834
    e_total = float(np.sum(sigmas ** 2))
    assert np.isclose(e_total, 3834.0)
    assert np.isclose(3600.0 / 3834.0, 200.0 / 213.0)
    assert np.isclose(3825.0 / 3834.0, 425.0 / 426.0)

    # Comparacao com aproximacao ingenua de posto 1 (mantendo apenas a 2a coluna de A)
    B_naive = np.zeros_like(A)
    B_naive[:, 1] = A[:, 1]
    assert np.linalg.matrix_rank(B_naive) == 1
    err_naive_2 = np.linalg.norm(A - B_naive, 2)
    err_naive_f = np.linalg.norm(A - B_naive, "fro")
    assert err_naive_2 > 15.0
    assert err_naive_f > math.sqrt(234.0)
    assert np.isclose(err_naive_f, math.sqrt(1449.0))
    print("[OK] verify_worked_example_20_2")


def verify_codewalk_cap20():
    """Executa e confere a logica exata do bloco codewalk do cap20."""
    # Parte 1: Pseudoinversa via SVD no sistema deficiente do Exemplo 20.1
    A = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    b = np.array([5.0, 1.0, 2.0])
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    tol = max(A.shape) * np.finfo(float).eps * s[0]
    s_inv = np.where(s > tol, 1.0 / s, 0.0)
    A_pinv = (Vt.T * s_inv) @ U.T
    x_hat = A_pinv @ b
    assert np.allclose(x_hat, np.array([1.5, 2.0, 1.5]))
    assert_penrose_equations(A, A_pinv)

    # Parte 2: SVD truncada de Eckart-Young em matriz sintetica 4x3 (sinal de posto 1 + ruido)
    rng = np.random.default_rng(42)
    u_true = np.array([[1.0], [2.0], [3.0], [4.0]])
    v_true = np.array([[2.0, -1.0, 1.5]])
    M = u_true @ v_true + 0.1 * rng.standard_normal((4, 3))
    Um, sm, Vtm = np.linalg.svd(M, full_matrices=False)
    M1 = sm[0] * np.outer(Um[:, 0], Vtm[0, :])
    assert np.isclose(np.linalg.norm(M - M1, 2), sm[1])
    assert np.isclose(np.linalg.norm(M - M1, "fro"), math.sqrt(sm[1] ** 2 + sm[2] ** 2))
    print("[OK] verify_codewalk_cap20")


def verify_checkpoints_cap20():
    """Checkpoint 20.1: descontinuidade de A^+ quando posto salta."""
    A0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.isclose(np.linalg.norm(np.linalg.pinv(A0), 2), 1.0)
    for eps in [1e-2, 1e-4, 1e-8]:
        A_eps = np.array([[1.0, 0.0], [0.0, eps]])
        assert np.isclose(np.linalg.norm(np.linalg.pinv(A_eps), 2), 1.0 / eps)
    print("[OK] verify_checkpoints_cap20")


def verify_exercises_cap20():
    """Exercicios 20.1 a 20.4."""
    # Ex 1: vetor coluna a = [1, 2, -2]^T e matriz posto 1 A = [[1, 2], [2, 4]]
    a = np.array([[1.0], [2.0], [-2.0]])
    a_plus = a.T / float((a.T @ a).item())
    assert np.allclose(a_plus, np.array([[1.0, 2.0, -2.0]]) / 9.0)
    assert_penrose_equations(a, a_plus)

    A1 = np.array([[1.0, 2.0], [2.0, 4.0]])
    # Posto 1: A1 = u v^T com u = [1, 2]^T, v = [1, 2]^T => A1^+ = (1 / 25) * [[1, 2], [2, 4]]
    A1_plus = A1 / 25.0
    assert np.allclose(A1_plus, np.linalg.pinv(A1))
    assert_penrose_equations(A1, A1_plus)

    # Ex 2: Sistema subdeterminado A = [[1, 2, 1], [1, -1, 1]], b = [4, 1]^T
    A2 = np.array([[1.0, 2.0, 1.0], [1.0, -1.0, 1.0]])
    b2 = np.array([4.0, 1.0])
    AAt2 = A2 @ A2.T
    assert np.allclose(AAt2, np.array([[6.0, 0.0], [0.0, 3.0]]))
    A2_plus = A2.T @ np.linalg.inv(AAt2)
    A2_plus_exp = np.array(
        [[1.0 / 6.0, 1.0 / 3.0], [1.0 / 3.0, -1.0 / 3.0], [1.0 / 6.0, 1.0 / 3.0]]
    )
    assert np.allclose(A2_plus, A2_plus_exp)
    assert_penrose_equations(A2, A2_plus)

    x_hat2 = A2_plus @ b2
    assert np.allclose(x_hat2, np.array([1.0, 1.0, 1.0]))
    assert np.allclose(A2 @ x_hat2, b2)
    # Nucleo gerado por z = [1, 0, -1]^T
    z2 = np.array([1.0, 0.0, -1.0])
    assert np.allclose(A2 @ z2, np.zeros(2))
    assert np.isclose(float(x_hat2 @ z2), 0.0)
    assert np.isclose(np.linalg.norm(x_hat2) ** 2, 3.0)

    # Ex 3: Contraexemplo para (AB)^+ = B^+ A^+
    A3 = np.array([[1.0, 1.0], [0.0, 0.0]])
    B3 = np.array([[1.0, 0.0], [1.0, 1.0]])
    AB3 = A3 @ B3  # [[2, 1], [0, 0]]
    assert np.allclose(AB3, np.array([[2.0, 1.0], [0.0, 0.0]]))
    AB3_plus = np.linalg.pinv(AB3)
    B3_plus_A3_plus = np.linalg.pinv(B3) @ np.linalg.pinv(A3)
    assert np.allclose(AB3_plus, np.array([[0.4, 0.0], [0.2, 0.0]]))
    assert np.allclose(B3_plus_A3_plus, np.array([[0.5, 0.0], [0.0, 0.0]]))
    assert not np.allclose(AB3_plus, B3_plus_A3_plus)

    # Ex 4: PCA em matriz centrada X (4x2)
    X = np.array([[3.0, 1.0], [1.0, 3.0], [-3.0, -1.0], [-1.0, -3.0]])
    assert np.allclose(np.mean(X, axis=0), np.zeros(2))
    XtX = X.T @ X
    assert np.allclose(XtX, np.array([[20.0, 12.0], [12.0, 20.0]]))
    C = XtX / 3.0
    eigC = np.sort(np.linalg.eigvalsh(C))[::-1]
    assert np.allclose(eigC, np.array([32.0 / 3.0, 8.0 / 3.0]))

    sX = np.linalg.svd(X, compute_uv=False)
    assert np.allclose(sX, np.array([4.0 * math.sqrt(2.0), 2.0 * math.sqrt(2.0)]))

    u1 = np.array([0.5, 0.5, -0.5, -0.5])
    v1 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    X1 = sX[0] * np.outer(u1, v1)
    assert np.allclose(X1, np.array([[2.0, 2.0], [2.0, 2.0], [-2.0, -2.0], [-2.0, -2.0]]))
    assert np.isclose(np.linalg.norm(X - X1, 2), 2.0 * math.sqrt(2.0))
    assert np.isclose(np.linalg.norm(X - X1, "fro"), 2.0 * math.sqrt(2.0))
    assert np.isclose(sX[0] ** 2 / (sX[0] ** 2 + sX[1] ** 2), 0.8)
    print("[OK] verify_exercises_cap20")


def main():
    verify_worked_example_20_1()
    verify_worked_example_20_2()
    verify_codewalk_cap20()
    verify_checkpoints_cap20()
    verify_exercises_cap20()
    print("ALL CAP20 CHECKS PASSED")


if __name__ == "__main__":
    main()
