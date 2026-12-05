"""Verificacao computacional de todos os exemplos, tabelas, checkpoints, codewalk e exercicios do cap12.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import itertools
import math
import numpy as np


def perm_sign(perm):
    """Calcula sgn(sigma) contando inversoes de uma permutacao de (0, ..., n-1)."""
    inv = 0
    n = len(perm)
    for i in range(n):
        for j in range(i + 1, n):
            if perm[i] > perm[j]:
                inv += 1
    return -1 if (inv % 2 == 1) else 1


def det_leibniz(A):
    """Calcula det(A) diretamente pela formula de Leibniz (custo O(n! * n))."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    total = 0.0
    for sigma in itertools.permutations(range(n)):
        prod = 1.0
        for i in range(n):
            prod *= A[i, sigma[i]]
        total += perm_sign(sigma) * prod
    return total


def det_via_pa_lu(A):
    """Calcula det(A) via eliminacao gaussiana com pivoteamento parcial (PA = LU)."""
    U = np.array(A, dtype=float, copy=True)
    n = U.shape[0]
    swaps = 0
    for k in range(n):
        pivot_row = k + int(np.argmax(np.abs(U[k:, k])))
        if abs(U[pivot_row, k]) < 1e-14:
            return 0.0
        if pivot_row != k:
            U[[k, pivot_row]] = U[[pivot_row, k]]
            swaps += 1
        for i in range(k + 1, n):
            mult = U[i, k] / U[k, k]
            U[i, k:] -= mult * U[k, k:]
    return ((-1.0) ** swaps) * float(np.prod(np.diag(U)))


def adjugate(A):
    """Calcula a matriz adjunta classica adj(A) = C^T a partir dos cofatores."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    C = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(A, i, axis=0), j, axis=1)
            C[i, j] = ((-1.0) ** (i + j)) * det_via_pa_lu(minor)
    return C.T


def verify_interactive_lab_cap12():
    """Lab 12.1: A inicial [[1.8, 0.6], [0.4, 1.4]], cisalhamento, troca e colapso."""
    A = np.array([[1.8, 0.6], [0.4, 1.4]])
    assert np.isclose(np.linalg.det(A), 2.28)

    # Cisalhamento: coluna 2 <- coluna 2 + 2 * coluna 1
    A_shear = A.copy()
    A_shear[:, 1] = A_shear[:, 1] + 2.0 * A_shear[:, 0]
    assert np.allclose(A_shear, np.array([[1.8, 4.2], [0.4, 2.2]]))
    assert np.isclose(np.linalg.det(A_shear), 2.28)

    # Troca das duas colunas
    A_swap = A[:, [1, 0]]
    assert np.isclose(np.linalg.det(A_swap), -2.28)

    # Coluna 2 multipla da coluna 1
    A_col = np.column_stack([A[:, 0], -0.5 * A[:, 0]])
    assert np.isclose(np.linalg.det(A_col), 0.0)
    print("[OK] verify_interactive_lab_cap12")


def verify_checkpoint_12_1():
    """Checkpoint 12.1: Escala det(alpha A) = alpha^n det(A) e nao aditividade."""
    A = np.diag([5.0, 1.0, 1.0])
    assert np.isclose(np.linalg.det(A), 5.0)
    assert np.isclose(np.linalg.det(2.0 * A), 40.0)
    assert np.isclose(np.linalg.det(-A), -5.0)

    M1 = np.diag([1.0, 0.0])
    M2 = np.diag([0.0, 1.0])
    assert np.isclose(np.linalg.det(M1), 0.0)
    assert np.isclose(np.linalg.det(M2), 0.0)
    assert np.isclose(np.linalg.det(M1 + M2), 1.0)
    print("[OK] verify_checkpoint_12_1")


def verify_worked_example_12_1():
    """Exemplo 12.1: Determinante via PA = LU versus formula de Leibniz em 3x3."""
    A = np.array(
        [
            [0.0, 2.0, 1.0],
            [2.0, -2.0, 4.0],
            [1.0, 1.0, -1.0],
        ]
    )
    P = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    L = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 1.0, 1.0],
        ]
    )
    U = np.array(
        [
            [2.0, -2.0, 4.0],
            [0.0, 2.0, 1.0],
            [0.0, 0.0, -4.0],
        ]
    )
    assert np.allclose(P @ A, L @ U)
    assert np.isclose(np.linalg.det(P), -1.0)
    assert np.isclose((-1.0) * np.prod(np.diag(U)), 16.0)
    assert np.isclose(det_leibniz(A), 16.0)
    assert np.isclose(det_via_pa_lu(A), 16.0)
    assert np.isclose(np.linalg.det(A), 16.0)

    # Termos individuais de Leibniz (os 4 nao nulos)
    t1 = -A[0, 1] * A[1, 0] * A[2, 2]  # (2,1,3), sgn = -1 -> +4
    t2 = +A[0, 1] * A[1, 2] * A[2, 0]  # (2,3,1), sgn = +1 -> +8
    t3 = +A[0, 2] * A[1, 0] * A[2, 1]  # (3,1,2), sgn = +1 -> +2
    t4 = -A[0, 2] * A[1, 1] * A[2, 0]  # (3,2,1), sgn = -1 -> +2
    assert (t1, t2, t3, t4) == (4.0, 8.0, 2.0, 2.0)
    assert np.isclose(t1 + t2 + t3 + t4, 16.0)
    assert np.isclose(np.linalg.det(np.linalg.inv(A)), 1.0 / 16.0)
    print("[OK] verify_worked_example_12_1")


def verify_table_12_1():
    """Tabela 12.1: Ordem de grandeza das operacoes para n = 3, 10, 20."""
    assert math.factorial(3) == 6
    assert math.factorial(10) == 3628800
    assert math.factorial(20) == 2432902008176640000
    assert math.isclose(math.factorial(20), 2.4329e18, rel_tol=1e-4)
    assert round((2.0 / 3.0) * (10 ** 3)) == 667
    assert round((2.0 / 3.0) * (20 ** 3)) == 5333
    assert round((4.0 / 3.0) * (20 ** 3)) == 10667
    print("[OK] verify_table_12_1")


def verify_worked_example_12_2():
    """Exemplo 12.2: Matriz adjunta classica, inversa inteira e Regra de Cramer."""
    A = np.array(
        [
            [2.0, 1.0, 0.0],
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 3.0],
        ]
    )
    det_A = det_via_pa_lu(A)
    assert np.isclose(det_A, -1.0)

    adj_exp = np.array(
        [
            [1.0, -3.0, 2.0],
            [-3.0, 6.0, -4.0],
            [1.0, -2.0, 1.0],
        ]
    )
    adj_A = adjugate(A)
    assert np.allclose(adj_A, adj_exp)
    assert np.allclose(A @ adj_A, det_A * np.eye(3))
    assert np.allclose(adj_A @ A, det_A * np.eye(3))
    assert np.allclose(np.linalg.inv(A), -adj_exp)

    b = np.array([3.0, 4.0, 5.0])
    A2 = A.copy()
    A2[:, 1] = b
    det_A2 = np.linalg.det(A2)
    assert np.isclose(det_A2, -5.0)
    x2_cramer = det_A2 / det_A
    assert np.isclose(x2_cramer, 5.0)

    x_sol = np.linalg.solve(A, b)
    assert np.allclose(x_sol, np.array([-1.0, 5.0, 0.0]))
    print("[OK] verify_worked_example_12_2")


def verify_checkpoint_12_2():
    """Checkpoint 12.2: Area de paralelogramo em R^3 via determinante de Gram e Jacobiano."""
    u = np.array([1.0, 2.0, 0.0])
    v = np.array([0.0, 1.0, 2.0])
    B = np.column_stack([u, v])
    G = B.T @ B
    assert np.allclose(G, np.array([[5.0, 2.0], [2.0, 5.0]]))
    assert np.isclose(np.linalg.det(G), 21.0)
    vol_gram = math.sqrt(np.linalg.det(G))
    vol_cross = float(np.linalg.norm(np.cross(u, v)))
    assert np.isclose(vol_gram, math.sqrt(21.0))
    assert np.isclose(vol_gram, vol_cross)

    # Jacobiano cilindrico em ponto generico (r=2.5, theta=0.7, z=1.3)
    r, theta = 2.5, 0.7
    J = np.array(
        [
            [math.cos(theta), -r * math.sin(theta), 0.0],
            [math.sin(theta), r * math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert np.isclose(np.linalg.det(J), r)
    print("[OK] verify_checkpoint_12_2")


def verify_exercises_cap12():
    """Exercicios 1 a 4 do cap12."""
    # Exercicio 1: propriedades e matriz triangular em blocos 4x4
    A1 = np.diag([4.0, 1.0, 1.0])
    B1 = np.diag([-2.0, 1.0, 1.0])
    assert np.isclose(np.linalg.det(3.0 * A1), 108.0)
    assert np.isclose(np.linalg.det(np.linalg.inv(A1) @ (B1 @ B1)), 1.0)
    assert np.isclose(np.linalg.det(A1.T @ np.linalg.inv(B1)), -2.0)

    M = np.array(
        [
            [2.0, 1.0, 5.0, -3.0],
            [3.0, 4.0, 1.0, 2.0],
            [0.0, 0.0, 1.0, -2.0],
            [0.0, 0.0, 3.0, 1.0],
        ]
    )
    assert np.isclose(np.linalg.det(M), 35.0)
    assert np.isclose(np.linalg.det(M[:2, :2]) * np.linalg.det(M[2:, 2:]), 35.0)

    # Exercicio 2: Laplace, adjunta e Cramer
    A2 = np.array(
        [
            [1.0, 0.0, 2.0],
            [2.0, 3.0, 1.0],
            [0.0, 1.0, 2.0],
        ]
    )
    b2 = np.array([5.0, 1.0, 3.0])
    assert np.isclose(np.linalg.det(A2), 9.0)
    adj_A2_exp = np.array(
        [
            [5.0, 2.0, -6.0],
            [-4.0, 2.0, 3.0],
            [2.0, -1.0, 3.0],
        ]
    )
    assert np.allclose(adjugate(A2), adj_A2_exp)
    assert np.allclose(A2 @ adj_A2_exp, 9.0 * np.eye(3))
    A2_col3 = A2.copy()
    A2_col3[:, 2] = b2
    assert np.isclose(np.linalg.det(A2_col3), 18.0)
    assert np.allclose(np.linalg.solve(A2, b2), np.array([1.0, -1.0, 2.0]))

    # Exercicio 3: Vandermonde 3x3 e antissimetrica 3x3 vs 2x2
    xs = np.array([-1.0, 2.0, 5.0])
    V = np.vander(xs, increasing=True)
    expected_v = (xs[1] - xs[0]) * (xs[2] - xs[0]) * (xs[2] - xs[1])
    assert np.isclose(np.linalg.det(V), expected_v)
    assert np.isclose(expected_v, 54.0)

    K3 = np.array([[0.0, -2.0, 5.0], [2.0, 0.0, -3.0], [-5.0, 3.0, 0.0]])
    assert np.allclose(K3.T, -K3)
    assert np.isclose(np.linalg.det(K3), 0.0)
    K2 = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert np.allclose(K2.T, -K2)
    assert np.isclose(np.linalg.det(K2), 1.0)

    # Exercicio 4 (intercalado cap07 + cap10 + cap12): QR, volume e semelhanca
    A4 = np.array(
        [
            [1.0, 3.0, -2.0],
            [2.0, 0.0, -4.0],
            [2.0, 3.0, 5.0],
        ]
    )
    Q4 = (1.0 / 3.0) * np.array(
        [
            [1.0, 2.0, -2.0],
            [2.0, -2.0, -1.0],
            [2.0, 1.0, 2.0],
        ]
    )
    R4 = np.array(
        [
            [3.0, 3.0, 0.0],
            [0.0, 3.0, 3.0],
            [0.0, 0.0, 6.0],
        ]
    )
    assert np.allclose(Q4.T @ Q4, np.eye(3))
    assert np.allclose(Q4 @ R4, A4)
    assert np.isclose(np.linalg.det(Q4), -1.0)
    assert np.isclose(np.linalg.det(R4), 54.0)
    assert np.isclose(np.linalg.det(A4), -54.0)

    P4 = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    A4_sim = np.linalg.inv(P4) @ A4 @ P4
    assert np.allclose(
        A4_sim,
        np.array(
            [
                [-1.0, 2.0, 2.0],
                [2.0, 2.0, -4.0],
                [2.0, 5.0, 5.0],
            ]
        ),
    )
    assert np.isclose(np.linalg.det(A4_sim), -54.0)
    print("[OK] verify_exercises_cap12")


if __name__ == "__main__":
    verify_interactive_lab_cap12()
    verify_checkpoint_12_1()
    verify_worked_example_12_1()
    verify_table_12_1()
    verify_worked_example_12_2()
    verify_checkpoint_12_2()
    verify_exercises_cap12()
    print("ALL CAP12 VERIFICATIONS PASSED")
