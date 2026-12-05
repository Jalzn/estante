"""Verificacao computacional de todos os exemplos, tabelas, checkpoints, codewalk e exercicios do cap14.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def eval_poly_matrix(coeffs, A):
    """Avalia p(A) = c_0 A^d + c_1 A^(d-1) + ... + c_d I pelo metodo de Horner."""
    n = A.shape[0]
    I_n = np.eye(n, dtype=A.dtype)
    res = np.zeros_like(A)
    for c in coeffs:
        res = res @ A + c * I_n
    return res


def verify_intro_2x2_and_pitfalls():
    """Exemplo 2x2 de motivacao e armadilha I_2 vs cisalhamento."""
    I2 = np.eye(2)
    S = np.array([[1.0, 1.0], [0.0, 1.0]])
    p_I2 = np.poly(I2)  # [1, -2, 1]
    p_S = np.poly(S)    # [1, -2, 1]
    assert np.allclose(p_I2, np.array([1.0, -2.0, 1.0]))
    assert np.allclose(p_S, p_I2)
    # m_g(1) para I2 e 2; para S e 1
    assert 2 - np.linalg.matrix_rank(I2 - I2) == 2
    assert 2 - np.linalg.matrix_rank(S - I2) == 1
    print("[OK] verify_intro_2x2_and_pitfalls")


def verify_worked_example_14_1():
    """Exemplo 14.1: Diagnostico espectral 3x3 — diagonalizavel vs. defeituosa."""
    P = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    assert np.isclose(np.linalg.det(P), -1.0)
    P_inv = np.array(
        [
            [0.0, -1.0, 1.0],
            [-1.0, 0.0, 1.0],
            [1.0, 1.0, -1.0],
        ]
    )
    assert np.allclose(P @ P_inv, np.eye(3))

    Lambda = np.diag([2.0, 2.0, 5.0])
    A = np.array(
        [
            [5.0, 3.0, -3.0],
            [3.0, 5.0, -3.0],
            [3.0, 3.0, -1.0],
        ]
    )
    B = np.array(
        [
            [4.0, 3.0, -2.0],
            [3.0, 5.0, -3.0],
            [2.0, 3.0, 0.0],
        ]
    )
    assert np.allclose(A, P @ Lambda @ P_inv)

    # Mesmo polinomio caracteristico: (lam - 2)^2 (lam - 5) = lam^3 - 9 lam^2 + 24 lam - 20
    p_exp = np.array([1.0, -9.0, 24.0, -20.0])
    assert np.allclose(np.poly(A), p_exp)
    assert np.allclose(np.poly(B), p_exp)
    assert np.isclose(np.trace(A), 9.0) and np.isclose(np.trace(B), 9.0)
    assert np.isclose(np.linalg.det(A), 20.0) and np.isclose(np.linalg.det(B), 20.0)

    # Multiplicidades geometricas em lambda = 2
    I3 = np.eye(3)
    rank_A2 = int(np.linalg.matrix_rank(A - 2.0 * I3))
    rank_B2 = int(np.linalg.matrix_rank(B - 2.0 * I3))
    assert rank_A2 == 1  # m_g(2) = 3 - 1 = 2 = m_a(2)
    assert rank_B2 == 2  # m_g(2) = 3 - 2 = 1 < 2 = m_a(2)

    # Autovetores de A: v1 = [1, 0, 1]^T, v2 = [0, 1, 1]^T (lam=2); v3 = [1, 1, 1]^T (lam=5)
    assert np.allclose(A @ P[:, 0], 2.0 * P[:, 0])
    assert np.allclose(A @ P[:, 1], 2.0 * P[:, 1])
    assert np.allclose(A @ P[:, 2], 5.0 * P[:, 2])

    # Para B: E_2(B) = span([1, 0, 1]^T) e E_5(B) = span([1, 1, 1]^T)
    assert np.allclose(B @ np.array([1.0, 0.0, 1.0]), 2.0 * np.array([1.0, 0.0, 1.0]))
    assert np.allclose(B @ np.array([1.0, 1.0, 1.0]), 5.0 * np.array([1.0, 1.0, 1.0]))
    print("[OK] verify_worked_example_14_1")


def verify_checkpoint_14_1():
    """Checkpoint 14.1: Rotacao R_(pi/2) sobre R vs C e cisalhamento sobre C."""
    R = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.complex128)
    P_c = np.array([[1.0, 1.0], [-1.0j, 1.0j]], dtype=np.complex128)
    D_c = np.diag([1.0j, -1.0j])
    assert np.allclose(R, P_c @ D_c @ np.linalg.inv(P_c))

    S = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.complex128)
    assert 2 - np.linalg.matrix_rank(S - np.eye(2, dtype=np.complex128)) == 1
    print("[OK] verify_checkpoint_14_1")


def verify_worked_example_14_2():
    """Exemplo 14.2: Inversa e potencias de matriz 3x3 nao diagonalizavel via Cayley-Hamilton."""
    C = np.array(
        [
            [2.0, 1.0, 0.0],
            [0.0, 2.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    )
    I3 = np.eye(3)

    # Polinomio caracteristico: (lam - 2)^2 (lam - 1) = lam^3 - 5 lam^2 + 8 lam - 4
    p_C = np.array([1.0, -5.0, 8.0, -4.0])
    assert np.allclose(np.poly(C), p_C)
    # Nao diagonalizavel: rank(C - 2I) = 2 => m_g(2) = 1 < 2
    assert int(np.linalg.matrix_rank(C - 2.0 * I3)) == 2
    # Cayley-Hamilton: C^3 - 5 C^2 + 8 C - 4 I = 0
    assert np.allclose(eval_poly_matrix(p_C, C), np.zeros((3, 3)))

    # Inversa: C^{-1} = (1/4)(C^2 - 5 C + 8 I)
    C_sq = C @ C
    assert np.allclose(C_sq, np.array([[4.0, 4.0, 1.0], [0.0, 4.0, 3.0], [0.0, 0.0, 1.0]]))
    C_inv_ch = 0.25 * (C_sq - 5.0 * C + 8.0 * I3)
    C_inv_exp = np.array([[0.5, -0.25, 0.25], [0.0, 0.5, -0.5], [0.0, 0.0, 1.0]])
    assert np.allclose(C_inv_ch, C_inv_exp)
    assert np.allclose(C @ C_inv_ch, I3)

    # C^4 = 17 C^2 - 36 C + 20 I
    C4_ch = 17.0 * C_sq - 36.0 * C + 20.0 * I3
    C4_exp = np.array([[16.0, 32.0, 17.0], [0.0, 16.0, 15.0], [0.0, 0.0, 1.0]])
    assert np.allclose(C4_ch, C4_exp)
    assert np.allclose(C4_ch, np.linalg.matrix_power(C, 4))
    print("[OK] verify_worked_example_14_2")


def verify_checkpoint_14_2():
    """Checkpoint 14.2: (A - I)(A - 3I) = 0 implica diagonalizabilidade."""
    # Exemplo concreto diagonalizavel com p(lam) = (lam-1)^2 (lam-3)
    A_diag = np.diag([1.0, 1.0, 3.0])
    I3 = np.eye(3)
    assert np.allclose((A_diag - I3) @ (A_diag - 3.0 * I3), np.zeros((3, 3)))

    # Exemplo defeituoso com mesmo p(lam) satisfaz (B - I)^2 (B - 3I) = 0, mas nao (B - I)(B - 3I) = 0
    B_def = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
    assert not np.allclose((B_def - I3) @ (B_def - 3.0 * I3), np.zeros((3, 3)))
    assert np.allclose((B_def - I3) @ (B_def - I3) @ (B_def - 3.0 * I3), np.zeros((3, 3)))
    print("[OK] verify_checkpoint_14_2")


def verify_worked_example_14_3():
    """Exemplo 14.3: Formula de Binet para a sequencia de Fibonacci via diagonalizacao."""
    F = np.array([[1.0, 1.0], [1.0, 0.0]])
    s5 = math.sqrt(5.0)
    phi = (1.0 + s5) / 2.0
    psi = (1.0 - s5) / 2.0

    # Autovalores e autovetores
    P = np.array([[phi, psi], [1.0, 1.0]])
    Lambda = np.diag([phi, psi])
    P_inv = (1.0 / s5) * np.array([[1.0, -psi], [-1.0, phi]])
    assert np.allclose(P @ P_inv, np.eye(2))
    assert np.allclose(F, P @ Lambda @ P_inv)

    # Verifica F_k = (phi^k - psi^k) / sqrt(5) para k = 0..20
    u0 = np.array([1.0, 0.0])  # [F_1, F_0]^T
    fib = [0, 1]
    for _ in range(20):
        fib.append(fib[-1] + fib[-2])

    for k in range(21):
        uk = np.linalg.matrix_power(F, k) @ u0
        fk_binet = (phi ** k - psi ** k) / s5
        assert np.isclose(uk[1], float(fib[k]))
        assert np.isclose(fk_binet, float(fib[k]))

    assert fib[10] == 55
    assert fib[20] == 6765
    assert np.isclose((phi ** 10 - psi ** 10) / s5, 55.0)
    assert np.isclose(fib[20] / float(fib[19]), phi, atol=1e-7)
    print("[OK] verify_worked_example_14_3")


def verify_codewalk_14():
    """Replica e valida o bloco codewalk executavel do cap14."""
    A = np.array([[5.0, 3.0, -3.0], [3.0, 5.0, -3.0], [3.0, 3.0, -1.0]])
    coeffs = np.poly(A)  # [1, -9, 24, -20]
    assert np.isclose(-coeffs[1], np.trace(A))
    assert np.isclose(((-1) ** A.shape[0]) * coeffs[-1], np.linalg.det(A))

    # Avaliacao de p_A(A) via metodo de Horner (Cayley-Hamilton)
    p_of_A = eval_poly_matrix(coeffs, A)
    assert np.linalg.norm(p_of_A, ord="fro") < 1e-11

    # Fibonacci: matriz vs Binet
    F = np.array([[1.0, 1.0], [1.0, 0.0]])
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    psi = (1.0 - math.sqrt(5.0)) / 2.0
    for k, expected in [(10, 55), (20, 6765)]:
        fk_mat = (np.linalg.matrix_power(F, k) @ np.array([1.0, 0.0]))[1]
        fk_binet = (phi ** k - psi ** k) / math.sqrt(5.0)
        assert np.isclose(fk_mat, float(expected))
        assert np.isclose(fk_binet, float(expected))
    print("[OK] verify_codewalk_14")


def verify_exercises_cap14():
    """Exercicios 1, 2, 3 e 4 do cap14."""
    # Ex 1 (warmup): A = [[4, 1], [2, 3]] -> tr = 7, det = 10, autovalores 5 e 2
    A1 = np.array([[4.0, 1.0], [2.0, 3.0]])
    assert np.allclose(np.poly(A1), np.array([1.0, -7.0, 10.0]))
    P1 = np.array([[1.0, 1.0], [1.0, -2.0]])
    P1_inv = (1.0 / 3.0) * np.array([[2.0, 1.0], [1.0, -1.0]])
    D1 = np.diag([5.0, 2.0])
    assert np.allclose(P1 @ P1_inv, np.eye(2))
    assert np.allclose(A1, P1 @ D1 @ P1_inv)

    # A1^6 = (1/3) [[2*5^6 + 2^6, 5^6 - 2^6], [2*5^6 - 2*2^6, 5^6 + 2*2^6]]
    # 5^6 = 15625, 2^6 = 64
    A1_6_exp = np.array([[10438.0, 5187.0], [10374.0, 5251.0]])
    assert np.allclose(np.linalg.matrix_power(A1, 6), A1_6_exp)
    assert np.allclose(P1 @ np.diag([5.0 ** 6, 2.0 ** 6]) @ P1_inv, A1_6_exp)

    # Ex 2 (fading): x_{k+2} = 5 x_{k+1} - 6 x_k, x_0 = 1, x_1 = 4 => x_k = 2*3^k - 2^k
    M2 = np.array([[5.0, -6.0], [1.0, 0.0]])
    P2 = np.array([[3.0, 2.0], [1.0, 1.0]])
    P2_inv = np.array([[1.0, -2.0], [-1.0, 3.0]])
    assert np.allclose(P2 @ P2_inv, np.eye(2))
    assert np.allclose(M2, P2 @ np.diag([3.0, 2.0]) @ P2_inv)
    v0 = np.array([4.0, 1.0])  # [x_1, x_0]^T
    for k in range(10):
        vk = np.linalg.matrix_power(M2, k) @ v0
        xk_closed = 2 * (3 ** k) - (2 ** k)
        assert np.isclose(vk[1], float(xk_closed))
    assert 2 * (3 ** 5) - (2 ** 5) == 454

    # Ex 3 (proof): verificacao concreta com matriz nilpotente 3x3 nao nula
    N = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    assert np.allclose(np.poly(N), np.array([1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(np.linalg.matrix_power(N, 3), np.zeros((3, 3)))
    assert not np.allclose(N @ N, np.zeros((3, 3)))

    # Ex 4 (interleaved): diagonalizacao simultanea de A4 e B4 + Cayley-Hamilton
    A4 = np.array([[2.0, 0.0, -3.0], [0.0, 2.0, 0.0], [0.0, 0.0, -1.0]])
    B4 = np.array([[1.0, 0.0, 2.0], [-3.0, 4.0, 3.0], [0.0, 0.0, 3.0]])
    assert np.allclose(A4 @ B4, B4 @ A4)

    P4 = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.isclose(np.linalg.det(P4), 1.0)
    P4_inv = np.array([[1.0, 0.0, -1.0], [-1.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    assert np.allclose(P4 @ P4_inv, np.eye(3))
    assert np.allclose(P4_inv @ A4 @ P4, np.diag([2.0, 2.0, -1.0]))
    assert np.allclose(P4_inv @ B4 @ P4, np.diag([1.0, 4.0, 3.0]))

    # Polinomio caracteristico de A4: (lam - 2)^2 (lam + 1) = lam^3 - 3 lam^2 + 4
    assert np.allclose(np.poly(A4), np.array([1.0, -3.0, 0.0, 4.0]))
    # A4^3 = 3 A4^2 - 4 I_3
    A4_3_ch = 3.0 * (A4 @ A4) - 4.0 * np.eye(3)
    A4_3_exp = np.array([[8.0, 0.0, -9.0], [0.0, 8.0, 0.0], [0.0, 0.0, -1.0]])
    assert np.allclose(A4_3_ch, A4_3_exp)
    assert np.allclose(A4_3_ch, np.linalg.matrix_power(A4, 3))
    print("[OK] verify_exercises_cap14")


if __name__ == "__main__":
    verify_intro_2x2_and_pitfalls()
    verify_worked_example_14_1()
    verify_checkpoint_14_1()
    verify_worked_example_14_2()
    verify_checkpoint_14_2()
    verify_worked_example_14_3()
    verify_codewalk_14()
    verify_exercises_cap14()
    print("ALL CAP14 VERIFICATIONS PASSED.")
