"""Verificacao computacional de todos os exemplos, tabelas, checkpoints, codewalk e exercicios do cap15.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def frob_sq(A):
    """Retorna ||A||_F^2 = sum |a_ij|^2."""
    return float(np.sum(np.abs(A) ** 2))


def departure_from_normality(A):
    """Deficit de normalidade de Henrici: Delta(A) = ||A||_F^2 - sum |lambda_i|^2."""
    eigvals = np.linalg.eigvals(A)
    return frob_sq(A) - float(np.sum(np.abs(eigvals) ** 2))


def verify_ill_conditioned_eigenvectors():
    """Motivacao inicial: A_eps = [[1, 1], [0, 1 + eps]] tem P mal-condicionada."""
    eps = 1e-6
    A_eps = np.array([[1.0, 1.0], [0.0, 1.0 + eps]])
    # Autovetores unitarios: v1 = [1, 0]^T, v2 = [1, eps]^T / sqrt(1 + eps^2)
    v1 = np.array([1.0, 0.0])
    v2 = np.array([1.0, eps]) / math.sqrt(1.0 + eps ** 2)
    P = np.column_stack([v1, v2])
    assert np.allclose(A_eps @ P, P @ np.diag([1.0, 1.0 + eps]))
    kappa = float(np.linalg.cond(P, 2))
    # kappa_2(P) ~ 2 / eps = 2e6
    assert abs(kappa - 2.0e6) / 2.0e6 < 1e-4
    # Angulo exato entre v1 e v2: theta = arctan(eps) ~ eps rad
    theta = math.atan2(v2[1], v2[0])
    assert abs(theta - eps) / eps < 1e-6
    print("[OK] verify_ill_conditioned_eigenvectors (kappa_2(P) = {:.2e})".format(kappa))


def verify_worked_example_15_1():
    """Exemplo 15.1: Triangularizacao de Schur de matriz defeituosa 2x2 e nao unicidade."""
    s2 = math.sqrt(2.0)
    A = np.array([[3.0, 1.0], [-1.0, 1.0]])
    # Polinomio caracteristico: (lam - 2)^2, defeituosa (m_g(2) = 1)
    assert np.allclose(np.poly(A), np.array([1.0, -4.0, 4.0]))
    assert int(np.linalg.matrix_rank(A - 2.0 * np.eye(2))) == 1

    # u1 = [1, -1]^T / sqrt(2), u2 = [1, 1]^T / sqrt(2)
    U = np.array([[1.0, 1.0], [-1.0, 1.0]]) / s2
    assert np.allclose(U.T @ U, np.eye(2))
    T = U.T @ A @ U
    T_exp = np.array([[2.0, 2.0], [0.0, 2.0]])
    assert np.allclose(T, T_exp)
    assert np.allclose(U @ T @ U.T, A)
    # Desigualdade de Schur: ||A||_F^2 = 12, sum |lam|^2 = 8, |t_12|^2 = 4
    assert np.isclose(frob_sq(A), 12.0)
    assert np.isclose(frob_sq(T), 12.0)
    assert np.isclose(departure_from_normality(A), 4.0)

    # Passo faded: nao unicidade de Schur em B = [[1, 2], [0, 3]]
    B = np.array([[1.0, 2.0], [0.0, 3.0]])
    # Autovetor unitario de lambda = 3 e u1 = [1, 1]^T / sqrt(2); u2 = [-1, 1]^T / sqrt(2)
    Ub = np.array([[1.0, -1.0], [1.0, 1.0]]) / s2
    assert np.allclose(Ub.T @ Ub, np.eye(2))
    Tb = Ub.T @ B @ Ub
    Tb_exp = np.array([[3.0, 2.0], [0.0, 1.0]])
    assert np.allclose(Tb, Tb_exp)
    assert np.isclose(frob_sq(B), 14.0)
    assert np.isclose(departure_from_normality(B), 4.0)
    print("[OK] verify_worked_example_15_1")


def verify_worked_example_15_2():
    """Exemplo 15.2: Forma Real de Schur de matriz real 3x3 com par complexo conjugado."""
    s2 = math.sqrt(2.0)
    A = np.array(
        [
            [2.0, 1.0, 2.0],
            [1.0, 2.0, 0.0],
            [-1.0, 1.0, 1.0],
        ]
    )
    # Autovetor real para lambda = 3: q1 = [1, 1, 0]^T / sqrt(2)
    Q = np.array(
        [
            [1.0 / s2, -1.0 / s2, 0.0],
            [1.0 / s2, 1.0 / s2, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert np.allclose(Q.T @ Q, np.eye(3))
    R = Q.T @ A @ Q
    R_exp = np.array(
        [
            [3.0, 0.0, s2],
            [0.0, 1.0, -s2],
            [0.0, s2, 1.0],
        ]
    )
    assert np.allclose(R, R_exp)
    assert np.allclose(Q @ R @ Q.T, A)

    # Bloco 2x2 inferior direito: tr = 2, det = 3 => autovalores 1 +- i sqrt(2)
    B2 = R[1:, 1:]
    assert np.isclose(np.trace(B2), 2.0)
    assert np.isclose(np.linalg.det(B2), 3.0)
    eigvals = np.linalg.eigvals(A)
    eig_exp = np.array([3.0 + 0.0j, 1.0 + s2 * 1.0j, 1.0 - s2 * 1.0j])
    assert np.allclose(np.sort_complex(eigvals), np.sort_complex(eig_exp))

    # Desigualdade de Schur: ||A||_F^2 = 17, sum |lam|^2 = 9 + 3 + 3 = 15, Delta = 2
    assert np.isclose(frob_sq(A), 17.0)
    assert np.isclose(departure_from_normality(A), 2.0)
    print("[OK] verify_worked_example_15_2")


def verify_checkpoint_15_1():
    """Checkpoint 15.1: Desigualdade de Schur em 2x2 com ||A||_F^2 = 13."""
    # Caso (a): lambda = 2, 3 => sum |lam|^2 = 13 => |t_12|^2 = 0 => normal (unitariamente diag.)
    # Caso (b): lambda = 2, -3 => sum |lam|^2 = 13 => |t_12|^2 = 0 => normal!
    # Caso (c): se ||A||_F^2 = 17 com lambda = 2, 3 => |t_12|^2 = 4 => |t_12| = 2.
    T_non = np.array([[2.0, 2.0], [0.0, 3.0]])
    assert np.isclose(frob_sq(T_non), 17.0)
    assert np.isclose(departure_from_normality(T_non), 4.0)
    T_norm = np.array([[2.0, 0.0], [0.0, -3.0]])
    assert np.isclose(frob_sq(T_norm), 13.0)
    assert np.isclose(departure_from_normality(T_norm), 0.0)
    print("[OK] verify_checkpoint_15_1")


def verify_worked_example_15_3():
    """Exemplo 15.3: Diagonalizacao unitaria de matriz normal real nao simetrica sobre C."""
    s2 = math.sqrt(2.0)
    A = np.array([[1.0, -2.0], [2.0, 1.0]], dtype=np.complex128)
    # Normalidade: A* A = A A* = 5 I_2
    A_star = np.conj(A.T)
    assert np.allclose(A_star @ A, 5.0 * np.eye(2))
    assert np.allclose(A @ A_star, 5.0 * np.eye(2))
    assert not np.allclose(A, A_star)

    # Autovalores: 1 + 2i e 1 - 2i
    # (A - (1+2i)I) = [[-2i, -2], [2, -2i]] => u1 = [1, -i]^T / sqrt(2)
    # (A - (1-2i)I) = [[ 2i, -2], [2,  2i]] => u2 = [1,  i]^T / sqrt(2)
    U = np.array([[1.0, 1.0], [-1.0j, 1.0j]], dtype=np.complex128) / s2
    Lambda = np.diag([1.0 + 2.0j, 1.0 - 2.0j])
    assert np.allclose(np.conj(U.T) @ U, np.eye(2))
    assert np.allclose(U @ Lambda @ np.conj(U.T), A)

    # Ortogonalidade <u1, u2> = u2* u1 = 0
    assert np.isclose(np.vdot(U[:, 1], U[:, 0]), 0.0)
    # Autovetores de A* com autovalores conjugados
    assert np.allclose(A_star @ U[:, 0], (1.0 - 2.0j) * U[:, 0])
    assert np.allclose(A_star @ U[:, 1], (1.0 + 2.0j) * U[:, 1])

    # Igualdade na desigualdade de Schur: |1+2i|^2 + |1-2i|^2 = 5 + 5 = 10 = ||A||_F^2
    assert np.isclose(frob_sq(A), 10.0)
    assert np.isclose(departure_from_normality(A), 0.0)
    print("[OK] verify_worked_example_15_3")


def verify_checkpoint_15_2():
    """Checkpoint 15.2: Diagonalizavel mas nao normal — B = [[1, 1], [0, 2]]."""
    B = np.array([[1.0, 1.0], [0.0, 2.0]])
    # Diagonalizavel (autovalores distintos 1 e 2)
    P = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.allclose(B, P @ np.diag([1.0, 2.0]) @ np.linalg.inv(P))
    # Nao normal: B^T B != B B^T
    assert not np.allclose(B.T @ B, B @ B.T)
    # ||B||_F^2 = 6, sum |lam|^2 = 1 + 4 = 5 => Delta(B) = 1
    assert np.isclose(frob_sq(B), 6.0)
    assert np.isclose(departure_from_normality(B), 1.0)
    print("[OK] verify_checkpoint_15_2")


def schur_2x2_exact(A):
    """Constroi decomposicao de Schur unitaria A = U T U* para matriz 2x2 complexa."""
    A = np.asarray(A, dtype=np.complex128)
    eigvals, eigvecs = np.linalg.eig(A)
    u1 = eigvecs[:, 0] / np.linalg.norm(eigvecs[:, 0])
    # Vetor unitario ortogonal a u1 em C^2: u2 = [-conj(u1[1]), conj(u1[0])]^T
    u2 = np.array([-np.conj(u1[1]), np.conj(u1[0])], dtype=np.complex128)
    U = np.column_stack([u1, u2])
    T = np.conj(U.T) @ A @ U
    return U, T


def verify_codewalk_15():
    """Replica e valida o bloco codewalk executavel do cap15."""
    # Caso 1: matriz normal real nao simetrica [[1, -2], [2, 1]]
    A_norm = np.array([[1.0, -2.0], [2.0, 1.0]], dtype=np.complex128)
    U_n, T_n = schur_2x2_exact(A_norm)
    assert np.allclose(np.conj(U_n.T) @ U_n, np.eye(2))
    assert np.allclose(U_n @ T_n @ np.conj(U_n.T), A_norm)
    assert abs(T_n[1, 0]) < 1e-12
    assert abs(T_n[0, 1]) < 1e-12  # Normal => T e diagonal!
    comm_n = np.linalg.norm(np.conj(A_norm.T) @ A_norm - A_norm @ np.conj(A_norm.T), ord="fro")
    assert comm_n < 1e-12
    assert abs(departure_from_normality(A_norm)) < 1e-12

    # Caso 2: matriz defeituosa [[3, 1], [-1, 1]]
    A_def = np.array([[3.0, 1.0], [-1.0, 1.0]], dtype=np.complex128)
    U_d, T_d = schur_2x2_exact(A_def)
    assert np.allclose(np.conj(U_d.T) @ U_d, np.eye(2))
    assert np.allclose(U_d @ T_d @ np.conj(U_d.T), A_def)
    assert abs(T_d[1, 0]) < 1e-12
    assert np.isclose(abs(T_d[0, 1]) ** 2, 4.0)
    assert np.isclose(departure_from_normality(A_def), 4.0)
    print("[OK] verify_codewalk_15")


def verify_exercises_cap15():
    """Exercicios 1, 2, 3 e 4 do cap15."""
    # Ex 1 (warmup): testar normalidade e deficit de normalidade em tres matrizes 2x2
    M1 = np.array([[2.0, 1.0j], [1.0j, 2.0]], dtype=np.complex128)  # normal complexa!
    # Conferir: M1* = [[2, -i], [-i, 2]]; M1* M1 = [[5, 0], [0, 5]] = M1 M1*
    M1_star = np.conj(M1.T)
    assert np.allclose(M1_star @ M1, M1 @ M1_star)
    assert np.isclose(np.linalg.norm(M1_star @ M1 - M1 @ M1_star, ord="fro"), 0.0)
    assert np.isclose(departure_from_normality(M1), 0.0)
    # Autovalores de M1: 2 + i e 2 - i => |lam|^2 = 5 + 5 = 10 = ||M1||_F^2
    assert np.isclose(frob_sq(M1), 10.0)

    M2 = np.array([[0.0, -3.0], [3.0, 0.0]], dtype=np.complex128)  # anti-simetrica real => normal
    M2_star = np.conj(M2.T)
    assert np.allclose(M2_star @ M2, M2 @ M2_star)
    assert np.isclose(departure_from_normality(M2), 0.0)
    assert np.isclose(frob_sq(M2), 18.0)

    M3 = np.array([[1.0, 3.0], [0.0, 4.0]], dtype=np.complex128)  # diagonalizavel nao normal
    M3_star = np.conj(M3.T)
    comm3 = M3_star @ M3 - M3 @ M3_star
    # M3* M3 = [[1, 3], [3, 25]], M3 M3* = [[10, 12], [12, 16]] => diff = [[-9, -9], [-9, 9]]
    assert np.allclose(comm3, np.array([[-9.0, -9.0], [-9.0, 9.0]]))
    assert np.isclose(np.linalg.norm(comm3, ord="fro"), 18.0)
    assert np.isclose(frob_sq(M3), 26.0)
    assert np.isclose(departure_from_normality(M3), 9.0)

    # Ex 2 (fading): Schur 3x3 de A = [[5, 2, 0], [-1, 0, 1], [1, -2, 4]]
    s2 = math.sqrt(2.0)
    s3 = math.sqrt(3.0)
    A2 = np.array([[5.0, 2.0, 0.0], [-1.0, 0.0, 1.0], [1.0, -2.0, 4.0]])
    V1 = np.array(
        [
            [1.0 / s2, 1.0 / s2, 0.0],
            [0.0, 0.0, 1.0],
            [1.0 / s2, -1.0 / s2, 0.0],
        ]
    )
    assert np.allclose(V1.T @ V1, np.eye(3))
    M_mid = V1.T @ A2 @ V1
    M_mid_exp = np.array([[5.0, 1.0, 0.0], [0.0, 4.0, 2.0 * s2], [0.0, -s2, 0.0]])
    assert np.allclose(M_mid, M_mid_exp)

    # Reducao do bloco 2x2 [[4, 2 sqrt(2)], [-sqrt(2), 0]]:
    W2 = np.array([[-s2, 1.0], [1.0, s2]]) / s3
    W = np.eye(3)
    W[1:, 1:] = W2
    U2 = V1 @ W
    T2 = U2.T @ A2 @ U2
    T2_exp = np.array(
        [
            [5.0, -math.sqrt(2.0 / 3.0), 1.0 / s3],
            [0.0, 2.0, -3.0 * s2],
            [0.0, 0.0, 2.0],
        ]
    )
    assert np.allclose(U2.T @ U2, np.eye(3))
    assert np.allclose(T2, T2_exp)
    assert np.allclose(U2 @ T2 @ U2.T, A2)
    # Desigualdade de Schur: ||A2||_F^2 = 52, sum |lam|^2 = 25 + 4 + 4 = 33, Delta = 19
    assert np.isclose(frob_sq(A2), 52.0)
    assert np.isclose(departure_from_normality(A2), 19.0)
    assert np.isclose(T2_exp[0, 1] ** 2 + T2_exp[0, 2] ** 2 + T2_exp[1, 2] ** 2, 19.0)

    # Ex 3 (proof): verificacao numerica das propriedades (a) e (b)
    # Normal com autovalores reais -> autoadjunto; com |lambda|=1 -> unitario
    U_rand = np.array([[1.0, 1.0], [-1.0j, 1.0j]], dtype=np.complex128) / s2
    H_mat = U_rand @ np.diag([3.0, -1.0]) @ np.conj(U_rand.T)
    assert np.allclose(H_mat, np.conj(H_mat.T))
    Uni_mat = U_rand @ np.diag([1.0j, (3.0 + 4.0j) / 5.0]) @ np.conj(U_rand.T)
    assert np.allclose(np.conj(Uni_mat.T) @ Uni_mat, np.eye(2))

    # Ex 4 (interleaved): Forma Real de Schur de A4 = [[1, -2, 3], [4, 0, 1], [0, 1, 2]]
    A4 = np.array([[1.0, -2.0, 3.0], [4.0, 0.0, 1.0], [0.0, 1.0, 2.0]])
    Q4 = np.array([[1.0, 2.0, 2.0], [2.0, -2.0, 1.0], [2.0, 1.0, -2.0]]) / 3.0
    assert np.allclose(Q4.T @ Q4, np.eye(3))
    assert np.allclose(np.poly(A4), np.array([1.0, -3.0, 9.0, -27.0]))
    R4 = Q4.T @ A4 @ Q4
    R4_exp = np.array([[3.0, 3.0, 0.0], [0.0, 0.0, -3.0], [0.0, 3.0, 0.0]])
    assert np.allclose(R4, R4_exp)
    assert np.allclose(Q4 @ R4 @ Q4.T, A4)
    # ||A4||_F^2 = 36, sum |lam|^2 = 9 + 9 + 9 = 27 => Delta(A4) = 9 = 3^2
    assert np.isclose(frob_sq(A4), 36.0)
    assert np.isclose(departure_from_normality(A4), 9.0)
    assert not np.allclose(A4.T @ A4, A4 @ A4.T)
    print("[OK] verify_exercises_cap15")


if __name__ == "__main__":
    verify_ill_conditioned_eigenvectors()
    verify_worked_example_15_1()
    verify_worked_example_15_2()
    verify_checkpoint_15_1()
    verify_worked_example_15_3()
    verify_checkpoint_15_2()
    verify_codewalk_15()
    verify_exercises_cap15()
    print("ALL CAP15 VERIFICATIONS PASSED.")
