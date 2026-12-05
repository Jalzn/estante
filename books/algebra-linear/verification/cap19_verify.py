"""Verificacao computacional de todos os exemplos, tabelas, checkpoints e exercicios do cap19.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def verify_worked_example_19_1():
    """Exemplo 19.1: Decomposicao polar exata A = U P de matriz 2x2 sem autovalores reais."""
    A = np.array([[-1.0, -2.0], [2.0, 1.0]])
    AtA = A.T @ A
    assert np.allclose(AtA, np.array([[5.0, 4.0], [4.0, 5.0]]))

    # Autovalores de A^T A sao 9 e 1 => sigma_1 = 3, sigma_2 = 1
    eigvals, eigvecs = np.linalg.eigh(AtA)
    assert np.allclose(eigvals, np.array([1.0, 9.0]))

    # Autovalores de A sao +-i*sqrt(3) (nenhum autovalor real)
    eigA = np.linalg.eigvals(A)
    assert np.allclose(np.real(eigA), np.zeros(2))
    assert np.allclose(np.sort(np.abs(np.imag(eigA))), np.array([math.sqrt(3.0), math.sqrt(3.0)]))

    # Fatores polares exatos: P = [[2, 1], [1, 2]] e U = [[0, -1], [1, 0]]
    P = np.array([[2.0, 1.0], [1.0, 2.0]])
    U = np.array([[0.0, -1.0], [1.0, 0.0]])

    assert np.allclose(P, P.T)
    assert np.all(np.linalg.eigvalsh(P) > 0.0)
    assert np.allclose(P @ P, AtA)
    assert np.allclose(U.T @ U, np.eye(2))
    assert np.isclose(np.linalg.det(U), 1.0)
    assert np.allclose(U @ P, A)

    # Passo faded: U = A P^{-1} e nao comutatividade UP != PU
    P_inv = np.linalg.inv(P)
    assert np.allclose(P_inv, np.array([[2.0, -1.0], [-1.0, 2.0]]) / 3.0)
    assert np.allclose(A @ P_inv, U)
    assert not np.allclose(U @ P, P @ U)
    assert np.allclose(P @ U, np.array([[1.0, -2.0], [2.0, -1.0]]))

    # Conferencia de determinante e valores singulares
    s = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(s, np.array([3.0, 1.0]))
    assert np.isclose(abs(np.linalg.det(A)), s[0] * s[1])
    print("[OK] verify_worked_example_19_1")


def verify_worked_example_19_2():
    """Exemplo 19.2: SVD completa, reduzida e soma de posto 1 de matriz 3x2."""
    A = np.array([[2.0, 2.0], [1.0, -1.0], [2.0, 2.0]])
    AtA = A.T @ A
    assert np.allclose(AtA, np.array([[9.0, 7.0], [7.0, 9.0]]))

    sigma1 = 4.0
    sigma2 = math.sqrt(2.0)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    v1 = np.array([inv_sqrt2, inv_sqrt2])
    v2 = np.array([inv_sqrt2, -inv_sqrt2])
    V = np.column_stack([v1, v2])

    u1 = (A @ v1) / sigma1
    u2 = (A @ v2) / sigma2
    u3 = np.array([inv_sqrt2, 0.0, -inv_sqrt2])

    assert np.allclose(u1, np.array([inv_sqrt2, 0.0, inv_sqrt2]))
    assert np.allclose(u2, np.array([0.0, 1.0, 0.0]))
    assert np.allclose(A.T @ u3, np.zeros(2))

    U_full = np.column_stack([u1, u2, u3])
    Sigma_full = np.array([[sigma1, 0.0], [0.0, sigma2], [0.0, 0.0]])

    assert np.allclose(U_full.T @ U_full, np.eye(3))
    assert np.allclose(V.T @ V, np.eye(2))
    assert np.allclose(U_full @ Sigma_full @ V.T, A)

    # SVD reduzida e soma de posto 1
    U_red = np.column_stack([u1, u2])
    Sigma_red = np.diag([sigma1, sigma2])
    assert np.allclose(U_red @ Sigma_red @ V.T, A)

    rank1_first = sigma1 * np.outer(u1, v1)
    rank1_second = sigma2 * np.outer(u2, v2)
    assert np.allclose(rank1_first, np.array([[2.0, 2.0], [0.0, 0.0], [2.0, 2.0]]))
    assert np.allclose(rank1_second, np.array([[0.0, 0.0], [1.0, -1.0], [0.0, 0.0]]))
    assert np.allclose(rank1_first + rank1_second, A)

    # Normas espectral e de Frobenius
    s = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(s, np.array([sigma1, sigma2]))
    assert np.isclose(np.linalg.norm(A, 2), 4.0)
    assert np.isclose(np.linalg.norm(A, "fro"), 3.0 * math.sqrt(2.0))
    assert np.isclose(math.sqrt(sigma1 ** 2 + sigma2 ** 2), 3.0 * math.sqrt(2.0))
    print("[OK] verify_worked_example_19_2")


def verify_pitfall_non_normal():
    """Armadilha 19.1: Cisalhamento B = [[1, 10], [0, 1]] e nilpotente N = [[0, 10], [0, 0]]."""
    N = np.array([[0.0, 10.0], [0.0, 0.0]])
    assert np.allclose(np.linalg.eigvals(N), np.array([0.0, 0.0]))
    s_N = np.linalg.svd(N, compute_uv=False)
    assert np.allclose(s_N, np.array([10.0, 0.0]))

    B = np.array([[1.0, 10.0], [0.0, 1.0]])
    assert np.allclose(np.linalg.eigvals(B), np.array([1.0, 1.0]))
    s_B = np.linalg.svd(B, compute_uv=False)
    # Formula fechada: sigma_1,2 = (sqrt(104) +- 10) / 2 = sqrt(26) +- 5 -> espere: conferir!
    # Tr(B^T B) = 1 + 101 = 102, det(B^T B) = 1 => lambda = 51 +- sqrt(2600) = 51 +- 10*sqrt(26)
    # (5 + sqrt(26))^2 = 25 + 26 + 10*sqrt(26) = 51 + 10*sqrt(26) -> EXATO!
    s1_exact = math.sqrt(26.0) + 5.0
    s2_exact = math.sqrt(26.0) - 5.0
    assert np.isclose(s_B[0], s1_exact)
    assert np.isclose(s_B[1], s2_exact)
    assert np.isclose(s1_exact, 10.099019513592784, atol=1e-12)
    assert np.isclose(s2_exact, 0.0990195135927845, atol=1e-12)
    assert np.isclose(s_B[0] * s_B[1], 1.0)
    print("[OK] verify_pitfall_non_normal")


def verify_checkpoints_cap19():
    """Checkpoints 19.1 e 19.2: liberdade de fase/rotacao e desigualdade rho(A) <= sigma_1(A)."""
    # Checkpoint 1: inverter sinais de u_j e v_j preserva A; sigma repetido permite rotacao no subespaco
    A = np.array([[2.0, 2.0], [1.0, -1.0], [2.0, 2.0]])
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    U_flip = U.copy()
    Vt_flip = Vt.copy()
    U_flip[:, 0] *= -1.0
    Vt_flip[0, :] *= -1.0
    assert np.allclose(U_flip @ np.diag(s) @ Vt_flip, A)

    # Identidade 2x2 tem sigma_1 = sigma_2 = 1; qualquer Q ortogonal da I = Q I Q^T
    theta = 0.7
    Q = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    assert np.allclose(Q @ np.eye(2) @ Q.T, np.eye(2))

    # Checkpoint 2: rho(A) <= sigma_1(A) com igualdade em normais e desigualdade estrita em cisalhamento
    M_normal = np.array([[0.0, -2.0], [2.0, 0.0]])
    rho_n = float(np.max(np.abs(np.linalg.eigvals(M_normal))))
    sig1_n = float(np.linalg.svd(M_normal, compute_uv=False)[0])
    assert np.isclose(rho_n, 2.0) and np.isclose(sig1_n, 2.0)

    M_shear = np.array([[1.0, 10.0], [0.0, 1.0]])
    rho_s = float(np.max(np.abs(np.linalg.eigvals(M_shear))))
    sig1_s = float(np.linalg.svd(M_shear, compute_uv=False)[0])
    assert rho_s < sig1_s
    print("[OK] verify_checkpoints_cap19")


def verify_exercises_cap19():
    """Exercicios 19.1 a 19.4."""
    # Ex 1: A = [[3, 2, 2], [2, 3, -2]] (2x3, posto 2)
    A1 = np.array([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])
    AAt = A1 @ A1.T
    assert np.allclose(AAt, np.array([[17.0, 8.0], [8.0, 17.0]]))
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    u1 = np.array([inv_sqrt2, inv_sqrt2])
    u2 = np.array([inv_sqrt2, -inv_sqrt2])
    U1 = np.column_stack([u1, u2])
    v1 = (A1.T @ u1) / 5.0
    v2 = (A1.T @ u2) / 3.0
    v3 = np.array([-2.0, 2.0, 1.0]) / 3.0
    assert np.allclose(v1, np.array([inv_sqrt2, inv_sqrt2, 0.0]))
    assert np.allclose(v2, np.array([1.0, -1.0, 4.0]) / (3.0 * math.sqrt(2.0)))
    assert np.allclose(A1 @ v3, np.zeros(2))
    V1 = np.column_stack([v1, v2, v3])
    Sigma1 = np.array([[5.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    assert np.allclose(U1.T @ U1, np.eye(2))
    assert np.allclose(V1.T @ V1, np.eye(3))
    assert np.allclose(U1 @ Sigma1 @ V1.T, A1)
    assert np.isclose(np.linalg.norm(A1, 2), 5.0)
    assert np.isclose(np.linalg.norm(A1, "fro"), math.sqrt(34.0))

    # Ex 2: Matriz singular 2x2 A2 = [[1, 2], [-2, -4]] (posto 1)
    # A2^T A2 = [[5, 10], [10, 20]] => autovalores 25 e 0 => sigma_1 = 5, sigma_2 = 0
    # P = sqrt(A2^T A2) = (1/5) * [[5, 10], [10, 20]] = [[1, 2], [2, 4]]
    # v1 = [1, 2]^T / sqrt(5), v2 = [-2, 1]^T / sqrt(5)
    # u1 = A2 v1 / 5 = [1, -2]^T / sqrt(5), u2 = [2, 1]^T / sqrt(5)
    # Duas escolhas ortogonais para U:
    #   U_plus  = u1 v1^T + u2 v2^T = (1/5)[[-3, 4], [-4, -3]] (det = +1)
    #   U_minus = u1 v1^T - u2 v2^T = [[1, 0], [0, -1]]        (det = -1)
    A2 = np.array([[1.0, 2.0], [-2.0, -4.0]])
    P2 = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert np.allclose(P2 @ P2, A2.T @ A2)
    assert np.all(np.linalg.eigvalsh(P2) >= -1e-12)

    U_plus = np.array([[-3.0, 4.0], [-4.0, -3.0]]) / 5.0
    U_minus = np.array([[1.0, 0.0], [0.0, -1.0]])
    for U_cand, det_exp in [(U_plus, 1.0), (U_minus, -1.0)]:
        assert np.allclose(U_cand.T @ U_cand, np.eye(2))
        assert np.isclose(np.linalg.det(U_cand), det_exp)
        assert np.allclose(U_cand @ P2, A2)

    # Decomposicao polar a esquerda A2 = Q U_minus com Q = sqrt(A2 A2^T) = [[1, -2], [-2, 4]]
    Q2 = np.array([[1.0, -2.0], [-2.0, 4.0]])
    assert np.allclose(Q2 @ Q2, A2 @ A2.T)
    assert np.allclose(Q2 @ U_minus, A2)
    assert np.allclose(Q2 @ U_plus, A2)

    # Ex 3: Teste numerico de A normal <=> UP = PU (sobre C)
    A3_norm = np.array([[1.0 + 1j, 2.0], [-2.0, 1.0 + 1j]])
    assert np.allclose(A3_norm.conj().T @ A3_norm, A3_norm @ A3_norm.conj().T)
    U3, s3, Vh3 = np.linalg.svd(A3_norm)
    U_pol3 = U3 @ Vh3
    P_pol3 = Vh3.conj().T @ np.diag(s3) @ Vh3
    assert np.allclose(U_pol3 @ P_pol3, P_pol3 @ U_pol3)
    eig3 = np.sort(np.abs(np.linalg.eigvals(A3_norm)))[::-1]
    assert np.allclose(s3, eig3)

    # Ex 4: Cisalhamento B_t = [[1, t], [0, 1]] para t = 3 (e geral t > 0)
    for t in [1.0, 3.0, 10.0]:
        Bt = np.array([[1.0, t], [0.0, 1.0]])
        s_bt = np.linalg.svd(Bt, compute_uv=False)
        s1_t = (math.sqrt(t * t + 4.0) + t) / 2.0
        s2_t = (math.sqrt(t * t + 4.0) - t) / 2.0
        assert np.allclose(s_bt, np.array([s1_t, s2_t]))
        assert np.isclose(s1_t * s2_t, abs(np.linalg.det(Bt)))
        assert np.isclose(s1_t ** 2 + s2_t ** 2, 2.0 + t * t)
        assert np.isclose(np.linalg.norm(Bt, "fro") ** 2, 2.0 + t * t)
    print("[OK] verify_exercises_cap19")


def main():
    verify_worked_example_19_1()
    verify_worked_example_19_2()
    verify_pitfall_non_normal()
    verify_checkpoints_cap19()
    verify_exercises_cap19()
    print("ALL CAP19 CHECKS PASSED")


if __name__ == "__main__":
    main()
