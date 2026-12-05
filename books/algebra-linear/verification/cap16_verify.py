"""Verificação computacional do Capítulo 16:
Teorema Espectral (Real e Complexo), Operadores Autoadjuntos e Unitários.

Compatível com Python 3.9+ e NumPy 2.0 (sem sintaxe X | Y).
"""

import math
import numpy as np


def verify_worked_example_16_1():
    """Exemplo 16.1: Diagonalização ortogonal de matriz simétrica 3x3 com autovalor repetido."""
    A = np.array(
        [
            [3.0, -1.0, 1.0],
            [-1.0, 3.0, -1.0],
            [1.0, -1.0, 3.0],
        ]
    )
    assert np.allclose(A, A.T, atol=1e-12), "A deve ser simétrica"

    # Estrutura A = 2*I + u u^T com u = [1, -1, 1]^T
    u = np.array([1.0, -1.0, 1.0])
    assert np.allclose(A, 2.0 * np.eye(3) + np.outer(u, u), atol=1e-12)

    # Autovalores exatos: 5, 2, 2
    eigvals = np.linalg.eigvalsh(A)
    expected_eigs = np.array([2.0, 2.0, 5.0])
    assert np.allclose(eigvals, expected_eigs, atol=1e-12)

    # Base ortonormal explícita via Gram-Schmidt no autoespaço E_2
    q1 = np.array([1.0, -1.0, 1.0]) / math.sqrt(3.0)
    v1 = np.array([1.0, 1.0, 0.0])
    v2 = np.array([1.0, 0.0, -1.0])
    # Verificar que v1, v2 estão em E_2
    assert np.allclose(A @ v1, 2.0 * v1, atol=1e-12)
    assert np.allclose(A @ v2, 2.0 * v2, atol=1e-12)

    q2 = v1 / np.linalg.norm(v1)
    w2 = v2 - np.dot(v2, q2) * q2  # [1/2, -1/2, -1]
    assert np.allclose(w2, np.array([0.5, -0.5, -1.0]), atol=1e-12)
    q3 = w2 / np.linalg.norm(w2)  # [1, -1, -2] / sqrt(6)
    assert np.allclose(q3, np.array([1.0, -1.0, -2.0]) / math.sqrt(6.0), atol=1e-12)

    Q = np.column_stack([q1, q2, q3])
    Lambda = np.diag([5.0, 2.0, 2.0])

    assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-12)
    assert np.allclose(Q @ Lambda @ Q.T, A, atol=1e-12)
    assert np.isclose(np.trace(A), 9.0, atol=1e-12)
    assert np.isclose(np.linalg.det(A), 20.0, atol=1e-12)
    print("[OK] verify_worked_example_16_1")


def verify_checkpoint_16_1():
    """Checkpoint 16.1: Rotação de 90 graus J (anti-autoadjunta real, espectro +-i)."""
    J = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert np.allclose(J.T, -J, atol=1e-12), "J deve ser antissimétrica"
    assert np.allclose(J.T @ J, np.eye(2), atol=1e-12), "J é ortogonal"

    # Para todo x real, <Jx, x> = 0
    rng = np.random.default_rng(161)
    for _ in range(20):
        x = rng.normal(size=2)
        assert abs(float(np.dot(J @ x, x))) < 1e-12

    # Sobre C, autovalores são +i e -i
    eigs_c = np.linalg.eigvals(J.astype(np.complex128))
    eigs_sorted = sorted(eigs_c, key=lambda z: z.imag)
    assert np.allclose(eigs_sorted, [-1j, 1j], atol=1e-12)
    print("[OK] verify_checkpoint_16_1")


def verify_worked_example_16_2():
    """Exemplo 16.2: Decomposição espectral em projetores ortogonais e cálculo funcional."""
    A = np.array(
        [
            [3.0, -1.0, 1.0],
            [-1.0, 3.0, -1.0],
            [1.0, -1.0, 3.0],
        ]
    )
    q1 = np.array([1.0, -1.0, 1.0]) / math.sqrt(3.0)
    P1 = np.outer(q1, q1)
    P2 = np.eye(3) - P1

    expected_P1 = (1.0 / 3.0) * np.array(
        [[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]]
    )
    expected_P2 = (1.0 / 3.0) * np.array(
        [[2.0, 1.0, -1.0], [1.0, 2.0, 1.0], [-1.0, 1.0, 2.0]]
    )
    assert np.allclose(P1, expected_P1, atol=1e-12)
    assert np.allclose(P2, expected_P2, atol=1e-12)

    # Propriedades dos projetores espectrais
    assert np.allclose(P1 @ P1, P1, atol=1e-12)
    assert np.allclose(P2 @ P2, P2, atol=1e-12)
    assert np.allclose(P1 @ P2, np.zeros((3, 3)), atol=1e-12)
    assert np.allclose(P1 + P2, np.eye(3), atol=1e-12)
    assert np.allclose(5.0 * P1 + 2.0 * P2, A, atol=1e-12)

    # Cálculo funcional: A^{-1} = (1/5) P1 + (1/2) P2
    A_inv_func = (1.0 / 5.0) * P1 + (1.0 / 2.0) * P2
    expected_A_inv = (1.0 / 10.0) * np.array(
        [[4.0, 1.0, -1.0], [1.0, 4.0, 1.0], [-1.0, 1.0, 4.0]]
    )
    assert np.allclose(A_inv_func, expected_A_inv, atol=1e-12)
    assert np.allclose(A @ A_inv_func, np.eye(3), atol=1e-12)
    assert np.allclose(A_inv_func, np.linalg.inv(A), atol=1e-12)

    # Cálculo funcional: A^{1/2} = sqrt(5) P1 + sqrt(2) P2
    A_sqrt = math.sqrt(5.0) * P1 + math.sqrt(2.0) * P2
    assert np.allclose(A_sqrt, A_sqrt.T, atol=1e-12)
    assert np.allclose(A_sqrt @ A_sqrt, A, atol=1e-12)
    print("[OK] verify_worked_example_16_2")


def verify_rayleigh_weyl_and_pitfall():
    """Quociente de Rayleigh, Courant-Fischer, Weyl, Checkpoint 16.2 e Armadilha não normal."""
    A = np.diag([5.0, 2.0, 2.0])
    v = np.array([1.0, 1.0, 0.0])
    R_v = float((v @ A @ v) / (v @ v))
    assert np.isclose(R_v, 3.5, atol=1e-12)
    assert 2.0 <= R_v <= 5.0

    # Verificar Weyl com 50 perturbações simétricas de norma espectral <= 0.3
    rng = np.random.default_rng(162)
    eigs_A = np.sort(np.linalg.eigvalsh(A))[::-1]
    for _ in range(50):
        M = rng.normal(size=(3, 3))
        E = 0.5 * (M + M.T)
        norm_E = float(np.linalg.norm(E, 2))
        E = E * (0.3 / norm_E)
        eigs_AE = np.sort(np.linalg.eigvalsh(A + E))[::-1]
        assert np.all(np.abs(eigs_AE - eigs_A) <= 0.3 + 1e-12)
        assert eigs_AE[1] >= 1.7 - 1e-12

    # Armadilha não normal: bloco de Jordan 2x2 perturbado por eps = 1e-4
    J2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    eps = 1e-4
    E_nn = np.array([[0.0, 0.0], [eps, 0.0]])
    assert np.isclose(np.linalg.norm(E_nn, 2), eps, atol=1e-15)
    eigs_nn = np.sort(np.linalg.eigvals(J2 + E_nn).real)
    assert np.allclose(eigs_nn, [-1e-2, 1e-2], atol=1e-12)
    print("[OK] verify_rayleigh_weyl_and_pitfall")


def verify_exercises_cap16():
    """Verificação de todos os 4 exercícios do Capítulo 16."""
    # Exercício 1 (warmup): A = [[2, 2], [2, -1]]
    A1 = np.array([[2.0, 2.0], [2.0, -1.0]])
    q1 = np.array([2.0, 1.0]) / math.sqrt(5.0)
    q2 = np.array([-1.0, 2.0]) / math.sqrt(5.0)
    P1 = np.outer(q1, q1)
    P2 = np.outer(q2, q2)
    assert np.allclose(P1, np.array([[4.0, 2.0], [2.0, 1.0]]) / 5.0, atol=1e-12)
    assert np.allclose(P2, np.array([[1.0, -2.0], [-2.0, 4.0]]) / 5.0, atol=1e-12)
    assert np.allclose(P1 + P2, np.eye(2), atol=1e-12)
    assert np.allclose(P1 @ P2, np.zeros((2, 2)), atol=1e-12)
    assert np.allclose(3.0 * P1 - 2.0 * P2, A1, atol=1e-12)
    A1_pow4 = (3.0 ** 4) * P1 + ((-2.0) ** 4) * P2
    expected_A1_pow4 = np.array([[68.0, 26.0], [26.0, 29.0]])
    assert np.allclose(A1_pow4, expected_A1_pow4, atol=1e-12)
    assert np.allclose(np.linalg.matrix_power(A1, 4), expected_A1_pow4, atol=1e-12)

    # Exercício 2 (fading): Forma canônica ortogonal da permutação cíclica em R^3
    Q_cyc = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert np.allclose(Q_cyc.T @ Q_cyc, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(Q_cyc), 1.0, atol=1e-12)
    assert np.isclose(np.trace(Q_cyc), 0.0, atol=1e-12)

    u1 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    u2 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    u3 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    U = np.column_stack([u1, u2, u3])
    assert np.allclose(U.T @ U, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(U), -1.0, atol=1e-12) or np.isclose(
        abs(np.linalg.det(U)), 1.0, atol=1e-12
    )
    # Ajustar sinal de u3 se quisermos R(+2pi/3) = [[-1/2, -sqrt(3)/2], [sqrt(3)/2, -1/2]]
    canon = U.T @ Q_cyc @ U
    # Vamos checar qual sinal de u3 dá sen(+2pi/3) = +sqrt(3)/2 na posição (2,1)
    u3_pos = np.array([-1.0, -1.0, 2.0]) / math.sqrt(6.0)
    U_pos = np.column_stack([u1, u2, u3_pos])
    canon_pos = U_pos.T @ Q_cyc @ U_pos
    theta = 2.0 * math.pi / 3.0
    R_theta = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(theta), -math.sin(theta)],
            [0.0, math.sin(theta), math.cos(theta)],
        ]
    )
    # Conferir qual dos dois coincide com R(+2pi/3)
    if np.allclose(canon, R_theta, atol=1e-12):
        chosen_u3 = u3
    else:
        assert np.allclose(canon_pos, R_theta, atol=1e-12)
        chosen_u3 = u3_pos
    # Confirmar u3 escolhido para documentar com precisão no YAML
    assert np.allclose(chosen_u3, np.array([-1.0, -1.0, 2.0]) / math.sqrt(6.0), atol=1e-12) or np.allclose(
        chosen_u3, np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0), atol=1e-12
    )
    print("  [INFO] Ex 16.2 u3 para R(+2pi/3):", np.round(chosen_u3 * math.sqrt(6.0), 6))

    # Exercício 3 (proof): Entrelaçamento de Cauchy na matriz do Exemplo 16.1
    A3 = np.array([[3.0, -1.0, 1.0], [-1.0, 3.0, -1.0], [1.0, -1.0, 3.0]])
    B3 = A3[:2, :2]  # [[3, -1], [-1, 3]]
    eigs_A3 = np.sort(np.linalg.eigvalsh(A3))[::-1]  # [5, 2, 2]
    eigs_B3 = np.sort(np.linalg.eigvalsh(B3))[::-1]  # [4, 2]
    assert np.allclose(eigs_A3, [5.0, 2.0, 2.0], atol=1e-12)
    assert np.allclose(eigs_B3, [4.0, 2.0], atol=1e-12)
    assert eigs_A3[0] >= eigs_B3[0] >= eigs_A3[1] >= eigs_B3[1] >= eigs_A3[2]

    # Exercício 4 (interleaved): Reflexão de Householder com v = [1, 2, 2]^T
    v = np.array([1.0, 2.0, 2.0])
    Pv = np.outer(v, v) / float(np.dot(v, v))
    Pv_perp = np.eye(3) - Pv
    H = np.eye(3) - 2.0 * Pv
    expected_H = (1.0 / 9.0) * np.array(
        [[7.0, -4.0, -4.0], [-4.0, 1.0, -8.0], [-4.0, -8.0, 1.0]]
    )
    assert np.allclose(H, expected_H, atol=1e-12)
    assert np.allclose(H, H.T, atol=1e-12)
    assert np.allclose(H.T @ H, np.eye(3), atol=1e-12)
    assert np.allclose(H, Pv_perp - Pv, atol=1e-12)
    assert np.isclose(np.linalg.det(H), -1.0, atol=1e-12)
    assert np.isclose(np.trace(H), 1.0, atol=1e-12)
    assert np.allclose(np.sort(np.linalg.eigvalsh(H)), [-1.0, 1.0, 1.0], atol=1e-12)
    print("[OK] verify_exercises_cap16")


def main():
    verify_worked_example_16_1()
    verify_checkpoint_16_1()
    verify_worked_example_16_2()
    verify_rayleigh_weyl_and_pitfall()
    verify_exercises_cap16()
    print("Todas as verificações do Capítulo 16 passaram com sucesso!")


if __name__ == "__main__":
    main()
