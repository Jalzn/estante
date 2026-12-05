"""Verificação computacional do Capítulo 17:
Formas Bilineares, Formas Quadráticas, Lei da Inércia de Sylvester e Matrizes Positivas.

Compatível com Python 3.9+ e NumPy 2.0 (sem sintaxe X | Y).
"""

import math
import numpy as np


def cholesky_superior(A):
    """Fatoração de Cholesky A = R^T R do zero (R triangular superior com diagonal > 0)."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n) or not np.allclose(A, A.T, atol=1e-12):
        raise ValueError("A matriz deve ser quadrada e simétrica.")
    R = np.zeros((n, n), dtype=float)
    for i in range(n):
        soma_diag = float(np.dot(R[:i, i], R[:i, i]))
        radicando = A[i, i] - soma_diag
        if radicando <= 1e-14:
            raise ValueError(
                "Matriz não é definida positiva (falha na linha %d: radicando=%.6g)."
                % (i + 1, radicando)
            )
        R[i, i] = math.sqrt(radicando)
        for j in range(i + 1, n):
            soma_off = float(np.dot(R[:i, i], R[:i, j]))
            R[i, j] = (A[i, j] - soma_off) / R[i, i]
    return R


def verify_congruence_vs_similarity_and_lab():
    """Armadilha congruência vs. semelhança e parâmetros iniciais do laboratório interativo."""
    I2 = np.eye(2)
    P = 2.0 * np.eye(2)
    assert np.allclose(P.T @ I2 @ P, 4.0 * I2, atol=1e-12)
    assert np.allclose(np.linalg.inv(P) @ I2 @ P, I2, atol=1e-12)

    # Lab default: a=2.0, b=0.8, c=1.2
    a, b, c = 2.0, 0.8, 1.2
    A_lab = np.array([[a, b], [b, c]])
    det_lab = float(np.linalg.det(A_lab))
    assert np.isclose(det_lab, 1.76, atol=1e-12)
    eigs_lab = np.sort(np.linalg.eigvalsh(A_lab))[::-1]
    # Autovalores: (3.2 +- sqrt(0.8^2 + 4*0.8^2)) / 2 = 1.6 +- 0.4*sqrt(5)
    assert np.allclose(
        eigs_lab, [1.6 + 0.4 * math.sqrt(5.0), 1.6 - 0.4 * math.sqrt(5.0)], atol=1e-12
    )
    b_crit = math.sqrt(a * c)
    assert np.isclose(b_crit, math.sqrt(2.4), atol=1e-12)
    print("[OK] verify_congruence_vs_similarity_and_lab")


def verify_worked_example_17_1():
    """Exemplo 17.1: Completamento de quadrados (congruência) e inércia de Sylvester."""
    A = np.array(
        [
            [1.0, 2.0, 1.0],
            [2.0, 3.0, 2.0],
            [1.0, 2.0, 2.0],
        ]
    )
    U = np.array([[1.0, 2.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    P = np.linalg.inv(U)
    expected_P = np.array([[1.0, -2.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(P, expected_P, atol=1e-12)

    D = P.T @ A @ P
    assert np.allclose(D, np.diag([1.0, -1.0, 1.0]), atol=1e-12)

    # Conferir autovalores reais: 2 positivos, 1 negativo (inércia (2, 1, 0))
    eigs = np.sort(np.linalg.eigvalsh(A))[::-1]
    assert np.sum(eigs > 1e-12) == 2
    assert np.sum(eigs < -1e-12) == 1
    assert np.isclose(np.linalg.det(A), -1.0, atol=1e-12)
    assert np.isclose(np.trace(A), 6.0, atol=1e-12)
    print("  [INFO] Ex 17.1 autovalores:", np.round(eigs, 4))
    print("[OK] verify_worked_example_17_1")


def verify_worked_example_17_2_and_checkpoints():
    """Exemplo 17.2 (Cholesky 3x3), Checkpoint 17.2 (falha) e Armadilha semidefinida."""
    R_true = np.array([[2.0, -1.0, 3.0], [0.0, 3.0, -2.0], [0.0, 0.0, 2.0]])
    A = R_true.T @ R_true
    expected_A = np.array(
        [
            [4.0, -2.0, 6.0],
            [-2.0, 10.0, -9.0],
            [6.0, -9.0, 17.0],
        ]
    )
    assert np.allclose(A, expected_A, atol=1e-12)

    # Menores principais líderes (Critério de Sylvester)
    d1 = float(np.linalg.det(A[:1, :1]))
    d2 = float(np.linalg.det(A[:2, :2]))
    d3 = float(np.linalg.det(A))
    assert np.isclose(d1, 4.0, atol=1e-12)
    assert np.isclose(d2, 36.0, atol=1e-12)
    assert np.isclose(d3, 144.0, atol=1e-12)

    # Cholesky do zero vs. NumPy
    R_calc = cholesky_superior(A)
    assert np.allclose(R_calc, R_true, atol=1e-12)
    assert np.allclose(R_calc.T @ R_calc, A, atol=1e-12)
    assert np.allclose(np.linalg.cholesky(A).T, R_true, atol=1e-12)

    # Resolução de Ax = b com solução inteira x = [1, 2, 1]^T
    x_true = np.array([1.0, 2.0, 1.0])
    b = A @ x_true  # [6, 9, 5]^T
    assert np.allclose(b, np.array([6.0, 9.0, 5.0]), atol=1e-12)
    y = np.linalg.solve(R_calc.T, b)  # [3, 4, 2]^T
    assert np.allclose(y, np.array([3.0, 4.0, 2.0]), atol=1e-12)
    x_sol = np.linalg.solve(R_calc, y)
    assert np.allclose(x_sol, x_true, atol=1e-12)

    # Checkpoint 17.2: alterando a_33 de 17 para 12
    A_bad = A.copy()
    A_bad[2, 2] = 12.0
    failed = False
    try:
        cholesky_superior(A_bad)
    except ValueError as err:
        failed = True
        assert "linha 3" in str(err)
    assert failed, "Cholesky deve falhar na linha 3 para a_33 = 12"
    eigs_bad = np.linalg.eigvalsh(A_bad)
    assert np.sum(eigs_bad > 1e-12) == 2 and np.sum(eigs_bad < -1e-12) == 1

    # Armadilha semidefinida: diag(0, -1) tem menores líderes 0 e 0, mas não é >= 0
    A_pit = np.diag([0.0, -1.0])
    assert np.isclose(np.linalg.det(A_pit[:1, :1]), 0.0, atol=1e-12)
    assert np.isclose(np.linalg.det(A_pit), 0.0, atol=1e-12)
    assert float(np.array([0.0, 1.0]) @ A_pit @ np.array([0.0, 1.0])) == -1.0
    print("[OK] verify_worked_example_17_2_and_checkpoints")


def verify_codewalk_17_1():
    """Verifica o exemplo numérico do bloco codewalk (Cholesky vs. autovalores e raiz quadrada)."""
    A = np.array(
        [
            [4.0, -2.0, 6.0],
            [-2.0, 10.0, -9.0],
            [6.0, -9.0, 17.0],
        ]
    )
    R = cholesky_superior(A)
    eigs, Q = np.linalg.eigh(A)
    assert np.all(eigs > 0.0)
    A_sqrt = Q @ np.diag(np.sqrt(eigs)) @ Q.T
    assert np.allclose(A_sqrt @ A_sqrt, A, atol=1e-12)
    assert np.allclose(R.T @ R, A, atol=1e-12)
    # R e A_sqrt são fatores distintos: R é triangular superior, A_sqrt é simétrica
    assert not np.allclose(R, A_sqrt, atol=1e-2)
    print("[OK] verify_codewalk_17_1")


def verify_exercises_cap17():
    """Verificação de todos os 4 exercícios do Capítulo 17."""
    # Exercício 1 (warmup): q(x1, x2) = 5 x1^2 + 4 x1 x2 + 2 x2^2 = 6
    A1 = np.array([[5.0, 2.0], [2.0, 2.0]])
    eigs1 = np.sort(np.linalg.eigvalsh(A1))[::-1]
    assert np.allclose(eigs1, [6.0, 1.0], atol=1e-12)
    q1 = np.array([2.0, 1.0]) / math.sqrt(5.0)
    q2 = np.array([-1.0, 2.0]) / math.sqrt(5.0)
    Q1 = np.column_stack([q1, q2])
    assert np.allclose(Q1.T @ A1 @ Q1, np.diag([6.0, 1.0]), atol=1e-12)
    R1 = cholesky_superior(A1)
    expected_R1 = np.array(
        [
            [math.sqrt(5.0), 2.0 / math.sqrt(5.0)],
            [0.0, math.sqrt(6.0 / 5.0)],
        ]
    )
    assert np.allclose(R1, expected_R1, atol=1e-12)

    # Exercício 2 (fading): A(alpha) = [[2, -2, 0], [-2, 5, alpha], [0, alpha, 4]]
    def make_A(alpha):
        return np.array([[2.0, -2.0, 0.0], [-2.0, 5.0, alpha], [0.0, alpha, 4.0]])

    for alpha in [0.0, 3.0, -3.0]:
        A_a = make_A(alpha)
        assert np.isclose(np.linalg.det(A_a), 24.0 - 2.0 * alpha * alpha, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(A_a) > 0.0)

    # Caso limite alpha = 2*sqrt(3) -> semidefinida positiva (2, 0, 1)
    eigs_crit = np.linalg.eigvalsh(make_A(2.0 * math.sqrt(3.0)))
    assert np.sum(eigs_crit > 1e-10) == 2 and np.sum(np.abs(eigs_crit) < 1e-10) == 1

    # alpha = 4 -> indefinida (2, 1, 0), det = -8
    A_4 = make_A(4.0)
    assert np.isclose(np.linalg.det(A_4), -8.0, atol=1e-12)
    eigs_4 = np.linalg.eigvalsh(A_4)
    assert np.sum(eigs_4 > 1e-12) == 2 and np.sum(eigs_4 < -1e-12) == 1

    # Exercício 3 (proof): checagem numérica em A do Ex 17.2
    A3 = np.array([[4.0, -2.0, 6.0], [-2.0, 10.0, -9.0], [6.0, -9.0, 17.0]])
    A3_inv = np.linalg.inv(A3)
    assert np.all(np.linalg.eigvalsh(A3_inv) > 0.0)
    for i in range(3):
        assert A3[i, i] > 0.0
        for j in range(i + 1, 3):
            assert abs(A3[i, j]) < math.sqrt(A3[i, i] * A3[j, j])

    # Exercício 4 (interleaved): Gram G = M^T M vs. QR reduzida e Cholesky
    M = np.array(
        [
            [1.0, 1.0],
            [1.0, 2.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ]
    )
    G = M.T @ M
    assert np.allclose(G, np.array([[4.0, 4.0], [4.0, 6.0]]), atol=1e-12)
    R_chol = cholesky_superior(G)
    expected_R_chol = np.array([[2.0, 2.0], [0.0, math.sqrt(2.0)]])
    assert np.allclose(R_chol, expected_R_chol, atol=1e-12)

    Q_qr, R_qr = np.linalg.qr(M, mode="reduced")
    # Normalizar sinais da diagonal de R_qr para ficar > 0
    signs = np.sign(np.diag(R_qr))
    R_qr_pos = np.diag(signs) @ R_qr
    Q_qr_pos = Q_qr @ np.diag(signs)
    assert np.allclose(Q_qr_pos @ R_qr_pos, M, atol=1e-12)
    assert np.allclose(R_qr_pos, R_chol, atol=1e-12)
    print("[OK] verify_exercises_cap17")


def main():
    verify_congruence_vs_similarity_and_lab()
    verify_worked_example_17_1()
    verify_worked_example_17_2_and_checkpoints()
    verify_codewalk_17_1()
    verify_exercises_cap17()
    print("Todas as verificações do Capítulo 17 passaram com sucesso!")


if __name__ == "__main__":
    main()
