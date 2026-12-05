"""Script de verificacao computacional para o Capitulo 01 (algebra-linear).

Verifica 100% dos calculos numericos de cap01.yaml:
- Checkpoint 1 (sistema 2x2 da animacao linhas-vs-colunas-2d e variante singular)
- Exemplo trabalhado 1.1 (sistema 3x3 e variante com colunas coplanares)
- Exemplo trabalhado 1.2 (produto AB 3x2 por 2x2 sob as 4 perspectivas)
- Armadilha da nao comutatividade, divisores de zero e falha de cancelamento
- Checkpoint 2 (associatividade (uv^T)x vs u(v^T x) e contagem de multiplicacoes)
- Codewalk executavel (4 funcoes do produto matricial em NumPy)
- Exercicios 1, 2, 3 e 4 (todos os calculos numericos e contraexemplos)

Compativel com Python 3.9+ e NumPy 2.0+.
"""

from typing import Tuple
import numpy as np


def verify_checkpoint_1_sistema_2x2() -> None:
    """Verifica o sistema 2x2 da animacao e a perturbacao colinear."""
    A = np.array([[2.0, -1.0], [-1.0, 2.0]])
    b = np.array([0.0, 3.0])
    x_esperado = np.array([1.0, 2.0])

    # Solucao exata
    x = np.linalg.solve(A, b)
    assert np.allclose(x, x_esperado), f"Esperado {x_esperado}, obtido {x}"

    # Visao por colunas: x1*a1 + x2*a2 = b
    a1, a2 = A[:, 0], A[:, 1]
    assert np.allclose(x[0] * a1 + x[1] * a2, b)

    # Visao por linhas: r_i^T x = b_i
    for i in range(2):
        assert np.isclose(np.dot(A[i, :], x), b[i])

    # Variante singular: a2' = (-1, 0.5)^T = -0.5 * a1
    a2_alt = np.array([-1.0, 0.5])
    assert np.allclose(a2_alt, -0.5 * a1)
    A_alt = np.column_stack([a1, a2_alt])
    assert np.linalg.matrix_rank(A_alt) == 1
    assert np.linalg.matrix_rank(np.column_stack([A_alt, b])) == 2  # sem solucao


def verify_worked_example_1_1_sistema_3x3() -> None:
    """Verifica o Exemplo 1.1: sistema 3x3 nas duas visoes e variante coplanar."""
    A = np.array(
        [
            [1.0, 2.0, 0.0],
            [2.0, 5.0, 1.0],
            [1.0, 2.0, 3.0],
        ]
    )
    b = np.array([5.0, 15.0, 14.0])
    x_esperado = np.array([1.0, 2.0, 3.0])

    x = np.linalg.solve(A, b)
    assert np.allclose(x, x_esperado)

    # Visao por colunas
    comb = x[0] * A[:, 0] + x[1] * A[:, 1] + x[2] * A[:, 2]
    assert np.allclose(comb, b)

    # Visao por linhas
    for i in range(3):
        assert np.isclose(np.dot(A[i, :], x), b[i])

    # Variante coplanar: a3' = a1 + a2 = (3, 7, 3)^T
    a3_alt = A[:, 0] + A[:, 1]
    assert np.allclose(a3_alt, [3.0, 7.0, 3.0])
    A_alt = np.column_stack([A[:, 0], A[:, 1], a3_alt])
    assert np.linalg.matrix_rank(A_alt) == 2
    # Toda coluna tem 1a e 3a coordenadas iguais; b tem b1 = 5 != 14 = b3
    assert np.allclose(A_alt[0, :], A_alt[2, :])
    assert not np.isclose(b[0], b[2])
    assert np.linalg.matrix_rank(np.column_stack([A_alt, b])) == 3


def produto_entrada_a_entrada(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    m, n = A.shape
    n_b, p = B.shape
    assert n == n_b
    C = np.zeros((m, p), dtype=float)
    for i in range(m):
        for j in range(p):
            C[i, j] = float(np.dot(A[i, :], B[:, j]))
    return C


def produto_por_colunas(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    m, n = A.shape
    n_b, p = B.shape
    assert n == n_b
    C = np.zeros((m, p), dtype=float)
    for j in range(p):
        col = np.zeros(m, dtype=float)
        for k in range(n):
            col += B[k, j] * A[:, k]
        C[:, j] = col
    return C


def produto_por_linhas(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    m, n = A.shape
    n_b, p = B.shape
    assert n == n_b
    C = np.zeros((m, p), dtype=float)
    for i in range(m):
        row = np.zeros(p, dtype=float)
        for k in range(n):
            row += A[i, k] * B[k, :]
        C[i, :] = row
    return C


def produto_por_externos(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    m, n = A.shape
    n_b, p = B.shape
    assert n == n_b
    C = np.zeros((m, p), dtype=float)
    for k in range(n):
        C += np.outer(A[:, k], B[k, :])
    return C


def verify_worked_example_1_2_quatro_visoes() -> None:
    """Verifica o Exemplo 1.2: produto AB (3x2 por 2x2) sob as 4 perspectivas."""
    A = np.array([[1.0, 2.0], [0.0, 3.0], [-1.0, 1.0]])
    B = np.array([[2.0, -1.0], [4.0, 1.0]])
    C_esperado = np.array([[10.0, 1.0], [12.0, 3.0], [2.0, 2.0]])

    assert np.allclose(A @ B, C_esperado)
    assert np.allclose(produto_entrada_a_entrada(A, B), C_esperado)
    assert np.allclose(produto_por_colunas(A, B), C_esperado)
    assert np.allclose(produto_por_linhas(A, B), C_esperado)
    assert np.allclose(produto_por_externos(A, B), C_esperado)

    # Termos individuais dos produtos externos
    E1 = np.outer(A[:, 0], B[0, :])
    E2 = np.outer(A[:, 1], B[1, :])
    assert np.allclose(E1, [[2.0, -1.0], [0.0, 0.0], [-2.0, 1.0]])
    assert np.allclose(E2, [[8.0, 2.0], [12.0, 3.0], [4.0, 1.0]])
    assert np.allclose(E1 + E2, C_esperado)

    # Linhas individuais como combinacoes das linhas de B
    assert np.allclose(1.0 * B[0, :] + 2.0 * B[1, :], [10.0, 1.0])
    assert np.allclose(0.0 * B[0, :] + 3.0 * B[1, :], [12.0, 3.0])
    assert np.allclose(-1.0 * B[0, :] + 1.0 * B[1, :], [2.0, 2.0])


def verify_pitfall_nao_comutatividade() -> None:
    """Verifica contraexemplos de nao comutatividade, divisores de zero e cancelamento."""
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[1.0, 0.0], [0.0, 0.0]])
    Z = np.zeros((2, 2))

    assert not np.allclose(A, Z)
    assert not np.allclose(B, Z)
    assert np.allclose(A @ B, Z)
    assert np.allclose(B @ A, A)
    assert not np.allclose(A @ B, B @ A)
    assert np.allclose(A @ A, Z)  # nilpotente
    assert np.allclose(A @ B, A @ Z) and not np.allclose(B, Z)


def verify_checkpoint_2_associatividade_custo() -> None:
    """Verifica (u v^T) x == u (v^T x) e contagem de multiplicacoes para n=100."""
    rng = np.random.default_rng(42)
    n = 100
    u = rng.normal(size=n)
    v = rng.normal(size=n)
    x = rng.normal(size=n)

    esq = np.einsum("ij,j->i", np.outer(u, v), x)
    dir_ = u * float(np.dot(v, x))
    assert np.allclose(esq, dir_)

    mult_esq = n * n + n * n  # formar u v^T (n^2) + produto matriz-vetor (n^2)
    mult_dir = n + n  # produto interno v^T x (n) + escalar * u (n)
    assert mult_esq == 20000
    assert mult_dir == 200
    assert mult_esq // mult_dir == 100


def verify_exercise_1() -> None:
    """Verifica o Exercicio 1: span em R^3."""
    a1 = np.array([1.0, 0.0, 2.0])
    a2 = np.array([0.0, 1.0, -1.0])
    a3 = np.array([2.0, -1.0, 5.0])
    b1 = np.array([3.0, -2.0, 8.0])
    b2 = np.array([1.0, 1.0, 0.0])

    # b1 = 3*a1 - 2*a2
    assert np.allclose(3.0 * a1 - 2.0 * a2, b1)
    # a3 = 2*a1 - a2
    assert np.allclose(2.0 * a1 - 1.0 * a2, a3)
    # b2 nao pertence a span(a1, a2)
    M = np.column_stack([a1, a2])
    assert np.linalg.matrix_rank(M) == 2
    assert np.linalg.matrix_rank(np.column_stack([M, b1])) == 2
    assert np.linalg.matrix_rank(np.column_stack([M, a3])) == 2
    assert np.linalg.matrix_rank(np.column_stack([M, b2])) == 3

    # Equacao do plano: 2x1 - x2 - x3 = 0
    normal = np.array([2.0, -1.0, -1.0])
    for v in (a1, a2, a3, b1):
        assert np.isclose(np.dot(normal, v), 0.0)
    assert not np.isclose(np.dot(normal, b2), 0.0)


def verify_exercise_2() -> None:
    """Verifica o Exercicio 2: produtos externos e associatividade."""
    A = np.array([[2.0, -1.0, 1.0], [1.0, 3.0, 0.0]])
    B = np.array([[1.0, 2.0], [0.0, -1.0], [3.0, 1.0]])
    x = np.array([2.0, -1.0])

    E1 = np.outer(A[:, 0], B[0, :])
    E2 = np.outer(A[:, 1], B[1, :])
    E3 = np.outer(A[:, 2], B[2, :])
    assert np.allclose(E1, [[2.0, 4.0], [1.0, 2.0]])
    assert np.allclose(E2, [[0.0, 1.0], [0.0, -3.0]])
    assert np.allclose(E3, [[3.0, 1.0], [0.0, 0.0]])

    AB = E1 + E2 + E3
    AB_esperado = np.array([[5.0, 6.0], [1.0, -1.0]])
    assert np.allclose(AB, AB_esperado)
    assert np.allclose(produto_por_colunas(A, B), AB_esperado)

    # (AB)x vs A(Bx)
    Bx = B @ x
    assert np.allclose(Bx, [0.0, 1.0, 5.0])
    y1 = AB @ x
    y2 = A @ Bx
    assert np.allclose(y1, [4.0, 3.0])
    assert np.allclose(y2, [4.0, 3.0])


def verify_exercise_3() -> None:
    """Verifica numericamente o Exercicio 3 (selecao de colunas/linhas por e_j)."""
    A = np.array([[3.0, -2.0, 5.0], [1.0, 4.0, -1.0]])
    m, n = A.shape
    I_n = np.eye(n)
    I_m = np.eye(m)
    for j in range(n):
        assert np.allclose(A @ I_n[:, j], A[:, j])
    for i in range(m):
        assert np.allclose(I_m[i, :] @ A, A[i, :])


def verify_exercise_4() -> Tuple[np.ndarray, np.ndarray]:
    """Verifica o Exercicio 4: falha de identidades classicas e blocos M^k."""
    A = np.array([[1.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0, 0.0], [1.0, 0.0]])

    lhs_sq = (A + B) @ (A + B)
    rhs_sq_falso = A @ A + 2.0 * (A @ B) + B @ B
    rhs_sq_real = A @ A + A @ B + B @ A + B @ B
    assert np.allclose(A @ B, [[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(B @ A, [[0.0, 0.0], [1.0, 1.0]])
    assert np.allclose(lhs_sq, [[2.0, 1.0], [1.0, 1.0]])
    assert np.allclose(rhs_sq_real, lhs_sq)
    assert np.allclose(rhs_sq_falso, [[3.0, 1.0], [0.0, 0.0]])
    assert not np.allclose(lhs_sq, rhs_sq_falso)

    lhs_diff = A @ A - B @ B
    rhs_diff = (A - B) @ (A + B)
    assert np.allclose(lhs_diff, [[1.0, 1.0], [0.0, 0.0]])
    assert np.allclose(rhs_diff, [[2.0, 1.0], [-1.0, -1.0]])
    assert not np.allclose(lhs_diff, rhs_diff)

    # Matriz em blocos M = [[I2, C], [0, I2]]
    I2 = np.eye(2)
    Z2 = np.zeros((2, 2))
    C = np.array([[1.0, 2.0], [-1.0, 3.0]])
    M = np.block([[I2, C], [Z2, I2]])
    N = np.block([[I2, -C], [Z2, I2]])

    M2 = M @ M
    assert np.allclose(M2, np.block([[I2, 2.0 * C], [Z2, I2]]))
    Mk = np.eye(4)
    for k in range(1, 6):
        Mk = Mk @ M
        assert np.allclose(Mk, np.block([[I2, k * C], [Z2, I2]]))
    assert np.allclose(M @ N, np.eye(4))
    assert np.allclose(N @ M, np.eye(4))
    return M2, N


def main() -> None:
    verify_checkpoint_1_sistema_2x2()
    verify_worked_example_1_1_sistema_3x3()
    verify_worked_example_1_2_quatro_visoes()
    verify_pitfall_nao_comutatividade()
    verify_checkpoint_2_associatividade_custo()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    print("cap01_verify.py: todas as verificacoes passaram com sucesso!")


if __name__ == "__main__":
    main()
