"""Verificacao computacional de todos os exemplos, checkpoints e exercicios do cap03.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import numpy as np


def rref(A, tol=1e-12):
    """Calcula a forma escalonada reduzida por linhas R = rref(A) e indices de colunas pivo."""
    M = np.array(A, dtype=float).copy()
    m, n = M.shape
    pivots = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        # Pivoteamento parcial para estabilidade
        p = row + int(np.argmax(np.abs(M[row:, col])))
        if abs(M[p, col]) <= tol:
            continue
        if p != row:
            M[[row, p], :] = M[[p, row], :]
        M[row, :] = M[row, :] / M[row, col]
        for i in range(m):
            if i != row:
                M[i, :] = M[i, :] - M[i, col] * M[row, :]
        pivots.append(col)
        row += 1
    M[np.abs(M) <= tol] = 0.0
    return M, pivots


def verify_worked_example_3_1():
    """Exemplo 3.1: Forma escalonada reduzida R, solucoes especiais e solucao geral x = xp + xh."""
    A = np.array(
        [
            [1.0, 2.0, 2.0, 2.0],
            [2.0, 4.0, 6.0, 8.0],
            [3.0, 6.0, 8.0, 10.0],
        ]
    )
    b = np.array([1.0, 5.0, 6.0])

    R, pivs = rref(A)
    R_exp = np.array(
        [
            [1.0, 2.0, 0.0, -2.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    assert pivs == [0, 2]
    assert np.allclose(R, R_exp)
    assert np.linalg.matrix_rank(A) == 2

    # Matriz aumentada [A | b]
    Ab_rref, _ = rref(np.column_stack([A, b]))
    assert np.allclose(Ab_rref[:, :4], R_exp)
    assert np.allclose(Ab_rref[:, 4], np.array([-2.0, 1.5, 0.0]))

    xp = np.array([-2.0, 0.0, 1.5, 0.0])
    s1 = np.array([-2.0, 1.0, 0.0, 0.0])
    s2 = np.array([2.0, 0.0, -2.0, 1.0])

    assert np.allclose(A @ xp, b)
    assert np.allclose(A @ s1, np.zeros(3))
    assert np.allclose(A @ s2, np.zeros(3))
    for t1, t2 in [(3.0, -1.0), (-2.5, 4.0)]:
        x = xp + t1 * s1 + t2 * s2
        assert np.allclose(A @ x, b)

    # Vetor inconsistente b_inc = [1, 5, 7]^T (b3 != b1 + b2)
    b_inc = np.array([1.0, 5.0, 7.0])
    Ab_inc_rref, pivs_inc = rref(np.column_stack([A, b_inc]))
    assert 4 in pivs_inc
    print("[OK] verify_worked_example_3_1")


def verify_worked_example_3_2():
    """Exemplo 3.2: Bases, dimensoes, ortogonalidade e decomposicao x = xr + xn nos 4 subespacos."""
    A = np.array(
        [
            [1.0, 2.0, 2.0, 2.0],
            [2.0, 4.0, 6.0, 8.0],
            [3.0, 6.0, 8.0, 10.0],
        ]
    )
    # Matriz de eliminacao E tal que E A = R
    E = np.array(
        [
            [3.0, -1.0, 0.0],
            [-1.0, 0.5, 0.0],
            [-1.0, -1.0, 1.0],
        ]
    )
    R_exp = np.array(
        [
            [1.0, 2.0, 0.0, -2.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    assert np.allclose(E @ A, R_exp)

    # Bases dos 4 subespacos fundamentais
    col_basis = [A[:, 0], A[:, 2]]  # [1,2,3]^T, [2,6,8]^T
    row_basis = [R_exp[0, :], R_exp[1, :]]  # [1,2,0,-2]^T, [0,0,1,2]^T
    null_basis = [np.array([-2.0, 1.0, 0.0, 0.0]), np.array([2.0, 0.0, -2.0, 1.0])]
    left_null_basis = [np.array([-1.0, -1.0, 1.0])]

    # Conferir posto e dimensoes: r=2, n-r=2, m-r=1
    assert np.linalg.matrix_rank(np.column_stack(col_basis)) == 2
    assert np.linalg.matrix_rank(np.column_stack(row_basis)) == 2
    assert np.linalg.matrix_rank(np.column_stack(null_basis)) == 2
    assert np.allclose(A.T @ left_null_basis[0], np.zeros(4))

    # Ortogonalidade fundamental: Im(A^T) _|_ ker(A) em R^4 e Im(A) _|_ ker(A^T) em R^3
    for rv in row_basis:
        for nv in null_basis:
            assert np.isclose(np.dot(rv, nv), 0.0)
    for cv in col_basis:
        for lnv in left_null_basis:
            assert np.isclose(np.dot(cv, lnv), 0.0)

    # Decomposicao ortogonal x = xr + xn e bijecao Im(A^T) -> Im(A)
    xr = np.array([1.0, 2.0, 1.0, 0.0])  # 1*row1 + 1*row2
    xn = np.array([-4.0, 1.0, 2.0, -1.0])  # 1*s1 - 1*s2
    x = xr + xn  # [-3, 3, 3, -1]
    assert np.allclose(x, np.array([-3.0, 3.0, 3.0, -1.0]))
    assert np.isclose(np.dot(xr, xn), 0.0)
    assert np.allclose(A @ xn, np.zeros(3))
    assert np.allclose(A @ x, A @ xr)
    assert np.allclose(A @ xr, np.array([7.0, 16.0, 23.0]))
    # Conferir que Ax = [7, 16, 23]^T e ortogonal a ker(A^T) = span{[-1, -1, 1]^T}
    assert np.isclose(np.dot(A @ xr, left_null_basis[0]), 0.0)
    print("[OK] verify_worked_example_3_2")


def verify_checkpoints():
    """Checkpoints 3.1 (Im(R) != Im(A)) e 3.2 (dimensoes em matriz 5x8)."""
    # Contraexemplo 2x2: A = [[1, 2], [2, 4]], R = [[1, 2], [0, 0]]
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    R, _ = rref(A)
    assert np.allclose(R, np.array([[1.0, 2.0], [0.0, 0.0]]))
    # [1, 2]^T esta em Im(A), mas nao em Im(R) = span{[1, 0]^T}
    assert np.isclose(A[1, 0], 2.0) and np.isclose(R[1, 0], 0.0)

    # Checkpoint 3.2: m=5, n=8, dim ker(A^T) = 2 => r = 3, dim ker(A) = 5
    m, n, dim_left_null = 5, 8, 2
    r = m - dim_left_null
    dim_null = n - r
    assert r == 3 and dim_null == 5
    print("[OK] verify_checkpoints")


def verify_exercise_1():
    """Exercicio 1 (warmup): rref, posto, solucao geral e consistencia em matriz 3x4."""
    A = np.array(
        [
            [1.0, -1.0, 2.0, 1.0],
            [2.0, -2.0, 5.0, 4.0],
            [-1.0, 1.0, 0.0, 3.0],
        ]
    )
    R, pivs = rref(A)
    R_exp = np.array(
        [
            [1.0, -1.0, 0.0, -3.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    assert pivs == [0, 2]
    assert np.allclose(R, R_exp)
    assert np.linalg.matrix_rank(A) == 2

    # Condicao de consistencia: L3 + L1 - 2*(L2 - 2*L1) = 5*L1 - 2*L2 + L3 = 0
    left_null = np.array([5.0, -2.0, 1.0])
    assert np.allclose(A.T @ left_null, np.zeros(4))

    # b1 consistente: 5*(1) - 2*(3) + 1 = 0 -> b1 = [1, 3, 1]^T
    b1 = np.array([1.0, 3.0, 1.0])
    assert np.isclose(np.dot(left_null, b1), 0.0)
    Ab1_rref, _ = rref(np.column_stack([A, b1]))
    assert np.allclose(Ab1_rref[:, 4], np.array([-1.0, 1.0, 0.0]))
    xp = np.array([-1.0, 0.0, 1.0, 0.0])
    s1 = np.array([1.0, 1.0, 0.0, 0.0])
    s2 = np.array([3.0, 0.0, -2.0, 1.0])
    assert np.allclose(A @ xp, b1)
    assert np.allclose(A @ s1, np.zeros(3))
    assert np.allclose(A @ s2, np.zeros(3))

    # b2 inconsistente: b2 = [1, 3, 2]^T (5 - 6 + 2 = 1 != 0)
    b2 = np.array([1.0, 3.0, 2.0])
    assert not np.isclose(np.dot(left_null, b2), 0.0)
    _, pivs_b2 = rref(np.column_stack([A, b2]))
    assert 4 in pivs_b2
    print("[OK] verify_exercise_1")


def verify_exercise_2():
    """Exercicio 2 (fading): Os 4 subespacos de uma matriz 3x5 de posto 2."""
    A = np.array(
        [
            [1.0, 3.0, 0.0, 2.0, -1.0],
            [2.0, 6.0, 1.0, 5.0, 1.0],
            [1.0, 3.0, 2.0, 4.0, 5.0],
        ]
    )
    # R = [[1, 3, 0, 2, -1], [0, 0, 1, 1, 3], [0, 0, 0, 0, 0]]
    R, pivs = rref(A)
    R_exp = np.array(
        [
            [1.0, 3.0, 0.0, 2.0, -1.0],
            [0.0, 0.0, 1.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    assert pivs == [0, 2]
    assert np.allclose(R, R_exp)

    # E tal que E A = R:
    # L2 <- L2 - 2 L1 = [0, 0, 1, 1, 3]
    # L3 <- L3 - L1 = [0, 0, 2, 2, 6]; L3 <- L3 - 2 L2' = [0,0,0,0,0]
    # Logo L3_final = L3 - L1 - 2(L2 - 2L1) = 3 L1 - 2 L2 + L3
    E = np.array(
        [
            [1.0, 0.0, 0.0],
            [-2.0, 1.0, 0.0],
            [3.0, -2.0, 1.0],
        ]
    )
    assert np.allclose(E @ A, R_exp)

    col_basis = [A[:, 0], A[:, 2]]
    row_basis = [R_exp[0, :], R_exp[1, :]]
    null_basis = [
        np.array([-3.0, 1.0, 0.0, 0.0, 0.0]),
        np.array([-2.0, 0.0, -1.0, 1.0, 0.0]),
        np.array([1.0, 0.0, -3.0, 0.0, 1.0]),
    ]
    left_null_basis = [np.array([3.0, -2.0, 1.0])]

    for rv in row_basis:
        for nv in null_basis:
            assert np.isclose(np.dot(rv, nv), 0.0)
    for nv in null_basis:
        assert np.allclose(A @ nv, np.zeros(3))
    for cv in col_basis:
        assert np.isclose(np.dot(cv, left_null_basis[0]), 0.0)
    assert np.allclose(A.T @ left_null_basis[0], np.zeros(5))
    print("[OK] verify_exercise_2")


def verify_exercise_3():
    """Exercicio 3 (proof): Verificacao numerica de posto(A^T A) = posto(A) e posto(AB) <= min(posto(A), posto(B))."""
    rng = np.random.default_rng(7)
    for shape in [(4, 3), (3, 5), (5, 5)]:
        A = rng.integers(-3, 4, size=shape).astype(float)
        assert np.linalg.matrix_rank(A.T @ A) == np.linalg.matrix_rank(A)
    A_sing = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])
    B_sing = np.array([[1.0, 1.0], [0.0, 2.0], [1.0, 3.0]])
    assert np.linalg.matrix_rank(A_sing.T @ A_sing) == np.linalg.matrix_rank(A_sing) == 2
    assert np.linalg.matrix_rank(A_sing @ B_sing) <= min(
        np.linalg.matrix_rank(A_sing), np.linalg.matrix_rank(B_sing)
    )
    print("[OK] verify_exercise_3")


def verify_exercise_4():
    """Exercicio 4 (interleaved cap01+cap02+cap03): PA = LU de matriz 3x3 singular, 4 subespacos e solucao de norma minima em Im(A^T)."""
    A = np.array(
        [
            [1.0, 2.0, 1.0],
            [2.0, 4.0, 3.0],
            [3.0, 6.0, 4.0],
        ]
    )
    # Com pivoteamento parcial:
    # Col 1: max |a_{i1}| = 3 na linha 3 -> troca L1 <-> L3
    # [[3, 6, 4], [2, 4, 3], [1, 2, 1]]
    # l21 = 2/3 -> L2 = [0, 0, 1/3]
    # l31 = 1/3 -> L3 = [0, 0, -1/3]
    # Para manter numeros inteiros limpos sem pivoteamento (ou com troca simples),
    # vamos construir uma matriz 3x3 singular em que pivoteamento parcial da numeros exatos!
    A = np.array(
        [
            [2.0, 2.0, 4.0],
            [4.0, 2.0, 6.0],
            [2.0, 0.0, 2.0],
        ]
    )
    # Col 1: max = 4 na linha 2 -> troca L1 <-> L2:
    # [[4, 2, 6], [2, 2, 4], [2, 0, 2]]
    # l21 = 0.5 -> L2 = [0, 1, 1]
    # l31 = 0.5 -> L3 = [0, -1, -1]
    # Col 2: |1| = |-1| -> sem troca (argmax escolhe primeiro: linha 2)!
    # l32 = -1 -> L3 = [0, 0, 0]!
    # P = [[0,1,0],[1,0,0],[0,0,1]]
    # L = [[1,0,0],[0.5,1,0],[0.5,-1,1]]
    # U = [[4,2,6],[0,1,1],[0,0,0]]
    P = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    L = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, -1.0, 1.0]])
    U = np.array([[4.0, 2.0, 6.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    assert np.allclose(P @ A, L @ U)

    # Ultima linha de L^{-1} P gera ker(A^T):
    LinvP = np.linalg.inv(L) @ P
    # L^{-1} = [[1,0,0],[-0.5,1,0],[-1,1,1]] -> L^{-1} P = [[0,1,0],[1,-0.5,0],[1,-1,1]]
    assert np.allclose(LinvP[2, :], np.array([1.0, -1.0, 1.0]))
    y_left = np.array([1.0, -1.0, 1.0])
    assert np.allclose(A.T @ y_left, np.zeros(3))

    # Bases dos 4 subespacos:
    # Im(A) = span{[2,4,2]^T, [2,2,0]^T} (colunas pivo 1 e 2 de A)
    # Im(A^T) = span{[4,2,6]^T, [0,1,1]^T} = span{[1,0,1]^T, [0,1,1]^T}
    # ker(A) = span{[-1,-1,1]^T}
    # ker(A^T) = span{[1,-1,1]^T}
    R, pivs = rref(A)
    assert pivs == [0, 1]
    assert np.allclose(R, np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    n_vec = np.array([-1.0, -1.0, 1.0])
    assert np.allclose(A @ n_vec, np.zeros(3))
    assert np.isclose(np.dot(R[0, :], n_vec), 0.0)
    assert np.isclose(np.dot(R[1, :], n_vec), 0.0)

    # Sistema Ax = b com b = [6, 6, 0]^T (y_left . b = 6 - 6 + 0 = 0, consistente!)
    b = np.array([6.0, 6.0, 0.0])
    assert np.isclose(np.dot(y_left, b), 0.0)
    # Solucao particular com x3 = 0: x2 = 3, x1 = 0 -> xp = [0, 3, 0]^T
    xp = np.array([0.0, 3.0, 0.0])
    assert np.allclose(A @ xp, b)

    # Solucao unica no espaco-linha xr = xp + t*n_vec com xr _|_ n_vec:
    # (xp + t n_vec) . n_vec = 0 => (-3) + 3t = 0 => t = 1!
    t = -np.dot(xp, n_vec) / np.dot(n_vec, n_vec)
    assert np.isclose(t, 1.0)
    xr = xp + t * n_vec  # [-1, 2, 1]^T
    assert np.allclose(xr, np.array([-1.0, 2.0, 1.0]))
    assert np.allclose(A @ xr, b)
    assert np.isclose(np.dot(xr, n_vec), 0.0)
    # Verificar Pitagoras: ||xp||_2^2 = 9 > ||xr||_2^2 = 6, pois ||xp||^2 = ||xr||^2 + ||t n_vec||^2 = 6 + 3 = 9
    assert np.isclose(np.linalg.norm(xp) ** 2, 9.0)
    assert np.isclose(np.linalg.norm(xr) ** 2, 6.0)
    assert np.isclose(np.linalg.norm(xp) ** 2, np.linalg.norm(xr) ** 2 + np.linalg.norm(xp - xr) ** 2)
    print("[OK] verify_exercise_4")


if __name__ == "__main__":
    verify_worked_example_3_1()
    verify_worked_example_3_2()
    verify_checkpoints()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    print("Todas as verificacoes do cap03 passaram com sucesso!")
