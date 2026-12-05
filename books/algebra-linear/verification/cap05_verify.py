"""Verificacao computacional de todos os exemplos, checkpoints e exercicios do cap05.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import numpy as np


def rref(A, tol=1e-12):
    """Calcula a forma escalonada reduzida por linhas R = rref(A) e colunas pivo."""
    M = np.array(A, dtype=float).copy()
    m, n = M.shape
    pivots = []
    row = 0
    for col in range(n):
        if row >= m:
            break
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


def verify_worked_example_5_1():
    """Exemplo 5.1: Extensao do conjunto LI {1 + t, t^2 - t} a uma base de P_3(R)."""
    # Coordenadas na base canonica (1, t, t^2, t^3)
    p1 = np.array([1.0, 1.0, 0.0, 0.0])    # 1 + t
    p2 = np.array([0.0, -1.0, 1.0, 0.0])   # -t + t^2
    e0 = np.array([1.0, 0.0, 0.0, 0.0])    # 1
    e1 = np.array([0.0, 1.0, 0.0, 0.0])    # t
    e2 = np.array([0.0, 0.0, 1.0, 0.0])    # t^2
    e3 = np.array([0.0, 0.0, 0.0, 1.0])    # t^3

    # Matriz aumentada [p1, p2, e0, e1, e2, e3] -> colunas pivo selecionam extensao
    M = np.column_stack([p1, p2, e0, e1, e2, e3])
    R, pivs = rref(M)
    # p1 (col 0), p2 (col 1), e0 (col 2), e3 (col 5) sao pivo!
    # Verificando: e1 = p1 - e0 (redundante); e2 = p2 + e1 = p2 + p1 - e0 (redundante)
    assert pivs == [0, 1, 2, 5]
    assert np.allclose(e1, p1 - e0)
    assert np.allclose(e2, p1 + p2 - e0)

    # Base estendida B = (1 + t, t^2 - t, 1, t^3)
    B = np.column_stack([p1, p2, e0, e3])
    assert np.linalg.matrix_rank(B) == 4
    assert np.isclose(np.linalg.det(B), 1.0)

    # Coordenadas de q(t) = 3 + 2t - t^2 + 4t^3 na base estendida B
    q = np.array([3.0, 2.0, -1.0, 4.0])
    coords = np.linalg.solve(B, q)
    # q = c1(1+t) + c2(t^2-t) + c3(1) + c4(t^3)
    # c4 = 4; c2 = -1; c1 - c2 = 2 => c1 = 1; c1 + c3 = 3 => c3 = 2
    assert np.allclose(coords, np.array([1.0, -1.0, 2.0, 4.0]))
    assert np.allclose(B @ coords, q)


def verify_worked_example_5_2():
    """Exemplo 5.2: Formula de Grassmann em R^4 para dois subespacos U e W."""
    # U = span{u1, u2, u3} com u1=[1,1,0,0], u2=[0,1,1,0], u3=[0,0,1,1]
    U_cols = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert np.linalg.matrix_rank(U_cols) == 3  # dim U = 3

    # W = {x in R^4 : x1 + x2 = 0 e x3 - x4 = 0}
    # Base de W: w1 = [1, -1, 0, 0]^T, w2 = [0, 0, 1, 1]^T
    W_cols = np.array(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ]
    )
    assert np.linalg.matrix_rank(W_cols) == 2  # dim W = 2

    # Intersecao U cap W: v = a*u1 + b*u2 + c*u3 = [a, a+b, b+c, c] satisfazendo
    # x1 + x2 = 0 => 2a + b = 0 => b = -2a
    # x3 - x4 = 0 => (b + c) - c = b = 0 => b = 0 => a = 0; c livre!
    # Logo v = c * [0, 0, 1, 1]^T = c * u3 = c * w2 -> dim(U cap W) = 1
    v_int = np.array([0.0, 0.0, 1.0, 1.0])
    assert np.isclose(v_int[0] + v_int[1], 0.0)
    assert np.isclose(v_int[2] - v_int[3], 0.0)

    # Conferir via sistema [U_cols | -W_cols] z = 0
    M_int = np.hstack([U_cols, -W_cols])
    R_int, pivs_int = rref(M_int)
    assert len(pivs_int) == 4  # 5 colunas - 4 pivos = 1 variavel livre => dim(U cap W) = 1

    # Soma U + W: posto de [U_cols | W_cols]
    UW = np.hstack([U_cols, W_cols])
    dim_sum = np.linalg.matrix_rank(UW)
    assert dim_sum == 4
    # Formula de Grassmann: dim(U + W) = 3 + 2 - 1 = 4
    assert dim_sum == 3 + 2 - 1

    # Base de U + W construida pela prova de Grassmann: (v_int, u1, u2, w1)
    B_sum = np.column_stack([v_int, U_cols[:, 0], U_cols[:, 1], W_cols[:, 0]])
    assert np.linalg.matrix_rank(B_sum) == 4


def verify_pitfall_complex_vs_real():
    """Armadilha: (1, 0) e (i, 0) em C^2 sao LD sobre C, mas LI sobre R."""
    v1 = np.array([1.0 + 0.0j, 0.0 + 0.0j])
    v2 = np.array([1.0j, 0.0 + 0.0j])
    # Sobre C: (-i)*v1 + 1*v2 = 0
    assert np.allclose((-1.0j) * v1 + v2, np.zeros(2, dtype=complex))
    # Sobre R: representacao em R^4 -> [1, 0, 0, 0]^T e [0, 1, 0, 0]^T sao LI
    M_real = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    assert np.linalg.matrix_rank(M_real) == 2


def verify_exercise_1():
    """Exercicio 1 (warmup): coordenadas de p(t) = 2t^2 - 5t + 4 na base (1, t-1, (t-1)^2)."""
    # p(t) = c0 + c1*(t - 1) + c2*(t - 1)^2
    # = (c0 - c1 + c2) + (c1 - 2*c2)*t + c2*t^2
    # Comparando com 4 - 5t + 2t^2:
    # c2 = 2; c1 - 4 = -5 => c1 = -1; c0 - (-1) + 2 = 4 => c0 = 1
    P = np.array(
        [
            [1.0, -1.0, 1.0],
            [0.0, 1.0, -2.0],
            [0.0, 0.0, 1.0],
        ]
    )
    p_std = np.array([4.0, -5.0, 2.0])
    coords = np.linalg.solve(P, p_std)
    assert np.allclose(coords, np.array([1.0, -1.0, 2.0]))

    # Verificacao pontual em t = -1, 0, 1, 3
    for t in [-1.0, 0.0, 1.0, 3.0]:
        lhs = 2.0 * t**2 - 5.0 * t + 4.0
        rhs = 1.0 - 1.0 * (t - 1.0) + 2.0 * (t - 1.0) ** 2
        assert np.isclose(lhs, rhs)


def verify_exercise_2():
    """Exercicio 2 (fading): estender {(1,2,-1,0), (2,3,0,1)} a base de R^4 e construir complementar."""
    u1 = np.array([1.0, 2.0, -1.0, 0.0])
    u2 = np.array([2.0, 3.0, 0.0, 1.0])
    I4 = np.eye(4)
    M = np.column_stack([u1, u2, I4])
    R, pivs = rref(M)
    # Colunas pivo: 0 (u1), 1 (u2), 2 (e1), 3 (e2)? Vamos checar!
    # Matriz [u1, u2, e1, e2]: linhas 3 e 4 tem [[-1, 0, 0, 0], [0, 1, 0, 0]] -> det = -1 != 0!
    assert pivs == [0, 1, 2, 3]
    B = np.column_stack([u1, u2, I4[:, 0], I4[:, 1]])
    assert np.isclose(abs(np.linalg.det(B)), 1.0)

    # Complementar W = span{e1, e2}: testar decomposicao de v = [5, 7, -2, 3]^T
    v = np.array([5.0, 7.0, -2.0, 3.0])
    c = np.linalg.solve(B, v)
    # -c1 = -2 => c1 = 2; c2 = 3;
    # c1 + 2*c2 + c3 = 5 => 2 + 6 + c3 = 5 => c3 = -3
    # 2*c1 + 3*c2 + c4 = 7 => 4 + 9 + c4 = 7 => c4 = -6
    assert np.allclose(c, np.array([2.0, 3.0, -3.0, -6.0]))
    u_part = c[0] * u1 + c[1] * u2  # [8, 13, -2, 3]
    w_part = c[2] * I4[:, 0] + c[3] * I4[:, 1]  # [-3, -6, 0, 0]
    assert np.allclose(u_part + w_part, v)
    assert np.allclose(u_part, np.array([8.0, 13.0, -2.0, 3.0]))
    assert np.allclose(w_part, np.array([-3.0, -6.0, 0.0, 0.0]))


def verify_exercise_4():
    """Exercicio 4 (interleaved): S_3, A_3 e T_3 (traco nulo) em R^{3x3} via Grassmann e coordenadas."""
    # Dimensoes em R^{3x3} (dim = 9):
    # dim S_3 = 6, dim A_3 = 3, dim T_3 = 8
    # Base canonica de S_3 (6 elementos):
    # E11, E22, E33, (E12+E21), (E13+E31), (E23+E32)
    def sym_basis():
        b = []
        for i in range(3):
            E = np.zeros((3, 3))
            E[i, i] = 1.0
            b.append(E)
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            E = np.zeros((3, 3))
            E[i, j] = 1.0
            E[j, i] = 1.0
            b.append(E)
        return b

    B_S = sym_basis()
    S_mat = np.column_stack([E.ravel() for E in B_S])
    assert np.linalg.matrix_rank(S_mat) == 6

    # Base de A_3 (3 elementos): (E12-E21), (E13-E31), (E23-E32)
    B_A = []
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        E = np.zeros((3, 3))
        E[i, j] = 1.0
        E[j, i] = -1.0
        B_A.append(E)
    A_mat = np.column_stack([E.ravel() for E in B_A])
    assert np.linalg.matrix_rank(A_mat) == 3

    # Base de T_3 (traco = 0, dim = 8): E11-E33, E22-E33 e as 6 fora da diagonal
    B_T = []
    for i in [0, 1]:
        E = np.zeros((3, 3))
        E[i, i] = 1.0
        E[2, 2] = -1.0
        B_T.append(E)
    for i in range(3):
        for j in range(3):
            if i != j:
                E = np.zeros((3, 3))
                E[i, j] = 1.0
                B_T.append(E)
    T_mat = np.column_stack([E.ravel() for E in B_T])
    assert np.linalg.matrix_rank(T_mat) == 8

    # S_3 + T_3 = R^{3x3} (dim 9), pois I_3 in S_3 nao esta em T_3 e dim T_3 = 8
    assert np.linalg.matrix_rank(np.hstack([S_mat, T_mat])) == 9
    # Grassmann: dim(S_3 cap T_3) = 6 + 8 - 9 = 5
    # Base explicita de S_3 cap T_3: E11-E33, E22-E33, E12+E21, E13+E31, E23+E32
    B_ST = [B_S[0] - B_S[2], B_S[1] - B_S[2], B_S[3], B_S[4], B_S[5]]
    ST_mat = np.column_stack([E.ravel() for E in B_ST])
    assert np.linalg.matrix_rank(ST_mat) == 5
    for E in B_ST:
        assert np.allclose(E, E.T)
        assert np.isclose(np.trace(E), 0.0)

    # A_3 esta contido em T_3 (toda antissimetrica tem diagonal nula -> traco 0)
    assert np.linalg.matrix_rank(np.hstack([A_mat, T_mat])) == 8

    # Coordenadas de M = [[2, -1, 4], [-1, 3, 0], [4, 0, -5]] (simetrica e traco 0!)
    M = np.array([[2.0, -1.0, 4.0], [-1.0, 3.0, 0.0], [4.0, 0.0, -5.0]])
    assert np.allclose(M, M.T)
    assert np.isclose(np.trace(M), 0.0)
    # Na base B_S: [2, 3, -5, -1, 4, 0]
    coords_S = np.linalg.lstsq(S_mat, M.ravel(), rcond=None)[0]
    assert np.allclose(coords_S, np.array([2.0, 3.0, -5.0, -1.0, 4.0, 0.0]))
    # Na base B_ST: [2, 3, -1, 4, 0]
    coords_ST = np.linalg.lstsq(ST_mat, M.ravel(), rcond=None)[0]
    assert np.allclose(coords_ST, np.array([2.0, 3.0, -1.0, 4.0, 0.0]))


def main():
    verify_worked_example_5_1()
    verify_worked_example_5_2()
    verify_pitfall_complex_vs_real()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_4()
    print("cap05_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
