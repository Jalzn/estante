"""Verificacao computacional de todos os exemplos, codewalk, checkpoints e exercicios do cap06.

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


def verify_worked_example_6_1():
    """Exemplo 6.1: T(p)(t) = t*p'(t) - p(t) em P_3(R)."""
    # Na base canonica (1, t, t^2, t^3):
    # T(1) = -1, T(t) = 0, T(t^2) = t^2, T(t^3) = 2*t^3
    A = np.diag([-1.0, 0.0, 1.0, 2.0])
    assert np.linalg.matrix_rank(A) == 3

    # Testar sobre p(t) = 3 + 5t - 2t^2 + 4t^3
    p = np.array([3.0, 5.0, -2.0, 4.0])
    Tp = A @ p  # [-3, 0, -2, 8] -> -3 - 2t^2 + 8t^3
    assert np.allclose(Tp, np.array([-3.0, 0.0, -2.0, 8.0]))

    # Verificacao simbolica/pontual: t*p'(t) - p(t)
    ts = np.linspace(-2.0, 2.0, 9)
    p_val = 3.0 + 5.0 * ts - 2.0 * ts**2 + 4.0 * ts**3
    dp_val = 5.0 - 4.0 * ts + 12.0 * ts**2
    Tp_val = -3.0 - 2.0 * ts**2 + 8.0 * ts**3
    assert np.allclose(ts * dp_val - p_val, Tp_val)

    # Nucleo: span{t} (dim 1); Imagem: span{1, t^2, t^3} (dim 3)
    k = np.array([0.0, 1.0, 0.0, 0.0])
    assert np.allclose(A @ k, np.zeros(4))
    assert 1 + 3 == 4


def verify_worked_example_6_2():
    """Exemplo 6.2: Projecao obliqua P em R^3 sobre U = span{(1,0,1), (0,1,1)} ao longo de W = span{(1,1,1)}."""
    u1 = np.array([1.0, 0.0, 1.0])
    u2 = np.array([0.0, 1.0, 1.0])
    w1 = np.array([1.0, 1.0, 1.0])
    B = np.column_stack([u1, u2, w1])
    assert np.isclose(np.linalg.det(B), -1.0)

    # P(u1) = u1, P(u2) = u2, P(w1) = 0 => P = B @ diag(1, 1, 0) @ B^{-1}
    P = B @ np.diag([1.0, 1.0, 0.0]) @ np.linalg.inv(B)
    # Conferir entradas exatas:
    # e1 = u1 + u2 - w1? Vamos checar: (1,0,1) + (0,1,1) - (1,1,1) = (0,0,1) = e3!
    # Entao e3 = u1 + u2 - w1 => P(e3) = u1 + u2 = [1, 1, 2]^T
    # e1 = u1 - e3 = -u2 + w1 => P(e1) = -u2 = [0, -1, -1]^T? Ops! Vamos conferir!
    # u1 - e3 = (1,0,1) - (0,0,1) = (1,0,0) = e1. E e3 = u1 + u2 - w1, logo
    # e1 = u1 - (u1 + u2 - w1) = -u2 + w1 => P(e1) = -u2 = [0, -1, -1]^T!
    # e2 = u2 - e3 = -u1 + w1 => P(e2) = -u1 = [-1, 0, -1]^T!
    P_exp = np.array(
        [
            [0.0, -1.0, 1.0],
            [-1.0, 0.0, 1.0],
            [-1.0, -1.0, 2.0],
        ]
    )
    assert np.allclose(P, P_exp)
    assert np.allclose(P @ P, P)
    assert np.allclose(P @ u1, u1)
    assert np.allclose(P @ u2, u2)
    assert np.allclose(P @ w1, np.zeros(3))

    # Aplicacao a v = [2, 5, 4]^T
    v = np.array([2.0, 5.0, 4.0])
    Pv = P @ v  # [-1, 2, 1]^T
    ker_part = v - Pv  # [3, 3, 3]^T = 3 * w1
    assert np.allclose(Pv, np.array([-1.0, 2.0, 1.0]))
    assert np.allclose(ker_part, 3.0 * w1)
    assert np.allclose(Pv, -1.0 * u1 + 2.0 * u2)


def verify_commutator_and_checkpoint_6_2():
    """Equacao (6.2) e Checkpoint 6.2: [D, M_t] = I e D o J = I vs. J o D != I em polinomios."""
    # Em P_3(R) -> P_4(R):
    # Derivacao D: P_4 -> P_3 (4 x 5)
    D_4to3 = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 4.0],
        ]
    )
    # Derivacao D: P_3 -> P_2 (3 x 4)
    D_3to2 = D_4to3[:3, :4]
    # Multiplicacao por t: M_t: P_3 -> P_4 (5 x 4) e P_2 -> P_3 (4 x 3)
    Mt_3to4 = np.vstack([np.zeros((1, 4)), np.eye(4)])
    Mt_2to3 = np.vstack([np.zeros((1, 3)), np.eye(3)])

    # (D o M_t - M_t o D) em P_3(R) = I_4
    comm = D_4to3 @ Mt_3to4 - Mt_2to3 @ D_3to2
    assert np.allclose(comm, np.eye(4))

    # Integracao J(p)(t) = int_0^t p(s) ds: P_3 -> P_4 (5 x 4) e P_2 -> P_3 (4 x 3)
    J_3to4 = np.zeros((5, 4))
    for k in range(4):
        J_3to4[k + 1, k] = 1.0 / (k + 1)
    J_2to3 = J_3to4[:4, :3]

    # D o J = I_4 em P_3(R)
    assert np.allclose(D_4to3 @ J_3to4, np.eye(4))
    # J o D zera o termo constante: diag(0, 1, 1, 1)
    assert np.allclose(J_2to3 @ D_3to2, np.diag([0.0, 1.0, 1.0, 1.0]))


def verify_codewalk_6_1():
    """Executa exatamente a logica do bloco codewalk do cap06."""
    # Operador T(p)(t) = t * p'(t) - p(t) na base (1, t, t^2, t^3) de P_3(R)
    n = 4
    T_mat = np.zeros((n, n), dtype=float)
    for k in range(n):
        # T(t^k) = t * (k * t^{k-1}) - t^k = (k - 1) * t^k
        T_mat[k, k] = float(k - 1)

    U, s, Vt = np.linalg.svd(T_mat)
    tol = 1e-12
    dim_im = int(np.sum(s > tol))
    dim_ker = n - dim_im

    assert dim_im == 3
    assert dim_ker == 1
    assert dim_ker + dim_im == n

    ker_basis = Vt[dim_im:, :].T
    im_basis = U[:, :dim_im]
    assert np.allclose(T_mat @ ker_basis, 0.0)
    assert np.linalg.matrix_rank(im_basis) == dim_im


def verify_exercise_1():
    """Exercicio 1 (warmup): T: R^2 -> R^3 determinada em ((1,1), (1,-1))."""
    # T(1, 1) = (2, 0, 4), T(1, -1) = (0, 4, -2)
    # e1 = 1/2*(1,1) + 1/2*(1,-1) => T(e1) = (1, 2, 1)
    # e2 = 1/2*(1,1) - 1/2*(1,-1) => T(e2) = (1, -2, 3)
    B = np.array([[1.0, 1.0], [1.0, -1.0]])
    W = np.array([[2.0, 0.0], [0.0, 4.0], [4.0, -2.0]])
    A = W @ np.linalg.inv(B)
    A_exp = np.array([[1.0, 1.0], [2.0, -2.0], [1.0, 3.0]])
    assert np.allclose(A, A_exp)
    assert np.allclose(A @ np.array([1.0, 1.0]), np.array([2.0, 0.0, 4.0]))
    assert np.allclose(A @ np.array([1.0, -1.0]), np.array([0.0, 4.0, -2.0]))
    # T(3, -1) = (2, 8, 0)
    assert np.allclose(A @ np.array([3.0, -1.0]), np.array([2.0, 8.0, 0.0]))
    # Injetiva (posto 2, ker = {0}, dim Im = 2)
    assert np.linalg.matrix_rank(A) == 2


def verify_exercise_2():
    """Exercicio 2 (fading): L: P_3(R) -> R^2 dada por L(p) = (p(0), p(1) - p'(1))."""
    # p(t) = a0 + a1*t + a2*t^2 + a3*t^3
    # p(0) = a0
    # p(1) - p'(1) = (a0 + a1 + a2 + a3) - (a1 + 2*a2 + 3*a3) = a0 - a2 - 2*a3
    M = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, -1.0, -2.0],
        ]
    )
    R, pivs = rref(M)
    R_exp = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 2.0],
        ]
    )
    assert pivs == [0, 2]
    assert np.allclose(R, R_exp)
    # Nucleo: a0 = 0, a2 = -2*a3; a1 e a3 livres
    # Base de ker(L): k1(t) = t, k2(t) = -2*t^2 + t^3
    k1 = np.array([0.0, 1.0, 0.0, 0.0])
    k2 = np.array([0.0, 0.0, -2.0, 1.0])
    assert np.allclose(M @ k1, np.zeros(2))
    assert np.allclose(M @ k2, np.zeros(2))
    assert np.linalg.matrix_rank(np.column_stack([k1, k2])) == 2
    # Imagem: toda R^2 (sobrejetiva, dim Im = 2); 2 + 2 = 4 = dim P_3(R)
    assert np.linalg.matrix_rank(M) == 2


def verify_exercise_4():
    """Exercicio 4 (interleaved): operador comutador T(X) = AX - XA em R^{2x2}."""
    A = np.array([[1.0, 1.0], [0.0, 2.0]])

    def T(X):
        return A @ X - X @ A

    # Base canonica E11, E12, E21, E22 em R^{2x2}
    E_list = [
        np.array([[1.0, 0.0], [0.0, 0.0]]),
        np.array([[0.0, 1.0], [0.0, 0.0]]),
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 1.0]]),
    ]
    # Matriz de T na base canonica (entradas empilhadas por linha: [a, b, c, d])
    M = np.column_stack([T(E).ravel() for E in E_list])
    # T([[a,b],[c,d]]) = [[c, d-a-b], [c, -c]]
    M_exp = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
        ]
    )
    assert np.allclose(M, M_exp)
    assert np.linalg.matrix_rank(M) == 2

    # Base de ker(T): I_2 = [[1,0],[0,1]] e K2 = [[0,1],[0,1]] (ou A = [[1,1],[0,2]] = I_2 + K2)
    K1 = np.eye(2)
    K2 = np.array([[0.0, 1.0], [0.0, 1.0]])
    assert np.allclose(T(K1), np.zeros((2, 2)))
    assert np.allclose(T(K2), np.zeros((2, 2)))
    assert np.allclose(T(A), np.zeros((2, 2)))

    # Base de Im(T): J1 = [[0,1],[0,0]] e J2 = [[1,0],[1,-1]]
    J1 = np.array([[0.0, 1.0], [0.0, 0.0]])
    J2 = np.array([[1.0, 0.0], [1.0, -1.0]])
    assert np.allclose(T(E_list[3]), J1)
    assert np.allclose(T(E_list[2]), J2)
    assert np.isclose(np.trace(J1), 0.0) and np.isclose(np.trace(J2), 0.0)

    # Verificar soma direta R^{2x2} = ker(T) (+) Im(T)
    B_all = np.column_stack([K1.ravel(), K2.ravel(), J1.ravel(), J2.ravel()])
    assert np.linalg.matrix_rank(B_all) == 4


def main():
    verify_worked_example_6_1()
    verify_worked_example_6_2()
    verify_commutator_and_checkpoint_6_2()
    verify_codewalk_6_1()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_4()
    print("cap06_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
