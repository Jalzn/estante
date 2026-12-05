"""Verificacao computacional de todos os exemplos, checkpoints e exercicios do cap04.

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


def verify_complex_arithmetic():
    """Equacao (4.1): conjugacao, modulo e inverso multiplicativo em C."""
    z = 3.0 - 4.0j
    assert np.conj(z) == 3.0 + 4.0j
    assert np.isclose(abs(z), 5.0)
    assert np.isclose(z * np.conj(z), abs(z) ** 2)
    z_inv = np.conj(z) / (abs(z) ** 2)
    assert np.isclose(z_inv, 0.12 + 0.16j)
    assert np.isclose(z * z_inv, 1.0 + 0.0j)


def verify_checkpoint_4_1():
    """Checkpoint 4.1: espaco vetorial em R_{>0} (u (+) v = uv, a (*) u = u^a) vs. falha em R^2."""
    # Em R_{>0}: neutro e 1, inverso de u e 1/u
    u, v = 2.0, 5.0
    alpha, beta = 3.0, -1.5
    # Associatividade e distributividade
    assert np.isclose((u * v) ** alpha, (u ** alpha) * (v ** alpha))
    assert np.isclose(u ** (alpha + beta), (u ** alpha) * (u ** beta))
    assert np.isclose((u ** beta) ** alpha, u ** (alpha * beta))
    assert np.isclose(u ** 1.0, u)
    assert np.isclose(u * (1.0 / u), 1.0)

    # Em R^2 com alpha (*) (x, y) = (alpha*x, 0): falha 1 (*) v = v para v = (2, 3)
    v_r2 = np.array([2.0, 3.0])
    scaled = np.array([1.0 * v_r2[0], 0.0])
    assert not np.allclose(scaled, v_r2)


def verify_worked_example_4_1():
    """Exemplo 4.1: Verificacao de subespacos em P_3(R) e R^{2x2}."""
    # Polinomios representados por coeficientes [a0, a1, a2, a3] de a0 + a1*t + a2*t^2 + a3*t^3
    # U1 = {p in P_3(R) : p(1) = 0 e p'(0) = 0}
    def in_U1(c):
        p_at_1 = c[0] + c[1] + c[2] + c[3]
        dp_at_0 = c[1]
        return np.isclose(p_at_1, 0.0) and np.isclose(dp_at_0, 0.0)

    p1 = np.array([-1.0, 0.0, 1.0, 0.0])
    p2 = np.array([-1.0, 0.0, 0.0, 1.0])
    assert in_U1(np.zeros(4))
    assert in_U1(p1) and in_U1(p2)
    assert in_U1(3.0 * p1 - 2.0 * p2)

    # U2 = {p in P_3(R) : p(1) = 2} NAO e subespaco
    q1 = np.array([2.0, 0.0, 0.0, 0.0])
    q2 = np.array([1.0, 1.0, 0.0, 0.0])
    assert np.isclose(np.sum(q1), 2.0)
    assert np.isclose(np.sum(q2), 2.0)
    assert np.isclose(np.sum(q1 + q2), 4.0)

    # U3 = {A in R^{2x2} : tr(A) = 0} e subespaco
    A = np.array([[2.0, -3.0], [5.0, -2.0]])
    B = np.array([[-1.0, 4.0], [0.0, 1.0]])
    assert np.isclose(np.trace(np.zeros((2, 2))), 0.0)
    assert np.isclose(np.trace(A), 0.0)
    assert np.isclose(np.trace(B), 0.0)
    assert np.isclose(np.trace(4.0 * A - 7.0 * B), 0.0)


def verify_worked_example_4_2():
    """Exemplo 4.2: Somas diretas canonicas em R^{2x2} e P_3(R)."""
    M = np.array([[3.0, 5.0], [-1.0, 4.0]])
    S = 0.5 * (M + M.T)
    K = 0.5 * (M - M.T)
    S_exp = np.array([[3.0, 2.0], [2.0, 4.0]])
    K_exp = np.array([[0.0, 3.0], [-3.0, 0.0]])
    assert np.allclose(S, S_exp)
    assert np.allclose(K, K_exp)
    assert np.allclose(S, S.T)
    assert np.allclose(K, -K.T)
    assert np.allclose(S + K, M)

    # p(t) = 2 - 3t + 4t^2 - 5t^3 = (2 + 4t^2) + (-3t - 5t^3)
    ts = np.linspace(-2.0, 2.0, 9)
    p = lambda t: 2.0 - 3.0 * t + 4.0 * t**2 - 5.0 * t**3
    p_even = lambda t: 0.5 * (p(t) + p(-t))
    p_odd = lambda t: 0.5 * (p(t) - p(-t))
    assert np.allclose(p_even(ts), 2.0 + 4.0 * ts**2)
    assert np.allclose(p_odd(ts), -3.0 * ts - 5.0 * ts**3)
    assert np.allclose(p_even(ts) + p_odd(ts), p(ts))


def verify_pitfall_three_lines():
    """Armadilha: tres retas em R^2 tem intersecao par a par {0}, mas soma nao e direta."""
    u1 = np.array([1.0, 0.0])
    u2 = np.array([0.0, 1.0])
    u3 = np.array([1.0, 1.0])
    assert np.allclose(u1 + u2 - u3, np.zeros(2))
    assert np.linalg.matrix_rank(np.column_stack([u1, u2])) == 2
    assert np.linalg.matrix_rank(np.column_stack([u1, u3])) == 2
    assert np.linalg.matrix_rank(np.column_stack([u2, u3])) == 2


def verify_checkpoint_4_2():
    """Checkpoint 4.2: tres retas em R^3 contidas no mesmo plano z = 0."""
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    v3 = np.array([2.0, -3.0, 0.0])
    assert np.allclose(2.0 * v1 - 3.0 * v2 - v3, np.zeros(3))
    assert np.linalg.matrix_rank(np.column_stack([v1, v2])) == 2
    assert np.linalg.matrix_rank(np.column_stack([v1, v3])) == 2
    assert np.linalg.matrix_rank(np.column_stack([v2, v3])) == 2
    assert np.linalg.matrix_rank(np.column_stack([v1, v2, v3])) == 2


def verify_exercise_1():
    """Exercicio 1 (warmup): combinacao linear em C^2 e subespaco real vs. complexo."""
    u = np.array([1.0 + 2.0j, 3.0 - 1.0j])
    v = np.array([-2.0 + 1.0j, 0.0 + 4.0j])
    w = (2.0 - 1.0j) * u + (1.0 + 3.0j) * v
    w_exp = np.array([-1.0 - 2.0j, -7.0 - 1.0j])
    assert np.allclose(w, w_exp)

    # U = {(z1, z2) in C^2 : z2 = conj(z1)}
    z = np.array([1.0 + 0.0j, 1.0 + 0.0j])
    assert np.isclose(z[1], np.conj(z[0]))
    iz = 1.0j * z
    assert not np.isclose(iz[1], np.conj(iz[0]))
    rz = -3.5 * np.array([2.0 - 3.0j, 2.0 + 3.0j])
    assert np.isclose(rz[1], np.conj(rz[0]))


def verify_exercise_2():
    """Exercicio 2 (fading): soma direta P_2(R) = U (+) W com U={p(0)=p(1)=0}, W=P_1(R)."""
    q = np.array([3.0, -2.0, 5.0])
    u = np.array([0.0, -5.0, 5.0])
    w = np.array([3.0, 3.0, 0.0])
    assert np.allclose(u + w, q)
    assert np.isclose(u[0], 0.0) and np.isclose(np.sum(u), 0.0)
    assert np.isclose(w[2], 0.0)


def verify_exercise_4():
    """Exercicio 4 (interleaved): matriz idempotente P^2 = P induz R^3 = Im(P) (+) ker(P)."""
    P = np.array(
        [
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
        ]
    )
    assert np.allclose(P @ P, P)
    R, pivs = rref(P)
    R_true = np.array(
        [
            [1.0, 0.0, -1.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
        ]
    )
    assert pivs == [0, 1]
    assert np.allclose(R, R_true)

    # Colunas pivo de P: c1 = [1, 0, 0]^T, c2 = [1, 0, 1]^T
    # Solucao especial de Px = 0 (x3 = 1 livre): n = [1, -1, 1]^T
    n = np.array([1.0, -1.0, 1.0])
    assert np.allclose(P @ n, np.zeros(3))

    B = np.column_stack([P[:, 0], P[:, 1], n])
    assert np.linalg.matrix_rank(B) == 3

    # Decomposicao de x = [4, 2, -1]^T = Px + (I - P)x
    x = np.array([4.0, 2.0, -1.0])
    u = P @ x  # [6, 0, 1]^T
    w = x - u  # [-2, 2, -2]^T = -2 * n
    assert np.allclose(u, np.array([6.0, 0.0, 1.0]))
    assert np.allclose(w, np.array([-2.0, 2.0, -2.0]))
    assert np.allclose(P @ w, np.zeros(3))
    assert np.allclose(P @ u, u)
    assert np.allclose(u + w, x)


def main():
    verify_complex_arithmetic()
    verify_checkpoint_4_1()
    verify_worked_example_4_1()
    verify_worked_example_4_2()
    verify_pitfall_three_lines()
    verify_checkpoint_4_2()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_4()
    print("cap04_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
