"""Verificacao computacional de todos os exemplos, codewalk, tabelas e exercicios do cap10.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def cgs_qr(A):
    """Gram-Schmidt Classico (CGS) para matriz real m x n (m >= n)."""
    m, n = A.shape
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = float(np.dot(Q[:, i], A[:, j]))
            v = v - R[i, j] * Q[:, i]
        R[j, j] = float(np.linalg.norm(v))
        Q[:, j] = v / R[j, j]
    return Q, R


def mgs_qr(A):
    """Gram-Schmidt Modificado (MGS) para matriz real m x n (m >= n)."""
    m, n = A.shape
    V = A.astype(float).copy()
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for i in range(n):
        R[i, i] = float(np.linalg.norm(V[:, i]))
        Q[:, i] = V[:, i] / R[i, i]
        for j in range(i + 1, n):
            R[i, j] = float(np.dot(Q[:, i], V[:, j]))
            V[:, j] = V[:, j] - R[i, j] * Q[:, i]
    return Q, R


def householder_qr(A):
    """Fatoracao QR reduzida via reflexoes de Householder com escolha de sinal estavel."""
    m, n = A.shape
    R = A.astype(float).copy()
    Q_full = np.eye(m, dtype=float)
    for k in range(n):
        x = R[k:, k]
        norm_x = float(np.linalg.norm(x))
        sign = 1.0 if x[0] >= 0.0 else -1.0
        v = x.copy()
        v[0] = v[0] + sign * norm_x
        v = v / np.linalg.norm(v)
        # Aplica H_k = I - 2 v v^T a esquerda de R[k:, k:] sem formar matriz m x m
        R[k:, k:] = R[k:, k:] - 2.0 * np.outer(v, v @ R[k:, k:])
        # Acumula Q = H_0 H_1 ... H_{n-1} aplicando H_k a direita de Q_full[:, k:]
        Q_full[:, k:] = Q_full[:, k:] - 2.0 * np.outer(Q_full[:, k:] @ v, v)
    # Ajusta sinais para garantir diagonal positiva em R
    for j in range(n):
        if R[j, j] < 0.0:
            R[j, :] = -R[j, :]
            Q_full[:, j] = -Q_full[:, j]
    return Q_full[:, :n], R[:n, :]


def lauchli_matrix(eps):
    """Matriz de Lauchli 4 x 3 com colunas quase colineares para eps -> 0."""
    return np.array(
        [
            [1.0, 1.0, 1.0],
            [eps, 0.0, 0.0],
            [0.0, eps, 0.0],
            [0.0, 0.0, eps],
        ],
        dtype=float,
    )


def verify_worked_example_10_1():
    """Exemplo 10.1: Gram-Schmidt e fatoracao QR reduzida e completa de matriz 3 x 2."""
    A = np.array([[1.0, 3.0], [2.0, 0.0], [2.0, 3.0]])
    Q, R = cgs_qr(A)

    Q_exp = np.array([[1.0, 2.0], [2.0, -2.0], [2.0, 1.0]]) / 3.0
    R_exp = np.array([[3.0, 3.0], [0.0, 3.0]])
    assert np.allclose(Q, Q_exp)
    assert np.allclose(R, R_exp)
    assert np.allclose(Q @ R, A)
    assert np.allclose(Q.T @ Q, np.eye(2))

    # QR completa: q3 = [-2, -1, 2]^T / 3
    q3 = np.array([-2.0, -1.0, 2.0]) / 3.0
    Q_full = np.column_stack([Q_exp, q3])
    R_full = np.vstack([R_exp, np.zeros((1, 2))])
    assert np.allclose(Q_full.T @ Q_full, np.eye(3))
    assert np.allclose(Q_full @ R_full, A)
    print("[OK] verify_worked_example_10_1")


def verify_worked_example_10_2():
    """Exemplo 10.2: Reflexao de Householder aplicada a uma matriz 3 x 2."""
    A = np.array([[3.0, 2.0], [4.0, 1.0], [0.0, 3.0]])
    x = A[:, 0]
    norm_x = float(np.linalg.norm(x))
    assert np.isclose(norm_x, 5.0)
    # v = x + sinal(x1) ||x|| e1 = [8, 4, 0]^T
    v = np.array([8.0, 4.0, 0.0])
    vtv = float(np.dot(v, v))
    assert np.isclose(vtv, 80.0)

    # Aplicacao sem formar H explicitamente
    H1_A = A - (2.0 / vtv) * np.outer(v, v @ A)
    H1_A_exp = np.array([[-5.0, -2.0], [0.0, -1.0], [0.0, 3.0]])
    assert np.allclose(H1_A, H1_A_exp)

    # Verificacao com matriz explicita H1
    H1 = np.eye(3) - (2.0 / vtv) * np.outer(v, v)
    assert np.allclose(H1.T, H1)
    assert np.allclose(H1 @ H1, np.eye(3))
    assert np.allclose(H1 @ A, H1_A_exp)
    print("[OK] verify_worked_example_10_2")


def verify_lauchli_codewalk_and_table():
    """Compara CGS, MGS e Householder QR na matriz de Lauchli."""
    results = {}
    for exp in [-4, -6, -8]:
        eps = 10.0 ** exp
        A = lauchli_matrix(eps)
        Q_c, R_c = cgs_qr(A)
        Q_m, R_m = mgs_qr(A)
        Q_h, R_h = householder_qr(A)

        err_c = float(np.linalg.norm(Q_c.T @ Q_c - np.eye(3), "fro"))
        err_m = float(np.linalg.norm(Q_m.T @ Q_m - np.eye(3), "fro"))
        err_h = float(np.linalg.norm(Q_h.T @ Q_h - np.eye(3), "fro"))

        rec_c = float(np.linalg.norm(A - Q_c @ R_c, "fro"))
        rec_m = float(np.linalg.norm(A - Q_m @ R_m, "fro"))
        rec_h = float(np.linalg.norm(A - Q_h @ R_h, "fro"))

        results[exp] = (err_c, err_m, err_h, rec_c, rec_m, rec_h)
        # Reconstrucao sempre precisa em todos os metodos
        assert rec_c < 1e-14 and rec_m < 1e-14 and rec_h < 1e-14
        # Householder mantem ortogonalidade de ordem eps_maq ~ 1e-16
        assert err_h < 1e-14

    # Em eps = 1e-8, CGS perde completamente ortogonalidade (ordem O(1)),
    # MGS perde O(eps_maq / eps) ~ 1e-8, e Householder permanece ~ 1e-16
    assert results[-8][0] > 0.1
    assert 1e-10 < results[-8][1] < 1e-6
    assert results[-8][2] < 1e-14

    for exp, vals in results.items():
        print(
            "  eps=1e{}: ortho CGS={:.2e}, MGS={:.2e}, HH={:.2e}".format(
                exp, vals[0], vals[1], vals[2]
            )
        )
    print("[OK] verify_lauchli_codewalk_and_table")


def verify_exercises_cap10():
    """Exercicios 1, 2, 3 e 4 do cap10."""
    # Ex 1 (warmup): Fourier e Parseval em C^2
    e1 = np.array([1.0, 1.0j]) / math.sqrt(2.0)
    e2 = np.array([1.0, -1.0j]) / math.sqrt(2.0)
    v = np.array([3.0 + 0.0j, 1.0 + 2.0j])
    assert np.isclose(np.vdot(e1, e1), 1.0)
    assert np.isclose(np.vdot(e2, e2), 1.0)
    assert np.isclose(np.vdot(e2, e1), 0.0)

    c1 = complex(np.vdot(e1, v))  # (3 - i(1+2i))/sqrt(2) = (5 - i)/sqrt(2)
    c2 = complex(np.vdot(e2, v))  # (3 + i(1+2i))/sqrt(2) = (1 + i)/sqrt(2)
    assert np.isclose(c1, (5.0 - 1.0j) / math.sqrt(2.0))
    assert np.isclose(c2, (1.0 + 1.0j) / math.sqrt(2.0))
    assert np.allclose(c1 * e1 + c2 * e2, v)
    # Parseval: |c1|^2 + |c2|^2 = 26/2 + 2/2 = 14 = 3^2 + 1^2 + 2^2
    assert np.isclose(abs(c1) ** 2 + abs(c2) ** 2, 14.0)
    assert np.isclose(np.linalg.norm(v) ** 2, 14.0)

    # Ex 2 (fading): Householder QR completo de A = [[0, 1], [3, 2], [4, 6]]
    A2 = np.array([[0.0, 1.0], [3.0, 2.0], [4.0, 6.0]])
    # Passo 1: x = [0, 3, 4]^T, ||x|| = 5, sinal(0)=+1 => v1 = [5, 3, 4]^T, v1^T v1 = 50
    v1 = np.array([5.0, 3.0, 4.0])
    H1 = np.eye(3) - (2.0 / float(v1 @ v1)) * np.outer(v1, v1)
    M1 = H1 @ A2
    # v1^T a2 = 5 + 6 + 24 = 35 => 2*35/50 = 7/5 = 1.4
    # H1 a2 = [1, 2, 6]^T - 1.4*[5, 3, 4]^T = [-6, -2.2, 0.4]^T
    assert np.allclose(M1[:, 0], np.array([-5.0, 0.0, 0.0]))
    assert np.allclose(M1[:, 1], np.array([-6.0, -2.2, 0.4]))
    # Passo 2 em subvetor y = [-2.2, 0.4]^T = [-11/5, 2/5]^T: ||y|| = sqrt(125)/5 = sqrt(5)
    y = M1[1:, 1]
    norm_y = float(np.linalg.norm(y))
    assert np.isclose(norm_y, math.sqrt(5.0))
    # sinal(y1) = -1 => v2 = [-11/5 - sqrt(5), 2/5]^T
    v2 = y.copy()
    v2[0] = v2[0] - norm_y
    H2_sub = np.eye(2) - (2.0 / float(v2 @ v2)) * np.outer(v2, v2)
    H2 = np.eye(3)
    H2[1:, 1:] = H2_sub
    R_raw = H2 @ M1
    Q_raw = H1 @ H2
    assert np.allclose(R_raw[2, :], np.zeros(2))
    assert np.isclose(R_raw[0, 0], -5.0)
    assert np.isclose(R_raw[0, 1], -6.0)
    assert np.isclose(R_raw[1, 1], math.sqrt(5.0))
    # Ajustar sinal da 1a linha de R e 1a coluna de Q para r11 > 0
    S = np.diag([-1.0, 1.0, 1.0])
    Q2 = Q_raw @ S
    R2 = S @ R_raw
    assert np.allclose(Q2.T @ Q2, np.eye(3))
    assert np.allclose(Q2 @ R2, A2)
    assert R2[0, 0] > 0.0 and R2[1, 1] > 0.0
    assert np.isclose(R2[0, 0], 5.0)
    assert np.isclose(R2[0, 1], 6.0)
    assert np.isclose(R2[1, 1], math.sqrt(5.0))

    # Ex 3 (proof): unicidade da QR reduzida testada em matriz complexa aleatoria
    rng = np.random.default_rng(7)
    Ac = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
    Qc, Rc = np.linalg.qr(Ac, mode="reduced")
    phases = np.diag(np.where(np.diag(Rc) != 0, np.diag(Rc) / np.abs(np.diag(Rc)), 1.0))
    Qc_pos = Qc @ phases
    Rc_pos = np.conj(phases.T) @ Rc
    assert np.all(np.diag(Rc_pos).real > 0.0)
    assert np.allclose(np.diag(Rc_pos).imag, 0.0)
    assert np.allclose(Qc_pos @ Rc_pos, Ac)

    # Ex 4 (interleaved): Gram-Schmidt em P_2(R) com L^2([-1, 1]) e expansao de 3t^2 + 2t - 1
    def l2_ip(p, q):
        prod = np.convolve(p, q)
        return float(
            sum(c * (1.0 - (-1.0) ** (d + 1)) / (d + 1) for d, c in enumerate(prod))
        )

    e0 = np.array([1.0 / math.sqrt(2.0)])
    e1 = np.array([0.0, math.sqrt(3.0 / 2.0)])
    e2 = np.array([-math.sqrt(5.0 / 8.0), 0.0, 3.0 * math.sqrt(5.0 / 8.0)])
    basis = [e0, e1, e2]
    for i in range(3):
        for j in range(3):
            assert np.isclose(l2_ip(basis[i], basis[j]), 1.0 if i == j else 0.0)

    p = np.array([-1.0, 2.0, 3.0])  # -1 + 2t + 3t^2
    # <p, e0> = 0; <p, e1> = 2 * sqrt(3/2) * (2/3) = 4 / sqrt(6) = 2*sqrt(6)/3
    # <p, e2> = 2 * sqrt(8/5)? Vamos conferir: p(t) = (3t^2 - 1) + 2t = sqrt(8/5) e2 + sqrt(8/3) e1!
    a0 = l2_ip(p, e0)
    a1 = l2_ip(p, e1)
    a2 = l2_ip(p, e2)
    assert np.isclose(a0, 0.0)
    assert np.isclose(a1, math.sqrt(8.0 / 3.0))
    assert np.isclose(a2, math.sqrt(8.0 / 5.0))
    # Parseval: ||p||^2 = 0 + 8/3 + 8/5 = 64/15
    assert np.isclose(l2_ip(p, p), 64.0 / 15.0)
    assert np.isclose(a0 ** 2 + a1 ** 2 + a2 ** 2, 64.0 / 15.0)
    print("[OK] verify_exercises_cap10")


if __name__ == "__main__":
    verify_worked_example_10_1()
    verify_worked_example_10_2()
    verify_lauchli_codewalk_and_table()
    verify_exercises_cap10()
    print("ALL CAP10 VERIFICATIONS PASSED.")
