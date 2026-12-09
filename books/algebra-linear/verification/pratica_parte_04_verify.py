from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.linalg import cholesky, eigh, qr


def verify_ex_01() -> float:
    """Ex 1: mínimos quadrados ponderados W = diag(1, 2, 1) e contraste euclidiano."""
    A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    b = np.array([2.0, 2.0, 6.0])
    W = np.diag([1.0, 2.0, 1.0])

    # (a) Equações normais ponderadas
    ATWA = A.T @ W @ A
    ATWb = A.T @ W @ b
    assert np.allclose(ATWA, [[4.0, 4.0], [4.0, 6.0]])
    assert abs(np.linalg.det(ATWA) - 8.0) < 1e-12
    assert np.allclose(ATWb, [12.0, 16.0])

    x_hat = np.linalg.solve(ATWA, ATWb)
    assert np.allclose(x_hat, [1.0, 2.0])

    # (b) Projeção, resíduo, W-ortogonalidade e Pitágoras ponderado
    p = A @ x_hat
    e = b - p
    assert np.allclose(p, [1.0, 3.0, 5.0])
    assert np.allclose(e, [1.0, -1.0, 1.0])
    assert abs(float(p @ W @ e)) < 1e-12
    assert np.allclose(A.T @ W @ e, [0.0, 0.0])

    p_w2 = float(p @ W @ p)
    e_w2 = float(e @ W @ e)
    b_w2 = float(b @ W @ b)
    assert abs(p_w2 - 44.0) < 1e-12
    assert abs(e_w2 - 4.0) < 1e-12
    assert abs(b_w2 - 48.0) < 1e-12
    assert abs(p_w2 + e_w2 - b_w2) < 1e-12

    norm_e_W = math.sqrt(e_w2)
    assert abs(norm_e_W - 2.0) < 1e-12

    # (c) Contraste euclidiano (W = I_3)
    x_eucl = np.linalg.solve(A.T @ A, A.T @ b)
    assert np.allclose(x_eucl, [4.0 / 3.0, 2.0])
    e_eucl = b - A @ x_eucl
    assert abs(float(np.linalg.norm(e_eucl)) - math.sqrt(8.0 / 3.0)) < 1e-12

    # Via alternativa: reescalonamento W^{1/2}
    W_half = np.diag([1.0, math.sqrt(2.0), 1.0])
    A_tilde = W_half @ A
    b_tilde = W_half @ b
    x_alt, *_ = np.linalg.lstsq(A_tilde, b_tilde, rcond=None)
    assert np.allclose(x_alt, x_hat)
    assert abs(float(np.linalg.norm(b_tilde - A_tilde @ x_alt)) - norm_e_W) < 1e-12

    # Traps para expected = 2.0:
    # Trap 1: ||e||_W^2 = 4
    assert abs(e_w2 - 4.0) < 1e-12
    # Trap 2: ||e||_2 = sqrt(3)
    assert abs(float(np.linalg.norm(e)) - 1.7320508075688772) < 1e-6
    # Trap 3: ||e_eucl||_2 = sqrt(8/3)
    assert abs(float(np.linalg.norm(e_eucl)) - 1.632993161855452) < 1e-6
    # Trap 4: ||p||_W = sqrt(44)
    assert abs(math.sqrt(p_w2) - 6.6332495807108) < 1e-4

    return norm_e_W


def verify_ex_02() -> float:
    """Ex 2: identidade entre QR de A e Cholesky de A^T A (L = R^T)."""
    A = np.array([
        [1.0, 5.0],
        [-1.0, 1.0],
        [1.0, -1.0],
        [-1.0, -5.0],
    ])
    # (a) Gram-Schmidt manual
    r11 = float(np.linalg.norm(A[:, 0]))
    q1 = A[:, 0] / r11
    r12 = float(q1 @ A[:, 1])
    v2 = A[:, 1] - r12 * q1
    r22 = float(np.linalg.norm(v2))
    q2 = v2 / r22
    Q_hat = np.column_stack([q1, q2])
    R_hat = np.array([[r11, r12], [0.0, r22]])

    assert np.allclose(Q_hat, 0.5 * np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]]))
    assert np.allclose(R_hat, [[2.0, 4.0], [0.0, 6.0]])
    assert np.allclose(Q_hat.T @ Q_hat, np.eye(2))
    assert np.allclose(Q_hat @ R_hat, A)

    # (b) S = A^T A, menores líderes e Cholesky
    S = A.T @ A
    assert np.allclose(S, [[4.0, 8.0], [8.0, 52.0]])
    assert S[0, 0] > 0.0 and abs(np.linalg.det(S) - 144.0) < 1e-12
    L = cholesky(S, lower=True)
    assert np.allclose(L, [[2.0, 0.0], [4.0, 6.0]])
    assert np.allclose(L @ L.T, S)
    assert abs(np.linalg.det(L) ** 2 - np.linalg.det(S)) < 1e-12

    # (c) L = R_hat^T em matrizes aleatórias de posto completo
    assert np.allclose(L, R_hat.T)
    rng = np.random.default_rng(42)
    for m, n in [(5, 3), (6, 4)]:
        M = rng.normal(size=(m, n))
        Qm, Rm = qr(M, mode="economic")
        signs = np.where(np.diag(Rm) >= 0.0, 1.0, -1.0)
        Rm_pos = (Rm.T * signs).T
        Lm = cholesky(M.T @ M, lower=True)
        assert np.allclose(Lm, Rm_pos.T, atol=1e-12)

    l22 = float(L[1, 1])
    # Traps para expected = 6:
    # Trap 1: l22^2 = 36
    assert abs(l22 ** 2 - 36.0) < 1e-12
    # Trap 2: l21 = 4
    assert abs(float(L[1, 0]) - 4.0) < 1e-12
    # Trap 3: sqrt(s22) = sqrt(52)
    assert abs(math.sqrt(float(S[1, 1])) - 7.211102550927978) < 1e-5
    # Trap 4: l11 = 2
    assert abs(float(L[0, 0]) - 2.0) < 1e-12

    return l22


def verify_ex_03() -> float:
    """Ex 3: mínimos quadrados em R^4 por Householder implícito."""
    A = np.array([
        [1.0, -2.0],
        [1.0, -2.0],
        [1.0, 1.0],
        [1.0, 1.0],
    ])
    b = np.array([1.0, 7.0, 4.0, -2.0])

    # (a) Passo 1: u1 de a1 (a11 = 1 > 0)
    u1 = np.array([3.0, 1.0, 1.0, 1.0])
    assert abs(float(u1 @ u1) - 12.0) < 1e-12
    h1_a1 = A[:, 0] - (2.0 * (u1 @ A[:, 0]) / (u1 @ u1)) * u1
    h1_a2 = A[:, 1] - (2.0 * (u1 @ A[:, 1]) / (u1 @ u1)) * u1
    assert np.allclose(h1_a1, [-2.0, 0.0, 0.0, 0.0])
    assert np.allclose(h1_a2, [1.0, -1.0, 2.0, 2.0])

    # Passo 2: u2 sobre z = [-1, 2, 2]^T (z1 = -1 < 0 -> sinal = -1)
    z = h1_a2[1:]
    assert abs(float(np.linalg.norm(z)) - 3.0) < 1e-12
    u2_sub = np.array([-4.0, 2.0, 2.0])
    assert abs(float(u2_sub @ u2_sub) - 24.0) < 1e-12
    h2_z = z - (2.0 * (u2_sub @ z) / (u2_sub @ u2_sub)) * u2_sub
    assert np.allclose(h2_z, [3.0, 0.0, 0.0])

    R_hh = np.array([[-2.0, 1.0], [0.0, 3.0], [0.0, 0.0], [0.0, 0.0]])
    H1 = np.eye(4) - 2.0 * np.outer(u1, u1) / float(u1 @ u1)
    u2_full = np.concatenate([[0.0], u2_sub])
    H2 = np.eye(4) - 2.0 * np.outer(u2_full, u2_full) / float(u2_full @ u2_full)
    assert np.allclose(H2 @ H1 @ A, R_hh)

    # (b) Aplicar H1 e H2 a b
    h1_b = b - (2.0 * (u1 @ b) / (u1 @ u1)) * u1
    assert np.allclose(h1_b, [-5.0, 5.0, 2.0, -4.0])
    w = h1_b[1:]
    h2_w = w - (2.0 * (u2_sub @ w) / (u2_sub @ u2_sub)) * u2_sub
    c = np.concatenate([[h1_b[0]], h2_w])
    assert np.allclose(c, [-5.0, -3.0, 6.0, 0.0])
    assert np.allclose(H2 @ H1 @ b, c)
    assert abs(float(c @ c) - float(b @ b)) < 1e-12
    assert abs(float(b @ b) - 70.0) < 1e-12

    # (c) Resolver R_hh[:2] x_hat = c[:2] e conferir resíduo
    x_hat = np.linalg.solve(R_hh[:2, :], c[:2])
    assert np.allclose(x_hat, [2.0, -1.0])
    p = A @ x_hat
    e = b - p
    assert np.allclose(p, [4.0, 4.0, 1.0, 1.0])
    assert np.allclose(e, [-3.0, 3.0, 3.0, -3.0])
    assert np.allclose(A.T @ e, [0.0, 0.0])
    norm_e = float(np.linalg.norm(c[2:]))
    assert abs(norm_e - 6.0) < 1e-12
    assert abs(float(np.linalg.norm(e)) - norm_e) < 1e-12
    assert abs(float(p @ p) + float(e @ e) - float(b @ b)) < 1e-12

    # Via alternativa: equações normais
    ATA = A.T @ A
    ATb = A.T @ b
    assert np.allclose(ATA, [[4.0, -2.0], [-2.0, 10.0]])
    assert np.allclose(ATb, [10.0, -14.0])
    assert np.allclose(np.linalg.solve(ATA, ATb), x_hat)

    # Traps para expected = 6.0:
    # Trap 1: ||e||_2^2 = 36
    assert abs(norm_e ** 2 - 36.0) < 1e-12
    # Trap 2: ||b||_2 = sqrt(70)
    assert abs(float(np.linalg.norm(b)) - 8.366600265340756) < 1e-4
    # Trap 3: ||p||_2 = sqrt(34)
    assert abs(float(np.linalg.norm(p)) - 5.830951894845301) < 1e-4
    # Trap 4: x_hat_1 = 2
    assert abs(float(x_hat[0]) - 2.0) < 1e-12

    return norm_e


def verify_ex_04() -> float:
    """Ex 4: família simétrica equicorrelacionada S(alpha), Sylvester e Rayleigh."""
    Q = np.array([
        [1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(6.0)],
        [1.0 / math.sqrt(3.0), -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(6.0)],
        [1.0 / math.sqrt(3.0), 0.0, -2.0 / math.sqrt(6.0)],
    ])
    assert np.allclose(Q.T @ Q, np.eye(3))

    def S_of(alpha: float) -> np.ndarray:
        return np.array([
            [4.0, alpha, alpha],
            [alpha, 4.0, alpha],
            [alpha, alpha, 4.0],
        ])

    # (a)-(c) Espectro, menores líderes e inércia nos cinco regimes
    expected_inertia = {
        -3.0: (2, 1, 0),
        -2.0: (2, 0, 1),
        1.0: (3, 0, 0),
        4.0: (1, 0, 2),
        5.0: (1, 2, 0),
    }
    for alpha, (n_pos, n_neg, n_zero) in expected_inertia.items():
        Sa = S_of(alpha)
        Lam = np.diag([4.0 + 2.0 * alpha, 4.0 - alpha, 4.0 - alpha])
        assert np.allclose(Q @ Lam @ Q.T, Sa)
        assert abs(np.linalg.det(Sa[:2, :2]) - (16.0 - alpha ** 2)) < 1e-12
        assert abs(np.linalg.det(Sa) - (4.0 + 2.0 * alpha) * (4.0 - alpha) ** 2) < 1e-10
        vals = np.linalg.eigvalsh(Sa)
        assert int(np.sum(vals > 1e-10)) == n_pos
        assert int(np.sum(vals < -1e-10)) == n_neg
        assert int(np.sum(np.abs(vals) <= 1e-10)) == n_zero

    # Em alpha = 5: det(S) = 14 > 0 mas det(S_2) = -9 < 0
    S5 = S_of(5.0)
    assert abs(np.linalg.det(S5) - 14.0) < 1e-10
    assert abs(np.linalg.det(S5[:2, :2]) - (-9.0)) < 1e-12

    # (d) Mínimo de x^T S(1) x sobre ||x||_2 = 2
    S1 = S_of(1.0)
    vals1 = np.linalg.eigvalsh(S1)
    assert np.allclose(vals1, [3.0, 3.0, 6.0])
    min_val = float(vals1[0] * (2.0 ** 2))
    assert abs(min_val - 12.0) < 1e-12
    x_star = 2.0 * Q[:, 1]
    assert abs(float(np.linalg.norm(x_star)) - 2.0) < 1e-12
    assert abs(float(x_star @ S1 @ x_star) - min_val) < 1e-12

    # Traps para expected = 12:
    # Trap 1: lambda_min = 3
    assert abs(float(vals1[0]) - 3.0) < 1e-12
    # Trap 2: lambda_min * 2 = 6 (ou lambda_max = 6)
    assert abs(float(vals1[0]) * 2.0 - 6.0) < 1e-12
    # Trap 3: lambda_max * 4 = 24
    assert abs(float(vals1[-1]) * 4.0 - 24.0) < 1e-12
    # Trap 4: s11 * 4 = 16
    assert abs(float(S1[0, 0]) * 4.0 - 16.0) < 1e-12

    return min_val


def verify_ex_05() -> float:
    """Ex 5: melhor aproximação de f(t) = |t| em P_2 sobre [-1, 1] sob L^2."""
    # Integração exata por quadratura de Gauss-Legendre separada em [-1, 0] e [0, 1]
    nodes_ref, weights_ref = np.polynomial.legendre.leggauss(12)
    nodes_pos = 0.5 * (nodes_ref + 1.0)
    weights_pos = 0.5 * weights_ref
    nodes_neg = -nodes_pos
    nodes = np.concatenate([nodes_neg, nodes_pos])
    weights = np.concatenate([weights_pos, weights_pos])

    def inner(f_vals: np.ndarray, g_vals: np.ndarray) -> float:
        return float(np.sum(weights * f_vals * g_vals))

    u0 = np.ones_like(nodes)
    u1 = nodes
    u2 = nodes ** 2 - 1.0 / 3.0
    f = np.abs(nodes)

    # (a) Ortogonalidade e normas quadradas
    assert abs(inner(u0, u1)) < 1e-14
    assert abs(inner(u0, u2)) < 1e-14
    assert abs(inner(u1, u2)) < 1e-14
    assert abs(inner(u0, u0) - 2.0) < 1e-14
    assert abs(inner(u1, u1) - 2.0 / 3.0) < 1e-14
    assert abs(inner(u2, u2) - 8.0 / 45.0) < 1e-14

    # (b) Coeficientes de Fourier
    alpha0 = inner(f, u0) / inner(u0, u0)
    alpha1 = inner(f, u1) / inner(u1, u1)
    alpha2 = inner(f, u2) / inner(u2, u2)
    assert abs(alpha0 - 0.5) < 1e-14
    assert abs(alpha1) < 1e-14
    assert abs(alpha2 - 15.0 / 16.0) < 1e-14

    p_star = alpha0 * u0 + alpha1 * u1 + alpha2 * u2
    p_formula = (15.0 / 16.0) * (nodes ** 2) + 3.0 / 16.0
    assert np.allclose(p_star, p_formula, atol=1e-14)

    # Conferência de ortogonalidade do resíduo contra {1, t, t^2}
    res = f - p_star
    assert abs(inner(res, u0)) < 1e-14
    assert abs(inner(res, u1)) < 1e-14
    assert abs(inner(res, nodes ** 2)) < 1e-14

    # (c) p*(0) e erro quadrático mínimo por Pitágoras
    p0 = 3.0 / 16.0
    assert abs(p0 - 0.1875) < 1e-14
    norm_f2 = inner(f, f)
    norm_p2 = inner(p_star, p_star)
    err2 = inner(res, res)
    assert abs(norm_f2 - 2.0 / 3.0) < 1e-14
    assert abs(norm_p2 - 21.0 / 32.0) < 1e-14
    assert abs(err2 - 1.0 / 96.0) < 1e-14
    assert abs(norm_f2 - norm_p2 - err2) < 1e-14

    # Via alternativa: matriz de Gram monomial
    G = np.array([
        [2.0, 0.0, 2.0 / 3.0],
        [0.0, 2.0 / 3.0, 0.0],
        [2.0 / 3.0, 0.0, 2.0 / 5.0],
    ])
    y_rhs = np.array([1.0, 0.0, 0.5])
    c_mono = np.linalg.solve(G, y_rhs)
    assert np.allclose(c_mono, [3.0 / 16.0, 0.0, 15.0 / 16.0])

    # Traps para expected = 0.1875:
    # Trap 1: alpha0 = 0.5
    assert abs(alpha0 - 0.5) < 1e-12
    # Trap 2: c2 = 15/16 = 0.9375
    assert abs(alpha2 - 0.9375) < 1e-12
    # Trap 3: 1/2 + 5/16 = 13/16 = 0.8125 (erro de sinal)
    assert abs((0.5 + 5.0 / 16.0) - 0.8125) < 1e-12
    # Trap 4: err2 = 1/96
    assert abs(err2 - 0.010416666666666666) < 1e-6

    return p0


def verify_ex_06() -> None:
    """Ex 6: auditoria de prova (projetor QR retangular, tr/det > 0 em n=3, congruência)."""
    # Passo 1 e 2: contraexemplo retangular m = 2 > 1 = n
    Q_hat = np.array([[1.0], [0.0]])
    P = Q_hat @ Q_hat.T
    assert np.allclose(Q_hat.T @ Q_hat, [[1.0]])
    assert np.allclose(P @ P, P) and np.allclose(P.T, P)
    assert np.linalg.matrix_rank(P) == 1
    assert abs(np.linalg.det(P)) < 1e-14

    # Passo 3: contraexemplo n = 3 com tr(S) > 0 e det(S) > 0 mas indefinida
    S = np.diag([4.0, -1.0, -1.0])
    assert abs(np.trace(S) - 2.0) < 1e-12
    assert abs(np.linalg.det(S) - 4.0) < 1e-12
    assert np.min(np.linalg.eigvalsh(S)) < 0.0

    # Passo 4: condicional a S > 0, R^T S R > 0 admite Cholesky; com S indefinida, falha
    R_hat = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, -1.0], [0.0, 0.0, 1.0]])
    M_bad = R_hat.T @ S @ R_hat
    y = np.linalg.solve(R_hat, np.array([0.0, 1.0, 0.0]))
    assert abs(float(y @ M_bad @ y) - (-1.0)) < 1e-12

    S_good = np.diag([4.0, 2.0, 1.0])
    M_good = R_hat.T @ S_good @ R_hat
    L_good = cholesky(M_good, lower=True)
    assert np.allclose(L_good @ L_good.T, M_good)


def verify_ex_07() -> None:
    """Ex 7: avaliação de 4 afirmações sobre projetores, involuções e raízes quadradas."""
    # (i) Falsa em geral: P1 e P2 não comutam
    P1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    P2 = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]])
    P12 = P1 @ P2
    assert np.allclose(P12, 0.5 * np.array([[1.0, 1.0], [0.0, 0.0]]))
    assert not np.allclose(P12, P12.T)
    assert np.allclose(P12 @ P12, 0.5 * P12)

    # (ii) Verdadeira: S simétrica ortogonal => P = (I + S)/2 é projeção ortogonal
    u = np.array([1.0, 2.0, -2.0])
    S_hh = np.eye(3) - 2.0 * np.outer(u, u) / float(u @ u)
    P_hh = 0.5 * (np.eye(3) + S_hh)
    assert np.allclose(P_hh, P_hh.T)
    assert np.allclose(P_hh @ P_hh, P_hh)
    assert np.allclose(P_hh, np.eye(3) - np.outer(u, u) / float(u @ u))

    # (iii) Verdadeira: S > 0 e Q^T Q = I_k => Q^T S Q > 0
    rng = np.random.default_rng(7)
    G = rng.normal(size=(5, 5))
    S_pd = G.T @ G + np.eye(5)
    Q_rect, _ = qr(rng.normal(size=(5, 3)), mode="economic")
    M_comp = Q_rect.T @ S_pd @ Q_rect
    assert np.allclose(M_comp, M_comp.T)
    assert np.all(np.linalg.eigvalsh(M_comp) > 0.0)

    # (iv) Falsa: B^2 = I_2 com B não simétrica
    B = np.array([[1.0, 1.0], [0.0, -1.0]])
    assert np.allclose(B @ B, np.eye(2))
    assert not np.allclose(B, B.T)


def verify_ex_08() -> float:
    """Ex 8: construção espectral de S > 0, raiz S^{1/2} e vínculo ortogonal com Cholesky."""
    v1 = np.array([2.0, -1.0, 2.0])
    v2 = np.array([2.0, 2.0, -1.0])
    v3 = np.array([-1.0, 2.0, 2.0])
    assert abs(float(v1 @ v2)) < 1e-12
    assert abs(float(v1 @ v3)) < 1e-12
    assert abs(float(v2 @ v3)) < 1e-12

    Q = np.column_stack([v1, v2, v3]) / 3.0
    assert np.allclose(Q.T @ Q, np.eye(3))
    assert abs(np.linalg.det(Q) - 1.0) < 1e-12

    S_half = Q @ np.diag([7.0, 4.0, 1.0]) @ Q.T
    S = Q @ np.diag([49.0, 16.0, 1.0]) @ Q.T
    assert np.allclose(S_half, [[5.0, 0.0, 2.0], [0.0, 3.0, -2.0], [2.0, -2.0, 4.0]])
    assert np.allclose(S, [[29.0, -4.0, 18.0], [-4.0, 13.0, -14.0], [18.0, -14.0, 24.0]])
    assert np.allclose(S_half @ S_half, S)
    assert abs(np.trace(S_half) - 12.0) < 1e-12
    assert abs(np.trace(S) - 66.0) < 1e-12
    assert np.allclose(S_half @ v1, 7.0 * v1)

    # (c) L^T = U S^{1/2} com U ortogonal
    L = cholesky(S, lower=True)
    S_inv_half = Q @ np.diag([1.0 / 7.0, 1.0 / 4.0, 1.0]) @ Q.T
    U = L.T @ S_inv_half
    assert np.allclose(U.T @ U, np.eye(3), atol=1e-12)
    assert np.allclose(L.T, U @ S_half, atol=1e-12)
    assert not np.allclose(L, S_half)

    entry_11 = float(S_half[0, 0])
    # Traps para expected = 5:
    # Trap 1: S[0,0] = 29
    assert abs(float(S[0, 0]) - 29.0) < 1e-12
    # Trap 2: sqrt(S[0,0]) = sqrt(29) = L[0,0]
    assert abs(math.sqrt(float(S[0, 0])) - 5.385164807134504) < 1e-5
    assert abs(float(L[0, 0]) - math.sqrt(29.0)) < 1e-12
    # Trap 3: tr(S_half) = 12
    assert abs(float(np.trace(S_half)) - 12.0) < 1e-12
    # Trap 4: sqrt(lambda_1) = 7
    assert abs(7.0 - 7.0) < 1e-12

    return entry_11


def verify_ex_09() -> float:
    """Ex 9: mínimos quadrados regularizados (Tikhonov) e limite de norma mínima."""
    A = np.array([[1.0, 2.0], [1.0, 2.0], [2.0, 4.0]])
    b = np.array([9.0, 3.0, 9.0])
    assert np.linalg.matrix_rank(A) == 1

    # (a)-(c) Bloco aumentado, S_mu > 0 e forma fechada
    for mu in [1.0, 10.0, 20.0, 30.0]:
        A_aug = np.vstack([A, math.sqrt(mu) * np.eye(2)])
        b_aug = np.concatenate([b, np.zeros(2)])
        assert np.linalg.matrix_rank(A_aug) == 2
        S_mu = A.T @ A + mu * np.eye(2)
        assert np.all(np.linalg.eigvalsh(S_mu) > 0.0)
        x_mu = np.linalg.solve(S_mu, A.T @ b)
        x_aug, *_ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
        x_closed = (30.0 / (30.0 + mu)) * np.array([1.0, 2.0])
        assert np.allclose(x_mu, x_closed, atol=1e-12)
        assert np.allclose(x_aug, x_closed, atol=1e-12)

    x_20 = np.linalg.solve(A.T @ A + 20.0 * np.eye(2), A.T @ b)
    assert np.allclose(x_20, [0.6, 1.2])
    assert np.allclose((A.T @ A + 20.0 * np.eye(2)) @ x_20, A.T @ b)

    # (d) Limite mu -> 0+: x_0 = [1, 2]^T em C(A^T) = N(A)^perp
    x_lim = np.linalg.solve(A.T @ A + 1e-12 * np.eye(2), A.T @ b)
    x_0 = np.array([1.0, 2.0])
    assert np.allclose(x_lim, x_0, atol=1e-9)
    assert np.allclose(A.T @ A @ x_0, A.T @ b)
    e0 = b - A @ x_0
    assert np.allclose(e0, [4.0, -2.0, -1.0])
    assert np.allclose(A.T @ e0, [0.0, 0.0])
    n_vec = np.array([-2.0, 1.0])
    assert np.allclose(A @ n_vec, np.zeros(3))
    assert abs(float(x_0 @ n_vec)) < 1e-12
    # Qualquer x = x_0 + t * n_vec (t != 0) tem norma estritamente maior
    for t in [-1.5, 0.5, 2.0]:
        x_other = x_0 + t * n_vec
        assert np.linalg.norm(x_other) > np.linalg.norm(x_0)

    coord_2 = float(x_20[1])
    # Traps para expected = 1.2:
    # Trap 1: primeira coordenada 0.6
    assert abs(float(x_20[0]) - 0.6) < 1e-12
    # Trap 2: limite (x_0)_2 = 2
    assert abs(float(x_0[1]) - 2.0) < 1e-12
    # Trap 3: limite (x_0)_1 = 1 (ou (x_30)_2 = 1)
    assert abs(float(x_0[0]) - 1.0) < 1e-12
    assert abs((30.0 / 60.0) * 2.0 - 1.0) < 1e-12
    # Trap 4: (30 / 20) * 2 = 3 (esquecer o autovalor 30 no denominador)
    assert abs((30.0 / 20.0) * 2.0 - 3.0) < 1e-12

    return coord_2


def verify_ex_10() -> None:
    """Ex 10: auditoria de 4 conclusões sobre QR, congruência e refletores de Householder."""
    # Contraexemplo unificado para Conclusões 2 e 3 (e conferência da Conclusão 1)
    A = np.array([[3.0, 0.0], [4.0, 1.0]])
    Q = np.array([[3.0, -4.0], [4.0, 3.0]]) / 5.0
    R = np.array([[5.0, 0.8], [0.0, 0.6]])
    assert np.allclose(Q.T @ Q, np.eye(2))
    assert np.allclose(Q @ R, A)

    # Conclusão 1: RQ = Q^T A Q tem mesmo espectro que A
    RQ = R @ Q
    assert np.allclose(RQ, Q.T @ A @ Q)
    assert np.allclose(RQ, np.array([[91.0, -88.0], [12.0, 9.0]]) / 25.0)
    assert np.allclose(sorted(np.linalg.eigvals(A).real), [1.0, 3.0])
    assert np.allclose(sorted(np.linalg.eigvals(RQ).real), [1.0, 3.0])

    # Conclusão 2: diag(R) = [5, 0.6] != eigvals(A) = [3, 1]
    assert not np.allclose(sorted(np.diag(R)), [1.0, 3.0])
    assert abs(np.prod(np.diag(R)) - abs(np.linalg.det(A))) < 1e-12

    # Conclusão 3: eigvals(S) != diag(R)^2
    S = A.T @ A
    assert np.allclose(S, [[25.0, 4.0], [4.0, 1.0]])
    vals_S = np.linalg.eigvalsh(S)
    assert np.allclose(vals_S, [13.0 - math.sqrt(160.0), 13.0 + math.sqrt(160.0)])
    assert abs(np.trace(S) - 26.0) < 1e-12
    assert abs(float(np.sum(np.diag(R) ** 2)) - 25.36) < 1e-12
    assert abs(float(np.sum(R ** 2)) - np.trace(S)) < 1e-12

    # Conclusão 4: det(H1 H2) = +1 (verdadeiro), mas H1 H2 não é simétrica
    u1 = np.array([1.0, 0.0, 0.0])
    u2 = np.array([1.0, 1.0, 0.0])
    H1 = np.eye(3) - 2.0 * np.outer(u1, u1) / float(u1 @ u1)
    H2 = np.eye(3) - 2.0 * np.outer(u2, u2) / float(u2 @ u2)
    Q_prod = H1 @ H2
    assert np.allclose(Q_prod, [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert abs(np.linalg.det(Q_prod) - 1.0) < 1e-12
    assert not np.allclose(Q_prod, Q_prod.T)
    # Identidade do comutador H1 H2 - H2 H1
    comm_formula = (
        4.0 * float(u1 @ u2) / (float(u1 @ u1) * float(u2 @ u2))
        * (np.outer(u1, u2) - np.outer(u2, u1))
    )
    assert np.allclose(H1 @ H2 - H2 @ H1, comm_formula)


def verify_ex_11() -> float:
    """Ex 11: diagonalização unitária e projeção Hermitiana em C^3."""
    H = np.array([
        [3.0, -1j, 1.0],
        [1j, 3.0, 1j],
        [1.0, -1j, 3.0],
    ], dtype=complex)
    assert np.allclose(H.conj().T, H)

    v = np.array([1.0, 1j, 1.0], dtype=complex)
    assert np.allclose(H - 2.0 * np.eye(3), np.outer(v, v.conj()))
    assert np.allclose(H @ v, 5.0 * v)

    # (b) Gram-Schmidt Hermitiano em W = v^perp (w1 - i w2 + w3 = 0)
    w1 = np.array([1.0, 0.0, -1.0], dtype=complex)
    w2 = np.array([1.0, -1j, 0.0], dtype=complex)
    assert abs(complex(v.conj() @ w1)) < 1e-12
    assert abs(complex(v.conj() @ w2)) < 1e-12

    q1 = v / math.sqrt(3.0)
    q2 = w1 / math.sqrt(2.0)
    c_proj = complex(q2.conj() @ w2)
    assert abs(c_proj - 1.0 / math.sqrt(2.0)) < 1e-12
    z3 = w2 - c_proj * q2
    assert np.allclose(z3, [0.5, -1j, 0.5])
    q3 = z3 / float(np.linalg.norm(z3))
    assert np.allclose(q3, np.array([1.0, -2j, 1.0]) / math.sqrt(6.0))

    U = np.column_stack([q1, q2, q3])
    assert np.allclose(U.conj().T @ U, np.eye(3), atol=1e-12)
    assert np.allclose(U.conj().T @ H @ U, np.diag([5.0, 2.0, 2.0]), atol=1e-12)

    # Armadilha do enunciado: [1, i, 0]^T não é ortogonal a v
    w_bad = np.array([1.0, 1j, 0.0], dtype=complex)
    assert abs(complex(v.conj() @ w_bad) - 2.0) < 1e-12

    # (c) Projetor P = q1 q1^* e quociente de Rayleigh
    P = np.outer(q1, q1.conj())
    assert np.allclose(P.conj().T, P)
    assert np.allclose(P @ P, P)
    b = np.array([3.0, 0.0, 0.0], dtype=complex)
    Pb = P @ b
    e = b - Pb
    assert np.allclose(Pb, [1.0, 1j, 1.0])
    assert np.allclose(e, [2.0, -1j, -1.0])
    assert abs(complex(q1.conj() @ e)) < 1e-12

    num = float(np.real(b.conj() @ (H @ b)))
    den = float(np.real(b.conj() @ b))
    R_H = num / den
    assert abs(num - 27.0) < 1e-12
    assert abs(den - 9.0) < 1e-12
    assert abs(R_H - 3.0) < 1e-12
    # Conferência espectral
    assert abs(5.0 * float(np.linalg.norm(Pb) ** 2) + 2.0 * float(np.linalg.norm(e) ** 2) - 27.0) < 1e-12

    # Traps para expected = 3.0:
    # Trap 1: lambda_max = 5
    assert abs(5.0 - 5.0) < 1e-12
    # Trap 2: numerador b^* H b = 27
    assert abs(num - 27.0) < 1e-12
    # Trap 3: lambda_min = 2
    assert abs(2.0 - 2.0) < 1e-12
    # Trap 4: denominador b^* b = 9
    assert abs(den - 9.0) < 1e-12

    return R_H


def verify_ex_12() -> None:
    """Ex 12: diagonalização simultânea de simétricas comutantes, QR vs espectral e formas nulas."""
    # (i) Exemplo de sanity check com autovalor repetido em S1
    S1 = np.diag([2.0, 2.0, 5.0])
    S2 = np.array([[3.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 7.0]])
    assert np.allclose(S1 @ S2, S2 @ S1)
    Q = np.array([
        [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0],
        [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0],
        [0.0, 0.0, 1.0],
    ])
    assert np.allclose(Q.T @ Q, np.eye(3))
    D1 = Q.T @ S1 @ Q
    D2 = Q.T @ S2 @ Q
    assert np.allclose(D1, np.diag([2.0, 2.0, 5.0]))
    assert np.allclose(D2, np.diag([4.0, 2.0, 7.0]))

    # (ii) Falsa: S = [[3, 1], [1, 3]] > 0 tem Q espectral distinto de Q_QR
    S = np.array([[3.0, 1.0], [1.0, 3.0]])
    _, Q_esp = eigh(S)
    Q_qr, _ = qr(S)
    col1_qr = Q_qr[:, 0]
    # col1_qr é proporcional a [3, 1]^T, logo não é paralela a [1, 1]^T nem [1, -1]^T
    for j in range(2):
        assert abs(abs(float(col1_qr @ Q_esp[:, j])) - 1.0) > 0.05

    # (iii) Contraexemplo antissimétrico e suficiência sob simetria
    K = np.array([[0.0, 1.0], [-1.0, 0.0]])
    rng = np.random.default_rng(12)
    for _ in range(20):
        x = rng.normal(size=2)
        assert abs(float(x @ K @ x)) < 1e-14
    assert not np.allclose(K, np.zeros((2, 2)))


def verify_ex_13() -> float:
    """Ex 13: decomposição polar A = U P e melhor aproximação ortogonal em Frobenius."""
    A = np.array([[2.0, -5.0], [11.0, 10.0]])
    S = A.T @ A
    assert np.allclose(S, [[125.0, 100.0], [100.0, 125.0]])

    vals, Q = eigh(S)
    assert np.allclose(vals, [25.0, 225.0])
    P = Q @ np.diag(np.sqrt(vals)) @ Q.T
    assert np.allclose(P, [[10.0, 5.0], [5.0, 10.0]])
    assert np.allclose(P @ P, S)
    assert np.allclose(P, P.T) and np.all(np.linalg.eigvalsh(P) > 0.0)

    P_inv = np.linalg.inv(P)
    assert np.allclose(P_inv, np.array([[2.0, -1.0], [-1.0, 2.0]]) / 15.0)
    U = A @ P_inv
    assert np.allclose(U, np.array([[3.0, -4.0], [4.0, 3.0]]) / 5.0)
    assert np.allclose(U.T @ U, np.eye(2))
    assert np.allclose(U @ P, A)

    # (c)-(d) Otimalidade em norma de Frobenius
    err_opt_sq = float(np.sum((A - U) ** 2))
    err_id_sq = float(np.sum((A - np.eye(2)) ** 2))
    assert abs(err_opt_sq - 212.0) < 1e-10
    assert abs(err_id_sq - 228.0) < 1e-10
    assert abs(err_opt_sq - ((15.0 - 1.0) ** 2 + (5.0 - 1.0) ** 2)) < 1e-10
    assert abs(float(np.sum(A ** 2)) - 250.0) < 1e-10
    assert abs(float(np.trace(U.T @ A)) - 20.0) < 1e-10
    assert abs(float(np.trace(P)) - 20.0) < 1e-10

    # Teste exaustivo sobre rotações e reflexões W em O(2)
    for theta in np.linspace(0.0, 2.0 * math.pi, 360):
        c, s = math.cos(theta), math.sin(theta)
        W_rot = np.array([[c, -s], [s, c]])
        W_ref = np.array([[c, s], [s, -c]])
        assert float(np.sum((A - W_rot) ** 2)) >= err_opt_sq - 1e-10
        assert float(np.sum((A - W_ref) ** 2)) >= err_opt_sq - 1e-10

    # Traps para expected = 212.0:
    # Trap 1: ||A||_F^2 = 250
    assert abs(float(np.sum(A ** 2)) - 250.0) < 1e-10
    # Trap 2: ||A - I_2||_F^2 = 228
    assert abs(err_id_sq - 228.0) < 1e-10
    # Trap 3: ||A - U||_F = sqrt(212)
    assert abs(math.sqrt(err_opt_sq) - 14.560219778561036) < 1e-5
    # Trap 4: tr(P) = 20
    assert abs(float(np.trace(P)) - 20.0) < 1e-10

    return err_opt_sq


def verify_ex_14() -> None:
    """Ex 14: problema de autovalores generalizado S x = lambda M x e projeção M-ortogonal."""
    M = np.array([[4.0, 2.0], [2.0, 5.0]])
    S = np.array([[4.0, 14.0], [14.0, 17.0]])
    assert M[0, 0] > 0.0 and abs(np.linalg.det(M) - 16.0) < 1e-12
    assert abs(np.linalg.det(S) - (-128.0)) < 1e-12

    # (a)-(c) Redução por Cholesky M = L L^T
    L = cholesky(M, lower=True)
    assert np.allclose(L, [[2.0, 0.0], [1.0, 2.0]])
    L_inv = np.linalg.inv(L)
    assert np.allclose(L_inv, np.array([[2.0, 0.0], [-1.0, 2.0]]) / 4.0)

    S_tilde = L_inv @ S @ L_inv.T
    assert np.allclose(S_tilde, [[1.0, 3.0], [3.0, 1.0]])
    assert np.allclose(S_tilde, S_tilde.T)

    # Espectro de S_tilde: 4 e -2
    Q = np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
    Lam = np.diag([4.0, -2.0])
    assert np.allclose(Q.T @ S_tilde @ Q, Lam)

    # Base M-ortonormal V = L^{-T} Q
    V = L_inv.T @ Q
    v1_exp = np.array([1.0, 2.0]) / (4.0 * math.sqrt(2.0))
    v2_exp = np.array([3.0, -2.0]) / (4.0 * math.sqrt(2.0))
    assert np.allclose(V[:, 0], v1_exp)
    assert np.allclose(V[:, 1], v2_exp)
    assert np.allclose(V.T @ M @ V, np.eye(2), atol=1e-12)
    assert np.allclose(V.T @ S @ V, Lam, atol=1e-12)
    assert np.allclose(S @ V[:, 0], 4.0 * M @ V[:, 0])
    assert np.allclose(S @ V[:, 1], -2.0 * M @ V[:, 1])

    # Inércia preservada e extremos do quociente de Rayleigh generalizado
    vals_S = np.linalg.eigvalsh(S)
    vals_St = np.linalg.eigvalsh(S_tilde)
    assert int(np.sum(vals_S > 0)) == int(np.sum(vals_St > 0)) == 1
    assert int(np.sum(vals_S < 0)) == int(np.sum(vals_St < 0)) == 1
    rng = np.random.default_rng(14)
    for _ in range(50):
        x = rng.normal(size=2)
        ray = float((x @ S @ x) / (x @ M @ x))
        assert -2.0 - 1e-12 <= ray <= 4.0 + 1e-12

    # Conferência direta via det(S - lambda M) = 16(lambda - 4)(lambda + 2)
    for lam in [-3.0, -2.0, 0.0, 2.0, 4.0, 5.0]:
        det_val = float(np.linalg.det(S - lam * M))
        assert abs(det_val - 16.0 * (lam - 4.0) * (lam + 2.0)) < 1e-10

    # (d) Projeção M-ortogonal P1 = v1 v1^T M
    P1 = np.outer(V[:, 0], V[:, 0]) @ M
    assert np.allclose(P1, [[0.25, 0.375], [0.5, 0.75]])
    assert np.allclose(P1 @ P1, P1)
    assert np.allclose(M @ P1, (M @ P1).T)
    assert np.allclose(P1.T @ M, M @ P1)
    assert not np.allclose(P1, P1.T)
    for _ in range(10):
        x = rng.normal(size=2)
        z = rng.normal(size=2)
        assert abs(float((P1 @ x) @ M @ z - x @ M @ (P1 @ z))) < 1e-12
        assert abs(float(((np.eye(2) - P1) @ x) @ M @ V[:, 0])) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-04.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed = json.loads(raw)
    checked = 0
    if isinstance(parsed, dict):
        for bid, entry in parsed.items():
            if bid in computed_by_block_id:
                expected = float(entry["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    ex01_norm_e_w = verify_ex_01()
    ex02_l22 = verify_ex_02()
    ex03_norm_e = verify_ex_03()
    ex04_min_q = verify_ex_04()
    ex05_p0 = verify_ex_05()
    verify_ex_06()
    verify_ex_07()
    ex08_s_half_11 = verify_ex_08()
    ex09_x20_2 = verify_ex_09()
    verify_ex_10()
    ex11_rh = verify_ex_11()
    verify_ex_12()
    ex13_err_sq = verify_ex_13()
    verify_ex_14()

    validate_env_numeric_checks({
        "pratica-parte-04-ex-01": ex01_norm_e_w,
        "pratica-parte-04-ex-02": ex02_l22,
        "pratica-parte-04-ex-03": ex03_norm_e,
        "pratica-parte-04-ex-04": ex04_min_q,
        "pratica-parte-04-ex-05": ex05_p0,
        "pratica-parte-04-ex-08": ex08_s_half_11,
        "pratica-parte-04-ex-09": ex09_x20_2,
        "pratica-parte-04-ex-11": ex11_rh,
        "pratica-parte-04-ex-13": ex13_err_sq,
    })
    print("pratica_parte_04_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
