from __future__ import annotations

import json
import math
import os
import numpy as np


def verify_ex_01() -> float:
    """Ex 1: SVD de matriz 2x2 nao simetrica sem autovetores reais, normas e kappa_2."""
    A = np.array([
        [4.0, -6.0],
        [6.0, -4.0],
    ], dtype=np.float64)

    # Autovalores puramente imaginarios: tr = 0, det = 20 -> +- 2*sqrt(5)*i
    eigs_A = np.linalg.eigvals(A)
    assert np.allclose(eigs_A.real, 0.0, atol=1e-12)
    assert np.allclose(sorted(np.abs(eigs_A.imag)), [2.0 * math.sqrt(5.0)] * 2)

    # A^T A = [[52, -48], [-48, 52]], autovalores 100 e 4
    AtA = A.T @ A
    assert np.allclose(AtA, np.array([[52.0, -48.0], [-48.0, 52.0]]))
    v1 = np.array([1.0, -1.0]) / math.sqrt(2.0)
    v2 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    u1 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    u2 = np.array([-1.0, 1.0]) / math.sqrt(2.0)
    s1, s2 = 10.0, 2.0

    U = np.column_stack([u1, u2])
    V = np.column_stack([v1, v2])
    Sigma = np.diag([s1, s2])
    assert np.allclose(U.T @ U, np.eye(2))
    assert np.allclose(V.T @ V, np.eye(2))
    assert np.allclose(A @ v1, s1 * u1)
    assert np.allclose(A @ v2, s2 * u2)
    assert np.allclose(U @ Sigma @ V.T, A)

    # Segunda via: AA^T = [[52, 48], [48, 52]]
    AAt = A @ A.T
    assert np.allclose(AAt, np.array([[52.0, 48.0], [48.0, 52.0]]))
    assert np.allclose(A.T @ u1 / s1, v1)
    assert np.allclose(A.T @ u2 / s2, v2)

    # Normas e condicionamento
    norm1 = float(np.linalg.norm(A, ord=1))
    norm_inf = float(np.linalg.norm(A, ord=np.inf))
    norm2 = float(np.linalg.norm(A, ord=2))
    norm_f = float(np.linalg.norm(A, ord="fro"))
    assert abs(norm1 - 10.0) < 1e-12
    assert abs(norm_inf - 10.0) < 1e-12
    assert abs(norm2 - 10.0) < 1e-12
    assert abs(norm_f - math.sqrt(104.0)) < 1e-12

    A_inv = np.linalg.inv(A)
    A_inv_expected = np.array([[-0.2, 0.3], [-0.3, 0.2]])
    assert np.allclose(A_inv, A_inv_expected)
    kappa1 = float(np.linalg.cond(A, p=1))
    kappa_inf = float(np.linalg.cond(A, p=np.inf))
    kappa2 = float(np.linalg.cond(A, p=2))
    assert abs(kappa1 - 5.0) < 1e-12
    assert abs(kappa_inf - 5.0) < 1e-12
    assert abs(kappa2 - 5.0) < 1e-12

    # Distancia relativa a singularidade e matriz singular mais proxima
    dist_rel = 1.0 / kappa2
    assert abs(dist_rel - 0.2) < 1e-12
    A1 = s1 * np.outer(u1, v1)
    assert np.allclose(A1, np.array([[5.0, -5.0], [5.0, -5.0]]))
    assert np.linalg.matrix_rank(A1) == 1
    assert abs(float(np.linalg.norm(A - A1, ord=2)) / norm2 - 0.2) < 1e-12

    # Traps para kappa_2(A) = 5:
    assert abs(float(np.linalg.det(A)) - 20.0) < 1e-12       # det(A) = 20
    assert abs(norm2 - 10.0) < 1e-12                          # ||A||_2 = 10
    assert abs(float(np.linalg.cond(AtA, p=2)) - 25.0) < 1e-12  # kappa_2(A^T A) = 25
    assert abs(dist_rel - 0.2) < 1e-12                        # 1/kappa_2(A) = 0.2

    return kappa2


def verify_ex_02() -> float:
    """Ex 2: SVD de posto 1, pseudoinversa, projetores e norma minima em sistema 2x3."""
    a = np.array([3.0, 4.0])
    c = np.array([1.0, 2.0, 2.0])
    A = np.outer(a, c)
    assert np.allclose(A, np.array([[3.0, 6.0, 6.0], [4.0, 8.0, 8.0]]))
    b = np.array([19.0, 42.0])

    s1 = float(np.linalg.norm(a) * np.linalg.norm(c))
    assert abs(s1 - 15.0) < 1e-12
    u1 = a / 5.0
    u2 = np.array([-4.0, 3.0]) / 5.0
    v1 = c / 3.0
    assert abs(float(u1 @ b) - 45.0) < 1e-12
    assert abs(float(u2 @ b) - 10.0) < 1e-12

    A_plus = np.outer(v1, u1) / s1
    assert np.allclose(A_plus, np.linalg.pinv(A))
    assert np.allclose(A_plus, np.outer(c, a) / 225.0)

    # Quatro equacoes de Moore-Penrose
    P_col = A @ A_plus
    P_row = A_plus @ A
    assert np.allclose(P_col, np.array([[9.0, 12.0], [12.0, 16.0]]) / 25.0)
    assert np.allclose(P_row, np.array([[1.0, 2.0, 2.0], [2.0, 4.0, 4.0], [2.0, 4.0, 4.0]]) / 9.0)
    assert np.allclose(A @ A_plus @ A, A)
    assert np.allclose(A_plus @ A @ A_plus, A_plus)
    assert np.allclose(P_col.T, P_col)
    assert np.allclose(P_row.T, P_row)

    x_plus = A_plus @ b
    assert np.allclose(x_plus, np.array([1.0, 2.0, 2.0]))
    p = A @ x_plus
    e = b - p
    assert np.allclose(p, np.array([27.0, 36.0]))
    assert np.allclose(e, np.array([-8.0, 6.0]))
    assert np.allclose(A.T @ e, np.zeros(3))

    norm_e = float(np.linalg.norm(e))
    norm_x = float(np.linalg.norm(x_plus))
    norm_p = float(np.linalg.norm(p))
    assert abs(norm_e - 10.0) < 1e-12
    assert abs(norm_x - 3.0) < 1e-12
    assert abs(norm_p - 45.0) < 1e-12

    # Comparacao com minimizador alternativo [9, 0, 0]^T (c^T x = 9)
    x_alt = np.array([9.0, 0.0, 0.0])
    assert np.allclose(A @ x_alt, p)
    assert float(np.linalg.norm(x_alt)) == 9.0 > norm_x

    # Traps para ||e||_2 = 10:
    assert abs(norm_e ** 2 - 100.0) < 1e-12   # ||e||_2^2 = 100
    assert abs(norm_x - 3.0) < 1e-12          # ||x+||_2 = 3
    assert abs(norm_p - 45.0) < 1e-12         # ||p||_2 = 45
    assert abs(s1 - 15.0) < 1e-12             # sigma_1 = 15

    return norm_e


def verify_ex_03() -> float:
    """Ex 3: Cadeia Bianshi — descontinuidade de A+(eps) em salto de posto e rcond."""
    u1 = np.array([3.0, 4.0]) / 5.0
    u2 = np.array([-4.0, 3.0]) / 5.0
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    b = np.array([7.0, 1.0])
    assert abs(float(u1 @ b) - 5.0) < 1e-12
    assert abs(float(u2 @ b) - (-5.0)) < 1e-12

    def make_A(eps: float) -> np.ndarray:
        return 5.0 * np.outer(u1, e1) + eps * np.outer(u2, e2)

    # (a) eps = 0
    A0 = make_A(0.0)
    assert np.allclose(A0, np.array([[3.0, 0.0], [4.0, 0.0]]))
    A0_plus = np.linalg.pinv(A0)
    assert np.allclose(A0_plus, np.array([[0.12, 0.16], [0.0, 0.0]]))
    x0 = A0_plus @ b
    assert np.allclose(x0, np.array([1.0, 0.0]))
    assert abs(float(np.linalg.norm(b - A0 @ x0)) - 5.0) < 1e-12

    # (b) eps > 0, em particular eps = 0.01
    for eps in [0.1, 0.01, 1e-4]:
        Ae = make_A(eps)
        Ae_inv = np.linalg.inv(Ae)
        xe = Ae_inv @ b
        assert np.allclose(xe, np.array([1.0, -5.0 / eps]))
        assert abs(float(np.linalg.cond(Ae, p=2)) - (5.0 / eps)) < 1e-9
        assert abs(float(np.linalg.norm(Ae_inv - A0_plus, ord=2)) - (1.0 / eps)) < 1e-9

    A_001 = make_A(0.01)
    x_001 = np.linalg.solve(A_001, b)
    x2_val = float(x_001[1])
    assert abs(x2_val - (-500.0)) < 1e-9
    assert abs(float(np.linalg.cond(A_001, p=2)) - 500.0) < 1e-9

    # (d) Truncamento com rcond = 0.005: sigma_2 = 0.01 < 0.005 * 5 = 0.025 -> trunca para A0
    A_pinv_trunc = np.linalg.pinv(A_001, rcond=0.005)
    assert np.allclose(A_pinv_trunc, A0_plus)
    assert np.allclose(A_pinv_trunc @ b, np.array([1.0, 0.0]))

    # Caso b_par = [3, 4]^T em C(A(0)): x+(eps) = [1, 0]^T constante, mas A+(eps) diverge
    b_par = np.array([3.0, 4.0])
    for eps in [0.0, 0.01, 1e-5]:
        xe_par = np.linalg.pinv(make_A(eps)) @ b_par
        assert np.allclose(xe_par, np.array([1.0, 0.0]))

    # Traps para x_2^+(0.01) = -500:
    assert abs(500.0 - float(np.linalg.cond(A_001, p=2))) < 1e-9  # sinal invertido / kappa_2
    assert abs(0.0 - float(x0[1])) < 1e-12                       # valor em eps = 0
    assert abs(-5.0 - float(u2 @ b)) < 1e-12                     # u2^T b sem dividir por eps
    assert abs(-100.0 - (-1.0 / 0.01)) < 1e-12                   # -1/eps esquecendo fator 5

    return x2_val


def verify_ex_04() -> float:
    """Ex 4: PCA 4x3 de posto 2 via SVD, covariancia C, Eckart-Young e centragem."""
    u1 = np.array([1.0, 1.0, -1.0, -1.0]) / 2.0
    u2 = np.array([1.0, -1.0, 1.0, -1.0]) / 2.0
    v1 = np.array([2.0, 2.0, 1.0]) / 3.0
    v2 = np.array([2.0, -1.0, -2.0]) / 3.0
    v3 = np.array([1.0, -2.0, 2.0]) / 3.0

    X_til = 24.0 * np.outer(u1, v1) + 18.0 * np.outer(u2, v2)
    X_til_expected = np.array([
        [14.0, 5.0, -2.0],
        [2.0, 11.0, 10.0],
        [-2.0, -11.0, -10.0],
        [-14.0, -5.0, 2.0],
    ])
    assert np.allclose(X_til, X_til_expected)
    mu = np.array([10.0, 20.0, 30.0])
    X = X_til + np.ones((4, 1)) * mu
    assert np.allclose(X.mean(axis=0), mu)
    assert np.allclose(X - X.mean(axis=0, keepdims=True), X_til)

    # Covariancia amostral C = (1/3) X_til^T X_til
    C = (X_til.T @ X_til) / 3.0
    C_expected = np.array([
        [400.0, 184.0, -16.0],
        [184.0, 292.0, 200.0],
        [-16.0, 200.0, 208.0],
    ]) / 3.0
    assert np.allclose(C, C_expected)

    evals, _ = np.linalg.eigh(C)
    assert np.allclose(sorted(evals, reverse=True), [192.0, 108.0, 0.0])
    assert np.allclose(C @ v1, 192.0 * v1)
    assert np.allclose(C @ v2, 108.0 * v2)
    assert np.allclose(C @ v3, np.zeros(3))

    # Segunda via: matriz de Gram 2x2 das linhas r1 e r2
    r1, r2 = X_til[0], X_til[1]
    assert np.allclose(X_til[2], -r2)
    assert np.allclose(X_til[3], -r1)
    G = 2.0 * np.array([[r1 @ r1, r1 @ r2], [r1 @ r2, r2 @ r2]])
    assert np.allclose(G, np.array([[450.0, 126.0], [126.0, 450.0]]))
    assert np.allclose(sorted(np.linalg.eigvalsh(G), reverse=True), [576.0, 324.0])

    # Escores, reconstrucao posto 1, energia e erro relativo
    z1 = X_til @ v1
    assert np.allclose(z1, np.array([12.0, 12.0, -12.0, -12.0]))
    X1 = np.outer(z1, v1)
    assert np.allclose(X1, np.array([
        [8.0, 8.0, 4.0],
        [8.0, 8.0, 4.0],
        [-8.0, -8.0, -4.0],
        [-8.0, -8.0, -4.0],
    ]))

    fro_total = float(np.linalg.norm(X_til, ord="fro"))
    fro_err = float(np.linalg.norm(X_til - X1, ord="fro"))
    assert abs(fro_total - 30.0) < 1e-12
    assert abs(fro_err - 18.0) < 1e-12
    rel_err = fro_err / fro_total
    assert abs(rel_err - 0.6) < 1e-12
    assert abs(float(np.linalg.norm(X1, ord="fro") ** 2) / (fro_total ** 2) - 0.64) < 1e-12

    # Traps para erro relativo de Frobenius = 0.6:
    assert abs(0.36 - (1.0 - 0.64)) < 1e-12     # 1 - E(1) sem tirar raiz
    assert abs(0.64 - (192.0 / 300.0)) < 1e-12  # fracao de energia retida E(1)
    assert abs(0.8 - (24.0 / 30.0)) < 1e-12     # ||X1||_F / ||X_til||_F
    assert abs(18.0 - fro_err) < 1e-12          # erro absoluto ||X_til - X1||_F

    return rel_err


def verify_ex_05() -> None:
    """Ex 5: Verdadeiro/Falso — ||A+||_2, estabilidade de posto, (A+B)_1, ||A||_F = ||A||_2."""
    rng = np.random.default_rng(42)

    # (i) Verdadeira: ||A+||_2 = 1/sigma_r e ||A||_2 ||A+||_2 = sigma_1/sigma_r >= 1
    for shape in [(4, 3), (3, 5), (4, 4)]:
        M = rng.normal(size=shape)
        M[:, -1] = M[:, 0]  # forca posto deficiente
        s = np.linalg.svd(M, compute_uv=False)
        s_pos = s[s > 1e-12]
        M_pinv = np.linalg.pinv(M)
        assert abs(float(np.linalg.norm(M_pinv, ord=2)) - 1.0 / float(s_pos[-1])) < 1e-11
        prod = float(np.linalg.norm(M, ord=2)) * float(np.linalg.norm(M_pinv, ord=2))
        assert abs(prod - float(s_pos[0] / s_pos[-1])) < 1e-11
        assert prod >= 1.0 - 1e-12

    # (ii) Verdadeira: ||B||_2 < sigma_n(A) => A + B invertivel
    for _ in range(10):
        A = rng.normal(size=(4, 4))
        s = np.linalg.svd(A, compute_uv=False)
        u = rng.normal(size=4)
        v = rng.normal(size=4)
        B = 0.5 * s[-1] * np.outer(u / np.linalg.norm(u), v / np.linalg.norm(v))
        assert float(np.linalg.norm(B, ord=2)) < s[-1]
        assert np.linalg.matrix_rank(A + B) == 4

    # (iii) Falsa: (A + B)_1 != A_1 + B_1
    A = np.diag([2.0, 0.0])
    B = np.diag([0.0, 1.0])
    # A_1 = A, B_1 = B, A_1 + B_1 = diag(2, 1) (posto 2!), mas (A + B)_1 = diag(2, 0) (posto 1)
    assert np.linalg.matrix_rank(A + B) == 2
    U, s, Vt = np.linalg.svd(A + B)
    AB_1 = s[0] * np.outer(U[:, 0], Vt[0, :])
    assert np.allclose(AB_1, np.diag([2.0, 0.0]))
    assert not np.allclose(AB_1, A + B)

    # (iv) Falsa para n >= 2: ||A||_F = ||A||_2 <=> posto(A) <= 1 => singular para n >= 2
    A_r1 = np.array([[3.0, 4.0], [0.0, 0.0]])
    assert abs(float(np.linalg.norm(A_r1, ord="fro")) - float(np.linalg.norm(A_r1, ord=2))) < 1e-12
    assert np.linalg.matrix_rank(A_r1) == 1
    assert abs(float(np.linalg.det(A_r1))) < 1e-12


def verify_ex_06() -> None:
    """Ex 6: Auditoria critica de 4 passos (centragem, X^T X em float64, erro Frobenius, Q ortogonal)."""
    # Passo 1 (falho): translacao altera valores singulares e gira v1 para a media
    X_til_1 = np.array([
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 2.0],
        [0.0, -2.0],
    ])
    X_shifted = X_til_1 + np.array([[100.0, 0.0]])
    _, s_c, Vt_c = np.linalg.svd(X_til_1, full_matrices=False)
    _, s_u, Vt_u = np.linalg.svd(X_shifted, full_matrices=False)
    assert np.allclose(s_c, [2.0 * math.sqrt(2.0), math.sqrt(2.0)])
    assert abs(abs(Vt_c[0, 1]) - 1.0) < 1e-12  # v1 centrada = e2
    assert s_u[0] > 199.0                      # v1 sem centrar sequestrada por e1 (media)
    assert abs(abs(Vt_u[0, 0]) - 1.0) < 1e-6

    # Passo 2 (falho): modo eps = 1e-9 sobrevive em svd(X_til), mas zera exatamente em eigh(C)
    eps = 1e-9
    X_til_2 = np.array([
        [1.0, 1.0],
        [-1.0, -1.0],
        [0.0, eps],
        [0.0, -eps],
    ], dtype=np.float64)
    assert np.allclose(X_til_2.mean(axis=0), np.zeros(2))
    _, s_direct, _ = np.linalg.svd(X_til_2, full_matrices=False)
    s1_exact = math.sqrt(2.0 + eps ** 2 + math.sqrt(4.0 + eps ** 4))
    s2_exact = (2.0 * eps) / s1_exact
    assert abs(s_direct[0] - s1_exact) / s1_exact < 1e-14
    assert abs(s_direct[1] - s2_exact) / s2_exact < 1e-14
    XtX_fl = X_til_2.T @ X_til_2
    assert np.array_equal(XtX_fl, np.array([[2.0, 2.0], [2.0, 2.0]]))
    C2 = XtX_fl / 3.0
    lam_c2 = np.linalg.eigvalsh(C2)
    assert lam_c2[0] == 0.0

    # Passo 3 (falho): E(k) = 0.96 -> erro relativo = sqrt(0.04) = 0.20 (20%), nao 4%
    assert abs(math.sqrt(1.0 - 0.96) - 0.20) < 1e-12

    # Passo 4 (valido): Y_til = X_til Q com Q ortogonal preserva espectro de C e ||Z_k||_F^2
    theta = 0.7
    Q = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    Y_til = X_til_1 @ Q
    assert np.allclose(Y_til.mean(axis=0), np.zeros(2))
    C_X = (X_til_1.T @ X_til_1) / 3.0
    C_Y = (Y_til.T @ Y_til) / 3.0
    assert np.allclose(C_Y, Q.T @ C_X @ Q)
    assert np.allclose(np.linalg.eigvalsh(C_X), np.linalg.eigvalsh(C_Y))


def verify_ex_07() -> float:
    """Ex 7: Ciclo C4 — incidencia B, L = B^T B, L+ e potencial de norma minima."""
    # Arestas orientadas: (1->2), (2->3), (3->4), (4->1)
    B = np.array([
        [-1.0,  1.0,  0.0,  0.0],
        [ 0.0, -1.0,  1.0,  0.0],
        [ 0.0,  0.0, -1.0,  1.0],
        [ 1.0,  0.0,  0.0, -1.0],
    ])
    L = B.T @ B
    L_expected = np.array([
        [ 2.0, -1.0,  0.0, -1.0],
        [-1.0,  2.0, -1.0,  0.0],
        [ 0.0, -1.0,  2.0, -1.0],
        [-1.0,  0.0, -1.0,  2.0],
    ])
    assert np.allclose(L, L_expected)

    # Espectro de L e valores singulares de B
    evals_L = np.linalg.eigvalsh(L)
    assert np.allclose(evals_L, [0.0, 2.0, 2.0, 4.0])
    s_B = np.linalg.svd(B, compute_uv=False)
    assert np.allclose(s_B, [2.0, math.sqrt(2.0), math.sqrt(2.0), 0.0])

    # N(B^T) gerado por [1, 1, 1, 1]^T (ciclo fundamental)
    assert np.allclose(B.T @ np.ones(4), np.zeros(4))
    assert np.linalg.matrix_rank(B) == 3

    # Erro de aproximacao otima de posto 1 de B em Frobenius: sqrt(2 + 2) = 2
    U_B, s_Bv, Vt_B = np.linalg.svd(B)
    B1 = s_Bv[0] * np.outer(U_B[:, 0], Vt_B[0, :])
    assert abs(float(np.linalg.norm(B - B1, ord="fro")) - 2.0) < 1e-12
    assert abs(float(np.linalg.norm(B - B1, ord=2)) - math.sqrt(2.0)) < 1e-12

    # Pseudoinversa L+ e sistema L x = b com b = [12, -4, -4, -4]^T
    b = np.array([12.0, -4.0, -4.0, -4.0])
    assert abs(float(np.sum(b))) < 1e-12
    L_plus = np.linalg.pinv(L)
    L_plus_exact = np.array([
        [ 5.0, -1.0, -3.0, -1.0],
        [-1.0,  5.0, -1.0, -3.0],
        [-3.0, -1.0,  5.0, -1.0],
        [-1.0, -3.0, -1.0,  5.0],
    ]) / 16.0
    assert np.allclose(L_plus, L_plus_exact)

    x_plus = L_plus @ b
    assert np.allclose(x_plus, np.array([5.0, -1.0, -3.0, -1.0]))
    assert np.allclose(L @ x_plus, b)
    assert abs(float(np.sum(x_plus))) < 1e-12

    norm_x = float(np.linalg.norm(x_plus))
    assert abs(norm_x - 6.0) < 1e-12
    energy = float(x_plus @ L @ x_plus)
    assert abs(energy - 80.0) < 1e-12

    # Segunda via: aterrar no 4 (x4 = 0) -> x_g = [6, 0, -2, 0]^T e subtrair media 1
    x_grounded = np.array([6.0, 0.0, -2.0, 0.0])
    assert np.allclose(L @ x_grounded, b)
    assert np.allclose(x_grounded - np.mean(x_grounded), x_plus)
    assert abs(float(np.linalg.norm(x_grounded)) - math.sqrt(40.0)) < 1e-12

    # Traps para ||x+||_2 = 6:
    assert abs(norm_x ** 2 - 36.0) < 1e-12                     # ||x+||_2^2 = 36
    assert abs(float(np.linalg.norm(x_grounded)) - 6.324555320336759) < 1e-9  # x aterrado
    assert abs(energy - 80.0) < 1e-12                          # energia x+^T L x+ = 80
    assert abs(float(np.linalg.norm(b)) - math.sqrt(192.0)) < 1e-12  # ||b||_2 ~ 13.856

    return norm_x


def verify_ex_08() -> None:
    """Ex 8: Construcao de matriz 3x3 nao simetrica de posto 2 sob 4 restricoes."""
    u1 = np.array([1.0, 2.0, 2.0]) / 3.0
    u2 = np.array([2.0, -2.0, 1.0]) / 3.0
    u3 = np.array([2.0, 1.0, -2.0]) / 3.0
    v1 = np.array([2.0, 2.0, 1.0]) / 3.0
    v2 = np.array([2.0, -1.0, -2.0]) / 3.0
    v3 = np.array([1.0, -2.0, 2.0]) / 3.0

    U = np.column_stack([u1, u2, u3])
    V = np.column_stack([v1, v2, v3])
    assert np.allclose(U.T @ U, np.eye(3))
    assert np.allclose(V.T @ V, np.eye(3))

    s1, s2 = 36.0, 9.0
    A1 = s1 * np.outer(u1, v1)
    A2_term = s2 * np.outer(u2, v2)
    A = A1 + A2_term
    A_expected = np.array([
        [12.0,  6.0,  0.0],
        [12.0, 18.0, 12.0],
        [18.0, 15.0,  6.0],
    ])
    assert np.allclose(A, A_expected)
    assert not np.allclose(A, A.T)  # nao simetrica
    assert np.linalg.matrix_rank(A) == 2

    # (1) Nucleos exatos
    assert np.allclose(A @ np.array([1.0, -2.0, 2.0]), np.zeros(3))
    assert np.allclose(A.T @ np.array([2.0, 1.0, -2.0]), np.zeros(3))

    # (2) Valores singulares, ||A||_2 = 36, ||A+||_2 = 1/9, kappa_2 = 4
    s = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(s, [36.0, 9.0, 0.0], atol=1e-12)
    A_plus = (1.0 / s1) * np.outer(v1, u1) + (1.0 / s2) * np.outer(v2, u2)
    assert np.allclose(A_plus, np.linalg.pinv(A))
    A_plus_expected = np.array([
        [18.0, -12.0, 12.0],
        [-6.0,  12.0,  0.0],
        [-15.0, 18.0, -6.0],
    ]) / 324.0
    assert np.allclose(A_plus, A_plus_expected)
    assert abs(float(np.linalg.norm(A, ord=2)) - 36.0) < 1e-12
    assert abs(float(np.linalg.norm(A_plus, ord=2)) - (1.0 / 9.0)) < 1e-12
    assert abs(float(np.linalg.norm(A, ord=2)) * float(np.linalg.norm(A_plus, ord=2)) - 4.0) < 1e-12

    # (3) Truncamento A1 e energia
    assert np.allclose(A1, np.array([[8.0, 8.0, 4.0], [16.0, 16.0, 8.0], [16.0, 16.0, 8.0]]))
    assert abs(float(np.linalg.norm(A - A1, ord=2)) - 9.0) < 1e-12
    assert abs(float(np.linalg.norm(A - A1, ord="fro")) - 9.0) < 1e-12
    fro_sq = float(np.linalg.norm(A, ord="fro") ** 2)
    assert abs(fro_sq - 1377.0) < 1e-12
    assert abs(float(np.linalg.norm(A1, ord="fro") ** 2) / fro_sq - (16.0 / 17.0)) < 1e-12

    # (4) Nao unicidade: girar u1, u2 em C(A) preserva todas as restricoes
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    U_rot = np.column_stack([U[:, :2] @ R, u3])
    A_alt = U_rot @ np.diag([36.0, 9.0, 0.0]) @ V.T
    assert not np.allclose(A_alt, A)
    assert np.allclose(A_alt @ v3, np.zeros(3))
    assert np.allclose(A_alt.T @ u3, np.zeros(3))
    assert np.allclose(np.linalg.svd(A_alt, compute_uv=False), [36.0, 9.0, 0.0], atol=1e-12)


def verify_ex_09() -> float:
    """Ex 9: Cadeia Bianshi — C4 ponderado L(w), transicao de Fiedler e kappa_ef."""
    q1 = np.array([1.0, 1.0, 1.0, 1.0]) / 2.0
    q2 = np.array([1.0, 1.0, -1.0, -1.0]) / 2.0
    q3 = np.array([1.0, -1.0, 1.0, -1.0]) / 2.0
    q4 = np.array([1.0, -1.0, -1.0, 1.0]) / 2.0

    def laplacian_w(w: float) -> np.ndarray:
        return np.array([
            [1.0 + w, -1.0,    -w,      0.0],
            [-1.0,    1.0 + w,  0.0,   -w],
            [-w,      0.0,     1.0 + w, -1.0],
            [0.0,    -w,       -1.0,    1.0 + w],
        ])

    def incidence_w(w: float) -> np.ndarray:
        sw = math.sqrt(w)
        return np.array([
            [-1.0,  1.0,  0.0,  0.0],
            [ 0.0,  0.0, -1.0,  1.0],
            [-sw,   0.0,  sw,   0.0],
            [ 0.0, -sw,   0.0,  sw],
        ])

    for w in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
        Lw = laplacian_w(w)
        Bw = incidence_w(w)
        assert np.allclose(Bw.T @ Bw, Lw)
        assert np.allclose(Lw @ q1, 0.0 * q1)
        assert np.allclose(Lw @ q2, (2.0 * w) * q2)
        assert np.allclose(Lw @ q3, 2.0 * q3)
        assert np.allclose(Lw @ q4, (2.0 + 2.0 * w) * q4)

        lam2 = min(2.0 * w, 2.0)
        lam4 = 2.0 + 2.0 * w
        kappa_L = lam4 / lam2
        expected_k = (1.0 + 1.0 / w) if w <= 1.0 else (1.0 + w)
        assert abs(kappa_L - expected_k) < 1e-12
        L_pinv = np.linalg.pinv(Lw)
        assert abs(float(np.linalg.norm(Lw, ord=2)) * float(np.linalg.norm(L_pinv, ord=2)) - kappa_L) < 1e-11

        s_B = np.linalg.svd(Bw, compute_uv=False)
        kappa_B = float(s_B[0] / s_B[2])
        assert abs(kappa_B - math.sqrt(kappa_L)) < 1e-11

    # Ponto de minimo global w* = 1 -> kappa_ef(L(1)) = 2
    assert abs((1.0 + 1.0 / 1.0) - 2.0) < 1e-12

    # Caso w = 0.25 -> kappa_ef(L(0.25)) = 5
    L_025 = laplacian_w(0.25)
    B_025 = incidence_w(0.25)
    kappa_025 = float(np.linalg.norm(L_025, ord=2) * np.linalg.norm(np.linalg.pinv(L_025), ord=2))
    assert abs(kappa_025 - 5.0) < 1e-11

    # Caso extremo w = 1e-10
    kappa_L_ext = 1.0 + 1e10
    kappa_B_ext = math.sqrt(kappa_L_ext)
    assert abs(math.log10(kappa_L_ext) - 10.0) < 1e-9
    assert abs(math.log10(kappa_B_ext) - 5.0) < 1e-9

    # Traps para kappa_ef(L(0.25)) = 5:
    assert abs(2.0 - (1.0 + 1.0)) < 1e-12                                # minimo em w = 1
    assert abs(2.5 - (2.0 + 2.0 * 0.25)) < 1e-12                         # lambda_4(0.25)
    assert abs(0.5 - (2.0 * 0.25)) < 1e-12                               # lambda_2(0.25)
    s_B025 = np.linalg.svd(B_025, compute_uv=False)
    assert abs(float(s_B025[0] / s_B025[2]) - math.sqrt(5.0)) < 1e-11    # kappa_ef(B(0.25))

    return kappa_025


def verify_ex_10() -> None:
    """Ex 10: Verdadeiro/Falso D4 — (QA)+, kappa_2=1, L L+ = H, kappa_1(A^T A)."""
    rng = np.random.default_rng(10)

    # (i) Verdadeira: (QA)+ = A+ Q^T para Q ortogonal
    A = rng.normal(size=(5, 3))
    A[:, 2] = A[:, 0] - A[:, 1]  # posto 2
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    assert np.allclose(np.linalg.pinv(Q @ A), np.linalg.pinv(A) @ Q.T, atol=1e-12)

    # (ii) Falsa: kappa_2(2 I_2) = 1 mas 2 I_2 nao e ortogonal
    M2 = 2.0 * np.eye(2)
    assert abs(float(np.linalg.cond(M2, p=2)) - 1.0) < 1e-12
    assert not np.allclose(M2.T @ M2, np.eye(2))

    # (iii) Verdadeira: em grafo conexo, L+ 1 = 0 e L L+ = L+ L = I_n - (1/n) 1 1^T = H
    L_path = np.array([
        [ 1.0, -1.0,  0.0,  0.0],
        [-1.0,  2.0, -1.0,  0.0],
        [ 0.0, -1.0,  2.0, -1.0],
        [ 0.0,  0.0, -1.0,  1.0],
    ])
    L_pinv = np.linalg.pinv(L_path)
    H = np.eye(4) - 0.25 * np.ones((4, 4))
    assert np.allclose(L_pinv @ np.ones(4), np.zeros(4), atol=1e-12)
    assert np.allclose(L_path @ L_pinv, H, atol=1e-12)
    assert np.allclose(L_pinv @ L_path, H, atol=1e-12)

    # (iv) Falsa: kappa_1(A^T A) != kappa_1(A)^2 em geral
    S = np.array([[1.0, 1.0], [0.0, 1.0]])
    kappa1_S = float(np.linalg.cond(S, p=1))
    StS = S.T @ S
    kappa1_StS = float(np.linalg.cond(StS, p=1))
    assert abs(kappa1_S - 4.0) < 1e-12
    assert abs(kappa1_StS - 9.0) < 1e-12
    assert kappa1_StS != kappa1_S ** 2


def verify_ex_11() -> None:
    """Ex 11: Auditoria de prova sobre unicidade em norma espectral vs Frobenius."""
    # Contraexemplo explicito para Passo 4 (k = 1) e Passo 5 (distancia a singularidade)
    A = np.diag([10.0, 4.0, 1.0])
    A1 = np.diag([10.0, 0.0, 0.0])
    B_alt = np.diag([7.0, 0.0, 0.0])

    # Ambos tem posto 1 e atingem o minimo espectral sigma_2 = 4
    assert np.linalg.matrix_rank(A1) == 1 and np.linalg.matrix_rank(B_alt) == 1
    assert abs(float(np.linalg.norm(A - A1, ord=2)) - 4.0) < 1e-12
    assert abs(float(np.linalg.norm(A - B_alt, ord=2)) - 4.0) < 1e-12
    # Mas Frobenius distingue estritamente: 17 < 26
    assert abs(float(np.linalg.norm(A - A1, ord="fro") ** 2) - 17.0) < 1e-12
    assert abs(float(np.linalg.norm(A - B_alt, ord="fro") ** 2) - 26.0) < 1e-12

    # Passo 5: perturbacao minima para singularidade nao e unica na norma espectral
    dA_1 = np.diag([0.0, 0.0, -1.0])
    dA_2 = np.diag([-1.0, 0.0, -1.0])
    assert abs(float(np.linalg.norm(dA_1, ord=2)) - 1.0) < 1e-12
    assert abs(float(np.linalg.norm(dA_2, ord=2)) - 1.0) < 1e-12
    assert np.linalg.matrix_rank(A + dA_1) == 2
    assert np.linalg.matrix_rank(A + dA_2) == 2
    assert float(np.linalg.norm(dA_1, ord="fro")) < float(np.linalg.norm(dA_2, ord="fro"))


def verify_ex_12() -> float:
    """Ex 12: Regularizacao de Tikhonov via SVD, filtro espectral e lambda* = 2."""
    A = np.array([
        [6.0,  6.0],
        [8.0,  8.0],
        [0.1, -0.1],
    ])
    b = np.array([6.0, 8.0, 1.0])

    AtA = A.T @ A
    assert np.allclose(AtA, np.array([[100.01, 99.99], [99.99, 100.01]]))
    s = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(s, [10.0 * math.sqrt(2.0), 0.1 * math.sqrt(2.0)])
    assert abs(float(s[0] / s[1]) - 100.0) < 1e-11
    assert abs(float(np.linalg.cond(AtA, p=2)) - 10000.0) < 1e-7

    # Solucao sem regularizacao: x+ = [5.5, -4.5]^T
    x_plus = np.linalg.pinv(A) @ b
    assert np.allclose(x_plus, np.array([5.5, -4.5]))

    # Menor lambda > 0 tal que kappa_2(A^T A + lambda I) <= 100:
    # (200 + lam) / (0.02 + lam) = 100 => 99 lam = 198 => lam* = 2
    lam_star = 2.0
    M_reg = AtA + lam_star * np.eye(2)
    assert abs(float(np.linalg.cond(M_reg, p=2)) - 100.0) < 1e-10

    # Equivalencia sistema aumentado vs filtro SVD vs (A^T A + lam I)^{-1} A^T b
    A_aug = np.vstack([A, math.sqrt(lam_star) * np.eye(2)])
    b_aug = np.concatenate([b, np.zeros(2)])
    x_aug, _, _, _ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
    x_norm = np.linalg.solve(M_reg, A.T @ b)

    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    x_svd = sum((sv[i] / (sv[i] ** 2 + lam_star)) * float(U[:, i] @ b) * Vt[i] for i in range(2))
    assert np.allclose(x_aug, x_norm)
    assert np.allclose(x_aug, x_svd)

    # Valores exatos de x_lam para lam = 2:
    # f1 = 200/202 = 100/101, f2 = 0.02/2.02 = 1/101
    # x_lam = (100/101) * [0.5, 0.5] + (1/101) * [5, -5] = [55/101, 45/101]
    x_expected = np.array([55.0 / 101.0, 45.0 / 101.0])
    assert np.allclose(x_svd, x_expected)

    # Limite lam -> 0+ converge para x+ (tambem em matriz singular, via sistema aumentado estavel)
    A_sing = np.array([[1.0, 2.0], [2.0, 4.0]])
    b_sing = np.array([5.0, 10.0])
    x_sing_pinv = np.linalg.pinv(A_sing) @ b_sing
    lam_small = 1e-10
    A_sing_aug = np.vstack([A_sing, math.sqrt(lam_small) * np.eye(2)])
    b_sing_aug = np.concatenate([b_sing, np.zeros(2)])
    x_sing_reg, _, _, _ = np.linalg.lstsq(A_sing_aug, b_sing_aug, rcond=None)
    assert np.allclose(x_sing_reg, x_sing_pinv, atol=1e-9)

    # Traps para lambda* = 2:
    assert abs(1.98 - (200.0 / 100.0 - 0.02)) < 1e-12   # omitiu lambda no numerador
    assert abs(0.02 - (s[1] ** 2)) < 1e-12              # sigma_2^2
    assert abs(100.0 - float(s[0] / s[1])) < 1e-11      # kappa_2(A)
    assert abs(2.02 - (0.02 + 2.0)) < 1e-12             # sigma_2^2 + lambda*

    return lam_star


def verify_ex_13() -> None:
    """Ex 13: Problema de Procrustes Ortogonal e Decomposicao Polar via SVD."""
    A = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])
    B = np.array([
        [5.0, -8.0],
        [3.0,  3.0],
        [1.0,  0.0],
    ])

    M = A.T @ B
    assert np.allclose(M, np.array([[6.0, -8.0], [4.0, 3.0]]))
    MMt = M @ M.T
    assert np.allclose(MMt, np.diag([100.0, 25.0]))

    U, s, Vt = np.linalg.svd(M)
    assert np.allclose(s, [10.0, 5.0])
    Q_star = U @ Vt
    Q_expected = np.array([[3.0, -4.0], [4.0, 3.0]]) / 5.0
    assert np.allclose(Q_star, Q_expected)
    assert np.allclose(Q_star.T @ Q_star, np.eye(2))
    assert abs(float(np.linalg.det(Q_star)) - 1.0) < 1e-12

    # Distancia minima ao quadrado: ||A||_F^2 + ||B||_F^2 - 2(s1 + s2) = 4 + 108 - 30 = 82
    err_sq = float(np.linalg.norm(A @ Q_star - B, ord="fro") ** 2)
    assert abs(err_sq - 82.0) < 1e-11
    # Comparacao com Q = I_2: erro^2 = 94 > 82
    assert abs(float(np.linalg.norm(A - B, ord="fro") ** 2) - 94.0) < 1e-11

    # Segunda via: parametrizacao direta de rotacoes e reflexoes em O(2)
    # tr(Q(theta)^T M) = (6+3)cos(theta) + (4-(-8))sin(theta) = 9 cos + 12 sin <= sqrt(81+144) = 15
    assert abs(math.hypot(9.0, 12.0) - 15.0) < 1e-12
    # Reflexoes: (6-3)cos + (4+(-8))sin = 3 cos - 4 sin <= 5 < 15
    assert abs(math.hypot(3.0, -4.0) - 5.0) < 1e-12
    for theta in np.linspace(0.0, 2.0 * math.pi, 360):
        Q_rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        Q_ref = np.array([[math.cos(theta), math.sin(theta)], [math.sin(theta), -math.cos(theta)]])
        assert float(np.linalg.norm(A @ Q_rot - B, ord="fro") ** 2) >= 82.0 - 1e-10
        assert float(np.linalg.norm(A @ Q_ref - B, ord="fro") ** 2) >= 82.0 - 1e-10

    # (c) Corolario: decomposicao polar B_sq = W H e matriz ortogonal mais proxima
    U_m, s_m, Vt_m = np.linalg.svd(M)
    W = U_m @ Vt_m
    H = Vt_m.T @ np.diag(s_m) @ Vt_m
    assert np.allclose(W @ H, M)
    assert np.allclose(H, H.T)
    assert np.all(np.linalg.eigvalsh(H) > 0.0)
    dist_fro = float(np.linalg.norm(M - W, ord="fro"))
    dist_spec = float(np.linalg.norm(M - W, ord=2))
    assert abs(dist_fro - math.sqrt((10.0 - 1.0) ** 2 + (5.0 - 1.0) ** 2)) < 1e-12
    assert abs(dist_spec - 9.0) < 1e-12


def verify_ex_14() -> float:
    """Ex 14: Sintese final — grafo diamante K4-e, PCA via SVD, L+, energia e float64."""
    # (a) Grafo diamante K4 sem a aresta {1, 4}
    L = np.array([
        [ 2.0, -1.0, -1.0,  0.0],
        [-1.0,  3.0, -1.0, -1.0],
        [-1.0, -1.0,  3.0, -1.0],
        [ 0.0, -1.0, -1.0,  2.0],
    ])
    q1 = np.array([1.0, 1.0, 1.0, 1.0]) / 2.0
    q2 = np.array([1.0, 0.0, 0.0, -1.0]) / math.sqrt(2.0)
    q3 = np.array([1.0, -1.0, -1.0, 1.0]) / 2.0
    q4 = np.array([0.0, 1.0, -1.0, 0.0]) / math.sqrt(2.0)
    Q = np.column_stack([q1, q2, q3, q4])
    assert np.allclose(Q.T @ Q, np.eye(4))
    assert np.allclose(L @ Q, Q @ np.diag([0.0, 2.0, 4.0, 4.0]))
    assert abs(float(np.linalg.norm(L, ord=2) * np.linalg.norm(np.linalg.pinv(L), ord=2)) - 2.0) < 1e-12

    # (b) Base ortonormal de span{1_5}^perp em R^5
    # Construimos 4 vetores ortonormais u1, u2, u3, u4 ortogonais a 1_5
    raw_u = np.array([
        [1.0, -1.0,  0.0,  0.0,  0.0],
        [1.0,  1.0, -2.0,  0.0,  0.0],
        [1.0,  1.0,  1.0, -3.0,  0.0],
        [1.0,  1.0,  1.0,  1.0, -4.0],
    ]).T
    U_perp = np.column_stack([raw_u[:, i] / np.linalg.norm(raw_u[:, i]) for i in range(4)])
    assert np.allclose(U_perp.T @ U_perp, np.eye(4))
    assert np.allclose(U_perp.T @ np.ones(5), np.zeros(4))
    u1, u2, u3, u4 = [U_perp[:, i] for i in range(4)]

    eps = 1e-9
    X_til = 10.0 * np.outer(u1, q2) + 2.0 * np.outer(u2, q3) + eps * np.outer(u3, q4)
    assert np.allclose(X_til.mean(axis=0), np.zeros(4), atol=1e-15)
    assert np.allclose(X_til @ q1, np.zeros(5), atol=1e-15)

    # Covariancia C = (1/4) X_til^T X_til: autovalores 25, 1, eps^2/4, 0
    C_exact = 25.0 * np.outer(q2, q2) + 1.0 * np.outer(q3, q3) + (eps ** 2 / 4.0) * np.outer(q4, q4)
    C_num = (X_til.T @ X_til) / 4.0
    assert np.allclose(C_num, C_exact, atol=1e-14)

    # Aproximacao otima de posto 1: ||X_til - X_1||_2 = 2, ||X_til - X_1||_F = sqrt(4 + eps^2)
    X1 = 10.0 * np.outer(u1, q2)
    assert abs(float(np.linalg.norm(X_til - X1, ord=2)) - 2.0) < 1e-12
    assert abs(float(np.linalg.norm(X_til - X1, ord="fro")) - math.sqrt(4.0 + eps ** 2)) < 1e-12

    # (c) Pseudoinversa e energia laplaciana para b = 10 u1 + 4 u2 + 3 u4 (exato para todo eps > 0)
    b = 10.0 * u1 + 4.0 * u2 + 3.0 * u4
    x_expected = q2 + 2.0 * q3
    for eps_test in [0.5, 1e-2, 1e-4]:
        X_t = 10.0 * np.outer(u1, q2) + 2.0 * np.outer(u2, q3) + eps_test * np.outer(u3, q4)
        x_p = np.linalg.pinv(X_t, rcond=1e-12) @ b
        assert np.allclose(x_p, x_expected, atol=1e-5)
    res_norm = float(np.linalg.norm(b - X_til @ x_expected))
    assert abs(res_norm - 3.0) < 1e-12

    # Energia laplaciana: (q2 + 2 q3)^T L (q2 + 2 q3) = 1^2 * 2 + 2^2 * 4 = 18
    energy_lap = float(x_expected @ L @ x_expected)
    assert abs(energy_lap - 18.0) < 1e-12
    assert abs(float(x_expected @ x_expected) - 5.0) < 1e-12

    # (d) Estabilidade em float64 para eps = 1e-9:
    # svd(X_til) preserva eps = 1e-9 (~7 digitos), eigh(C) perde eps^2/4 = 2.5e-19
    s_svd = np.linalg.svd(X_til, compute_uv=False)
    assert abs(s_svd[2] - eps) / eps < 1e-5
    evals_C_num = sorted(np.linalg.eigvalsh(C_num), reverse=True)
    assert abs(evals_C_num[2] - (eps ** 2 / 4.0)) / (eps ** 2 / 4.0) > 100.0

    # Ruido 1e-9 u3 amplificado por 1/eps = 1e9 -> componente +1 em q4 na expressao exata;
    # truncamento SVD em k = 2 (rcond = 1e-6) estabiliza e recupera x_expected com precisao de maquina
    b_noisy = b + eps * u3
    X_pinv_exact = (1.0 / 10.0) * np.outer(q2, u1) + (1.0 / 2.0) * np.outer(q3, u2) + (1.0 / eps) * np.outer(q4, u3)
    assert np.allclose(X_pinv_exact @ b_noisy, x_expected + q4, atol=1e-12)
    x_trunc2 = np.linalg.pinv(X_til, rcond=1e-6) @ b_noisy
    assert np.allclose(x_trunc2, x_expected, atol=1e-12)

    # Traps para energia laplaciana (x+)^T L x+ = 18:
    assert abs(5.0 - float(x_expected @ x_expected)) < 1e-12  # ||x+||_2^2 = 5
    assert abs(10.0 - (1.0 * 2.0 + 2.0 * 4.0)) < 1e-12        # esqueceu elevar 2 ao quadrado
    assert abs(16.0 - (4.0 * 4.0)) < 1e-12                    # omitiu parcela de q2
    assert abs(9.0 - (res_norm ** 2)) < 1e-12                 # ||e||_2^2 = 9

    return energy_lap


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-05.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01_kappa2 = verify_ex_01()
    ex02_norm_e = verify_ex_02()
    ex03_x2 = verify_ex_03()
    ex04_rel_err = verify_ex_04()
    verify_ex_05()
    verify_ex_06()
    ex07_norm_x = verify_ex_07()
    verify_ex_08()
    ex09_kappa_025 = verify_ex_09()
    verify_ex_10()
    verify_ex_11()
    ex12_lam_star = verify_ex_12()
    verify_ex_13()
    ex14_energy_lap = verify_ex_14()

    validate_env_numeric_checks({
        "pratica-parte-05-ex-01": ex01_kappa2,
        "pratica-parte-05-ex-02": ex02_norm_e,
        "pratica-parte-05-ex-03": ex03_x2,
        "pratica-parte-05-ex-04": ex04_rel_err,
        "pratica-parte-05-ex-07": ex07_norm_x,
        "pratica-parte-05-ex-09": ex09_kappa_025,
        "pratica-parte-05-ex-12": ex12_lam_star,
        "pratica-parte-05-ex-14": ex14_energy_lap,
    })
    print("pratica_parte_05_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
