from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.linalg import cholesky, lu, qr, schur, svd


def verify_ex_01() -> float:
    """Ex 1: PA = LU, quatro subespacos e SVD exata de A(t) em t = 0."""
    # A(t) = [[1, 1, 0], [1, 1, t], [2, -2, 1]]
    for t in [2.0, -3.0, 0.5]:
        A = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, t], [2.0, -2.0, 1.0]])
        P = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        L = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        U = np.array([[1.0, 1.0, 0.0], [0.0, -4.0, 1.0], [0.0, 0.0, t]])
        assert np.allclose(P @ A, L @ U)
        # det(P) = -1, det(U) = -4t => det(A) = 4t
        assert abs(np.linalg.det(A) - 4.0 * t) < 1e-12

    # Caso critico t = 0
    A0 = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, -2.0, 1.0]])
    assert np.linalg.matrix_rank(A0) == 2

    # Quatro subespacos
    v_null = np.array([1.0, -1.0, -4.0])
    u_left = np.array([-1.0, 1.0, 0.0])
    assert np.allclose(A0 @ v_null, 0.0)
    assert np.allclose(A0.T @ u_left, 0.0)

    # SVD exata de A(0): sigma1 = 3, sigma2 = 2, sigma3 = 0
    s = np.linalg.svd(A0, compute_uv=False)
    assert np.allclose(s, [3.0, 2.0, 0.0], atol=1e-12)

    v1 = np.array([2.0, -2.0, 1.0]) / 3.0
    v2 = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    v3 = np.array([1.0, -1.0, -4.0]) / math.sqrt(18.0)
    u1 = np.array([0.0, 0.0, 1.0])
    u2 = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    u3 = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0)

    U_mat = np.column_stack([u1, u2, u3])
    V_mat = np.column_stack([v1, v2, v3])
    assert np.allclose(U_mat.T @ U_mat, np.eye(3))
    assert np.allclose(V_mat.T @ V_mat, np.eye(3))
    assert np.allclose(U_mat @ np.diag([3.0, 2.0, 0.0]) @ V_mat.T, A0)
    assert np.allclose(3.0 * np.outer(u1, v1) + 2.0 * np.outer(u2, v2), A0)

    # Razao sigma1 / sigma2 = 1.5
    ratio = float(s[0] / s[1])
    assert abs(ratio - 1.5) < 1e-12

    # Traps para expected = 1.5:
    # Trap 1: sigma1^2 / sigma2^2 = 9/4 = 2.25 (esqueceu de extrair a raiz dos autovalores de A^T A)
    assert abs((s[0] ** 2) / (s[1] ** 2) - 2.25) < 1e-12
    # Trap 2: sigma2 / sigma1 = 2/3 (inverteu a razao)
    assert abs((s[1] / s[0]) - (2.0 / 3.0)) < 1e-12
    # Trap 3: ||A(0)||_F = sqrt(13) (confundiu razao espectral com norma de Frobenius)
    assert abs(np.linalg.norm(A0, "fro") - math.sqrt(13.0)) < 1e-12

    return ratio


def verify_ex_02() -> float:
    """Ex 2: P_2(R) com produto interno ponderado nos nos {-1, 0, 1}, mudanca de base e projecao ortogonal."""
    W = np.diag([1.0, 2.0, 1.0])
    # Mudanca da base monomial B = {1, t, t^2} para base de Lagrange L = {L_-1, L_0, L_1}
    # [p]_L = P [p]_B
    P = np.array([[1.0, -1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    Pinv = np.linalg.inv(P)
    assert np.allclose(Pinv, [[0.0, 1.0, 0.0], [-0.5, 0.0, 0.5], [0.5, -1.0, 0.5]])

    # Matriz de Gram na base monomial: G_B = P^T W P
    G_B = P.T @ W @ P
    assert np.allclose(G_B, [[4.0, 0.0, 2.0], [0.0, 2.0, 0.0], [2.0, 0.0, 2.0]])
    assert np.all(np.linalg.eigvalsh(G_B) > 0.0)

    # Projecao ortogonal T sobre W_sub = span{1}^perp = {p : p(-1) + 2p(0) + p(1) = 0}
    ones_L = np.array([1.0, 1.0, 1.0])
    norm1_sq = float(ones_L @ W @ ones_L)
    assert abs(norm1_sq - 4.0) < 1e-12

    Pi1_L = np.outer(ones_L, W @ ones_L) / norm1_sq
    T_L = np.eye(3) - Pi1_L
    assert np.allclose(T_L, [[0.75, -0.5, -0.25], [-0.25, 0.5, -0.25], [-0.25, -0.5, 0.75]])

    # Mudanca de base: [T]_B = P^{-1} [T]_L P
    T_B = Pinv @ T_L @ P
    assert np.allclose(T_B, [[0.0, 0.0, -0.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(T_B @ T_B, T_B)
    assert not np.allclose(T_B, T_B.T)  # Nao simetrica na metrica euclidiana
    assert np.allclose(G_B @ T_B, T_B.T @ G_B)  # Autoadjunta na metrica W

    # Aplicacao a p(t) = 2 + 3t + 6t^2
    p_B = np.array([2.0, 3.0, 6.0])
    Tp_B = T_B @ p_B
    assert np.allclose(Tp_B, [-3.0, 3.0, 6.0])
    r_B = p_B - Tp_B
    assert np.allclose(r_B, [5.0, 0.0, 0.0])

    # Conferencia via valores nos nos e Pitagoras
    p_L = P @ p_B
    Tp_L = P @ Tp_B
    r_L = P @ r_B
    assert np.allclose(p_L, [5.0, 2.0, 11.0])
    assert np.allclose(Tp_L, [0.0, -3.0, 6.0])
    assert np.allclose(r_L, [5.0, 5.0, 5.0])
    assert abs(float(Tp_L @ W @ r_L)) < 1e-12

    norm_p_sq = float(p_L @ W @ p_L)
    norm_Tp_sq = float(Tp_L @ W @ Tp_L)
    norm_r_sq = float(r_L @ W @ r_L)
    assert abs(norm_p_sq - 154.0) < 1e-12
    assert abs(norm_Tp_sq - 54.0) < 1e-12
    assert abs(norm_r_sq - 100.0) < 1e-12
    assert abs(norm_Tp_sq + norm_r_sq - norm_p_sq) < 1e-12

    dist_W = math.sqrt(norm_r_sq)
    assert abs(dist_W - 10.0) < 1e-12

    # Traps para expected = 10:
    # Trap 1: 100 (esqueceu raiz quadrada)
    assert abs(norm_r_sq - 100.0) < 1e-12
    # Trap 2: 5 (tomou o coeficiente constante 5 sem multiplicar por ||1||_W = 2)
    assert abs(r_B[0] - 5.0) < 1e-12
    # Trap 3: sqrt(54) ~ 7.348469 (calculou ||T(p)||_W em vez de ||p - T(p)||_W)
    assert abs(math.sqrt(norm_Tp_sq) - 7.3484692283495345) < 1e-6
    # Trap 4: 5*sqrt(3) ~ 8.660254 (esqueceu peso 2 no no central t=0)
    assert abs(float(np.linalg.norm(r_L)) - 5.0 * math.sqrt(3.0)) < 1e-6

    return dist_W


def verify_ex_03() -> None:
    """Ex 3: claim_eval — A = LU com u_ii > 0 implica autovalores reais positivos e q(x) > 0?"""
    # Contraexemplo 1 (refuta ambas as conclusoes simultaneamente)
    A1 = np.array([[1.0, 2.0], [-2.0, -3.0]])
    L1 = np.array([[1.0, 0.0], [-2.0, 1.0]])
    U1 = np.array([[1.0, 2.0], [0.0, 1.0]])
    assert np.allclose(A1, L1 @ U1)
    assert np.all(np.diag(U1) > 0.0)
    assert abs(np.linalg.det(A1) - 1.0) < 1e-12
    evals1 = np.linalg.eigvals(A1)
    assert np.allclose(evals1, [-1.0, -1.0])
    e2 = np.array([0.0, 1.0])
    assert float(e2 @ A1 @ e2) == -3.0 < 0.0

    # Contraexemplo 2 (autovalores reais positivos, mas forma quadratica indefinida)
    A2 = np.array([[1.0, 4.0], [0.0, 1.0]])
    assert np.all(np.diag(A2) > 0.0)
    assert np.allclose(np.linalg.eigvals(A2), [1.0, 1.0])
    x = np.array([1.0, -1.0])
    assert float(x @ A2 @ x) == -2.0 < 0.0
    S2 = 0.5 * (A2 + A2.T)
    assert np.min(np.linalg.eigvalsh(S2)) < 0.0

    # Caso simetrico (verdadeiro pelo Teste de Sylvester)
    rng = np.random.default_rng(103)
    for _ in range(10):
        M = rng.normal(size=(4, 4))
        S = M.T @ M + 0.5 * np.eye(4)
        # Sem trocas, todos os menores principais lideres > 0 <=> u_ii > 0
        P_lu, L_lu, U_lu = lu(S)
        assert np.all(np.linalg.eigvalsh(S) > 0.0)
        for k in range(1, 5):
            assert np.linalg.det(S[:k, :k]) > 0.0


def verify_ex_04() -> None:
    """Ex 4: critique — auditoria da falsa prova de (AB)^+ = B^+ A^+."""
    # Contraexemplo minimo: A 1x2, B 2x1
    A = np.array([[1.0, 1.0]])
    B = np.array([[1.0], [0.0]])
    AB = A @ B
    assert np.allclose(AB, [[1.0]])
    AB_pinv = np.linalg.pinv(AB)
    B_pinv_A_pinv = np.linalg.pinv(B) @ np.linalg.pinv(A)
    assert np.allclose(AB_pinv, [[1.0]])
    assert np.allclose(B_pinv_A_pinv, [[0.5]])
    assert not np.allclose(AB_pinv, B_pinv_A_pinv)

    # As projecoes ortogonais P1 = B B^+ e P2 = A^+ A NAO comutam
    P1 = B @ np.linalg.pinv(B)
    P2 = np.linalg.pinv(A) @ A
    assert np.allclose(P1, [[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(P2, [[0.5, 0.5], [0.5, 0.5]])
    assert not np.allclose(P1 @ P2, P2 @ P1)
    assert not np.allclose(P1 @ P2, (P1 @ P2).T)

    # Condicao suficiente 1: A posto completo por colunas (A^+ A = I_k) e B posto completo por linhas (B B^+ = I_k)
    rng = np.random.default_rng(104)
    A_fc = rng.normal(size=(5, 3))
    B_fr = rng.normal(size=(3, 4))
    assert np.allclose(np.linalg.pinv(A_fc @ B_fr), np.linalg.pinv(B_fr) @ np.linalg.pinv(A_fc), atol=1e-11)

    # Condicao suficiente 2: A com colunas ortonormais (A^T A = I) ou B com linhas ortonormais (B B^T = I)
    Q_a, _ = qr(rng.normal(size=(5, 3)), mode="economic")
    B_any = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 0.0]])  # posto deficiente
    assert np.allclose(np.linalg.pinv(Q_a @ B_any), np.linalg.pinv(B_any) @ np.linalg.pinv(Q_a), atol=1e-11)


def verify_ex_05() -> float:
    """Ex 5: Markov ciclica em C_3, forma real 2x2 de escala-rotacao e Laplaciana L(C_3)."""
    M = np.array([[0.5, 0.0, 0.5], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
    # Duplamente estocastica
    assert np.allclose(M.sum(axis=0), [1.0, 1.0, 1.0])
    assert np.allclose(M.sum(axis=1), [1.0, 1.0, 1.0])

    # Estado estacionario
    pi = np.array([1.0, 1.0, 1.0]) / 3.0
    assert np.allclose(M @ pi, pi)

    # Base ortonormal Q com q1 = [1,1,1]/sqrt(3)
    Q = np.column_stack([
        np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
        np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0),
        np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0),
    ])
    assert np.allclose(Q.T @ Q, np.eye(3))
    B = Q.T @ M @ Q
    c = 0.25
    s = math.sqrt(3.0) / 4.0
    B_expected = np.array([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c],
    ])
    assert np.allclose(B, B_expected, atol=1e-12)

    # Autovalores complexos: 1 e 1/4 +/- i*sqrt(3)/4 = (1/2) * exp(+/- i*pi/3)
    r = 0.5
    phi = math.pi / 3.0
    assert abs(r * math.cos(phi) - c) < 1e-12
    assert abs(r * math.sin(phi) - s) < 1e-12

    # Potencia k = 6: B^6 = diag(1, 1/64, 1/64)
    M6 = np.linalg.matrix_power(M, 6)
    B6 = np.diag([1.0, 1.0 / 64.0, 1.0 / 64.0])
    assert np.allclose(M6, Q @ B6 @ Q.T, atol=1e-12)

    x0 = np.array([1.0, 0.0, 0.0])
    x6 = M6 @ x0
    assert np.allclose(x6, [11.0 / 32.0, 21.0 / 64.0, 21.0 / 64.0], atol=1e-12)

    # Conexao com a Laplaciana de C_3
    L_C3 = np.array([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]])
    assert np.allclose(np.eye(3) - 0.5 * (M + M.T), 0.25 * L_C3)
    assert np.allclose(np.eye(3) - M.T @ M, 0.25 * L_C3)
    evals_L = np.linalg.eigvalsh(L_C3)
    assert np.allclose(evals_L, [0.0, 3.0, 3.0])

    # Dissipacao quadratica ||x_k - pi||_2^2 = (1/4)^k ||x_0 - pi||_2^2
    d0 = x0 - pi
    d1 = M @ x0 - pi
    assert abs(float(d0 @ d0) - float(d1 @ d1) - 0.25 * float(d0 @ L_C3 @ d0)) < 1e-12

    val = float(x6[0])
    assert abs(val - 0.34375) < 1e-12

    # Traps para expected = 0.34375 (= 11/32):
    # Trap 1: 1/3 ~ 0.333333 (respondeu o estado estacionario limite em vez de k=6)
    assert abs((1.0 / 3.0) - 0.3333333333) < 1e-6
    # Trap 2: 21/64 = 0.328125 (tomou a 2.a ou 3.a coordenada de M^6 x0)
    assert abs(float(x6[1]) - 0.328125) < 1e-12
    # Trap 3: 1/3 + 1/64 = 67/192 ~ 0.348958 (esqueceu o fator 2/3 da projecao de x0 - pi)
    assert abs((1.0 / 3.0 + 1.0 / 64.0) - 0.3489583333) < 1e-6
    # Trap 4: 1/3 - 2/(3*64) = 31/96 ~ 0.322917 (errou o sinal de cos(6*pi/3) = +1)
    assert abs((1.0 / 3.0 - 2.0 / 192.0) - 0.3229166667) < 1e-6

    return val


def verify_ex_06() -> None:
    """Ex 6: construct — matriz real 3x3 defeituosa com Schur, nucleo e Frobenius prescritos."""
    Q = np.array([[2.0, 2.0, 1.0], [1.0, -2.0, 2.0], [-2.0, 1.0, 2.0]]) / 3.0
    assert np.allclose(Q.T @ Q, np.eye(3))
    T = np.array([[2.0, 3.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
    A = Q @ T @ Q.T
    assert np.allclose(9.0 * A, [[28.0, -16.0, 2.0], [2.0, 4.0, -5.0], [-16.0, 4.0, 4.0]])

    # Polinomio caracteristico: lambda * (lambda - 2)^2
    evals = np.sort(np.linalg.eigvals(A).real)
    assert np.allclose(evals, [0.0, 2.0, 2.0], atol=1e-7)

    # Defeituosa: dim N(A - 2I) = 1 < 2
    assert np.linalg.matrix_rank(A - 2.0 * np.eye(3)) == 2
    # Nucleo = span{[1, 2, 2]^T}
    assert np.linalg.matrix_rank(A) == 2
    assert np.allclose(A @ np.array([1.0, 2.0, 2.0]), 0.0)

    # ||A||_F^2 = 17
    assert abs(np.linalg.norm(A, "fro") ** 2 - 17.0) < 1e-12

    # Valores singulares exatos: sigma1 = 4, sigma2 = 1, sigma3 = 0
    s = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(s, [4.0, 1.0, 0.0], atol=1e-12)

    # Amplificacao transiente: ||A q2|| = sqrt(13) > 2 = rho(A), e max ||A x|| = 4 > 2
    assert abs(np.linalg.norm(A @ Q[:, 1]) - math.sqrt(13.0)) < 1e-12


def verify_ex_07() -> float:
    """Ex 7: variation_chain — Laplaciana regularizada S(mu) = L(C_4) + mu I_4, Cholesky e kappa_2."""
    L_C4 = np.array([
        [2.0, -1.0, 0.0, -1.0],
        [-1.0, 2.0, -1.0, 0.0],
        [0.0, -1.0, 2.0, -1.0],
        [-1.0, 0.0, -1.0, 2.0],
    ])
    evals_L = np.linalg.eigvalsh(L_C4)
    assert np.allclose(evals_L, [0.0, 2.0, 2.0, 4.0], atol=1e-12)
    assert np.allclose(L_C4 @ np.ones(4), 0.0)

    # Para qualquer mu > 0, kappa_2(S(mu)) = (4 + mu)/mu = 1 + 4/mu
    for mu in [0.25, 0.5, 0.8, 1.0, 2.0, 4.0]:
        S = L_C4 + mu * np.eye(4)
        assert abs(np.linalg.cond(S) - (1.0 + 4.0 / mu)) < 1e-12

    # Valor critico mu tal que kappa_2(S(mu)) = 6 => 1 + 4/mu = 6 => mu = 0.8
    mu_crit = 0.8
    S_crit = L_C4 + mu_crit * np.eye(4)
    assert abs(np.linalg.cond(S_crit) - 6.0) < 1e-12

    # Fatoracao de Cholesky exata para mu = 1: diag^2 = (3, 8/3, 21/8, 15/7), det = 45
    S1 = L_C4 + np.eye(4)
    Lc = cholesky(S1, lower=True)
    assert np.allclose(Lc @ Lc.T, S1)
    assert np.allclose(np.diag(Lc) ** 2, [3.0, 8.0 / 3.0, 21.0 / 8.0, 15.0 / 7.0], atol=1e-12)
    assert abs(float(np.prod(np.diag(Lc) ** 2)) - 45.0) < 1e-12
    assert abs(np.linalg.det(S1) - 45.0) < 1e-12
    assert abs(np.linalg.cond(S1) - 5.0) < 1e-12

    # Relacao com PA = LU (sem permutacao pois S1 > 0): U = D L_unit^T com D = diag(Lc)^2
    L_unit = Lc @ np.diag(1.0 / np.diag(Lc))
    U_lu = np.diag(np.diag(Lc)) @ Lc.T
    assert np.allclose(L_unit @ U_lu, S1)
    assert np.allclose(np.diag(U_lu), [3.0, 8.0 / 3.0, 21.0 / 8.0, 15.0 / 7.0], atol=1e-12)

    # Traps para expected = 0.8:
    # Trap 1: 4/6 ~ 0.666667 (usou 4/mu = 6 em vez de (4+mu)/mu = 6)
    assert abs((4.0 / 6.0) - 0.6666666667) < 1e-6
    # Trap 2: 2/5 = 0.4 (usou lambda_2 = 2 em vez de lambda_max = 4 no numerador)
    assert abs((2.0 / 5.0) - 0.4) < 1e-12
    # Trap 3: 1.0 (valor correspondente a kappa_2 = 5, nao kappa_2 = 6)
    assert abs(1.0 - 4.0 / (5.0 - 1.0)) < 1e-12
    # Trap 4: 1.25 (inverteu 5/4 em vez de 4/5)
    assert abs(1.25 - 5.0 / 4.0) < 1e-12

    return mu_crit


def verify_ex_08() -> None:
    """Ex 8: claim_eval — semelhanca preserva autovalores e posto, mas nao valores singulares (exceto P ortogonal)."""
    A = np.array([[1.0, 0.0], [0.0, 2.0]])
    P = np.array([[1.0, 2.0], [0.0, 1.0]])
    B = np.linalg.inv(P) @ A @ P
    assert np.allclose(B, [[1.0, -2.0], [0.0, 2.0]])

    # Mesmos autovalores e mesmo posto
    assert np.allclose(np.sort(np.linalg.eigvals(A)), np.sort(np.linalg.eigvals(B)))
    assert np.linalg.matrix_rank(A) == np.linalg.matrix_rank(B) == 2

    # Valores singulares diferentes: ||A||_F^2 = 5 vs ||B||_F^2 = 9
    sA = np.linalg.svd(A, compute_uv=False)
    sB = np.linalg.svd(B, compute_uv=False)
    assert abs(float(np.sum(sA ** 2)) - 5.0) < 1e-12
    assert abs(float(np.sum(sB ** 2)) - 9.0) < 1e-12
    assert not np.allclose(sA, sB)

    # Quando P e ortogonal, valores singulares sao exatamente preservados
    theta = 0.7
    Q = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    B_orth = Q.T @ A @ Q
    assert np.allclose(np.linalg.svd(B_orth, compute_uv=False), sA, atol=1e-12)


def verify_ex_09() -> float:
    """Ex 9: synthesis — malha quase colinear, 4 subespacos, QR vs equacoes normais, A^+ e kappa_2."""
    # Analitico para eps > 0 e ruido delta em N(A^T)
    for eps in [1e-2, 1e-4]:
        for delta in [0.0, 1.0, -2.0]:
            A = np.array([[1.0, 1.0], [1.0, 1.0], [0.0, eps]])
            b = np.array([3.0 + delta, 3.0 - delta, eps])

            # QR reduzida exata
            Q_ex = np.array([[1.0 / math.sqrt(2.0), 0.0], [1.0 / math.sqrt(2.0), 0.0], [0.0, 1.0]])
            R_ex = np.array([[math.sqrt(2.0), math.sqrt(2.0)], [0.0, eps]])
            assert np.allclose(Q_ex.T @ Q_ex, np.eye(2))
            assert np.allclose(Q_ex @ R_ex, A)

            x_hat = np.linalg.solve(R_ex, Q_ex.T @ b)
            assert np.allclose(x_hat, [2.0, 1.0], atol=1e-10)
            e = b - A @ x_hat
            assert np.allclose(e, [delta, -delta, 0.0], atol=1e-10)
            assert np.allclose(A.T @ e, [0.0, 0.0], atol=1e-10)

    # Colapso em eps = 0: descontinuidade de A^+
    A0 = np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    b0 = np.array([4.0, 2.0, 0.0])  # delta = 1
    x_pinv = np.linalg.pinv(A0) @ b0
    assert np.allclose(x_pinv, [1.5, 1.5], atol=1e-12)
    assert np.linalg.norm(x_pinv) < np.linalg.norm([2.0, 1.0])

    # Teste numerico em float64 para eps = 1e-9, delta = 0
    eps_small = 1e-9
    A_s = np.array([[1.0, 1.0], [1.0, 1.0], [0.0, eps_small]])
    b_s = np.array([3.0, 3.0, eps_small])
    Q_s, R_s = qr(A_s, mode="economic")
    x_qr = np.linalg.solve(R_s, Q_s.T @ b_s)
    assert np.linalg.norm(x_qr - np.array([2.0, 1.0])) < 1e-13

    # A^T A perde eps^2 = 1e-18 em float64 (2 + 1e-18 == 2.0) e torna-se singular
    ATA_s = A_s.T @ A_s
    assert ATA_s[1, 1] == 2.0
    assert np.linalg.det(ATA_s) == 0.0

    # Assintotica de kappa_2(A^T A): lim_{eps->0+} eps^2 * kappa_2(A^T A) = 8
    eps_ref = 1e-5
    A_ref = np.array([[1.0, 1.0], [1.0, 1.0], [0.0, eps_ref]])
    k_A = np.linalg.cond(A_ref)
    lim_val = (eps_ref ** 2) * (k_A ** 2)
    assert abs(lim_val - 8.0) < 1e-6

    # Formula exata dos autovalores de A^T A:
    # lambda_{1,2} = ((4 + eps^2) +/- sqrt((4 + eps^2)^2 - 8*eps^2)) / 2
    # kappa(A^T A) = lambda_1 / lambda_2 = (4 + O(eps^2)) / (eps^2 / 2 + O(eps^4)) -> 8 / eps^2
    expected_limit = 8.0

    # Traps para expected = 8:
    # Trap 1: 2.828427 (= 2*sqrt(2), limite de eps * kappa_2(A), esqueceu de elevar ao quadrado)
    assert abs(2.0 * math.sqrt(2.0) - 2.8284271247461903) < 1e-6
    # Trap 2: 4.0 (errou det(A^T A) = 2*eps^2 como 4*eps^2 ou sigma_2^2 = eps^2)
    assert abs(4.0 - 8.0 / 2.0) < 1e-12
    # Trap 3: 2.0 (confundiu com sigma_1 = 2 ou usou A = [[1,1],[1,1],[eps,-eps]])
    assert abs(2.0 - math.sqrt(4.0)) < 1e-12

    return expected_limit


def verify_ex_10() -> None:
    """Ex 10: critique — auditoria de 4 afirmacoes numericas/dinamicas em float64."""
    # (1) Mito do determinante: A = 0.1 I_12
    A1 = 0.1 * np.eye(12)
    assert abs(np.linalg.det(A1) - 1e-12) < 1e-24
    assert abs(np.linalg.cond(A1) - 1.0) < 1e-12

    # (2) Mito do residuo pequeno: C = [[1, 1], [1, 1 + 1e-6]]
    C = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-6]])
    b = np.array([2.0, 2.0 + 1e-6])
    x_exact = np.array([1.0, 1.0])
    x_approx = np.array([2.0, 0.0])
    assert np.allclose(C @ x_exact, b)
    res_norm = float(np.linalg.norm(b - C @ x_approx))
    rel_err = float(np.linalg.norm(x_exact - x_approx) / np.linalg.norm(x_exact))
    assert abs(res_norm - 1e-6) < 1e-15
    assert abs(rel_err - 1.0) < 1e-12
    assert np.linalg.cond(C) > 4e6

    # (3) Passo CORRETO: Q ortogonal => kappa_2(Q) = 1 e erro relativo exato preservado
    rng = np.random.default_rng(110)
    Q, _ = qr(rng.normal(size=(4, 4)))
    assert abs(np.linalg.cond(Q) - 1.0) < 1e-12
    b3 = rng.normal(size=4)
    db3 = 1e-4 * rng.normal(size=4)
    x3 = Q.T @ b3
    dx3 = Q.T @ db3
    assert abs(np.linalg.norm(dx3) / np.linalg.norm(x3) - np.linalg.norm(db3) / np.linalg.norm(b3)) < 1e-12

    # (4a) Pivoteamento vs condicionamento: M = [[1e-17, 1], [1, 1]]
    # Em float64, ulp(1e17) = 16.0, logo 1.0 - 1e17 == 2.0 - 1e17 == -1e17, gerando x1_nopiv == 0.0 exato
    eps = 1e-17
    M = np.array([[eps, 1.0], [1.0, 1.0]])
    b_m = np.array([1.0, 2.0])
    # Exata: x1 = 1/(1-eps) ~ 1, x2 = (1 - 2*eps)/(1-eps) ~ 1
    assert abs(np.linalg.cond(M) - (3.0 + math.sqrt(5.0)) / 2.0) < 1e-12
    # Eliminacao sem pivoteamento em float64:
    m21 = M[1, 0] / M[0, 0]
    u22 = M[1, 1] - m21 * M[0, 1]
    y2 = b_m[1] - m21 * b_m[0]
    x2_nopiv = y2 / u22
    x1_nopiv = (b_m[0] - M[0, 1] * x2_nopiv) / M[0, 0]
    assert u22 == -1e17
    assert y2 == -1e17
    assert x2_nopiv == 1.0
    assert x1_nopiv == 0.0  # erro relativo de 100% em x1 em float64!

    # (4b) Crescimento transiente com rho(B) = 0.8 < 1
    B = np.array([[0.8, 10.0], [0.0, 0.8]])
    e2 = np.array([0.0, 1.0])
    assert max(abs(np.linalg.eigvals(B))) == 0.8 < 1.0
    assert np.linalg.norm(B @ e2) > 10.0 > np.linalg.norm(e2)
    assert np.linalg.norm(np.linalg.matrix_power(B, 5) @ e2) > 20.0
    assert np.linalg.norm(np.linalg.matrix_power(B, 50) @ e2) < 0.01


def verify_ex_11() -> None:
    """Ex 11: construct — Decomposicao Polar A = QS, unicidade, Procrustes e exemplo A = [[-2, -4], [4, 2]]."""
    A = np.array([[-2.0, -4.0], [4.0, 2.0]])
    ATA = A.T @ A
    assert np.allclose(ATA, [[20.0, 16.0], [16.0, 20.0]])
    evals, V = np.linalg.eigh(ATA)
    # Ordenar decrescente: 36, 4
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    V = V[:, idx]
    sigma = np.sqrt(evals)
    assert np.allclose(sigma, [6.0, 2.0])

    S = V @ np.diag(sigma) @ V.T
    assert np.allclose(S, [[4.0, 2.0], [2.0, 4.0]])
    assert np.allclose(S @ S, ATA)
    assert np.all(np.linalg.eigvalsh(S) > 0.0)

    Q = A @ np.linalg.inv(S)
    assert np.allclose(Q, [[0.0, -1.0], [1.0, 0.0]])
    assert np.allclose(Q.T @ Q, np.eye(2))
    assert np.allclose(Q @ S, A)
    assert abs(np.linalg.det(Q) - 1.0) < 1e-12
    assert abs(np.linalg.det(S) - 12.0) < 1e-12
    assert abs(np.linalg.det(A) - np.linalg.det(Q) * np.linalg.det(S)) < 1e-12

    # Problema Ortogonal de Procrustes: ||A - Q||_F^2 = (6-1)^2 + (2-1)^2 = 26
    min_dist_sq = float(np.linalg.norm(A - Q, "fro") ** 2)
    assert abs(min_dist_sq - 26.0) < 1e-12

    # Conferir contra 200 matrizes ortogonais aleatorias (rotacoes e reflexoes)
    for theta in np.linspace(0.0, 2.0 * math.pi, 100):
        c, s = math.cos(theta), math.sin(theta)
        W_rot = np.array([[c, -s], [s, c]])
        W_ref = np.array([[c, s], [s, -c]])
        assert np.linalg.norm(A - W_rot, "fro") ** 2 >= min_dist_sq - 1e-10
        assert np.linalg.norm(A - W_ref, "fro") ** 2 >= min_dist_sq - 1e-10


def verify_ex_12() -> float:
    """Ex 12: variation_chain — PCA centrada, Eckart-Young e cruzamento espectral sem centralizacao."""
    X_tilde = np.array([
        [3.0, 3.0],
        [-3.0, -3.0],
        [-1.0, 1.0],
        [1.0, -1.0],
    ])
    # Media nula
    assert np.allclose(X_tilde.mean(axis=0), [0.0, 0.0])

    # (a) SVD e PCA centrada
    U, s, Vt = svd(X_tilde, full_matrices=False)
    assert np.allclose(s, [6.0, 2.0], atol=1e-12)
    var_ratio_1 = float(s[0] ** 2 / np.sum(s ** 2))
    assert abs(var_ratio_1 - 0.9) < 1e-12
    X1 = s[0] * np.outer(U[:, 0], Vt[0, :])
    assert abs(np.linalg.norm(X_tilde - X1, "fro") - 2.0) < 1e-12

    # (b) X(alpha) = X_tilde + 1 [alpha, -alpha]
    ones = np.ones((4, 1))
    v1 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    v2 = np.array([1.0, -1.0]) / math.sqrt(2.0)

    for alpha in [0.0, 1.0, 2.0, 3.0]:
        m = np.array([[alpha, -alpha]])
        Xa = X_tilde + ones @ m
        # 1^T X_tilde = 0 => Xa^T Xa = X_tilde^T X_tilde + 4 m^T m
        expected_gram = 36.0 * np.outer(v1, v1) + (4.0 + 8.0 * alpha ** 2) * np.outer(v2, v2)
        assert np.allclose(Xa.T @ Xa, expected_gram, atol=1e-12)

    # (c) Cruzamento espectral em alpha_c = 2: 4 + 8*alpha^2 = 36 => alpha^2 = 4 => alpha_c = 2
    alpha_c = 2.0
    X_crit = X_tilde + ones @ np.array([[alpha_c, -alpha_c]])
    assert np.allclose(np.linalg.svd(X_crit, compute_uv=False), [6.0, 6.0], atol=1e-12)

    # Para alpha = 3 > 2, a direcao singular dominante vira v2 (90 graus)
    X_big = X_tilde + ones @ np.array([[3.0, -3.0]])
    _, s_big, Vt_big = svd(X_big, full_matrices=False)
    assert abs(s_big[0] ** 2 - 76.0) < 1e-12
    assert abs(abs(float(Vt_big[0, :] @ v2)) - 1.0) < 1e-12

    # (d) Reescalonamento da 2.a coluna por k = 10 desloca CP1 para perto de e2
    D10 = np.diag([1.0, 10.0])
    X_scaled = X_tilde @ D10
    _, _, Vt_sc = svd(X_scaled, full_matrices=False)
    assert abs(Vt_sc[0, 1]) > 0.99

    # Traps para expected = 2:
    # Trap 1: 4 (esqueceu de extrair a raiz de alpha^2 = 4)
    assert abs(alpha_c ** 2 - 4.0) < 1e-12
    # Trap 2: 2*sqrt(2) ~ 2.828427 (usou ||m||^2 = alpha^2 em vez de 2*alpha^2)
    assert abs(math.sqrt(32.0 / 4.0) - 2.0 * math.sqrt(2.0)) < 1e-6
    # Trap 3: sqrt(36/8) = 3/sqrt(2) ~ 2.121320 (esqueceu o termo 4 ja presente em 4 + 8*alpha^2)
    assert abs(math.sqrt(36.0 / 8.0) - 2.1213203435596424) < 1e-6

    return alpha_c


def verify_ex_13() -> None:
    """Ex 13: critique — remocao de aresta em grafos, Fiedler e aproximacao de posto n-2 (contraexemplo diamante)."""
    # Grafo diamante G = C_4 + diagonal {1, 3} (indices 0 e 2)
    L_diam = np.array([
        [3.0, -1.0, -1.0, -1.0],
        [-1.0, 2.0, -1.0, 0.0],
        [-1.0, -1.0, 3.0, -1.0],
        [-1.0, 0.0, -1.0, 2.0],
    ])
    # Aresta e = {1, 3}: vetor de incidencia b_e = [1, 0, -1, 0]^T
    b_e = np.array([1.0, 0.0, -1.0, 0.0])
    L_C4 = L_diam - np.outer(b_e, b_e)
    assert np.allclose(L_C4, [
        [2.0, -1.0, 0.0, -1.0],
        [-1.0, 2.0, -1.0, 0.0],
        [0.0, -1.0, 2.0, -1.0],
        [-1.0, 0.0, -1.0, 2.0],
    ])

    # Espectro de L_diam = {0, 2, 4, 4}, espectro de L_C4 = {0, 2, 2, 4}
    evals_d = np.linalg.eigvalsh(L_diam)
    evals_c = np.linalg.eigvalsh(L_C4)
    assert np.allclose(evals_d, [0.0, 2.0, 4.0, 4.0], atol=1e-12)
    assert np.allclose(evals_c, [0.0, 2.0, 2.0, 4.0], atol=1e-12)

    # Passo 3 falha: autovetor de Fiedler de L_diam e v2 = [0, 1, 0, -1]^T / sqrt(2) com v2[0] == v2[2] == 0
    v2 = np.array([0.0, 1.0, 0.0, -1.0]) / math.sqrt(2.0)
    assert np.allclose(L_diam @ v2, 2.0 * v2)
    assert abs(v2[0] - v2[2]) < 1e-12
    assert abs(evals_c[1] - evals_d[1]) < 1e-12  # lambda_2 NAO cai estritamente!

    # Passo 4 falha: posto(L_C4) == posto(L_diam) == 3 (nao cai para n-2 = 2)
    assert np.linalg.matrix_rank(L_diam) == 3
    assert np.linalg.matrix_rank(L_C4) == 3

    # Passo 5 falha: melhor aproximacao de posto n-2 = 2 de L_diam descarta lambda_2 = 2 (erro F = 2)
    L_opt2 = L_diam - 2.0 * np.outer(v2, v2)
    assert np.linalg.matrix_rank(L_opt2) == 2
    assert abs(np.linalg.norm(L_diam - L_opt2, "fro") - 2.0) < 1e-12
    assert not np.allclose(L_opt2, L_C4)


def verify_ex_14() -> None:
    """Ex 14: claim_eval — ||Ax|| = ||A^T x|| <=> A normal (nao apenas simetrica/ortogonal) e sigma_i = |lambda_i|."""
    # Contraexemplo 1: matriz antissimetrica nao ortogonal
    A_skew = np.array([[0.0, -2.0], [2.0, 0.0]])
    assert np.allclose(A_skew.T @ A_skew, A_skew @ A_skew.T)
    assert not np.allclose(A_skew, A_skew.T)
    assert not np.allclose(A_skew.T @ A_skew, np.eye(2))

    # Contraexemplo 2: escala-rotacao 5*R_theta (nem simetrica, nem antissimetrica, nem ortogonal)
    A_sr = np.array([[3.0, -4.0], [4.0, 3.0]])
    assert np.allclose(A_sr.T @ A_sr, A_sr @ A_sr.T)
    assert not np.allclose(A_sr, A_sr.T)
    assert not np.allclose(A_sr, -A_sr.T)
    assert not np.allclose(A_sr.T @ A_sr, np.eye(2))

    # Verifica ||Ax|| == ||A^T x|| e sigma_i == |lambda_i| via Schur complexa
    rng = np.random.default_rng(114)
    for A in [A_skew, A_sr]:
        for _ in range(10):
            x = rng.normal(size=2)
            assert abs(np.linalg.norm(A @ x) - np.linalg.norm(A.T @ x)) < 1e-12
        T, U = schur(A, output="complex")
        # T deve ser diagonal
        assert np.allclose(T, np.diag(np.diag(T)), atol=1e-12)
        s = np.sort(np.linalg.svd(A, compute_uv=False))
        lam_abs = np.sort(np.abs(np.linalg.eigvals(A)))
        assert np.allclose(s, lam_abs, atol=1e-12)

    # Contraste com matriz nao normal: sum |lambda_i|^2 < ||A||_F^2 = sum sigma_i^2
    A_nn = np.array([[1.0, 3.0], [0.0, 1.0]])
    assert not np.allclose(A_nn.T @ A_nn, A_nn @ A_nn.T)
    assert np.sum(np.abs(np.linalg.eigvals(A_nn)) ** 2) < np.linalg.norm(A_nn, "fro") ** 2 - 1.0


def verify_ex_15() -> float:
    """Ex 15: construct — Regularizacao de Tikhonov, sistema aumentado, filtro SVD, limite A^+ e kappa_2."""
    A = np.array([
        [6.0, 6.0],
        [4.0, 4.0],
        [4.0, 4.0],
        [2.0, 2.0],
    ])
    b = np.array([6.0, 5.0, 3.0, 2.0])  # = A @ [0.5, 0.5] + [0, 1, -1, 0] (residuo em N(A^T))
    mu = 5.0

    # SVD de A: sigma1 = 12, sigma2 = 0
    U, s, Vt = svd(A, full_matrices=False)
    assert np.allclose(s, [12.0, 0.0], atol=1e-12)

    # (a) Sistema aumentado A_tilde = [A; mu I_2] tem posto completo 2
    A_tilde = np.vstack([A, mu * np.eye(2)])
    b_tilde = np.concatenate([b, np.zeros(2)])
    assert np.linalg.matrix_rank(A_tilde) == 2

    # (b) Formula do filtro espectral SVD vs equacoes normais regularizadas vs QR aumentado
    x_ne = np.linalg.solve(A.T @ A + (mu ** 2) * np.eye(2), A.T @ b)
    Q_aug, R_aug = qr(A_tilde, mode="economic")
    x_qr = np.linalg.solve(R_aug, Q_aug.T @ b_tilde)
    # Filtro SVD: (sigma1 / (sigma1^2 + mu^2)) * (u1^T b) * v1
    x_svd = (s[0] / (s[0] ** 2 + mu ** 2)) * float(U[:, 0] @ b) * Vt[0, :]

    assert np.allclose(x_ne, [72.0 / 169.0, 72.0 / 169.0], atol=1e-12)
    assert np.allclose(x_qr, x_ne, atol=1e-12)
    assert np.allclose(x_svd, x_ne, atol=1e-12)

    # Limite mu -> 0+ converge para A^+ b = [0.5, 0.5] (via QR aumentado estavel)
    x_pinv = np.linalg.pinv(A) @ b
    assert np.allclose(x_pinv, [0.5, 0.5], atol=1e-12)
    mu_tiny = 1e-6
    A_tilde_tiny = np.vstack([A, mu_tiny * np.eye(2)])
    Q_t, R_t = qr(A_tilde_tiny, mode="economic")
    x_tiny_qr = np.linalg.solve(R_t, Q_t.T @ b_tilde)
    assert np.allclose(x_tiny_qr, x_pinv, atol=1e-10)
    # Enquanto para mu = 1e-8 as equacoes normais perdem precisao por kappa^2 ~ 1.44e18
    A_ne_tiny = A.T @ A + (1e-8 ** 2) * np.eye(2)
    assert np.linalg.det(A_ne_tiny) == 0.0

    # (c) Numero de condicao exato: kappa_2(A_tilde) = sqrt(12^2 + 5^2) / 5 = 13/5 = 2.6
    kappa_aug = float(np.linalg.cond(A_tilde))
    kappa_ne = float(np.linalg.cond(A.T @ A + (mu ** 2) * np.eye(2)))
    assert abs(kappa_aug - 2.6) < 1e-12
    assert abs(kappa_ne - 6.76) < 1e-12
    assert abs(kappa_ne - kappa_aug ** 2) < 1e-12

    # Traps para expected = 2.6 (= 13/5):
    # Trap 1: 6.76 (= 169/25, calculou kappa_2(A^T A + mu^2 I) em vez de kappa_2(A_tilde))
    assert abs(kappa_ne - 6.76) < 1e-12
    # Trap 2: 2.4 (= 12/5, usou sigma1 / mu esquecendo o termo + mu^2 sob a raiz)
    assert abs((12.0 / 5.0) - 2.4) < 1e-12
    # Trap 3: 3.4 (= (12 + 5)/5, tirou a raiz termo a termo sqrt(12^2 + 5^2) -> 12 + 5)
    assert abs(((12.0 + 5.0) / 5.0) - 3.4) < 1e-12

    return kappa_aug


def verify_ex_16() -> float:
    """Ex 16: synthesis — distancia a singularidade, Eckart-Young, matriz nao normal e bloco de Jordan."""
    # (b) Familia A_k = [[1, k], [0, 1]]
    for k in [2.0, 5.0, 10.0, 100.0]:
        Ak = np.array([[1.0, k], [0.0, 1.0]])
        s_k = np.linalg.svd(Ak, compute_uv=False)
        sigma2_formula = 0.5 * (math.sqrt(k ** 2 + 4.0) - k)
        assert abs(s_k[1] - sigma2_formula) < 1e-12
        assert s_k[1] < 1.0 / k
        # Perturbacao simples na entrada (2,1) torna singular com norma 1/k
        Ak_pert = Ak + np.array([[0.0, 0.0], [1.0 / k, 0.0]])
        assert abs(np.linalg.det(Ak_pert)) < 1e-12

    # (c) Aplicacao fechada: A = [[4, 15], [0, 4]]
    A = np.array([[4.0, 15.0], [0.0, 4.0]])
    assert abs(np.linalg.det(A) - 16.0) < 1e-12
    assert np.allclose(np.linalg.eigvals(A), [4.0, 4.0])

    # Valores singulares exatos: sigma1 = 16, sigma2 = 1
    U, s, Vt = svd(A)
    assert np.allclose(s, [16.0, 1.0], atol=1e-12)
    kappa = float(s[0] / s[1])
    assert abs(kappa - 16.0) < 1e-12

    # Perturbacao singular minima Delta A* = -sigma2 * u2 * v2^T = (1/17) [[-4, 1], [16, -4]]
    dA_star = -s[1] * np.outer(U[:, 1], Vt[1, :])
    dA_expected = np.array([[-4.0, 1.0], [16.0, -4.0]]) / 17.0
    assert np.allclose(dA_star, dA_expected, atol=1e-12)
    assert abs(np.linalg.norm(dA_star, 2) - 1.0) < 1e-12
    assert abs(np.linalg.norm(dA_star, "fro") - 1.0) < 1e-12
    assert abs(np.linalg.det(A + dA_star)) < 1e-12
    assert np.linalg.matrix_rank(A + dA_star) == 1

    # Perturbacao ingenua na entrada (2, 1): 16/15 > 1
    dA_naive = np.array([[0.0, 0.0], [16.0 / 15.0, 0.0]])
    assert abs(np.linalg.det(A + dA_naive)) < 1e-12
    assert np.linalg.norm(dA_naive, 2) > np.linalg.norm(dA_star, 2)

    # (d) Potencia A^k = [[4^k, 15*k*4^(k-1)], [0, 4^k]]
    for k in [1, 2, 3, 5]:
        Ak_pow = np.linalg.matrix_power(A, k)
        Ak_formula = np.array([[4.0 ** k, 15.0 * k * (4.0 ** (k - 1))], [0.0, 4.0 ** k]])
        assert np.allclose(Ak_pow, Ak_formula, atol=1e-9)
        assert np.linalg.norm(Ak_pow, 2) > 4.0 ** k

    rel_dist = float(1.0 / kappa)
    assert abs(rel_dist - 0.0625) < 1e-12

    # Traps para expected = 0.0625 (= 1/16):
    # Trap 1: 1.0 (informou a distancia absoluta sigma_2 = 1 em vez da relativa sigma_2 / sigma_1)
    assert abs(float(s[1]) - 1.0) < 1e-12
    # Trap 2: 16.0 (informou kappa_2(A) = 16 em vez de 1 / kappa_2(A))
    assert abs(kappa - 16.0) < 1e-12
    # Trap 3: 0.25 (= 1/4, usou |lambda_min| / sigma_1 = 4/16 ou 1/|lambda_min| = 1/4)
    assert abs((4.0 / 16.0) - 0.25) < 1e-12
    # Trap 4: 0.066667 (= 1/15, usou (16/15)/16 = 1/15 da perturbacao ingenua na entrada (2,1))
    assert abs((1.0 / 15.0) - 0.0666666667) < 1e-6

    return rel_dist


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de exame-integrador.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    ex01_ratio = verify_ex_01()
    ex02_dist = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    ex05_x6_1 = verify_ex_05()
    verify_ex_06()
    ex07_mu = verify_ex_07()
    verify_ex_08()
    ex09_lim = verify_ex_09()
    verify_ex_10()
    verify_ex_11()
    ex12_alpha = verify_ex_12()
    verify_ex_13()
    verify_ex_14()
    ex15_kappa = verify_ex_15()
    ex16_reldist = verify_ex_16()

    validate_env_numeric_checks({
        "exame-integrador-ex-01": ex01_ratio,
        "exame-integrador-ex-02": ex02_dist,
        "exame-integrador-ex-05": ex05_x6_1,
        "exame-integrador-ex-07": ex07_mu,
        "exame-integrador-ex-09": ex09_lim,
        "exame-integrador-ex-12": ex12_alpha,
        "exame-integrador-ex-15": ex15_kappa,
        "exame-integrador-ex-16": ex16_reldist,
    })
    print("exame_integrador_verify.py: todas as 16 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
