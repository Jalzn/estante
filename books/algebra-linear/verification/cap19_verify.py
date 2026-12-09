from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.linalg import hilbert, lu_factor, lu_solve, solve_triangular


# Valores arredondados (4 algarismos significativos) exibidos em cap19-chart-hilbert-cond
CHART_HILBERT_N = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
CHART_KAPPA2 = [
    1.928e1, 5.241e2, 1.551e4, 4.766e5, 1.495e7, 4.754e8,
    1.526e10, 4.932e11, 1.603e13, 5.218e14, 1.660e16,
]
CHART_ERR_LU = [
    5.661e-16, 8.023e-15, 9.745e-14, 1.543e-11, 2.677e-10, 9.858e-10,
    1.576e-7, 7.582e-6, 3.147e-4, 1.025e-4, 1.606e-1,
]
CHART_ERR_QR = [
    6.474e-16, 2.244e-14, 6.655e-13, 2.676e-11, 1.452e-10, 8.119e-9,
    2.550e-7, 1.078e-5, 1.031e-4, 7.707e-3, 8.991e-2,
]
CHART_ERR_NE = [
    5.477e-15, 3.696e-13, 1.344e-8, 6.528e-6, 3.724e-3, 1.464e0,
    3.815e1, 4.595e0, 4.760e0, 9.776e0, 4.583e1,
]


def verify_section_1_induced_norms() -> None:
    """Valida normas induzidas 1, 2 e infinito, consistencia, submultiplicatividade e Frobenius."""
    rng = np.random.default_rng(1901)
    A = rng.normal(size=(4, 3))
    B = rng.normal(size=(3, 5))

    # Formulas fechadas para ||A||_1, ||A||_inf e ||A||_2 = sigma_1(A)
    norm_1_formula = float(np.max(np.sum(np.abs(A), axis=0)))
    norm_inf_formula = float(np.max(np.sum(np.abs(A), axis=1)))
    svals = np.linalg.svd(A, compute_uv=False)
    norm_2_formula = float(svals[0])

    assert np.isclose(norm_1_formula, float(np.linalg.norm(A, 1)))
    assert np.isclose(norm_inf_formula, float(np.linalg.norm(A, np.inf)))
    assert np.isclose(norm_2_formula, float(np.linalg.norm(A, 2)))

    # Identidade tem norma induzida 1; Frobenius vale sqrt(n) != 1 para n >= 2
    I4 = np.eye(4)
    for ord_p in (1, 2, np.inf):
        assert np.isclose(float(np.linalg.norm(I4, ord_p)), 1.0)
    assert np.isclose(float(np.linalg.norm(I4, "fro")), 2.0)

    # Consistencia ||Ax||_p <= ||A||_p ||x||_p e submultiplicatividade ||AB||_p <= ||A||_p ||B||_p
    for ord_p in (1, 2, np.inf):
        norm_A = float(np.linalg.norm(A, ord_p))
        norm_B = float(np.linalg.norm(B, ord_p))
        norm_AB = float(np.linalg.norm(A @ B, ord_p))
        assert norm_AB <= norm_A * norm_B + 1e-12
        for _ in range(50):
            x = rng.normal(size=3)
            lhs = float(np.linalg.norm(A @ x, ord_p))
            rhs = norm_A * float(np.linalg.norm(x, ord_p))
            assert lhs <= rhs + 1e-12

    # Atingimento exato de ||A||_2 na direcao de v_1
    _, S, Vt = np.linalg.svd(A, full_matrices=False)
    v1 = Vt[0]
    assert np.isclose(float(np.linalg.norm(A @ v1, 2)), float(S[0]))


def verify_section_2_condition_and_perturbation() -> None:
    """Valida propriedades de kappa_p, distancia a singularidade e Teorema de Perturbacao."""
    # Contraexemplo cap08: 10^-3 I_10 tem det = 10^-30, mas kappa_2 = 1
    A_scale = 1e-3 * np.eye(10)
    assert np.isclose(float(np.linalg.det(A_scale)), 1e-30, rtol=1e-12)
    assert np.isclose(float(np.linalg.cond(A_scale, 2)), 1.0)

    # Invariancia por escala e por matrizes ortogonais
    rng = np.random.default_rng(1902)
    M = rng.normal(size=(4, 4))
    Q1, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    Q2, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    k2_M = float(np.linalg.cond(M, 2))
    assert k2_M >= 1.0
    assert np.isclose(float(np.linalg.cond(Q1, 2)), 1.0)
    assert np.isclose(float(np.linalg.cond(-7.5 * M, 2)), k2_M)
    assert np.isclose(float(np.linalg.cond(Q1 @ M @ Q2, 2)), k2_M)

    # Distancia relativa a singularidade = 1 / kappa_2(M) atingida por -sigma_n u_n v_n^T
    U, S, Vt = np.linalg.svd(M)
    dM = -S[-1] * np.outer(U[:, -1], Vt[-1, :])
    assert np.linalg.matrix_rank(M + dM, tol=1e-12) == 3
    rel_dist = float(np.linalg.norm(dM, 2) / np.linalg.norm(M, 2))
    assert np.isclose(rel_dist, 1.0 / k2_M)

    # Igualdade exata (sharpness) na cota de perturbacao em b: b = sigma_1 u_1, db = delta u_n
    b_sharp = S[0] * U[:, 0]
    x_sharp = np.linalg.solve(M, b_sharp)
    assert np.allclose(x_sharp, Vt[0, :])
    delta = 1e-4
    db_sharp = delta * U[:, -1]
    dx_sharp = np.linalg.solve(M, db_sharp)
    lhs = float(np.linalg.norm(dx_sharp, 2) / np.linalg.norm(x_sharp, 2))
    rhs = k2_M * float(np.linalg.norm(db_sharp, 2) / np.linalg.norm(b_sharp, 2))
    assert np.isclose(lhs, rhs)

    # Cota de perturbacao na matriz A (19.5)
    dA = 1e-4 * rng.normal(size=(4, 4))
    rel_A = float(np.linalg.norm(dA, 2) / np.linalg.norm(M, 2))
    assert k2_M * rel_A < 1.0
    x_pert = np.linalg.solve(M + dA, b_sharp)
    dx_A = x_pert - x_sharp
    lhs_pert = float(np.linalg.norm(dx_A, 2) / np.linalg.norm(x_pert, 2))
    assert lhs_pert <= k2_M * rel_A + 1e-12
    lhs_orig = float(np.linalg.norm(dx_A, 2) / np.linalg.norm(x_sharp, 2))
    rhs_orig = (k2_M / (1.0 - k2_M * rel_A)) * rel_A
    assert lhs_orig <= rhs_orig + 1e-12


def verify_worked_example() -> None:
    """Valida Exemplo 19.1: malha de sensores quase singular A = [[1, 1], [1, 1.001]]."""
    A = np.array([[1.0, 1.0], [1.0, 1.001]], dtype=float)
    b = np.array([2.0, 2.001], dtype=float)
    x = np.array([1.0, 1.0], dtype=float)
    assert np.allclose(A @ x, b)

    det_A = float(np.linalg.det(A))
    assert np.isclose(det_A, 1e-3)

    A_inv_exact = np.array([[1001.0, -1000.0], [-1000.0, 1000.0]], dtype=float)
    assert np.allclose(A @ A_inv_exact, np.eye(2))

    # Normas 1 e infinito e kappa_1 = kappa_inf = 4004.001
    norm_1 = float(np.linalg.norm(A, 1))
    norm_inf = float(np.linalg.norm(A, np.inf))
    norm_inv_1 = float(np.linalg.norm(A_inv_exact, 1))
    norm_inv_inf = float(np.linalg.norm(A_inv_exact, np.inf))
    assert np.isclose(norm_1, 2.001)
    assert np.isclose(norm_inf, 2.001)
    assert np.isclose(norm_inv_1, 2001.0)
    assert np.isclose(norm_inv_inf, 2001.0)

    kappa_1 = norm_1 * norm_inv_1
    kappa_inf = norm_inf * norm_inv_inf
    assert np.isclose(kappa_1, 4004.001)
    assert np.isclose(kappa_inf, 4004.001)

    # Valores singulares e kappa_2
    svals = np.linalg.svd(A, compute_uv=False)
    sigma_1, sigma_2 = float(svals[0]), float(svals[1])
    kappa_2 = sigma_1 / sigma_2
    assert np.isclose(sigma_1, 2.000500125, rtol=1e-7)
    assert np.isclose(sigma_2, 0.000499875, rtol=1e-6)
    assert np.isclose(kappa_2, 4002.00075, rtol=1e-6)

    # Perturbacao 1: db = [0, 1e-3]^T -> dx = [-1, 1]^T
    db1 = np.array([0.0, 1e-3], dtype=float)
    dx1 = np.linalg.solve(A, db1)
    assert np.allclose(dx1, np.array([-1.0, 1.0]))
    rel_dx1_inf = float(np.linalg.norm(dx1, np.inf) / np.linalg.norm(x, np.inf))
    rel_db1_inf = float(np.linalg.norm(db1, np.inf) / np.linalg.norm(b, np.inf))
    assert np.isclose(rel_dx1_inf, 1.0)
    assert np.isclose(rel_db1_inf, 1e-3 / 2.001)
    assert np.isclose(rel_dx1_inf / rel_db1_inf, 2001.0)

    rel_dx1_2 = float(np.linalg.norm(dx1, 2) / np.linalg.norm(x, 2))
    rel_db1_2 = float(np.linalg.norm(db1, 2) / np.linalg.norm(b, 2))
    assert np.isclose(rel_dx1_2, 1.0)
    assert np.isclose(rel_db1_2, 3.53465e-4, rtol=1e-4)
    assert np.isclose(rel_dx1_2 / rel_db1_2, 2829.134, rtol=1e-4)

    # Perturbacao 2 (pior caso em l_inf): db = [-1e-3, 1e-3]^T -> atinge exatamente kappa_inf!
    db2 = np.array([-1e-3, 1e-3], dtype=float)
    dx2 = np.linalg.solve(A, db2)
    assert np.allclose(dx2, np.array([-2.001, 2.0]))
    rel_dx2_inf = float(np.linalg.norm(dx2, np.inf) / np.linalg.norm(x, np.inf))
    rel_db2_inf = float(np.linalg.norm(db2, np.inf) / np.linalg.norm(b, np.inf))
    assert np.isclose(rel_dx2_inf, 2.001)
    assert np.isclose(rel_dx2_inf / rel_db2_inf, kappa_inf)


def verify_checkpoint_1() -> float:
    """Valida Checkpoint 1: kappa_2(10^-4 Q diag(6, 3, 2)) = 3."""
    rng = np.random.default_rng(1903)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    B = 1e-4 * Q @ np.diag([6.0, 3.0, 2.0])
    det_abs = abs(float(np.linalg.det(B)))
    assert np.isclose(det_abs, 3.6e-11, rtol=1e-10)
    k2 = float(np.linalg.cond(B, 2))
    assert np.isclose(k2, 3.0)
    # Traps: 3.6e-11 (|det|), 3e-4 (multiplicou por 10^-4), 18 (sigma_1 * sigma_2), 2 (sigma_1 / sigma_2)
    assert np.isclose(3.0 * 1e-4, 3e-4)
    assert 6.0 * 3.0 == 18.0
    assert 6.0 / 3.0 == 2.0
    return 3.0


def verify_section_3_ieee754_and_pivoting() -> None:
    """Valida IEEE 754 float64, falha de LU sem pivoteamento em sistema bem condicionado e Checkpoint 2."""
    eps = float(np.finfo(np.float64).eps)
    assert eps == 2.0**-52
    assert np.isclose(eps, 2.220446049250313e-16)
    u = 2.0**-53
    assert np.isclose(u, 1.1102230246251565e-16)

    # Sistema bem condicionado: [[1e-17, 1], [1, 1]] x = [1, 2]^T
    delta = 1e-17
    A = np.array([[delta, 1.0], [1.0, 1.0]], dtype=np.float64)
    b = np.array([1.0, 2.0], dtype=np.float64)
    k2 = float(np.linalg.cond(A, 2))
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    assert np.isclose(k2, phi**2, rtol=1e-12)  # ~ 2.618034

    # Solucao exata em precisao alta: x1 = 1/(1 - delta), x2 = (1 - 2*delta)/(1 - delta)
    x_true = np.array([1.0, 1.0], dtype=np.float64)

    # Eliminacao de Gauss SEM pivoteamento em float64
    m21 = A[1, 0] / A[0, 0]  # 1e17
    u22 = A[1, 1] - m21 * A[0, 1]  # 1 - 1e17 -> -1e17 em float64
    b2_tilde = b[1] - m21 * b[0]   # 2 - 1e17 -> -1e17 em float64
    x2_nopiv = b2_tilde / u22      # 1.0
    x1_nopiv = (b[0] - A[0, 1] * x2_nopiv) / A[0, 0]  # (1 - 1)/1e-17 = 0.0!
    assert x2_nopiv == 1.0
    assert x1_nopiv == 0.0
    err_nopiv = float(np.linalg.norm(np.array([x1_nopiv, x2_nopiv]) - x_true) / np.linalg.norm(x_true))
    assert np.isclose(err_nopiv, 1.0 / math.sqrt(2.0))  # ~ 70.7% na norma 2, 100% em x1

    # PA = LU com pivoteamento parcial recupera x = [1, 1]^T com precisao total
    x_piv = lu_solve(lu_factor(A), b)
    assert np.allclose(x_piv, x_true, atol=1e-15)

    # Checkpoint 2: kappa_2 = 1e10, residuo relativo = 1e-15 -> erro <= 1e-5 (~5 digitos)
    bound_chk2 = 1e10 * 1e-15
    assert np.isclose(bound_chk2, 1e-5)


def run_hilbert_experiment(
    n_values: list[int],
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Executa o experimento das matrizes de Hilbert H_n para PA=LU, QR e Equacoes Normais."""
    kappas: list[float] = []
    errs_lu: list[float] = []
    errs_qr: list[float] = []
    errs_ne: list[float] = []

    for n in n_values:
        H = hilbert(n)
        x_true = np.ones(n, dtype=np.float64)
        b = H @ x_true
        norm_x = float(np.linalg.norm(x_true))

        kappas.append(float(np.linalg.cond(H, 2)))

        # 1. PA = LU (pivoteamento parcial)
        x_lu = lu_solve(lu_factor(H), b)
        errs_lu.append(float(np.linalg.norm(x_lu - x_true) / norm_x))

        # 2. QR (Householder)
        Q, R = np.linalg.qr(H)
        x_qr = solve_triangular(R, Q.T @ b)
        errs_qr.append(float(np.linalg.norm(x_qr - x_true) / norm_x))

        # 3. Equacoes Normais H^T H x = H^T b
        HtH = np.einsum("ki,kj->ij", H, H)
        Htb = np.einsum("ki,k->i", H, b)
        x_ne = np.linalg.solve(HtH, Htb)
        errs_ne.append(float(np.linalg.norm(x_ne - x_true) / norm_x))

    return kappas, errs_lu, errs_qr, errs_ne


def verify_section_4_normal_eq_and_hilbert_chart() -> None:
    """Valida kappa_2(A^T A) = kappa_2(A)^2 e TODOS os pontos de cap19-chart-hilbert-cond."""
    # Prova numerica de kappa_2(A^T A) = kappa_2(A)^2 em matriz retangular m > n
    rng = np.random.default_rng(1904)
    A_rect = rng.normal(size=(8, 4))
    k2_A = float(np.linalg.cond(A_rect, 2))
    k2_AtA = float(np.linalg.cond(A_rect.T @ A_rect, 2))
    assert np.isclose(k2_AtA, k2_A**2, rtol=1e-10)

    # Experimento de Hilbert H_2 .. H_12
    kappas, errs_lu, errs_qr, errs_ne = run_hilbert_experiment(CHART_HILBERT_N)

    # Todos os valores estritamente positivos (exigencia de y_scale: log)
    for arr in (kappas, errs_lu, errs_qr, errs_ne):
        assert len(arr) == len(CHART_HILBERT_N)
        assert all(v > 0.0 and math.isfinite(v) for v in arr)

    # Confronta todos os 11 pontos do grafico com precisao relativa <= 1%
    for i, n in enumerate(CHART_HILBERT_N):
        assert np.isclose(kappas[i], CHART_KAPPA2[i], rtol=5e-3), f"k2 n={n}: {kappas[i]} vs {CHART_KAPPA2[i]}"
        assert np.isclose(errs_lu[i], CHART_ERR_LU[i], rtol=5e-3), f"lu n={n}: {errs_lu[i]} vs {CHART_ERR_LU[i]}"
        assert np.isclose(errs_qr[i], CHART_ERR_QR[i], rtol=5e-3), f"qr n={n}: {errs_qr[i]} vs {CHART_ERR_QR[i]}"
        assert np.isclose(errs_ne[i], CHART_ERR_NE[i], rtol=5e-3), f"ne n={n}: {errs_ne[i]} vs {CHART_ERR_NE[i]}"

    # Marcos citados na prosa e na Fratura Produtiva:
    # n = 7 (indice 5): Eq. Normais ja colapsam (> 100%), enquanto LU e QR preservam >= 8 digitos
    assert kappas[5] > 4e8 and kappas[5]**2 > 1.0 / np.finfo(float).eps
    assert errs_ne[5] > 1.0
    assert errs_lu[5] < 1e-8 and errs_qr[5] < 1e-8
    # n = 12 (indice 10): kappa_2 > 1.6e16 > 1/eps, LU e QR tambem perdem digitos
    assert kappas[10] > 1.6e16
    assert errs_lu[10] > 0.05 and errs_qr[10] > 0.05


def verify_ex_01() -> float:
    """Valida Exercicio 1 (warmup): A = [[5, -3], [-3, 5]], normas 1, 2, inf e kappa_2 = 4."""
    A = np.array([[5.0, -3.0], [-3.0, 5.0]], dtype=float)
    assert np.isclose(float(np.linalg.norm(A, 1)), 8.0)
    assert np.isclose(float(np.linalg.norm(A, np.inf)), 8.0)
    svals = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(svals, np.array([8.0, 2.0]))
    assert np.isclose(float(np.linalg.norm(A, 2)), 8.0)

    A_inv = np.linalg.inv(A)
    assert np.allclose(A_inv, np.array([[5.0, 3.0], [3.0, 5.0]]) / 16.0)
    assert np.isclose(float(np.linalg.norm(A_inv, 1)), 0.5)
    assert np.isclose(float(np.linalg.norm(A_inv, np.inf)), 0.5)

    k1 = float(np.linalg.cond(A, 1))
    k2 = float(np.linalg.cond(A, 2))
    kinf = float(np.linalg.cond(A, np.inf))
    assert np.isclose(k1, 4.0)
    assert np.isclose(k2, 4.0)
    assert np.isclose(kinf, 4.0)

    # Traps: 16 (det), 8 (||A||_2), 0.25 (1/kappa_2), 2 (sigma_2)
    assert np.isclose(float(np.linalg.det(A)), 16.0)
    assert np.isclose(1.0 / k2, 0.25)
    return 4.0


def verify_ex_02() -> float:
    """Valida Exercicio 2 (fading): R = [[10, 10], [0, 0.01]], kappa_1 = 2002, ||dx||_1/||x||_1 = 0.2."""
    R = np.array([[10.0, 10.0], [0.0, 0.01]], dtype=float)
    R_inv = np.array([[0.1, -100.0], [0.0, 100.0]], dtype=float)
    assert np.allclose(R @ R_inv, np.eye(2))

    assert np.isclose(float(np.linalg.norm(R, 1)), 10.01)
    assert np.isclose(float(np.linalg.norm(R_inv, 1)), 200.0)
    k1 = float(np.linalg.cond(R, 1))
    assert np.isclose(k1, 2002.0)

    b = np.array([10.0, 0.0], dtype=float)
    x = np.linalg.solve(R, b)
    assert np.allclose(x, np.array([1.0, 0.0]))

    db = np.array([0.0, 1e-3], dtype=float)
    dx = np.linalg.solve(R, db)
    assert np.allclose(dx, np.array([-0.1, 0.1]))

    rel_dx_1 = float(np.linalg.norm(dx, 1) / np.linalg.norm(x, 1))
    rel_db_1 = float(np.linalg.norm(db, 1) / np.linalg.norm(b, 1))
    upper_bound = k1 * rel_db_1
    assert np.isclose(rel_dx_1, 0.2)
    assert np.isclose(rel_db_1, 1e-4)
    assert np.isclose(upper_bound, 0.2002)
    assert rel_dx_1 <= upper_bound

    # Traps: 0.1 (norma inf), 0.2002 (cota superior), 0.0001 (||db||_1/||b||_1), 2002 (kappa_1)
    assert np.isclose(float(np.linalg.norm(dx, np.inf) / np.linalg.norm(x, np.inf)), 0.1)
    return 0.2


def verify_ex_03() -> None:
    """Valida Exercicio 3 (critique): matriz de Lauchli A(eps) com eps = 1e-9 em float64."""
    for eps_val in (1e-3, 1e-6, 1e-9):
        A = np.array([[1.0, 1.0], [eps_val, 0.0], [0.0, eps_val]], dtype=np.float64)
        svals = np.linalg.svd(A, compute_uv=False)
        s1_exact = math.sqrt(2.0 + eps_val**2)
        s2_exact = eps_val
        assert np.isclose(svals[0], s1_exact, rtol=1e-12)
        assert np.isclose(svals[1], s2_exact, rtol=1e-6)
        assert np.isclose(s1_exact / s2_exact, float(np.linalg.cond(A, 2)), rtol=1e-6)

    # Em eps = 1e-9: 1 + eps^2 == 1.0 em float64, logo A^T A colapsa para posto 1!
    eps9 = 1e-9
    A9 = np.array([[1.0, 1.0], [eps9, 0.0], [0.0, eps9]], dtype=np.float64)
    assert 1.0 + eps9**2 == 1.0
    AtA = A9.T @ A9
    assert np.array_equal(AtA, np.ones((2, 2)))
    assert np.linalg.matrix_rank(AtA) == 1

    # Mas QR resolve o problema de minimos quadrados com precisao (ex.: b = A9 @ [1, -1]^T)
    x_true = np.array([1.0, -1.0], dtype=np.float64)
    b = A9 @ x_true
    Q, R = np.linalg.qr(A9, mode="reduced")
    x_qr = solve_triangular(R, Q.T @ b)
    assert np.allclose(x_qr, x_true, atol=1e-12)

    # Limiar critico: eps_crit = sqrt(u) = 2^-26.5 ~ 1.0537e-8
    u = 2.0**-53
    eps_crit = math.sqrt(u)
    assert np.isclose(eps_crit, 1.0536712127723509e-8, rtol=1e-12)


def verify_ex_04() -> None:
    """Valida Exercicio 4 (proof / claim_eval): (a) verdadeira, (b) falsa, (c) falsa em geral."""
    rng = np.random.default_rng(1905)
    # (a) Submultiplicatividade de kappa_p(AB) <= kappa_p(A) kappa_p(B)
    for _ in range(20):
        A = rng.normal(size=(4, 4))
        B = rng.normal(size=(4, 4))
        for ord_p in (1, 2, np.inf):
            assert float(np.linalg.cond(A @ B, ord_p)) <= (
                float(np.linalg.cond(A, ord_p)) * float(np.linalg.cond(B, ord_p)) + 1e-9
            )

    # (b) Contraexemplo: diag(M, 1/M) tem det = 1, mas kappa_2 = M^2 > n
    M = 100.0
    D = np.diag([M, 1.0 / M])
    assert np.isclose(float(np.linalg.det(D)), 1.0)
    assert np.isclose(float(np.linalg.cond(D, 2)), M**2)
    assert float(np.linalg.cond(D, 2)) > 2.0

    # (c) Contraexemplo nao normal: cisalhamento [[1, 10], [0, 1]]
    S = np.array([[1.0, 10.0], [0.0, 1.0]], dtype=float)
    eigvals = np.linalg.eigvals(S)
    assert np.allclose(eigvals, np.array([1.0, 1.0]))
    eig_ratio = float(np.max(np.abs(eigvals)) / np.min(np.abs(eigvals)))
    assert np.isclose(eig_ratio, 1.0)
    k2_S = float(np.linalg.cond(S, 2))
    # Exato: ||S||_2^2 = 51 + 10*sqrt(26) -> kappa_2(S) = 51 + 10*sqrt(26) ~ 101.990195
    assert np.isclose(k2_S, 51.0 + 10.0 * math.sqrt(26.0), rtol=1e-12)
    assert np.isclose(k2_S, 101.990195, rtol=1e-5)

    # Para matriz normal (simetrica), a igualdade vale
    Sym = np.array([[5.0, -3.0], [-3.0, 5.0]], dtype=float)
    eigs_sym = np.linalg.eigvalsh(Sym)
    assert np.isclose(
        float(np.linalg.cond(Sym, 2)),
        float(np.max(np.abs(eigs_sym)) / np.min(np.abs(eigs_sym))),
    )


def verify_ex_05() -> float:
    """Valida Exercicio 5 (interleaved / sintese): A = [[50,0,0],[0,13,-12],[0,-12,13]]."""
    A = np.array([
        [50.0, 0.0, 0.0],
        [0.0, 13.0, -12.0],
        [0.0, -12.0, 13.0],
    ], dtype=float)

    # Determinante (cap08)
    assert np.isclose(float(np.linalg.det(A)), 1250.0)

    # Teorema Espectral e SVD (cap15, cap16)
    eigvals = np.sort(np.linalg.eigvalsh(A))[::-1]
    svals = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(eigvals, np.array([50.0, 25.0, 1.0]))
    assert np.allclose(svals, np.array([50.0, 25.0, 1.0]))

    # Numero de condição e equacoes normais
    k2 = float(np.linalg.cond(A, 2))
    assert np.isclose(k2, 50.0)
    assert np.isclose(float(np.linalg.cond(A.T @ A, 2)), 2500.0)

    # Distancia relativa minima a singularidade = 1 / 50 = 0.02
    u3 = np.array([0.0, 1.0, 1.0], dtype=float) / math.sqrt(2.0)
    assert np.allclose(A @ u3, 1.0 * u3)
    dA = -1.0 * np.outer(u3, u3)
    expected_dA = -0.5 * np.array([
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ], dtype=float)
    assert np.allclose(dA, expected_dA)

    A_sing = A + dA
    assert np.linalg.matrix_rank(A_sing, tol=1e-12) == 2
    assert np.isclose(float(np.linalg.norm(dA, 2)), 1.0)
    rel_dist = float(np.linalg.norm(dA, 2) / np.linalg.norm(A, 2))
    assert np.isclose(rel_dist, 0.02)

    # Traps: 50 (kappa_2), 1 (distancia absoluta sigma_3), 0.0004 (1/kappa_2^2), 0.0008 (1/det)
    assert np.isclose(1.0 / (k2**2), 0.0004)
    assert np.isclose(1.0 / 1250.0, 0.0008)
    return 0.02


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap19.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_induced_norms()
    verify_section_2_condition_and_perturbation()
    verify_worked_example()
    chk1_k2 = verify_checkpoint_1()
    verify_section_3_ieee754_and_pivoting()
    verify_section_4_normal_eq_and_hilbert_chart()
    ex01_k2 = verify_ex_01()
    ex02_rel = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    ex05_dist = verify_ex_05()

    validate_env_numeric_checks({
        "cap19-chk-det-vs-kappa": chk1_k2,
        "cap19-ex-01": ex01_k2,
        "cap19-ex-02": ex02_rel,
        "cap19-ex-05": ex05_dist,
    })
    print("cap19_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
