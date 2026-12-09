from __future__ import annotations

import json
import math
import os
import numpy as np


def build_sensor_field_8x8() -> np.ndarray:
    """Constroi a matriz 8x8 sintetica da malha de sensores do grafico cap17-chart-eckart-young."""
    i = np.arange(8, dtype=float)
    j = np.arange(8, dtype=float)
    I, J = np.meshgrid(i, j, indexing="ij")
    A = (
        5.0 * np.exp(-((I - 3.5) ** 2 + (J - 3.5) ** 2) / 14.0)
        + 4.8 * np.cos(np.pi * I / 7.0) * np.sin(np.pi * J / 7.0)
        + 3.0 * np.cos(2.0 * np.pi * I / 7.0) * np.cos(2.0 * np.pi * J / 7.0)
        + 1.3 * np.sin(3.0 * np.pi * (I + 0.6 * J) / 7.0)
        + 0.75 * np.cos(3.0 * np.pi * (I - 0.5 * J) / 7.0)
        + 0.55 * np.eye(8)
    )
    return A


def pseudoinversa_svd(A: np.ndarray, rtol: float = 1e-12) -> np.ndarray:
    """Calcula a pseudoinversa de Moore-Penrose via SVD reduzida."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    cutoff = rtol * s[0] if s.size > 0 else 0.0
    s_inv = np.zeros_like(s)
    mask = s > cutoff
    s_inv[mask] = 1.0 / s[mask]
    return (Vt.T * s_inv) @ U.T


def check_penrose_axioms(A: np.ndarray, X: np.ndarray, tol: float = 1e-12) -> None:
    """Confere as quatro equacoes axiomaticas de Moore-Penrose."""
    assert np.linalg.norm(A @ X @ A - A, ord="fro") <= tol
    assert np.linalg.norm(X @ A @ X - X, ord="fro") <= tol
    assert np.linalg.norm((A @ X).T - A @ X, ord="fro") <= tol
    assert np.linalg.norm((X @ A).T - X @ A, ord="fro") <= tol


def verify_section_1_penrose_and_pitfall() -> None:
    """Valida casos particulares de A+, equacoes de Moore-Penrose e contraexemplo de (AB)+."""
    # Caso escalar e diagonal singular
    D = np.diag([4.0, 0.0])
    D_plus = pseudoinversa_svd(D)
    assert np.allclose(D_plus, np.diag([0.25, 0.0]))
    check_penrose_axioms(D, D_plus)

    # Caso posto coluna completo: A+ = (A^T A)^{-1} A^T
    A_tall = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
    A_tall_plus = pseudoinversa_svd(A_tall)
    assert np.allclose(A_tall_plus, np.linalg.inv(A_tall.T @ A_tall) @ A_tall.T)
    assert np.allclose(A_tall_plus @ A_tall, np.eye(2))
    check_penrose_axioms(A_tall, A_tall_plus)

    # Caso posto linha completo: A+ = A^T (A A^T)^{-1}
    A_wide = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]])
    A_wide_plus = pseudoinversa_svd(A_wide)
    assert np.allclose(A_wide_plus, A_wide.T @ np.linalg.inv(A_wide @ A_wide.T))
    assert np.allclose(A_wide @ A_wide_plus, np.eye(2))
    check_penrose_axioms(A_wide, A_wide_plus)

    # Pitfall: (AB)+ != B+ A+
    A_p = np.array([[1.0, 1.0]])
    B_p = np.array([[1.0], [0.0]])
    AB = A_p @ B_p
    assert np.allclose(AB, np.array([[1.0]]))
    AB_plus = np.linalg.pinv(AB)
    B_plus_A_plus = np.linalg.pinv(B_p) @ np.linalg.pinv(A_p)
    assert np.allclose(AB_plus, np.array([[1.0]]))
    assert np.allclose(B_plus_A_plus, np.array([[0.5]]))
    assert not np.allclose(AB_plus, B_plus_A_plus)


def verify_section_2_min_norm_sanity() -> None:
    """Valida o teste de sanidade da Secao 2: A = [1, 1], b = [2]."""
    A = np.array([[1.0, 1.0]])
    b = np.array([2.0])
    A_plus = pseudoinversa_svd(A)
    assert np.allclose(A_plus, np.array([[0.5], [0.5]]))
    x_plus = A_plus @ b
    assert np.allclose(x_plus, np.array([1.0, 1.0]))
    assert np.isclose(np.linalg.norm(x_plus) ** 2, 2.0)
    # Qualquer outra solucao x(t) = [1+t, 1-t]^T tem norma^2 = 2 + 2t^2 > 2 para t != 0
    for t in [-2.0, -0.5, 0.5, 3.0]:
        x_t = x_plus + t * np.array([1.0, -1.0])
        assert np.allclose(A @ x_t, b)
        assert np.isclose(np.linalg.norm(x_t) ** 2, 2.0 + 2.0 * t * t)
        assert np.linalg.norm(x_t) > np.linalg.norm(x_plus)


def verify_checkpoint_1() -> float:
    """Valida Checkpoint 1: A = [1, 2, 2], b = [9], x+ = [1, 2, 2]^T, ||x+||_2 = 3."""
    A = np.array([[1.0, 2.0, 2.0]])
    b = np.array([9.0])
    A_plus = pseudoinversa_svd(A)
    assert np.allclose(A_plus, np.array([[1.0], [2.0], [2.0]]) / 9.0)
    x_plus = A_plus @ b
    assert np.allclose(x_plus, np.array([1.0, 2.0, 2.0]))
    norm_x_plus = float(np.linalg.norm(x_plus))
    assert np.isclose(norm_x_plus, 3.0)

    # Traps: 9 (||x+||^2 ou b), 4.5 (solucao particular [0, 0, 9/2]^T), 5 (norma l1)
    assert np.isclose(norm_x_plus ** 2, 9.0)
    x_part = np.array([0.0, 0.0, 4.5])
    assert np.allclose(A @ x_part, b)
    assert np.isclose(np.linalg.norm(x_part), 4.5)
    assert np.isclose(np.linalg.norm(x_plus, ord=1), 5.0)
    return norm_x_plus


def verify_section_3_norms_invariance() -> None:
    """Valida invariancia ortogonal das normas espectral e de Frobenius e desigualdades."""
    rng = np.random.default_rng(173)
    A = rng.normal(size=(5, 4))
    Q1, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    Q2, _ = np.linalg.qr(rng.normal(size=(4, 4)))

    s = np.linalg.svd(A, compute_uv=False)
    n2 = float(np.linalg.norm(A, ord=2))
    nf = float(np.linalg.norm(A, ord="fro"))
    assert np.isclose(n2, s[0])
    assert np.isclose(nf, math.sqrt(float(np.sum(s ** 2))))
    assert np.isclose(nf ** 2, float(np.trace(A.T @ A)))

    B = Q1 @ A @ Q2
    assert np.isclose(np.linalg.norm(B, ord=2), n2)
    assert np.isclose(np.linalg.norm(B, ord="fro"), nf)

    r = np.linalg.matrix_rank(A)
    assert n2 <= nf + 1e-12
    assert nf <= math.sqrt(r) * n2 + 1e-12


def verify_chart_eckart_young() -> None:
    """Valida 100% dos pontos do grafico cap17-chart-eckart-young."""
    A = build_sensor_field_8x8()
    s = np.linalg.svd(A, compute_uv=False)
    s_norm = s / s[0]
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)

    expected_s_norm = [1.0, 0.5283, 0.2546, 0.0477, 0.0182, 0.0182, 0.0178, 0.0005]
    expected_energy = [0.7423, 0.9495, 0.9976, 0.9993, 0.9995, 0.9998, 1.0, 1.0]

    for k in range(8):
        assert abs(round(float(s_norm[k]), 4) - expected_s_norm[k]) <= 1e-9, (
            f"k={k+1}: s_norm={s_norm[k]:.6f} vs {expected_s_norm[k]}"
        )
        assert abs(round(float(energy[k]), 4) - expected_energy[k]) <= 1e-9, (
            f"k={k+1}: energy={energy[k]:.6f} vs {expected_energy[k]}"
        )

    # Verifica erro relativo de Frobenius em k = 3
    U, s_full, Vt = np.linalg.svd(A, full_matrices=False)
    A3 = (U[:, :3] * s_full[:3]) @ Vt[:3, :]
    rel_err_frob_k3 = float(np.linalg.norm(A - A3, ord="fro") / np.linalg.norm(A, ord="fro"))
    assert np.isclose(rel_err_frob_k3, math.sqrt(1.0 - float(energy[2])), atol=1e-12)
    assert abs(rel_err_frob_k3 - 0.0493) < 0.001
    assert np.isclose(np.linalg.norm(A - A3, ord=2), s_full[3], atol=1e-12)
    assert np.isclose(s_full[0], 30.273005, atol=1e-4)
    assert np.isclose(s_full[3], 1.445096, atol=1e-4)


def verify_worked_example_1() -> None:
    """Valida o Exemplo 17.1: matriz 3x3 inteira de posto 2, A+, x+ e truncamento A1."""
    u1 = np.array([2.0, 2.0, 1.0]) / 3.0
    u2 = np.array([2.0, -1.0, -2.0]) / 3.0
    u3 = np.array([1.0, -2.0, 2.0]) / 3.0
    v1 = np.array([1.0, 2.0, 2.0]) / 3.0
    v2 = np.array([2.0, 1.0, -2.0]) / 3.0
    v3 = np.array([-2.0, 2.0, -1.0]) / 3.0

    U = np.column_stack([u1, u2, u3])
    V = np.column_stack([v1, v2, v3])
    assert np.allclose(U.T @ U, np.eye(3))
    assert np.allclose(V.T @ V, np.eye(3))

    sigma1, sigma2 = 18.0, 9.0
    A1_expected = np.array([
        [4.0, 8.0, 8.0],
        [4.0, 8.0, 8.0],
        [2.0, 4.0, 4.0],
    ])
    A2_term = np.array([
        [4.0, 2.0, -4.0],
        [-2.0, -1.0, 2.0],
        [-4.0, -2.0, 4.0],
    ])
    assert np.allclose(sigma1 * np.outer(u1, v1), A1_expected)
    assert np.allclose(sigma2 * np.outer(u2, v2), A2_term)

    A = A1_expected + A2_term
    A_expected = np.array([
        [8.0, 10.0, 4.0],
        [2.0, 7.0, 10.0],
        [-2.0, 2.0, 8.0],
    ])
    assert np.allclose(A, A_expected)
    assert np.linalg.matrix_rank(A) == 2
    assert np.allclose(A @ v3, np.zeros(3))
    assert np.allclose(A.T @ u3, np.zeros(3))

    # Pseudoinversa A+ = (1/18) v1 u1^T + (1/9) v2 u2^T
    A_plus_formula = (1.0 / 18.0) * np.outer(v1, u1) + (1.0 / 9.0) * np.outer(v2, u2)
    A_plus_expected = np.array([
        [10.0, -2.0, -7.0],
        [8.0, 2.0, -2.0],
        [-4.0, 8.0, 10.0],
    ]) / 162.0
    assert np.allclose(A_plus_formula, A_plus_expected)
    assert np.allclose(A_plus_formula, np.linalg.pinv(A))
    check_penrose_axioms(A, A_plus_formula)

    # Solucao de minimos quadrados de norma minima para b = [20, 5, 4]^T
    b = np.array([20.0, 5.0, 4.0])
    assert np.isclose(float(u1 @ b), 18.0)
    assert np.isclose(float(u2 @ b), 9.0)
    assert np.isclose(float(u3 @ b), 6.0)

    x_plus = A_plus_formula @ b
    assert np.allclose(x_plus, np.array([1.0, 1.0, 0.0]))
    assert np.isclose(float(x_plus @ x_plus), 2.0)

    p = A @ x_plus
    e = b - p
    assert np.allclose(p, np.array([18.0, 9.0, 0.0]))
    assert np.allclose(e, np.array([2.0, -4.0, 4.0]))
    assert np.isclose(np.linalg.norm(e), 6.0)
    assert np.allclose(A.T @ e, np.zeros(3))

    # Concorrente x(t) = x+ + t*[-2, 2, -1]^T com t = 1: [-1, 3, -1]^T
    x_alt = x_plus + np.array([-2.0, 2.0, -1.0])
    assert np.allclose(A @ x_alt, p)
    assert np.isclose(float(x_alt @ x_alt), 11.0)
    assert np.linalg.norm(x_alt) > np.linalg.norm(x_plus)

    # Passo faded: aproximacao otima de posto 1 (A1)
    assert np.isclose(np.linalg.norm(A - A1_expected, ord=2), 9.0)
    assert np.isclose(np.linalg.norm(A - A1_expected, ord="fro"), 9.0)
    frob_sq = float(np.linalg.norm(A, ord="fro") ** 2)
    assert np.isclose(frob_sq, 405.0)
    assert np.isclose(sigma1 ** 2 / frob_sq, 0.8)


def verify_codewalk() -> None:
    """Valida a logica do bloco codewalk executavel do cap17."""
    A = np.array([
        [8.0, 10.0, 4.0],
        [2.0, 7.0, 10.0],
        [-2.0, 2.0, 8.0],
    ])
    b = np.array([20.0, 5.0, 4.0])

    A_plus = pseudoinversa_svd(A)
    A_pinv = np.linalg.pinv(A)
    assert np.linalg.norm(A_plus - A_pinv, ord="fro") < 1e-13
    check_penrose_axioms(A, A_plus)

    x_plus = A_plus @ b
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    v3 = Vt[2]
    x_alt = x_plus + 3.0 * v3
    res_plus = np.linalg.norm(A @ x_plus - b)
    res_alt = np.linalg.norm(A @ x_alt - b)
    assert np.isclose(res_plus, res_alt)
    assert np.linalg.norm(x_plus) < np.linalg.norm(x_alt)

    A1 = s[0] * np.outer(U[:, 0], Vt[0])
    assert np.isclose(np.linalg.norm(A - A1, ord=2), s[1])
    assert np.isclose(np.linalg.norm(A - A1, ord="fro"), math.sqrt(float(np.sum(s[1:] ** 2))))


def verify_checkpoint_2() -> float:
    """Valida Checkpoint 2: sigma = (10, 7, 4, 3), k = 2, ||A - A_2||_F = 5."""
    s = np.array([10.0, 7.0, 4.0, 3.0])
    err_frob = math.sqrt(float(np.sum(s[2:] ** 2)))
    err_spec = float(s[2])
    assert np.isclose(err_frob, 5.0)
    assert np.isclose(err_spec, 4.0)
    # Traps: 4 (norma espectral), 7 (sigma3 + sigma4), 25 (erro ao quadrado)
    assert np.isclose(s[2] + s[3], 7.0)
    assert np.isclose(err_frob ** 2, 25.0)
    return err_frob


def verify_ex_01() -> float:
    """Valida Exercicio 1: posto 1 A = u v^T com u=[3,4]^T, v=[1,1,1,1]^T, ||A+||_2 = 0.1."""
    u = np.array([3.0, 4.0])
    v = np.array([1.0, 1.0, 1.0, 1.0])
    A = np.outer(u, v)
    A_plus_formula = np.outer(v, u) / (float(u @ u) * float(v @ v))
    assert np.allclose(A_plus_formula, np.linalg.pinv(A))
    check_penrose_axioms(A, A_plus_formula)

    s = np.linalg.svd(A, compute_uv=False)
    assert np.isclose(s[0], 10.0)
    assert np.isclose(s[1], 0.0, atol=1e-12)
    norm_pinv = float(np.linalg.norm(A_plus_formula, ord=2))
    assert np.isclose(norm_pinv, 0.1)

    # Traps: 10 (||A||_2), 0.01 (1/sigma_1^2), 0.2 (esqueceu ||v||_2 = 2)
    assert np.isclose(s[0], 10.0)
    assert np.isclose(1.0 / (s[0] ** 2), 0.01)
    assert np.isclose(1.0 / np.linalg.norm(u), 0.2)
    return norm_pinv


def verify_ex_02() -> float:
    """Valida Exercicio 2: A = [[1,0,1],[0,1,0],[1,0,1]], b = [6,3,2]^T, ||x+||_2^2 = 17."""
    A = np.array([
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
    ])
    b = np.array([6.0, 3.0, 2.0])
    A_plus_expected = np.array([
        [0.25, 0.0, 0.25],
        [0.0, 1.0, 0.0],
        [0.25, 0.0, 0.25],
    ])
    A_plus = pseudoinversa_svd(A)
    assert np.allclose(A_plus, A_plus_expected)
    check_penrose_axioms(A, A_plus)

    x_plus = A_plus @ b
    assert np.allclose(x_plus, np.array([2.0, 3.0, 2.0]))
    norm_sq = float(x_plus @ x_plus)
    assert np.isclose(norm_sq, 17.0)

    e = b - A @ x_plus
    assert np.allclose(e, np.array([2.0, 0.0, -2.0]))
    assert np.isclose(float(e @ e), 8.0)
    assert np.allclose(A.T @ e, np.zeros(3))

    # Solucao particular com x3 = 0: [4, 3, 0]^T tem mesmo residuo mas norma^2 = 25
    x_esp = np.array([4.0, 3.0, 0.0])
    assert np.allclose(A @ x_esp, A @ x_plus)
    assert np.isclose(float(x_esp @ x_esp), 25.0)
    return norm_sq


def verify_ex_03() -> float:
    """Valida Exercicio 3: M in R^{100x80} com sigma = (12, 9, 4, 3), k=2 armazena 362 escalares."""
    m, n = 100, 80
    s = np.array([12.0, 9.0, 4.0, 3.0])
    frob_sq = float(np.sum(s ** 2))
    assert np.isclose(frob_sq, 250.0)
    assert np.isclose(s[0], 12.0)

    # k = 2
    err_spec_2 = float(s[2])
    err_frob_2 = math.sqrt(float(np.sum(s[2:] ** 2)))
    assert np.isclose(err_spec_2, 4.0)
    assert np.isclose(err_frob_2, 5.0)
    energy_k2 = float(np.sum(s[:2] ** 2)) / frob_sq
    assert np.isclose(energy_k2, 0.9)

    storage_full = m * n
    storage_k2 = 2 * (m + n + 1)
    assert storage_full == 8000
    assert storage_k2 == 362
    assert np.isclose(1.0 - storage_k2 / storage_full, 0.95475)

    # Item (c): erro relativo < 20%
    rel_k2 = err_frob_2 / math.sqrt(frob_sq)
    rel_k3 = float(s[3]) / math.sqrt(frob_sq)
    assert rel_k2 > 0.20  # 0.316228
    assert rel_k3 < 0.20  # 0.189737
    assert np.isclose(rel_k2, math.sqrt(0.1))
    assert np.isclose(rel_k3, math.sqrt(0.036))

    # Item (d): 2 Q M dobra erros absolutos mas preserva relativos
    s_scaled = 2.0 * s
    assert np.isclose(float(s_scaled[2]), 8.0)
    assert np.isclose(math.sqrt(float(np.sum(s_scaled[2:] ** 2))), 10.0)
    assert np.isclose(float(s_scaled[3]) / math.sqrt(float(np.sum(s_scaled ** 2))), rel_k3)
    return float(storage_k2)


def verify_ex_04() -> None:
    """Valida Exercicio 4 (claim_eval): (A+)+=A, (A^T)+=(A+)^T, contraexemplo (AB)+, normas de simetrica."""
    rng = np.random.default_rng(174)
    A = rng.normal(size=(4, 3))
    A_plus = np.linalg.pinv(A)
    assert np.allclose(np.linalg.pinv(A_plus), A)
    assert np.allclose(np.linalg.pinv(A.T), A_plus.T)

    # (ii) Contraexemplo 2x2 para (AB)+ = B+ A+
    A2 = np.array([[1.0, 1.0], [0.0, 0.0]])
    B2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    AB = A2 @ B2
    assert np.allclose(np.linalg.pinv(AB), np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.pinv(B2) @ np.linalg.pinv(A2), np.array([[0.5, 0.0], [0.0, 0.0]]))
    assert not np.allclose(np.linalg.pinv(AB), np.linalg.pinv(B2) @ np.linalg.pinv(A2))

    # (iii) Simetrica: ||S||_2 = max |lambda_i| e ||S||_F = sqrt(sum lambda_i^2)
    M = rng.normal(size=(4, 4))
    S = 0.5 * (M + M.T)
    evals = np.linalg.eigvalsh(S)
    assert np.isclose(np.linalg.norm(S, ord=2), float(np.max(np.abs(evals))))
    assert np.isclose(np.linalg.norm(S, ord="fro"), math.sqrt(float(np.sum(evals ** 2))))

    # Pitfall: nao simetrica nilpotente tem autovalores zero mas normas = 1
    N_nil = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert np.allclose(np.linalg.eigvals(N_nil), [0.0, 0.0])
    assert np.isclose(np.linalg.norm(N_nil, ord=2), 1.0)
    assert np.isclose(np.linalg.norm(N_nil, ord="fro"), 1.0)


def verify_ex_05() -> float:
    """Valida Exercicio 5: projetores fundamentais, ||A+||_2 = 1/sigma_r e amplificacao 10000."""
    # (a) e (b) em matriz retangular generica de posto 2
    A_gen = np.array([[2.0, 4.0, 0.0], [1.0, 2.0, 3.0], [0.0, 0.0, 6.0], [2.0, 4.0, 3.0]])
    U, s, Vt = np.linalg.svd(A_gen, full_matrices=False)
    r = int(np.sum(s > 1e-12))
    assert r == 2
    A_gen_plus = pseudoinversa_svd(A_gen)
    Ur = U[:, :r]
    Vr = Vt[:r, :].T

    # Projetores ortogonais nos 4 subespacos
    P_CA = A_gen @ A_gen_plus
    P_CAt = A_gen_plus @ A_gen
    assert np.allclose(P_CA, Ur @ Ur.T)
    assert np.allclose(P_CAt, Vr @ Vr.T)
    assert np.allclose(P_CA @ P_CA, P_CA) and np.allclose(P_CA.T, P_CA)
    assert np.allclose(P_CAt @ P_CAt, P_CAt) and np.allclose(P_CAt.T, P_CAt)

    # Valores singulares de A+ e norma ||A+||_2 = 1/sigma_r
    s_plus = np.linalg.svd(A_gen_plus, compute_uv=False)
    assert np.allclose(s_plus[:r], np.sort(1.0 / s[:r])[::-1])
    assert np.isclose(np.linalg.norm(A_gen_plus, ord=2), 1.0 / s[r - 1])

    # (c) Amplificacao de ruido em A = diag(10, 1e-3)
    A = np.diag([10.0, 1e-3])
    A_plus = np.linalg.pinv(A)
    b = np.array([10.0, 0.0])
    db = np.array([0.0, 1e-3])
    x = A_plus @ b
    dx = A_plus @ db
    assert np.allclose(x, np.array([1.0, 0.0]))
    assert np.allclose(dx, np.array([0.0, 1.0]))
    rel_b = float(np.linalg.norm(db) / np.linalg.norm(b))
    rel_x = float(np.linalg.norm(dx) / np.linalg.norm(x))
    amp = rel_x / rel_b
    assert np.isclose(rel_b, 1e-4)
    assert np.isclose(rel_x, 1.0)
    assert np.isclose(amp, 10000.0)
    assert np.isclose(amp, float(np.linalg.norm(A, ord=2) * np.linalg.norm(A_plus, ord=2)))
    return amp


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap17.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_penrose_and_pitfall()
    verify_section_2_min_norm_sanity()
    chk1_val = verify_checkpoint_1()
    verify_section_3_norms_invariance()
    verify_chart_eckart_young()
    verify_worked_example_1()
    verify_codewalk()
    chk2_val = verify_checkpoint_2()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap17-chk-penrose-norma": chk1_val,
        "cap17-chk-eckart-energia": chk2_val,
        "cap17-ex-01": ex01_val,
        "cap17-ex-02": ex02_val,
        "cap17-ex-03": ex03_val,
        "cap17-ex-05": ex05_val,
    })
    print("cap17_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
