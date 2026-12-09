from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.linalg import lu


def cgs_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gram-Schmidt classico (CGS) para matriz m x n de posto coluna completo."""
    m, n = A.shape
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for j in range(n):
        v = A[:, j].astype(float).copy()
        for i in range(j):
            R[i, j] = float(Q[:, i] @ A[:, j])
            v -= R[i, j] * Q[:, i]
        R[j, j] = float(np.linalg.norm(v))
        Q[:, j] = v / R[j, j]
    return Q, R


def mgs_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gram-Schmidt modificado (MGS) atualizando o residuo a cada projecao."""
    m, n = A.shape
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for j in range(n):
        v = A[:, j].astype(float).copy()
        for i in range(j):
            R[i, j] = float(Q[:, i] @ v)
            v -= R[i, j] * Q[:, i]
        R[j, j] = float(np.linalg.norm(v))
        Q[:, j] = v / R[j, j]
    return Q, R


def householder_vector(x: np.ndarray) -> np.ndarray:
    """Constroi vetor de Householder u = x + sinal(x_1) * ||x||_2 * e_1."""
    x = np.asarray(x, dtype=float)
    norm_x = float(np.linalg.norm(x))
    sign = 1.0 if x[0] >= 0.0 else -1.0
    u = x.copy()
    u[0] += sign * norm_x
    return u


def apply_householder(u: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Aplica H = I - 2 u u^T / (u^T u) sem materializar a matriz densa H."""
    denom = float(u @ u)
    if Y.ndim == 1:
        return Y - (2.0 * float(u @ Y) / denom) * u
    return Y - (2.0 / denom) * np.outer(u, u @ Y)


def verify_section_1_gram_schmidt_and_qr() -> None:
    """Valida CGS, preservacao de subespacos parciais e unicidade de A = Q_hat R_hat."""
    # Caso extremo: colunas ja ortonormais -> Q = A, R = I
    Q0 = np.array([
        [1.0, 2.0],
        [2.0, 1.0],
        [2.0, -2.0],
    ]) / 3.0
    Q_id, R_id = cgs_qr(Q0)
    assert np.allclose(Q_id, Q0)
    assert np.allclose(R_id, np.eye(2))

    # Matriz geral 5 x 3 de posto coluna completo: preservacao de span e unicidade
    rng = np.random.default_rng(14)
    A = rng.normal(size=(5, 3))
    Q, R = mgs_qr(A)
    assert np.allclose(Q @ R, A)
    assert np.allclose(Q.T @ Q, np.eye(3))
    assert np.allclose(np.tril(R, -1), 0.0)
    assert np.all(np.diag(R) > 0.0)

    # Preservacao de subespacos parciais span{a_1,...,a_k} = span{q_1,...,q_k}
    for k in range(1, 4):
        Ak = A[:, :k]
        Qk = Q[:, :k]
        Pk_from_A = Ak @ np.linalg.inv(Ak.T @ Ak) @ Ak.T
        Pk_from_Q = Qk @ Qk.T
        assert np.allclose(Pk_from_A, Pk_from_Q)

    # Unicidade contra np.linalg.qr apos ajustar sinais da diagonal de R para > 0
    Qh, Rh = np.linalg.qr(A, mode="reduced")
    signs = np.where(np.diag(Rh) >= 0.0, 1.0, -1.0)
    Qh_pos = Qh * signs[None, :]
    Rh_pos = signs[:, None] * Rh
    assert np.allclose(Qh_pos, Q)
    assert np.allclose(Rh_pos, R)


def verify_checkpoint_1() -> float:
    """Valida Checkpoint 1: numero de fatoracoes QR reduzidas sem r_jj > 0 para A 5x3."""
    m, n = 5, 3
    count = 2**n
    assert count == 8
    # Verifica com matriz 5 x 3 real que todos os 8 padroes de sinal preservam A = (Q S)(S R)
    rng = np.random.default_rng(1401)
    A = rng.normal(size=(m, n))
    Q, R = mgs_qr(A)
    seen_R = []
    for mask in range(count):
        s = np.array([1.0 if ((mask >> j) & 1) == 0 else -1.0 for j in range(n)])
        Qs = Q * s[None, :]
        Rs = s[:, None] * R
        assert np.allclose(Qs @ Rs, A)
        assert np.allclose(Qs.T @ Qs, np.eye(n))
        assert np.allclose(np.tril(Rs, -1), 0.0)
        seen_R.append(Rs)
    # Todas as 8 matrizes R sao distintas
    for i in range(count):
        for j in range(i + 1, count):
            assert not np.allclose(seen_R[i], seen_R[j])
    # Traps: 2 (sinal global), 6 (3! permutacoes), 32 (2^m em vez de 2^n)
    assert 2 != count and math.factorial(n) == 6 and 2**m == 32
    return float(count)


def verify_worked_example() -> None:
    """Valida Exemplo 14.1: QR exato de A 3x2 e minimos quadrados R x_hat = Q^T b."""
    A = np.array([
        [1.0, 3.0],
        [2.0, 3.0],
        [2.0, 0.0],
    ])
    b = np.array([9.0, 6.0, 3.0])

    Q_exp = np.array([
        [1.0, 2.0],
        [2.0, 1.0],
        [2.0, -2.0],
    ]) / 3.0
    R_exp = np.array([
        [3.0, 3.0],
        [0.0, 3.0],
    ])

    Q, R = mgs_qr(A)
    assert np.allclose(Q, Q_exp)
    assert np.allclose(R, R_exp)
    assert np.allclose(Q @ R, A)
    assert np.allclose(Q.T @ Q, np.eye(2))

    # Submeta 2: projetar b em Q
    rhs = Q.T @ b
    assert np.allclose(rhs, np.array([9.0, 6.0]))

    # Submeta 3: resolver R x_hat = Q^T b
    x_hat = np.linalg.solve(R, rhs)
    assert np.allclose(x_hat, np.array([1.0, 2.0]))

    # Comparacao com lstsq e ortogonalidade do residuo
    x_ls, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    assert np.allclose(x_hat, x_ls)
    p = A @ x_hat
    e = b - p
    assert np.allclose(p, np.array([7.0, 8.0, 2.0]))
    assert np.allclose(e, np.array([2.0, -2.0, 1.0]))
    assert np.isclose(np.linalg.norm(e), 3.0)
    assert np.allclose(A.T @ e, np.zeros(2))

    # QR completa: q_3 = [2, -2, 1]/3 e ||e||_2 = |q_3^T b|
    q3 = np.array([2.0, -2.0, 1.0]) / 3.0
    assert np.isclose(abs(float(q3 @ b)), 3.0)


def verify_section_3_lauchli_and_codewalk() -> None:
    """Valida a abertura (eps = 1e-8), a Tabela 14.1 e o codewalk (eps = 1e-7)."""
    # Fratura produtiva: eps = 1e-8 -> A^T A perde posto numerico em float64
    eps_open = 1e-8
    A_open = np.array([
        [1.0, 1.0, 1.0],
        [eps_open, 0.0, 0.0],
        [0.0, eps_open, 0.0],
        [0.0, 0.0, eps_open],
    ])
    assert np.linalg.matrix_rank(A_open) == 3
    assert np.linalg.matrix_rank(A_open.T @ A_open) == 1
    Qc_open, _ = cgs_qr(A_open)
    Qm_open, _ = mgs_qr(A_open)
    Qh_open, _ = np.linalg.qr(A_open, mode="reduced")
    assert np.isclose(float(Qc_open[:, 1] @ Qc_open[:, 2]), 0.5, atol=1e-3)
    assert np.linalg.norm(Qc_open.T @ Qc_open - np.eye(3), "fro") > 0.7
    assert np.linalg.norm(Qm_open.T @ Qm_open - np.eye(3), "fro") < 2e-8
    assert np.linalg.norm(Qh_open.T @ Qh_open - np.eye(3), "fro") < 1e-14

    # Codewalk e Tabela: matriz de Lauchli com eps = 1e-7
    eps = 1e-7
    A = np.array([
        [1.0, 1.0, 1.0],
        [eps, 0.0, 0.0],
        [0.0, eps, 0.0],
        [0.0, 0.0, eps],
    ])
    Qc, Rc = cgs_qr(A)
    Qm, Rm = mgs_qr(A)
    Qh, Rh = np.linalg.qr(A, mode="reduced")

    err_cgs = float(np.linalg.norm(Qc.T @ Qc - np.eye(3), "fro"))
    err_mgs = float(np.linalg.norm(Qm.T @ Qm - np.eye(3), "fro"))
    err_hh = float(np.linalg.norm(Qh.T @ Qh - np.eye(3), "fro"))

    assert 1.5e-2 < err_cgs < 2.2e-2
    assert 2.0e-9 < err_mgs < 3.5e-9
    assert err_hh < 1e-15

    # Fatoracao A - QR continua pequena mesmo quando CGS perde ortogonalidade
    assert np.linalg.norm(A - Qc @ Rc, "fro") < 1e-15
    assert np.linalg.norm(A - Qm @ Rm, "fro") < 1e-15
    assert np.linalg.norm(A - Qh @ Rh, "fro") < 1e-15

    # Minimos quadrados com solucao conhecida x_true = [1, 2, -1]^T
    x_true = np.array([1.0, 2.0, -1.0])
    b = A @ x_true
    x_hh = np.linalg.solve(Rh, Qh.T @ b)
    x_mgs_naive = np.linalg.solve(Rm, Qm.T @ b)
    x_cgs = np.linalg.solve(Rc, Qc.T @ b)
    x_ne = np.linalg.solve(A.T @ A, A.T @ b)
    assert np.linalg.norm(x_hh - x_true) < 1e-14
    assert np.linalg.norm(x_mgs_naive - x_true) > 1e-2
    assert np.linalg.norm(x_cgs - x_true) > 1e-2
    assert np.linalg.norm(x_ne - x_true) > 1e-2

    # Com residuo ortogonal nao nulo: Householder preserva ~1e-9 enquanto NE/CGS/MGS ingenuo perdem precisao
    r_perp = np.array([-eps, 1.0, 1.0, 1.0])
    r_perp = r_perp / np.linalg.norm(r_perp)
    b_noisy = A @ x_true + 0.5 * r_perp
    x_hh_noisy = np.linalg.solve(Rh, Qh.T @ b_noisy)
    assert np.linalg.norm(x_hh_noisy - x_true) < 1e-9


def verify_section_4_householder() -> float:
    """Valida propriedades de H, escolha de sinal anti-cancelamento e Checkpoint 2."""
    for u in [np.array([1.0, 2.0, -2.0]), np.array([4.0, -1.0, 3.0, 2.0])]:
        m = len(u)
        H = np.eye(m) - 2.0 * np.outer(u, u) / float(u @ u)
        assert np.allclose(H.T, H)
        assert np.allclose(H.T @ H, np.eye(m))
        assert np.allclose(H @ H, np.eye(m))
        assert np.isclose(np.linalg.det(H), -1.0)
        assert np.allclose(H @ u, -u)
        # Teste de aplicacao implicita O(m) vs produto denso
        y = np.arange(1.0, m + 1.0)
        assert np.allclose(apply_householder(u, y), H @ y)

    # Anti-cancelamento em vetor quase alinhado a +e_1
    x_near = np.array([1.0, 1e-8, 0.0])
    u_safe = householder_vector(x_near)
    Hx_safe = apply_householder(u_safe, x_near)
    assert np.allclose(Hx_safe, np.array([-np.linalg.norm(x_near), 0.0, 0.0]), atol=1e-15)
    assert np.linalg.norm(u_safe) >= np.linalg.norm(x_near)

    # Checkpoint 2: x = [-3, 4]^T -> u = [-8, 4]^T, u_1 = -8, Hx = [5, 0]^T
    x_chk = np.array([-3.0, 4.0])
    u_chk = householder_vector(x_chk)
    assert np.allclose(u_chk, np.array([-8.0, 4.0]))
    Hx_chk = apply_householder(u_chk, x_chk)
    assert np.allclose(Hx_chk, np.array([5.0, 0.0]))
    # Traps: 2 (-3 + 5 cancelamento), 8 (esqueceu sinal negativo), -3 (nao somou norma)
    assert np.isclose(-3.0 + 5.0, 2.0)
    return float(u_chk[0])


def verify_ex_01() -> float:
    """Valida Exercicio 1: QR reduzida de matriz 4x2, r_22 = 4."""
    A = np.array([
        [1.0, 1.0],
        [1.0, 1.0],
        [1.0, 5.0],
        [1.0, 5.0],
    ])
    Q, R = mgs_qr(A)
    Q_exp = np.array([
        [1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [1.0, 1.0],
    ]) / 2.0
    R_exp = np.array([
        [2.0, 6.0],
        [0.0, 4.0],
    ])
    assert np.allclose(Q, Q_exp)
    assert np.allclose(R, R_exp)
    assert np.allclose(Q @ R, A)
    assert np.allclose(Q.T @ Q, np.eye(2))
    # Traps: 16 (||v_2||^2), 6 (r_12), sqrt(52) (||a_2||_2 sem subtrair projecao)
    assert np.isclose(np.linalg.norm(A[:, 1]) ** 2, 52.0)
    return float(R[1, 1])


def verify_ex_02() -> float:
    """Valida Exercicio 2: fading de QR em calibracao 3x2, x_hat = [-1, 2]^T, ||e||_2 = 7."""
    A = np.array([
        [2.0, 7.0],
        [3.0, 0.0],
        [6.0, 14.0],
    ])
    b = np.array([18.0, -1.0, 19.0])
    Q, R = mgs_qr(A)
    Q_exp = np.array([
        [2.0, 3.0],
        [3.0, -6.0],
        [6.0, 2.0],
    ]) / 7.0
    R_exp = np.array([
        [7.0, 14.0],
        [0.0, 7.0],
    ])
    assert np.allclose(Q, Q_exp)
    assert np.allclose(R, R_exp)

    rhs = Q.T @ b
    assert np.allclose(rhs, np.array([21.0, 14.0]))
    x_hat = np.linalg.solve(R, rhs)
    assert np.allclose(x_hat, np.array([-1.0, 2.0]))

    # Via alternativa: equacoes normais A^T A x_hat = A^T b
    x_ne = np.linalg.solve(A.T @ A, A.T @ b)
    assert np.allclose(x_ne, x_hat)
    assert np.allclose(A.T @ A, np.array([[49.0, 98.0], [98.0, 245.0]]))
    assert np.allclose(A.T @ b, np.array([147.0, 392.0]))

    # Residuo
    e = b - A @ x_hat
    assert np.allclose(e, np.array([6.0, 2.0, -3.0]))
    assert np.isclose(np.linalg.norm(e), 7.0)
    assert np.allclose(A.T @ e, np.zeros(2))
    # Traps para x_hat_1 = -1: 3 (esqueceu 14*x_2), 7 (somou 28 em vez de subtrair), 2 (reportou x_hat_2)
    assert np.isclose(21.0 / 7.0, 3.0)
    assert np.isclose((21.0 + 28.0) / 7.0, 7.0)
    return float(x_hat[0])


def verify_ex_03() -> float:
    """Valida Exercicio 3: triangularizacao de Householder de A 3x2 sem formar H."""
    A = np.array([
        [1.0, -1.0],
        [-2.0, 4.0],
        [2.0, 3.0],
    ])
    # Passo 1: H_1 sobre coluna 1
    u1 = householder_vector(A[:, 0])
    assert np.allclose(u1, np.array([4.0, -2.0, 2.0]))
    assert np.isclose(float(u1 @ u1), 24.0)
    A1 = apply_householder(u1, A)
    A1_exp = np.array([
        [-3.0, 1.0],
        [0.0, 3.0],
        [0.0, 4.0],
    ])
    assert np.allclose(A1, A1_exp)

    # Passo 2: H_2 sobre linhas 2-3 da coluna 2
    u2_sub = householder_vector(A1[1:, 1])
    assert np.allclose(u2_sub, np.array([8.0, 4.0]))
    assert np.isclose(float(u2_sub @ u2_sub), 80.0)
    A2 = A1.copy()
    A2[1:, 1:] = apply_householder(u2_sub, A1[1:, 1:])
    R_hh = np.array([
        [-3.0, 1.0],
        [0.0, -5.0],
        [0.0, 0.0],
    ])
    assert np.allclose(A2, R_hh)

    # Conferir contra np.linalg.qr (ate sinal das linhas de R)
    _, R_np = np.linalg.qr(A, mode="complete")
    assert np.allclose(np.abs(R_np), np.abs(R_hh))
    # Conferir produto Q_hh = H_1 H_2
    H1 = np.eye(3) - 2.0 * np.outer(u1, u1) / float(u1 @ u1)
    u2_full = np.array([0.0, 8.0, 4.0])
    H2 = np.eye(3) - 2.0 * np.outer(u2_full, u2_full) / float(u2_full @ u2_full)
    Q_hh = H1 @ H2
    assert np.allclose(Q_hh.T @ Q_hh, np.eye(3))
    assert np.allclose(Q_hh @ R_hh, A)
    return float(A2[1, 1])


def verify_ex_04() -> None:
    """Valida Exercicio 4: claim_eval sobre R diagonal e comparacao entre R de A e de A^T."""
    # (a) Colunas ortogonais <-> R diagonal
    D_cols = np.array([2.0, 5.0, 3.0])
    Q_orth = np.array([
        [1.0, 2.0, 2.0],
        [2.0, 1.0, -2.0],
        [2.0, -2.0, 1.0],
    ]) / 3.0
    A_orth = Q_orth @ np.diag(D_cols)
    _, R_orth = mgs_qr(A_orth)
    assert np.allclose(R_orth, np.diag(D_cols))

    # (b) Contraexemplo A = [[1, 1], [0, 1]] vs A^T
    A = np.array([[1.0, 1.0], [0.0, 1.0]])
    QA, RA = mgs_qr(A)
    QAT, RAT = mgs_qr(A.T)
    assert np.allclose(QA, np.eye(2))
    assert np.allclose(RA, A)
    assert np.isclose(RAT[0, 0], math.sqrt(2.0))
    assert not np.allclose(RA, RAT)
    assert not np.allclose(A.T @ A, A @ A.T)

    # Caso normal: A^T A = A A^T implica R_A = R_{A^T}
    theta = 0.7
    A_norm = 3.0 * np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    assert np.allclose(A_norm.T @ A_norm, A_norm @ A_norm.T)
    _, Rn1 = mgs_qr(A_norm)
    _, Rn2 = mgs_qr(A_norm.T)
    assert np.allclose(Rn1, Rn2)


def verify_ex_05() -> float:
    """Valida Exercicio 5: |det(A)| = prod r_jj, Desigualdade de Hadamard e razao 0.64."""
    A = np.array([
        [2.0, -2.0, -2.0],
        [2.0, 10.0, -5.0],
        [1.0, 11.0, 14.0],
    ])
    Q, R = mgs_qr(A)
    Q_exp = np.array([
        [2.0, -2.0, 1.0],
        [2.0, 1.0, -2.0],
        [1.0, 2.0, 2.0],
    ]) / 3.0
    R_exp = np.array([
        [3.0, 9.0, 0.0],
        [0.0, 12.0, 9.0],
        [0.0, 0.0, 12.0],
    ])
    assert np.allclose(Q, Q_exp)
    assert np.allclose(R, R_exp)
    assert np.allclose(Q @ R, A)

    det_abs = abs(float(np.linalg.det(A)))
    prod_r = float(np.prod(np.diag(R)))
    assert np.isclose(det_abs, 432.0)
    assert np.isclose(prod_r, 432.0)

    col_norms = np.linalg.norm(A, axis=0)
    assert np.allclose(col_norms, np.array([3.0, 15.0, 15.0]))
    hadamard_bound = float(np.prod(col_norms))
    assert np.isclose(hadamard_bound, 675.0)

    ratio = det_abs / hadamard_bound
    assert np.isclose(ratio, 16.0 / 25.0)
    assert np.isclose(ratio, 0.64)

    # Conexao com PA = LU (cap03): produto dos pivos |u_ii| coincide com |det(A)|, mas u_ii != r_ii
    _, _, U = lu(A)
    assert np.isclose(abs(float(np.prod(np.diag(U)))), det_abs)
    assert not np.allclose(np.abs(np.diag(U)), np.diag(R))
    # Traps: 1.5625 (675/432 invertido), 0.8 (esqueceu um fator 12/15), 432 (|det(A)|)
    assert np.isclose(hadamard_bound / det_abs, 1.5625)
    assert np.isclose(12.0 / 15.0, 0.8)
    return float(ratio)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap14.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_gram_schmidt_and_qr()
    chk1_count = verify_checkpoint_1()
    verify_worked_example()
    verify_section_3_lauchli_and_codewalk()
    chk2_u1 = verify_section_4_householder()
    ex01_r22 = verify_ex_01()
    ex02_x1 = verify_ex_02()
    ex03_r22 = verify_ex_03()
    verify_ex_04()
    ex05_ratio = verify_ex_05()

    validate_env_numeric_checks({
        "cap14-chk-unicidade-sinal": chk1_count,
        "cap14-chk-householder-sinal": chk2_u1,
        "cap14-ex-01": ex01_r22,
        "cap14-ex-02": ex02_x1,
        "cap14-ex-03": ex03_r22,
        "cap14-ex-05": ex05_ratio,
    })
    print("cap14_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
