from __future__ import annotations

import json
import math
import os
import numpy as np


def verify_section_1_and_lab() -> None:
    """Valida teste de sanidade simetrico indefinido e os numeros do interactive_lab."""
    # Teste de sanidade: S = diag(5, -3) -> U = diag(1, -1), Sigma = diag(5, 3), V = I_2
    S_diag = np.diag([5.0, -3.0])
    U_s = np.diag([1.0, -1.0])
    Sig_s = np.diag([5.0, 3.0])
    V_s = np.eye(2)
    assert np.allclose(U_s @ Sig_s @ V_s.T, S_diag)
    assert np.allclose(U_s.T @ U_s, np.eye(2))
    assert np.allclose(V_s.T @ V_s, np.eye(2))
    assert np.allclose(np.linalg.svd(S_diag, compute_uv=False), [5.0, 3.0])

    # Interactive lab preset 'elipse-geral': A = [[2, 1], [0.5, 1.5]]
    A_lab = np.array([[2.0, 1.0], [0.5, 1.5]])
    U_l, s_l, Vt_l = np.linalg.svd(A_lab)
    fro_sq = float(np.sum(A_lab ** 2))
    assert np.isclose(fro_sq, 7.5)
    assert np.isclose(abs(np.linalg.det(A_lab)), 2.5)
    assert np.isclose(s_l[0], 2.55833637, atol=1e-6)
    assert np.isclose(s_l[1], 0.97719754, atol=1e-6)
    ratio = s_l[0] / s_l[1]
    assert np.isclose(ratio, (3.0 + math.sqrt(5.0)) / 2.0, atol=1e-12)
    assert ratio > 2.0
    energy_r1 = (s_l[0] ** 2) / fro_sq
    assert np.isclose(energy_r1, 0.872677996249965, atol=1e-9)
    assert energy_r1 > 0.85
    rel_fro_err = s_l[1] / math.sqrt(fro_sq)
    assert np.isclose(rel_fro_err, 0.3568220897730899, atol=1e-9)
    assert np.allclose(U_l @ np.diag(s_l) @ Vt_l, A_lab)

    # Checkpoint 1: S = 5 q1 q1^T - 3 q2 q2^T
    theta = 0.7
    q1 = np.array([math.cos(theta), math.sin(theta)])
    q2 = np.array([-math.sin(theta), math.cos(theta)])
    S_chk = 5.0 * np.outer(q1, q1) - 3.0 * np.outer(q2, q2)
    u1_chk = (S_chk @ q1) / 5.0
    u2_chk = (S_chk @ q2) / 3.0
    assert np.allclose(u1_chk, q1)
    assert np.allclose(u2_chk, -q2)
    assert np.allclose(5.0 * np.outer(u1_chk, q1) + 3.0 * np.outer(u2_chk, q2), S_chk)


def verify_worked_example_1() -> None:
    """Valida Exemplo 16.1: SVD reduzida e completa de A = [[3, 2, 2], [2, 3, -2]]."""
    A = np.array([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])
    AAT = A @ A.T
    assert np.allclose(AAT, np.array([[17.0, 8.0], [8.0, 17.0]]))
    evals = np.linalg.eigvalsh(AAT)
    assert np.allclose(evals, [9.0, 25.0])

    s1, s2 = 5.0, 3.0
    u1 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    u2 = np.array([1.0, -1.0]) / math.sqrt(2.0)
    v1 = (A.T @ u1) / s1
    v2 = (A.T @ u2) / s2
    v3 = np.array([2.0, -2.0, -1.0]) / 3.0

    assert np.allclose(v1, np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0))
    assert np.allclose(v2, np.array([1.0, -1.0, 4.0]) / (3.0 * math.sqrt(2.0)))

    U = np.column_stack([u1, u2])
    V = np.column_stack([v1, v2, v3])
    Sigma = np.array([[5.0, 0.0, 0.0], [0.0, 3.0, 0.0]])

    assert np.allclose(U.T @ U, np.eye(2))
    assert np.allclose(V.T @ V, np.eye(3))
    assert np.allclose(U @ Sigma @ V.T, A)
    assert np.allclose(A @ v3, np.zeros(2))

    # Camadas de posto 1 explicitas
    L1 = s1 * np.outer(u1, v1)
    L2 = s2 * np.outer(u2, v2)
    assert np.allclose(L1, 0.5 * np.array([[5.0, 5.0, 0.0], [5.0, 5.0, 0.0]]))
    assert np.allclose(L2, 0.5 * np.array([[1.0, -1.0, 4.0], [-1.0, 1.0, -4.0]]))
    assert np.allclose(L1 + L2, A)
    assert np.isclose(s1 ** 2 + s2 ** 2, 34.0)
    assert np.isclose(float(np.sum(A ** 2)), 34.0)


def verify_codewalk() -> None:
    """Valida o codewalk de SVD fina, reconstrucao e quatro subespacos."""
    B = np.array([
        [2.0, -1.0, 0.5],
        [1.0, 2.0, -1.0],
        [0.0, 1.5, 2.0],
        [1.5, -0.5, 1.0],
    ])
    C = np.array([
        [1.0, 0.5, -1.0, 2.0, 0.0],
        [0.0, 1.0, 1.5, -0.5, 1.0],
        [1.0, 0.0, 0.5, 1.0, -1.5],
    ])
    A = np.dot(B, C)

    U_thin, s, Vt_thin = np.linalg.svd(A, full_matrices=False)
    U_full, _, Vt_full = np.linalg.svd(A, full_matrices=True)

    tol = 1e-12 * s[0]
    r = int(np.sum(s > tol))
    assert r == 3

    A_compact = np.dot(U_thin[:, :r] * s[:r], Vt_thin[:r, :])
    A_sum = sum(s[i] * np.outer(U_thin[:, i], Vt_thin[i, :]) for i in range(r))
    assert np.linalg.norm(A_compact - A, "fro") / np.linalg.norm(A, "fro") < 1e-14
    assert np.linalg.norm(A_sum - A, "fro") / np.linalg.norm(A, "fro") < 1e-14

    U_left_null = U_full[:, r:]
    V_null = Vt_full[r:, :].T
    assert U_left_null.shape == (4, 1)
    assert V_null.shape == (5, 2)
    assert np.linalg.norm(np.dot(U_full.T, U_full) - np.eye(4), "fro") < 1e-13
    assert np.linalg.norm(np.dot(Vt_full, Vt_full.T) - np.eye(5), "fro") < 1e-13
    assert np.linalg.norm(np.dot(A, V_null), "fro") < 1e-13
    assert np.linalg.norm(np.dot(A.T, U_left_null), "fro") < 1e-13
    assert abs(float(np.sum(s ** 2)) - float(np.sum(A ** 2))) < 1e-11


def verify_checkpoint_2() -> float:
    """Valida Checkpoint 2: s = [6, 2, 0] -> fracao de energia de posto 1 = 0.9."""
    s = np.array([6.0, 2.0, 0.0])
    total_energy = float(np.sum(s ** 2))
    assert np.isclose(total_energy, 40.0)
    frac = float((s[0] ** 2) / total_energy)
    assert np.isclose(frac, 0.9)
    # Traps: 0.75 (linear sem quadrado), 0.1 (descartada), 36 (sigma_1^2 sem normalizar)
    assert np.isclose(s[0] / float(np.sum(s)), 0.75)
    assert np.isclose((s[1] ** 2) / total_energy, 0.1)
    assert np.isclose(s[0] ** 2, 36.0)
    return frac


def verify_ex_01() -> float:
    """Valida Exercicio 1: A = [[1, 2], [2, 1]], sigma = [3, 1], sigma1/sigma2 = 3."""
    A = np.array([[1.0, 2.0], [2.0, 1.0]])
    s = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(s, [3.0, 1.0])

    v1 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    v2 = np.array([1.0, -1.0]) / math.sqrt(2.0)
    u1 = (A @ v1) / 3.0
    u2 = (A @ v2) / 1.0
    assert np.allclose(u1, v1)
    assert np.allclose(u2, -v2)
    assert np.allclose(3.0 * np.outer(u1, v1) + 1.0 * np.outer(u2, v2), A)

    # Pitfall check: usar U = V gera [[2, 1], [1, 2]] != A
    A_wrong = 3.0 * np.outer(v1, v1) + 1.0 * np.outer(v2, v2)
    assert np.allclose(A_wrong, np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert not np.allclose(A_wrong, A)

    ratio = float(s[0] / s[1])
    assert np.isclose(ratio, 3.0)
    # Traps: -3 (sinal negativo), 9 (razao de autovalores de A^T A), 1 (diagonal)
    assert np.isclose(3.0 / (-1.0), -3.0)
    assert np.isclose((s[0] ** 2) / (s[1] ** 2), 9.0)
    assert np.isclose(A[0, 0], 1.0)
    return ratio


def verify_ex_02() -> float:
    """Valida Exercicio 2: matriz 3x2 de posto 1 A = [[6, 8], [3, 4], [6, 8]], sigma_1 = 15."""
    a = np.array([2.0, 1.0, 2.0])
    b = np.array([3.0, 4.0])
    A = np.outer(a, b)
    assert np.allclose(A, np.array([[6.0, 8.0], [3.0, 4.0], [6.0, 8.0]]))
    assert np.linalg.matrix_rank(A) == 1

    u1 = a / 3.0
    u2 = np.array([1.0, 0.0, -1.0]) / math.sqrt(2.0)
    u3 = np.array([1.0, -4.0, 1.0]) / (3.0 * math.sqrt(2.0))
    v1 = b / 5.0
    v2 = np.array([-4.0, 3.0]) / 5.0

    U = np.column_stack([u1, u2, u3])
    V = np.column_stack([v1, v2])
    Sigma = np.array([[15.0, 0.0], [0.0, 0.0], [0.0, 0.0]])

    assert np.allclose(U.T @ U, np.eye(3))
    assert np.allclose(V.T @ V, np.eye(2))
    assert np.allclose(U @ Sigma @ V.T, A)
    assert np.allclose(A @ v2, np.zeros(3))
    assert np.allclose(A.T @ u2, np.zeros(2))
    assert np.allclose(A.T @ u3, np.zeros(2))
    assert np.isclose(float(np.sum(A ** 2)), 225.0)

    s = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(s, [15.0, 0.0], atol=1e-12)
    # Traps: 225 (sigma_1^2), 5 (||b||_2), 3 (||a||_2)
    assert np.isclose(15.0 ** 2, 225.0)
    assert np.isclose(np.linalg.norm(b), 5.0)
    assert np.isclose(np.linalg.norm(a), 3.0)
    return 15.0


def verify_ex_03() -> float:
    """Valida Exercicio 3: A = [[4, 0], [3, -5]], A1/A2 inteiras, energia 0.8 e A^2 != U Sigma^2 V^T."""
    A = np.array([[4.0, 0.0], [3.0, -5.0]])
    ATA = A.T @ A
    assert np.allclose(ATA, np.array([[25.0, -15.0], [-15.0, 25.0]]))

    s1 = 2.0 * math.sqrt(10.0)
    s2 = math.sqrt(10.0)
    v1 = np.array([1.0, -1.0]) / math.sqrt(2.0)
    v2 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    u1 = (A @ v1) / s1
    u2 = (A @ v2) / s2
    assert np.allclose(u1, np.array([1.0, 2.0]) / math.sqrt(5.0))
    assert np.allclose(u2, np.array([2.0, -1.0]) / math.sqrt(5.0))

    U = np.column_stack([u1, u2])
    V = np.column_stack([v1, v2])
    Sig = np.diag([s1, s2])
    assert np.allclose(U.T @ U, np.eye(2))
    assert np.allclose(V.T @ V, np.eye(2))
    assert np.allclose(U @ Sig @ V.T, A)

    A1 = s1 * np.outer(u1, v1)
    A2 = s2 * np.outer(u2, v2)
    assert np.allclose(A1, np.array([[2.0, -2.0], [4.0, -4.0]]))
    assert np.allclose(A2, np.array([[2.0, 2.0], [-1.0, -1.0]]))
    assert np.allclose(A1 + A2, A)

    fro_sq = float(np.sum(A ** 2))
    assert np.isclose(fro_sq, 50.0)
    energy_frac = (s1 ** 2) / fro_sq
    assert np.isclose(energy_frac, 0.8)
    assert np.isclose(float(np.sum((A - A1) ** 2)), 10.0)

    # Item (d): A^2 != U Sigma^2 V^T
    A_sq = A @ A
    assert np.allclose(A_sq, np.array([[16.0, 0.0], [-3.0, 25.0]]))
    wrong_sq = U @ np.diag([s1 ** 2, s2 ** 2]) @ V.T
    assert np.allclose(wrong_sq, math.sqrt(10.0) * np.array([[6.0, -2.0], [7.0, -9.0]]))
    assert not np.allclose(A_sq, wrong_sq)

    # Traps: 0.2 (residual), 0.666667 (s1/(s1+s2)), 40 (s1^2)
    assert np.isclose((s2 ** 2) / fro_sq, 0.2)
    assert np.isclose(s1 / (s1 + s2), 2.0 / 3.0)
    assert np.isclose(s1 ** 2, 40.0)
    return 0.8


def verify_ex_04() -> None:
    """Valida Exercicio 4: invariancia por Q, cisalhamento [[1,1],[0,1]] e SVD da inversa."""
    rng = np.random.default_rng(164)
    # (i) QA tem os mesmos valores singulares que A
    A_rect = rng.normal(size=(4, 3))
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    assert np.allclose(np.linalg.svd(Q @ A_rect, compute_uv=False), np.linalg.svd(A_rect, compute_uv=False))

    # (ii) Cisalhamento [[1, 1], [0, 1]]: lambda = {1, 1}, mas sigma = {(sqrt(5)+1)/2, (sqrt(5)-1)/2}
    A_shear = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.allclose(np.linalg.eigvals(A_shear), [1.0, 1.0])
    s_shear = np.linalg.svd(A_shear, compute_uv=False)
    phi = (math.sqrt(5.0) + 1.0) / 2.0
    assert np.allclose(s_shear, [phi, phi - 1.0])
    assert np.isclose(s_shear[0] * s_shear[1], abs(np.linalg.det(A_shear)))
    assert np.isclose(float(np.sum(s_shear ** 2)), 3.0)

    # (iii) A^{-1} = V Sigma^{-1} U^T com valores singulares 1/s_n >= ... >= 1/s_1
    A_inv_test = np.array([[4.0, 0.0], [3.0, -5.0]])
    U, s, Vt = np.linalg.svd(A_inv_test)
    A_inv = np.linalg.inv(A_inv_test)
    assert np.allclose(Vt.T @ np.diag(1.0 / s) @ U.T, A_inv)
    s_inv = np.linalg.svd(A_inv, compute_uv=False)
    assert np.allclose(s_inv, (1.0 / s)[::-1])


def verify_ex_05() -> None:
    """Valida Exercicio 5: Frobenius, |det A|, projetores U_r U_r^T / V_r V_r^T e decomposicao polar."""
    rng = np.random.default_rng(165)
    # Retangular de posto r = 2 em R^{4x3}
    A_rect = rng.normal(size=(4, 2)) @ rng.normal(size=(2, 3))
    U, s, Vt = np.linalg.svd(A_rect, full_matrices=True)
    r = 2
    assert np.isclose(float(np.sum(A_rect ** 2)), float(np.sum(s[:r] ** 2)))

    U_r = U[:, :r]
    V_r = Vt[:r, :].T
    P_col = U_r @ U_r.T
    P_row = V_r @ V_r.T
    assert np.allclose(P_col.T, P_col) and np.allclose(P_col @ P_col, P_col)
    assert np.allclose(P_row.T, P_row) and np.allclose(P_row @ P_row, P_row)
    assert np.allclose(P_col @ A_rect, A_rect)
    assert np.allclose(A_rect @ P_row, A_rect)
    assert np.allclose(P_col @ U[:, r:], np.zeros((4, 2)))
    assert np.allclose(P_row @ Vt[r:, :].T, np.zeros((3, 1)))

    # Quadrada 3x3: |det A| = prod sigma_i e decomposicao polar A = Q H
    A_sq = rng.normal(size=(3, 3))
    Us, ss, Vts = np.linalg.svd(A_sq)
    assert np.isclose(abs(np.linalg.det(A_sq)), float(np.prod(ss)))
    Q_pol = Us @ Vts
    H_pol = Vts.T @ np.diag(ss) @ Vts
    assert np.allclose(Q_pol.T @ Q_pol, np.eye(3))
    assert np.allclose(H_pol, H_pol.T)
    assert np.all(np.linalg.eigvalsh(H_pol) >= -1e-12)
    assert np.allclose(Q_pol @ H_pol, A_sq)
    assert np.allclose(H_pol @ H_pol, A_sq.T @ A_sq)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap16.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_and_lab()
    verify_worked_example_1()
    verify_codewalk()
    chk2_val = verify_checkpoint_2()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks({
        "cap16-chk-energia-posto1": chk2_val,
        "cap16-ex-01": ex01_val,
        "cap16-ex-02": ex02_val,
        "cap16-ex-03": ex03_val,
    })
    print("cap16_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
