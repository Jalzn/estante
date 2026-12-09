from __future__ import annotations

import json
import math
import os
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, lu_factor, lu_solve


def verify_section_1_spectral() -> None:
    """Valida o Teorema Espectral Real, extensao Hermitiana e o preset do lab."""
    # Teste de sanidade 2x2 e preset inicial do interactive_lab: s11=3, s12=1, s22=2
    S_lab = np.array([[3.0, 1.0], [1.0, 2.0]])
    evals, Q = np.linalg.eigh(S_lab)
    lam_min = (5.0 - math.sqrt(5.0)) / 2.0
    lam_max = (5.0 + math.sqrt(5.0)) / 2.0
    assert np.allclose(evals, [lam_min, lam_max])
    assert np.isclose(lam_max, 3.618033988749895, atol=1e-9)
    assert np.isclose(lam_min, 1.381966011250105, atol=1e-9)
    assert np.isclose(np.linalg.det(S_lab), 5.0)
    assert np.allclose(Q.T @ Q, np.eye(2))
    assert np.allclose(Q @ np.diag(evals) @ Q.T, S_lab)

    # Reconstrucao como soma de projecoes ortogonais de posto 1
    S_proj = sum(evals[i] * np.outer(Q[:, i], Q[:, i]) for i in range(2))
    assert np.allclose(S_proj, S_lab)

    # Limiar de transicao elipse -> retas paralelas -> hiperbole em |s12| = sqrt(s11*s22) = sqrt(6)
    s12_crit = math.sqrt(3.0 * 2.0)
    assert np.isclose(s12_crit, 2.449489742783178, atol=1e-9)
    S_semi = np.array([[3.0, s12_crit], [s12_crit, 2.0]])
    evals_semi = np.linalg.eigvalsh(S_semi)
    assert np.isclose(evals_semi[0], 0.0, atol=1e-12)
    assert np.isclose(evals_semi[1], 5.0, atol=1e-12)

    S_indef = np.array([[3.0, 3.0], [3.0, 2.0]])
    evals_indef = np.linalg.eigvalsh(S_indef)
    assert evals_indef[0] < 0.0 < evals_indef[1]

    # Nota Hermitiana: matriz H = H^* complexa tem autovalores estritamente reais e U unitaria
    H = np.array([[2.0, 1.0 - 2.0j], [1.0 + 2.0j, 3.0]], dtype=np.complex128)
    assert np.allclose(H.conj().T, H)
    h_vals, U = np.linalg.eigh(H)
    assert np.all(np.isreal(h_vals))
    assert np.allclose(U.conj().T @ U, np.eye(2))
    assert np.allclose(U @ np.diag(h_vals) @ U.conj().T, H)


def verify_worked_example_1() -> None:
    """Valida o Exemplo 15.1: S = [[4, -2, 2], [-2, 4, -2], [2, -2, 4]] (lambda = 8, 2, 2)."""
    S = np.array([
        [4.0, -2.0, 2.0],
        [-2.0, 4.0, -2.0],
        [2.0, -2.0, 4.0],
    ])
    assert np.allclose(S, S.T)

    # Identidade estrutural S = 2 I_3 + 2 u u^T com u = [1, -1, 1]^T
    u = np.array([1.0, -1.0, 1.0])
    assert np.allclose(S, 2.0 * np.eye(3) + 2.0 * np.outer(u, u))

    # Base ortonormal explicita com Gram-Schmidt em E_2
    q1 = np.array([1.0, -1.0, 1.0]) / math.sqrt(3.0)
    q2 = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    # w2 = [1, 0, -1]^T ortogonalizado contra q2: w2 - (q2^T w2) q2 = [1/2, -1/2, -1]^T -> [1, -1, -2]^T / sqrt(6)
    w2 = np.array([1.0, 0.0, -1.0])
    w2_orth = w2 - np.dot(q2, w2) * q2
    assert np.allclose(w2_orth, np.array([0.5, -0.5, -1.0]))
    q3 = w2_orth / np.linalg.norm(w2_orth)
    assert np.allclose(q3, np.array([1.0, -1.0, -2.0]) / math.sqrt(6.0))

    Q = np.column_stack([q1, q2, q3])
    Lam = np.diag([8.0, 2.0, 2.0])
    assert np.allclose(Q.T @ Q, np.eye(3))
    assert np.allclose(Q @ Lam @ Q.T, S)

    # Forma quadratica em x = [1, 0, 1]^T e teste no passo faded
    x_test = np.array([1.0, 0.0, 1.0])
    y_test = Q.T @ x_test
    q_direct = float(x_test @ S @ x_test)
    q_spectral = float(8.0 * y_test[0] ** 2 + 2.0 * y_test[1] ** 2 + 2.0 * y_test[2] ** 2)
    assert np.isclose(q_direct, 12.0)
    assert np.isclose(q_spectral, 12.0)
    rayleigh = q_direct / float(x_test @ x_test)
    assert np.isclose(rayleigh, 6.0)
    assert 2.0 <= rayleigh <= 8.0


def verify_section_2_rayleigh_sylvester() -> None:
    """Valida limites do quociente de Rayleigh e Lei da Inercia de Sylvester."""
    rng = np.random.default_rng(152)
    A = rng.normal(size=(4, 4))
    S = 0.5 * (A + A.T)
    evals = np.linalg.eigvalsh(S)
    for _ in range(50):
        x = rng.normal(size=4)
        R = float((x @ S @ x) / (x @ x))
        assert evals[0] - 1e-10 <= R <= evals[-1] + 1e-10

    # Congruencia C^T S C preserva inercia (n+, n-, n0) mas altera autovalores
    S_diag = np.diag([3.0, -1.0, 0.0])
    C = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 2.0]])
    assert abs(np.linalg.det(C)) > 1e-6
    S_cong = C.T @ S_diag @ C
    e_orig = np.linalg.eigvalsh(S_diag)
    e_cong = np.linalg.eigvalsh(S_cong)
    inertia_orig = (int(np.sum(e_orig > 1e-9)), int(np.sum(e_orig < -1e-9)), int(np.sum(np.abs(e_orig) <= 1e-9)))
    inertia_cong = (int(np.sum(e_cong > 1e-9)), int(np.sum(e_cong < -1e-9)), int(np.sum(np.abs(e_cong) <= 1e-9)))
    assert inertia_orig == (1, 1, 1)
    assert inertia_cong == inertia_orig
    assert not np.allclose(np.sort(e_orig), np.sort(e_cong))


def verify_checkpoint_1() -> float:
    """Valida Checkpoint 1: S = [[5, 2], [2, 2]], min x^T S x em ||x||_2 = 2 e 4."""
    S = np.array([[5.0, 2.0], [2.0, 2.0]])
    evals = np.linalg.eigvalsh(S)
    assert np.allclose(evals, [1.0, 6.0])
    min_on_r2 = float(evals[0] * (2.0 ** 2))
    assert np.isclose(min_on_r2, 4.0)
    # Traps: 1 (lambda_min sem ||x||^2), 2 (multiplicou por ||x|| em vez de ||x||^2), 24 (maximo)
    assert np.isclose(evals[0], 1.0)
    assert np.isclose(evals[0] * 2.0, 2.0)
    assert np.isclose(evals[1] * 4.0, 24.0)
    return min_on_r2


def verify_worked_example_2() -> None:
    """Valida o Exemplo 15.2: Cholesky 3x3 de S = [[4, -2, 4], [-2, 10, 1], [4, 1, 9]]."""
    S = np.array([
        [4.0, -2.0, 4.0],
        [-2.0, 10.0, 1.0],
        [4.0, 1.0, 9.0],
    ])
    # Menores principais lideres
    assert np.isclose(S[0, 0], 4.0)
    assert np.isclose(np.linalg.det(S[:2, :2]), 36.0)
    assert np.isclose(np.linalg.det(S), 144.0)

    L_expected = np.array([
        [2.0, 0.0, 0.0],
        [-1.0, 3.0, 0.0],
        [2.0, 1.0, 2.0],
    ])
    L = cholesky(S, lower=True)
    assert np.allclose(L, L_expected)
    assert np.allclose(L @ L.T, S)

    # Fatoracao LDL^T equivalente
    L0 = np.array([
        [1.0, 0.0, 0.0],
        [-0.5, 1.0, 0.0],
        [1.0, 1.0 / 3.0, 1.0],
    ])
    D = np.diag([4.0, 9.0, 4.0])
    assert np.allclose(L0 @ D @ L0.T, S)
    assert np.allclose(L0 @ np.sqrt(D), L)

    # Resolucao S x = b com b = [6, 9, 14]^T -> y = [3, 4, 2]^T, x = [1, 1, 1]^T
    b = np.array([6.0, 9.0, 14.0])
    y = np.linalg.solve(L, b)
    x = np.linalg.solve(L.T, y)
    assert np.allclose(y, np.array([3.0, 4.0, 2.0]))
    assert np.allclose(x, np.array([1.0, 1.0, 1.0]))
    assert np.allclose(S @ x, b)


def verify_section_3_codewalk() -> None:
    """Valida os 5 testes de S > 0, falha de Cholesky em indefinida e o codewalk."""
    rng = np.random.default_rng(15)
    n = 250
    A = rng.normal(size=(n + 50, n))
    S = np.dot(A.T, A) + 1e-2 * np.eye(n)
    b = rng.normal(size=n)

    # 1. eigh vs eig
    t0 = time.perf_counter()
    vals_h, Q_h = np.linalg.eigh(S)
    t_eigh = time.perf_counter() - t0
    assert np.all(vals_h > 0.0)
    err_rec = np.linalg.norm(np.dot(Q_h * vals_h, Q_h.T) - S, ord="fro") / np.linalg.norm(S, ord="fro")
    err_orth = np.linalg.norm(np.dot(Q_h.T, Q_h) - np.eye(n), ord="fro")
    assert err_rec < 1e-13
    assert err_orth < 1e-12
    assert t_eigh >= 0.0

    # 2. Cholesky vs LU
    L = cholesky(S, lower=True)
    err_cho = np.linalg.norm(np.dot(L, L.T) - S, ord="fro") / np.linalg.norm(S, ord="fro")
    assert err_cho < 1e-14

    c_fac = cho_factor(S, lower=True)
    x_cho = cho_solve(c_fac, b)
    lu_fac = lu_factor(S)
    x_lu = lu_solve(lu_fac, b)
    res_cho = np.linalg.norm(np.dot(S, x_cho) - b) / np.linalg.norm(b)
    res_lu = np.linalg.norm(np.dot(S, x_lu) - b) / np.linalg.norm(b)
    assert res_cho < 1e-12
    assert res_lu < 1e-12
    assert np.linalg.norm(x_cho - x_lu) / np.linalg.norm(x_lu) < 1e-12

    # 3. Indefinida aborta Cholesky com LinAlgError
    S_bad = np.array([[1.0, 2.0], [2.0, 1.0]])
    failed = False
    try:
        cholesky(S_bad, lower=True)
    except np.linalg.LinAlgError:
        failed = True
    assert failed


def verify_ex_01() -> float:
    """Valida Exercicio 1: S = [[7, -2], [-2, 4]], lambda = 8, 3, max R_S = 8."""
    S = np.array([[7.0, -2.0], [-2.0, 4.0]])
    evals = np.linalg.eigvalsh(S)
    assert np.allclose(evals, [3.0, 8.0])
    q1 = np.array([2.0, -1.0]) / math.sqrt(5.0)
    q2 = np.array([1.0, 2.0]) / math.sqrt(5.0)
    Q = np.column_stack([q1, q2])
    assert np.allclose(Q.T @ Q, np.eye(2))
    assert np.allclose(8.0 * np.outer(q1, q1) + 3.0 * np.outer(q2, q2), S)
    # Traps: 3 (lambda_min), 7 (maior entrada diagonal), 11 (traco)
    assert np.isclose(evals[0], 3.0)
    assert np.isclose(S[0, 0], 7.0)
    assert np.isclose(np.trace(S), 11.0)
    return 8.0


def verify_ex_02() -> float:
    """Valida Exercicio 2: S(alpha) = [[1, 2, 0], [2, 5, alpha], [0, alpha, 25]], alpha_c = 5."""
    def S_of(alpha: float) -> np.ndarray:
        return np.array([
            [1.0, 2.0, 0.0],
            [2.0, 5.0, alpha],
            [0.0, alpha, 25.0],
        ])

    for alpha in [-4.5, 0.0, 3.0, 4.9]:
        S = S_of(alpha)
        assert np.isclose(np.linalg.det(S[:1, :1]), 1.0)
        assert np.isclose(np.linalg.det(S[:2, :2]), 1.0)
        assert np.isclose(np.linalg.det(S), 25.0 - alpha ** 2)
        assert np.all(np.linalg.eigvalsh(S) > 0.0)

    # Limiar alpha = 5: inercia (2, 0, 1)
    e5 = np.linalg.eigvalsh(S_of(5.0))
    assert np.isclose(e5[0], 0.0, atol=1e-12)
    assert e5[1] > 0.0 and e5[2] > 0.0

    # Acima do limiar alpha = 6: inercia (2, 1, 0)
    e6 = np.linalg.eigvalsh(S_of(6.0))
    assert e6[0] < 0.0 < e6[1] < e6[2]

    # Cholesky inteiro para alpha = 3
    L3 = cholesky(S_of(3.0), lower=True)
    L3_expected = np.array([
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 3.0, 4.0],
    ])
    assert np.allclose(L3, L3_expected)
    assert np.allclose(L3 @ L3.T, S_of(3.0))

    # Traps: 25 (alpha^2), 11.180339887 (sqrt(125)), 10 (erro no menor)
    assert np.isclose(25.0, 5.0 ** 2)
    assert np.isclose(math.sqrt(125.0), 11.180339887498949)
    return 5.0


def verify_ex_03() -> float:
    """Valida Exercicio 3: equacoes normais de A = [[2,2],[1,2],[2,3]], b = [7,7,6]^T via Cholesky."""
    A = np.array([[2.0, 2.0], [1.0, 2.0], [2.0, 3.0]])
    b = np.array([7.0, 7.0, 6.0])
    assert np.linalg.matrix_rank(A) == 2

    S = A.T @ A
    rhs = A.T @ b
    assert np.allclose(S, np.array([[9.0, 12.0], [12.0, 17.0]]))
    assert np.allclose(rhs, np.array([33.0, 46.0]))

    L = cholesky(S, lower=True)
    assert np.allclose(L, np.array([[3.0, 0.0], [4.0, 1.0]]))

    y = np.linalg.solve(L, rhs)
    x_hat = np.linalg.solve(L.T, y)
    assert np.allclose(y, np.array([11.0, 2.0]))
    assert np.allclose(x_hat, np.array([1.0, 2.0]))

    e = b - A @ x_hat
    assert np.allclose(e, np.array([1.0, 2.0, -2.0]))
    assert np.allclose(A.T @ e, np.zeros(2))
    res_sq = float(e @ e)
    assert np.isclose(res_sq, 9.0)

    # Via alternativa QR: R com diagonal positiva coincide com L^T
    Q_qr, R_qr = np.linalg.qr(A, mode="reduced")
    signs = np.sign(np.diag(R_qr))
    Q_qr = Q_qr * signs
    R_qr = (signs[:, None]) * R_qr
    assert np.allclose(R_qr, L.T)
    assert np.allclose(np.linalg.solve(R_qr, Q_qr.T @ b), x_hat)

    # Traps: 3 (||e||_2 sem quadrado), 125 (||Ax_hat||^2), 134 (||b||^2)
    assert np.isclose(np.linalg.norm(e), 3.0)
    assert np.isclose(float((A @ x_hat) @ (A @ x_hat)), 125.0)
    assert np.isclose(float(b @ b), 134.0)
    return res_sq


def verify_ex_04() -> None:
    """Valida Exercicio 4: claim_eval sobre S^{-1}, entradas positivas e espectro positivo nao simetrico."""
    # (i) Verdadeira: se S > 0, S^{-1} = Q Lambda^{-1} Q^T > 0
    S = np.array([[5.0, 2.0], [2.0, 2.0]])
    S_inv = np.linalg.inv(S)
    assert np.allclose(S_inv, S_inv.T)
    evals_S = np.linalg.eigvalsh(S)
    evals_inv = np.linalg.eigvalsh(S_inv)
    assert np.allclose(evals_inv, np.sort(1.0 / evals_S))
    assert np.all(evals_inv > 0.0)

    # (ii) Falsa: S_pos = [[1, 2], [2, 1]] tem entradas > 0 mas autovalores {3, -1}
    S_pos = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert np.all(S_pos > 0.0)
    assert np.allclose(np.linalg.eigvalsh(S_pos), [-1.0, 3.0])
    x_neg = np.array([1.0, -1.0])
    assert float(x_neg @ S_pos @ x_neg) == -2.0

    # (iii) Falsa: A = [[1, 4], [0, 1]] tem autovalores {1, 1} > 0, mas nao e simetrica e x^T A x = -2 < 0
    A_ns = np.array([[1.0, 4.0], [0.0, 1.0]])
    assert np.allclose(np.linalg.eigvals(A_ns), [1.0, 1.0])
    assert not np.allclose(A_ns, A_ns.T)
    assert float(x_neg @ A_ns @ x_neg) == -2.0


def verify_ex_05() -> float:
    """Valida Exercicio 5: ponte espectral para a SVD via A^T A com A = [[6,2],[3,5],[0,4]]."""
    A = np.array([[6.0, 2.0], [3.0, 5.0], [0.0, 4.0]])
    S = A.T @ A
    assert np.allclose(S, np.array([[45.0, 27.0], [27.0, 45.0]]))

    evals = np.linalg.eigvalsh(S)
    assert np.allclose(evals, [18.0, 72.0])

    v1 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    v2 = np.array([1.0, -1.0]) / math.sqrt(2.0)
    sigma1 = math.sqrt(72.0)
    sigma2 = math.sqrt(18.0)
    assert np.isclose(sigma1, 6.0 * math.sqrt(2.0))
    assert np.isclose(sigma2, 3.0 * math.sqrt(2.0))
    assert np.isclose(sigma1 / sigma2, 2.0)

    u1 = (A @ v1) / sigma1
    u2 = (A @ v2) / sigma2
    assert np.allclose(u1, np.array([2.0, 2.0, 1.0]) / 3.0)
    assert np.allclose(u2, np.array([2.0, -1.0, -2.0]) / 3.0)
    assert np.isclose(float(u1 @ u1), 1.0)
    assert np.isclose(float(u2 @ u2), 1.0)
    assert np.isclose(float(u1 @ u2), 0.0)

    # Reconstrucao SVD reduzida A = sigma1 u1 v1^T + sigma2 u2 v2^T
    A_rec = sigma1 * np.outer(u1, v1) + sigma2 * np.outer(u2, v2)
    assert np.allclose(A_rec, A)

    # Autovalores nao nulos de A A^T coincidem com {72, 18}
    assert np.allclose(np.linalg.eigvalsh(A @ A.T), [0.0, 18.0, 72.0])

    # Traps para lambda_1 = max_{||x||=1} ||Ax||_2^2 (= 72): 18 (lambda_min), 45 (diagonal), 90 (traco)
    assert np.isclose(evals[0], 18.0)
    assert np.isclose(S[0, 0], 45.0)
    assert np.isclose(np.trace(S), 90.0)
    return 72.0


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap15.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_spectral()
    verify_worked_example_1()
    verify_section_2_rayleigh_sylvester()
    chk1_val = verify_checkpoint_1()
    verify_worked_example_2()
    verify_section_3_codewalk()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap15-chk-rayleigh-inercia": chk1_val,
        "cap15-ex-01": ex01_val,
        "cap15-ex-02": ex02_val,
        "cap15-ex-03": ex03_val,
        "cap15-ex-05": ex05_val,
    })
    print("cap15_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
