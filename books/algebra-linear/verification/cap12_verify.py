from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.linalg import null_space


def verify_section_1_inner_products() -> None:
    """Valida os exemplos da Secao 1: complexo, ponderado W e L^2 em [-1, 1]."""
    # Vetor isotropico sem conjugacao em C^2 vs produto Hermitiano v^* u
    v_c = np.array([1.0, 1.0j])
    assert np.isclose(v_c @ v_c, 0.0)
    assert np.isclose(np.vdot(v_c, v_c).real, 2.0)  # v^* v = 2 > 0
    # Conjugado-linearidade no 2.o argumento: <u, i*v> = -i <u, v>
    u_c = np.array([2.0 - 1.0j, 3.0 + 2.0j])
    inner_uv = np.dot(u_c, np.conj(v_c))  # v^* u
    inner_u_iv = np.dot(u_c, np.conj(1.0j * v_c))
    assert np.isclose(inner_u_iv, -1.0j * inner_uv)

    # Produto ponderado W = diag(4, 1)
    W = np.diag([4.0, 1.0])
    u = np.array([1.0, 2.0])
    v = np.array([-1.0, 2.0])
    assert np.isclose(u @ v, 3.0)
    assert np.isclose(u @ W @ v, 0.0)

    # Produto L^2 em [-1, 1]: <1, t> = 0 e <t, t> = 2/3
    t = np.linspace(-1.0, 1.0, 20001)
    assert abs(np.trapezoid(np.ones_like(t) * t, t)) < 1e-12
    assert np.isclose(np.trapezoid(t * t, t), 2.0 / 3.0, atol=1e-7)


def verify_section_2_norms_and_parallelogram() -> None:
    """Valida Cauchy-Schwarz, equivalencia de normas e Tabela 12.1."""
    rng = np.random.default_rng(12)
    for _ in range(30):
        x = rng.normal(size=5)
        y = rng.normal(size=5)
        n1 = float(np.linalg.norm(x, ord=1))
        n2 = float(np.linalg.norm(x, ord=2))
        ninf = float(np.linalg.norm(x, ord=np.inf))
        assert ninf <= n2 + 1e-12
        assert n2 <= n1 + 1e-12
        assert n1 <= math.sqrt(len(x)) * n2 + 1e-12
        assert math.sqrt(len(x)) * n2 <= len(x) * ninf + 1e-12
        assert abs(float(x @ y)) <= n2 * float(np.linalg.norm(y, ord=2)) + 1e-12

    # Tabela 12.1: lei do paralelogramo em e1, e2
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    lhs_1 = np.linalg.norm(e1 + e2, ord=1) ** 2 + np.linalg.norm(e1 - e2, ord=1) ** 2
    rhs_1 = 2.0 * (np.linalg.norm(e1, ord=1) ** 2 + np.linalg.norm(e2, ord=1) ** 2)
    assert np.isclose(lhs_1, 8.0) and np.isclose(rhs_1, 4.0)

    lhs_2 = np.linalg.norm(e1 + e2, ord=2) ** 2 + np.linalg.norm(e1 - e2, ord=2) ** 2
    rhs_2 = 2.0 * (np.linalg.norm(e1, ord=2) ** 2 + np.linalg.norm(e2, ord=2) ** 2)
    assert np.isclose(lhs_2, 4.0) and np.isclose(rhs_2, 4.0)

    lhs_inf = np.linalg.norm(e1 + e2, ord=np.inf) ** 2 + np.linalg.norm(e1 - e2, ord=np.inf) ** 2
    rhs_inf = 2.0 * (np.linalg.norm(e1, ord=np.inf) ** 2 + np.linalg.norm(e2, ord=np.inf) ** 2)
    assert np.isclose(lhs_inf, 2.0) and np.isclose(rhs_inf, 4.0)

    # Grafico 12.1 (cap12-chart-bolas-normas): raio polar das bolas unitarias l1, l2, linf
    angles_deg = list(range(0, 181, 15))
    exp_l1 = [1.0, 0.816, 0.732, 0.707, 0.732, 0.816, 1.0, 0.816, 0.732, 0.707, 0.732, 0.816, 1.0]
    exp_l2 = [1.0] * 13
    exp_linf = [1.0, 1.035, 1.155, 1.414, 1.155, 1.035, 1.0, 1.035, 1.155, 1.414, 1.155, 1.035, 1.0]
    got_l1, got_l2, got_linf = [], [], []
    for deg in angles_deg:
        rad = math.radians(deg)
        v_dir = np.array([math.cos(rad), math.sin(rad)])
        got_l1.append(round(1.0 / float(np.linalg.norm(v_dir, ord=1)), 3))
        got_l2.append(round(1.0 / float(np.linalg.norm(v_dir, ord=2)), 3))
        got_linf.append(round(1.0 / float(np.linalg.norm(v_dir, ord=np.inf)), 3))
    assert got_l1 == exp_l1, f"l1 mismatch: {got_l1}"
    assert got_l2 == exp_l2, f"l2 mismatch: {got_l2}"
    assert got_linf == exp_linf, f"linf mismatch: {got_linf}"


def verify_checkpoint_1() -> float:
    """Valida Checkpoint 1: W = diag(4, 9), v = [2, 1]^T, <u, v>_W = 15 -> min ||u||_W = 3."""
    W = np.diag([4.0, 9.0])
    v = np.array([2.0, 1.0])
    norm_v_sq = float(v @ W @ v)
    norm_v = math.sqrt(norm_v_sq)
    assert np.isclose(norm_v_sq, 25.0)
    assert np.isclose(norm_v, 5.0)
    min_norm_u = 15.0 / norm_v
    assert np.isclose(min_norm_u, 3.0)

    u_opt = (15.0 / norm_v_sq) * v
    assert np.isclose(float(u_opt @ W @ v), 15.0)
    assert np.isclose(math.sqrt(float(u_opt @ W @ u_opt)), 3.0)

    # Traps: 15/25 = 0.6 e 15/||v||_2 = 15/sqrt(5) = 6.7082039...
    assert np.isclose(15.0 / norm_v_sq, 0.6)
    assert np.isclose(15.0 / float(np.linalg.norm(v)), 6.708203932499369)
    return min_norm_u


def verify_worked_example() -> None:
    """Valida integralmente o Exemplo 12.1 (A 2x3, Q ortogonal 3x3 e x = [3, 6, -3]^T)."""
    A = np.array([[1.0, 2.0, 2.0], [2.0, 1.0, -2.0]])
    Q = np.array([[1.0, 2.0, -2.0], [2.0, 1.0, 2.0], [2.0, -2.0, -1.0]]) / 3.0
    x = np.array([3.0, 6.0, -3.0])

    # Q e ortogonal, nao simetrica e com det = +1
    assert np.allclose(Q.T @ Q, np.eye(3))
    assert np.allclose(Q @ Q.T, np.eye(3))
    assert not np.allclose(Q, Q.T)
    assert np.isclose(np.linalg.det(Q), 1.0)

    # q1, q2 geram C(A^T); q3 gera N(A)
    assert np.allclose(A @ Q[:, 2], np.zeros(2))
    assert np.allclose(Q[:, 0], A[0] / 3.0)
    assert np.allclose(Q[:, 1], A[1] / 3.0)

    c = Q.T @ x
    assert np.allclose(c, np.array([3.0, 6.0, 3.0]))

    x_r = c[0] * Q[:, 0] + c[1] * Q[:, 1]
    x_n = c[2] * Q[:, 2]
    assert np.allclose(x_r, np.array([5.0, 4.0, -2.0]))
    assert np.allclose(x_n, np.array([-2.0, 2.0, -1.0]))
    assert np.allclose(x_r + x_n, x)
    assert np.isclose(float(x_r @ x_n), 0.0)

    # Pitagoras, Parseval e isometria
    assert np.isclose(float(x_r @ x_r), 45.0)
    assert np.isclose(float(x_n @ x_n), 9.0)
    assert np.isclose(float(x @ x), 54.0)
    assert np.isclose(float(c @ c), 54.0)
    assert np.isclose(float(np.linalg.norm(Q @ x)), float(np.linalg.norm(x)))
    assert np.allclose(A @ x, np.array([9.0, 18.0]))
    assert np.allclose(A @ x_r, np.array([9.0, 18.0]))
    assert np.allclose(A @ x_n, np.zeros(2))


def verify_codewalk_matrix() -> None:
    """Valida a matriz M (3x4, posto 2) e a decomposicao ortogonal do codewalk."""
    M = np.array([
        [1.0, 2.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, -1.0],
        [1.0, 3.0, 1.0, 0.0],
    ])
    assert np.linalg.matrix_rank(M) == 2
    row_basis = M[:2, :].T
    col_basis = M[:, :2]
    null_M = null_space(M)
    null_MT = null_space(M.T)
    assert null_M.shape == (4, 2)
    assert null_MT.shape == (3, 1)
    assert np.allclose(row_basis.T @ null_M, 0.0)
    assert np.allclose(col_basis.T @ null_MT, 0.0)


def verify_ex_01() -> float:
    """Valida Exercicio 1: W = diag(2, 1, 2), u = [2, 1, 0]^T, v = [2, 0, 2]^T."""
    W = np.diag([2.0, 1.0, 2.0])
    u = np.array([2.0, 1.0, 0.0])
    v = np.array([2.0, 0.0, 2.0])

    inner = float(u @ W @ v)
    nu = math.sqrt(float(u @ W @ u))
    nv = math.sqrt(float(v @ W @ v))
    assert np.isclose(inner, 8.0)
    assert np.isclose(nu, 3.0)
    assert np.isclose(nv, 4.0)
    assert abs(inner) < nu * nv

    diff = u - v
    summ = u + v
    ndiff_sq = float(diff @ W @ diff)
    nsumm_sq = float(summ @ W @ summ)
    ndiff = math.sqrt(ndiff_sq)
    assert np.isclose(ndiff_sq, 9.0)
    assert np.isclose(ndiff, 3.0)
    assert np.isclose(nsumm_sq, 41.0)
    assert np.isclose(nsumm_sq + ndiff_sq, 2.0 * (nu**2 + nv**2))

    # Traps: 9, sqrt(5) = 2.236068, |3-4| = 1
    assert np.isclose(float(np.linalg.norm(diff)), math.sqrt(5.0))
    assert np.isclose(abs(nu - nv), 1.0)
    return ndiff


def verify_ex_02() -> float:
    """Valida Exercicio 2: B 2x4, v = [5, 1, 3, -1]^T, ||z||_2 = 2."""
    B = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0]])
    v = np.array([5.0, 1.0, 3.0, -1.0])
    q1 = B[0] / 2.0
    q2 = B[1] / 2.0
    assert np.isclose(float(q1 @ q1), 1.0)
    assert np.isclose(float(q2 @ q2), 1.0)
    assert np.isclose(float(q1 @ q2), 0.0)

    c1 = float(q1 @ v)
    c2 = float(q2 @ v)
    assert np.isclose(c1, 4.0) and np.isclose(c2, 4.0)

    w = c1 * q1 + c2 * q2
    z = v - w
    assert np.allclose(w, np.array([4.0, 0.0, 4.0, 0.0]))
    assert np.allclose(z, np.array([1.0, 1.0, -1.0, -1.0]))
    assert np.allclose(B @ z, np.zeros(2))
    assert np.isclose(float(w @ z), 0.0)
    assert np.isclose(float(v @ v), 36.0)
    assert np.isclose(float(w @ w), 32.0)
    assert np.isclose(float(z @ z), 4.0)

    norm_z = float(np.linalg.norm(z))
    assert np.isclose(norm_z, 2.0)
    # Traps: ||z||^2 = 4, ||v|| = 6, ||w|| = sqrt(32)
    assert np.isclose(float(np.linalg.norm(v)), 6.0)
    assert np.isclose(float(np.linalg.norm(w)), math.sqrt(32.0))
    return norm_z


def verify_ex_03() -> float:
    """Valida Exercicio 3: polinomios ortogonais em [-1, 1] sob L^2 e alpha = 3/5."""
    # Integracao exata por quadratura de Gauss-Legendre de 10 pontos (exata ate grau 19)
    nodes, weights = np.polynomial.legendre.leggauss(10)

    def inner_l2(f_vals: np.ndarray, g_vals: np.ndarray) -> float:
        return float(np.sum(weights * f_vals * g_vals))

    p0 = np.ones_like(nodes)
    p1 = nodes
    p2 = nodes**2 - 1.0 / 3.0

    assert abs(inner_l2(p0, p1)) < 1e-14
    assert abs(inner_l2(p0, p2)) < 1e-14
    assert abs(inner_l2(p1, p2)) < 1e-14

    assert np.isclose(inner_l2(p0, p0), 2.0)
    assert np.isclose(inner_l2(p1, p1), 2.0 / 3.0)
    assert np.isclose(inner_l2(p2, p2), 8.0 / 45.0)

    t3 = nodes**3
    alpha = inner_l2(t3, p1) / inner_l2(p1, p1)
    assert np.isclose(alpha, 0.6)

    p3 = t3 - alpha * p1
    assert abs(inner_l2(p3, p0)) < 1e-14
    assert abs(inner_l2(p3, p1)) < 1e-14
    assert abs(inner_l2(p3, p2)) < 1e-14

    # Pitagoras: ||t^3||^2 = ||0.6 t||^2 + ||p3||^2
    norm_t3_sq = inner_l2(t3, t3)
    norm_proj_sq = inner_l2(alpha * p1, alpha * p1)
    norm_p3_sq = inner_l2(p3, p3)
    assert np.isclose(norm_t3_sq, 2.0 / 7.0)
    assert np.isclose(norm_proj_sq, 6.0 / 25.0)
    assert np.isclose(norm_p3_sq, 8.0 / 175.0)
    assert np.isclose(norm_t3_sq, norm_proj_sq + norm_p3_sq)

    # Traps: 1/3, 5/3, 2/5
    assert np.isclose(inner_l2(t3, p1), 0.4)
    assert np.isclose(inner_l2(p1, p1) / inner_l2(t3, p1), 5.0 / 3.0)
    return alpha


def verify_ex_04() -> None:
    """Valida Exercicio 4: claim_eval sobre l1 sob Q, autovetores de U e Q retangular."""
    # (i) Rotacao 45 graus nao preserva l1
    Q45 = (math.sqrt(2.0) / 2.0) * np.array([[1.0, -1.0], [1.0, 1.0]])
    x = np.array([1.0, 0.0])
    assert np.allclose(Q45.T @ Q45, np.eye(2))
    assert np.isclose(np.linalg.norm(x, ord=1), 1.0)
    assert np.isclose(np.linalg.norm(Q45 @ x, ord=1), math.sqrt(2.0))

    # (ii) Matriz unitaria: |lambda| = 1 e autovetores de autovalores distintos sao ortogonais
    R90 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=complex)
    v1 = np.array([1.0, -1.0j])
    v2 = np.array([1.0, 1.0j])
    assert np.allclose(R90.conj().T @ R90, np.eye(2))
    assert np.allclose(R90 @ v1, 1.0j * v1)
    assert np.allclose(R90 @ v2, -1.0j * v2)
    # Produto interno Hermitiano <v1, v2> = v2^* v1
    assert np.isclose(np.dot(v1, np.conj(v2)), 0.0)

    # (iii) Q retangular 2x1: Q^T Q = I_1 mas Q Q^T != I_2
    Q_rect = np.array([[1.0], [0.0]])
    assert np.allclose(Q_rect.T @ Q_rect, np.eye(1))
    assert np.allclose(Q_rect @ Q_rect.T, np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert not np.allclose(Q_rect @ Q_rect.T, np.eye(2))


def verify_ex_05() -> float:
    """Valida Exercicio 5: compatibilidade (beta = 3), solucao de norma minima e C^2."""
    A = np.array([
        [1.0, 0.0, 1.0],
        [2.0, 1.0, 3.0],
        [-1.0, 2.0, 1.0],
    ])
    assert np.linalg.matrix_rank(A) == 2

    n_vec = np.array([1.0, 1.0, -1.0])
    y_vec = np.array([5.0, -2.0, 1.0])
    assert np.allclose(A @ n_vec, np.zeros(3))
    assert np.allclose(A.T @ y_vec, np.zeros(3))

    # (a) y^T b = 5(1) - 2(4) + beta = 0 -> beta = 3
    beta = -(y_vec[0] * 1.0 + y_vec[1] * 4.0) / y_vec[2]
    assert np.isclose(beta, 3.0)
    b = np.array([1.0, 4.0, beta])
    assert np.isclose(float(y_vec @ b), 0.0)

    # (b)-(c) Solucao particular x_p = [1, 2, 0]^T e solucao de norma minima x_r = [0, 1, 1]^T
    x_p = np.array([1.0, 2.0, 0.0])
    assert np.allclose(A @ x_p, b)
    t_opt = -float(x_p @ n_vec) / float(n_vec @ n_vec)
    assert np.isclose(t_opt, -1.0)
    x_r = x_p + t_opt * n_vec
    assert np.allclose(x_r, np.array([0.0, 1.0, 1.0]))
    assert np.allclose(A @ x_r, b)
    assert np.isclose(float(x_r @ n_vec), 0.0)
    assert np.isclose(float(x_r @ x_r), 2.0)
    assert np.isclose(float(x_p @ x_p), 5.0)
    # Confere contra pseudoinversa (minima norma)
    x_pinv = np.linalg.pinv(A) @ b
    assert np.allclose(x_r, x_pinv)

    # (d) B = [1, i] em C^{1x2}
    B = np.array([[1.0, 1.0j]])
    assert np.allclose(B @ B.T, np.zeros((1, 1)))
    assert np.allclose(B @ B.conj().T, np.array([[2.0]]))
    gen_N = np.array([1.0, 1.0j])
    gen_CBstar = np.array([1.0, -1.0j])
    assert np.isclose(np.dot(gen_N, np.conj(gen_CBstar)), 0.0)

    # Traps para beta: -3 (sinal), 5 (usou N(A) em vez de N(A^T)), -5 (y2 = +2y3)
    assert np.isclose(-beta, -3.0)
    beta_wrong_null = -(n_vec[0] * 1.0 + n_vec[1] * 4.0) / n_vec[2]
    assert np.isclose(beta_wrong_null, 5.0)
    y_wrong_sign = np.array([-3.0, 2.0, 1.0])
    beta_wrong_y2 = -(y_wrong_sign[0] * 1.0 + y_wrong_sign[1] * 4.0) / y_wrong_sign[2]
    assert np.isclose(beta_wrong_y2, -5.0)
    return beta


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap12.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_inner_products()
    verify_section_2_norms_and_parallelogram()
    chk1_val = verify_checkpoint_1()
    verify_worked_example()
    verify_codewalk_matrix()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap12-chk-cauchy-ponderado": chk1_val,
        "cap12-ex-01": ex01_val,
        "cap12-ex-02": ex02_val,
        "cap12-ex-03": ex03_val,
        "cap12-ex-05": ex05_val,
    })
    print("cap12_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
