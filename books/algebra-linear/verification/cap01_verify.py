from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np


def verify_grade_r2() -> None:
    """Valida a grade geometrica u = (2, 1)^T, v = (-1, 2)^T e o pitfall da norma."""
    u = np.array([2.0, 1.0])
    v = np.array([-1.0, 2.0])
    w = 2.0 * u + 1.0 * v
    assert np.allclose(w, np.array([3.0, 4.0]))

    # Ortogonalidade e normas
    assert math.isclose(float(np.dot(u, v)), 0.0, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(u)), math.sqrt(5.0), rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(v)), math.sqrt(5.0), rel_tol=1e-12)

    # Pitfall: ||u + v||_2 != ||u||_2 + ||v||_2
    sum_norm = float(np.linalg.norm(u + v))
    norm_sum = float(np.linalg.norm(u) + np.linalg.norm(v))
    assert math.isclose(sum_norm, math.sqrt(10.0), rel_tol=1e-12)
    assert math.isclose(norm_sum, 2.0 * math.sqrt(5.0), rel_tol=1e-12)
    assert sum_norm < norm_sum

    # Caso colinear da abertura: (4, 2)^T = 2u
    v_colinear = np.array([4.0, 2.0])
    assert np.allclose(v_colinear, 2.0 * u)


def verify_chk_ortogonalidade() -> float:
    """Valida cap01-chk-ortogonalidade: p = (3, alpha, -1)^T perp q = (2, -1, 4)^T."""
    q = np.array([2.0, -1.0, 4.0])
    alpha = (3.0 * q[0] + (-1.0) * q[2]) / (-q[1])
    p = np.array([3.0, alpha, -1.0])
    assert math.isclose(alpha, 2.0, abs_tol=1e-12)
    assert math.isclose(float(np.dot(p, q)), 0.0, abs_tol=1e-12)

    # Verifica traps declarados (-2 e 10 nao zeram o produto escalar)
    for trap_val in (-2.0, 10.0):
        p_trap = np.array([3.0, trap_val, -1.0])
        assert not math.isclose(float(np.dot(p_trap, q)), 0.0, abs_tol=1e-6)
    return alpha


def verify_worked_example() -> None:
    """Valida cap01-we-malha: malha de 3 sensores com a1, a2 e b."""
    a1 = np.array([1.0, 2.0, -1.0])
    a2 = np.array([2.0, -1.0, 0.0])
    b = np.array([5.0, 0.0, -1.0])

    assert math.isclose(float(np.dot(a1, a2)), 0.0, abs_tol=1e-12)
    assert math.isclose(float(np.dot(a1, a1)), 6.0, abs_tol=1e-12)
    assert math.isclose(float(np.dot(a2, a2)), 5.0, abs_tol=1e-12)

    c1 = float(np.dot(a1, b) / np.dot(a1, a1))
    c2 = float(np.dot(a2, b) / np.dot(a2, a2))
    assert math.isclose(c1, 1.0, abs_tol=1e-12)
    assert math.isclose(c2, 2.0, abs_tol=1e-12)
    assert np.allclose(c1 * a1 + c2 * a2, b)

    norm_b = float(np.linalg.norm(b))
    norm_a1 = float(np.linalg.norm(a1))
    assert math.isclose(norm_b, math.sqrt(26.0), rel_tol=1e-12)

    cos_theta = float(np.dot(a1, b) / (norm_a1 * norm_b))
    expected_cos = math.sqrt(3.0 / 13.0)
    assert math.isclose(cos_theta, expected_cos, rel_tol=1e-12)
    assert math.isclose(cos_theta, 0.48038446141526137, abs_tol=1e-9)

    theta_deg = math.degrees(math.acos(cos_theta))
    assert math.isclose(theta_deg, 61.28948519640207, abs_tol=1e-6)
    assert abs(float(np.dot(a1, b))) <= norm_a1 * norm_b + 1e-12


def verify_ex_01() -> float:
    """Valida cap01-ex-01: z = 2x - y, ||x||_2 e x^T y."""
    x = np.array([3.0, -2.0, 6.0])
    y = np.array([1.0, 4.0, -2.0])
    z = 2.0 * x - y
    assert np.allclose(z, np.array([5.0, -8.0, 14.0]))

    norm_x = float(np.linalg.norm(x))
    assert math.isclose(norm_x, 7.0, abs_tol=1e-12)

    dot_xy = float(np.dot(x, y))
    assert math.isclose(dot_xy, -17.0, abs_tol=1e-12)

    norm_y = float(np.linalg.norm(y))
    assert math.isclose(norm_y, math.sqrt(21.0), rel_tol=1e-12)
    assert abs(dot_xy) <= norm_x * norm_y

    # Traps: 3 - 8 + 12 = 7; -(dot) = 17; |3| + |-8| + |-12| = 23
    assert math.isclose(3.0 - 8.0 + 12.0, 7.0, abs_tol=1e-12)
    assert math.isclose(-dot_xy, 17.0, abs_tol=1e-12)
    assert math.isclose(float(np.sum(np.abs(x * y))), 23.0, abs_tol=1e-12)
    return dot_xy


def verify_ex_02() -> float:
    """Valida cap01-ex-02: pertinencia ao span de v1 = (1, 2, 1)^T e v2 = (-1, 1, 2)^T."""
    v1 = np.array([1.0, 2.0, 1.0])
    v2 = np.array([-1.0, 1.0, 2.0])

    # Confirma que nao sao ortogonais
    assert math.isclose(float(np.dot(v1, v2)), 3.0, abs_tol=1e-12)

    # Sistema nas 2 primeiras coordenadas
    A_top = np.array([[1.0, -1.0], [2.0, 1.0]])
    b_top = np.array([1.0, 8.0])
    c1, c2 = np.linalg.solve(A_top, b_top)
    assert math.isclose(float(c1), 3.0, abs_tol=1e-12)
    assert math.isclose(float(c2), 2.0, abs_tol=1e-12)

    beta = float(c1 * v1[2] + c2 * v2[2])
    assert math.isclose(beta, 7.0, abs_tol=1e-12)
    assert np.allclose(c1 * v1 + c2 * v2, np.array([1.0, 8.0, 7.0]))

    # Traps: trocar c1 e c2 na 3a eq -> 2*1 + 3*2 = 8; c1 + c2 = 5; sinal errado em c2 -> 3 + 2*(-2) = -1
    assert math.isclose(float(c2 * v1[2] + c1 * v2[2]), 8.0, abs_tol=1e-12)
    assert math.isclose(float(c1 + c2), 5.0, abs_tol=1e-12)
    assert math.isclose(float(c1 * v1[2] + (-c2) * v2[2]), -1.0, abs_tol=1e-12)
    return beta


def verify_ex_03() -> None:
    """Valida cap01-ex-03: modos ortogonais em R^4, Pitagoras e ruido fora do span."""
    s1 = np.array([1.0, 1.0, 1.0, 1.0])
    s2 = np.array([1.0, -1.0, 1.0, -1.0])
    b = np.array([6.0, 2.0, 6.0, 2.0])
    b_tilde = np.array([6.0, 2.0, 6.0, 4.0])

    # (a) Ortogonalidade e vetores unitarios
    assert math.isclose(float(np.dot(s1, s2)), 0.0, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(s1)), 2.0, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(s2)), 2.0, abs_tol=1e-12)
    s1_hat = s1 / np.linalg.norm(s1)
    s2_hat = s2 / np.linalg.norm(s2)
    assert math.isclose(float(np.linalg.norm(s1_hat)), 1.0, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(s2_hat)), 1.0, abs_tol=1e-12)

    # (b) Decomposicao exata e Pitagoras
    c1 = float(np.dot(s1, b) / np.dot(s1, s1))
    c2 = float(np.dot(s2, b) / np.dot(s2, s2))
    assert math.isclose(c1, 4.0, abs_tol=1e-12)
    assert math.isclose(c2, 2.0, abs_tol=1e-12)
    assert np.allclose(c1 * s1 + c2 * s2, b)

    lhs = float(np.dot(b, b))
    rhs = float(np.dot(c1 * s1, c1 * s1) + np.dot(c2 * s2, c2 * s2))
    assert math.isclose(lhs, 80.0, abs_tol=1e-12)
    assert math.isclose(rhs, 80.0, abs_tol=1e-12)

    # (c) b_tilde nao esta no span e angulo com s1
    S = np.column_stack([s1, s2])
    coeffs_ls, _, _, _ = np.linalg.lstsq(S, b_tilde, rcond=None)
    proj = S @ coeffs_ls
    residual = b_tilde - proj
    assert np.allclose(coeffs_ls, np.array([4.5, 1.5]))
    assert np.allclose(proj, np.array([6.0, 3.0, 6.0, 3.0]))
    assert np.allclose(residual, np.array([0.0, -1.0, 0.0, 1.0]))
    assert float(np.linalg.norm(residual)) > 1.0  # fora do span
    assert math.isclose(float(np.dot(residual, s1)), 0.0, abs_tol=1e-12)
    assert math.isclose(float(np.dot(residual, s2)), 0.0, abs_tol=1e-12)

    cos_theta = float(np.dot(s1, b_tilde) / (np.linalg.norm(s1) * np.linalg.norm(b_tilde)))
    expected_cos = 9.0 / (2.0 * math.sqrt(23.0))
    assert math.isclose(cos_theta, expected_cos, rel_tol=1e-12)
    assert math.isclose(cos_theta, 0.9383148632568478, abs_tol=1e-9)
    theta_deg = math.degrees(math.acos(cos_theta))
    assert math.isclose(theta_deg, 20.229541540394703, abs_tol=1e-6)


def verify_ex_04() -> None:
    """Valida cap01-ex-04: identidade do paralelogramo e polarizacao em R^n."""
    rng = np.random.default_rng(42)
    for dim in (2, 3, 5, 12):
        for _ in range(10):
            u = rng.normal(size=dim)
            v = rng.normal(size=dim)
            n_sum_sq = float(np.dot(u + v, u + v))
            n_diff_sq = float(np.dot(u - v, u - v))
            n_u_sq = float(np.dot(u, u))
            n_v_sq = float(np.dot(v, v))
            assert math.isclose(n_sum_sq + n_diff_sq, 2.0 * (n_u_sq + n_v_sq), rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(0.25 * (n_sum_sq - n_diff_sq), float(np.dot(u, v)), rel_tol=1e-12, abs_tol=1e-12)

    # Sanity check do gabarito: u = (2, 1)^T, v = (-1, 2)^T
    u0 = np.array([2.0, 1.0])
    v0 = np.array([-1.0, 2.0])
    assert math.isclose(float(np.linalg.norm(u0 + v0)), math.sqrt(10.0), rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(u0 - v0)), math.sqrt(10.0), rel_tol=1e-12)


def verify_ex_05() -> None:
    """Valida cap01-ex-05: contraexemplo para u^T w = v^T w e ||u|| = ||v||."""
    w = np.array([1.0, 0.0])
    u = np.array([3.0, 4.0])
    v = np.array([3.0, -4.0])

    assert float(np.linalg.norm(w)) > 0.0
    assert float(np.linalg.norm(u)) > 0.0
    assert float(np.linalg.norm(v)) > 0.0
    assert math.isclose(float(np.dot(u, w)), 3.0, abs_tol=1e-12)
    assert math.isclose(float(np.dot(v, w)), 3.0, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(u)), 5.0, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(v)), 5.0, abs_tol=1e-12)
    assert not np.allclose(u, v)
    assert math.isclose(float(np.dot(u - v, w)), 0.0, abs_tol=1e-12)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Confere todos os numeric_check injetados via ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed: Any = json.loads(raw)
    if isinstance(parsed, dict):
        items = [{"blockId": k, **v} for k, v in parsed.items() if isinstance(v, dict)]
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("Formato inesperado em ESTANTE_NUMERIC_CHECKS_JSON")

    for item in items:
        bid = item.get("blockId") or item.get("id")
        if bid in computed_by_block_id:
            expected = float(item["expected"])
            tol = float(item.get("tol_abs") or 1e-9)
            assert abs(computed_by_block_id[bid] - expected) <= max(tol, 1e-9), (
                f"Divergencia em {bid}: calculado={computed_by_block_id[bid]} vs expected={expected}"
            )


def main() -> None:
    verify_grade_r2()
    chk_alpha = verify_chk_ortogonalidade()
    verify_worked_example()
    ex01_dot = verify_ex_01()
    ex02_beta = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap01-chk-ortogonalidade": chk_alpha,
            "cap01-ex-01": ex01_dot,
            "cap01-ex-02": ex02_beta,
        }
    )
    print("cap01_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
