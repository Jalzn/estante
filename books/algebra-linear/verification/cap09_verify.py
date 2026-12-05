"""Verificacao computacional de todos os exemplos, tabelas, checkpoints e exercicios do cap09.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def inner_c(u, v):
    """Produto interno canonico em C^n na convencao matematica: linear na 1a, antilinear na 2a."""
    u = np.asarray(u, dtype=np.complex128)
    v = np.asarray(v, dtype=np.complex128)
    return complex(np.vdot(v, u))


def poly_l2_inner(p_coeffs, q_coeffs, a=-1.0, b=1.0):
    """Produto interno L^2 em [a, b] para polinomios dados em potencias crescentes [c0, c1, ...]."""
    p = np.asarray(p_coeffs, dtype=float)
    q = np.asarray(q_coeffs, dtype=float)
    prod = np.convolve(p, q)
    total = 0.0
    for deg, coef in enumerate(prod):
        total += coef * (b ** (deg + 1) - a ** (deg + 1)) / (deg + 1)
    return float(total)


def verify_worked_example_9_1():
    """Exemplo 9.1: Produto interno em C^2 e produto L^2 em P_2(R)."""
    u = np.array([1.0 + 1.0j, 2.0 + 0.0j])
    v = np.array([1.0j, 1.0 - 1.0j])

    uv = inner_c(u, v)
    vu = inner_c(v, u)
    # <u, v> = (1+i)(-i) + 2(1+i) = (1 - i) + (2 + 2i) = 3 + i
    assert np.isclose(uv, 3.0 + 1.0j)
    assert np.isclose(vu, np.conj(uv))
    assert np.isclose(vu, 3.0 - 1.0j)

    norm_u = math.sqrt(inner_c(u, u).real)
    norm_v = math.sqrt(inner_c(v, v).real)
    assert np.isclose(norm_u, math.sqrt(6.0))
    assert np.isclose(norm_v, math.sqrt(3.0))

    # Cauchy-Schwarz: |<u, v>| = sqrt(10) <= sqrt(18) = 3*sqrt(2)
    assert abs(uv) < norm_u * norm_v
    assert np.isclose(abs(uv), math.sqrt(10.0))
    assert np.isclose(norm_u * norm_v, 3.0 * math.sqrt(2.0))

    # Sesquilinearidade: <2i u, (1+i) v> = (2i) * conj(1+i) * <u, v> = 2i(1-i)(3+i) = (2+2i)(3+i) = 4+8i
    alpha = 2.0j
    beta = 1.0 + 1.0j
    lhs = inner_c(alpha * u, beta * v)
    rhs = alpha * np.conj(beta) * uv
    assert np.isclose(lhs, rhs)
    assert np.isclose(lhs, 4.0 + 8.0j)

    # Parte B: L^2([-1, 1]) em P_2(R)
    p1 = [1.0]
    pt = [0.0, 1.0]
    pt2 = [0.0, 0.0, 1.0]
    assert np.isclose(poly_l2_inner(p1, p1), 2.0)
    assert np.isclose(poly_l2_inner(p1, pt), 0.0)
    assert np.isclose(poly_l2_inner(p1, pt2), 2.0 / 3.0)
    assert np.isclose(poly_l2_inner(pt, pt2), 0.0)

    c = poly_l2_inner(pt2, p1) / poly_l2_inner(p1, p1)
    assert np.isclose(c, 1.0 / 3.0)
    q = [-c, 0.0, 1.0]  # t^2 - 1/3
    assert np.isclose(poly_l2_inner(q, p1), 0.0)
    assert np.isclose(poly_l2_inner(q, pt), 0.0)
    assert np.isclose(poly_l2_inner(q, q), 8.0 / 45.0)
    print("[OK] verify_worked_example_9_1")


def verify_table_parallelogram_law():
    """Tabela 9.1: Lei do Paralelogramo em R^2 para normas L2, L1 e L_inf."""
    u = np.array([1.0, 0.0])
    v = np.array([0.0, 1.0])

    # L2
    lhs_2 = np.linalg.norm(u + v, 2) ** 2 + np.linalg.norm(u - v, 2) ** 2
    rhs_2 = 2 * (np.linalg.norm(u, 2) ** 2 + np.linalg.norm(v, 2) ** 2)
    assert np.isclose(lhs_2, 4.0) and np.isclose(rhs_2, 4.0)

    # L1: ||u+v||_1 = 2, ||u-v||_1 = 2 => lhs = 8; rhs = 2(1 + 1) = 4
    lhs_1 = np.linalg.norm(u + v, 1) ** 2 + np.linalg.norm(u - v, 1) ** 2
    rhs_1 = 2 * (np.linalg.norm(u, 1) ** 2 + np.linalg.norm(v, 1) ** 2)
    assert np.isclose(lhs_1, 8.0) and np.isclose(rhs_1, 4.0)
    assert not np.isclose(lhs_1, rhs_1)

    # L_inf: ||u+v||_inf = 1, ||u-v||_inf = 1 => lhs = 2; rhs = 2(1 + 1) = 4
    lhs_inf = np.linalg.norm(u + v, np.inf) ** 2 + np.linalg.norm(u - v, np.inf) ** 2
    rhs_inf = 2 * (np.linalg.norm(u, np.inf) ** 2 + np.linalg.norm(v, np.inf) ** 2)
    assert np.isclose(lhs_inf, 2.0) and np.isclose(rhs_inf, 4.0)
    assert not np.isclose(lhs_inf, rhs_inf)
    print("[OK] verify_table_parallelogram_law")


def verify_checkpoint_weighted_norm():
    """Checkpoint 9.1: Norma ponderada sqrt(2 x1^2 + 5 x2^2) satisfaz a Lei do Paralelogramo."""
    W = np.diag([2.0, 5.0])

    def norm_w(x):
        return math.sqrt(float(x.T @ W @ x))

    rng = np.random.default_rng(42)
    for _ in range(10):
        u = rng.normal(size=2)
        v = rng.normal(size=2)
        lhs = norm_w(u + v) ** 2 + norm_w(u - v) ** 2
        rhs = 2.0 * (norm_w(u) ** 2 + norm_w(v) ** 2)
        assert np.isclose(lhs, rhs)
    print("[OK] verify_checkpoint_weighted_norm")


def verify_worked_example_9_2():
    """Exemplo 9.2: Ajuste de reta por minimos quadrados via equacoes normais."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    b = np.array([1.0, 2.0, 2.0, 4.0])
    A = np.column_stack([np.ones_like(t), t])

    AtA = A.T @ A
    Atb = A.T @ b
    assert np.allclose(AtA, np.array([[4.0, 6.0], [6.0, 14.0]]))
    assert np.allclose(Atb, np.array([9.0, 18.0]))

    x_hat = np.linalg.solve(AtA, Atb)
    assert np.allclose(x_hat, np.array([0.9, 0.9]))

    p = A @ x_hat
    e = b - p
    assert np.allclose(p, np.array([0.9, 1.8, 2.7, 3.6]))
    assert np.allclose(e, np.array([0.1, 0.2, -0.7, 0.4]))
    assert np.allclose(A.T @ e, np.zeros(2))

    # Pitagoras: ||b||^2 = ||p||^2 + ||e||^2
    b_sq = float(b @ b)
    p_sq = float(p @ p)
    e_sq = float(e @ e)
    assert np.isclose(b_sq, 25.0)
    assert np.isclose(p_sq, 24.3)
    assert np.isclose(e_sq, 0.7)
    assert np.isclose(b_sq, p_sq + e_sq)
    assert np.isclose(math.sqrt(e_sq), math.sqrt(0.7))

    # Matriz de projecao P = A (A^T A)^{-1} A^T
    P = A @ np.linalg.inv(AtA) @ A.T
    assert np.allclose(P @ P, P)
    assert np.allclose(P.T, P)
    assert np.allclose(P @ b, p)
    print("[OK] verify_worked_example_9_2")


def verify_checkpoint_oblique_projection():
    """Checkpoint 9.2: Matriz idempotente nao simetrica e projecao obliqua."""
    P = np.array([[1.0, 1.0], [0.0, 0.0]])
    assert np.allclose(P @ P, P)
    assert not np.allclose(P.T, P)
    # Imagem gerada por [1, 0]^T; nucleo gerado por [1, -1]^T (nao ortogonais!)
    u_im = np.array([1.0, 0.0])
    u_ker = np.array([1.0, -1.0])
    assert np.allclose(P @ u_im, u_im)
    assert np.allclose(P @ u_ker, np.zeros(2))
    assert np.isclose(float(u_im @ u_ker), 1.0)
    # Distancia de v = [0, 1]^T a Pv = [1, 0]^T e sqrt(2), maior que distancia a [0, 0]^T que e 1
    v = np.array([0.0, 1.0])
    assert np.isclose(np.linalg.norm(v - P @ v), math.sqrt(2.0))
    assert np.linalg.norm(v - np.zeros(2)) == 1.0
    print("[OK] verify_checkpoint_oblique_projection")


def verify_exercises_cap09():
    """Exercicios 1, 2, 3 e 4 do cap09."""
    # Ex 1 (warmup): produto interno ponderado em C^2: <u, v>_W = 3 u1 conj(v1) + 2 u2 conj(v2)
    W = np.diag([3.0, 2.0])
    u = np.array([1.0 - 1.0j, 2.0j])
    v = np.array([2.0, 1.0 + 1.0j])
    uv = complex(np.vdot(v, W @ u))
    # 3*(1-i)*2 + 2*(2i)*(1-i) = 6 - 6i + 4i + 4 = 10 - 2i
    assert np.isclose(uv, 10.0 - 2.0j)
    norm_u_sq = float(np.vdot(u, W @ u).real)  # 3*2 + 2*4 = 14
    norm_v_sq = float(np.vdot(v, W @ v).real)  # 3*4 + 2*2 = 16
    assert np.isclose(norm_u_sq, 14.0)
    assert np.isclose(norm_v_sq, 16.0)
    assert np.isclose(abs(uv) ** 2, 104.0)
    assert abs(uv) ** 2 < norm_u_sq * norm_v_sq  # 104 < 224

    # Ex 2 (fading): projecao de b = [2, 1, 3]^T sobre U = span([1, 1, 0]^T, [0, 1, 1]^T)
    A2 = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    b2 = np.array([2.0, 1.0, 3.0])
    AtA2 = A2.T @ A2  # [[2, 1], [1, 2]]
    Atb2 = A2.T @ b2  # [3, 4]
    x2 = np.linalg.solve(AtA2, Atb2)  # [2/3, 5/3]
    p2 = A2 @ x2  # [2/3, 7/3, 5/3]
    e2 = b2 - p2  # [4/3, -4/3, 4/3]
    assert np.allclose(AtA2, np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert np.allclose(Atb2, np.array([3.0, 4.0]))
    assert np.allclose(x2, np.array([2.0 / 3.0, 5.0 / 3.0]))
    assert np.allclose(p2, np.array([2.0 / 3.0, 7.0 / 3.0, 5.0 / 3.0]))
    assert np.allclose(e2, np.array([4.0 / 3.0, -4.0 / 3.0, 4.0 / 3.0]))
    assert np.allclose(A2.T @ e2, np.zeros(2))
    assert np.isclose(np.linalg.norm(e2), 4.0 / math.sqrt(3.0))

    # Ex 3 (proof): identidade de polarizacao complexa verificada numericamente
    rng = np.random.default_rng(123)
    for _ in range(5):
        z1 = rng.normal(size=3) + 1j * rng.normal(size=3)
        z2 = rng.normal(size=3) + 1j * rng.normal(size=3)
        pol = 0.25 * (
            np.linalg.norm(z1 + z2) ** 2
            - np.linalg.norm(z1 - z2) ** 2
            + 1j * np.linalg.norm(z1 + 1j * z2) ** 2
            - 1j * np.linalg.norm(z1 - 1j * z2) ** 2
        )
        assert np.isclose(pol, inner_c(z1, z2))

    # Ex 4 (interleaved): 4 subespacos + minimos quadrados
    A4 = np.array([[1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [1.0, -1.0]])
    b4 = np.array([4.0, 0.0, 2.0, 2.0])
    AtA4 = A4.T @ A4  # diag(4, 4)
    Atb4 = A4.T @ b4  # [8, 4]
    x4 = np.linalg.solve(AtA4, Atb4)  # [2, 1]
    p4 = A4 @ x4  # [3, 1, 3, 1]
    e4 = b4 - p4  # [1, -1, -1, 1]
    assert np.allclose(AtA4, np.diag([4.0, 4.0]))
    assert np.allclose(Atb4, np.array([8.0, 4.0]))
    assert np.allclose(x4, np.array([2.0, 1.0]))
    assert np.allclose(p4, np.array([3.0, 1.0, 3.0, 1.0]))
    assert np.allclose(e4, np.array([1.0, -1.0, -1.0, 1.0]))
    assert np.allclose(A4.T @ e4, np.zeros(2))
    # Base de ker(A4^T): [1, 0, -1, 0]^T e [0, 1, 0, -1]^T
    n1 = np.array([1.0, 0.0, -1.0, 0.0])
    n2 = np.array([0.0, 1.0, 0.0, -1.0])
    assert np.allclose(A4.T @ n1, np.zeros(2))
    assert np.allclose(A4.T @ n2, np.zeros(2))
    assert np.allclose(e4, n1 - n2)
    assert np.isclose(float(b4 @ b4), float(p4 @ p4) + float(e4 @ e4))
    print("[OK] verify_exercises_cap09")


if __name__ == "__main__":
    verify_worked_example_9_1()
    verify_table_parallelogram_law()
    verify_checkpoint_weighted_norm()
    verify_worked_example_9_2()
    verify_checkpoint_oblique_projection()
    verify_exercises_cap09()
    print("ALL CAP09 VERIFICATIONS PASSED.")
