"""Verificacao computacional de todos os exemplos, tabelas, checkpoints e exercicios do cap11.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def poly_l2_inner(p, q):
    """Produto interno L^2 em [-1, 1] para polinomios em potencias crescentes [c0, c1, ...]."""
    prod = np.convolve(np.asarray(p, dtype=float), np.asarray(q, dtype=float))
    return float(
        sum(c * (1.0 - (-1.0) ** (d + 1)) / (d + 1) for d, c in enumerate(prod))
    )


def verify_worked_example_11_1():
    """Exemplo 11.1: Representante de Riesz de phi(p) = p(1) em P_2(R) com L^2([-1, 1])."""
    # Base ortonormal de Legendre em P_2(R)
    e0 = np.array([1.0 / math.sqrt(2.0), 0.0, 0.0])
    e1 = np.array([0.0, math.sqrt(3.0 / 2.0), 0.0])
    e2 = np.array([-math.sqrt(5.0 / 8.0), 0.0, 3.0 * math.sqrt(5.0 / 8.0)])

    # phi(p) = p(1)
    phi_e0 = float(np.sum(e0))
    phi_e1 = float(np.sum(e1))
    phi_e2 = float(np.sum(e2))
    assert np.isclose(phi_e0, 1.0 / math.sqrt(2.0))
    assert np.isclose(phi_e1, math.sqrt(3.0 / 2.0))
    assert np.isclose(phi_e2, math.sqrt(5.0 / 2.0))

    # v(t) = phi(e0) e0 + phi(e1) e1 + phi(e2) e2 = -3/4 + (3/2) t + (15/4) t^2
    v = phi_e0 * e0 + phi_e1 * e1 + phi_e2 * e2
    v_exp = np.array([-0.75, 1.5, 3.75])
    assert np.allclose(v, v_exp)

    # Teste para p(t) = 2 - t + 4t^2 => p(1) = 5
    p = np.array([2.0, -1.0, 4.0])
    assert np.isclose(poly_l2_inner(p, v), 5.0)
    assert np.isclose(float(np.sum(p)), 5.0)

    # Norma ||v||^2 = 1/2 + 3/2 + 5/2 = 9/2 => ||v|| = 3/sqrt(2)
    assert np.isclose(poly_l2_inner(v, v), 4.5)
    assert np.isclose(math.sqrt(poly_l2_inner(v, v)), 3.0 / math.sqrt(2.0))
    print("[OK] verify_worked_example_11_1")


def verify_pitfall_non_orthonormal_basis():
    """Armadilha 11.1: Em base nao ortonormal, [T*]_B != ([T]_B)^T."""
    # Operador T(x1, x2) = (x1 + 2 x2, 0) na base canonica E
    A_E = np.array([[1.0, 2.0], [0.0, 0.0]])
    # Base nao ortonormal B = ([1, 0]^T, [1, 1]^T)
    P = np.array([[1.0, 1.0], [0.0, 1.0]])
    P_inv = np.linalg.inv(P)

    # Matriz de T na base B: [T]_B = P^{-1} A_E P
    T_B = P_inv @ A_E @ P
    assert np.allclose(T_B, np.array([[1.0, 3.0], [0.0, 0.0]]))

    # Adjunto T* na base canonica tem matriz A_E^T
    Tstar_E = A_E.T
    # Matriz de T* na base B: [T*]_B = P^{-1} A_E^T P
    Tstar_B = P_inv @ Tstar_E @ P
    # Matriz de Gram G = P^T P = [[1, 1], [1, 2]]
    G = P.T @ P
    assert np.allclose(G, np.array([[1.0, 1.0], [1.0, 2.0]]))
    assert np.allclose(Tstar_B, np.linalg.inv(G) @ T_B.T @ G)
    assert np.allclose(Tstar_B, np.array([[-1.0, -1.0], [2.0, 2.0]]))
    assert not np.allclose(Tstar_B, T_B.T)
    print("[OK] verify_pitfall_non_orthonormal_basis")


def verify_table_normal_eq_vs_qr():
    """Tabela 11.1 e Checkpoint 11.2: Equacoes normais vs. QR na matriz de Lauchli."""
    b = np.array([1.0, 1.0, 1.0, 1.0], dtype=float)

    # Solucao exata analitica: por simetria x1 = x2 = x3 = c;
    # min (3c - 1)^2 + 3(eps*c - 1)^2 => 6(3c - 1) + 6 eps (eps c - 1) = 0
    # => c = (1 + eps) / (3 + eps^2)
    def solve_case(eps):
        A = np.array(
            [
                [1.0, 1.0, 1.0],
                [eps, 0.0, 0.0],
                [0.0, eps, 0.0],
                [0.0, 0.0, eps],
            ],
            dtype=float,
        )
        c_exact = (1.0 + eps) / (3.0 + eps ** 2)
        x_exact = np.array([c_exact, c_exact, c_exact], dtype=float)

        Q, R = np.linalg.qr(A, mode="reduced")
        x_qr = np.linalg.solve(R, Q.T @ b)
        err_qr = float(np.linalg.norm(x_qr - x_exact) / np.linalg.norm(x_exact))

        AtA = A.T @ A
        singular_ata = bool(np.array_equal(AtA, np.ones((3, 3), dtype=float)))
        if singular_ata:
            err_ne = float("inf")
        else:
            x_ne = np.linalg.solve(AtA, A.T @ b)
            err_ne = float(np.linalg.norm(x_ne - x_exact) / np.linalg.norm(x_exact))
        return err_qr, err_ne, singular_ata

    err4_qr, err4_ne, sing4 = solve_case(1e-4)
    err6_qr, err6_ne, sing6 = solve_case(1e-6)
    err7_qr, err7_ne, sing7 = solve_case(1e-7)
    err8_qr, err8_ne, sing8 = solve_case(1e-8)

    assert not sing4 and not sing6 and not sing7
    # Em float64, 1 + 1e-16 == 1.0, logo AtA colapsa para a matriz de uns em eps = 1e-8
    assert sing8 and math.isinf(err8_ne)

    # QR mantem erro relativo ~ kappa(A) * eps_maq; equacoes normais sofrem ~ kappa(A)^2 * eps_maq
    assert err4_qr < 1e-11 and err4_ne > 1e-9
    assert err6_qr < 1e-9 and err6_ne > 1e-6
    assert err7_qr < 1e-8 and err7_ne > 1e-2
    assert err8_qr < 1e-7

    print(
        "  Lauchli QR vs NE: 1e-4=({:.2e}, {:.2e}), 1e-6=({:.2e}, {:.2e}), "
        "1e-7=({:.2e}, {:.2e}), 1e-8=({:.2e}, singular)".format(
            err4_qr, err4_ne, err6_qr, err6_ne, err7_qr, err7_ne, err8_qr
        )
    )
    print("[OK] verify_table_normal_eq_vs_qr")


def verify_worked_example_11_2():
    """Exemplo 11.2: Melhor aproximacao quadratica de f(t) = |t| em L^2([-1, 1]) via Legendre."""
    # Polinomios de Legendre: P0 = 1, P1 = t, P2 = (3t^2 - 1)/2
    P0 = np.array([1.0, 0.0, 0.0])
    P1 = np.array([0.0, 1.0, 0.0])
    P2 = np.array([-0.5, 0.0, 1.5])

    assert np.isclose(poly_l2_inner(P0, P0), 2.0)
    assert np.isclose(poly_l2_inner(P1, P1), 2.0 / 3.0)
    assert np.isclose(poly_l2_inner(P2, P2), 2.0 / 5.0)

    # Quadratura numerica de alta precisao em [-1, 0] e [0, 1] (exata para |t|*polinomio)
    def ip_abs_t(poly_coeffs):
        # Em [0, 1], |t| = t; em [-1, 0], |t| = -t
        p = np.asarray(poly_coeffs, dtype=float)
        # Integral de 0 a 1 de t * p(t) + integral de -1 a 0 de (-t) * p(t)
        total = 0.0
        for d, coef in enumerate(p):
            # [0, 1]: t^(d+1) -> 1 / (d + 2)
            # [-1, 0]: -t^(d+1) -> - (0 - (-1)^(d+2)) / (d + 2) = (-1)^d / (d + 2)
            total += coef * (1.0 + (-1.0) ** d) / (d + 2)
        return float(total)

    ip0 = ip_abs_t(P0)
    ip1 = ip_abs_t(P1)
    ip2 = ip_abs_t(P2)
    assert np.isclose(ip0, 1.0)
    assert np.isclose(ip1, 0.0)
    assert np.isclose(ip2, 0.25)

    c0 = ip0 / poly_l2_inner(P0, P0)  # 1/2
    c1 = ip1 / poly_l2_inner(P1, P1)  # 0
    c2 = ip2 / poly_l2_inner(P2, P2)  # 5/8
    assert np.isclose(c0, 0.5)
    assert np.isclose(c1, 0.0)
    assert np.isclose(c2, 5.0 / 8.0)

    p_star = c0 * P0 + c1 * P1 + c2 * P2  # 3/16 + (15/16) t^2
    assert np.allclose(p_star, np.array([3.0 / 16.0, 0.0, 15.0 / 16.0]))

    # Erro L^2: ||f||^2 = 2/3, ||p_star||^2 = 21/32, ||f - p_star||^2 = 1/96
    norm_f_sq = 2.0 / 3.0
    norm_p_sq = poly_l2_inner(p_star, p_star)
    err_sq = norm_f_sq - norm_p_sq
    assert np.isclose(norm_p_sq, 21.0 / 32.0)
    assert np.isclose(err_sq, 1.0 / 96.0)
    assert np.isclose(math.sqrt(err_sq), 1.0 / (4.0 * math.sqrt(6.0)))
    print("[OK] verify_worked_example_11_2")


def verify_exercises_cap11():
    """Exercicios 1, 2, 3 e 4 do cap11."""
    # Ex 1 (warmup): adjunto de T : C^2 -> C^2, T(z1, z2) = (i z1 + 2 z2, (1-i) z1 - 3 z2)
    A = np.array([[1.0j, 2.0], [1.0 - 1.0j, -3.0]], dtype=np.complex128)
    A_star = np.conj(A.T)
    A_star_exp = np.array([[-1.0j, 1.0 + 1.0j], [2.0, -3.0]], dtype=np.complex128)
    assert np.allclose(A_star, A_star_exp)
    v = np.array([1.0, 1.0j], dtype=np.complex128)
    w = np.array([2.0, 1.0 - 1.0j], dtype=np.complex128)
    # <Tv, w> = w* (A v) e <v, T*w> = (A* w)* v
    lhs = complex(np.vdot(w, A @ v))
    rhs = complex(np.vdot(A_star @ w, v))
    # Tv = [3i, 1 - 4i]^T => <Tv, w> = (3i)(2) + (1-4i)(1+i) = 6i + (5 - 3i) = 5 + 3i
    assert np.isclose(lhs, 5.0 + 3.0j)
    assert np.isclose(rhs, lhs)

    # Ex 2 (fading): melhor aproximacao de t^3 em P_2(R) sob L^2([-1, 1])
    t3 = np.array([0.0, 0.0, 0.0, 1.0])
    P0 = np.array([1.0])
    P1 = np.array([0.0, 1.0])
    P2 = np.array([-0.5, 0.0, 1.5])
    P3 = np.array([0.0, -1.5, 0.0, 2.5])  # (5t^3 - 3t)/2

    assert np.isclose(poly_l2_inner(t3, P0), 0.0)
    assert np.isclose(poly_l2_inner(t3, P2), 0.0)
    c1 = poly_l2_inner(t3, P1) / poly_l2_inner(P1, P1)
    # <t^3, t> = 2/5, <t, t> = 2/3 => c1 = 3/5
    assert np.isclose(c1, 0.6)
    res = t3 - np.array([0.0, c1, 0.0, 0.0])  # t^3 - (3/5)t = (2/5) P3
    assert np.allclose(res, 0.4 * P3)
    err_sq = poly_l2_inner(res, res)  # (4/25) * (2/7) = 8/175
    assert np.isclose(err_sq, 8.0 / 175.0)
    assert np.isclose(poly_l2_inner(t3, t3) - (c1 ** 2) * poly_l2_inner(P1, P1), 8.0 / 175.0)

    # Ex 3 (proof): verificacao numerica de P^2 = P e P* = P <=> projecao ortogonal
    Q_sub = np.array([[1.0, 2.0], [2.0, -2.0], [2.0, 1.0]]) / 3.0
    P_orth = Q_sub @ Q_sub.T
    assert np.allclose(P_orth @ P_orth, P_orth)
    assert np.allclose(P_orth.T, P_orth)

    # Ex 4 (interleaved): minimos quadrados via QR do Ex 10.1 para b = [5, 1, 2]^T
    A4 = np.array([[1.0, 3.0], [2.0, 0.0], [2.0, 3.0]])
    Q4 = np.array([[1.0, 2.0], [2.0, -2.0], [2.0, 1.0]]) / 3.0
    R4 = np.array([[3.0, 3.0], [0.0, 3.0]])
    b4 = np.array([5.0, 1.0, 2.0])
    Qtb4 = Q4.T @ b4  # [11/3, 10/3]
    x4 = np.linalg.solve(R4, Qtb4)  # x2 = 10/9, x1 = (11/3 - 10/3)/3 = 1/9
    assert np.allclose(Qtb4, np.array([11.0 / 3.0, 10.0 / 3.0]))
    assert np.allclose(x4, np.array([1.0 / 9.0, 10.0 / 9.0]))
    p4 = A4 @ x4  # [31/9, 2/9, 32/9]
    e4 = b4 - p4  # [14/9, 7/9, -14/9] = (7/9)*[2, 1, -2]^T
    assert np.allclose(p4, np.array([31.0 / 9.0, 2.0 / 9.0, 32.0 / 9.0]))
    assert np.allclose(e4, np.array([14.0 / 9.0, 7.0 / 9.0, -14.0 / 9.0]))
    assert np.allclose(A4.T @ e4, np.zeros(2))
    assert np.isclose(np.linalg.norm(e4), 7.0 / 3.0)
    print("[OK] verify_exercises_cap11")


if __name__ == "__main__":
    verify_worked_example_11_1()
    verify_pitfall_non_orthonormal_basis()
    verify_table_normal_eq_vs_qr()
    verify_worked_example_11_2()
    verify_exercises_cap11()
    print("ALL CAP11 VERIFICATIONS PASSED.")
