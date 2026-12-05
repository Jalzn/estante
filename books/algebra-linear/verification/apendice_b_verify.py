"""Verificacao computacional dos exemplos-sintese e identidades do Apendice B."""

import math
import numpy as np


def verify_example_1_non_normal_schur_svd() -> None:
    """Exemplo 1: Matriz 2x2 nao normal A = [[2, 3], [0, 2]]."""
    A = np.array([[2.0, 3.0], [0.0, 2.0]], dtype=float)

    # 1. Autovalores e Desigualdade de Schur estrita
    eigvals = np.linalg.eigvals(A)
    eigvals_sorted = np.sort(eigvals.real)
    assert np.allclose(eigvals_sorted, [2.0, 2.0], atol=1e-12)
    sum_eig_sq = float(np.sum(np.abs(eigvals) ** 2))
    frob_sq = float(np.linalg.norm(A, ord="fro") ** 2)
    deficit = frob_sq - sum_eig_sq

    assert abs(sum_eig_sq - 8.0) < 1e-12
    assert abs(frob_sq - 17.0) < 1e-12
    assert abs(deficit - 9.0) < 1e-12

    # Verificar que A nao e normal: A^T A != A A^T
    comm_norm = float(np.linalg.norm(A.T @ A - A @ A.T, ord="fro"))
    assert comm_norm > 1.0

    # 2. Valores singulares exatos: sigma_1 = 4, sigma_2 = 1
    U, s, Vt = np.linalg.svd(A)
    assert np.allclose(s, [4.0, 1.0], atol=1e-12)
    cond2 = float(s[0] / s[1])
    assert abs(cond2 - 4.0) < 1e-12
    assert abs(np.linalg.cond(A, 2) - 4.0) < 1e-12

    # 3. Aproximacao otima de posto 1 (Eckart-Young-Mirsky)
    A1 = s[0] * np.outer(U[:, 0], Vt[0, :])
    err_spec = float(np.linalg.norm(A - A1, ord=2))
    err_frob = float(np.linalg.norm(A - A1, ord="fro"))
    assert abs(err_spec - 1.0) < 1e-12
    assert abs(err_frob - 1.0) < 1e-12

    # Conferir entradas explicitas de A1 (vetores singulares exatos)
    # A^T A = [[4, 6], [6, 13]]; autovalor 16 -> v1 = (1, 2)/sqrt(5); u1 = (2, 1)/sqrt(5)
    v1_exact = np.array([1.0, 2.0]) / math.sqrt(5.0)
    u1_exact = np.array([2.0, 1.0]) / math.sqrt(5.0)
    A1_exact = 4.0 * np.outer(u1_exact, v1_exact)
    assert np.allclose(A1, A1_exact, atol=1e-12)
    # A1_exact = (4/5) * [[2, 4], [1, 2]] = [[1.6, 3.2], [0.8, 1.6]]
    assert np.allclose(A1_exact, np.array([[1.6, 3.2], [0.8, 1.6]]), atol=1e-12)

    # 4. Inversa e pseudoinversa coincidem pois sigma_2 > 0
    A_inv = np.linalg.inv(A)
    A_pinv = np.linalg.pinv(A)
    assert np.allclose(A_inv, np.array([[0.5, -0.75], [0.0, 0.5]]), atol=1e-12)
    assert np.allclose(A_inv, A_pinv, atol=1e-12)

    print("[EX1] A = [[2, 3], [0, 2]]")
    print("  sum |lambda_i|^2 = %.6f | ||A||_F^2 = %.6f | deficit = %.6f" % (sum_eig_sq, frob_sq, deficit))
    print("  ||A||_2 = %.6f | ||A||_F = %.6f | sigma = [%.6f, %.6f] | kappa_2 = %.6f" % (
        s[0], math.sqrt(frob_sq), s[0], s[1], cond2
    ))
    print("  A_1 = %s | ||A - A_1||_2 = %.6f | ||A - A_1||_F = %.6f" % (
        np.round(A1_exact, 4).tolist(), err_spec, err_frob
    ))


def verify_example_2_weyl_courant_conditioning() -> None:
    """Exemplo 2: Perturbacao simetrica (Weyl, Courant-Fischer, condicionamento e Bauer-Fike)."""
    S = np.array([
        [6.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)

    E = np.array([
        [0.0, 0.3, 0.0],
        [0.3, 0.0, 0.4],
        [0.0, 0.4, 0.0],
    ], dtype=float)

    # Autovalores de E: 0, +0.5, -0.5 -> ||E||_2 = 0.5 exatamente!
    eigs_E = np.linalg.eigvalsh(E)
    norm_E = float(np.linalg.norm(E, ord=2))
    assert np.allclose(eigs_E, [-0.5, 0.0, 0.5], atol=1e-12)
    assert abs(norm_E - 0.5) < 1e-12

    # Autovalores de S e S + E (ordenados decrescentemente)
    lam_S = np.linalg.eigvalsh(S)[::-1]
    lam_SE = np.linalg.eigvalsh(S + E)[::-1]
    diffs = np.abs(lam_SE - lam_S)
    assert np.all(diffs <= norm_E + 1e-12)

    # Quociente de Rayleigh para v = (1, 1, 1)^T dentro do intervalo [lambda_min, lambda_max]
    v = np.array([1.0, 1.0, 1.0], dtype=float)
    rayleigh_S = float((v @ S @ v) / (v @ v))
    rayleigh_SE = float((v @ (S + E) @ v) / (v @ v))
    assert abs(rayleigh_S - 3.0) < 1e-12
    assert abs(rayleigh_SE - (10.4 / 3.0)) < 1e-12
    assert lam_S[-1] <= rayleigh_S <= lam_S[0]
    assert lam_SE[-1] <= rayleigh_SE <= lam_SE[0]

    # Condicionamento e cota de perturbacao em S x = b
    # b = (6, 0, 0)^T -> x = (1, 0, 0)^T; delta_b = (0, 0, 0.06)^T -> delta_x = (0, 0, 0.06)^T
    # Atinge exatamente a cota de condicionamento kappa_2(S) = 6!
    b = np.array([6.0, 0.0, 0.0], dtype=float)
    db = np.array([0.0, 0.0, 0.06], dtype=float)
    x = np.linalg.solve(S, b)
    dx = np.linalg.solve(S, db)
    rel_b = float(np.linalg.norm(db) / np.linalg.norm(b))
    rel_x = float(np.linalg.norm(dx) / np.linalg.norm(x))
    kappa_S = float(np.linalg.cond(S, 2))

    assert abs(kappa_S - 6.0) < 1e-12
    assert abs(rel_b - 0.01) < 1e-12
    assert abs(rel_x - 0.06) < 1e-12
    assert abs(rel_x - kappa_S * rel_b) < 1e-12

    # Bauer-Fike para matriz diagonalizavel normal (kappa_2(Q) = 1): coincide com Weyl
    # E contraste com matriz diagonalizavel nao normal B = [[2, 10], [0, 3]]
    B = np.array([[2.0, 10.0], [0.0, 3.0]], dtype=float)
    # Autovetores unitarios: p1 = (1, 0)^T (lam=2), p2 = (10, 1)^T / sqrt(101) (lam=3)
    P = np.array([[1.0, 10.0 / math.sqrt(101.0)], [0.0, 1.0 / math.sqrt(101.0)]], dtype=float)
    assert np.allclose(np.linalg.inv(P) @ B @ P, np.diag([2.0, 3.0]), atol=1e-12)
    kappa_P = float(np.linalg.cond(P, 2))
    delta_B = np.array([[0.0, 0.0], [0.01, 0.0]], dtype=float)
    eigs_B_pert = np.linalg.eigvals(B + delta_B)
    max_shift = float(max(min(abs(mu - 2.0), abs(mu - 3.0)) for mu in eigs_B_pert))
    bf_bound = kappa_P * float(np.linalg.norm(delta_B, ord=2))
    assert max_shift <= bf_bound + 1e-12

    print("[EX2] S = diag(6, 2, 1), ||E||_2 = %.4f" % norm_E)
    print("  lam(S)     = %s" % np.round(lam_S, 6).tolist())
    print("  lam(S + E) = %s" % np.round(lam_SE, 6).tolist())
    print("  |Delta lam|= %s (todos <= %.4f)" % (np.round(diffs, 6).tolist(), norm_E))
    print("  Rayleigh(S, 1) = %.6f | Rayleigh(S+E, 1) = %.6f" % (rayleigh_S, rayleigh_SE))
    print("  Sistema Sx=b: rel_b = %.4f | rel_x = %.4f | kappa_2(S)*rel_b = %.4f" % (
        rel_b, rel_x, kappa_S * rel_b
    ))
    print("  Bauer-Fike B=[[2,10],[0,3]]: kappa_2(P) = %.4f | max_shift = %.6f <= %.6f" % (
        kappa_P, max_shift, bf_bound
    ))


def verify_normal_equations_squaring() -> None:
    """Confirma que kappa_2(A^T A) = kappa_2(A)^2 na matriz de Lauchli."""
    eps = 1e-3
    A = np.array([[1.0, 1.0], [eps, 0.0], [0.0, eps]], dtype=float)
    s = np.linalg.svd(A, compute_uv=False)
    assert abs(s[0] - math.sqrt(2.0 + eps * eps)) < 1e-12
    assert abs(s[1] - eps) < 1e-12
    kA = float(s[0] / s[1])
    kATA = float(np.linalg.cond(A.T @ A, 2))
    assert abs(kATA - kA * kA) / (kA * kA) < 1e-8
    print("[LAUCHLI eps=1e-3] kappa_2(A) = %.4f | kappa_2(A^T A) = %.2f" % (kA, kATA))


if __name__ == "__main__":
    verify_example_1_non_normal_schur_svd()
    verify_example_2_weyl_courant_conditioning()
    verify_normal_equations_squaring()
    print("APENDICE_B_VERIFY_OK")
