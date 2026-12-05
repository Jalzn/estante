"""Verificacao computacional de todos os exemplos, tabelas, checkpoints e exercicios do cap21.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def hilbert_matrix(n):
    """Constroi a matriz de Hilbert H_n com entradas 1 / (i + j - 1)."""
    idx = np.arange(1, n + 1, dtype=float)
    return 1.0 / (idx[:, None] + idx[None, :] - 1.0)


def wilkinson_poly_roots_perturbation():
    """Verifica a sensibilidade do polinomio de Wilkinson de grau 20 (ou 12/20)."""
    # Polinomio de Wilkinson de grau 20: prod_{k=1}^{20} (x - k)
    roots_exact = np.arange(1, 21, dtype=float)
    coeffs = np.poly(roots_exact)
    assert math.isclose(coeffs[0], 1.0, rel_tol=1e-12)
    assert math.isclose(coeffs[1], -210.0, rel_tol=1e-12)
    coeffs_pert = coeffs.copy()
    coeffs_pert[1] = coeffs_pert[1] - (2.0 ** (-23))
    roots_pert = np.roots(coeffs_pert)
    max_imag = float(np.max(np.abs(np.imag(roots_pert))))
    assert max_imag > 2.8, "Esperava parte imaginaria > 2.8 no polinomio de Wilkinson"
    return coeffs[1], max_imag


def verify_ex_21_1_normas():
    """Exemplo 21.1: Normas 1, infinito, 2 e Frobenius da matriz A = [[3, 4], [0, 1]]."""
    A = np.array([[3.0, 4.0], [0.0, 1.0]], dtype=float)
    norm_1 = float(np.linalg.norm(A, 1))
    norm_inf = float(np.linalg.norm(A, np.inf))
    norm_f = float(np.linalg.norm(A, "fro"))
    s = np.linalg.svd(A, compute_uv=False)
    norm_2 = float(s[0])
    sigma_2 = float(s[1])

    # A^T A = [[9, 12], [12, 17]], tr = 26, det = 9 -> autovalores 13 +- 4*sqrt(10)
    lam1 = 13.0 + 4.0 * math.sqrt(10.0)
    lam2 = 13.0 - 4.0 * math.sqrt(10.0)
    s1_exact = math.sqrt(lam1)
    s2_exact = math.sqrt(lam2)

    assert math.isclose(norm_1, 5.0, rel_tol=1e-12)
    assert math.isclose(norm_inf, 7.0, rel_tol=1e-12)
    assert math.isclose(norm_f, math.sqrt(26.0), rel_tol=1e-12)
    assert math.isclose(norm_2, s1_exact, rel_tol=1e-12)
    assert math.isclose(sigma_2, s2_exact, rel_tol=1e-12)
    assert math.isclose(s1_exact * s2_exact, 3.0, rel_tol=1e-12)

    # Verifica numero de condicao kappa_2 = s1 / s2 = (13 + 4*sqrt(10)) / 3
    kappa_2 = norm_2 / sigma_2
    kappa_2_exact = (13.0 + 4.0 * math.sqrt(10.0)) / 3.0
    assert math.isclose(kappa_2, kappa_2_exact, rel_tol=1e-12)
    assert math.isclose(np.linalg.cond(A, 2), kappa_2_exact, rel_tol=1e-12)

    # Verifica kappa_1 e kappa_inf via A^{-1} = [[1/3, -4/3], [0, 1]]
    A_inv = np.linalg.inv(A)
    assert math.isclose(np.linalg.norm(A_inv, 1), 7.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(np.linalg.norm(A_inv, np.inf), 5.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(np.linalg.cond(A, 1), 35.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(np.linalg.cond(A, np.inf), 35.0 / 3.0, rel_tol=1e-12)

    return {
        "norm_1": norm_1,
        "norm_inf": norm_inf,
        "norm_f": norm_f,
        "norm_2": norm_2,
        "sigma_2": sigma_2,
        "kappa_2": kappa_2,
        "kappa_1": 35.0 / 3.0,
    }


def verify_hilbert_table():
    """Tabela de condicionamento e erro relativo em float64 para H_n (n = 2,4,6,8,10,12)."""
    results = []
    for n in [2, 4, 6, 8, 10, 12]:
        H = hilbert_matrix(n)
        x_true = np.ones(n, dtype=float)
        b = H @ x_true
        x_hat = np.linalg.solve(H, b)
        cond2 = float(np.linalg.cond(H, 2))
        rel_err = float(np.linalg.norm(x_hat - x_true, 2) / np.linalg.norm(x_true, 2))
        rel_res = float(np.linalg.norm(b - H @ x_hat, 2) / np.linalg.norm(b, 2))
        assert rel_res < 1e-14
        results.append((n, cond2, math.log10(cond2), rel_err, rel_res))
    # Verifica valores de referencia
    assert math.isclose(results[0][1], 19.28147006790397, rel_tol=1e-10)
    assert results[1][1] > 1.5e4
    assert results[2][1] > 1.4e7
    assert results[5][1] > 1e16
    return results


def verify_ex_21_2_perturbacao():
    """Exemplo 21.2: Perturbacao em sistema mal condicionado A = [[10, 7], [7, 5]]."""
    A = np.array([[10.0, 7.0], [7.0, 5.0]], dtype=float)
    A_inv = np.array([[5.0, -7.0], [-7.0, 10.0]], dtype=float)
    assert np.allclose(A @ A_inv, np.eye(2), atol=1e-14)

    # Autovalores de A simetrica: (15 +- sqrt(221)) / 2
    l1 = 0.5 * (15.0 + math.sqrt(221.0))
    l2 = 0.5 * (15.0 - math.sqrt(221.0))
    kappa_2 = l1 / l2  # (15 + sqrt(221))^2 / 4 = (223 + 15*sqrt(221)) / 2
    assert math.isclose(kappa_2, np.linalg.cond(A, 2), rel_tol=1e-12)
    assert math.isclose(kappa_2, (223.0 + 15.0 * math.sqrt(221.0)) / 2.0, rel_tol=1e-12)
    assert math.isclose(np.linalg.cond(A, 1), 17.0 * 17.0, rel_tol=1e-12)  # 289
    assert math.isclose(np.linalg.cond(A, np.inf), 289.0, rel_tol=1e-12)

    b = np.array([17.0, 12.0], dtype=float)
    x = np.linalg.solve(A, b)
    assert np.allclose(x, np.array([1.0, 1.0]), atol=1e-14)

    db = np.array([0.01, -0.01], dtype=float)
    x_pert = np.linalg.solve(A, b + db)
    dx = x_pert - x
    # dx = A^{-1} db = [0.12, -0.17]
    assert np.allclose(dx, np.array([0.12, -0.17]), atol=1e-14)

    rel_db_2 = float(np.linalg.norm(db, 2) / np.linalg.norm(b, 2))
    rel_dx_2 = float(np.linalg.norm(dx, 2) / np.linalg.norm(x, 2))
    amp_2 = rel_dx_2 / rel_db_2
    assert rel_dx_2 <= kappa_2 * rel_db_2 + 1e-12

    rel_db_inf = float(np.linalg.norm(db, np.inf) / np.linalg.norm(b, np.inf))
    rel_dx_inf = float(np.linalg.norm(dx, np.inf) / np.linalg.norm(x, np.inf))
    assert math.isclose(rel_db_inf, 0.01 / 17.0, rel_tol=1e-12)
    assert math.isclose(rel_dx_inf, 0.17, rel_tol=1e-12)
    assert math.isclose(rel_dx_inf / rel_db_inf, 289.0, rel_tol=1e-12)

    return {
        "l1": l1,
        "l2": l2,
        "kappa_2": kappa_2,
        "kappa_inf": 289.0,
        "rel_db_2": rel_db_2,
        "rel_dx_2": rel_dx_2,
        "amp_2": amp_2,
        "rel_db_inf": rel_db_inf,
        "rel_dx_inf": rel_dx_inf,
    }


def verify_ex_21_3_qr_iterativo():
    """Exemplo 21.3: Algoritmo QR puro vs. QR com deslocamento de Rayleigh em A = [[3, 1], [1, 1]]."""
    A0 = np.array([[3.0, 1.0], [1.0, 1.0]], dtype=float)
    l1_exact = 2.0 + math.sqrt(2.0)
    l2_exact = 2.0 - math.sqrt(2.0)
    ratio = l2_exact / l1_exact  # (2 - sqrt(2)) / (2 + sqrt(2)) = 3 - 2*sqrt(2)
    assert math.isclose(ratio, 3.0 - 2.0 * math.sqrt(2.0), rel_tol=1e-12)

    # QR puro (sem deslocamento): 4 iteracoes
    A_pure = A0.copy()
    pure_offdiag = [abs(A_pure[1, 0])]
    pure_diag = [(A_pure[0, 0], A_pure[1, 1])]
    for _ in range(4):
        Q, R = np.linalg.qr(A_pure)
        A_pure = R @ Q
        pure_offdiag.append(abs(A_pure[1, 0]))
        pure_diag.append((A_pure[0, 0], A_pure[1, 1]))

    # QR com deslocamento de Rayleigh mu_k = (A_k)_{22}: 4 iteracoes
    A_shift = A0.copy()
    shift_offdiag = [abs(A_shift[1, 0])]
    shift_diag = [(A_shift[0, 0], A_shift[1, 1])]
    for _ in range(4):
        mu = A_shift[1, 1]
        Q, R = np.linalg.qr(A_shift - mu * np.eye(2))
        A_shift = R @ Q + mu * np.eye(2)
        shift_offdiag.append(abs(A_shift[1, 0]))
        shift_diag.append((A_shift[0, 0], A_shift[1, 1]))

    assert abs(A_pure[0, 0] - l1_exact) < 1e-3
    assert abs(A_shift[1, 0]) < 1e-14
    assert abs(A_shift[0, 0] - l1_exact) < 1e-14
    assert abs(A_shift[1, 1] - l2_exact) < 1e-14

    return {
        "l1": l1_exact,
        "l2": l2_exact,
        "ratio": ratio,
        "pure_offdiag": pure_offdiag,
        "pure_diag": pure_diag,
        "shift_offdiag": shift_offdiag,
        "shift_diag": shift_diag,
    }


def verify_checkpoint_ata_loss():
    """Checkpoint 2: Perda de valores singulares pequenos ao formar A^T A (matriz de Lauchli)."""
    eps = 1e-9
    A = np.array([[1.0, 1.0], [eps, 0.0], [0.0, eps]], dtype=float)
    s_svd = np.linalg.svd(A, compute_uv=False)
    ATA = A.T @ A
    eigs_ata = np.linalg.eigvalsh(ATA)
    # Em float64, 1 + 1e-18 == 1.0, logo ATA == [[1, 1], [1, 1]] tem autovalor 0
    assert math.isclose(s_svd[1], eps, rel_tol=1e-6)
    assert eigs_ata[0] <= 1e-15
    return s_svd, eigs_ata


def verify_exercises_cap21():
    """Verifica todos os exercicios numericos e analiticos do cap21."""
    # Exercicio 1 (warmup): A = [[2, -1], [0, 2]]
    A1 = np.array([[2.0, -1.0], [0.0, 2.0]], dtype=float)
    assert math.isclose(np.linalg.norm(A1, 1), 3.0, rel_tol=1e-12)
    assert math.isclose(np.linalg.norm(A1, np.inf), 3.0, rel_tol=1e-12)
    assert math.isclose(np.linalg.norm(A1, "fro"), 3.0, rel_tol=1e-12)
    # A1^T A1 = [[4, -2], [-2, 5]], tr = 9, det = 16 -> autovalores (9 +- sqrt(17)) / 2
    s1 = math.sqrt(0.5 * (9.0 + math.sqrt(17.0)))
    s2 = math.sqrt(0.5 * (9.0 - math.sqrt(17.0)))
    s_ex1 = np.linalg.svd(A1, compute_uv=False)
    assert math.isclose(s_ex1[0], s1, rel_tol=1e-12)
    assert math.isclose(s_ex1[1], s2, rel_tol=1e-12)
    k2_ex1 = s1 / s2  # = (9 + sqrt(17)) / 8
    assert math.isclose(k2_ex1, (9.0 + math.sqrt(17.0)) / 8.0, rel_tol=1e-12)

    # Exercicio 2 (fading): Perturbacao na matriz A = [[4, 0], [0, 0.2]]
    A2 = np.array([[4.0, 0.0], [0.0, 0.2]], dtype=float)
    k2_A2 = np.linalg.cond(A2, 2)
    assert math.isclose(k2_A2, 20.0, rel_tol=1e-12)
    # delta A com ||delta A||_2 = 0.04 -> ||delta A||_2 / ||A||_2 = 0.01
    # kappa_2 * 0.01 = 0.2 < 1 -> cota superior: 0.2 / (1 - 0.2) = 0.25 (25%)
    dA2 = np.array([[0.0, 0.0], [0.0, -0.04]], dtype=float)
    b2 = np.array([0.0, 0.2], dtype=float)
    x2 = np.linalg.solve(A2, b2)
    x2_pert = np.linalg.solve(A2 + dA2, b2)
    rel_err_2 = float(np.linalg.norm(x2_pert - x2, 2) / np.linalg.norm(x2, 2))
    assert math.isclose(rel_err_2, 0.25, rel_tol=1e-12)

    # Exercicio 3 (proof): checagem numerica das desigualdades de equivalencia de normas
    rng = np.random.default_rng(42)
    test_matrices = [
        rng.normal(size=(3, 2)),
        rng.normal(size=(4, 5)),
        rng.normal(size=(5, 5)),
        np.ones((1, 4), dtype=float),
        np.ones((4, 1), dtype=float),
    ]
    for M in test_matrices:
        m, n = M.shape
        r = np.linalg.matrix_rank(M)
        n2 = np.linalg.norm(M, 2)
        nf = np.linalg.norm(M, "fro")
        n1 = np.linalg.norm(M, 1)
        assert n2 <= nf + 1e-12 <= math.sqrt(r) * n2 + 1e-12
        assert (1.0 / math.sqrt(m)) * n1 <= n2 + 1e-12 <= math.sqrt(n) * n1 + 1e-12

    # Exercicio 4 (interleaved): Bloco de Jordan J_2(0) perturbado e aproximacao diagonalizavel
    eps = 1e-8
    J = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=float)
    E = np.array([[0.0, 0.0], [eps, 0.0]], dtype=float)
    eigs_JE = np.sort(np.linalg.eigvals(J + E))
    assert np.allclose(eigs_JE, np.array([-math.sqrt(eps), math.sqrt(eps)]), atol=1e-12)
    # Aproximacao diagonalizavel A_delta = [[0, 1], [0, delta]] com autovetores [1,0]^T e [1, delta]^T
    for delta in [1e-2, 1e-4, 1e-6]:
        P = np.array([[1.0, 1.0 / math.hypot(1.0, delta)], [0.0, delta / math.hypot(1.0, delta)]])
        # kappa_2(P) ~ 2 / delta
        assert np.linalg.cond(P, 2) > 1.9 / delta

    return {"ex1_s1": s1, "ex1_s2": s2, "ex1_k2": k2_ex1, "ex2_rel_err": rel_err_2}


def main():
    c19, max_imag = wilkinson_poly_roots_perturbation()
    ex1 = verify_ex_21_1_normas()
    hilb = verify_hilbert_table()
    ex2 = verify_ex_21_2_perturbacao()
    ex3 = verify_ex_21_3_qr_iterativo()
    s_ata, eigs_ata = verify_checkpoint_ata_loss()
    ex_res = verify_exercises_cap21()

    print("Wilkinson c19 =", c19, "max |Im(root)| =", f"{max_imag:.4f}")
    print("Ex 21.1:", ex1)
    print("Hilbert table:")
    for row in hilb:
        print(f"  n={row[0]:2d} | cond2={row[1]:.3e} | log10={row[2]:5.2f} | rel_err={row[3]:.3e} | rel_res={row[4]:.3e}")
    print("Ex 21.2:", ex2)
    print("Ex 21.3 pure offdiag:", [f"{v:.6f}" for v in ex3["pure_offdiag"]])
    print("Ex 21.3 pure diag:", [(f"{a:.6f}", f"{b:.6f}") for a, b in ex3["pure_diag"]])
    print("Ex 21.3 shift offdiag:", [f"{v:.3e}" for v in ex3["shift_offdiag"]])
    print("Ex 21.3 shift diag:", [(f"{a:.10f}", f"{b:.10f}") for a, b in ex3["shift_diag"]])
    print("Checkpoint ATA: s_svd =", s_ata, "eigs_ata =", eigs_ata)
    print("Exercises:", ex_res)
    print("CAP21_VERIFY_OK")


if __name__ == "__main__":
    main()
