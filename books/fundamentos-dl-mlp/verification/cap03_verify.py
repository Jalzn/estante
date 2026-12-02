"""Verificacao computacional completa do Capitulo 03
(Autovalores, Teorema Espectral, SVD, pseudoinversa e aproximacao de posto baixo).

Executa assercoes sobre:
- Gancho de composicao profunda (amplificacao/compressao em 30 camadas)
- Falha de diagonalizacao (cisalhamento e rotacao 90 graus)
- Exemplo 3.1 (SVD completa, condicionamento e pseudoinversa de matriz 2x3)
- Laboratorio interativo svd-geometry-lab (matriz padrao)
- Armadilha de autovalores vs. valores singulares (matriz de cisalhamento)
- Exemplo 3.2 (Teorema de Eckart-Young na matriz 2x3)
- Trecho de codewalk executavel (cap03-code-svd-pseudoinversa)
- Exercicios 1 a 5
"""

import math
import numpy as np


def verify_hook_amplification() -> None:
    ratio = (1.2 / 0.5) ** 30
    assert math.isclose(ratio, 2.4 ** 30, rel_tol=1e-12)
    assert math.isclose(ratio, 2.548808761538e11, rel_tol=1e-9)
    print(f"[OK] Gancho: (1.2 / 0.5)^30 = {ratio:.6e}")


def verify_worked_example_3_1() -> None:
    """Exemplo 3.1: SVD completa, condicionamento e pseudoinversa de A (2x3)."""
    A = np.array([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])

    # A A^T simetrica 2x2
    AAT = A @ A.T
    assert np.allclose(AAT, np.array([[17.0, 8.0], [8.0, 17.0]]), atol=1e-12)

    eigvals = np.linalg.eigvalsh(AAT)[::-1]
    assert np.allclose(eigvals, [25.0, 9.0], atol=1e-12)

    # Vetores singulares analiticos
    s = np.array([5.0, 3.0])
    U = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    v1 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    v2 = np.array([1.0, -1.0, 4.0]) / (3.0 * np.sqrt(2.0))
    v3 = np.array([2.0, -2.0, -1.0]) / 3.0
    V = np.column_stack([v1, v2, v3])
    Sigma = np.array([[5.0, 0.0, 0.0], [0.0, 3.0, 0.0]])

    assert np.allclose(U.T @ U, np.eye(2), atol=1e-12)
    assert np.allclose(V.T @ V, np.eye(3), atol=1e-12)
    assert np.allclose(U @ Sigma @ V.T, A, atol=1e-12)
    assert np.allclose(A @ v3, np.zeros(2), atol=1e-12)

    # Normas e condicionamento
    norm_2 = float(np.linalg.norm(A, ord=2))
    norm_f = float(np.linalg.norm(A, ord="fro"))
    kappa = float(s[0] / s[1])
    assert math.isclose(norm_2, 5.0, rel_tol=1e-12)
    assert math.isclose(norm_f, math.sqrt(34.0), rel_tol=1e-12)
    assert math.isclose(kappa, 5.0 / 3.0, rel_tol=1e-12)

    # Pseudoinversa analitica: (1/45) * [[7, 2], [2, 7], [10, -10]]
    A_pinv_svd = (1.0 / 5.0) * np.outer(v1, U[:, 0]) + (1.0 / 3.0) * np.outer(v2, U[:, 1])
    A_pinv_exact = np.array([[7.0, 2.0], [2.0, 7.0], [10.0, -10.0]]) / 45.0
    assert np.allclose(A_pinv_svd, A_pinv_exact, atol=1e-12)
    assert np.allclose(A_pinv_svd, np.linalg.pinv(A), atol=1e-12)
    assert np.allclose(A @ A_pinv_svd, np.eye(2), atol=1e-12)

    # Solucao de norma minima para A x = [5, 5]^T
    y = np.array([5.0, 5.0])
    x_hat = A_pinv_svd @ y
    assert np.allclose(x_hat, np.array([1.0, 1.0, 0.0]), atol=1e-12)
    assert np.allclose(A @ x_hat, y, atol=1e-12)
    assert math.isclose(float(np.dot(x_hat, v3)), 0.0, abs_tol=1e-12)
    print(f"[OK] Exemplo 3.1: s={s}, kappa={kappa:.4f}, x_hat={x_hat}")


def verify_pitfall_shear() -> None:
    """Armadilha: matriz de cisalhamento C com autovalores 1 e sigma_1 ~ 10.099."""
    C = np.array([[1.0, 10.0], [0.0, 1.0]])
    eigvals = np.linalg.eigvals(C)
    assert np.allclose(eigvals, [1.0, 1.0], atol=1e-12)

    s = np.linalg.svd(C, compute_uv=False)
    s1_exact = math.sqrt(51.0 + math.sqrt(2600.0))
    s2_exact = math.sqrt(51.0 - math.sqrt(2600.0))
    kappa_exact = s1_exact / s2_exact

    assert np.allclose(s, [s1_exact, s2_exact], atol=1e-12)
    assert math.isclose(s1_exact, 10.099019513592784, rel_tol=1e-12)
    assert math.isclose(s2_exact, 0.0990195135927848, rel_tol=1e-11)
    assert math.isclose(kappa_exact, 101.99019513592785, rel_tol=1e-11)
    print(f"[OK] Pitfall shear: s1={s1_exact:.4f}, s2={s2_exact:.4f}, kappa={kappa_exact:.2f}")


def verify_interactive_lab_default() -> None:
    """Confere metricas da matriz padrao do interactive_lab svd-geometry-lab."""
    A = np.array([[1.8, 0.7], [0.4, 0.9]])
    s = np.linalg.svd(A, compute_uv=False)
    kappa = float(s[0] / s[1])
    assert math.isclose(kappa, 3.1944164665548804, rel_tol=1e-9)
    print(f"[OK] Lab svd-geometry-lab default: s1={s[0]:.4f}, s2={s[1]:.4f}, kappa={kappa:.4f}")


def verify_worked_example_3_2() -> None:
    """Exemplo 3.2: Aproximacao de posto 1 (Eckart-Young) de A (2x3)."""
    A = np.array([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])
    u1 = np.array([1.0, 1.0]) / np.sqrt(2.0)
    v1 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    A1 = 5.0 * np.outer(u1, v1)
    assert np.allclose(A1, np.array([[2.5, 2.5, 0.0], [2.5, 2.5, 0.0]]), atol=1e-12)

    residual = A - A1
    assert np.allclose(residual, np.array([[0.5, -0.5, 2.0], [-0.5, 0.5, -2.0]]), atol=1e-12)
    assert math.isclose(float(np.linalg.norm(residual, ord="fro")), 3.0, rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(residual, ord=2)), 3.0, rel_tol=1e-12)
    energy_ratio = 25.0 / 34.0
    assert math.isclose(energy_ratio, 0.7352941176470589, rel_tol=1e-12)
    print(f"[OK] Exemplo 3.2: ||A-A1||_F=3.0, energia={100 * energy_ratio:.2f}%")


def verify_codewalk() -> None:
    """Executa a logica do codewalk cap03-code-svd-pseudoinversa."""
    A = np.array([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    # Normas, condicionamento e pseudoinversa via SVD
    assert np.allclose(s[0], np.linalg.norm(A, ord=2))
    assert np.allclose(np.linalg.norm(s), np.linalg.norm(A, ord="fro"))
    kappa = s[0] / s[-1]
    A_pinv = (Vt.T / s) @ U.T
    assert np.allclose(A_pinv, np.linalg.pinv(A))
    assert np.allclose(A @ A_pinv, np.eye(2))

    # Solucao interpolante de norma minima para A x = y
    y = np.array([5.0, 5.0])
    x_min = A_pinv @ y
    assert np.allclose(A @ x_min, y)

    # Aproximacao otima de posto k = 1 (Eckart-Young)
    k = 1
    A_k = (U[:, :k] * s[:k]) @ Vt[:k, :]
    assert np.allclose(np.linalg.norm(A - A_k, ord=2), s[k])
    assert np.allclose(np.linalg.norm(A - A_k, ord="fro"), np.linalg.norm(s[k:]))
    print(f"[OK] Codewalk cap03: kappa={kappa:.4f}, x_min={x_min}")


def verify_exercise_1() -> None:
    """Exercicio 1 (warmup): matriz simetrica positiva definida vs. nao simetrica."""
    S = np.array([[5.0, 2.0], [2.0, 2.0]])
    eigvals_S = np.linalg.eigvalsh(S)[::-1]
    assert np.allclose(eigvals_S, [6.0, 1.0], atol=1e-12)
    q1 = np.array([2.0, 1.0]) / math.sqrt(5.0)
    q2 = np.array([-1.0, 2.0]) / math.sqrt(5.0)
    Q = np.column_stack([q1, q2])
    assert np.allclose(Q.T @ Q, np.eye(2), atol=1e-12)
    assert np.allclose(Q @ np.diag([6.0, 1.0]) @ Q.T, S, atol=1e-12)
    assert np.allclose(np.linalg.svd(S, compute_uv=False), [6.0, 1.0], atol=1e-12)

    M = np.array([[0.0, 4.0], [3.0, 0.0]])
    s_M = np.linalg.svd(M, compute_uv=False)
    assert np.allclose(s_M, [4.0, 3.0], atol=1e-12)
    eigvals_M = np.sort(np.linalg.eigvals(M).real)
    assert np.allclose(eigvals_M, [-2.0 * math.sqrt(3.0), 2.0 * math.sqrt(3.0)], atol=1e-12)
    print("[OK] Exercicio 1 verificado.")


def verify_exercise_2() -> None:
    """Exercicio 2 (fading): SVD, pseudoinversa e posto 1 de B = [[4, 0], [3, -5]]."""
    B = np.array([[4.0, 0.0], [3.0, -5.0]])
    assert np.allclose(B.T @ B, np.array([[25.0, -15.0], [-15.0, 25.0]]), atol=1e-12)

    s1 = 2.0 * math.sqrt(10.0)
    s2 = math.sqrt(10.0)
    v1 = np.array([1.0, -1.0]) / math.sqrt(2.0)
    v2 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    u1 = (B @ v1) / s1
    u2 = (B @ v2) / s2
    assert np.allclose(u1, np.array([1.0, 2.0]) / math.sqrt(5.0), atol=1e-12)
    assert np.allclose(u2, np.array([2.0, -1.0]) / math.sqrt(5.0), atol=1e-12)

    B1 = s1 * np.outer(u1, v1)
    assert np.allclose(B1, np.array([[2.0, -2.0], [4.0, -4.0]]), atol=1e-12)
    assert math.isclose(float(np.linalg.norm(B - B1, ord="fro")), math.sqrt(10.0), rel_tol=1e-12)

    # Pseudoinversa = inversa (pois B e 2x2 invertivel com det = -20)
    B_pinv = (1.0 / s1) * np.outer(v1, u1) + (1.0 / s2) * np.outer(v2, u2)
    B_inv_exact = np.array([[0.25, 0.0], [0.15, -0.2]])
    assert np.allclose(B_pinv, B_inv_exact, atol=1e-12)
    assert np.allclose(B_pinv, np.linalg.inv(B), atol=1e-12)
    print("[OK] Exercicio 2 verificado (SVD, B1 e B^+ = B^-1).")


def verify_exercise_3() -> None:
    """Exercicio 3 (application): compressao de posto baixo de W (256 x 128)."""
    m, d = 256, 128
    sigmas = np.concatenate([np.full(8, 4.0), np.full(8, 1.0), np.full(112, 0.1)])
    norm_f_sq = float(np.sum(sigmas ** 2))
    norm_f = math.sqrt(norm_f_sq)
    assert math.isclose(norm_f_sq, 137.12, rel_tol=1e-12)
    assert math.isclose(float(sigmas[0] / sigmas[-1]), 40.0, rel_tol=1e-12)

    err_k8 = math.sqrt(float(np.sum(sigmas[8:] ** 2)))
    err_k16 = math.sqrt(float(np.sum(sigmas[16:] ** 2)))
    assert math.isclose(err_k8, math.sqrt(9.12), rel_tol=1e-12)
    assert math.isclose(err_k16, math.sqrt(1.12), rel_tol=1e-12)
    assert math.isclose(err_k8 / norm_f, math.sqrt(9.12 / 137.12), rel_tol=1e-12)
    assert math.isclose(err_k16 / norm_f, math.sqrt(1.12 / 137.12), rel_tol=1e-12)
    assert 8 * (m + d) == 3072 and 16 * (m + d) == 6144 and m * d == 32768
    print("[OK] Exercicio 3 verificado.")


def verify_exercise_4() -> None:
    """Exercicio 4 (diagnosis): amplificacao transiente com autovalores 0.9 < 1."""
    W = np.array([[0.9, 5.0], [0.0, 0.9]])
    assert np.allclose(np.linalg.eigvals(W), [0.9, 0.9], atol=1e-12)
    s1_exact = (math.sqrt(28.24) + 5.0) / 2.0
    s2_exact = (math.sqrt(28.24) - 5.0) / 2.0
    assert np.allclose(np.linalg.svd(W, compute_uv=False), [s1_exact, s2_exact], atol=1e-12)
    assert math.isclose(float(np.linalg.norm(W @ np.array([0.0, 1.0]), ord=2)), math.sqrt(25.81), rel_tol=1e-12)

    norms_t = {t: float(np.linalg.norm(np.linalg.matrix_power(W, t), ord=2)) for t in [1, 2, 5, 10, 100]}
    assert math.isclose(norms_t[1], 5.157066051117285, rel_tol=1e-12)
    assert math.isclose(norms_t[2], 9.072318886516992, rel_tol=1e-12)
    assert math.isclose(norms_t[5], 16.423730161277376, rel_tol=1e-12)
    assert math.isclose(norms_t[10], 19.377298629745777, rel_tol=1e-12)
    assert math.isclose(norms_t[100], 0.014756380525689538, rel_tol=1e-12)
    print(f"[OK] Exercicio 4 verificado: ||W^10||_2={norms_t[10]:.3f}, ||W^100||_2={norms_t[100]:.4f}")


def verify_exercise_5() -> None:
    """Exercicio 5 (interleaved cap01+cap02+cap03): equivalencia de normas e otimalidade de A^+."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 5))
    r = int(np.linalg.matrix_rank(A))
    assert r == 3
    n2 = float(np.linalg.norm(A, ord=2))
    nf = float(np.linalg.norm(A, ord="fro"))
    assert n2 <= nf <= math.sqrt(r) * n2

    # Otimalidade de norma minima de x_hat = A^+ y
    y = rng.normal(size=(3,))
    x_hat = np.linalg.pinv(A) @ y
    assert np.allclose(A @ x_hat, y, atol=1e-12)

    # Qualquer perturbacao no nucleo z in ker(A) e ortogonal a x_hat e aumenta ||x||_2^2
    _, _, Vt = np.linalg.svd(A, full_matrices=True)
    z = 0.7 * Vt[3] - 1.3 * Vt[4]
    assert np.allclose(A @ z, np.zeros(3), atol=1e-12)
    assert math.isclose(float(np.dot(x_hat, z)), 0.0, abs_tol=1e-12)
    lhs = float(np.linalg.norm(x_hat + z, ord=2) ** 2)
    rhs = float(np.linalg.norm(x_hat, ord=2) ** 2 + np.linalg.norm(z, ord=2) ** 2)
    assert math.isclose(lhs, rhs, rel_tol=1e-12)
    assert lhs > float(np.linalg.norm(x_hat, ord=2) ** 2)
    print("[OK] Exercicio 5 verificado (invariancia, limitantes e norma minima de A^+ y).")


if __name__ == "__main__":
    verify_hook_amplification()
    verify_worked_example_3_1()
    verify_pitfall_shear()
    verify_interactive_lab_default()
    verify_worked_example_3_2()
    verify_codewalk()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    verify_exercise_5()
    print("Todas as verificacoes do Capitulo 03 passaram com sucesso.")
