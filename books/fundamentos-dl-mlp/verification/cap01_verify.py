"""Verificacao computacional completa do Capitulo 01 (Algebra linear, normas, espectro e SVD).

Executa assercoes sobre:
- Gancho de composicao profunda (amplificacao/compressao em 30 camadas)
- Exemplo 1.1 (SVD completa de matriz 2x3, normas e condicionamento)
- Armadilha de autovalores vs. valores singulares (matriz de cisalhamento)
- Exemplo 1.2 (Teorema de Eckart-Young na matriz 2x3)
- Trecho de codewalk executavel (SVD, reconstrucao e posto baixo)
- Exercicios 1 a 5 (calculos numericos, fatoracao de posto baixo e diagnostico transiente)
"""

import math
import numpy as np


def verify_hook_amplification() -> None:
    ratio = (1.2 / 0.5) ** 30
    assert math.isclose(ratio, 2.4 ** 30, rel_tol=1e-12)
    assert math.isclose(ratio, 2.548808761538e11, rel_tol=1e-9)
    print(f"[OK] Gancho: (1.2 / 0.5)^30 = {ratio:.6e}")


def verify_worked_example_1_1() -> None:
    """Exemplo 1.1: SVD completa da matriz retangular A (2x3)."""
    A = np.array([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])

    # A A^T simetrica 2x2
    AAT = A @ A.T
    expected_AAT = np.array([[17.0, 8.0], [8.0, 17.0]])
    assert np.allclose(AAT, expected_AAT, atol=1e-12)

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

    # Ortonormalidade
    assert np.allclose(U.T @ U, np.eye(2), atol=1e-12)
    assert np.allclose(V.T @ V, np.eye(3), atol=1e-12)

    # Reconstrucao exata e espaco nulo
    assert np.allclose(U @ Sigma @ V.T, A, atol=1e-12)
    assert np.allclose(A @ v3, np.zeros(2), atol=1e-12)

    # Conferencia com np.linalg.svd
    _, svd_s, _ = np.linalg.svd(A, full_matrices=True)
    assert np.allclose(svd_s, s, atol=1e-12)

    # Normas e condicionamento
    norm_2 = np.linalg.norm(A, ord=2)
    norm_f = np.linalg.norm(A, ord="fro")
    kappa = svd_s[0] / svd_s[1]
    assert math.isclose(norm_2, 5.0, rel_tol=1e-12)
    assert math.isclose(norm_f, math.sqrt(34.0), rel_tol=1e-12)
    assert math.isclose(norm_f, 5.830951894845301, rel_tol=1e-12)
    assert math.isclose(kappa, 5.0 / 3.0, rel_tol=1e-12)
    print(f"[OK] Exemplo 1.1: s={svd_s}, ||A||_F={norm_f:.4f}, kappa={kappa:.4f}")


def verify_pitfall_shear() -> None:
    """Armadilha: matriz de cisalhamento C com autovalores 1 e sigma_1 ~ 10.099."""
    C = np.array([[1.0, 10.0], [0.0, 1.0]])
    eigvals = np.linalg.eigvals(C)
    assert np.allclose(eigvals, [1.0, 1.0], atol=1e-12)

    s = np.linalg.svd(C, compute_uv=False)
    # Analitico: C^T C = [[1, 10], [10, 101]], traco=102, det=1
    # lambda = 51 +/- sqrt(51^2 - 1) = 51 +/- sqrt(2600)
    lam1 = 51.0 + math.sqrt(2600.0)
    lam2 = 51.0 - math.sqrt(2600.0)
    s1_exact = math.sqrt(lam1)
    s2_exact = math.sqrt(lam2)
    kappa_exact = s1_exact / s2_exact

    assert np.allclose(s, [s1_exact, s2_exact], atol=1e-12)
    assert math.isclose(s1_exact, 10.099019513592784, rel_tol=1e-12)
    assert math.isclose(s2_exact, 0.0990195135927848, rel_tol=1e-11)
    assert math.isclose(kappa_exact, 51.0 + math.sqrt(2600.0), rel_tol=1e-11)
    assert math.isclose(kappa_exact, 101.99019513592785, rel_tol=1e-11)
    print(f"[OK] Pitfall shear: s1={s1_exact:.4f}, s2={s2_exact:.4f}, kappa={kappa_exact:.2f}")


def verify_interactive_lab_default() -> None:
    """Confere as metricas da matriz padrao do interactive_lab svd-geometry-lab."""
    A = np.array([[1.8, 0.7], [0.4, 0.9]])
    s = np.linalg.svd(A, compute_uv=False)
    kappa = s[0] / s[1]
    assert s[0] > s[1] > 0.0
    print(f"[OK] Lab default: s1={s[0]:.4f}, s2={s[1]:.4f}, kappa={kappa:.4f}")


def verify_worked_example_1_2() -> None:
    """Exemplo 1.2: Aproximacao de posto 1 (Eckart-Young) de A (2x3)."""
    A = np.array([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])
    u1 = np.array([1.0, 1.0]) / np.sqrt(2.0)
    v1 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    A1 = 5.0 * np.outer(u1, v1)
    expected_A1 = np.array([[2.5, 2.5, 0.0], [2.5, 2.5, 0.0]])
    assert np.allclose(A1, expected_A1, atol=1e-12)

    residual = A - A1
    expected_res = np.array([[0.5, -0.5, 2.0], [-0.5, 0.5, -2.0]])
    assert np.allclose(residual, expected_res, atol=1e-12)

    err_fro = np.linalg.norm(residual, ord="fro")
    err_2 = np.linalg.norm(residual, ord=2)
    energy_ratio = 25.0 / 34.0
    assert math.isclose(err_fro, 3.0, rel_tol=1e-12)
    assert math.isclose(err_2, 3.0, rel_tol=1e-12)
    assert math.isclose(energy_ratio, 0.7352941176470589, rel_tol=1e-12)
    print(f"[OK] Exemplo 1.2: ||A-A1||_F={err_fro:.4f}, ||A-A1||_2={err_2:.4f}, energia={100*energy_ratio:.2f}%")


def verify_exercise_1() -> None:
    """Exercicio 1 (warmup): normas vetoriais e matriz 2x2 antidiagonal."""
    x = np.array([3.0, -4.0, 0.0, 12.0])
    assert math.isclose(np.linalg.norm(x, ord=1), 19.0, rel_tol=1e-12)
    assert math.isclose(np.linalg.norm(x, ord=2), 13.0, rel_tol=1e-12)
    assert math.isclose(np.linalg.norm(x, ord=np.inf), 12.0, rel_tol=1e-12)

    M = np.array([[0.0, 4.0], [3.0, 0.0]])
    s = np.linalg.svd(M, compute_uv=False)
    assert np.allclose(s, [4.0, 3.0], atol=1e-12)
    assert math.isclose(np.linalg.norm(M, ord=2), 4.0, rel_tol=1e-12)
    assert math.isclose(np.linalg.norm(M, ord="fro"), 5.0, rel_tol=1e-12)
    assert math.isclose(s[0] / s[1], 4.0 / 3.0, rel_tol=1e-12)

    eigvals = np.sort(np.linalg.eigvals(M).real)
    assert np.allclose(eigvals, [-2.0 * math.sqrt(3.0), 2.0 * math.sqrt(3.0)], atol=1e-12)
    print("[OK] Exercicio 1 verificado.")


def verify_exercise_2() -> None:
    """Exercicio 2 (fading): SVD e aproximacao de posto 1 de B = [[4, 0], [3, -5]]."""
    B = np.array([[4.0, 0.0], [3.0, -5.0]])
    BTB = B.T @ B
    assert np.allclose(BTB, np.array([[25.0, -15.0], [-15.0, 25.0]]), atol=1e-12)

    s1 = 2.0 * math.sqrt(10.0)
    s2 = math.sqrt(10.0)
    v1 = np.array([1.0, -1.0]) / math.sqrt(2.0)
    v2 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    u1 = (B @ v1) / s1
    u2 = (B @ v2) / s2

    # Conferencia analitica de u1 e u2
    # B v1 = [4, 8]^T / sqrt(2) -> u1 = [4, 8]^T / (2*sqrt(20)) = [1, 2]^T / sqrt(5)
    # B v2 = [4, -2]^T / sqrt(2) -> u2 = [4, -2]^T / sqrt(20) = [2, -1]^T / sqrt(5)
    assert np.allclose(u1, np.array([1.0, 2.0]) / math.sqrt(5.0), atol=1e-12)
    assert np.allclose(u2, np.array([2.0, -1.0]) / math.sqrt(5.0), atol=1e-12)

    U = np.column_stack([u1, u2])
    V = np.column_stack([v1, v2])
    assert np.allclose(U @ np.diag([s1, s2]) @ V.T, B, atol=1e-12)

    # Aproximacao de posto 1: B1 = s1 * u1 v1^T = 2*sqrt(10) * ([1,2]/sqrt(5)) ([1,-1]/sqrt(2)) = 2 * [[1,-1],[2,-2]]
    B1 = s1 * np.outer(u1, v1)
    expected_B1 = np.array([[2.0, -2.0], [4.0, -4.0]])
    assert np.allclose(B1, expected_B1, atol=1e-12)

    err_fro = np.linalg.norm(B - B1, ord="fro")
    assert math.isclose(err_fro, math.sqrt(10.0), rel_tol=1e-12)
    assert math.isclose(s1 / s2, 2.0, rel_tol=1e-12)
    print(f"[OK] Exercicio 2: s1={s1:.4f}, s2={s2:.4f}, kappa=2.0, ||B-B1||_F={err_fro:.4f}")


def verify_exercise_3() -> None:
    """Exercicio 3 (application): compressao de posto baixo de W (256 x 128)."""
    m, d = 256, 128
    sigmas = np.concatenate([np.full(8, 4.0), np.full(8, 1.0), np.full(112, 0.1)])
    assert sigmas.shape == (128,)

    norm_2 = float(sigmas[0])
    norm_f_sq = float(np.sum(sigmas ** 2))
    norm_f = math.sqrt(norm_f_sq)
    kappa = float(sigmas[0] / sigmas[-1])

    # 8*16 + 8*1 + 112*0.01 = 128 + 8 + 1.12 = 137.12
    assert math.isclose(norm_2, 4.0, rel_tol=1e-12)
    assert math.isclose(norm_f_sq, 137.12, rel_tol=1e-12)
    assert math.isclose(norm_f, math.sqrt(137.12), rel_tol=1e-12)
    assert math.isclose(kappa, 40.0, rel_tol=1e-12)

    # Erro para k = 8: soma de 8*1 + 112*0.01 = 9.12
    err_k8 = math.sqrt(float(np.sum(sigmas[8:] ** 2)))
    rel_k8 = err_k8 / norm_f
    assert math.isclose(err_k8, math.sqrt(9.12), rel_tol=1e-12)
    assert math.isclose(rel_k8, math.sqrt(9.12 / 137.12), rel_tol=1e-12)

    # Erro para k = 16: soma de 112*0.01 = 1.12
    err_k16 = math.sqrt(float(np.sum(sigmas[16:] ** 2)))
    rel_k16 = err_k16 / norm_f
    assert math.isclose(err_k16, math.sqrt(1.12), rel_tol=1e-12)
    assert math.isclose(rel_k16, math.sqrt(1.12 / 137.12), rel_tol=1e-12)

    # Parametros: original m*d = 32768; fatoracao k*(m+d) = 384*k
    params_orig = m * d
    params_k8 = 8 * (m + d)
    params_k16 = 16 * (m + d)
    assert params_orig == 32768
    assert params_k8 == 3072
    assert params_k16 == 6144
    ratio_k8 = params_k8 / params_orig
    ratio_k16 = params_k16 / params_orig
    assert math.isclose(ratio_k8, 3.0 / 32.0, rel_tol=1e-12)   # 9.375%
    assert math.isclose(ratio_k16, 6.0 / 32.0, rel_tol=1e-12)  # 18.75%

    print(
        f"[OK] Exercicio 3: ||W||_F={norm_f:.4f}, k=8 err={err_k8:.4f} ({100*rel_k8:.2f}%), "
        f"k=16 err={err_k16:.4f} ({100*rel_k16:.2f}%)"
    )


def verify_exercise_4() -> None:
    """Exercicio 4 (diagnosis): amplificacao transiente apesar de autovalores 0.9 < 1."""
    W = np.array([[0.9, 5.0], [0.0, 0.9]])
    eigvals = np.linalg.eigvals(W)
    assert np.allclose(eigvals, [0.9, 0.9], atol=1e-12)

    s = np.linalg.svd(W, compute_uv=False)
    # Analitico: W^T W = [[0.81, 4.5], [4.5, 25.81]], traco = 26.62, det = 0.81^2 = 0.6561
    # s1 = (sqrt(5^2 + (2*0.9)^2) + 5) / 2? Conferir via raiz do polinomio caracteristico:
    # det(W) = 0.81 = s1 * s2; s1^2 + s2^2 = 26.62 => (s1 + s2)^2 = 26.62 + 1.62 = 28.24
    # (s1 - s2)^2 = 26.62 - 1.62 = 25 => s1 - s2 = 5!
    s1_exact = (math.sqrt(28.24) + 5.0) / 2.0
    s2_exact = (math.sqrt(28.24) - 5.0) / 2.0
    kappa_exact = s1_exact / s2_exact

    assert np.allclose(s, [s1_exact, s2_exact], atol=1e-12)
    assert math.isclose(s1_exact, 5.157066051117285, rel_tol=1e-12)
    assert math.isclose(s2_exact, 0.15706605111728456, rel_tol=1e-11)
    assert math.isclose(kappa_exact, 32.83374105627954, rel_tol=1e-11)

    # Vetor unitario simples e2 = [0, 1]^T
    e2 = np.array([0.0, 1.0])
    norm_We2 = np.linalg.norm(W @ e2, ord=2)
    assert math.isclose(norm_We2, math.sqrt(25.81), rel_tol=1e-12)
    assert norm_We2 > 5.0

    # Potencias W^t: amplificacao transiente e decaimento assintotico
    # W^t = [[0.9^t, 5*t*0.9^(t-1)], [0, 0.9^t]]
    norms_t = {}
    for t in [1, 2, 5, 10, 50, 100]:
        Wt = np.linalg.matrix_power(W, t)
        expected_off = 5.0 * t * (0.9 ** (t - 1))
        assert math.isclose(Wt[0, 1], expected_off, rel_tol=1e-12)
        norms_t[t] = float(np.linalg.norm(Wt, ord=2))

    # Pico de amplificacao transiente ocorre em torno de t = 9 ou 10
    assert norms_t[1] > 5.0
    assert norms_t[2] > 9.0
    assert norms_t[5] > 16.0
    assert norms_t[10] > 19.0
    assert norms_t[100] < 0.02
    print(
        f"[OK] Exercicio 4: s1={s1_exact:.4f}, s2={s2_exact:.4f}, kappa={kappa_exact:.2f}, "
        f"||W^1||_2={norms_t[1]:.3f}, ||W^2||_2={norms_t[2]:.3f}, ||W^5||_2={norms_t[5]:.3f}, "
        f"||W^10||_2={norms_t[10]:.3f}, ||W^100||_2={norms_t[100]:.5f}"
    )


def verify_exercise_5() -> None:
    """Exercicio 5 (proof): validacao numerica da invariancia ortogonal e limitantes de norma."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(6, 4))
    U, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    V, _ = np.linalg.qr(rng.normal(size=(4, 4)))

    transformed = U @ A @ V.T
    assert math.isclose(np.linalg.norm(transformed, ord=2), np.linalg.norm(A, ord=2), rel_tol=1e-12)
    assert math.isclose(np.linalg.norm(transformed, ord="fro"), np.linalg.norm(A, ord="fro"), rel_tol=1e-12)

    r = int(np.linalg.matrix_rank(A))
    n2 = np.linalg.norm(A, ord=2)
    nf = np.linalg.norm(A, ord="fro")
    assert n2 <= nf <= math.sqrt(r) * n2

    # Caso de igualdade inferior (posto 1)
    A_rank1 = np.outer(np.array([1.0, 2.0, -1.0]), np.array([3.0, -2.0]))
    assert math.isclose(np.linalg.norm(A_rank1, ord=2), np.linalg.norm(A_rank1, ord="fro"), rel_tol=1e-12)

    # Caso de igualdade superior (valores singulares iguais, ex.: matriz ortogonal escalada)
    Q_scaled = 3.0 * V
    assert math.isclose(np.linalg.norm(Q_scaled, ord="fro"), math.sqrt(4) * np.linalg.norm(Q_scaled, ord=2), rel_tol=1e-12)
    print("[OK] Exercicio 5 verificado.")


if __name__ == "__main__":
    verify_hook_amplification()
    verify_worked_example_1_1()
    verify_pitfall_shear()
    verify_interactive_lab_default()
    verify_worked_example_1_2()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    verify_exercise_5()
    print("Todas as verificacoes do Capitulo 01 passaram com sucesso.")
