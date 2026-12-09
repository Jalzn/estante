from __future__ import annotations

import json
import math
import os
import numpy as np


def verify_section_1_pca_svd() -> None:
    """Valida a equivalencia entre PCA (Hotelling, Pearson) e SVD de X_til, alem da estabilidade."""
    rng = np.random.default_rng(1801)
    N, d = 12, 4
    X = rng.normal(loc=25.0, scale=2.0, size=(N, d))
    mu = X.mean(axis=0)
    H = np.eye(N) - np.ones((N, N)) / N
    assert np.allclose(H.T, H)
    assert np.allclose(H @ H, H)

    X_til = X - np.outer(np.ones(N), mu)
    assert np.allclose(X_til, H @ X)
    assert np.allclose(X_til.sum(axis=0), 0.0, atol=1e-12)

    C = (X_til.T @ X_til) / (N - 1)
    U, s, Vt = np.linalg.svd(X_til, full_matrices=False)
    V = Vt.T

    # Autovalores de C coincidem com s^2 / (N - 1)
    evals_desc = np.linalg.eigvalsh(C)[::-1]
    assert np.allclose(evals_desc, (s ** 2) / (N - 1), atol=1e-12)
    for j in range(d):
        assert np.allclose(C @ V[:, j], (s[j] ** 2 / (N - 1)) * V[:, j], atol=1e-11)

    # Criterio de Pearson e identidade pitagorica para k = 2
    k = 2
    Vk = V[:, :k]
    Pk = Vk @ Vk.T
    Zk = X_til @ Vk
    assert np.allclose(Zk, U[:, :k] * s[:k], atol=1e-11)
    Xk = Zk @ Vk.T
    assert np.allclose(Xk, X_til @ Pk, atol=1e-11)
    err_sq = float(np.linalg.norm(X_til - Xk, ord="fro") ** 2)
    assert np.isclose(err_sq, float(np.sum(s[k:] ** 2)), atol=1e-11)
    assert np.isclose(
        float(np.linalg.norm(X_til, ord="fro") ** 2),
        float(np.linalg.norm(Xk, ord="fro") ** 2) + err_sq,
        atol=1e-11,
    )

    # Caso degenerado: dados constantes -> X_til = 0, C = 0
    X_const = np.full((5, 3), 25.0)
    X_const_til = X_const - X_const.mean(axis=0, keepdims=True)
    assert np.allclose(X_const_til, 0.0)
    assert np.allclose((X_const_til.T @ X_const_til) / 4.0, 0.0)


def verify_worked_example_1() -> None:
    """Valida o Exemplo 18.1: PCA exata da malha 4 x 2 de sensores."""
    X = np.array([
        [26.0, 13.0],
        [23.0, 16.0],
        [14.0, 7.0],
        [17.0, 4.0],
    ])
    mu = X.mean(axis=0)
    assert np.allclose(mu, [20.0, 10.0])

    X_til = X - mu
    expected_X_til = np.array([
        [6.0, 3.0],
        [3.0, 6.0],
        [-6.0, -3.0],
        [-3.0, -6.0],
    ])
    assert np.allclose(X_til, expected_X_til)

    XtX = X_til.T @ X_til
    assert np.allclose(XtX, [[90.0, 72.0], [72.0, 90.0]])
    C = XtX / 3.0
    assert np.allclose(C, [[30.0, 24.0], [24.0, 30.0]])

    evals = np.linalg.eigvalsh(C)[::-1]
    assert np.allclose(evals, [54.0, 6.0])

    _, s, _ = np.linalg.svd(X_til, full_matrices=False)
    assert np.allclose(s, [9.0 * math.sqrt(2.0), 3.0 * math.sqrt(2.0)])

    v1 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    v2 = np.array([1.0, -1.0]) / math.sqrt(2.0)
    assert np.allclose(C @ v1, 54.0 * v1)
    assert np.allclose(C @ v2, 6.0 * v2)

    z1 = X_til @ v1
    assert np.allclose(z1, np.array([9.0, 9.0, -9.0, -9.0]) / math.sqrt(2.0))
    X1 = np.outer(z1, v1)
    expected_X1 = np.array([
        [4.5, 4.5],
        [4.5, 4.5],
        [-4.5, -4.5],
        [-4.5, -4.5],
    ])
    assert np.allclose(X1, expected_X1)

    res = X_til - X1
    assert np.allclose(np.abs(res), 1.5)
    err_sq = float(np.linalg.norm(res, ord="fro") ** 2)
    assert np.isclose(err_sq, 18.0)
    assert np.isclose(err_sq, s[1] ** 2)
    var_ratio = evals[0] / np.sum(evals)
    assert np.isclose(var_ratio, 0.9)


def verify_checkpoint_1() -> float:
    """Valida Checkpoint 1: N=5, sigma=[8, 4, 4, 2] -> lambda_1=16, 64% da variancia."""
    N = 5
    sigmas = np.array([8.0, 4.0, 4.0, 2.0])
    lambdas = (sigmas ** 2) / (N - 1)
    assert np.allclose(lambdas, [16.0, 4.0, 4.0, 1.0])
    total_energy = float(np.sum(sigmas ** 2))
    assert np.isclose(total_energy, 100.0)
    frac_pc1 = float((sigmas[0] ** 2) / total_energy)
    assert np.isclose(frac_pc1, 0.64)

    # Traps: 64 (esqueceu dividir por N-1), 12.8 (dividiu por N=5), 8 (sigma_1)
    assert np.isclose(sigmas[0] ** 2, 64.0)
    assert np.isclose((sigmas[0] ** 2) / N, 12.8)
    assert np.isclose(sigmas[0], 8.0)
    return float(lambdas[0])


def verify_section_2_compression() -> None:
    """Valida as contagens de compressao SVD da Secao 2."""
    # Imagem 1000 x 1000 com k = 50
    m1, n1, k1 = 1000, 1000, 50
    params1 = k1 * (m1 + n1 + 1)
    assert params1 == 100_050
    rho1 = params1 / (m1 * n1)
    assert np.isclose(rho1, 0.10005)
    assert (n1 * (2 * n1 + 1)) / (n1 * n1) > 2.0

    # Malha de sensores 1000 x 50 com k = 2 e E(2) = 0.99
    m2, n2, k2 = 1000, 50, 2
    params2 = k2 * (m2 + n2 + 1)
    assert params2 == 2_102
    rho2 = params2 / (m2 * n2)
    assert np.isclose(rho2, 0.04204)
    compression_factor = (m2 * n2) / params2
    assert np.isclose(compression_factor, 23.78686964795433, atol=1e-9)
    rel_err = math.sqrt(1.0 - 0.99)
    assert np.isclose(rel_err, 0.1)

    # Verifica exatamente as series do grafico cap18-chart-compressao-sensores
    sigma_sq = np.array([80.0, 19.0] + [1.0 / 48.0] * 48)
    assert np.isclose(np.sum(sigma_sq), 100.0)
    ks = [1, 2, 5, 10, 20, 30, 40, 48]
    chart_energy = [80.0, 99.0, 99.06, 99.17, 99.38, 99.58, 99.79, 99.96]
    chart_storage = [2.1, 4.2, 10.51, 21.02, 42.04, 63.06, 84.08, 100.9]
    for k, e_chart, r_chart in zip(ks, chart_energy, chart_storage):
        e_exact = float(np.sum(sigma_sq[:k]) / np.sum(sigma_sq) * 100.0)
        r_exact = float(k * (m2 + n2 + 1) / (m2 * n2) * 100.0)
        assert abs(round(e_exact, 2) - e_chart) <= 1e-9
        assert abs(round(r_exact, 2) - r_chart) <= 1e-9


def verify_section_3_laplacian() -> None:
    """Valida K_2 e a identidade de energia x^T L x = sum_{(i,j) in E} (x_i - x_j)^2."""
    A_k2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    L_k2 = np.diag(A_k2.sum(axis=1)) - A_k2
    assert np.allclose(L_k2, [[1.0, -1.0], [-1.0, 1.0]])
    for x in [np.array([3.0, -2.0]), np.array([4.0, 4.0])]:
        assert np.isclose(float(x @ L_k2 @ x), float((x[0] - x[1]) ** 2))

    # Teste em grafo aleatorio ponderado de 7 vertices
    rng = np.random.default_rng(1803)
    W = rng.uniform(0.5, 3.0, size=(7, 7))
    W = np.triu(W, k=1)
    W = W + W.T
    L = np.diag(W.sum(axis=1)) - W
    x = rng.normal(size=7)
    quad = float(x @ L @ x)
    edge_sum = sum(
        float(W[i, j]) * float((x[i] - x[j]) ** 2)
        for i in range(7)
        for j in range(i + 1, 7)
    )
    assert np.isclose(quad, edge_sum, atol=1e-12)
    assert np.allclose(L @ np.ones(7), 0.0, atol=1e-12)


def verify_worked_example_2() -> None:
    """Valida o Exemplo 18.2: dois triangulos ligados pela ponte {3, 4} (6 sensores)."""
    A = np.zeros((6, 6), dtype=np.float64)
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    L = np.diag(A.sum(axis=1)) - A

    expected_L = np.array([
        [2, -1, -1, 0, 0, 0],
        [-1, 2, -1, 0, 0, 0],
        [-1, -1, 3, -1, 0, 0],
        [0, 0, -1, 3, -1, -1],
        [0, 0, 0, -1, 2, -1],
        [0, 0, 0, -1, -1, 2],
    ], dtype=np.float64)
    assert np.allclose(L, expected_L)

    evals, evecs = np.linalg.eigh(L)
    lam2_exact = (5.0 - math.sqrt(17.0)) / 2.0
    lam6_exact = (5.0 + math.sqrt(17.0)) / 2.0
    expected_spec = np.array([0.0, lam2_exact, 3.0, 3.0, 3.0, lam6_exact])
    assert np.allclose(evals, expected_spec, atol=1e-12)
    assert np.isclose(lam2_exact, 0.4384471871911697, atol=1e-12)
    assert np.isclose(lam6_exact, 4.561552812808831, atol=1e-12)

    # Vetor de Fiedler exato
    ratio_ba = (math.sqrt(17.0) - 3.0) / 2.0
    assert np.isclose(ratio_ba, 0.5615528128088303, atol=1e-12)
    v2_formula = np.array([1.0, 1.0, ratio_ba, -ratio_ba, -1.0, -1.0])
    v2_formula /= np.linalg.norm(v2_formula)
    v2_num = evecs[:, 1]
    if v2_num[0] < 0:
        v2_num = -v2_num
    assert np.allclose(v2_num, v2_formula, atol=1e-12)
    assert np.all(v2_num[:3] > 0) and np.all(v2_num[3:] < 0)

    # Romper a ponte {3, 4} faz lambda_2 = 0 (2 componentes conexas)
    A_cut = A.copy()
    A_cut[2, 3] = A_cut[3, 2] = 0.0
    L_cut = np.diag(A_cut.sum(axis=1)) - A_cut
    evals_cut = np.linalg.eigvalsh(L_cut)
    assert np.allclose(evals_cut[:2], [0.0, 0.0], atol=1e-12)
    assert np.allclose(evals_cut[2:], [3.0, 3.0, 3.0, 3.0], atol=1e-12)


def verify_checkpoint_2() -> float:
    """Valida Checkpoint 2: grafo real K_1 U P_3 U C_4 com espectro {0,0,0,1,2,2,3,4}."""
    # Vertice 0: K_1; vertices 1-2-3: P_3; vertices 4-5-6-7-4: C_4
    A = np.zeros((8, 8), dtype=np.float64)
    edges = [(1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (7, 4)]
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    L = np.diag(A.sum(axis=1)) - A
    evals = np.linalg.eigvalsh(L)
    expected_spec = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 4.0])
    assert np.allclose(evals, expected_spec, atol=1e-12)

    n_components = int(np.sum(np.abs(evals) < 1e-10))
    assert n_components == 3
    sum_degrees = float(np.trace(L))
    assert np.isclose(sum_degrees, 12.0)
    assert np.isclose(float(np.sum(evals)), 12.0)
    assert len(edges) == 6  # trap 6 (numero de arestas)
    return sum_degrees


def verify_codewalk() -> None:
    """Valida os resultados numericos do codewalk executavel (PCA SVD vs eigh e Fiedler)."""
    eps = 1e-9
    X = np.array([
        [10.0 + 1.0, 20.0 + 1.0 + eps],
        [10.0 + 1.0, 20.0 + 1.0 - eps],
        [10.0 - 1.0, 20.0 - 1.0 - eps],
        [10.0 - 1.0, 20.0 - 1.0 + eps],
    ], dtype=np.float64)
    X_til = X - X.mean(axis=0, keepdims=True)
    _, s_svd, _ = np.linalg.svd(X_til, full_matrices=False)
    C = (X_til.T @ X_til) / (X_til.shape[0] - 1)
    lam_eigh, _ = np.linalg.eigh(C)
    s_cov = np.sqrt(np.maximum(lam_eigh[::-1], 0.0) * (X_til.shape[0] - 1))

    # Valor exato de sigma_2: matriz centrada tem linhas [1, 1+eps], [1, 1-eps], [-1, -1-eps], [-1, -1+eps]
    # Note que (1, 1+eps) - (1, 1-eps) da componente ortogonal em [0, eps] de norma 2*eps na coluna 2,
    # mas projetada perpendicularmente a [1, 1]/sqrt(2) tem valor singular exato sqrt(2) * eps!
    sigma2_exact = math.sqrt(2.0) * eps
    assert np.isclose(s_svd[1], sigma2_exact, rtol=1e-5)
    # Em float64, formar C perde o modo 1e-9 completamente (erro relativo enorme)
    assert abs(s_cov[1] - sigma2_exact) / sigma2_exact > 0.5

    # Parte 2: rede de 6 sensores sob w = 1.0 e w = 0.1
    def fiedler_partition(bridge_weight: float) -> tuple[float, np.ndarray]:
        A = np.zeros((6, 6), dtype=np.float64)
        for i, j in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]:
            A[i, j] = A[j, i] = 1.0
        A[2, 3] = A[3, 2] = bridge_weight
        L = np.diag(A.sum(axis=1)) - A
        evals, evecs = np.linalg.eigh(L)
        v2 = evecs[:, 1]
        if v2[0] < 0:
            v2 = -v2
        return float(evals[1]), v2

    lam2_1, v2_1 = fiedler_partition(1.0)
    lam2_01, v2_01 = fiedler_partition(0.1)
    lam2_01_exact = (3.2 - math.sqrt(9.44)) / 2.0
    assert np.isclose(lam2_1, (5.0 - math.sqrt(17.0)) / 2.0, atol=1e-12)
    assert np.isclose(lam2_1, 0.4384471871911697, atol=1e-4)
    assert np.isclose(lam2_01, lam2_01_exact, atol=1e-12)
    assert np.isclose(lam2_01, 0.0637708504065382, atol=1e-4)
    assert [i + 1 for i, val in enumerate(v2_1) if val > 0] == [1, 2, 3]
    assert [i + 1 for i, val in enumerate(v2_01) if val > 0] == [1, 2, 3]


def verify_ex_01() -> float:
    """Valida Exercicio 1: imagem 200x100, ||A||_F = 50, sum_{j<=10} sigma_j^2 = 2400."""
    m, n, k = 200, 100, 10
    total_entries = m * n
    assert total_entries == 20_000
    stored = k * (m + n + 1)
    assert stored == 3_010
    rho = stored / total_entries
    assert np.isclose(rho, 0.1505)
    assert np.isclose(total_entries / stored, 6.644518272425249, atol=1e-9)

    k_max = (total_entries - 1) // (m + n + 1)
    assert k_max == 66
    assert 66 * 301 == 19_866 < 20_000 < 20_167 == 67 * 301

    norm_f_sq = 50.0 ** 2
    energy_k = 2_400.0
    err_sq = norm_f_sq - energy_k
    assert np.isclose(err_sq, 100.0)
    err_abs = math.sqrt(err_sq)
    assert np.isclose(err_abs, 10.0)
    rel_err = err_abs / 50.0
    assert np.isclose(rel_err, 0.2)

    # Traps: 0.04 (1 - E(10)), 0.96 (E(10)), 10 (erro absoluto)
    assert np.isclose(1.0 - energy_k / norm_f_sq, 0.04)
    assert np.isclose(energy_k / norm_f_sq, 0.96)
    return rel_err


def verify_ex_02() -> float:
    """Valida Exercicio 2: PCA 5x2 em dados nao centrados e comparacao sem centragem."""
    X = np.array([
        [15.0, 15.0],
        [17.0, 11.0],
        [10.0, 10.0],
        [3.0, 9.0],
        [5.0, 5.0],
    ])
    mu = X.mean(axis=0)
    assert np.allclose(mu, [10.0, 10.0])

    X_til = X - mu
    assert np.allclose(X_til.T @ X_til, [[148.0, 64.0], [64.0, 52.0]])
    C = (X_til.T @ X_til) / 4.0
    assert np.allclose(C, [[37.0, 16.0], [16.0, 13.0]])

    evals = np.linalg.eigvalsh(C)[::-1]
    assert np.allclose(evals, [45.0, 5.0])
    _, s, _ = np.linalg.svd(X_til, full_matrices=False)
    assert np.allclose(s, [6.0 * math.sqrt(5.0), 2.0 * math.sqrt(5.0)])

    v1 = np.array([2.0, 1.0]) / math.sqrt(5.0)
    v2 = np.array([-1.0, 2.0]) / math.sqrt(5.0)
    assert np.allclose(C @ v1, 45.0 * v1)
    assert np.allclose(C @ v2, 5.0 * v2)

    z1 = X_til @ v1
    assert np.allclose(z1, np.array([3.0, 3.0, 0.0, -3.0, -3.0]) * math.sqrt(5.0))
    X1 = np.outer(z1, v1)
    expected_X1 = np.array([
        [6.0, 3.0],
        [6.0, 3.0],
        [0.0, 0.0],
        [-6.0, -3.0],
        [-6.0, -3.0],
    ])
    assert np.allclose(X1, expected_X1)
    err_sq = float(np.linalg.norm(X_til - X1, ord="fro") ** 2)
    assert np.isclose(err_sq, 20.0)
    assert np.isclose(float(np.linalg.norm(X1, ord="fro") ** 2), 180.0)
    assert np.isclose(evals[0] / np.sum(evals), 0.9)

    # Sem centragem: X^T X = X_til^T X_til + 5 mu mu^T
    XtX_raw = X.T @ X
    assert np.allclose(XtX_raw, [[648.0, 564.0], [564.0, 552.0]])
    assert np.allclose(XtX_raw, X_til.T @ X_til + 5.0 * np.outer(mu, mu))

    # Traps: 5 (lambda_2), 180 (sigma_1^2), sqrt(20) (norma sem quadrado)
    assert np.isclose(evals[1], 5.0)
    assert np.isclose(s[0] ** 2, 180.0)
    assert np.isclose(math.sqrt(20.0), 4.47213595499958)
    return err_sq


def verify_ex_03() -> float:
    """Valida Exercicio 3: caminho P_4 com ponte central de peso w."""
    def laplacian_p4(w: float) -> np.ndarray:
        return np.array([
            [1.0, -1.0, 0.0, 0.0],
            [-1.0, 1.0 + w, -w, 0.0],
            [0.0, -w, 1.0 + w, -1.0],
            [0.0, 0.0, -1.0, 1.0],
        ])

    for w in (0.1, 0.75, 1.0, 5.0, 100.0):
        L = laplacian_p4(w)
        assert np.allclose(L @ np.ones(4), 0.0)
        evals = np.linalg.eigvalsh(L)
        lam_minus = 1.0 + w - math.sqrt(w * w + 1.0)
        lam_plus = 1.0 + w + math.sqrt(w * w + 1.0)
        expected = np.sort([0.0, 2.0, lam_minus, lam_plus])
        assert np.allclose(evals, expected, atol=1e-11)
        assert lam_minus < 1.0

    # Caso especifico w = 3/4
    L_34 = laplacian_p4(0.75)
    evals_34, evecs_34 = np.linalg.eigh(L_34)
    assert np.allclose(evals_34, [0.0, 0.5, 2.0, 3.0], atol=1e-12)
    v2 = evecs_34[:, 1]
    if v2[0] < 0:
        v2 = -v2
    v2_expected = np.array([2.0, 1.0, -1.0, -2.0]) / math.sqrt(10.0)
    assert np.allclose(v2, v2_expected, atol=1e-12)

    # Limite w -> inf aproxima lambda_2(P_3) = 1
    assert np.isclose(1.0 + 1e5 - math.sqrt(1e10 + 1.0), 1.0, atol=1e-4)
    return float(evals_34[1])


def verify_ex_04() -> None:
    """Valida Exercicio 4: claim_eval sobre rotacao, reescalonamento diagonal e cota 2*d_max."""
    # (i) Rotacao ortogonal Q preserva autovalores e roda autovetores por Q^T
    rng = np.random.default_rng(1804)
    X_raw = rng.normal(size=(8, 3))
    X_til = X_raw - X_raw.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    Y_til = X_til @ Q
    assert np.allclose(Y_til.mean(axis=0), 0.0, atol=1e-12)
    Cx = (X_til.T @ X_til) / 7.0
    Cy = (Y_til.T @ Y_til) / 7.0
    assert np.allclose(Cy, Q.T @ Cx @ Q, atol=1e-12)
    ex, Vx = np.linalg.eigh(Cx)
    ey, _ = np.linalg.eigh(Cy)
    assert np.allclose(ex, ey, atol=1e-12)
    for j in range(3):
        vj_y = Q.T @ Vx[:, j]
        assert np.allclose(Cy @ vj_y, ex[j] * vj_y, atol=1e-12)

    # (ii) Contraexemplo de reescalonamento diagonal D
    X_ce = np.array([
        [2.0, 1.0],
        [1.0, 2.0],
        [-2.0, -1.0],
        [-1.0, -2.0],
    ])
    assert np.allclose(X_ce.mean(axis=0), 0.0)
    XtX = X_ce.T @ X_ce
    assert np.allclose(XtX, [[10.0, 8.0], [8.0, 10.0]])
    D = np.diag([2.0, 1.0])
    YtY = D @ XtX @ D
    assert np.allclose(YtY, [[40.0, 16.0], [16.0, 10.0]])
    cand = np.array([2.0, 1.0])
    prod = YtY @ cand
    assert np.allclose(prod, [96.0, 42.0])
    assert not np.isclose(prod[0] / cand[0], prod[1] / cand[1])

    # (iii) Soma dos autovalores par e lambda_max <= 2 d_max (justo em K_{d,d})
    A_k22 = np.array([
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [1, 1, 0, 0],
        [1, 1, 0, 0],
    ], dtype=np.float64)
    L_k22 = np.diag(A_k22.sum(axis=1)) - A_k22
    e_k22 = np.linalg.eigvalsh(L_k22)
    d_max = int(np.max(A_k22.sum(axis=1)))
    assert np.isclose(np.sum(e_k22), 2 * 4)
    assert np.isclose(e_k22[-1], 2 * d_max)


def verify_ex_05() -> float:
    """Valida Exercicio 5: matriz de incidencia B, L = B^T B e grafo triangulo + cauda (paw)."""
    B = np.array([
        [-1.0, 1.0, 0.0, 0.0],   # 1 -> 2
        [0.0, -1.0, 1.0, 0.0],   # 2 -> 3
        [1.0, 0.0, -1.0, 0.0],   # 3 -> 1
        [0.0, 0.0, -1.0, 1.0],   # 3 -> 4
    ])
    L = B.T @ B
    expected_L = np.array([
        [2.0, -1.0, -1.0, 0.0],
        [-1.0, 2.0, -1.0, 0.0],
        [-1.0, -1.0, 3.0, -1.0],
        [0.0, 0.0, -1.0, 1.0],
    ])
    assert np.allclose(L, expected_L)

    # Invariancia por inversao de orientacao de arestas
    signs = np.diag([1.0, -1.0, 1.0, -1.0])
    B_flipped = signs @ B
    assert np.allclose(B_flipped.T @ B_flipped, L)

    # Espaco de ciclos N(B^T)
    y_cycle = np.array([1.0, 1.0, 1.0, 0.0])
    assert np.allclose(B.T @ y_cycle, 0.0)
    assert np.linalg.matrix_rank(B) == 3

    # Espectro exato {0, 1, 3, 4} e valores singulares de B: {2, sqrt(3), 1, 0}
    evals = np.linalg.eigvalsh(L)
    assert np.allclose(evals, [0.0, 1.0, 3.0, 4.0], atol=1e-12)
    s_B = np.linalg.svd(B, compute_uv=False)
    assert np.allclose(s_B, [2.0, math.sqrt(3.0), 1.0, 0.0], atol=1e-12)
    assert np.isclose(float(np.sum(s_B ** 2)), float(np.linalg.norm(B, ord="fro") ** 2))
    assert np.isclose(float(np.trace(L)), 8.0)
    return float(evals[1])


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap18.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_pca_svd()
    verify_worked_example_1()
    chk1_val = verify_checkpoint_1()
    verify_section_2_compression()
    verify_section_3_laplacian()
    verify_worked_example_2()
    chk2_val = verify_checkpoint_2()
    verify_codewalk()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap18-chk-pca-espectro": chk1_val,
        "cap18-chk-laplaciana-espectro": chk2_val,
        "cap18-ex-01": ex01_val,
        "cap18-ex-02": ex02_val,
        "cap18-ex-03": ex03_val,
        "cap18-ex-05": ex05_val,
    })
    print("cap18_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
