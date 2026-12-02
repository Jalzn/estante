"""Script de verificacao computacional do Capitulo 03 (cap03.yaml).

Valida 100% dos calculos numericos de exemplos trabalhados, checkpoints,
armadilhas (pitfalls) e solucoes de exercicios usando Python 3.9+ e NumPy.
"""

from typing import Tuple
import numpy as np


def affine_moments(
    mu: np.ndarray,
    sigma: np.ndarray,
    a_mat: np.ndarray,
    b_vec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula E[Ax + b] e Cov(Ax + b) = A Sigma A^T."""
    return a_mat @ mu + b_vec, a_mat @ sigma @ a_mat.T


def entropy(p: np.ndarray) -> float:
    """Entropia de Shannon H(P) em nats (0 ln 0 = 0)."""
    p = np.asarray(p, dtype=float)
    mask = p > 0.0
    return float(-np.sum(p[mask] * np.log(p[mask])))


def cross_entropy(p: np.ndarray, q: np.ndarray) -> float:
    """Entropia cruzada H(P, Q) em nats."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if np.any((p > 0.0) & (q <= 0.0)):
        return float(np.inf)
    mask = p > 0.0
    return float(-np.sum(p[mask] * np.log(q[mask])))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Divergencia de Kullback-Leibler D_KL(P || Q) em nats."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if np.any((p > 0.0) & (q <= 0.0)):
        return float(np.inf)
    mask = p > 0.0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def verify_worked_example_1() -> None:
    """Valida Exemplo 3.1 (cap03-ex-trab-covariancia)."""
    mu = np.array([1.0, -2.0])
    sigma = np.array([[4.0, 1.0], [1.0, 2.0]])
    a_mat = np.array([[1.0, -1.0], [2.0, 1.0]])
    b_vec = np.array([3.0, 0.0])

    mu_y, sigma_y = affine_moments(mu, sigma, a_mat, b_vec)
    a_sigma = a_mat @ sigma

    assert np.allclose(mu_y, np.array([6.0, 0.0]), atol=1e-12)
    assert np.allclose(a_sigma, np.array([[3.0, -1.0], [9.0, 4.0]]), atol=1e-12)
    assert np.allclose(sigma_y, np.array([[4.0, 5.0], [5.0, 22.0]]), atol=1e-12)
    assert np.allclose(sigma_y, sigma_y.T, atol=1e-12)

    det_sigma_y = float(np.linalg.det(sigma_y))
    assert np.isclose(det_sigma_y, 63.0, atol=1e-12)
    assert np.isclose(
        det_sigma_y,
        (np.linalg.det(a_mat) ** 2) * np.linalg.det(sigma),
        atol=1e-12,
    )

    eigvals = np.linalg.eigvalsh(sigma_y)
    assert np.all(eigvals > 0.0)
    assert np.allclose(eigvals, np.array([2.7044, 23.2956]), atol=1e-4)


def verify_checkpoint_1() -> None:
    """Valida Checkpoint 1 (cap03-chk-jensen-log)."""
    vals = np.array([1.0, 9.0])
    probs = np.array([0.5, 0.5])

    e_x = float(np.sum(probs * vals))
    ln_e_x = float(np.log(e_x))
    e_ln_x = float(np.sum(probs * np.log(vals)))

    assert np.isclose(e_x, 5.0, atol=1e-12)
    assert np.isclose(ln_e_x, np.log(5.0), atol=1e-12)
    assert np.isclose(ln_e_x, 1.6094, atol=1e-4)
    assert np.isclose(e_ln_x, np.log(3.0), atol=1e-12)
    assert np.isclose(e_ln_x, 1.0986, atol=1e-4)
    assert e_ln_x < ln_e_x
    assert np.isclose(ln_e_x - e_ln_x, np.log(5.0 / 3.0), atol=1e-12)
    assert np.isclose(ln_e_x - e_ln_x, 0.5108, atol=1e-4)


def verify_worked_example_2() -> None:
    """Valida Exemplo 3.2 (cap03-ex-trab-mle-map-gauss)."""
    n = 4
    sigma2 = 2.0
    tau2 = 1.0
    # Amostra sintetica de 4 pontos com media exata [3, -1]
    x_data = np.array([
        [4.0, 0.0],
        [2.0, -2.0],
        [5.0, -1.0],
        [1.0, -1.0],
    ])
    x_bar = np.mean(x_data, axis=0)
    assert np.allclose(x_bar, np.array([3.0, -1.0]), atol=1e-12)

    theta_mle = x_bar
    factor = (n / sigma2) / (n / sigma2 + 1.0 / tau2)
    theta_map = factor * x_bar

    assert np.isclose(factor, 2.0 / 3.0, atol=1e-12)
    assert np.allclose(theta_mle, np.array([3.0, -1.0]), atol=1e-12)
    assert np.allclose(theta_map, np.array([2.0, -2.0 / 3.0]), atol=1e-12)

    # Checagem numerica do gradiente de J_MAP em theta_map
    def j_map(theta: np.ndarray) -> float:
        data_term = 0.5 / sigma2 * np.sum((x_data - theta) ** 2)
        prior_term = 0.5 / tau2 * np.sum(theta ** 2)
        return float(data_term + prior_term)

    eps = 1e-6
    grad_fd = np.zeros(2)
    for j in range(2):
        e_j = np.zeros(2)
        e_j[j] = eps
        grad_fd[j] = (j_map(theta_map + e_j) - j_map(theta_map - e_j)) / (2.0 * eps)
    assert np.allclose(grad_fd, np.zeros(2), atol=1e-7)

    hess = (n / sigma2 + 1.0 / tau2) * np.eye(2)
    assert np.allclose(hess, 3.0 * np.eye(2), atol=1e-12)
    assert np.all(np.linalg.eigvalsh(hess) > 0.0)


def verify_lab_and_pitfall() -> None:
    """Valida numeros do lab KL e do pitfall (cap03-lab-divergencia-kl, cap03-pitfall-kl-nao-metrica)."""
    p_lab = np.array([0.6, 0.3, 0.1])
    q_lab = np.array([0.34, 0.33, 0.33])

    h_p = entropy(p_lab)
    h_pq = cross_entropy(p_lab, q_lab)
    kl_pq = kl_divergence(p_lab, q_lab)
    kl_qp = kl_divergence(q_lab, p_lab)

    assert np.isclose(h_p, 0.8979, atol=1e-4)
    assert np.isclose(h_pq, 1.0908, atol=1e-4)
    assert np.isclose(kl_pq, h_pq - h_p, atol=1e-12)
    assert np.isclose(kl_pq, 0.1928, atol=1e-4)
    assert np.isclose(kl_qp, 0.2323, atol=1e-4)
    assert not np.isclose(kl_pq, kl_qp)

    # Falha na desigualdade triangular
    p_t = np.array([0.9, 0.1])
    m_t = np.array([0.5, 0.5])
    q_t = np.array([0.1, 0.9])

    d_pq = kl_divergence(p_t, q_t)
    d_pm = kl_divergence(p_t, m_t)
    d_mq = kl_divergence(m_t, q_t)

    assert np.isclose(d_pq, 1.7578, atol=1e-4)
    assert np.isclose(d_pm, 0.3681, atol=1e-4)
    assert np.isclose(d_mq, 0.5108, atol=1e-4)
    assert np.isclose(d_pm + d_mq, 0.8789, atol=1e-4)
    assert np.isclose(d_pq / (d_pm + d_mq), 2.0, atol=1e-12)
    assert d_pq > d_pm + d_mq

    # Limite de divergencia no predict_prompt do lab
    p_pred = np.array([0.5, 0.3, 0.2])
    q_zero = np.array([0.6, 0.4, 0.0])
    assert np.isinf(kl_divergence(p_pred, q_zero))
    assert np.isfinite(kl_divergence(q_zero, p_pred))


def verify_checkpoint_2() -> None:
    """Valida Checkpoint 2 (cap03-chk-gibbs-impossivel)."""
    p = np.array([0.5, 0.5])
    h_p = entropy(p)
    assert np.isclose(h_p, np.log(2.0), atol=1e-12)
    assert np.isclose(h_p, 0.6931, atol=1e-4)
    assert 0.55 - h_p < 0.0
    assert np.isclose(0.55 - h_p, -0.1431, atol=1e-4)


def verify_ex_01() -> None:
    """Valida Exercicio 1 (cap03-ex-01)."""
    p = np.array([0.5, 0.4, 0.1])
    q = np.array([0.25, 0.25, 0.5])

    h_p = entropy(p)
    h_pq = cross_entropy(p, q)
    kl_pq = kl_divergence(p, q)
    kl_qp = kl_divergence(q, p)

    assert np.isclose(h_p, 0.9433, atol=1e-4)
    assert np.isclose(h_pq, 1.3170, atol=1e-4)
    assert np.isclose(kl_pq, 0.3736, atol=1e-4)
    assert np.isclose(kl_pq, h_pq - h_p, atol=1e-12)
    assert np.isclose(kl_qp, 0.5139, atol=1e-4)
    assert h_p < np.log(3.0)
    assert np.isclose(0.5 * np.log(5.0), 0.8047, atol=1e-4)


def verify_ex_02() -> None:
    """Valida Exercicio 2 (cap03-ex-02)."""
    def g(theta: float) -> float:
        return float(4.0 * np.log(theta) + np.log(1.0 - theta) + np.log(6.0))

    theta_map = 4.0 / 5.0
    assert np.isclose(theta_map, 0.8, atol=1e-12)

    eps = 1e-6
    g_prime_fd = (g(theta_map + eps) - g(theta_map - eps)) / (2.0 * eps)
    g_second_fd = (g(theta_map + eps) - 2.0 * g(theta_map) + g(theta_map - eps)) / (eps ** 2)
    g_second_exact = -4.0 / (theta_map ** 2) - 1.0 / ((1.0 - theta_map) ** 2)

    assert np.isclose(g_prime_fd, 0.0, atol=1e-6)
    assert np.isclose(g_second_exact, -31.25, atol=1e-12)
    assert np.isclose(g_second_fd, g_second_exact, atol=1e-3)


def verify_ex_03() -> None:
    """Valida Exercicio 3 (cap03-ex-03)."""
    sigma_x = np.array([[1.0, 0.5], [0.5, 1.0]])
    w1 = np.array([1.0, -1.0])
    w2 = np.array([1.0, 1.0])

    var1 = float(w1 @ sigma_x @ w1)
    var2 = float(w2 @ sigma_x @ w2)
    eigvals = np.linalg.eigvalsh(sigma_x)

    assert np.isclose(var1, 1.0, atol=1e-12)
    assert np.isclose(var2, 3.0, atol=1e-12)
    assert np.allclose(eigvals, np.array([0.5, 1.5]), atol=1e-12)
    assert np.isclose(var1 / 9.0, 1.0 / 9.0, atol=1e-12)
    assert np.isclose(var1 / 9.0, 0.1111, atol=1e-4)
    assert np.isclose(var2 / 9.0, 1.0 / 3.0, atol=1e-12)
    assert np.isclose(var2 / 9.0, 0.3333, atol=1e-4)


def verify_ex_04() -> None:
    """Valida Exercicio 4 (cap03-ex-04): entropia maxima em alfabeto finito."""
    rng = np.random.default_rng(42)
    for k in [1, 2, 3, 5, 10]:
        u = np.full(k, 1.0 / k)
        h_u = entropy(u)
        assert np.isclose(h_u, np.log(k), atol=1e-12)
        for _ in range(20):
            p = rng.dirichlet(np.ones(k))
            kl_pu = kl_divergence(p, u)
            h_p = entropy(p)
            assert np.isclose(kl_pu, np.log(k) - h_p, atol=1e-12)
            assert h_p <= np.log(k) + 1e-12


def verify_ex_05() -> None:
    """Valida Exercicio 5 (cap03-ex-05): MAP gaussiano em regressao linear."""
    x_mat = np.array([[1.0, 1.0], [2.0, 2.0]])
    y_vec = np.array([2.0, 4.0])
    lam = 1.0

    xtx = x_mat.T @ x_mat
    xty = x_mat.T @ y_vec
    hess = xtx + lam * np.eye(2)
    w_map = np.linalg.solve(hess, xty)

    assert np.allclose(xtx, np.array([[5.0, 5.0], [5.0, 5.0]]), atol=1e-12)
    assert np.allclose(xty, np.array([10.0, 10.0]), atol=1e-12)
    assert np.allclose(hess, np.array([[6.0, 5.0], [5.0, 6.0]]), atol=1e-12)
    assert np.allclose(w_map, np.array([10.0 / 11.0, 10.0 / 11.0]), atol=1e-12)
    assert np.allclose(w_map, np.array([0.9091, 0.9091]), atol=1e-4)
    assert np.allclose(hess @ w_map, xty, atol=1e-12)
    assert np.allclose(x_mat @ w_map, np.array([20.0 / 11.0, 40.0 / 11.0]), atol=1e-12)

    eigs_xtx = np.linalg.eigvalsh(xtx)
    eigs_hess = np.linalg.eigvalsh(hess)
    kappa_hess = float(eigs_hess[-1] / eigs_hess[0])

    assert np.allclose(eigs_xtx, np.array([0.0, 10.0]), atol=1e-12)
    assert np.allclose(eigs_hess, np.array([1.0, 11.0]), atol=1e-12)
    assert np.isclose(kappa_hess, 11.0, atol=1e-12)

    # Checagem numerica do gradiente de J(w) em w_map
    def j_obj(w: np.ndarray) -> float:
        r = x_mat @ w - y_vec
        return float(0.5 * np.dot(r, r) + 0.5 * lam * np.dot(w, w))

    eps = 1e-6
    grad_fd = np.zeros(2)
    for j in range(2):
        e_j = np.zeros(2)
        e_j[j] = eps
        grad_fd[j] = (j_obj(w_map + e_j) - j_obj(w_map - e_j)) / (2.0 * eps)
    assert np.allclose(grad_fd, np.zeros(2), atol=1e-7)


def main() -> None:
    verify_worked_example_1()
    verify_checkpoint_1()
    verify_worked_example_2()
    verify_lab_and_pitfall()
    verify_checkpoint_2()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("cap03_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
