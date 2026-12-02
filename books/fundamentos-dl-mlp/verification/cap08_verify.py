"""Verificacao computacional completa do Capitulo 08
(Vetores aleatorios, covariancia, desigualdades e inferencia MLE/MAP).

Executa assercoes sobre:
- Animacao Manim (covariancia-transformacao-afim): A A^T e autovalores
- Armadilha (covariancia zero sem independencia: X em {-1, 0, 1}, Y = X^2)
- Exemplo 8.1 (propagacao afim de media e covariancia)
- Checkpoint 1 (Jensen para ln e taxa 1/(n eps^2) da LGN)
- Exemplo 8.2 (MLE vs. MAP da media sob prior gaussiano)
- Checkpoint 2 (limites de lambda = sigma^2 / tau^2)
- Codewalk executavel (cap08-code-cov-mle-map)
- Exercicios 1 a 5
"""

import math
from typing import Tuple
import numpy as np


def verify_manim_affine_covariance() -> None:
    """Animacao Manim: A = [[1.5, 0.7], [0.5, 0.9]], b = [1.4, 0.8]."""
    A = np.array([[1.5, 0.7], [0.5, 0.9]])
    sigma_y = A @ A.T
    expected = np.array([[2.74, 1.38], [1.38, 1.06]])
    assert np.allclose(sigma_y, expected, atol=1e-12)
    assert math.isclose(float(np.trace(sigma_y)), 3.80, rel_tol=1e-12)
    assert math.isclose(float(np.linalg.det(sigma_y)), 1.00, rel_tol=1e-12)

    eigvals = np.linalg.eigvalsh(sigma_y)[::-1]
    l1 = (3.80 + math.sqrt(3.80 ** 2 - 4.0)) / 2.0
    l2 = (3.80 - math.sqrt(3.80 ** 2 - 4.0)) / 2.0
    assert np.allclose(eigvals, [l1, l2], atol=1e-12)
    assert math.isclose(l1, 3.515549442140351, rel_tol=1e-12)
    assert math.isclose(l2, 0.2844505578596488, rel_tol=1e-12)
    print(f"[OK] Animacao Manim: tr={np.trace(sigma_y):.2f}, det={np.linalg.det(sigma_y):.2f}, eigvals=({l1:.4f}, {l2:.4f})")


def verify_pitfall_zero_cov_dependent() -> None:
    """Armadilha: X uniforme em {-1, 0, 1}, Y = X^2 => Cov(X, Y) = 0, mas dependentes."""
    x_vals = np.array([-1.0, 0.0, 1.0])
    y_vals = x_vals ** 2
    probs = np.array([1.0, 1.0, 1.0]) / 3.0

    ex = float(np.sum(probs * x_vals))
    ey = float(np.sum(probs * y_vals))
    exy = float(np.sum(probs * x_vals * y_vals))
    cov_xy = exy - ex * ey

    assert math.isclose(ex, 0.0, abs_tol=1e-15)
    assert math.isclose(ey, 2.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(cov_xy, 0.0, abs_tol=1e-15)
    # Mas P(Y=1 | X=0) = 0 != P(Y=1) = 2/3
    assert not math.isclose(0.0, 2.0 / 3.0)
    print(f"[OK] Armadilha Cov=0: E[X]={ex:.2f}, E[Y]={ey:.4f}, Cov(X,Y)={cov_xy:.2f}")


def verify_worked_example_1() -> None:
    """Exemplo 8.1: Propagacao afim de media e covariancia."""
    mu = np.array([1.0, -2.0])
    sigma = np.array([[4.0, 1.0], [1.0, 2.0]])
    A = np.array([[1.0, -1.0], [2.0, 1.0]])
    b = np.array([3.0, 0.0])

    mu_y = A @ mu + b
    a_sigma = A @ sigma
    sigma_y = a_sigma @ A.T

    assert np.allclose(mu_y, np.array([6.0, 0.0]), atol=1e-12)
    assert np.allclose(a_sigma, np.array([[3.0, -1.0], [9.0, 4.0]]), atol=1e-12)
    assert np.allclose(sigma_y, np.array([[4.0, 5.0], [5.0, 22.0]]), atol=1e-12)
    assert math.isclose(float(np.linalg.det(sigma_y)), 63.0, rel_tol=1e-12)
    assert math.isclose((float(np.linalg.det(A)) ** 2) * float(np.linalg.det(sigma)), 63.0, rel_tol=1e-12)

    eigvals = np.linalg.eigvalsh(sigma_y)
    assert np.allclose(eigvals, [13.0 - math.sqrt(106.0), 13.0 + math.sqrt(106.0)], atol=1e-12)
    assert math.isclose(float(eigvals[0]), 2.7043698590132904, rel_tol=1e-12)
    assert math.isclose(float(eigvals[1]), 23.29563014098671, rel_tol=1e-12)
    print(f"[OK] Exemplo 8.1: mu_y={mu_y}, det(Sigma_y)=63, eigvals={eigvals.round(4)}")


def verify_checkpoint_jensen_lgn() -> None:
    """Checkpoint 1: Jensen para ln(X) com X em {1, 9} equiprovavel e escala LGN."""
    ex = 0.5 * 1.0 + 0.5 * 9.0
    ln_ex = math.log(ex)
    e_lnx = 0.5 * math.log(1.0) + 0.5 * math.log(9.0)
    gap = ln_ex - e_lnx

    assert math.isclose(ex, 5.0, rel_tol=1e-12)
    assert math.isclose(ln_ex, math.log(5.0), rel_tol=1e-12)
    assert math.isclose(e_lnx, math.log(3.0), rel_tol=1e-12)
    assert math.isclose(gap, math.log(5.0 / 3.0), rel_tol=1e-12)
    assert ln_ex > e_lnx

    # Chebyshev na LGN: sigma^2 / (n * eps^2); reduzir eps por 2 => n' = 4n
    sigma2, n, eps = 1.0, 100, 0.2
    bound_1 = sigma2 / (n * (eps ** 2))
    bound_2 = sigma2 / ((4 * n) * ((eps / 2.0) ** 2))
    assert math.isclose(bound_1, bound_2, rel_tol=1e-12)
    print(f"[OK] Checkpoint 1: ln(E[X])={ln_ex:.4f}, E[ln X]={e_lnx:.4f}, gap={gap:.4f}, fator n=4")


def verify_worked_example_2() -> None:
    """Exemplo 8.2: MLE vs. MAP da media sob prior gaussiano."""
    n = 4.0
    sigma2 = 2.0
    tau2 = 1.0
    x_bar = np.array([3.0, -1.0])

    theta_mle = x_bar.copy()
    shrink = (n / sigma2) / (n / sigma2 + 1.0 / tau2)
    theta_map = shrink * x_bar
    hess_diag = n / sigma2 + 1.0 / tau2

    assert math.isclose(shrink, 2.0 / 3.0, rel_tol=1e-12)
    assert np.allclose(theta_mle, [3.0, -1.0], atol=1e-12)
    assert np.allclose(theta_map, [2.0, -2.0 / 3.0], atol=1e-12)
    assert math.isclose(hess_diag, 3.0, rel_tol=1e-12)
    print(f"[OK] Exemplo 8.2: shrink={shrink:.4f}, MAP={theta_map.round(4)}, H={hess_diag:.1f}*I_2")


def verify_codewalk() -> None:
    """Valida a logica do codewalk cap08-code-cov-mle-map."""
    def affine_moments(
        mu: np.ndarray, sigma: np.ndarray, a_mat: np.ndarray, b_vec: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        return a_mat @ mu + b_vec, a_mat @ sigma @ a_mat.T

    def ridge_map(X: np.ndarray, y: np.ndarray, sigma2: float, tau2: float) -> np.ndarray:
        lam = sigma2 / tau2
        d = X.shape[1]
        return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)

    A = np.array([[1.5, 0.7], [0.5, 0.9]])
    b = np.array([1.4, 0.8])
    mu_y, sigma_y = affine_moments(np.zeros(2), np.eye(2), A, b)

    rng = np.random.default_rng(808)
    samples_x = rng.standard_normal((50000, 2))
    samples_y = np.einsum("ij,nj->ni", A, samples_x) + b
    assert np.allclose(np.mean(samples_y, axis=0), mu_y, atol=0.03)
    assert np.allclose(np.cov(samples_y, rowvar=False), sigma_y, atol=0.05)

    X = np.array([[1.0, 1.0], [2.0, 2.0]])
    y = np.array([2.0, 4.0])
    w_map = ridge_map(X, y, sigma2=1.0, tau2=1.0)
    assert np.allclose(w_map, np.array([10.0 / 11.0, 10.0 / 11.0]), atol=1e-12)
    print(f"[OK] Codewalk cap08: eigvals={np.linalg.eigvalsh(sigma_y).round(4)}, w_map={w_map.round(4)}")


def verify_ex_01() -> None:
    """Exercicio 1: Covariancia afim da animacao Manim."""
    verify_manim_affine_covariance()


def verify_ex_02() -> None:
    """Exercicio 2: Estimacao MAP da moeda sob prior Beta(2, 2) com n=3, k=3."""
    theta_mle = 1.0
    theta_map = 4.0 / 5.0
    g_d1 = 4.0 / theta_map - 1.0 / (1.0 - theta_map)
    g_d2 = -4.0 / (theta_map ** 2) - 1.0 / ((1.0 - theta_map) ** 2)
    assert math.isclose(theta_mle, 1.0, rel_tol=1e-12)
    assert math.isclose(theta_map, 0.8, rel_tol=1e-12)
    assert math.isclose(g_d1, 0.0, abs_tol=1e-12)
    assert math.isclose(g_d2, -31.25, rel_tol=1e-12)
    print(f"[OK] Ex 02: theta_MAP={theta_map:.2f}, g''(0.8)={g_d2:.2f}")


def verify_ex_03() -> None:
    """Exercicio 3: Covariancia projetada e limitante de Chebyshev."""
    sigma_x = np.array([[1.0, 0.5], [0.5, 1.0]])
    w1 = np.array([1.0, -1.0])
    w2 = np.array([1.0, 1.0])
    var_1 = float(w1.T @ sigma_x @ w1)
    var_2 = float(w2.T @ sigma_x @ w2)
    eigvals = np.linalg.eigvalsh(sigma_x)

    assert math.isclose(var_1, 1.0, rel_tol=1e-12)
    assert math.isclose(var_2, 3.0, rel_tol=1e-12)
    assert np.allclose(eigvals, [0.5, 1.5], atol=1e-12)
    assert math.isclose(var_1 / 9.0, 1.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(var_2 / 9.0, 1.0 / 3.0, rel_tol=1e-12)
    print(f"[OK] Ex 03: Var(z1)={var_1:.1f}, Var(z2)={var_2:.1f}, Chebyshev=({var_1/9:.4f}, {var_2/9:.4f})")


def verify_ex_04() -> None:
    """Exercicio 4: Jensen para phi(x)=x^2 e phi(x)=1/x em X in {2, 6}."""
    xs = np.array([2.0, 6.0])
    ps = np.array([0.5, 0.5])
    ex = float(np.sum(ps * xs))
    ex2 = float(np.sum(ps * (xs ** 2)))
    e_inv = float(np.sum(ps * (1.0 / xs)))
    inv_ex = 1.0 / ex

    assert math.isclose(ex, 4.0, rel_tol=1e-12)
    assert math.isclose(ex2, 20.0, rel_tol=1e-12)
    assert ex2 > ex ** 2
    assert math.isclose(e_inv, 1.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(inv_ex, 1.0 / 4.0, rel_tol=1e-12)
    assert e_inv > inv_ex
    print(f"[OK] Ex 04: E[1/X]={e_inv:.4f} > 1/E[X]={inv_ex:.4f}")


def verify_ex_05() -> None:
    """Exercicio 5 (interleaved cap03/cap06): MAP gaussiano na regressao linear."""
    X = np.array([[1.0, 1.0], [2.0, 2.0]])
    y = np.array([2.0, 4.0])
    lam = 1.0

    xtx = X.T @ X
    H = xtx + lam * np.eye(2)
    xty = X.T @ y
    w_map = np.linalg.solve(H, xty)
    eigvals_xtx = np.linalg.eigvalsh(xtx)
    eigvals_H = np.linalg.eigvalsh(H)
    kappa_H = float(eigvals_H[-1] / eigvals_H[0])

    assert np.allclose(xtx, np.array([[5.0, 5.0], [5.0, 5.0]]), atol=1e-12)
    assert np.allclose(H, np.array([[6.0, 5.0], [5.0, 6.0]]), atol=1e-12)
    assert np.allclose(xty, np.array([10.0, 10.0]), atol=1e-12)
    assert np.allclose(w_map, np.array([10.0 / 11.0, 10.0 / 11.0]), atol=1e-12)
    assert np.allclose(eigvals_xtx, [0.0, 10.0], atol=1e-12)
    assert np.allclose(eigvals_H, [1.0, 11.0], atol=1e-12)
    assert math.isclose(kappa_H, 11.0, rel_tol=1e-12)
    print(f"[OK] Ex 05: w_MAP={w_map.round(4)}, eigvals(H)={eigvals_H}, kappa(H)={kappa_H:.1f}")


if __name__ == "__main__":
    verify_manim_affine_covariance()
    verify_pitfall_zero_cov_dependent()
    verify_worked_example_1()
    verify_checkpoint_jensen_lgn()
    verify_worked_example_2()
    verify_codewalk()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("Todas as verificacoes do Capitulo 08 passaram com sucesso.")
