"""Verificacao computacional do Capitulo 11 (Normalizacao e conexoes residuais).

Valida todos os calculos numericos de worked_example, tabelas, exercicios e
checa os gradientes analiticos da LayerNorm e da RMSNorm por diferencas
finitas centradas. Compativel com Python 3.9+ e NumPy 2.0.
"""

import numpy as np


def layernorm_forward(z, gamma, beta, eps=1e-5):
    """LayerNorm sobre o ultimo eixo de z com shape (B, m) ou (m,)."""
    mean = np.mean(z, axis=-1, keepdims=True)
    var = np.mean((z - mean) ** 2, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    z_hat = (z - mean) * inv_std
    y = gamma * z_hat + beta
    cache = (z_hat, inv_std, gamma)
    return y, cache


def layernorm_backward(dy, cache):
    """VJP exato da LayerNorm em O(B*m), sem materializar Jacobiano m x m."""
    z_hat, inv_std, gamma = cache
    m = z_hat.shape[-1]
    dgamma = np.sum(dy * z_hat, axis=tuple(range(dy.ndim - 1)))
    dbeta = np.sum(dy, axis=tuple(range(dy.ndim - 1)))
    g_tilde = dy * gamma
    mean_g = np.mean(g_tilde, axis=-1, keepdims=True)
    mean_g_zhat = np.mean(g_tilde * z_hat, axis=-1, keepdims=True)
    dz = inv_std * (g_tilde - mean_g - z_hat * mean_g_zhat)
    return dz, dgamma, dbeta


def rmsnorm_forward(z, gamma, eps=1e-5):
    """RMSNorm sobre o ultimo eixo de z."""
    rms = np.sqrt(np.mean(z ** 2, axis=-1, keepdims=True) + eps)
    z_tilde = z / rms
    y = gamma * z_tilde
    cache = (z_tilde, rms, gamma)
    return y, cache


def rmsnorm_backward(dy, cache):
    """VJP exato da RMSNorm em O(B*m)."""
    z_tilde, rms, gamma = cache
    dgamma = np.sum(dy * z_tilde, axis=tuple(range(dy.ndim - 1)))
    g_tilde = dy * gamma
    dot_mean = np.mean(g_tilde * z_tilde, axis=-1, keepdims=True)
    dz = (g_tilde - z_tilde * dot_mean) / rms
    return dz, dgamma


def verify_layernorm_jacobian_and_vjp():
    """Verifica a formula exata do Jacobiano e do VJP da LayerNorm (eps > 0)."""
    rng = np.random.default_rng(11)
    for eps in (1e-5, 0.25):
        z = rng.normal(loc=2.0, scale=1.5, size=(6,))
        gamma = rng.normal(loc=1.0, scale=0.4, size=(6,))
        beta = rng.normal(loc=0.0, scale=0.3, size=(6,))
        dy = rng.normal(size=(6,))

        _, cache = layernorm_forward(z, gamma, beta, eps=eps)
        z_hat, inv_std, _ = cache
        m = z.shape[0]
        ones = np.ones((m, 1))
        J_analytic = inv_std * (
            np.eye(m)
            - (ones @ ones.T) / m
            - np.outer(z_hat, z_hat) / m
        )

        # Jacobiano numerico de z_hat em relacao a z
        h = 1e-6
        J_num = np.zeros((m, m))
        for j in range(m):
            e = np.zeros(m)
            e[j] = h
            zp, _ = layernorm_forward(z + e, np.ones(m), np.zeros(m), eps=eps)
            zm, _ = layernorm_forward(z - e, np.ones(m), np.zeros(m), eps=eps)
            J_num[:, j] = (zp - zm) / (2.0 * h)

        err_J = np.max(np.abs(J_analytic - J_num))
        assert err_J < 1e-8, "Jacobiano da LayerNorm divergiu: %g" % err_J

        # VJP em lote contra diferencas finitas
        Z = rng.normal(size=(4, 6))
        dY = rng.normal(size=(4, 6))
        _, cache_b = layernorm_forward(Z, gamma, beta, eps=eps)
        dZ, dgamma, dbeta = layernorm_backward(dY, cache_b)

        def loss_fn(Z_, g_, b_):
            Y_, _ = layernorm_forward(Z_, g_, b_, eps=eps)
            return float(np.sum(Y_ * dY))

        dZ_num = np.zeros_like(Z)
        for idx in np.ndindex(Z.shape):
            Z_p = Z.copy()
            Z_m = Z.copy()
            Z_p[idx] += h
            Z_m[idx] -= h
            dZ_num[idx] = (loss_fn(Z_p, gamma, beta) - loss_fn(Z_m, gamma, beta)) / (2.0 * h)

        dg_num = np.zeros_like(gamma)
        db_num = np.zeros_like(beta)
        for j in range(6):
            gp = gamma.copy()
            gm = gamma.copy()
            gp[j] += h
            gm[j] -= h
            dg_num[j] = (loss_fn(Z, gp, beta) - loss_fn(Z, gm, beta)) / (2.0 * h)

            bp = beta.copy()
            bm = beta.copy()
            bp[j] += h
            bm[j] -= h
            db_num[j] = (loss_fn(Z, gamma, bp) - loss_fn(Z, gamma, bm)) / (2.0 * h)

        assert np.max(np.abs(dZ - dZ_num)) < 1e-8
        assert np.max(np.abs(dgamma - dg_num)) < 1e-8
        assert np.max(np.abs(dbeta - db_num)) < 1e-8


def verify_worked_example_11_1():
    """Valida o worked_example da LayerNorm em z = [1, 3, 3, 9], g = [0, 3, -3, 6]."""
    z = np.array([1.0, 3.0, 3.0, 9.0])
    gamma = np.ones(4)
    beta = np.zeros(4)
    g = np.array([0.0, 3.0, -3.0, 6.0])

    y, cache = layernorm_forward(z, gamma, beta, eps=0.0)
    z_hat, inv_std, _ = cache
    assert np.isclose(np.mean(z), 4.0)
    assert np.isclose(1.0 / inv_std, 3.0)
    expected_zhat = np.array([-1.0, -1.0 / 3.0, -1.0 / 3.0, 5.0 / 3.0])
    assert np.allclose(z_hat, expected_zhat, atol=1e-12)
    assert np.allclose(y, expected_zhat, atol=1e-12)

    dz, dgamma, dbeta = layernorm_backward(g, cache)
    expected_dz = np.array([1.0 / 3.0, 7.0 / 9.0, -11.0 / 9.0, 1.0 / 9.0])
    assert np.allclose(dz, expected_dz, atol=1e-12)
    assert np.isclose(np.sum(dz), 0.0, atol=1e-12)
    assert np.isclose(np.dot(z, dz), 0.0, atol=1e-12)
    assert np.allclose(dgamma, g * expected_zhat, atol=1e-12)
    assert np.allclose(dbeta, g, atol=1e-12)


def verify_exercise_1_batchnorm_vs_layernorm():
    """Valida Exercicio 1 (warmup): BatchNorm vs LayerNorm em lote 2 x 4."""
    Z_clean = np.array([
        [1.0, 1.0, 7.0, 7.0],
        [3.0, 5.0, 5.0, 3.0],
    ])
    # Linha 0: mu=4, desvios=[-3,-3,3,3], sigma=3, z_hat=[-1,-1,1,1]
    # Linha 1: mu=4, desvios=[-1,1,1,-1], sigma=1, z_hat=[-1,1,1,-1]
    Y_ln, _ = layernorm_forward(Z_clean, np.ones(4), np.zeros(4), eps=0.0)
    expected_ln = np.array([
        [-1.0, -1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0, -1.0],
    ])
    assert np.allclose(Y_ln, expected_ln, atol=1e-12)

    # BatchNorm por coluna (eps=0):
    # col 0: [1, 3] -> mu=2, sigma=1 -> [-1, 1]
    # col 1: [1, 5] -> mu=3, sigma=2 -> [-1, 1]
    # col 2: [7, 5] -> mu=6, sigma=1 -> [1, -1]
    # col 3: [7, 3] -> mu=5, sigma=2 -> [1, -1]
    mu_bn = np.mean(Z_clean, axis=0, keepdims=True)
    std_bn = np.std(Z_clean, axis=0, keepdims=True)
    Y_bn = (Z_clean - mu_bn) / std_bn
    expected_bn = np.array([
        [-1.0, -1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0, -1.0],
    ])
    assert np.allclose(Y_bn, expected_bn, atol=1e-12)
    assert np.allclose(np.mean(Y_bn, axis=0), 0.0, atol=1e-12)
    assert np.allclose(np.mean(Y_ln, axis=1), 0.0, atol=1e-12)


def verify_exercise_2_and_3_rmsnorm():
    """Valida Exercicios 2 e 3: Jacobiano e VJP da RMSNorm e pilha residual."""
    rng = np.random.default_rng(22)
    for eps in (1e-5, 0.2):
        z = rng.normal(loc=1.2, scale=2.0, size=(5,))
        gamma = rng.normal(loc=1.0, scale=0.3, size=(5,))
        dy = rng.normal(size=(5,))

        y, cache = rmsnorm_forward(z, gamma, eps=eps)
        dz, dgamma = rmsnorm_backward(dy, cache)
        z_tilde, rms, _ = cache

        # Verifica Jacobiano de z_tilde em relacao a z
        m = z.shape[0]
        J_rms = (np.eye(m) - np.outer(z_tilde, z_tilde) / m) / rms
        h = 1e-6
        J_num = np.zeros((m, m))
        for j in range(m):
            e = np.zeros(m)
            e[j] = h
            zp, _ = rmsnorm_forward(z + e, np.ones(m), eps=eps)
            zm, _ = rmsnorm_forward(z - e, np.ones(m), eps=eps)
            J_num[:, j] = (zp - zm) / (2.0 * h)
        assert np.max(np.abs(J_rms - J_num)) < 1e-8

        # Checa VJP
        dz_num = np.zeros_like(z)
        for j in range(m):
            e = np.zeros(m)
            e[j] = h
            yp, _ = rmsnorm_forward(z + e, gamma, eps=eps)
            ym, _ = rmsnorm_forward(z - e, gamma, eps=eps)
            dz_num[j] = np.sum((yp - ym) * dy) / (2.0 * h)
        assert np.max(np.abs(dz - dz_num)) < 1e-8

        dg_num = np.zeros_like(gamma)
        for j in range(m):
            e = np.zeros(m)
            e[j] = h
            yp, _ = rmsnorm_forward(z, gamma + e, eps=eps)
            ym, _ = rmsnorm_forward(z, gamma - e, eps=eps)
            dg_num[j] = np.sum((yp - ym) * dy) / (2.0 * h)
        assert np.max(np.abs(dgamma - dg_num)) < 1e-8

    # Caso numerico do Exercicio 2: z = [3, 4, 0, 5] -> rms = sqrt((9+16+0+25)/4) = sqrt(50/4)
    # Melhor: z = [2, 2, 2, 6] -> sum z^2 = 4+4+4+36 = 48 -> /4 = 12
    # Melhor: z = [1, 2, 2, 5] -> 1+4+4+25=34
    # Melhor: z = [1, 1, 5, 3] -> 1+1+25+9 = 36 -> /4 = 9 -> rms = 3!
    z_ex2 = np.array([1.0, 1.0, 5.0, 3.0])
    g_ex2 = np.array([3.0, -3.0, 3.0, 0.0])
    y_ex2, cache_ex2 = rmsnorm_forward(z_ex2, np.ones(4), eps=0.0)
    assert np.allclose(y_ex2, z_ex2 / 3.0, atol=1e-12)
    dz_ex2, _ = rmsnorm_backward(g_ex2, cache_ex2)
    # g_tilde . z_tilde / 4 = (3*(1/3) - 3*(1/3) + 3*(5/3) + 0) / 4 = 5/4 = 1.25
    # dz = (g - 1.25 * z_tilde) / 3
    expected_dz2 = np.array([
        (3.0 - 1.25 / 3.0) / 3.0,
        (-3.0 - 1.25 / 3.0) / 3.0,
        (3.0 - 1.25 * 5.0 / 3.0) / 3.0,
        (0.0 - 1.25) / 3.0,
    ])
    assert np.allclose(dz_ex2, expected_dz2, atol=1e-12)
    assert np.isclose(np.dot(z_ex2, dz_ex2), 0.0, atol=1e-12)


def verify_exercise_4_homogeneity_and_5_spectrum():
    """Valida Exercicio 4 (invariancia de escala) e Exercicio 5 (espectro de J_LN)."""
    rng = np.random.default_rng(45)
    z = rng.normal(loc=1.5, scale=2.0, size=(6,))
    gamma = rng.uniform(0.5, 2.0, size=(6,))

    # Ex 4: RMSNorm(alpha * z) == RMSNorm(z) para alpha > 0, eps = 0
    y1, _ = rmsnorm_forward(z, gamma, eps=0.0)
    y2, _ = rmsnorm_forward(3.7 * z, gamma, eps=0.0)
    assert np.allclose(y1, y2, atol=1e-12)

    # Ortogonalidade z^T grad f(z) = 0 para perda escalar sobre RMSNorm(z)
    w = rng.normal(size=(6,))
    _, cache = rmsnorm_forward(z, gamma, eps=0.0)
    dz, _ = rmsnorm_backward(w, cache)
    assert np.isclose(np.dot(z, dz), 0.0, atol=1e-12)

    # Ex 5: Espectro de J_LN = (1/sigma) * (I - (1/m)11^T - (1/m)z_hat z_hat^T)
    m = 6
    _, cache_ln = layernorm_forward(z, np.ones(m), np.zeros(m), eps=0.0)
    z_hat, inv_std, _ = cache_ln
    inv_std_scalar = float(np.squeeze(inv_std))
    sigma = 1.0 / inv_std_scalar
    ones = np.ones((m, 1))
    J_ln = inv_std_scalar * (np.eye(m) - (ones @ ones.T) / m - np.outer(z_hat, z_hat) / m)
    eigvals = np.sort(np.linalg.eigvalsh(J_ln))
    # Dois autovalores 0 (direcoes 1 e z_hat) e m-2 autovalores iguais a 1/sigma
    expected_eigs = np.array([0.0, 0.0] + [1.0 / sigma] * (m - 2))
    assert np.allclose(eigvals, expected_eigs, atol=1e-12)
    assert np.isclose(np.linalg.norm(J_ln, 2), 1.0 / sigma, atol=1e-12)


def verify_residual_variance_scaling():
    """Valida crescimento O(L) sem 1/sqrt(L) vs O(1) com 1/sqrt(L) em L=64 blocos."""
    rng = np.random.default_rng(111)
    B, m, L = 256, 32, 64
    X = rng.normal(0.0, 1.0, size=(B, m))

    def run_stack(alpha):
        h = X.copy()
        for _ in range(L):
            h_norm, _ = layernorm_forward(h, np.ones(m), np.zeros(m), eps=1e-5)
            W1 = rng.normal(0.0, np.sqrt(2.0 / m), size=(m, m))
            W2 = rng.normal(0.0, np.sqrt(1.0 / m), size=(m, m))
            hidden = np.maximum(0.0, np.einsum("bi,ji->bj", h_norm, W1))
            f_out = np.einsum("bj,kj->bk", hidden, W2)
            h = h + alpha * f_out
        return float(np.var(h))

    var_unscaled = run_stack(1.0)
    var_scaled = run_stack(1.0 / np.sqrt(L))
    # Sem escalonamento a variancia cresce para ordem ~O(L), com 1/sqrt(L) fica em ~2
    assert var_unscaled > 20.0, "Esperava crescimento O(L), obtido %g" % var_unscaled
    assert 1.2 < var_scaled < 3.5, "Esperava variancia O(1) ~ 2, obtido %g" % var_scaled


def main():
    verify_layernorm_jacobian_and_vjp()
    verify_worked_example_11_1()
    verify_exercise_1_batchnorm_vs_layernorm()
    verify_exercise_2_and_3_rmsnorm()
    verify_exercise_4_homogeneity_and_5_spectrum()
    verify_residual_variance_scaling()
    print("cap11_verify.py: TODAS AS ASSERCOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
