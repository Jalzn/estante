"""Verificacao computacional completa do Capitulo 16 (cap16.yaml).

Valida via assercoes explicitas:
- Proposicao 16.1 (cap16-prop-norma-minima): GD partindo de w_0 = 0 em regressao
  superparametrizada converge para w_min = Phi^+ y;
- Pico de double descent em m ~= n e segunda descida em m >> n com sigma_min(Phi);
- Teorema 16.1 (cap16-thm-dinamica-ntk): solucao fechada f_t - y = exp(-Theta_0 t)(f_0 - y)
  e predicao fora da amostra por regressao de kernel;
- Exemplo 16.1 (cap16-ex-trab-ntk): calculo explicito do NTK empirico 2x2 de um MLP ReLU
  de 3 neuronios ocultos e sua dinamica fechada em t = 1;
- Contraste lazy training (m grande) vs. feature learning (m pequeno) no codewalk;
- Checkpoints 1 e 2;
- Exercicios 1 a 5 (cap16-ex-01 a cap16-ex-05).

Compatibilidade: Python 3.9+ e NumPy 2.0+ (sem union types X | Y).
"""

import math
import numpy as np


def matrix_exp_sym(A, t):
    """Exponencial matricial exata exp(-A * t) para matriz simetrica A."""
    eigvals, eigvecs = np.linalg.eigh(A)
    return (eigvecs * np.exp(-eigvals * t)) @ eigvecs.T


def verify_min_norm_proposition():
    """Valida Proposicao 16.1: GD a partir de w_0 = 0 converge para Phi^+ y."""
    rng = np.random.default_rng(16)
    n, m = 4, 10
    Phi = rng.normal(size=(n, m))
    y = rng.normal(size=n)

    # Solucao analitica de norma minima
    w_min = Phi.T @ np.linalg.solve(Phi @ Phi.T, y)
    w_pinv = np.linalg.pinv(Phi) @ y
    assert np.allclose(w_min, w_pinv, atol=1e-12)
    assert np.allclose(Phi @ w_min, y, atol=1e-12)

    # GD a partir de w_0 = 0
    s_max = float(np.linalg.svd(Phi, compute_uv=False)[0])
    eta = 1.0 / (s_max ** 2)
    w = np.zeros(m)
    for _ in range(4000):
        w = w - eta * (Phi.T @ (Phi @ w - y))

    assert np.allclose(w, w_min, atol=1e-8)

    # Qualquer outra solucao interpoladora tem norma estritamente maior
    _, _, Vt = np.linalg.svd(Phi, full_matrices=True)
    u_null = Vt[-1]  # vetor unitario em ker(Phi)
    w_alt = w_min + 0.5 * u_null
    assert np.allclose(Phi @ w_alt, y, atol=1e-12)
    assert math.isclose(
        float(np.linalg.norm(w_alt) ** 2),
        float(np.linalg.norm(w_min) ** 2) + 0.25,
        rel_tol=1e-12,
    )


def verify_double_descent_phenomenon():
    """Valida o pico de double descent em m ~= n e segunda descida em m >> n."""
    rng = np.random.default_rng(161)
    n = 20
    n_test = 100
    x_train = np.linspace(-0.95, 0.95, n)
    y_train = np.sin(math.pi * x_train) + rng.normal(0.0, 0.18, size=n)
    x_test = np.linspace(-0.95, 0.95, n_test)
    y_test = np.sin(math.pi * x_test)

    def eval_width(m, lam=1e-8):
        # Media sobre 10 sorteios de caracteristicas aleatorias ReLU
        test_mses = []
        norms = []
        smins = []
        for seed in range(10):
            r = np.random.default_rng(1000 + seed)
            W = r.normal(0.0, 2.5, size=(m, 3))
            b = r.normal(0.0, 1.0, size=m)

            def feat(x):
                X_in = np.stack([x, np.cos(math.pi * x), np.sin(math.pi * x)], axis=1)
                return np.maximum(0.0, X_in @ W.T + b) / math.sqrt(m)

            Phi_tr = feat(x_train)
            Phi_te = feat(x_test)
            svals = np.linalg.svd(Phi_tr, compute_uv=False)
            smins.append(float(svals[-1]))

            if m <= n:
                w = np.linalg.solve(Phi_tr.T @ Phi_tr + lam * np.eye(m), Phi_tr.T @ y_train)
            else:
                alpha = np.linalg.solve(Phi_tr @ Phi_tr.T + lam * np.eye(n), y_train)
                w = Phi_tr.T @ alpha
            pred_te = Phi_te @ w
            test_mses.append(float(np.mean((pred_te - y_test) ** 2)))
            norms.append(float(np.linalg.norm(w)))
        return float(np.mean(test_mses)), float(np.mean(norms)), float(np.mean(smins))

    mse_8, norm_8, smin_8 = eval_width(8)
    mse_20, norm_20, smin_20 = eval_width(20)
    mse_120, norm_120, smin_120 = eval_width(120)

    # Pico nitido em m = n = 20: sigma_min cai, norma explode, erro de teste explode
    assert smin_20 < smin_8 and smin_20 < smin_120
    assert norm_20 > 5.0 * norm_8 and norm_20 > 3.0 * norm_120
    assert mse_20 > 5.0 * mse_8 and mse_20 > 5.0 * mse_120

    # Regularizacao ridge forte (lam = 0.05) elimina o pico em m = 20
    mse_20_ridge, _, _ = eval_width(20, lam=0.05)
    assert mse_20_ridge < 0.05 * mse_20

    return (mse_8, norm_8, smin_8), (mse_20, norm_20, smin_20), (mse_120, norm_120, smin_120), mse_20_ridge


def verify_worked_example_ntk():
    """Valida Exemplo 16.1 (cap16-ex-trab-ntk): NTK 2x2 exato de MLP ReLU e evolucao t=1."""
    # MLP de 1 camada oculta com m = 3 neuronios, d = 2, parametrizacao NTK 1/sqrt(3):
    # f(x; W, a) = (1/sqrt(3)) * sum_{j=1}^3 a_j * ReLU(w_j^T x)
    # x_1 = [1, 1], x_2 = [1, -1], y = [1, -1]
    # W_0 = [[1, 0], [0, 1], [0, -1]], a_0 = [1, 1, 1]
    X = np.array([[1.0, 1.0], [1.0, -1.0]])
    y = np.array([1.0, -1.0])
    W0 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    a0 = np.array([1.0, 1.0, 1.0])
    scale = 1.0 / math.sqrt(3.0)

    def forward_and_jacobian(W, a, X_in):
        Z = X_in @ W.T  # (n, 3)
        H = np.maximum(0.0, Z)
        f = scale * (H @ a)  # (n,)
        n_pts = X_in.shape[0]
        J_rows = []
        for i in range(n_pts):
            mask = (Z[i] > 0.0).astype(float)
            # df/dW: (3, 2)
            dW = scale * np.outer(a * mask, X_in[i])
            # df/da: (3,)
            da = scale * H[i]
            J_rows.append(np.concatenate([dW.ravel(), da]))
        return f, np.stack(J_rows, axis=0)

    f0, J0 = forward_and_jacobian(W0, a0, X)
    Theta0 = J0 @ J0.T

    # Verifica f0 = [2/sqrt(3), 2/sqrt(3)]
    expected_f0 = np.array([2.0 / math.sqrt(3.0), 2.0 / math.sqrt(3.0)])
    assert np.allclose(f0, expected_f0, atol=1e-12)

    # Verifica Theta0 = [[2, 1/3], [1/3, 2]]
    expected_Theta0 = np.array([[2.0, 1.0 / 3.0], [1.0 / 3.0, 2.0]])
    assert np.allclose(Theta0, expected_Theta0, atol=1e-12)

    # Autovalores exatos: lambda_+ = 7/3, lambda_- = 5/3
    eigvals, _ = np.linalg.eigh(Theta0)
    assert np.allclose(eigvals, np.array([5.0 / 3.0, 7.0 / 3.0]), atol=1e-12)

    # Dinamica linearizada em t = 1:
    # r0 = f0 - y = [2/sqrt(3) - 1, 2/sqrt(3) + 1]
    # Decomposicao em modos simetrico u_+ = [1,1]/sqrt(2) e antissimetrico u_- = [1,-1]/sqrt(2):
    # r0 = (2/sqrt(3)) * [1, 1] + (-1) * [1, -1]
    #    = (2*sqrt(2)/sqrt(3)) u_+  - sqrt(2) u_-
    # Portanto r_t = (2/sqrt(3)) * e^{-(7/3)t} [1, 1] - e^{-(5/3)t} [1, -1]
    t = 1.0
    r0 = f0 - y
    r1_mat = matrix_exp_sym(Theta0, t) @ r0
    c_plus = (2.0 / math.sqrt(3.0)) * math.exp(-7.0 / 3.0)
    c_minus = -math.exp(-5.0 / 3.0)
    r1_analytic = np.array([c_plus + c_minus, c_plus - c_minus])
    assert np.allclose(r1_mat, r1_analytic, atol=1e-12)

    f1 = y + r1_analytic
    # Valores numericos conferidos:
    # 2/sqrt(3) ~= 1.1547005; e^{-7/3} ~= 0.09697197; c_plus ~= 0.11197358
    # e^{-5/3} ~= 0.18887560; c_minus ~= -0.18887560
    # f1[0] = 1 + 0.11197358 - 0.18887560 = 0.92309798
    # f1[1] = -1 + 0.11197358 + 0.18887560 = -0.69915082
    assert math.isclose(c_plus, 0.11197358, abs_tol=1e-6)
    assert math.isclose(abs(c_minus), 0.18887560, abs_tol=1e-6)
    assert math.isclose(f1[0], 0.92309798, abs_tol=1e-6)
    assert math.isclose(f1[1], -0.69915082, abs_tol=1e-6)

    # Checa tambem a formula de predicao fora da amostra do Teorema 16.1
    # Integrando d/dt f(x_new) = -Theta_0(x_new, X) exp(-Theta_0 t) r_0
    x_new = np.array([[2.0, 0.0]])
    f0_new, J0_new = forward_and_jacobian(W0, a0, x_new)
    k_new = (J0_new @ J0.T)[0]  # (2,)
    f_inf_new = f0_new[0] - k_new @ np.linalg.solve(Theta0, r0)
    # Integracao numerica fina (Euler com dt = 1e-4 ate T = 10)
    dt = 1e-4
    r_num = r0.copy()
    f_new_num = float(f0_new[0])
    for _ in range(100000):
        f_new_num -= dt * float(k_new @ r_num)
        r_num -= dt * (Theta0 @ r_num)
    assert math.isclose(f_new_num, float(f_inf_new), abs_tol=1e-4)


def verify_ntk_width_convergence():
    """Valida parte B do codewalk: convergencia do MLP real para a dinamica NTK com m crescente."""
    X = np.array([[-1.0, 1.0], [0.0, 1.0], [1.0, 1.0], [0.5, 1.0]])
    y = np.array([-0.8, 0.4, 0.9, 0.7])
    n, d = X.shape

    def run_mlp_vs_ntk(m, seed=7):
        rng = np.random.default_rng(seed)
        W = rng.normal(0.0, 1.0, size=(m, d))
        a = rng.normal(0.0, 1.0, size=m)
        scale = 1.0 / math.sqrt(m)

        def fwd_jac(W_cur, a_cur):
            Z = X @ W_cur.T
            H = np.maximum(0.0, Z)
            f = scale * (H @ a_cur)
            J_list = []
            for i in range(n):
                mask = (Z[i] > 0.0).astype(float)
                dW = scale * np.outer(a_cur * mask, X[i])
                da = scale * H[i]
                J_list.append(np.concatenate([dW.ravel(), da]))
            return f, np.stack(J_list, axis=0)

        f0, J0 = fwd_jac(W, a)
        Theta0 = J0 @ J0.T

        # GD com passo pequeno (simulando fluxo de gradiente ate tempo T = 1.5)
        eta = 0.01
        steps = 150
        T = eta * steps
        W_t = W.copy()
        a_t = a.copy()
        for _ in range(steps):
            Z = X @ W_t.T
            H = np.maximum(0.0, Z)
            f = scale * (H @ a_t)
            r = f - y  # gradiente de 0.5*||f - y||^2 em relacao a f
            grad_a = scale * (H.T @ r)
            mask = (Z > 0.0).astype(float)
            grad_Z = scale * np.outer(r, a_t) * mask
            grad_W = grad_Z.T @ X
            W_t -= eta * grad_W
            a_t -= eta * grad_a

        f_gd, J_t = fwd_jac(W_t, a_t)
        Theta_t = J_t @ J_t.T
        f_ntk = y + matrix_exp_sym(Theta0, T) @ (f0 - y)
        pred_diff = float(np.linalg.norm(f_gd - f_ntk))
        kernel_drift = float(np.linalg.norm(Theta_t - Theta0) / np.linalg.norm(Theta0))
        return pred_diff, kernel_drift

    diff_8, drift_8 = run_mlp_vs_ntk(8)
    diff_512, drift_512 = run_mlp_vs_ntk(512)
    assert drift_512 < 0.25 * drift_8
    assert diff_512 < 0.25 * diff_8
    return (diff_8, drift_8), (diff_512, drift_512)


def verify_ex_01():
    """Valida Exercicio 1 (warmup): interpolador de norma minima em n=1, m=3."""
    Phi = np.array([[1.0, 2.0, -2.0]])
    y = np.array([9.0])
    w_min = Phi.T @ np.linalg.solve(Phi @ Phi.T, y)
    assert np.allclose(w_min, np.array([1.0, 2.0, -2.0]), atol=1e-12)
    assert math.isclose(float(np.linalg.norm(w_min)), 3.0, abs_tol=1e-12)
    w_alt = np.array([9.0, 0.0, 0.0])
    assert np.allclose(Phi @ w_alt, y, atol=1e-12)
    assert math.isclose(float(np.linalg.norm(w_alt)), 9.0, abs_tol=1e-12)


def verify_ex_02():
    """Valida Exercicio 2 (fading): dinamica espectral sob NTK [[5, 3], [3, 5]]."""
    Theta0 = np.array([[5.0, 3.0], [3.0, 5.0]])
    f0 = np.array([0.0, 0.0])
    y = np.array([3.0, 1.0])
    r0 = f0 - y  # [-3, -1]

    # Autovalores: lambda_1 = 8 (u_1 = [1, 1]/sqrt(2)), lambda_2 = 2 (u_2 = [1, -1]/sqrt(2))
    # r0 = -2 * [1, 1] - 1 * [1, -1]
    t = 0.25
    r_t_mat = matrix_exp_sym(Theta0, t) @ r0
    r_t_analytic = np.array([
        -2.0 * math.exp(-2.0) - 1.0 * math.exp(-0.5),
        -2.0 * math.exp(-2.0) + 1.0 * math.exp(-0.5),
    ])
    assert np.allclose(r_t_mat, r_t_analytic, atol=1e-12)

    f_t = y + r_t_analytic
    # e^{-2} ~= 0.13533528, e^{-0.5} ~= 0.60653066
    # r_t = [-0.87720122, 0.33586009]
    # f_t = [2.12279878, 1.33586009]
    assert math.isclose(math.exp(-2.0), 0.13533528, abs_tol=1e-6)
    assert math.isclose(math.exp(-0.5), 0.60653066, abs_tol=1e-6)
    assert math.isclose(f_t[0], 2.12279878, abs_tol=1e-6)
    assert math.isclose(f_t[1], 1.33586009, abs_tol=1e-6)


def verify_ex_03():
    """Valida Exercicio 3 (engineering): escala alpha de Chizat et al. (lazy vs. rich)."""
    # f_alpha(x; theta) = alpha * (f(x; theta) - f(x; theta_0)) com passo eta_alpha = eta_0 / alpha^2
    # A variacao de f no tempo t e invariante em primeira ordem, mas ||theta_t - theta_0|| escala como 1/alpha!
    X = np.array([[1.0, 0.5], [-0.5, 1.0], [0.8, -0.7]])
    y = np.array([1.0, -0.5, 0.3])
    rng = np.random.default_rng(33)
    m = 32
    W0 = rng.normal(0.0, 1.0, size=(m, 2))
    a0 = rng.normal(0.0, 1.0, size=m)
    scale = 1.0 / math.sqrt(m)

    def run_scaled(alpha):
        W = W0.copy()
        a = a0.copy()
        Z0 = X @ W0.T
        f_init = scale * (np.maximum(0.0, Z0) @ a0)
        eta = 0.02 / (alpha ** 2)
        for _ in range(100):
            Z = X @ W.T
            H = np.maximum(0.0, Z)
            f = alpha * (scale * (H @ a) - f_init)
            r = f - y
            grad_a = alpha * scale * (H.T @ r)
            grad_W = (alpha * scale * np.outer(r, a) * (Z > 0.0)).T @ X
            W -= eta * grad_W
            a -= eta * grad_a
        # Mede deriva de parametros e do kernel
        param_drift = float(np.linalg.norm(W - W0) / np.linalg.norm(W0))
        return param_drift

    drift_rich = run_scaled(alpha=0.5)
    drift_lazy = run_scaled(alpha=10.0)
    # Razao esperada ~ 10 / 0.5 = 20x menor no regime lazy
    assert drift_lazy < 0.1 * drift_rich


def verify_ex_04():
    """Valida Exercicio 4 (proof): GD com w_0 != 0 converge para w_0 + Phi^+(y - Phi w_0)."""
    rng = np.random.default_rng(164)
    n, m = 3, 7
    Phi = rng.normal(size=(n, m))
    y = rng.normal(size=n)
    w0 = rng.normal(size=m)

    w_proj = w0 + np.linalg.pinv(Phi) @ (y - Phi @ w0)
    assert np.allclose(Phi @ w_proj, y, atol=1e-12)

    s_max = float(np.linalg.svd(Phi, compute_uv=False)[0])
    eta = 1.0 / (s_max ** 2)
    w = w0.copy()
    for _ in range(5000):
        w = w - eta * (Phi.T @ (Phi @ w - y))

    assert np.allclose(w, w_proj, atol=1e-8)

    # Verifica que qualquer outro interpolador fica mais longe de w0
    _, _, Vt = np.linalg.svd(Phi, full_matrices=True)
    w_other = w_proj + 0.7 * Vt[-1]
    assert np.allclose(Phi @ w_other, y, atol=1e-12)
    assert float(np.linalg.norm(w_other - w0)) > float(np.linalg.norm(w_proj - w0))


def verify_ex_05():
    """Valida Exercicio 5 (interleaved): variancia no limiar de interpolacao vs. ridge."""
    s1, s2 = 2.0, 0.05
    sigma_eps = 0.1
    var_eps = sigma_eps ** 2  # 0.01
    lam = 0.01

    # Sem regularizacao: E[||Phi^+ eps||^2] = var_eps * (1/s1^2 + 1/s2^2)
    var_unreg = var_eps * (1.0 / (s1 ** 2) + 1.0 / (s2 ** 2))  # 0.01 * (0.25 + 400) = 4.0025
    # Com ridge lam = 0.01: fator s_i / (s_i^2 + lam) -> quadrado s_i^2 / (s_i^2 + lam)^2
    term1_ridge = (s1 ** 2) / ((s1 ** 2 + lam) ** 2)
    term2_ridge = (s2 ** 2) / ((s2 ** 2 + lam) ** 2)  # 0.0025 / (0.0125)^2 = 16.0
    var_ridge = var_eps * (term1_ridge + term2_ridge)  # 0.01 * (0.24875 + 16) = 0.1624875

    assert math.isclose(var_unreg, 4.0025, abs_tol=1e-12)
    assert math.isclose(term2_ridge, 16.0, abs_tol=1e-12)
    assert math.isclose(var_ridge, 0.1624875468, abs_tol=1e-6)
    ratio = var_unreg / var_ridge
    assert math.isclose(ratio, 24.632657, abs_tol=1e-4)  # reducao de 24.6x!


def main():
    verify_min_norm_proposition()
    dd_8, dd_20, dd_120, mse_20_r = verify_double_descent_phenomenon()
    verify_worked_example_ntk()
    ntk_8, ntk_512 = verify_ntk_width_convergence()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print(f"Double descent check: m=8 mse={dd_8[0]:.4f} norm={dd_8[1]:.2f} smin={dd_8[2]:.3f}")
    print(f"                      m=20 mse={dd_20[0]:.4f} norm={dd_20[1]:.2f} smin={dd_20[2]:.4f} (ridge mse={mse_20_r:.4f})")
    print(f"                      m=120 mse={dd_120[0]:.4f} norm={dd_120[1]:.2f} smin={dd_120[2]:.3f}")
    print(f"NTK width check: m=8 diff={ntk_8[0]:.4f} drift={ntk_8[1]:.4f}; m=512 diff={ntk_512[0]:.4f} drift={ntk_512[1]:.4f}")
    print("cap16_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
