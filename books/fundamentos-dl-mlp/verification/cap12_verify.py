"""Verificacao computacional do Capitulo 12 (Paisagens nao convexas, pontos de sela e GD).

Valida todos os calculos numericos de worked_example, checkpoints, exercicios,
analise espectral do GD em quadraticas, tempo de escape de sela e nao convexidade
por permutacao de neuronios em MLP. Compativel com Python 3.9+ e NumPy 2.0.
"""

import numpy as np


def verify_permutation_nonconvexity():
    """Valida o contraexemplo minimo de nao convexidade por permutacao em MLP ReLU."""
    xs = np.array([-1.0, 1.0])
    ys = np.abs(xs)  # alvo y = |x| -> [1, 1]

    def mlp_predict(theta, x):
        w1, v1, w2, v2 = theta
        return v1 * np.maximum(0.0, w1 * x) + v2 * np.maximum(0.0, w2 * x)

    def mse_loss(theta):
        pred = mlp_predict(theta, xs)
        return float(np.mean((pred - ys) ** 2))

    theta_a = np.array([1.0, 1.0, -1.0, 1.0])
    theta_b = np.array([-1.0, 1.0, 1.0, 1.0])  # permutacao dos 2 neuronios ocultos
    theta_mid = 0.5 * (theta_a + theta_b)

    loss_a = mse_loss(theta_a)
    loss_b = mse_loss(theta_b)
    loss_mid = mse_loss(theta_mid)

    assert np.isclose(loss_a, 0.0, atol=1e-12)
    assert np.isclose(loss_b, 0.0, atol=1e-12)
    assert np.isclose(loss_mid, 1.0, atol=1e-12)
    assert loss_mid > 0.5 * (loss_a + loss_b)


def verify_worked_example_12_1_gd_kappa25():
    """Valida o worked_example do GD em H = diag(25, 1) com kappa = 25."""
    H = np.diag([25.0, 1.0])
    lam_max, lam_min = 25.0, 1.0
    kappa = lam_max / lam_min
    assert np.isclose(kappa, 25.0)

    eta_crit = 2.0 / lam_max
    eta_star = 2.0 / (lam_max + lam_min)
    rho_star = (kappa - 1.0) / (kappa + 1.0)
    assert np.isclose(eta_crit, 0.08)
    assert np.isclose(eta_star, 1.0 / 13.0)
    assert np.isclose(rho_star, 12.0 / 13.0)

    def run_gd(eta, steps):
        e = np.array([1.0, 1.0])
        for _ in range(steps):
            e = e - eta * (H @ e)
        return e

    # Caso 1: eta = 0.04 = 1/lam_max
    e10_c1 = run_gd(0.04, 10)
    assert np.allclose(e10_c1, np.array([0.0, 0.96 ** 10]), atol=1e-12)
    assert np.isclose(0.96 ** 10, 0.6648326359915008, atol=1e-12)

    # Caso 2: eta = eta_star = 1/13
    e10_c2 = run_gd(eta_star, 10)
    expected_c2 = np.array([(-12.0 / 13.0) ** 10, (12.0 / 13.0) ** 10])
    assert np.allclose(e10_c2, expected_c2, atol=1e-12)
    assert np.isclose((12.0 / 13.0) ** 10, 0.4491371071418631, atol=1e-12)

    # Caso 3 (faded): eta = 0.09 > 0.08
    e10_c3 = run_gd(0.09, 10)
    expected_c3 = np.array([(-1.25) ** 10, 0.91 ** 10])
    assert np.allclose(e10_c3, expected_c3, atol=1e-12)
    assert np.isclose((-1.25) ** 10, 9.313225746154785, atol=1e-12)
    assert np.isclose(0.91 ** 10, 0.38941611811810745, atol=1e-12)


def verify_saddle_probability_and_escape():
    """Valida a raridade exponencial de minimos locais e o checkpoint/Ex2 de escape da sela."""
    p_min_100 = 0.5 ** 100
    assert np.isclose(p_min_100, 7.888609052210118e-31, rtol=1e-12)

    # Superficie f(x, y) = 0.5 * (4 x^2 - y^2), grad = [4x, -y], eta = 0.1
    # x_{t+1} = (1 - 0.4) x_t = 0.6 x_t
    # y_{t+1} = (1 + 0.1) y_t = 1.1 y_t
    eta = 0.1
    # Checkpoint: (1, 0) fica preso em (0, 0)
    x, y = 1.0, 0.0
    for _ in range(50):
        x, y = x - eta * 4.0 * x, y - eta * (-y)
    assert abs(x) < 1e-10 and y == 0.0

    # Exercicio 2 (fading): partindo de (1, 1e-6), quantos passos para |y_t| >= 1?
    # 1.1^t * 1e-6 >= 1 <=> t >= ln(1e6) / ln(1.1) = 144.953... -> t = 145
    t_exact = np.log(1e6) / np.log(1.1)
    assert np.isclose(t_exact, 144.9531475685807, atol=1e-12)
    t_ceil = int(np.ceil(t_exact))
    assert t_ceil == 145
    assert np.isclose(1e-6 * (1.1 ** 144), 0.9131595444786879, atol=1e-12)
    assert np.isclose(1e-6 * (1.1 ** 145), 1.0044754989265567, atol=1e-12)
    assert np.isclose(0.6 ** 145, 6.790962083258175e-33, rtol=1e-12)

    # Simulacao passo a passo
    x, y = 1.0, 1e-6
    for _ in range(145):
        x, y = x - eta * 4.0 * x, y - eta * (-y)
    assert y >= 1.0 and abs(x) < 1e-30


def verify_exercise_1_warmup():
    """Valida Exercicio 1: H = diag(10, 2), theta^(0) = [1, 1]."""
    lam_max, lam_min = 10.0, 2.0
    kappa = lam_max / lam_min
    eta_crit = 2.0 / lam_max
    eta_star = 2.0 / (lam_max + lam_min)
    rho_star = (kappa - 1.0) / (kappa + 1.0)

    assert np.isclose(kappa, 5.0)
    assert np.isclose(eta_crit, 0.2)
    assert np.isclose(eta_star, 1.0 / 6.0)
    assert np.isclose(rho_star, 2.0 / 3.0)

    theta0 = np.array([1.0, 1.0])
    H = np.diag([10.0, 2.0])
    theta1 = theta0 - eta_star * (H @ theta0)
    assert np.allclose(theta1, np.array([-2.0 / 3.0, 2.0 / 3.0]), atol=1e-12)


def verify_exercise_3_diagnosis():
    """Valida Exercicio 3: diagnostico de logs em H com lam_max=50, lam_min=0.5."""
    lam_max, lam_min = 50.0, 0.5
    eta_crit = 2.0 / lam_max  # 0.04
    eta_star = 2.0 / (lam_max + lam_min)  # 2 / 50.5 = 4/101
    kappa = lam_max / lam_min  # 100
    rho_star = (kappa - 1.0) / (kappa + 1.0)  # 99/101

    assert np.isclose(eta_crit, 0.04)
    assert np.isclose(eta_star, 4.0 / 101.0)
    assert np.isclose(rho_star, 99.0 / 101.0)

    # Log A: eta = 0.045 -> fator no modo rapido = 1 - 0.045 * 50 = -1.25
    assert np.isclose(1.0 - 0.045 * lam_max, -1.25)
    # Log B: eta = 0.02 -> fator no modo lento = 1 - 0.02 * 0.5 = 0.99
    assert np.isclose(1.0 - 0.02 * lam_min, 0.99)
    # Em 100 passos, Log B reduz o erro do modo lento apenas para 0.99^100 ~ 0.3660
    assert np.isclose(0.99 ** 100, 0.3660323412732292, atol=1e-12)
    # Com eta_star, em 100 passos o fator cai para (99/101)^100 ~ 0.1353
    assert np.isclose((99.0 / 101.0) ** 100, 0.13532626064379136, atol=1e-12)


def verify_exercise_5_interleaved_pl_vs_spectral():
    """Valida Exercicio 5: Lema da Descida + PL vs taxa espectral otima em eta*."""
    # Para kappa = 100:
    # PL com eta = 1/L garante f(theta^(t)) <= (1 - 1/kappa)^t f(theta^(0))
    # Espectral com eta* garante f(theta^(t)) <= ((kappa-1)/(kappa+1))^(2t) f(theta^(0))
    kappa = 100.0
    rate_pl = 1.0 - 1.0 / kappa  # 0.99
    rate_opt_loss = ((kappa - 1.0) / (kappa + 1.0)) ** 2  # (99/101)^2 ~ 0.960788
    assert np.isclose(rate_pl, 0.99)
    assert np.isclose(rate_opt_loss, (99.0 / 101.0) ** 2, atol=1e-12)

    # Razao de iteracoes para atingir erro relativo eps: ln(rate_opt_loss) / ln(rate_pl) -> 4
    speedup = np.log(rate_opt_loss) / np.log(rate_pl)
    assert np.isclose(speedup, 3.980099172447358, atol=1e-9)
    assert abs(speedup - 4.0) < 0.03
    steps_pl = int(np.ceil(np.log(1e-4) / np.log(rate_pl)))
    steps_esp = int(np.ceil(np.log(1e-4) / np.log(rate_opt_loss)))
    assert steps_pl == 917 and steps_esp == 231

    # Verifica numericamente a desigualdade PL com mu = lam_min em matriz SPD nao diagonal
    rng = np.random.default_rng(12)
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    eigs = np.array([100.0, 20.0, 5.0, 1.0])
    H = Q @ np.diag(eigs) @ Q.T
    theta = rng.normal(size=(4,))
    f_val = 0.5 * float(theta @ H @ theta)
    grad = H @ theta
    grad_norm_sq = float(grad @ grad)
    # 0.5 * ||grad||^2 >= lam_min * f_val
    assert 0.5 * grad_norm_sq >= eigs[-1] * f_val - 1e-12


def main():
    verify_permutation_nonconvexity()
    verify_worked_example_12_1_gd_kappa25()
    verify_saddle_probability_and_escape()
    verify_exercise_1_warmup()
    verify_exercise_3_diagnosis()
    verify_exercise_5_interleaved_pl_vs_spectral()
    print("cap12_verify.py: TODAS AS ASSERCOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
