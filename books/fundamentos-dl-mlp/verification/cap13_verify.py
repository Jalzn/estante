"""Verificacao computacional completa do Capitulo 13 (cap13.yaml).

Valida via assercoes explicitas:
- Proposicao 13.1: nao enviesamento e covariancia do estimador de gradiente em minilote
  com reposicao (1/B * Sigma) e sem reposicao (((n - B) / (n - 1)) * (1/B) * Sigma);
- Teorema 13.1: convergencia do SGD sob L-suavidade e condicao PL, e piso de ruido;
- Teorema 13.2: analise espectral do momento de Polyak em quadraticas, parametros
  otimos (beta*, eta*), fator de contracao (sqrt(kappa)-1)/(sqrt(kappa)+1) e condicao
  de estabilidade eta * lambda_max < 2 * (1 + beta);
- Exemplo 13.1 (cap13-ex-trab-polyak-kappa100): GD vs. Polyak para kappa = 100;
- Exemplo 13.2 (cap13-ex-trab-piso-ruido-sgd): piso de ruido e escalonamento linear;
- Checkpoint 1 e Checkpoint 2;
- Codewalk (cap13-code-momentum-sgd): GD, Polyak e NAG em kappa = 100 + SGD em minilote;
- Exercicios 1 a 5 (cap13-ex-01 a cap13-ex-05).

Compatibilidade: Python 3.9+ e NumPy 2.0+ (sem union types X | Y).
"""

import itertools
import math
import numpy as np


def verify_minibatch_covariance_proposition():
    """Valida a Proposicao 13.1 por enumeracao exata (sem e com reposicao)."""
    G = np.array(
        [
            [2.0, 1.0],
            [0.0, 3.0],
            [-2.0, -1.0],
            [4.0, 1.0],
            [1.0, -4.0],
        ],
        dtype=float,
    )
    n = G.shape[0]
    g_mean = G.mean(axis=0)
    centered = G - g_mean
    Sigma = (centered.T @ centered) / n

    for B in [1, 2, 3, n]:
        # 1) Sem reposicao: enumeracao exata de todos os C(n, B) subconjuntos
        combos = list(itertools.combinations(range(n), B))
        means_wo = np.array([G[list(c)].mean(axis=0) for c in combos])
        assert np.allclose(means_wo.mean(axis=0), g_mean, atol=1e-12)
        cov_wo = ((means_wo - g_mean).T @ (means_wo - g_mean)) / len(combos)
        expected_wo = ((n - B) / (n - 1)) * (Sigma / B)
        assert np.allclose(cov_wo, expected_wo, atol=1e-12)

        # 2) Com reposicao: enumeracao exata de todas as n^B tuplas (para B <= 3)
        if B <= 3:
            tuples = list(itertools.product(range(n), repeat=B))
            means_wr = np.array([G[list(t)].mean(axis=0) for t in tuples])
            assert np.allclose(means_wr.mean(axis=0), g_mean, atol=1e-12)
            cov_wr = ((means_wr - g_mean).T @ (means_wr - g_mean)) / len(tuples)
            expected_wr = Sigma / B
            assert np.allclose(cov_wr, expected_wr, atol=1e-12)


def verify_sgd_noise_floor_theorem():
    """Valida a cota do Teorema 13.1 em uma quadratica estocastica 1D."""
    # f(theta) = 0.5 * L * theta^2 => L-suave e mu-PL com mu = L
    L = 4.0
    mu = 4.0
    eta = 0.1  # <= 1/L = 0.25
    sigma2 = 0.8
    theta0 = 3.0
    delta0 = 0.5 * L * theta0 ** 2

    # Esperanca exata via recorrencia de segundo momento:
    # E[theta_{t+1}^2] = (1 - eta*L)^2 E[theta_t^2] + eta^2 * sigma2
    e_sq = theta0 ** 2
    for t in range(1, 50):
        e_sq = (1.0 - eta * L) ** 2 * e_sq + (eta ** 2) * sigma2
        exact_gap = 0.5 * L * e_sq
        bound = ((1.0 - mu * eta) ** t) * delta0 + (L * eta * sigma2) / (2.0 * mu)
        assert exact_gap <= bound + 1e-12

    # Piso estacionario exato vs cota superior
    exact_floor = 0.5 * L * (eta ** 2 * sigma2) / (1.0 - (1.0 - eta * L) ** 2)
    bound_floor = (L * eta * sigma2) / (2.0 * mu)
    assert exact_floor < bound_floor


def verify_polyak_spectral_theorem():
    """Valida o Teorema 13.2: polinomio caracteristico, parametros otimos e estabilidade."""
    for lam_min, lam_max in [(1.0, 10.0), (1.0, 100.0), (0.5, 200.0), (2.0, 50.0)]:
        kappa = lam_max / lam_min
        sqrt_k = math.sqrt(kappa)
        beta_star = ((sqrt_k - 1.0) / (sqrt_k + 1.0)) ** 2
        eta_star = 4.0 / ((math.sqrt(lam_max) + math.sqrt(lam_min)) ** 2)
        rho_star = (sqrt_k - 1.0) / (sqrt_k + 1.0)
        assert math.isclose(math.sqrt(beta_star), rho_star, rel_tol=1e-12)

        # Checa raio espectral de T_i para 50 autovalores no intervalo [lam_min, lam_max]
        for lam in np.linspace(lam_min, lam_max, 50):
            T = np.array([[1.0 + beta_star - eta_star * lam, -beta_star], [1.0, 0.0]])
            eigs = np.linalg.eigvals(T)
            rho = float(np.max(np.abs(eigs)))
            # Em raizes duplas (bloco de Jordan nos extremos), erro numerico e O(sqrt(eps_mach)) ~ 1e-8
            assert math.isclose(rho, rho_star, abs_tol=1e-7)

        # Checa condicao de estabilidade eta * lam_max < 2 * (1 + beta)
        beta = 0.9
        eta_crit = 2.0 * (1.0 + beta) / lam_max
        T_stable = np.array(
            [[1.0 + beta - (0.99 * eta_crit) * lam_max, -beta], [1.0, 0.0]]
        )
        T_unstable = np.array(
            [[1.0 + beta - (1.01 * eta_crit) * lam_max, -beta], [1.0, 0.0]]
        )
        assert np.max(np.abs(np.linalg.eigvals(T_stable))) < 1.0
        assert np.max(np.abs(np.linalg.eigvals(T_unstable))) > 1.0


def verify_worked_example_polyak():
    """Valida Exemplo 13.1 (cap13-ex-trab-polyak-kappa100): GD vs. Polyak em kappa=100."""
    lam_min = 1.0
    lam_max = 100.0
    kappa = lam_max / lam_min
    assert kappa == 100.0

    # GD otimo
    eta_gd = 2.0 / (lam_max + lam_min)
    rho_gd = (kappa - 1.0) / (kappa + 1.0)
    assert math.isclose(eta_gd, 2.0 / 101.0, rel_tol=1e-12)
    assert math.isclose(eta_gd, 0.019801980198, abs_tol=1e-9)
    assert math.isclose(rho_gd, 99.0 / 101.0, rel_tol=1e-12)
    assert math.isclose(rho_gd, 0.980198019802, abs_tol=1e-9)

    # Polyak otimo
    sqrt_k = math.sqrt(kappa)
    beta_p = ((sqrt_k - 1.0) / (sqrt_k + 1.0)) ** 2
    eta_p = 4.0 / ((math.sqrt(lam_max) + math.sqrt(lam_min)) ** 2)
    rho_p = (sqrt_k - 1.0) / (sqrt_k + 1.0)
    assert math.isclose(beta_p, 81.0 / 121.0, rel_tol=1e-12)
    assert math.isclose(beta_p, 0.6694214876, abs_tol=1e-9)
    assert math.isclose(eta_p, 4.0 / 121.0, rel_tol=1e-12)
    assert math.isclose(eta_p, 0.03305785124, abs_tol=1e-9)
    assert math.isclose(rho_p, 9.0 / 11.0, rel_tol=1e-12)
    assert math.isclose(rho_p, 0.81818181818, abs_tol=1e-9)

    # Iteracoes para reduzir por fator 10^-3 (passo faded)
    t_gd = math.ceil(math.log(1e-3) / math.log(rho_gd))
    t_p = math.ceil(math.log(1e-3) / math.log(rho_p))
    assert t_gd == 346
    assert t_p == 35
    assert math.isclose(t_gd / t_p, 346.0 / 35.0, abs_tol=1e-12)
    assert 9.8 < (t_gd / t_p) < 10.0


def verify_checkpoints():
    """Valida calculos numericos dos Checkpoints 1 e 2."""
    # Checkpoint 1: piso de ruido F = L * eta * sigma_B^2 / (2 * mu), sigma_B^2 = sigma_1^2 / B
    # Reduzir eta -> eta/2 reduz piso por 2x; quadruplicar B -> 4B reduz piso por 4x
    L, mu, sigma1_sq, eta, B = 10.0, 1.0, 8.0, 0.05, 8
    f0 = (L * eta * (sigma1_sq / B)) / (2.0 * mu)
    f_half_eta = (L * (eta / 2.0) * (sigma1_sq / B)) / (2.0 * mu)
    f_quad_b = (L * eta * (sigma1_sq / (4 * B))) / (2.0 * mu)
    assert math.isclose(f_half_eta / f0, 0.5, rel_tol=1e-12)
    assert math.isclose(f_quad_b / f0, 0.25, rel_tol=1e-12)

    # Checkpoint 2: Polyak vs NAG em f(theta) = 0.5 * lam * theta^2 quando theta_t = 0.1,
    # v_t = -2.0 (indo para a direita se update e theta - eta*v, logo v_t < 0 empurra theta > 0).
    lam = 10.0
    eta = 0.08
    beta = 0.8
    theta_t = 0.1
    v_t = -2.0  # velocidade anterior apontando para aumentar theta (afastando-se de 0)

    # Polyak: grad em theta_t = 10 * 0.1 = 1.0
    v_polyak = beta * v_t + lam * theta_t  # -1.6 + 1.0 = -0.6
    theta_polyak = theta_t - eta * v_polyak  # 0.1 - 0.08*(-0.6) = 0.148

    # NAG: lookahead theta_tilde = theta_t - eta * beta * v_t = 0.1 - 0.08*0.8*(-2.0) = 0.228
    theta_tilde = theta_t - eta * beta * v_t
    v_nag = beta * v_t + lam * theta_tilde  # -1.6 + 2.28 = +0.68
    theta_nag = theta_t - eta * v_nag  # 0.1 - 0.08*(0.68) = 0.0456
    assert math.isclose(theta_tilde, 0.228, abs_tol=1e-12)
    assert math.isclose(theta_polyak, 0.148, abs_tol=1e-12)
    assert math.isclose(theta_nag, 0.0456, abs_tol=1e-12)
    assert abs(theta_nag) < abs(theta_polyak)


def verify_codewalk_experiment():
    """Valida resultados qualitativos e numericos do codewalk cap13-code-momentum-sgd."""
    H = np.diag([1.0, 100.0])
    theta0 = np.array([2.0, 2.0])

    def run_quad(method, steps=80):
        theta = theta0.copy()
        v = np.zeros_like(theta)
        lam_min, lam_max = 1.0, 100.0
        kappa = lam_max / lam_min
        if method == "gd":
            eta = 2.0 / (lam_max + lam_min)
            for _ in range(steps):
                g = H @ theta
                theta = theta - eta * g
        elif method == "polyak":
            eta = 4.0 / ((math.sqrt(lam_max) + math.sqrt(lam_min)) ** 2)
            beta = ((math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)) ** 2
            for _ in range(steps):
                g = H @ theta
                v = beta * v + g
                theta = theta - eta * v
        elif method == "nag":
            eta = 1.0 / lam_max
            beta = (math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)
            for _ in range(steps):
                lookahead = theta - eta * beta * v
                g = H @ lookahead
                v = beta * v + g
                theta = theta - eta * v
        return 0.5 * float(theta @ H @ theta)

    loss_gd = run_quad("gd", 80)
    loss_polyak = run_quad("polyak", 80)
    loss_nag = run_quad("nag", 80)
    assert loss_polyak < loss_nag < loss_gd
    assert loss_gd > 8.0
    assert loss_polyak < 1e-7
    assert loss_nag < 1e-5


def verify_ex_01():
    """Valida Exercicio 1 (warmup): n=4 gradientes em R^2, B=2 com e sem reposicao."""
    G = np.array([[2.0, 0.0], [0.0, 2.0], [4.0, 2.0], [2.0, 4.0]], dtype=float)
    n, B = 4, 2
    g_mean = G.mean(axis=0)
    assert np.allclose(g_mean, np.array([2.0, 2.0]), atol=1e-12)

    centered = G - g_mean
    Sigma = (centered.T @ centered) / n
    assert np.allclose(Sigma, np.array([[2.0, 0.0], [0.0, 2.0]]), atol=1e-12)

    # Com reposicao: Sigma / B = I
    cov_wr = Sigma / B
    assert np.allclose(cov_wr, np.eye(2), atol=1e-12)

    # Sem reposicao: ((n - B)/(n - 1)) * (Sigma / B) = (2/3) * I
    cov_wo = ((n - B) / (n - 1)) * (Sigma / B)
    assert np.allclose(cov_wo, (2.0 / 3.0) * np.eye(2), atol=1e-12)

    # Conferencia por enumeracao direta dos 6 pares
    pairs = list(itertools.combinations(range(n), B))
    means = np.array([G[list(p)].mean(axis=0) for p in pairs])
    cov_enum = ((means - g_mean).T @ (means - g_mean)) / len(pairs)
    assert np.allclose(cov_enum, cov_wo, atol=1e-12)


def verify_ex_02():
    """Valida Exercicio 2 (fading): piso de ruido e escalonamento linear eta/B."""
    L = 10.0
    mu = 0.5
    sigma1_sq = 4.0
    B = 16
    eta = 0.05
    delta0 = 10.0

    # Passo 1 e 2 (dados no enunciado)
    sigma_B_sq = sigma1_sq / B  # 0.25
    q = 1.0 - mu * eta  # 0.975
    assert math.isclose(sigma_B_sq, 0.25, abs_tol=1e-12)
    assert math.isclose(q, 0.975, abs_tol=1e-12)
    assert eta <= 1.0 / L

    # Passo 3: piso de ruido
    floor = (L * eta * sigma_B_sq) / (2.0 * mu)  # 0.125
    assert math.isclose(floor, 0.125, abs_tol=1e-12)

    # Passo 4: t onde q^t * delta0 <= floor => (0.975)^t <= 0.0125
    t_eq = math.ceil(math.log(floor / delta0) / math.log(q))
    assert t_eq == 174  # ln(0.0125)/ln(0.975) = 173.0808 -> teto 174
    assert (q ** 173) * delta0 > floor
    assert (q ** 174) * delta0 <= floor

    # Passo 5: escalonamento linear B -> 32, eta -> 0.10 (ainda <= 1/L = 0.10)
    B2, eta2 = 32, 0.10
    assert eta2 <= 1.0 / L + 1e-12
    sigma_B2_sq = sigma1_sq / B2  # 0.125
    floor2 = (L * eta2 * sigma_B2_sq) / (2.0 * mu)  # 0.125 (identico!)
    q2 = 1.0 - mu * eta2  # 0.95
    t_eq2 = math.ceil(math.log(floor2 / delta0) / math.log(q2))
    assert math.isclose(floor2, floor, abs_tol=1e-12)
    assert math.isclose(q2, 0.95, abs_tol=1e-12)
    assert t_eq2 == 86


def verify_ex_03():
    """Valida Exercicio 3 (engineering): SGD + Polyak/NAG e schedule Robbins-Monro."""
    rng = np.random.default_rng(7)
    n, d = 200, 4
    # Design mal condicionado com kappa ~ 50
    eigvals = np.array([1.0, 5.0, 20.0, 50.0])
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    X = rng.normal(size=(n, d))
    # Ajusta covariancia amostral de X para ter autovalores exatos
    Xc = X - X.mean(axis=0)
    U, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    X_cond = U @ np.diag(np.sqrt(n * eigvals)) @ Q.T
    w_true = np.array([1.5, -2.0, 0.5, 1.0])
    y = X_cond @ w_true + rng.normal(0.0, 0.5, size=n)

    # Solucao exata de minimos quadrados
    H = (X_cond.T @ X_cond) / n
    g0 = (X_cond.T @ y) / n
    w_star = np.linalg.solve(H, g0)

    def full_loss(w):
        r = X_cond @ w - y
        return 0.5 * float(np.mean(r ** 2))

    f_star = full_loss(w_star)

    def run_sgd(schedule, steps=1200, B=16, eta0=0.015, beta=0.8):
        w = np.zeros(d)
        v = np.zeros(d)
        r_local = np.random.default_rng(123)
        gaps = []
        for t in range(steps):
            idx = r_local.choice(n, size=B, replace=False)
            xb, yb = X_cond[idx], y[idx]
            eta_t = eta0 if schedule == "const" else eta0 / (1.0 + 0.01 * t)
            g = (xb.T @ (xb @ w - yb)) / B
            v = beta * v + g
            w = w - eta_t * v
            if t >= steps - 100:
                gaps.append(full_loss(w) - f_star)
        return float(np.mean(gaps))

    gap_const = run_sgd("const")
    gap_rm = run_sgd("rm")
    assert gap_rm < gap_const
    assert gap_rm < 0.05


def verify_ex_04():
    """Valida Exercicio 4 (proof): estabilidade de Polyak eta * lam_max < 2 * (1 + beta)."""
    lam_max = 100.0
    eta = 0.035
    beta = 0.9

    # GD sem momento (beta = 0): |1 - eta * lam_max| = |1 - 3.5| = 2.5 > 1 (diverge!)
    rho_gd = abs(1.0 - eta * lam_max)
    assert math.isclose(rho_gd, 2.5, abs_tol=1e-12)
    assert rho_gd > 1.0

    # Polyak com beta = 0.9: 2*(1 + beta) = 3.8 > 3.5 = eta * lam_max (estavel!)
    assert eta * lam_max < 2.0 * (1.0 + beta)
    T = np.array([[1.0 + beta - eta * lam_max, -beta], [1.0, 0.0]])
    # Polinomio: r^2 + 1.6 r + 0.9 = 0 => Delta = 2.56 - 3.6 = -1.04 < 0 => |r| = sqrt(0.9)
    eigs = np.linalg.eigvals(T)
    rho_p = float(np.max(np.abs(eigs)))
    assert math.isclose(rho_p, math.sqrt(0.9), abs_tol=1e-12)
    assert math.isclose(rho_p, 0.94868329805, abs_tol=1e-9)
    assert rho_p < 1.0

    # Checa fronteira exata eta = 0.038 => r = -1 e -0.9 (raio espectral = 1)
    T_border = np.array([[1.0 + beta - 0.038 * lam_max, -beta], [1.0, 0.0]])
    assert math.isclose(float(np.max(np.abs(np.linalg.eigvals(T_border)))), 1.0, abs_tol=1e-12)


def verify_ex_05():
    """Valida Exercicio 5 (interleaved): covariancia estacionaria do SGD com ruido isotropico."""
    lams = np.array([1.0, 25.0])
    eta = 0.04  # < 2/25 = 0.08
    sigma2 = 0.5

    assert eta < 2.0 / lams.max()

    # Formula analitica: p_i = eta * sigma2 / (lam_i * (2 - eta * lam_i))
    p_inf = (eta * sigma2) / (lams * (2.0 - eta * lams))
    assert math.isclose(p_inf[0], 0.02 / 1.96, rel_tol=1e-12)
    assert math.isclose(p_inf[0], 1.0 / 98.0, rel_tol=1e-12)  # 0.01020408...
    assert math.isclose(p_inf[1], 0.02 / 25.0, rel_tol=1e-12)  # 0.0008 (pois 2 - 0.04*25 = 1)
    assert math.isclose(p_inf[1], 0.0008, abs_tol=1e-12)

    # E[f(theta_inf)] = 0.5 * sum(lam_i * p_i)
    e_f_inf = 0.5 * float(np.sum(lams * p_inf))
    # 0.5 * (1*(1/98) + 25*0.0008) = 0.5 * (1/98 + 0.02) = 0.5 * (0.01020408 + 0.02) = 0.01510204
    expected_ef = 0.5 * (1.0 / 98.0 + 0.02)
    assert math.isclose(e_f_inf, expected_ef, abs_tol=1e-12)
    assert math.isclose(e_f_inf, 0.015102040816, abs_tol=1e-9)

    # Confirmacao por Monte Carlo (10 000 trajetorias, 250 passos)
    rng = np.random.default_rng(2026)
    theta = np.zeros((10000, 2))
    std = math.sqrt(sigma2)
    for _ in range(250):
        noise = rng.normal(0.0, std, size=theta.shape)
        theta = theta * (1.0 - eta * lams) - eta * noise
    emp_var = np.mean(theta ** 2, axis=0)
    assert np.allclose(emp_var, p_inf, rtol=0.05)


def main():
    verify_minibatch_covariance_proposition()
    verify_sgd_noise_floor_theorem()
    verify_polyak_spectral_theorem()
    verify_worked_example_polyak()
    verify_checkpoints()
    verify_codewalk_experiment()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("cap13_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
