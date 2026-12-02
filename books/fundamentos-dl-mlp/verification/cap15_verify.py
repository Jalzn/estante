"""Verificacao computacional completa do Capitulo 15 (cap15.yaml).

Valida via assercoes explicitas:
- Filtro espectral da regularizacao L2 (ridge) via SVD (cap15-eq-ridge-svd);
- Proposicao 15.1 (cap15-prop-early-stopping): equivalencia espectral entre
  parada antecipada (early stopping) do GD e regularizacao L2;
- Exemplo 15.1 (cap15-ex-trab-filtros): fatores espectrais para sigma = (3.0, 1.0, 0.2);
- Inverted dropout (esperanca, variancia) e label smoothing (diferenca finita de logits);
- Teorema 15.1 (cap15-thm-vies-implicito-gd): convergencia direcional do GD sem
  regularizacao em perda logistica para a solucao SVM de margem maxima;
- Checkpoints 1 e 2;
- Codewalk (cap15-code-filtros-e-vies);
- Exercicios 1 a 5 (cap15-ex-01 a cap15-ex-05).

Compatibilidade: Python 3.9+ e NumPy 2.0+ (sem union types X | Y).
"""

import math
import numpy as np


def verify_ridge_and_early_stopping_proposition():
    """Valida cap15-eq-ridge-svd e Proposicao 15.1 (cap15-prop-early-stopping)."""
    rng = np.random.default_rng(15)
    # Constroi matriz X (12 x 4) com valores singulares conhecidos
    U_raw, _ = np.linalg.qr(rng.normal(size=(12, 4)))
    V_raw, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    sigmas = np.array([3.0, 1.5, 0.8, 0.2])
    X = U_raw @ np.diag(sigmas) @ V_raw.T
    y = rng.normal(size=12)

    # 1) Solucao ridge matricial vs. formula espectral SVD
    lam = 1.0
    w_ridge_mat = np.linalg.solve(X.T @ X + lam * np.eye(4), X.T @ y)
    f_ridge = (sigmas ** 2) / (sigmas ** 2 + lam)
    w_ridge_svd = V_raw @ (f_ridge * (U_raw.T @ y) / sigmas)
    assert np.allclose(w_ridge_mat, w_ridge_svd, atol=1e-12)

    # 2) GD puro a partir de w_0 = 0 vs. formula espectral de early stopping
    eta = 0.05  # < 2 / sigma_max^2 = 2/9 ~= 0.2222
    t_steps = 20
    w = np.zeros(4)
    for _ in range(t_steps):
        grad = X.T @ (X @ w - y)
        w = w - eta * grad

    f_es = 1.0 - (1.0 - eta * (sigmas ** 2)) ** t_steps
    w_es_svd = V_raw @ (f_es * (U_raw.T @ y) / sigmas)
    assert np.allclose(w, w_es_svd, atol=1e-12)


def verify_worked_example_filters():
    """Valida Exemplo 15.1 (cap15-ex-trab-filtros): ridge vs. early stopping."""
    sigmas = np.array([3.0, 1.0, 0.2])
    eta = 0.05
    t_steps = 20
    lam_eff = 1.0 / (eta * t_steps)  # 1.0

    assert math.isclose(lam_eff, 1.0, rel_tol=1e-12)
    assert eta < 2.0 / (sigmas[0] ** 2)  # 0.05 < 0.2222...

    f_ridge = (sigmas ** 2) / (sigmas ** 2 + lam_eff)
    f_es = 1.0 - (1.0 - eta * (sigmas ** 2)) ** t_steps
    f_exp = 1.0 - np.exp(-eta * t_steps * (sigmas ** 2))

    # Modo 1: sigma_1 = 3.0 (sigma^2 = 9.0)
    assert math.isclose(f_ridge[0], 0.9, abs_tol=1e-12)
    assert math.isclose(f_es[0], 1.0 - 0.55 ** 20, abs_tol=1e-12)
    assert math.isclose(f_es[0], 0.999993585, abs_tol=1e-6)
    assert math.isclose(f_exp[0], 1.0 - math.exp(-9.0), abs_tol=1e-12)

    # Modo 2: sigma_2 = 1.0 (sigma^2 = 1.0)
    assert math.isclose(f_ridge[1], 0.5, abs_tol=1e-12)
    assert math.isclose(f_es[1], 1.0 - 0.95 ** 20, abs_tol=1e-12)
    assert math.isclose(f_es[1], 0.6415140776, abs_tol=1e-6)
    assert math.isclose(f_exp[1], 1.0 - math.exp(-1.0), abs_tol=1e-12)
    assert math.isclose(f_exp[1], 0.6321205588, abs_tol=1e-6)

    # Modo 3 (faded): sigma_3 = 0.2 (sigma^2 = 0.04)
    assert math.isclose(f_ridge[2], 0.04 / 1.04, abs_tol=1e-12)
    assert math.isclose(f_ridge[2], 0.0384615385, abs_tol=1e-6)
    assert math.isclose(f_es[2], 1.0 - 0.998 ** 20, abs_tol=1e-12)
    assert math.isclose(f_es[2], 0.0392499824, abs_tol=1e-6)
    assert math.isclose(f_exp[2], 1.0 - math.exp(-0.04), abs_tol=1e-12)
    assert math.isclose(f_exp[2], 0.0392105608, abs_tol=1e-6)


def verify_dropout_and_label_smoothing():
    """Valida esperanca/variancia do inverted dropout e logit otimo no label smoothing."""
    # Inverted dropout via Monte Carlo + analitico
    rng = np.random.default_rng(150)
    h = np.array([2.0, -1.5, 0.8])
    p = 0.25
    n_mc = 200000
    masks = (rng.random((n_mc, 3)) >= p).astype(float)
    h_tilde = masks * h / (1.0 - p)
    assert np.allclose(h_tilde.mean(axis=0), h, atol=0.02)
    expected_var = (p / (1.0 - p)) * (h ** 2)
    assert np.allclose(h_tilde.var(axis=0), expected_var, atol=0.04)

    # Label smoothing: q_c = 1 - eps + eps/K, q_j = eps/K (j != c)
    # Diferenca otima de logits: z_c - z_j = ln(q_c / q_j) = ln(K*(1 - eps)/eps + 1)
    K = 10
    eps = 0.1
    q_c = (1.0 - eps) + eps / K  # 0.91
    q_j = eps / K                # 0.01
    delta_z = math.log(q_c / q_j)
    delta_z_formula = math.log(K * (1.0 - eps) / eps + 1.0)
    assert math.isclose(q_c, 0.91, abs_tol=1e-12)
    assert math.isclose(q_j, 0.01, abs_tol=1e-12)
    assert math.isclose(delta_z, delta_z_formula, abs_tol=1e-12)
    assert math.isclose(delta_z, math.log(91.0), abs_tol=1e-12)
    assert math.isclose(delta_z, 4.5108595065, abs_tol=1e-6)


def verify_implicit_bias_max_margin():
    """Valida Teorema 15.1 e codewalk: alinhamento cosseno do GD para w_SVM."""
    # Conjunto 2D linearmente separavel (sem vies) cuja solucao SVM hard-margin
    # e exatamente conhecida por KKT:
    # Vetores de suporte: (1, 1) [+1] e (-1, 1) [-1]?
    # Melhor: incluir (1, 0) [+1] e (-1, 0) [-1] + pontos assimetricos fora da margem
    # para que o gradiente inicial NAO esteja alinhado a w_SVM!
    X = np.array([
        [1.0,  0.5],    # +1 (vetor de suporte)
        [1.0, -0.5],    # +1 (vetor de suporte)
        [2.0,  5.0],    # +1 (ponto distante enviesando o gradiente inicial)
        [-1.0,  0.5],   # -1 (vetor de suporte)
        [-1.0, -0.5],   # -1 (vetor de suporte)
        [-2.0, -5.0],   # -1 (ponto distante enviesando o gradiente inicial)
    ])
    y = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])

    # Verifica que w_svm = [1.0, 0.0] satisfaz KKT do SVM hard-margin:
    # y_i (w^T x_i) >= 1 para todos os pontos, igualdade nos 4 suportes,
    # e w_svm = sum alpha_i y_i x_i com alpha_i = 0.25 nos 4 suportes (> 0).
    w_svm = np.array([1.0, 0.0])
    margins = y * (X @ w_svm)
    assert np.all(margins >= 1.0 - 1e-12)
    assert np.sum(np.isclose(margins, 1.0)) == 4
    w_kkt = 0.25 * (y[0] * X[0] + y[1] * X[1] + y[3] * X[3] + y[4] * X[4])
    assert np.allclose(w_kkt, w_svm, atol=1e-12)

    # Executa GD puro (sem L2) na perda logistica a partir de w_0 = [0, 0]
    w = np.zeros(2)
    eta = 0.5
    cos_history = {}
    norm_history = {}
    for step in range(1, 20001):
        z = y * (X @ w)
        # sigmoid(-z) = 1 / (1 + exp(z))
        probs = 1.0 / (1.0 + np.exp(np.clip(z, -500.0, 500.0)))
        grad = -(X.T @ (probs * y)) / len(y)
        w = w - eta * grad
        if step in (1, 10, 100, 1000, 10000, 20000):
            norm_w = float(np.linalg.norm(w))
            cos_sim = float(np.dot(w, w_svm) / (norm_w * np.linalg.norm(w_svm)))
            cos_history[step] = cos_sim
            norm_history[step] = norm_w

    # No passo 1, gradiente inicial e enviesado pelos pontos distantes (cos < 0.99)
    assert cos_history[1] < 0.99
    # Ao longo do treino, ||w_t|| cresce logaritmicamente e cos -> 1
    assert norm_history[10000] > norm_history[1000] > norm_history[100] > norm_history[10]
    assert cos_history[20000] > cos_history[1000] > cos_history[100] > cos_history[10]
    assert cos_history[20000] > 0.9999

    return cos_history, norm_history


def verify_checkpoints():
    """Valida numericamente Checkpoints 1 e 2."""
    # Checkpoint 1: dobrar eta e reduzir t pela metade mantem eta*t constante
    sigma = 0.5
    eta1, t1 = 0.05, 40
    eta2, t2 = 0.10, 20
    assert math.isclose(eta1 * t1, eta2 * t2, rel_tol=1e-12)
    f1 = 1.0 - (1.0 - eta1 * sigma ** 2) ** t1
    f2 = 1.0 - (1.0 - eta2 * sigma ** 2) ** t2
    # Ambos proximos a 1 - exp(-eta*t*sigma^2) = 1 - exp(-0.5) ~= 0.3935
    f_cont = 1.0 - math.exp(-eta1 * t1 * sigma ** 2)
    assert abs(f1 - f_cont) < 0.005
    assert abs(f2 - f_cont) < 0.01

    # Componente no nucleo ker(X) nao e tocada pelo GD (permanece igual a w_0_null)
    X = np.array([[1.0, 1.0]])
    y = np.array([2.0])
    w = np.array([0.0, 4.0])  # projeccao no nucleo v_null = [1, -1]/sqrt(2) e -2*sqrt(2)
    v_null = np.array([1.0, -1.0]) / math.sqrt(2.0)
    proj0 = float(np.dot(w, v_null))
    for _ in range(50):
        w = w - 0.1 * (X.T @ (X @ w - y))
    assert math.isclose(float(np.dot(w, v_null)), proj0, abs_tol=1e-12)


def verify_ex_01():
    """Valida Exercicio 1 (warmup): inverted dropout e label smoothing."""
    # Parte A: inverted dropout com h = 2.4, p = 0.25
    h = 2.4
    p = 0.25
    h_active = h / (1.0 - p)  # 2.4 / 0.75 = 3.2
    mean_h = (1.0 - p) * h_active + p * 0.0
    var_h = (p / (1.0 - p)) * (h ** 2)  # (1/3) * 5.76 = 1.92
    assert math.isclose(h_active, 3.2, abs_tol=1e-12)
    assert math.isclose(mean_h, 2.4, abs_tol=1e-12)
    assert math.isclose(var_h, 1.92, abs_tol=1e-12)

    # Parte B: label smoothing com K = 4, eps = 0.1
    K = 4
    eps = 0.1
    y_true = np.array([1.0, 0.0, 0.0, 0.0])
    y_smooth = (1.0 - eps) * y_true + (eps / K) * np.ones(K)
    assert np.allclose(y_smooth, np.array([0.925, 0.025, 0.025, 0.025]), atol=1e-12)
    delta_z = math.log(y_smooth[0] / y_smooth[1])  # ln(37)
    assert math.isclose(delta_z, math.log(37.0), abs_tol=1e-12)
    assert math.isclose(delta_z, 3.6109179126, abs_tol=1e-6)


def verify_ex_02():
    """Valida Exercicio 2 (fading): reducao da variancia do ruido por ridge e early stopping."""
    # Modelo com 2 valores singulares sigma_1 = 4.0, sigma_2 = 0.25, ruido sigma_eps = 0.2
    # eta = 0.02 (< 2/16 = 0.125), t = 50 => eta*t = 1.0, lam = 1.0
    s1, s2 = 4.0, 0.25
    eta, t = 0.02, 50
    lam = 1.0
    sigma_eps_sq = 0.04  # 0.2^2

    # Variancia no modo i: sigma_eps^2 * (f_i / sigma_i)^2
    # Modo 1 (dado): OLS -> 0.04 / 16 = 0.0025; ridge f1 = 16/17 ~= 0.9412
    var1_ols = sigma_eps_sq / (s1 ** 2)
    f1_ridge = (s1 ** 2) / (s1 ** 2 + lam)
    f1_es = 1.0 - (1.0 - eta * s1 ** 2) ** t
    var1_ridge = sigma_eps_sq * (f1_ridge / s1) ** 2
    var1_es = sigma_eps_sq * (f1_es / s1) ** 2

    assert math.isclose(var1_ols, 0.0025, abs_tol=1e-12)
    assert math.isclose(f1_ridge, 16.0 / 17.0, abs_tol=1e-12)
    assert math.isclose(f1_es, 1.0 - 0.68 ** 50, abs_tol=1e-12)
    assert math.isclose(var1_ridge, 0.0022145329, abs_tol=1e-6)
    assert math.isclose(var1_es, 0.0025, abs_tol=1e-8)

    # Modo 2 (completar): sigma_2 = 0.25 (sigma_2^2 = 0.0625)
    var2_ols = sigma_eps_sq / (s2 ** 2)  # 0.04 / 0.0625 = 0.64
    f2_ridge = (s2 ** 2) / (s2 ** 2 + lam)  # 0.0625 / 1.0625 = 1/17 ~= 0.058824
    f2_es = 1.0 - (1.0 - eta * s2 ** 2) ** t  # 1 - (0.99875)^50 ~= 0.060623
    var2_ridge = sigma_eps_sq * (f2_ridge / s2) ** 2
    var2_es = sigma_eps_sq * (f2_es / s2) ** 2

    assert math.isclose(var2_ols, 0.64, abs_tol=1e-12)
    assert math.isclose(f2_ridge, 1.0 / 17.0, abs_tol=1e-12)
    assert math.isclose(f2_es, 0.0606230804, abs_tol=1e-6)
    assert math.isclose(var2_ridge, 0.64 / 289.0, abs_tol=1e-12)  # 0.00221453
    assert math.isclose(var2_es, 0.00235210, abs_tol=1e-6)
    # Reducao de variancia no modo 2: 289x no ridge e ~272x no early stopping!
    assert math.isclose(var2_ols / var2_ridge, 289.0, abs_tol=1e-9)
    assert math.isclose(var2_ols / var2_es, 272.0972, abs_tol=1e-2)


def verify_ex_03():
    """Valida Exercicio 3 (application): KL no label smoothing e analise de calibracao."""
    K = 10
    eps = 0.1
    u = np.full(K, 1.0 / K)
    y_smooth = np.full(K, eps / K)
    y_smooth[0] += 1.0 - eps  # 0.91

    # D_KL(y_smooth || u) = sum y_smooth * ln(K * y_smooth)
    kl_smooth_u = float(np.sum(y_smooth * np.log(K * y_smooth)))
    # D_KL(one_hot || u) = ln(K) = ln(10)
    kl_onehot_u = math.log(K)
    # Entropia de y_smooth: H(y_smooth) = ln(K) - D_KL(y_smooth || u)
    h_smooth = float(-np.sum(y_smooth * np.log(y_smooth)))

    assert math.isclose(kl_onehot_u, 2.302585093, abs_tol=1e-6)
    assert math.isclose(h_smooth, 0.5002880351, abs_tol=1e-6)
    assert math.isclose(kl_smooth_u, kl_onehot_u - h_smooth, abs_tol=1e-12)
    assert math.isclose(kl_smooth_u, 1.8022970579, abs_tol=1e-6)

    # Diferenca de logits otima: ln(91) ~= 4.5109
    assert math.isclose(math.log(y_smooth[0] / y_smooth[1]), 4.5108595065, abs_tol=1e-6)


def verify_ex_04():
    """Valida Exercicio 4 (proof): inverted dropout em regressao linear = L2 ponderada."""
    rng = np.random.default_rng(42)
    n, d = 10, 4
    X = rng.normal(size=(n, d))
    y = rng.normal(size=n)
    w = rng.normal(size=d)
    p = 0.3

    # Formula analitica exata:
    # 0.5 * E[||X_tilde w - y||^2] = 0.5 * ||X w - y||^2 + 0.5 * (p / (1 - p)) * w^T diag(X^T X) w
    base_loss = 0.5 * float(np.sum((X @ w - y) ** 2))
    diag_xtx = np.sum(X ** 2, axis=0)
    reg_term = 0.5 * (p / (1.0 - p)) * float(np.sum(diag_xtx * (w ** 2)))
    expected_total = base_loss + reg_term

    # Conferencia por Monte Carlo com 100 000 mascaras
    n_mc = 100000
    masks = (rng.random((n_mc, n, d)) >= p).astype(float) / (1.0 - p)
    # (n_mc, n, d) @ (d,) -> (n_mc, n)
    preds = np.einsum("mnd,d->mn", masks * X[None, :, :], w)
    mc_loss = 0.5 * float(np.mean(np.sum((preds - y[None, :]) ** 2, axis=1)))
    assert abs(mc_loss - expected_total) / expected_total < 0.005

    # Conferencia exata por enumeracao completa para n=2, d=2 (2^4 = 16 mascaras)
    X_s = np.array([[1.0, 2.0], [3.0, -1.0]])
    y_s = np.array([0.5, -1.0])
    w_s = np.array([1.2, -0.7])
    exact_sum = 0.0
    for bits in range(16):
        m = np.array([(bits >> k) & 1 for k in range(4)], dtype=float).reshape(2, 2)
        prob = ((1.0 - p) ** np.sum(m)) * (p ** (4.0 - np.sum(m)))
        X_tilde = (m / (1.0 - p)) * X_s
        exact_sum += prob * 0.5 * float(np.sum((X_tilde @ w_s - y_s) ** 2))

    exact_formula = (
        0.5 * float(np.sum((X_s @ w_s - y_s) ** 2))
        + 0.5 * (p / (1.0 - p)) * float(np.sum(np.sum(X_s ** 2, axis=0) * (w_s ** 2)))
    )
    assert math.isclose(exact_sum, exact_formula, rel_tol=1e-12)


def verify_ex_05():
    """Valida Exercicio 5 (interleaved): SVD (cap01), AdamW (cap14) e filtros (cap15)."""
    # X com sigma_1 = 4.0, sigma_2 = 0.2 => kappa(X) = 20, kappa(X^T X) = 400
    s1, s2 = 4.0, 0.2
    kappa_x = s1 / s2
    kappa_h = (s1 ** 2) / (s2 ** 2)
    assert math.isclose(kappa_x, 20.0, abs_tol=1e-12)
    assert math.isclose(kappa_h, 400.0, abs_tol=1e-12)

    # Com lam = 0.4 e eta = 0.05 (< 2/16 = 0.125), t = 50 => eta*t = 2.5 (lam_eff = 0.4)
    lam = 0.4
    eta = 0.05
    t = 50
    f_ridge_1 = (s1 ** 2) / (s1 ** 2 + lam)  # 16 / 16.4 = 0.97561
    f_ridge_2 = (s2 ** 2) / (s2 ** 2 + lam)  # 0.04 / 0.44 = 0.09091
    f_es_1 = 1.0 - (1.0 - eta * s1 ** 2) ** t  # 1 - 0.2^50 ~= 1.0
    f_es_2 = 1.0 - (1.0 - eta * s2 ** 2) ** t  # 1 - 0.998^50 ~= 0.09525

    assert math.isclose(f_ridge_1, 16.0 / 16.4, abs_tol=1e-12)
    assert math.isclose(f_ridge_2, 0.04 / 0.44, abs_tol=1e-12)
    assert math.isclose(f_es_1, 1.0, abs_tol=1e-12)
    assert math.isclose(f_es_2, 0.09525318, abs_tol=1e-6)

    # No AdamW com w_0 = 0 nao ha diferenca no inicio; em regime estacionario com
    # curvaturas h1 = 16 e h2 = 0.04 (razao 400), no Adam+L2 a forca efetiva de L2
    # na direcao de curvatura alta e atenuada por ~|g_1|/|g_2|, enquanto AdamW aplica
    # decaimento multiplicativo uniforme (1 - eta*lam) em todas as coordenadas.
    # Conferimos o fator de contracao uniforme por passo em AdamW:
    assert math.isclose(1.0 - eta * lam, 0.98, abs_tol=1e-12)


def main():
    verify_ridge_and_early_stopping_proposition()
    verify_worked_example_filters()
    verify_dropout_and_label_smoothing()
    cos_hist, norm_hist = verify_implicit_bias_max_margin()
    verify_checkpoints()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("Implicit bias check:")
    for k in (1, 10, 100, 1000, 10000, 20000):
        print(f"  t={k:5d}: ||w_t||={norm_hist[k]:.4f}, cos={cos_hist[k]:.6f}")
    print("cap15_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")


if __name__ == "__main__":
    main()
