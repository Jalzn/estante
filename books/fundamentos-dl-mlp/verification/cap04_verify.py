"""Script de verificacao computacional do Capitulo 04 (cap04.yaml).

Valida 100% dos calculos numericos de exemplos trabalhados, checkpoints,
codewalk (log-sum-exp e simulacao Monte Carlo de vies-variancia) e
solucoes de exercicios usando Python 3.9+ e NumPy.
"""

from typing import Tuple
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Funcao sigmoide numericamente estavel."""
    z_arr = np.asarray(z, dtype=float)
    pos = z_arr >= 0.0
    out = np.empty_like(z_arr, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    exp_z = np.exp(z_arr[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def log_sum_exp(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Calcula log(sum(exp(logits))) com invariancia a translacao."""
    z = np.asarray(logits, dtype=float)
    m = np.max(z, axis=axis, keepdims=True)
    lse = m + np.log(np.sum(np.exp(z - m), axis=axis, keepdims=True))
    return np.squeeze(lse, axis=axis)


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax numericamente estavel via deslocamento pelo maximo."""
    z = np.asarray(logits, dtype=float)
    shifted = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)


def cross_entropy_from_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    """Entropia cruzada media em nats a partir de logits (B, K) e rotulos (B,)."""
    z = np.asarray(logits, dtype=float)
    y = np.asarray(targets, dtype=int)
    lse = log_sum_exp(z, axis=-1)
    chosen = z[np.arange(z.shape[0]), y]
    return float(np.mean(lse - chosen))


def verify_checkpoint_1() -> None:
    """Valida Checkpoint 1 (cap04-chk-bayes-l1): media vs mediana sob L1."""
    vals = np.array([0.0, 1.0, 10.0])
    probs = np.array([0.4, 0.4, 0.2])

    mean_y = float(np.sum(probs * vals))
    median_y = 1.0

    risk_l1_mean = float(np.sum(probs * np.abs(vals - mean_y)))
    risk_l1_median = float(np.sum(probs * np.abs(vals - median_y)))

    assert np.isclose(mean_y, 2.4, atol=1e-12)
    assert np.isclose(risk_l1_mean, 3.04, atol=1e-12)
    assert np.isclose(risk_l1_median, 2.20, atol=1e-12)
    assert risk_l1_median < risk_l1_mean

    # Confere que a media minimiza L2 (risco quadratico)
    risk_l2_mean = float(np.sum(probs * (vals - mean_y) ** 2))
    risk_l2_median = float(np.sum(probs * (vals - median_y) ** 2))
    assert np.isclose(risk_l2_mean, 14.64, atol=1e-12)
    assert np.isclose(risk_l2_median, 16.60, atol=1e-12)
    assert risk_l2_mean < risk_l2_median


def verify_worked_example_1() -> None:
    """Valida Exemplo 4.1 (cap04-ex-trab-lse): entropia cruzada e log-sum-exp."""
    z = np.array([1000.0, 1002.0, 999.0])
    # Indice 0-based 1 corresponde a classe y = 2 (1-based na matematica)
    y_idx = 1

    # Confirma overflow ingenuo em float64
    with np.errstate(over="ignore", invalid="ignore"):
        naive_exp = np.exp(z)
        assert np.all(np.isinf(naive_exp))
        naive_softmax = naive_exp / np.sum(naive_exp)
        assert np.all(np.isnan(naive_softmax))

    m = float(np.max(z))
    assert m == 1002.0

    z_shifted = z - m
    assert np.allclose(z_shifted, np.array([-2.0, 0.0, -3.0]), atol=1e-12)

    sum_exp = float(np.sum(np.exp(z_shifted)))
    lse = float(log_sum_exp(z))
    loss = float(lse - z[y_idx])
    probs = softmax(z)

    expected_sum = np.exp(-2.0) + 1.0 + np.exp(-3.0)
    expected_loss = float(np.log(expected_sum))

    assert np.isclose(sum_exp, expected_sum, atol=1e-12)
    assert np.isclose(sum_exp, 1.1851223522460785, atol=1e-12)
    assert np.isclose(lse, 1002.0 + expected_loss, atol=1e-12)
    assert np.isclose(lse, 1002.169846017988, atol=1e-6)
    assert np.isclose(loss, expected_loss, atol=1e-12)
    assert np.isclose(loss, 0.1698, atol=1e-4)

    assert np.allclose(probs, np.array([0.1142, 0.8438, 0.0420]), atol=1e-4)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-12)
    assert np.isclose(-np.log(probs[y_idx]), loss, atol=1e-12)

    # Gradiente analitico vs diferencas finitas
    one_hot = np.array([0.0, 1.0, 0.0])
    grad_analytic = probs - one_hot
    eps = 1e-6
    grad_num = np.zeros_like(z)
    for j in range(z.size):
        zp = z.copy()
        zm = z.copy()
        zp[j] += eps
        zm[j] -= eps
        grad_num[j] = (float(log_sum_exp(zp) - zp[y_idx]) - float(log_sum_exp(zm) - zm[y_idx])) / (2.0 * eps)
    assert np.allclose(grad_analytic, grad_num, atol=1e-6)


def verify_worked_example_2() -> None:
    """Valida Exemplo 4.2 (cap04-ex-trab-vies-variancia-ridge): encolhimento escalar."""
    mu = 2.0
    sigma2 = 4.0
    n = 4

    def risk_components(alpha: float) -> Tuple[float, float, float, float]:
        bias2 = ((1.0 - alpha) * mu) ** 2
        var = (alpha ** 2) * (sigma2 / n)
        noise = sigma2
        return bias2, var, noise, bias2 + var + noise

    b1, v1, n1, tot1 = risk_components(1.0)
    assert np.allclose([b1, v1, n1, tot1], [0.0, 1.0, 4.0, 5.0], atol=1e-12)

    alpha_star = (mu ** 2) / (mu ** 2 + sigma2 / n)
    assert np.isclose(alpha_star, 0.8, atol=1e-12)

    b_opt, v_opt, n_opt, tot_opt = risk_components(alpha_star)
    assert np.allclose([b_opt, v_opt, n_opt, tot_opt], [0.16, 0.64, 4.0, 4.80], atol=1e-12)
    assert tot_opt < tot1

    # Reducao no erro excedente (acima do ruido irredutivel)
    excess_mle = tot1 - sigma2
    excess_opt = tot_opt - sigma2
    assert np.isclose(excess_mle, 1.0, atol=1e-12)
    assert np.isclose(excess_opt, 0.8, atol=1e-12)
    assert np.isclose((excess_mle - excess_opt) / excess_mle, 0.20, atol=1e-12)

    # Confirmacao Monte Carlo da decomposicao em alpha = 0.8
    rng = np.random.default_rng(123)
    trials = 200000
    samples = rng.normal(loc=mu, scale=np.sqrt(sigma2), size=(trials, n))
    preds = alpha_star * np.mean(samples, axis=1)
    y_test = rng.normal(loc=mu, scale=np.sqrt(sigma2), size=trials)

    emp_mse = float(np.mean((y_test - preds) ** 2))
    emp_bias2 = float((np.mean(preds) - mu) ** 2)
    emp_var = float(np.var(preds))
    assert np.isclose(emp_bias2, 0.16, atol=1e-2)
    assert np.isclose(emp_var, 0.64, atol=2e-2)
    assert np.isclose(emp_mse, 4.80, atol=5e-2)


def verify_codewalk_bv_simulation() -> None:
    """Valida a simulacao Monte Carlo de vies-variancia em y = sin(2*pi*x) + eps."""
    rng = np.random.default_rng(42)
    sigma_eps = 0.2
    n_train = 15
    n_trials = 400
    x_tr = np.linspace(0.0, 1.0, n_train)
    x_eval = np.linspace(0.05, 0.95, 50)
    f_tr = np.sin(2.0 * np.pi * x_tr)
    f_true = np.sin(2.0 * np.pi * x_eval)

    results = {}
    for deg in (1, 3, 9):
        phi_tr = np.vander(x_tr, N=deg + 1, increasing=True)
        phi_ev = np.vander(x_eval, N=deg + 1, increasing=True)
        preds = np.empty((n_trials, x_eval.size), dtype=float)
        y_tests = np.empty((n_trials, x_eval.size), dtype=float)
        for t in range(n_trials):
            y_tr = f_tr + rng.normal(0.0, sigma_eps, size=n_train)
            w, _, _, _ = np.linalg.lstsq(phi_tr, y_tr, rcond=None)
            preds[t] = phi_ev @ w
            y_tests[t] = f_true + rng.normal(0.0, sigma_eps, size=x_eval.size)

        mean_pred = np.mean(preds, axis=0)
        bias2 = float(np.mean((mean_pred - f_true) ** 2))
        var = float(np.mean(np.var(preds, axis=0)))
        emp_mse = float(np.mean((y_tests - preds) ** 2))
        theory_sum = bias2 + var + sigma_eps ** 2
        results[deg] = (bias2, var, emp_mse, theory_sum)

        # Identidade vies^2 + var + sigma^2 ~= MSE empirico
        assert abs(emp_mse - theory_sum) / emp_mse < 0.03

    # Grau 1: alto vies, baixa variancia
    # Grau 3: vies baixo e variancia controlada (melhor dos tres)
    # Grau 9: vies ~0, mas variancia cresce e eleva o erro total
    assert results[1][0] > results[3][0] > results[9][0]
    assert results[9][1] > results[3][1] > results[1][1]
    assert results[3][2] < results[1][2]
    assert results[3][2] < results[9][2]


def verify_ex_01() -> None:
    """Valida Exercicio 1 (cap04-ex-01): MSE e entropia cruzada binaria."""
    # Regressao (3 amostras sinteticas)
    y_reg = np.array([1.0, 2.0, 4.0])
    y_hat = np.array([1.5, 1.5, 3.0])
    mse = float(np.mean((y_hat - y_reg) ** 2))
    assert np.isclose(mse, 0.5, atol=1e-12)

    # Classificacao binaria (3 amostras sinteticas)
    y_cls = np.array([1.0, 0.0, 1.0])
    p_hat = np.array([0.8, 0.2, 0.5])
    bce_each = -(y_cls * np.log(p_hat) + (1.0 - y_cls) * np.log(1.0 - p_hat))
    bce = float(np.mean(bce_each))

    expected_bce = float((-2.0 * np.log(0.8) - np.log(0.5)) / 3.0)
    assert np.isclose(bce, expected_bce, atol=1e-12)
    assert np.isclose(bce, 0.3798, atol=1e-4)


def verify_ex_02() -> None:
    """Valida Exercicio 2 (cap04-ex-02): gradiente da entropia cruzada com softmax."""
    z = np.array([1.0, 2.0, 0.0])
    y_idx = 0  # classe 1 em indexacao 1-based

    probs = softmax(z)
    one_hot = np.array([1.0, 0.0, 0.0])
    grad = probs - one_hot

    assert np.allclose(probs, np.array([0.2447, 0.6652, 0.0900]), atol=1e-4)
    assert np.allclose(grad, np.array([-0.7553, 0.6652, 0.0900]), atol=1e-4)
    assert np.isclose(np.sum(grad), 0.0, atol=1e-12)

    # Checagem por diferencas finitas
    eps = 1e-6
    grad_num = np.zeros_like(z)
    for k in range(z.size):
        zp = z.copy()
        zm = z.copy()
        zp[k] += eps
        zm[k] -= eps
        lp = float(log_sum_exp(zp) - zp[y_idx])
        lm = float(log_sum_exp(zm) - zm[y_idx])
        grad_num[k] = (lp - lm) / (2.0 * eps)
    assert np.allclose(grad, grad_num, atol=1e-6)


def verify_ex_03() -> None:
    """Valida Exercicio 3 (cap04-ex-03): estimador constante vs media local."""
    # f*(x) = 2x em x in {0, 1}, P(x=0)=P(x=1)=0.5, ruido sigma^2 = 1
    # n amostras em x=0 e n amostras em x=1 (total 2n amostras)
    sigma2 = 1.0

    def model_const_risk(n_per_x: int) -> Tuple[float, float, float]:
        # f_hat(x) = media global dos 2n pontos; E[f_hat] = 1
        # Bias^2 medio em x in {0, 1}: 0.5*(1 - 0)^2 + 0.5*(1 - 2)^2 = 1
        bias2 = 1.0
        var = sigma2 / (2.0 * n_per_x)
        return bias2, var, bias2 + var + sigma2

    def model_local_risk(n_per_x: int) -> Tuple[float, float, float]:
        # f_hat(x) = media local nos n pontos de x; E[f_hat(x)] = f*(x)
        bias2 = 0.0
        var = sigma2 / float(n_per_x)
        return bias2, var, bias2 + var + sigma2

    # Para n = 1 por ponto (2 amostras totais)
    c1 = model_const_risk(1)
    l1 = model_local_risk(1)
    assert np.allclose(c1, [1.0, 0.5, 2.5], atol=1e-12)
    assert np.allclose(l1, [0.0, 1.0, 2.0], atol=1e-12)
    assert l1[2] < c1[2]

    # E se sigma2 = 4 e n = 1 por ponto?
    # Constante: bias2 = 1, var = 4/2 = 2 -> excesso 3 (total 7)
    # Local: bias2 = 0, var = 4/1 = 4 -> excesso 4 (total 8) -> constante vence!
    sigma2_high = 4.0
    const_high = 1.0 + sigma2_high / 2.0 + sigma2_high
    local_high = 0.0 + sigma2_high / 1.0 + sigma2_high
    assert np.isclose(const_high, 7.0, atol=1e-12)
    assert np.isclose(local_high, 8.0, atol=1e-12)
    assert const_high < local_high

    # Limiar critico: 1 + sigma^2/(2n) = sigma^2/n <=> sigma^2/(2n) = 1 <=> n = sigma^2 / 2
    assert np.isclose(sigma2_high / 2.0, 2.0, atol=1e-12)


def verify_ex_04() -> None:
    """Valida Exercicio 4 (cap04-ex-04): invariancia da softmax e Hessiana PSD."""
    rng = np.random.default_rng(7)
    for _ in range(20):
        z = rng.normal(size=5)
        c = float(rng.normal(scale=10.0))
        assert np.allclose(softmax(z + c), softmax(z), atol=1e-12)
        assert np.isclose(log_sum_exp(z + c), log_sum_exp(z) + c, atol=1e-12)

        p = softmax(z)
        hess = np.diag(p) - np.outer(p, p)
        assert np.allclose(hess, hess.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(hess)
        assert np.all(eigvals >= -1e-12)
        # Vetor de uns pertence ao nucleo (autovalor 0)
        ones = np.ones_like(z)
        assert np.allclose(hess @ ones, np.zeros_like(z), atol=1e-12)

        # Identidade v^T H v = Var_p(v)
        v = rng.normal(size=5)
        quad = float(v @ hess @ v)
        mean_v = float(np.sum(p * v))
        var_v = float(np.sum(p * (v - mean_v) ** 2))
        assert np.isclose(quad, var_v, atol=1e-12)
        assert quad >= -1e-12


def verify_ex_05() -> None:
    """Valida Exercicio 5 (cap04-ex-05, interleaved com cap03): MAP L2 e vies-variancia."""
    w_star = 3.0
    sigma2 = 4.0
    n = 4

    def map_risk(lam: float) -> Tuple[float, float, float]:
        # w_hat_lam = (n / (n + lam)) * y_bar, onde y_bar ~ N(w_star, sigma2 / n)
        shrink = n / (n + lam)
        bias2 = ((1.0 - shrink) * w_star) ** 2
        var = (shrink ** 2) * (sigma2 / n)
        total = bias2 + var + sigma2
        return bias2, var, total

    b0, v0, t0 = map_risk(0.0)
    assert np.allclose([b0, v0, t0], [0.0, 1.0, 5.0], atol=1e-12)

    b1, v1, t1 = map_risk(1.0)
    # shrink = 4/5 = 0.8; bias2 = (0.2*3)^2 = 0.36; var = 0.64 * 1 = 0.64; total = 5.00!
    # Para lam = 0.5: shrink = 4/4.5 = 8/9; bias2 = (1/9 * 3)^2 = 1/9; var = 64/81; excesso = 73/81 ~= 0.9012 < 1.0!
    assert np.allclose([b1, v1, t1], [0.36, 0.64, 5.0], atol=1e-12)

    b_half, v_half, t_half = map_risk(0.5)
    assert np.isclose(b_half, 1.0 / 9.0, atol=1e-12)
    assert np.isclose(v_half, 64.0 / 81.0, atol=1e-12)
    assert np.isclose(t_half, 4.0 + 73.0 / 81.0, atol=1e-12)
    assert np.isclose(t_half, 4.9012, atol=1e-4)

    # Lambda otimo: d/dlam [ (lam/(n+lam))^2 w*^2 + (n/(n+lam))^2 sigma^2/n ] = 0
    # => lam* = sigma^2 / w*^2 = 4 / 9 ~= 0.4444
    lam_star = sigma2 / (w_star ** 2)
    assert np.isclose(lam_star, 4.0 / 9.0, atol=1e-12)
    b_opt, v_opt, t_opt = map_risk(lam_star)
    # excesso otimo = (sigma^2 * w*^2) / (n * w*^2 + sigma^2) = 36 / 40 = 0.9
    assert np.isclose(t_opt, 4.9, atol=1e-12)
    assert np.isclose(b_opt, 0.09, atol=1e-12)
    assert np.isclose(v_opt, 0.81, atol=1e-12)


def main() -> None:
    verify_checkpoint_1()
    verify_worked_example_1()
    verify_worked_example_2()
    verify_codewalk_bv_simulation()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("cap04_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
