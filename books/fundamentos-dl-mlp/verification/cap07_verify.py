"""Verificacao computacional do Capitulo 07: Teorema da Aproximacao Universal.

Valida numericamente:
- Construcao de funcao chapeu (bump) com 3 ReLUs;
- Exemplo trabalhado 7.1 (f(x) = x^2 em [0, 1] com m = 4 neuronios ReLU, erro exato 1/64);
- Bloco codewalk executavel (taxa O(1/m^2) para x^2 e sin(2*pi*x));
- Checkpoint de largura minima para sin(2*pi*x) com eps = 1e-4;
- Exercicios 7.1 a 7.5 (bump, e^x, sqrt(x) uniforme vs. graduado, x^3 vs. P_2, ||x||_2^2 em [0, 1]^d).
"""

import math
import numpy as np


def build_relu_interpolant(f, m: int):
    """Constroi interpolante linear por partes em [0, 1] com m neuronios ReLU."""
    knots = np.linspace(0.0, 1.0, m + 1)
    h = 1.0 / m
    vals = np.array([f(float(xk)) for xk in knots])
    slopes = np.diff(vals) / h
    c0 = float(vals[0])
    v = np.empty(m, dtype=float)
    v[0] = slopes[0]
    v[1:] = np.diff(slopes)
    biases = -knots[:-1]

    def f_hat(x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        # (N, 1) + (1, m) -> (N, m)
        H = np.maximum(0.0, x_arr[:, None] + biases[None, :])
        return c0 + np.sum(H * v[None, :], axis=1)

    return f_hat, c0, v, knots[:-1]


def verify_bump_identity() -> None:
    """Verifica a identidade da funcao chapeu com 3 unidades ReLU."""
    x0, h = 0.5, 0.2
    xs = np.linspace(0.0, 1.0, 1001)
    bump = (
        np.maximum(0.0, xs - (x0 - h))
        - 2.0 * np.maximum(0.0, xs - x0)
        + np.maximum(0.0, xs - (x0 + h))
    ) / h
    expected = np.maximum(0.0, 1.0 - np.abs(xs - x0) / h)
    assert np.allclose(bump, expected, atol=1e-12)


def verify_worked_example_1() -> None:
    """Exemplo 7.1: f(x) = x^2 em [0, 1] com m = 4 neuronios ReLU."""
    f = lambda x: x ** 2
    f_hat, c0, v, knots = build_relu_interpolant(f, 4)

    assert abs(c0 - 0.0) < 1e-12
    assert np.allclose(knots, [0.0, 0.25, 0.5, 0.75])
    assert np.allclose(v, [0.25, 0.5, 0.5, 0.5])

    # Passo 3 (faded): x = 0.625
    y_hat = float(f_hat(np.array([0.625]))[0])
    y_true = 0.625 ** 2
    assert abs(y_hat - 0.40625) < 1e-12
    assert abs(y_true - 0.390625) < 1e-12
    err_mid = abs(y_true - y_hat)
    assert abs(err_mid - 1.0 / 64.0) < 1e-12

    # Erro uniforme global na grade fina
    grid = np.linspace(0.0, 1.0, 10001)
    err_sup = float(np.max(np.abs(grid ** 2 - f_hat(grid))))
    assert abs(err_sup - 1.0 / 64.0) < 1e-10


def verify_codewalk_rates() -> None:
    """Verifica numericamente a taxa O(1/m^2) do codewalk para x^2 e sin(2*pi*x)."""
    grid = np.linspace(0.0, 1.0, 20001)
    ms = [4, 8, 16, 32, 64]

    # f(x) = x^2
    errs_sq = []
    for m in ms:
        f_hat, _, _, _ = build_relu_interpolant(lambda x: x ** 2, m)
        err = float(np.max(np.abs(grid ** 2 - f_hat(grid))))
        errs_sq.append(err)
        assert abs(err - 1.0 / (4.0 * m * m)) < 1e-9

    # f(x) = sin(2*pi*x)
    errs_sin = []
    for m in ms:
        f_hat, _, _, _ = build_relu_interpolant(lambda x: math.sin(2.0 * math.pi * x), m)
        err = float(np.max(np.abs(np.sin(2.0 * math.pi * grid) - f_hat(grid))))
        errs_sin.append(err)
        bound = (4.0 * math.pi ** 2) / (8.0 * m * m)
        assert err <= bound + 1e-12

    # Razao ao dobrar m: exata 4.0 para x^2 e convergindo a 4.0 para sin(2*pi*x)
    for i in range(1, len(ms)):
        ratio_sq = errs_sq[i - 1] / errs_sq[i]
        ratio_sin = errs_sin[i - 1] / errs_sin[i]
        assert abs(ratio_sq - 4.0) < 1e-4
        if ms[i] >= 32:
            assert ratio_sin > 3.9
        else:
            assert ratio_sin > 2.9

    print(
        "[codewalk cap07] sin(2*pi*x) errs:",
        [(m, round(e, 6)) for m, e in zip(ms, errs_sin)],
    )


def verify_checkpoint_width_sine() -> None:
    """Checkpoint: menor inteiro m para erro <= 1e-4 em sin(2*pi*x) pela cota M2/(8m^2)."""
    M2 = 4.0 * math.pi ** 2
    m_min = math.ceil(math.sqrt(M2 / (8.0 * 1e-4)))
    assert m_min == 223
    assert M2 / (8.0 * 222 ** 2) > 1e-4
    assert M2 / (8.0 * 223 ** 2) <= 1e-4
    # Conta de 2^100 na secao de maldicao da dimensionalidade
    assert abs(2 ** 100 / 1.2676506e30 - 1.0) < 1e-6


def verify_ex_01() -> None:
    """Exercicio 7.1 (warmup): bump centrado em 0.5, semilargura 0.25, altura 3."""
    def bump(x: float) -> float:
        return (
            12.0 * max(0.0, x - 0.25)
            - 24.0 * max(0.0, x - 0.5)
            + 12.0 * max(0.0, x - 0.75)
        )

    expected = {0.1: 0.0, 0.4: 1.8, 0.5: 3.0, 0.7: 0.6, 0.9: 0.0}
    for x_val, y_exp in expected.items():
        assert abs(bump(x_val) - y_exp) < 1e-12


def verify_ex_02() -> None:
    """Exercicio 7.2 (fading): aproximacao ReLU de e^x em [0, 1] com m = 4."""
    f = math.exp
    f_hat, c0, v, _ = build_relu_interpolant(f, 4)

    knots = [0.0, 0.25, 0.5, 0.75, 1.0]
    vals = [math.exp(x) for x in knots]
    slopes = [(vals[i + 1] - vals[i]) / 0.25 for i in range(4)]

    assert abs(c0 - 1.0) < 1e-12
    assert abs(slopes[0] - 1.136102) < 1e-6
    assert abs(slopes[1] - 1.458783) < 1e-6
    assert abs(slopes[2] - 1.873115) < 1e-6
    assert abs(slopes[3] - 2.405127) < 1e-6

    assert abs(v[0] - 1.136102) < 1e-6
    assert abs(v[1] - 0.322682) < 1e-6
    assert abs(v[2] - 0.414332) < 1e-6
    assert abs(v[3] - 0.532012) < 1e-6

    # Erro em x = 0.875
    y_hat = float(f_hat(np.array([0.875]))[0])
    y_true = math.exp(0.875)
    err_0875 = abs(y_true - y_hat)
    bound = math.e / (8.0 * 16.0)
    assert err_0875 <= bound
    print(
        f"[ex 7.2] e^x (m=4): v={[round(float(x), 4) for x in v]}, "
        f"f_hat(0.875)={y_hat:.6f}, exp(0.875)={y_true:.6f}, "
        f"err={err_0875:.6f}, bound={bound:.6f}"
    )


def verify_ex_03() -> None:
    """Exercicio 7.3 (engineering): f(x) = sqrt(x), grade uniforme O(m^-1/2) vs graduada O(m^-1)."""
    grid = np.linspace(0.0, 1.0, 200001)
    y_true = np.sqrt(grid)

    for m in [4, 16, 64]:
        # 1. Grade uniforme: erro exato = 1 / (4 * sqrt(m)) em x = 1 / (4m)
        f_hat_unif, _, _, _ = build_relu_interpolant(math.sqrt, m)
        err_unif = float(np.max(np.abs(y_true - f_hat_unif(grid))))
        exact_unif = 1.0 / (4.0 * math.sqrt(m))
        assert abs(err_unif - exact_unif) < 1e-5

        # 2. Grade graduada x_k = (k/m)^2: erro exato em cada intervalo [(k-1)^2/m^2, k^2/m^2]
        knots_g = (np.arange(m + 1) / m) ** 2
        vals_g = np.sqrt(knots_g)  # k / m
        slopes_g = np.diff(vals_g) / np.diff(knots_g)
        v_g = np.empty(m)
        v_g[0] = slopes_g[0]
        v_g[1:] = np.diff(slopes_g)
        H_g = np.maximum(0.0, grid[:, None] - knots_g[:-1][None, :])
        y_hat_g = vals_g[0] + np.sum(H_g * v_g[None, :], axis=1)
        err_grad = float(np.max(np.abs(y_true - y_hat_g)))
        # Em [0, 1/m^2]: max(sqrt(x) - m*x) ocorre em x = 1/(4m^2), erro = 1/(4m)
        exact_grad = 1.0 / (4.0 * m)
        assert abs(err_grad - exact_grad) < 1e-5
        print(
            f"[ex 7.3] sqrt(x) m={m}: err_unif={err_unif:.6f} (1/(4*sqrt(m))={exact_unif:.6f}), "
            f"err_grad={err_grad:.6f} (1/(4m)={exact_grad:.6f})"
        )


def verify_ex_04() -> None:
    """Exercicio 7.4 (proof): min_{p in P_2} ||x^3 - p||_inf em [-1, 1] = 1/4."""
    xs = np.linspace(-1.0, 1.0, 20001)
    f_vals = xs ** 3

    # Melhor aproximador p*(x) = (3/4)x
    p_star = 0.75 * xs
    err_star = float(np.max(np.abs(f_vals - p_star)))
    assert abs(err_star - 0.25) < 1e-10

    # Testar varios polinomios aleatorios de grau <= 2 (incluindo MLPs com ativacao z^2)
    rng = np.random.default_rng(77)
    for _ in range(200):
        a, b, c = rng.normal(0.0, 2.0, size=3)
        err = float(np.max(np.abs(f_vals - (a * xs ** 2 + b * xs + c))))
        assert err >= 0.25 - 1e-10

    # Checar tambem a identidade nos 4 pontos {-1, -0.5, 0.5, 1}
    for _ in range(50):
        a, b, c = rng.normal(0.0, 5.0, size=3)
        p = lambda t: a * t * t + b * t + c
        e = lambda t: t ** 3 - p(t)
        comb = (e(1.0) - e(-1.0)) - 2.0 * (e(0.5) - e(-0.5))
        assert abs(comb - 1.5) < 1e-12


def verify_ex_05() -> None:
    """Exercicio 7.5 (interleaved): f(x) = ||x||_2^2 em [0, 1]^d escapando de O(eps^-d)."""
    d = 4
    eps = 0.04
    k = math.ceil(math.sqrt(d / (4.0 * eps)))
    assert k == 5
    m = d * k
    assert m == 20
    regions_grid = k ** d
    assert regions_grid == 625
    r_zas = sum(math.comb(m, j) for j in range(d + 1))
    assert r_zas == 6196

    # Verificar erro uniforme real em [0, 1]^4 por amostragem densa (incluindo pontos medios)
    f_hat_1d, c0, v, knots = build_relu_interpolant(lambda t: t ** 2, k)
    rng = np.random.default_rng(99)
    X = rng.uniform(0.0, 1.0, size=(10000, d))
    # Adicionar o ponto medio de todos os eixos onde o erro e maximo: (0.1, 0.1, 0.1, 0.1)
    mid = np.full((1, d), 1.0 / (2.0 * k))
    X = np.vstack([X, mid])
    y_true = np.sum(X ** 2, axis=1)
    y_hat = np.zeros(X.shape[0])
    for i in range(d):
        y_hat += f_hat_1d(X[:, i])
    max_err = float(np.max(np.abs(y_true - y_hat)))
    assert abs(max_err - 0.04) < 1e-12


if __name__ == "__main__":
    verify_bump_identity()
    verify_worked_example_1()
    verify_codewalk_rates()
    verify_checkpoint_width_sine()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("cap07_verify.py: TODAS AS ASSERCOES PASSARAM COM SUCESSO.")
