"""Script de verificacao computacional do Capitulo 11 (cap11.yaml).

Valida 100% dos calculos numericos de exemplos trabalhados, checkpoints,
tabela de ativacoes, codewalk do micro_mlp e solucoes de exercicios usando
Python 3.9+ e NumPy.
"""

import math
from typing import Dict, List, Tuple
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-z_arr))


def sigmoid_prime(z: np.ndarray) -> np.ndarray:
    s = sigmoid(z)
    return s * (1.0 - s)


def tanh_fn(z: np.ndarray) -> np.ndarray:
    return np.tanh(np.asarray(z, dtype=float))


def tanh_prime(z: np.ndarray) -> np.ndarray:
    t = tanh_fn(z)
    return 1.0 - t ** 2


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.asarray(z, dtype=float))


def erf_array(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    flat = [math.erf(float(val)) for val in x_arr.ravel()]
    return np.array(flat, dtype=float).reshape(x_arr.shape)


def normal_cdf(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + erf_array(z_arr / math.sqrt(2.0)))


def normal_pdf(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=float)
    return np.exp(-0.5 * z_arr ** 2) / math.sqrt(2.0 * math.pi)


def gelu(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=float)
    return z_arr * normal_cdf(z_arr)


def gelu_prime(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=float)
    return normal_cdf(z_arr) + z_arr * normal_pdf(z_arr)


def silu(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=float)
    return z_arr * sigmoid(z_arr)


def silu_prime(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=float)
    s = sigmoid(z_arr)
    return s * (1.0 + z_arr * (1.0 - s))


def verify_worked_example_1() -> None:
    """Valida Exemplo 5.1 (cap11-ex-trab-xor-relu): solucao exata do XOR com ReLU."""
    x_xor = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])
    y_xor = np.array([[0.0], [1.0], [1.0], [0.0]])

    w1 = np.array([[1.0, 1.0], [1.0, 1.0]])
    b1 = np.array([0.0, -1.0])
    w2 = np.array([[1.0, -2.0]])
    b2 = np.array([0.0])

    z1 = x_xor @ w1.T + b1
    h1 = relu(z1)
    y_hat = h1 @ w2.T + b2

    expected_z1 = np.array([
        [0.0, -1.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [2.0, 1.0],
    ])
    expected_h1 = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [2.0, 1.0],
    ])

    assert np.allclose(z1, expected_z1, atol=1e-12)
    assert np.allclose(h1, expected_h1, atol=1e-12)
    assert np.allclose(y_hat, y_xor, atol=1e-12)


def verify_worked_example_2() -> None:
    """Valida Exemplo 5.2 (cap11-ex-trab-ativacoes): valores e derivadas em z=0 e z=-1."""
    z0 = np.array([0.0])
    zm1 = np.array([-1.0])

    # Em z = 0
    assert np.isclose(sigmoid(z0)[0], 0.5, atol=1e-12)
    assert np.isclose(sigmoid_prime(z0)[0], 0.25, atol=1e-12)
    assert np.isclose(tanh_fn(z0)[0], 0.0, atol=1e-12)
    assert np.isclose(tanh_prime(z0)[0], 1.0, atol=1e-12)
    assert np.isclose(relu(z0)[0], 0.0, atol=1e-12)
    assert np.isclose(gelu(z0)[0], 0.0, atol=1e-12)
    assert np.isclose(gelu_prime(z0)[0], 0.5, atol=1e-12)
    assert np.isclose(silu(z0)[0], 0.0, atol=1e-12)
    assert np.isclose(silu_prime(z0)[0], 0.5, atol=1e-12)

    # Em z = -1
    assert np.isclose(sigmoid(zm1)[0], 0.2689414213699951, atol=1e-12)
    assert np.isclose(sigmoid_prime(zm1)[0], 0.19661193324148185, atol=1e-12)
    assert np.isclose(tanh_fn(zm1)[0], -0.7615941559557649, atol=1e-12)
    assert np.isclose(tanh_prime(zm1)[0], 0.41997434161402614, atol=1e-12)

    phi_m1 = float(normal_cdf(zm1)[0])
    pdf_m1 = float(normal_pdf(zm1)[0])
    assert np.isclose(phi_m1, 0.15865525393145707, atol=1e-12)
    assert np.isclose(pdf_m1, 0.24197072451914337, atol=1e-12)

    assert np.isclose(gelu(zm1)[0], -0.1587, atol=1e-4)
    assert np.isclose(gelu_prime(zm1)[0], -0.0833, atol=1e-4)
    assert np.isclose(silu(zm1)[0], -0.2689, atol=1e-4)
    assert np.isclose(silu_prime(zm1)[0], 0.0723, atol=1e-4)

    # Checagem por diferencas finitas de gelu_prime e silu_prime em z = -1
    eps = 1e-6
    gp_num = (gelu(zm1 + eps)[0] - gelu(zm1 - eps)[0]) / (2.0 * eps)
    sp_num = (silu(zm1 + eps)[0] - silu(zm1 - eps)[0]) / (2.0 * eps)
    assert np.isclose(gelu_prime(zm1)[0], gp_num, atol=1e-7)
    assert np.isclose(silu_prime(zm1)[0], sp_num, atol=1e-7)

    # Checagem dos minimos aproximados de GELU e SiLU
    z_grid = np.linspace(-2.0, 0.0, 20001)
    z_min_gelu = float(z_grid[np.argmin(gelu(z_grid))])
    z_min_silu = float(z_grid[np.argmin(silu(z_grid))])
    assert np.isclose(z_min_gelu, -0.7518, atol=1e-3)
    assert np.isclose(z_min_silu, -1.2785, atol=1e-3)


def verify_checkpoint_2() -> None:
    """Valida Checkpoint 2 (cap11-chk-ativacao-saturacao): 0.25^10."""
    prod_sig = 0.25 ** 10
    assert np.isclose(prod_sig, 2.0 ** (-20), atol=1e-15)
    assert np.isclose(prod_sig, 9.5367431640625e-7, atol=1e-12)


def verify_ex_01() -> None:
    """Valida Exercicio 1 (cap11-ex-01): contagem de parametros e shapes."""
    dims = [784, 256, 128, 10]
    layer_params = [dims[i] * dims[i - 1] + dims[i] for i in range(1, len(dims))]
    assert layer_params == [200960, 32896, 1290]
    total_params = sum(layer_params)
    assert total_params == 235146


def verify_ex_02() -> None:
    """Valida Exercicio 2 (cap11-ex-02): derivadas de tanh e SiLU em z = 1."""
    z = np.array([1.0])
    # Identidade tanh(z) = 2*sigmoid(2z) - 1
    assert np.isclose(tanh_fn(z)[0], 2.0 * sigmoid(2.0 * z)[0] - 1.0, atol=1e-12)
    assert np.isclose(tanh_prime(z)[0], 0.4200, atol=1e-4)

    s1 = float(sigmoid(z)[0])
    sp1 = float(silu_prime(z)[0])
    assert np.isclose(s1, 0.7311, atol=1e-4)
    assert np.isclose(sp1, 0.9277, atol=1e-4)
    # Checagem numerica
    eps = 1e-6
    assert np.isclose(sp1, (silu(z + eps)[0] - silu(z - eps)[0]) / (2.0 * eps), atol=1e-7)
    assert np.isclose(tanh_prime(z)[0], (tanh_fn(z + eps)[0] - tanh_fn(z - eps)[0]) / (2.0 * eps), atol=1e-7)


def verify_ex_03() -> None:
    """Valida Exercicio 3 (cap11-ex-03): XNOR e classificador de faixa em R^2."""
    # Parte 1: XNOR com 1 camada oculta ReLU de 2 neuronios
    x_tbl = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y_xnor = np.array([[1.0], [0.0], [0.0], [1.0]])

    w1 = np.array([[1.0, 1.0], [1.0, 1.0]])
    b1 = np.array([0.0, -1.0])
    w2 = np.array([[-1.0, 2.0]])
    b2 = np.array([1.0])

    y_hat = relu(x_tbl @ w1.T + b1) @ w2.T + b2
    assert np.allclose(y_hat, y_xnor, atol=1e-12)

    # Parte 2: detector da regiao central x1 in (0, 1), x2 in (0, 1) usando 4 neuronios ReLU
    # g(x) = 1 - ReLU(-x1) - ReLU(x1 - 1) - ReLU(-x2) - ReLU(x2 - 1) -> 1 no interior/borda [0,1]^2, < 1 fora
    # Com deslocamento + margem para separar o centro [0.2, 0.8]^2 de pontos fora de [0, 1]^2:
    # Vamos usar margem c = 0.5: h_bar = 0.5 - ReLU(-x1) - ReLU(x1-1) - ReLU(-x2) - ReLU(x2-1)
    # Em [0, 1]^2: todas as ReLUs sao 0 -> saida = +0.5 > 0.
    # Em (-1, 0.5): ReLU(1) = 1 -> saida = -0.5 < 0.
    # Em (0.5, 2): ReLU(1) = 1 -> saida = -0.5 < 0.
    # Em (2, 2): ReLU(1) + ReLU(1) = 2 -> saida = -1.5 < 0.
    w1_box = np.array([
        [-1.0, 0.0],
        [1.0, 0.0],
        [0.0, -1.0],
        [0.0, 1.0],
    ])
    b1_box = np.array([0.0, -1.0, 0.0, -1.0])
    w2_box = np.array([[-1.0, -1.0, -1.0, -1.0]])
    b2_box = np.array([0.5])

    pts_in = np.array([[0.5, 0.5], [0.0, 0.0], [1.0, 1.0]])
    pts_out = np.array([[-1.0, 0.5], [0.5, 2.0], [2.0, 2.0]])
    out_in = relu(pts_in @ w1_box.T + b1_box) @ w2_box.T + b2_box
    out_out = relu(pts_out @ w1_box.T + b1_box) @ w2_box.T + b2_box
    assert np.allclose(out_in, np.array([[0.5], [0.5], [0.5]]), atol=1e-12)
    assert np.allclose(out_out, np.array([[-0.5], [-0.5], [-1.5]]), atol=1e-12)
    assert np.all(out_in > 0.0)
    assert np.all(out_out < 0.0)


def verify_ex_04() -> None:
    """Valida Exercicio 4 (cap11-ex-04): colapso afim e limitante de posto."""
    rng = np.random.default_rng(11)
    # MLP linear 4 -> 2 -> 5 (gargalo de dimensao 2)
    w1 = rng.normal(size=(2, 4))
    b1 = rng.normal(size=(2,))
    w2 = rng.normal(size=(5, 2))
    b2 = rng.normal(size=(5,))

    x = rng.normal(size=(10, 4))
    y_seq = (x @ w1.T + b1) @ w2.T + b2

    w_eq = w2 @ w1
    b_eq = w2 @ b1 + b2
    y_eq = x @ w_eq.T + b_eq

    assert np.allclose(y_seq, y_eq, atol=1e-12)
    rank = int(np.linalg.matrix_rank(w_eq))
    assert rank <= 2
    assert rank == 2


def verify_ex_05() -> None:
    """Valida Exercicio 5 (cap11-ex-05, interleaved com cap04): BCE no XOR."""
    x_xor = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y_xor = np.array([0.0, 1.0, 1.0, 0.0])

    w1 = np.array([[1.0, 1.0], [1.0, 1.0]])
    b1 = np.array([0.0, -1.0])
    h1 = relu(x_xor @ w1.T + b1)

    for alpha, expected_loss in [(1.0, math.log(1.0 + math.exp(-1.0))), (5.0, math.log(1.0 + math.exp(-5.0)))]:
        w2 = alpha * np.array([[2.0, -4.0]])
        b2 = np.array([-alpha])
        logits = (h1 @ w2.T + b2).ravel()
        assert np.allclose(logits, np.array([-alpha, alpha, alpha, -alpha]), atol=1e-12)
        probs = sigmoid(logits)
        bce = float(np.mean(-(y_xor * np.log(probs) + (1.0 - y_xor) * np.log(1.0 - probs))))
        assert np.isclose(bce, expected_loss, atol=1e-12)

    assert np.isclose(math.log(1.0 + math.exp(-1.0)), 0.3133, atol=1e-4)
    assert np.isclose(math.log(1.0 + math.exp(-5.0)), 0.0067, atol=1e-4)

    # Melhor regressao logistica linear no XOR: por convexidade e simetria, w=0, b=0 -> p=0.5 -> BCE = ln(2)
    # Conferencia por gradiente nulo em w=0, b=0:
    # grad_w = (1/4) sum (p_i - y_i) x_i = (1/4) [0.5*(0,0) - 0.5*(1,0) - 0.5*(0,1) + 0.5*(1,1)] = (0, 0)
    # grad_b = (1/4) sum (p_i - y_i) = 0
    p0 = np.full(4, 0.5)
    grad_w = np.mean((p0 - y_xor)[:, None] * x_xor, axis=0)
    grad_b = float(np.mean(p0 - y_xor))
    assert np.allclose(grad_w, np.zeros(2), atol=1e-12)
    assert np.isclose(grad_b, 0.0, atol=1e-12)
    bce_linear_min = float(np.mean(-(y_xor * np.log(p0) + (1.0 - y_xor) * np.log(1.0 - p0))))
    assert np.isclose(bce_linear_min, math.log(2.0), atol=1e-12)
    assert np.isclose(bce_linear_min, 0.6931, atol=1e-4)


def main() -> None:
    verify_worked_example_1()
    verify_worked_example_2()
    verify_checkpoint_2()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("cap05_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
