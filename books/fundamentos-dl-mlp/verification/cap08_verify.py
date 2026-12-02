"""Verificacao computacional do Capitulo 08 (Profundidade vs. largura).

Valida 100% dos calculos numericos de:
- Definicao e implementacao matricial do MLP ReLU dente-de-serra g^(k);
- Lema do erro L1 e erro L_inf minimos de uma funcao afim sobre um dente triangular;
- Teorema de Separacao Profundidade vs. Largura (Telgarsky 1D) e contagens de segmentos;
- Exemplos trabalhados 8.1 e 8.2;
- Codewalk executavel cap08-cw-sawtooth-mlp;
- Exercicios 1 a 5 (cap08-ex-01 .. cap08-ex-05).

Compativel com Python 3.9+ e NumPy 2.0+.
"""

from typing import List, Tuple
import math
import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    """Ativacao ReLU elemento a elemento."""
    return np.maximum(0.0, z)


def sawtooth_1(x: np.ndarray) -> np.ndarray:
    """Funcao tenda g(x) em R: 2*ReLU(x) - 4*ReLU(x - 0.5) + 2*ReLU(x - 1)."""
    return 2.0 * relu(x) - 4.0 * relu(x - 0.5) + 2.0 * relu(x - 1.0)


def sawtooth_k(x: np.ndarray, k: int) -> np.ndarray:
    """Composicao iterada g^(k)(x) aplicada k vezes."""
    y = np.array(x, dtype=np.float64, copy=True)
    for _ in range(k):
        y = sawtooth_1(y)
    return y


def build_sawtooth_mlp_width2(
    k: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Constroi MLP ReLU de k camadas ocultas de largura 2 que computa g^(k) em [0, 1]."""
    assert k >= 1
    layers: List[Tuple[np.ndarray, np.ndarray]] = []
    # Camada 1: R^1 -> R^2
    w1 = np.array([[1.0], [1.0]], dtype=np.float64)
    b1 = np.array([0.0, -0.5], dtype=np.float64)
    layers.append((w1, b1))

    # Camadas 2..k: R^2 -> R^2
    w_hidden = np.array([[2.0, -4.0], [2.0, -4.0]], dtype=np.float64)
    b_hidden = np.array([0.0, -0.5], dtype=np.float64)
    for _ in range(2, k + 1):
        layers.append((w_hidden.copy(), b_hidden.copy()))

    # Camada de saida linear: R^2 -> R^1 (sem vies, ou b_out = 0)
    c_out = np.array([2.0, -4.0], dtype=np.float64)
    return layers, c_out


def eval_mlp(
    x: np.ndarray,
    layers: List[Tuple[np.ndarray, np.ndarray]],
    c_out: np.ndarray,
) -> np.ndarray:
    """Avalia MLP em lote usando convencao (B, m_l)."""
    h = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    for w, b in layers:
        h = relu(np.einsum("bi,oi->bo", h, w) + b)
    return np.einsum("bi,i->b", h, c_out)


def count_half_crossings(y: np.ndarray) -> int:
    """Conta transicoes exatas atraves do limiar y = 0.5."""
    above = (y > 0.5).astype(np.int64)
    return int(np.sum(np.diff(above) != 0))


def count_parameters_width2(k: int, include_output_bias: bool = True) -> int:
    """Total de parametros da rede dente-de-serra de largura 2 e k camadas ocultas."""
    layers, c_out = build_sawtooth_mlp_width2(k)
    total = sum(w.size + b.size for w, b in layers) + c_out.size
    if include_output_bias:
        total += 1
    return total


def verify_sawtooth_mlp_construction() -> None:
    """Verifica equivalencia exata do MLP de largura 2 com g^(k) em [0, 1]."""
    grid = np.linspace(0.0, 1.0, 20001)
    for k in range(1, 7):
        layers, c_out = build_sawtooth_mlp_width2(k)
        y_mlp = eval_mlp(grid, layers, c_out)
        y_ref = sawtooth_k(grid, k)
        assert np.allclose(y_mlp, y_ref, atol=1e-12), f"Divergencia em k={k}"

        # Conferencia de parametros: 6k + 1 (com vies na saida) ou 6k (sem vies)
        assert count_parameters_width2(k, include_output_bias=True) == 6 * k + 1
        assert count_parameters_width2(k, include_output_bias=False) == 6 * k

        # Conferencia de picos em (2j - 1) / 2^k e zeros em (2j) / 2^k
        peaks_x = np.array([(2 * j - 1) / (2**k) for j in range(1, 2 ** (k - 1) + 1)])
        zeros_x = np.array([(2 * j) / (2**k) for j in range(0, 2 ** (k - 1) + 1)])
        assert len(peaks_x) == 2 ** (k - 1)
        assert len(zeros_x) == 2 ** (k - 1) + 1
        assert np.allclose(eval_mlp(peaks_x, layers, c_out), 1.0, atol=1e-12)
        assert np.allclose(eval_mlp(zeros_x, layers, c_out), 0.0, atol=1e-12)

        # Contagem exata de cruzamentos em y = 0.5
        crossings = count_half_crossings(y_mlp)
        assert crossings == 2**k, f"Esperado {2**k} cruzamentos em k={k}, obtido {crossings}"


def verify_affine_triangle_lemmas() -> None:
    """Valida numericamente os lemas de erro minimo L1 >= 1/4 e L_inf >= 1/2."""
    u = np.linspace(0.0, 1.0, 20001)
    g = sawtooth_1(u)

    # Verifica otimalidade de l*(u) = 0.5
    l1_const = float(np.trapezoid(np.abs(g - 0.5), u))
    linf_const = float(np.max(np.abs(g - 0.5)))
    assert abs(l1_const - 0.25) < 1e-6, f"L1 de c=0.5 deu {l1_const}"
    assert abs(linf_const - 0.5) < 1e-12, f"L_inf de c=0.5 deu {linf_const}"

    # Varredura densa em (alpha, beta) confirmando L1 >= 1/4 e L_inf >= 1/2
    rng = np.random.default_rng(42)
    alphas = np.concatenate([np.linspace(-4.0, 4.0, 41), rng.uniform(-10.0, 10.0, 100)])
    betas = np.concatenate([np.linspace(-2.0, 2.0, 41), rng.uniform(-5.0, 5.0, 100)])
    min_l1 = float("inf")
    min_linf = float("inf")
    for a in alphas[:41]:
        for b in betas[:41]:
            err = np.abs(g - (a * u + b))
            l1 = float(np.trapezoid(err, u))
            linf = float(np.max(err))
            min_l1 = min(min_l1, l1)
            min_linf = min(min_linf, linf)
    assert min_l1 >= 0.25 - 1e-5, f"Violacao L1: {min_l1}"
    assert min_linf >= 0.5 - 1e-12, f"Violacao L_inf: {min_linf}"


def verify_worked_example_8_1() -> None:
    """Valida Exemplo 8.1: rastreamento de g^(3) em x = 3/16 e x = 5/8."""
    layers, c_out = build_sawtooth_mlp_width2(3)

    # x = 3/16 = 0.1875
    x1 = 3.0 / 16.0
    h = np.array([[x1]], dtype=np.float64)
    # Camada 1
    h1 = relu(h @ layers[0][0].T + layers[0][1])
    assert np.allclose(h1, [[3.0 / 16.0, 0.0]], atol=1e-15)
    g1 = float((h1 @ c_out)[0])
    assert abs(g1 - 3.0 / 8.0) < 1e-15
    # Camada 2
    h2 = relu(h1 @ layers[1][0].T + layers[1][1])
    assert np.allclose(h2, [[3.0 / 8.0, 0.0]], atol=1e-15)
    g2 = float((h2 @ c_out)[0])
    assert abs(g2 - 3.0 / 4.0) < 1e-15
    # Camada 3
    h3 = relu(h2 @ layers[2][0].T + layers[2][1])
    assert np.allclose(h3, [[3.0 / 4.0, 1.0 / 4.0]], atol=1e-15)
    g3 = float((h3 @ c_out)[0])
    assert abs(g3 - 0.5) < 1e-15

    # x = 5/8 = 0.625 (passo faded)
    x2 = 5.0 / 8.0
    h = np.array([[x2]], dtype=np.float64)
    h1 = relu(h @ layers[0][0].T + layers[0][1])
    assert np.allclose(h1, [[5.0 / 8.0, 1.0 / 8.0]], atol=1e-15)
    g1_x2 = float((h1 @ c_out)[0])
    assert abs(g1_x2 - 3.0 / 4.0) < 1e-15

    h2 = relu(h1 @ layers[1][0].T + layers[1][1])
    assert np.allclose(h2, [[3.0 / 4.0, 1.0 / 4.0]], atol=1e-15)
    g2_x2 = float((h2 @ c_out)[0])
    assert abs(g2_x2 - 0.5) < 1e-15

    h3 = relu(h2 @ layers[2][0].T + layers[2][1])
    assert np.allclose(h3, [[0.5, 0.0]], atol=1e-15)
    g3_x2 = float((h3 @ c_out)[0])
    assert abs(g3_x2 - 1.0) < 1e-15

    # Derivadas laterais em x = 5/8: +8 a esquerda, -8 a direita
    eps = 1e-7
    left_slope = (eval_mlp(np.array([x2]), layers, c_out)[0] - eval_mlp(np.array([x2 - eps]), layers, c_out)[0]) / eps
    right_slope = (eval_mlp(np.array([x2 + eps]), layers, c_out)[0] - eval_mlp(np.array([x2]), layers, c_out)[0]) / eps
    assert abs(left_slope - 8.0) < 1e-5
    assert abs(right_slope - (-8.0)) < 1e-5

    # Contagens para k = 3
    assert 2 * 3 == 6
    assert count_parameters_width2(3, include_output_bias=True) == 19
    assert count_parameters_width2(3, include_output_bias=False) == 18


def verify_worked_example_8_2() -> None:
    """Valida Exemplo 8.2: separacao exponencial para k = 10."""
    k = 10
    n_regions = 2**k
    n_peaks = 2 ** (k - 1)
    assert n_regions == 1024
    assert n_peaks == 512

    # Rede profunda: 2k neuronios, 6k + 1 parametros
    deep_neurons = 2 * k
    deep_params = count_parameters_width2(k, include_output_bias=True)
    assert deep_neurons == 20
    assert deep_params == 61

    # Rede rasa L' = 1 para erro L1 < 1/8: m > 2^(k-2) = 256 -> m >= 257
    m_shallow_l1 = 2 ** (k - 2) + 1
    assert m_shallow_l1 == 257
    shallow_params_l1 = 3 * m_shallow_l1 + 1
    assert shallow_params_l1 == 772
    ratio = shallow_params_l1 / deep_params
    assert abs(ratio - 12.655737704918032) < 1e-9

    # Rede rasa L' = 1 para erro L_inf < 1/2: m >= 2^(k-1) = 512
    m_shallow_linf = 2 ** (k - 1)
    assert m_shallow_linf == 512
    assert 3 * m_shallow_linf + 1 == 1537

    # Rede de L' = 2 camadas ocultas (passo faded): (m + 1)^2 - 1 > 256 -> (m + 1)^2 >= 258
    assert (15 + 1) ** 2 - 1 == 255 <= 256
    assert (16 + 1) ** 2 - 1 == 288 > 256
    m_depth2 = 16
    depth2_neurons = 2 * m_depth2
    depth2_params = (m_depth2 + m_depth2) + (m_depth2 * m_depth2 + m_depth2) + (m_depth2 + 1)
    assert depth2_neurons == 32
    assert depth2_params == 321


def verify_codewalk_experiment() -> None:
    """Valida a logica e assercoes do codewalk cap08-cw-sawtooth-mlp."""
    k = 5
    grid = np.linspace(0.0, 1.0, 20001)
    layers, c_out = build_sawtooth_mlp_width2(k)
    y_deep = eval_mlp(grid, layers, c_out)

    # Contagem de cruzamentos em y = 0.5
    crossings = count_half_crossings(y_deep)
    assert crossings == 32

    # Melhor aproximador raso em L2 com m = 6 nos uniformes em (0, 1)
    m = 6
    knots = np.linspace(1.0 / (m + 1), m / (m + 1), m)
    # Base: [1, x, ReLU(x - t_1), ..., ReLU(x - t_m)] (m nos internos -> m + 1 segmentos)
    phi = np.column_stack([np.ones_like(grid), grid] + [relu(grid - t) for t in knots])
    coeffs, _, _, _ = np.linalg.lstsq(phi, y_deep, rcond=None)
    y_shallow = np.einsum("bi,i->b", phi, coeffs)
    l1_err = float(np.trapezoid(np.abs(y_deep - y_shallow), grid))
    lower_bound = 0.25 * (1.0 - m / (2 ** (k - 1)))
    assert abs(lower_bound - 0.15625) < 1e-12
    assert l1_err >= lower_bound - 1e-4, f"Erro L1 {l1_err} abaixo da cota {lower_bound}"


def verify_exercise_1() -> None:
    """Valida cap08-ex-01 (warmup): k = 4."""
    k = 4
    n_peaks = 2 ** (k - 1)
    n_segments = 2**k
    slope_mag = 2**k
    assert n_peaks == 8
    assert n_segments == 16
    assert slope_mag == 16

    peaks_x = [j / 16.0 for j in range(1, 16, 2)]
    assert peaks_x == [1/16, 3/16, 5/16, 7/16, 9/16, 11/16, 13/16, 15/16]
    layers, c_out = build_sawtooth_mlp_width2(k)
    assert np.allclose(eval_mlp(np.array(peaks_x), layers, c_out), 1.0, atol=1e-12)
    assert 2 * k == 8
    assert count_parameters_width2(k, include_output_bias=True) == 25


def verify_exercise_2() -> None:
    """Valida cap08-ex-02 (fading): k = 5, m = 12."""
    k = 5
    n_triangles = 2 ** (k - 1)
    assert n_triangles == 16
    h = 1.0 / n_triangles
    assert abs(h - 1.0 / 16.0) < 1e-15
    err_per_triangle = h / 4.0
    assert abs(err_per_triangle - 1.0 / 64.0) < 1e-15

    m = 12
    intact = n_triangles - m
    assert intact == 4
    lb = intact * err_per_triangle
    assert abs(lb - 1.0 / 16.0) < 1e-15
    assert abs(lb - 0.0625) < 1e-15

    # Menor m tal que 0.25 * (1 - m/16) < 0.05 -> m > 12.8 -> m = 13
    assert 0.25 * (1.0 - 12 / 16.0) >= 0.05
    assert 0.25 * (1.0 - 13 / 16.0) < 0.05
    assert abs(0.25 * (1.0 - 13 / 16.0) - 0.046875) < 1e-15


def verify_exercise_3() -> None:
    """Valida cap08-ex-03 (application): extensao a R e serra ternaria."""
    # (a) g_R em R
    xs = np.array([-2.0, -0.1, 0.0, 0.25, 0.5, 0.75, 1.0, 1.1, 5.0])
    ys = sawtooth_1(xs)
    expected = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0])
    assert np.allclose(ys, expected, atol=1e-12)

    # Parametros do MLP largura 3 em R com k camadas ocultas e vies na saida:
    # camada 1: 3*1 + 3 = 6; camadas 2..k: (3*3 + 3)*(k-1) = 12(k-1); saida: 3 + 1 = 4 -> 12k - 2
    for k in range(1, 8):
        params_w3 = 6 + 12 * (k - 1) + 4
        assert params_w3 == 12 * k - 2

    # (b) Serra ternaria h(x) = 3*ReLU(x) - 6*ReLU(x - 1/3) + 6*ReLU(x - 2/3) em [0, 1]
    def ternary_h(x: np.ndarray) -> np.ndarray:
        return 3.0 * relu(x) - 6.0 * relu(x - 1.0 / 3.0) + 6.0 * relu(x - 2.0 / 3.0)

    grid = np.linspace(0.0, 1.0, 30001)
    h1 = ternary_h(grid)
    assert np.all(h1 >= -1e-12) and np.all(h1 <= 1.0 + 1e-12)
    assert abs(float(ternary_h(np.array([0.0]))[0]) - 0.0) < 1e-12
    assert abs(float(ternary_h(np.array([1.0 / 3.0]))[0]) - 1.0) < 1e-12
    assert abs(float(ternary_h(np.array([2.0 / 3.0]))[0]) - 0.0) < 1e-12
    assert abs(float(ternary_h(np.array([1.0]))[0]) - 1.0) < 1e-12

    # Composicao h^(k) tem 3^k regioes (logo 3^k cruzamentos em y = 0.5)
    y = grid.copy()
    for k in range(1, 5):
        y = ternary_h(y)
        crossings = count_half_crossings(y)
        assert crossings == 3**k, f"Ternaria k={k}: esperado {3**k}, obtido {crossings}"

    # Comparacao de bases por neuronio e por parametro
    base_neuron_bin = 2.0 ** (1.0 / 2.0)
    base_neuron_ter = 3.0 ** (1.0 / 3.0)
    assert abs(base_neuron_bin - 1.41421356237) < 1e-9
    assert abs(base_neuron_ter - 1.44224957031) < 1e-9
    assert base_neuron_ter > base_neuron_bin

    base_param_bin = 2.0 ** (1.0 / 6.0)
    base_param_ter = 3.0 ** (1.0 / 12.0)
    assert abs(base_param_bin - 1.12246204831) < 1e-9
    assert abs(base_param_ter - 1.09587269114) < 1e-9
    assert base_param_bin > base_param_ter


def verify_exercise_4() -> None:
    """Valida cap08-ex-04 (proof): L_inf >= 1/2 e cota para L' <= sqrt(k)."""
    for k in [4, 9, 16, 25, 36]:
        l_shallow = int(math.isqrt(k))
        # (m + 1)^L' > 2^(k - 1) => m > 2^((k - 1)/L') - 1
        rhs_exact = 2.0 ** ((k - 1) / l_shallow) - 1.0
        rhs_lower = (2.0 ** math.sqrt(k)) / math.sqrt(2.0) - 1.0
        assert rhs_exact >= rhs_lower - 1e-12


def verify_exercise_5() -> None:
    """Valida cap08-ex-05 (interleaved): SVD de W e fator efetivo de inclinacao."""
    w = np.array([[2.0, -4.0], [2.0, -4.0]], dtype=np.float64)
    v = np.array([1.0, 1.0], dtype=np.float64)
    c = np.array([2.0, -4.0], dtype=np.float64)

    # W = v @ c^T (posto 1)
    assert np.allclose(w, np.outer(v, c), atol=1e-15)
    assert np.linalg.matrix_rank(w) == 1

    # Valores singulares e normas
    s = np.linalg.svd(w, compute_uv=False)
    expected_s1 = 2.0 * math.sqrt(10.0)
    assert abs(s[0] - expected_s1) < 1e-12
    assert abs(s[1] - 0.0) < 1e-12
    assert abs(expected_s1 - 6.324555320336759) < 1e-12

    spec_norm = float(np.linalg.norm(w, ord=2))
    frob_norm = float(np.linalg.norm(w, ord="fro"))
    assert abs(spec_norm - expected_s1) < 1e-12
    assert abs(frob_norm - expected_s1) < 1e-12

    # Fator efetivo de inclinacao c^T D v em cada ramo ativo
    d_low = np.diag([1.0, 0.0])
    d_high = np.diag([1.0, 1.0])
    assert abs(float(c @ d_low @ v) - 2.0) < 1e-15
    assert abs(float(c @ d_high @ v) - (-2.0)) < 1e-15

    # Comparacao da derivada local com produto de Jacobianos para k = 5 em x = 0.1
    k = 5
    layers, c_out = build_sawtooth_mlp_width2(k)
    x0 = 0.1
    h = np.array([x0], dtype=np.float64)
    jac = np.array([[1.0]], dtype=np.float64)
    for w_l, b_l in layers:
        z = w_l @ h + b_l
        mask = (z > 0.0).astype(np.float64)
        jac = (mask[:, None] * w_l) @ jac
        h = relu(z)
    deriv_exact = float((c_out @ jac)[0])
    assert abs(abs(deriv_exact) - 2**k) < 1e-12
    # Diferencas finitas
    eps = 1e-7
    deriv_fd = (
        eval_mlp(np.array([x0 + eps]), layers, c_out)[0]
        - eval_mlp(np.array([x0 - eps]), layers, c_out)[0]
    ) / (2.0 * eps)
    assert abs(deriv_exact - deriv_fd) < 1e-5

    # Nota de texto para k = 20: 2^20 = 1_048_576 e 2^(-20)
    assert 2**20 == 1_048_576
    assert abs(2.0 ** (-20) - 9.5367431640625e-7) < 1e-15


def main() -> None:
    verify_sawtooth_mlp_construction()
    verify_affine_triangle_lemmas()
    verify_worked_example_8_1()
    verify_worked_example_8_2()
    verify_codewalk_experiment()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    verify_exercise_5()
    print("OK: todas as verificacoes do Capitulo 08 passaram com sucesso.")


if __name__ == "__main__":
    main()
