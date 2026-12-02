"""Script de verificação computacional do Capítulo 17 (cap17.yaml).

Valida 100% dos cálculos numéricos dos exemplos trabalhados, da proposição
SwiGLU, das matrizes de Toeplitz/circulantes, da inicialização SIREN, do
codewalk executável e dos exercícios 1 a 5.

Requisitos: Python 3.9+ e NumPy puro (sem union types `X | Y`).
"""

import math
import numpy as np


def silu(x: np.ndarray) -> np.ndarray:
    """Ativação SiLU / Swish: x * sigmoid(x)."""
    return x / (1.0 + np.exp(-x))


def rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm aplicada sobre o último eixo."""
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return (x / rms) * gamma


def layer_norm(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """LayerNorm aplicada sobre o último eixo."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    """Aproximação clássica da GELU via tanh em NumPy puro."""
    return 0.5 * x * (
        1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3)))
    )


def shift_matrix(n: int) -> np.ndarray:
    """Operador de deslocamento cíclico S: (S x)_i = x_{(i - 1) mod n}."""
    S = np.zeros((n, n), dtype=float)
    for i in range(n):
        S[i, (i - 1) % n] = 1.0
    return S


def circulant_from_kernel3(k_minus1: float, k_0: float, k_1: float, n: int) -> np.ndarray:
    """Matriz circulante C (n x n) associada ao filtro [k_{-1}, k_0, k_1]."""
    C = np.zeros((n, n), dtype=float)
    for i in range(n):
        C[i, (i - 1) % n] += k_minus1
        C[i, i] += k_0
        C[i, (i + 1) % n] += k_1
    return C


def toeplitz_from_kernel3(k_minus1: float, k_0: float, k_1: float, n: int) -> np.ndarray:
    """Matriz de Toeplitz T (n x n) com zero-padding para filtro [k_{-1}, k_0, k_1]."""
    T = np.zeros((n, n), dtype=float)
    for i in range(n):
        if i - 1 >= 0:
            T[i, i - 1] = k_minus1
        T[i, i] = k_0
        if i + 1 < n:
            T[i, i + 1] = k_1
    return T


def verify_intro_and_proposition() -> None:
    """Verifica contagens do gancho inicial (d = 4096) e Proposição 17.1."""
    d = 4096
    p_attn = 4 * d * d
    p_ffn = 2 * d * (4 * d)
    frac_ffn = p_ffn / (p_attn + p_ffn)
    assert p_attn == 67_108_864
    assert p_ffn == 134_217_728
    assert math.isclose(frac_ffn, 2.0 / 3.0, rel_tol=1e-12)

    # Verifica equivalência geral 3 * d * d_ff = 8 * d^2 para múltiplos de 3
    for d_val in (384, 768, 1536, 3072):
        d_ff_std = 4 * d_val
        d_ff_swiglu = (8 * d_val) // 3
        assert 8 * d_val % 3 == 0
        assert 2 * d_val * d_ff_std == 3 * d_val * d_ff_swiglu == 8 * d_val * d_val


def ex_17_1() -> None:
    """Exemplo trabalhado 17.1: orçamento (d = 768) e forward mínimo de SwiGLU."""
    d = 768
    d_ff_std = 4 * d
    d_ff_swiglu = (8 * d) // 3
    assert d_ff_std == 3072
    assert d_ff_swiglu == 2048

    p_attn = 4 * d * d
    p_ffn = 2 * d * d_ff_std
    p_swiglu = 3 * d * d_ff_swiglu
    assert p_attn == 2_359_296
    assert p_ffn == 4_718_592
    assert p_swiglu == 4_718_592
    assert math.isclose(p_ffn / (p_attn + p_ffn), 2.0 / 3.0, rel_tol=1e-12)

    # Avaliação numérica da SwiGLU mínima (d = 2, d_ff = 2)
    x = np.array([1.0, -1.0])
    W_gate = np.array([[1.0, -1.0], [0.0, 1.0]])
    W_up = np.array([[2.0, 1.0], [-1.0, 1.0]])
    W_down = np.array([[1.0, 0.0], [0.0, -1.0]])

    a = W_gate @ x
    b = W_up @ x
    assert np.allclose(a, np.array([2.0, -1.0]))
    assert np.allclose(b, np.array([1.0, -2.0]))

    g = silu(a)
    u = g * b
    y = W_down @ u

    # Conferência explícita dos valores escalares
    silu_2 = 2.0 / (1.0 + math.exp(-2.0))
    silu_m1 = -1.0 / (1.0 + math.exp(1.0))
    assert math.isclose(g[0], silu_2, rel_tol=1e-12)
    assert math.isclose(g[1], silu_m1, rel_tol=1e-12)
    assert math.isclose(g[0], 1.7615941559557649, rel_tol=1e-12)
    assert math.isclose(g[1], -0.2689414213699951, rel_tol=1e-12)

    assert math.isclose(u[0], 1.7615941559557649, rel_tol=1e-12)
    assert math.isclose(u[1], 0.5378828427399902, rel_tol=1e-12)
    assert np.allclose(y, np.array([1.7615941559557649, -0.5378828427399902]))

    # Verificação da forma bilinear u_k(x) = sigma(a_k) * x^T (w_gate_k w_up_k^T) x
    for k in range(2):
        sig_ak = 1.0 / (1.0 + math.exp(-a[k]))
        M_k = np.outer(W_gate[k], W_up[k])
        u_k_bilinear = sig_ak * float(x @ M_k @ x)
        assert math.isclose(u_k_bilinear, u[k], rel_tol=1e-12)


def ex_17_2() -> None:
    """Exemplo trabalhado 17.2: Toeplitz vs. circulante e equivariância 1D."""
    x = np.array([2.0, 0.0, -1.0, 3.0])
    T = toeplitz_from_kernel3(1.0, -2.0, 1.0, 4)
    C = circulant_from_kernel3(1.0, -2.0, 1.0, 4)
    S = shift_matrix(4)

    # Número de zeros estruturais na matriz de Toeplitz 4x4
    assert int(np.sum(T == 0.0)) == 6

    y_T = T @ x
    y_C = C @ x
    assert np.allclose(y_T, np.array([-4.0, 1.0, 5.0, -7.0]))
    assert np.allclose(y_C, np.array([-1.0, 1.0, 5.0, -5.0]))

    # Deslocamento cíclico Sx = [3, 2, 0, -1]
    Sx = S @ x
    assert np.allclose(Sx, np.array([3.0, 2.0, 0.0, -1.0]))

    # Equivariância exata para C
    CSx = C @ Sx
    SCx = S @ y_C
    assert np.allclose(CSx, np.array([-5.0, -1.0, 1.0, 5.0]))
    assert np.allclose(CSx, SCx)
    assert np.allclose(C @ S, S @ C)

    # Quebra nas bordas para T (zero-padding)
    TSx = T @ Sx
    STx = S @ y_T
    assert np.allclose(TSx, np.array([-4.0, -1.0, 1.0, 2.0]))
    assert np.allclose(STx, np.array([-7.0, -4.0, 1.0, 5.0]))
    assert not np.allclose(TSx, STx)


def verify_siren_and_checkpoint() -> None:
    """Verifica inicialização SIREN, ponto fixo de variância e checkpoint 17.1."""
    # Checkpoint 1: sem dividir por omega_0 = 30
    omega_0 = 30.0
    m = 256
    var_wrong = (omega_0 ** 2) * m * ((math.sqrt(6.0 / m) ** 2) / 3.0) * 0.5
    assert math.isclose(var_wrong, 900.0, rel_tol=1e-12)
    assert math.isclose(math.sqrt(var_wrong), 30.0, rel_tol=1e-12)

    # Ponto fixo exato para Z ~ N(0, sigma^2): E[sin^2(Z)] = (1 - exp(-2*sigma^2)) / 2
    # Como Var(w0 * z_l) = 2 * E[sin^2(w0 * z_{l-1})] sob init U(-sqrt(6/m)/w0, sqrt(6/m)/w0),
    # o ponto fixo satisfaz sigma^2 = 1 - exp(-2 * sigma^2).
    e_sin2_at_1 = 0.5 * (1.0 - math.exp(-2.0))
    assert math.isclose(e_sin2_at_1, 0.43233235838169365, rel_tol=1e-12)

    # Iteração de ponto fixo para sigma_*^2 = 1 - exp(-2 * sigma_*^2)
    g1 = 1.0 - math.exp(-2.0 * 1.0)
    g2 = 1.0 - math.exp(-2.0 * g1)
    assert math.isclose(g1, 0.8646647167633873, rel_tol=1e-12)
    assert math.isclose(g2, 0.8225966691808597, rel_tol=1e-12)

    s2 = 1.0
    for _ in range(200):
        s2 = 1.0 - math.exp(-2.0 * s2)
    assert math.isclose(s2, 0.79681213002002, rel_tol=1e-10)
    assert math.isclose(s2, 1.0 - math.exp(-2.0 * s2), rel_tol=1e-12)
    # Derivada g'(s) = 2 * exp(-2*s) no ponto fixo e na origem
    g_prime_star = 2.0 * math.exp(-2.0 * s2)
    assert math.isclose(g_prime_star, 0.4063757399599601, rel_tol=1e-10)
    assert g_prime_star < 1.0
    assert math.isclose(2.0 * math.exp(0.0), 2.0, rel_tol=1e-12)

    # Simulação Monte Carlo de rede SIREN de 12 camadas (largura m = 512, B = 1024)
    rng = np.random.default_rng(42)
    B, d_in, width, depth = 1024, 2, 512, 12
    X = rng.uniform(-1.0, 1.0, size=(B, d_in))
    W1 = rng.uniform(-1.0 / d_in, 1.0 / d_in, size=(width, d_in))
    z_scaled = omega_0 * (X @ W1.T)
    h = np.sin(z_scaled)

    vars_z = []
    vars_h = []
    for _ in range(depth - 1):
        bound = math.sqrt(6.0 / width) / omega_0
        W = rng.uniform(-bound, bound, size=(width, width))
        z_scaled = omega_0 * (h @ W.T)
        h = np.sin(z_scaled)
        vars_z.append(float(np.var(z_scaled)))
        vars_h.append(float(np.var(h)))

    # A variância de omega_0 * z estabiliza próxima do ponto fixo (~0.797) sem explodir nem colapsar
    assert 0.70 < vars_z[-1] < 0.90, f"Variância inesperada em SIREN: {vars_z[-1]}"
    assert 0.35 < vars_h[-1] < 0.46, f"Variância de ativação inesperada: {vars_h[-1]}"


def verify_codewalk_and_mixer() -> None:
    """Valida a lógica do codewalk executável: PreNormSwiGLU, Toeplitz e MLP-Mixer."""
    rng = np.random.default_rng(7)
    T, d = 6, 12
    d_ff = (8 * d) // 3
    assert d_ff == 32

    X = rng.normal(size=(T, d))
    gamma = np.ones(d)
    W_gate = rng.normal(scale=1.0 / math.sqrt(d), size=(d_ff, d))
    W_up = rng.normal(scale=1.0 / math.sqrt(d), size=(d_ff, d))
    W_down = rng.normal(scale=1.0 / math.sqrt(d_ff), size=(d, d_ff))

    H_norm = rms_norm(X, gamma)
    gated = silu(H_norm @ W_gate.T) * (H_norm @ W_up.T)
    Y = X + gated @ W_down.T
    assert Y.shape == (T, d)
    assert W_gate.size + W_up.size + W_down.size == 8 * d * d

    # Teste de MLP-Mixer (S = 8 tokens, C = 12 canais)
    S_tok, C, D_S, D_C = 8, 12, 16, 24
    X_m = rng.normal(size=(S_tok, C))
    g1, b1 = np.ones(C), np.zeros(C)
    g2, b2 = np.ones(C), np.zeros(C)
    W1 = rng.normal(scale=0.1, size=(D_S, S_tok))
    W2 = rng.normal(scale=0.1, size=(S_tok, D_S))
    W3 = rng.normal(scale=0.1, size=(D_C, C))
    W4 = rng.normal(scale=0.1, size=(C, D_C))

    U = X_m + W2 @ gelu_tanh(W1 @ layer_norm(X_m, g1, b1))
    Y_m = U + (W4 @ gelu_tanh(W3 @ layer_norm(U, g2, b2).T)).T
    assert U.shape == (S_tok, C)
    assert Y_m.shape == (S_tok, C)

    # Verifica que MLP-Mixer NÃO é equivariante a permutação arbitrária dos tokens
    perm = np.array([2, 0, 5, 1, 7, 3, 6, 4])
    X_perm = X_m[perm]
    U_perm = X_perm + W2 @ gelu_tanh(W1 @ layer_norm(X_perm, g1, b1))
    assert not np.allclose(U_perm, U[perm])


def verify_exercises() -> None:
    """Valida todos os cálculos numéricos dos exercícios 1 a 5."""
    # Exercício 1 (warmup): d = 1536, L = 24
    d = 1536
    L = 24
    d_ff = (8 * d) // 3
    assert d_ff == 4096
    p_swiglu_layer = 3 * d * d_ff
    p_ffn_layer = 2 * d * (4 * d)
    p_attn_layer = 4 * d * d
    assert p_swiglu_layer == p_ffn_layer == 18_874_368
    assert p_attn_layer == 9_437_184
    assert math.isclose(p_swiglu_layer / (p_swiglu_layer + p_attn_layer), 2.0 / 3.0, rel_tol=1e-12)
    p_swiglu_total = L * p_swiglu_layer
    assert p_swiglu_total == 452_984_832

    # Exercício 2 (fading): n = 5, x = [1, -2, 3, 0, 2], k = [0.5, 1.0, -0.5]
    x = np.array([1.0, -2.0, 3.0, 0.0, 2.0])
    C = circulant_from_kernel3(0.5, 1.0, -0.5, 5)
    S = shift_matrix(5)
    S2 = S @ S

    y = C @ x
    assert np.allclose(y, np.array([3.0, -3.0, 2.0, 0.5, 1.5]))

    S2x = S2 @ x
    assert np.allclose(S2x, np.array([0.0, 2.0, 1.0, -2.0, 3.0]))
    assert np.allclose(C @ S2x, np.array([0.5, 1.5, 3.0, -3.0, 2.0]))
    assert np.allclose(C @ S2x, S2 @ y)

    # Exercício 3 (engineering): equivariância à permutação na autoatenção
    rng = np.random.default_rng(123)
    T, d_m, d_k = 5, 8, 4
    X = rng.normal(size=(T, d_m))
    W_q = rng.normal(scale=0.3, size=(d_m, d_k))
    W_k = rng.normal(scale=0.3, size=(d_m, d_k))
    W_v = rng.normal(scale=0.3, size=(d_m, d_k))
    W_o = rng.normal(scale=0.3, size=(d_k, d_m))

    def self_attention(X_in: np.ndarray) -> np.ndarray:
        Q = X_in @ W_q
        K = X_in @ W_k
        V = X_in @ W_v
        scores = (Q @ K.T) / math.sqrt(d_k)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        A = np.exp(scores)
        A = A / np.sum(A, axis=-1, keepdims=True)
        return (A @ V) @ W_o

    P_idx = np.array([3, 0, 4, 1, 2])
    Y_orig = self_attention(X)
    Y_perm = self_attention(X[P_idx])
    assert np.allclose(Y_perm, Y_orig[P_idx], atol=1e-12)

    # Exercício 4 (proof): caracterização C S = S C <=> C circulante (n = 6)
    n = 6
    S6 = shift_matrix(n)
    c_vec = rng.normal(size=n)
    C6 = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            C6[i, j] = c_vec[(i - j) % n]
    assert np.allclose(C6 @ S6, S6 @ C6)

    # Matriz não circulante não comuta com S6
    A_non_circ = rng.normal(size=(n, n))
    assert not np.allclose(A_non_circ @ S6, S6 @ A_non_circ)

    # Corolário com não linearidade elemento a elemento (composição de 2 camadas)
    x6 = rng.normal(size=n)
    f_x = C6 @ np.tanh(C6 @ x6)
    f_Sx = C6 @ np.tanh(C6 @ (S6 @ x6))
    assert np.allclose(f_Sx, S6 @ f_x, atol=1e-12)

    # Exercício 5 (interleaved): SIREN (m = 256, omega_0 = 30)
    m_ex5 = 256
    w0_ex5 = 30.0
    a_bound = math.sqrt(6.0 / m_ex5) / w0_ex5
    assert math.isclose(a_bound, math.sqrt(6.0) / 480.0, rel_tol=1e-12)
    assert math.isclose(a_bound, 0.005103103630798288, rel_tol=1e-12)


def main() -> None:
    verify_intro_and_proposition()
    ex_17_1()
    ex_17_2()
    verify_siren_and_checkpoint()
    verify_codewalk_and_mixer()
    verify_exercises()
    print("OK: todas as verificações do Capítulo 17 passaram.")


if __name__ == "__main__":
    main()
