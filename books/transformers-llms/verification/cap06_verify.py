from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F


def _rot2(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _mm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiplicação matricial exata sem falso RuntimeWarning do Accelerate no NumPy 2."""
    return np.einsum("ij,jk->ik", a, b)


def _mv(a: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Multiplicação matriz-vetor exata sem falso RuntimeWarning do Accelerate no NumPy 2."""
    return np.einsum("ij,j->i", a, v)


def _rope_matrix(pos: int, d_k: int, theta: float = 10000.0) -> np.ndarray:
    assert d_k % 2 == 0
    R = np.zeros((d_k, d_k), dtype=np.float64)
    for i in range(d_k // 2):
        omega = theta ** (-2.0 * i / d_k)
        R[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = _rot2(pos * omega)
    return R


def verify_section_1_permutation_equivariance() -> None:
    """Valida Teorema 6.1 (equivariância a permutações da atenção pura) e nuance causal."""
    rng = np.random.default_rng(42)
    T, d, d_k = 5, 8, 4
    X = rng.normal(size=(T, d))
    W_Q = rng.normal(size=(d, d_k))
    W_K = rng.normal(size=(d, d_k))
    W_V = rng.normal(size=(d, d_k))

    def attn_unmasked(inp: np.ndarray) -> np.ndarray:
        Q = inp @ W_Q
        K = inp @ W_K
        V = inp @ W_V
        S = (Q @ K.T) / math.sqrt(d_k)
        S = S - S.max(axis=-1, keepdims=True)
        P = np.exp(S) / np.exp(S).sum(axis=-1, keepdims=True)
        return P @ V

    perm = np.array([3, 0, 4, 1, 2])
    Pi = np.eye(T)[perm]
    assert np.allclose(Pi.T @ Pi, np.eye(T))

    lhs = attn_unmasked(Pi @ X)
    rhs = Pi @ attn_unmasked(X)
    assert np.allclose(lhs, rhs, atol=1e-12)

    # Caso extremo T = 2 com matriz de troca [[0, 1], [1, 0]]
    X2 = rng.normal(size=(2, d))
    Pi2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(attn_unmasked(Pi2 @ X2), Pi2 @ attn_unmasked(X2), atol=1e-12)

    # Nuance causal: máscara causal quebra equivariância global, mas preserva a saída do último token
    # sob permutações que fixam o último token
    def attn_causal(inp: np.ndarray) -> np.ndarray:
        Q = inp @ W_Q
        K = inp @ W_K
        V = inp @ W_V
        S = (Q @ K.T) / math.sqrt(d_k)
        mask = np.triu(np.full((T, T), -1e30), k=1)
        S = S + mask
        S = S - S.max(axis=-1, keepdims=True)
        P = np.exp(S) / np.exp(S).sum(axis=-1, keepdims=True)
        return P @ V

    # Permutação global quebra equivariância causal
    assert not np.allclose(attn_causal(Pi @ X), Pi @ attn_causal(X), atol=1e-4)

    # Permutação do prefixo estrito {0..T-2} mantém a última linha idêntica
    perm_prefix = np.array([2, 0, 3, 1, 4])
    Pi_pref = np.eye(T)[perm_prefix]
    out_orig = attn_causal(X)
    out_pref = attn_causal(Pi_pref @ X)
    assert np.allclose(out_orig[-1], out_pref[-1], atol=1e-12)


def verify_section_2_sinusoidal_and_alibi() -> None:
    """Valida propriedades da codificação sinusoidal absoluta e inclinações ALiBi."""
    d = 128
    theta = 10000.0

    def pe_vec(m: int) -> np.ndarray:
        i = np.arange(d // 2, dtype=np.float64)
        omega = theta ** (-2.0 * i / d)
        out = np.empty(d, dtype=np.float64)
        out[0::2] = np.sin(m * omega)
        out[1::2] = np.cos(m * omega)
        return out

    # Norma constante sqrt(d/2) para toda posição m
    for m in [0, 1, 7, 123]:
        norm_pe = float(np.linalg.norm(pe_vec(m)))
        assert abs(norm_pe - math.sqrt(d / 2.0)) < 1e-12

    # Comprimentos de onda extremos em d = 128, theta = 10_000
    lam_0 = 2.0 * math.pi
    lam_last = 2.0 * math.pi * (theta ** ((d - 2) / d))
    assert abs(lam_0 - 6.2831853) < 1e-5
    assert abs(lam_last - 54410.1431) < 1e-3

    # Relação linear trigonométrica de deslocamento PE_{m+delta} = M_delta @ PE_m
    m_base, delta = 11, 7
    pe_m = pe_vec(m_base)
    pe_shift = pe_vec(m_base + delta)
    reconstructed = np.empty(d, dtype=np.float64)
    for i in range(d // 2):
        w = theta ** (-2.0 * i / d)
        c, s = math.cos(w * delta), math.sin(w * delta)
        M_i = np.array([[c, s], [-s, c]], dtype=np.float64)
        reconstructed[2 * i : 2 * i + 2] = M_i @ pe_m[2 * i : 2 * i + 2]
    assert np.allclose(reconstructed, pe_shift, atol=1e-12)

    # Inclinações geométricas ALiBi m_r = 2^{-8r/h}
    # Lumen-Nano (h = 4): 1/4, 1/16, 1/64, 1/256
    slopes_nano = [2.0 ** (-8.0 * r / 4.0) for r in range(1, 5)]
    assert np.allclose(slopes_nano, [0.25, 0.0625, 0.015625, 0.00390625])

    # Lumen-7B (h = 32): de 2^{-1/4} (~0.8409) até 2^{-8} (1/256 ~0.00390625)
    slopes_7b = [2.0 ** (-8.0 * r / 32.0) for r in range(1, 33)]
    assert abs(slopes_7b[0] - 0.8408964) < 1e-6
    assert abs(slopes_7b[-1] - (1.0 / 256.0)) < 1e-12


def verify_checkpoint_alibi() -> float:
    """Valida cap06-chk-alibi-inclinacao e suas armadilhas."""
    h = 4
    r = 1
    m_1 = 2.0 ** (-8.0 * r / h)  # 0.25
    i_pos, j_pos = 20, 4
    bias = -m_1 * (i_pos - j_pos)
    assert abs(bias - (-4.0)) < 1e-12

    # Traps:
    trap_positive = m_1 * (i_pos - j_pos)  # +4.0 (esqueceu o sinal negativo)
    trap_h8 = -(2.0 ** (-1.0)) * (i_pos - j_pos)  # -8.0 (usou m_1 = 0.5 de h = 8)
    trap_abs_i = -m_1 * i_pos  # -5.0 (usou i = 20 em vez de i - j = 16)
    assert abs(trap_positive - 4.0) < 1e-12
    assert abs(trap_h8 - (-8.0)) < 1e-12
    assert abs(trap_abs_i - (-5.0)) < 1e-12

    return float(bias)


def verify_section_3_rope_properties() -> None:
    """Valida Teorema 6.2 (invariância relativa, ortogonalidade e representação complexa)."""
    rng = np.random.default_rng(123)
    d_k = 32
    q = rng.normal(size=(d_k,))
    k = rng.normal(size=(d_k,))

    m, n, delta = 7, 2, 41
    R_m = _rope_matrix(m, d_k)
    R_n = _rope_matrix(n, d_k)
    R_rel = _rope_matrix(n - m, d_k)

    # Ortogonalidade exata e preservação de norma
    assert np.allclose(_mm(R_m.T, R_m), np.eye(d_k), atol=1e-12)
    assert abs(np.linalg.norm(_mv(R_m, q)) - np.linalg.norm(q)) < 1e-12

    # Identidade R_m^T R_n = R_{n-m}
    assert np.allclose(_mm(R_m.T, R_n), R_rel, atol=1e-12)

    # Invariância sob translação global (m+delta, n+delta)
    score_orig = float(np.dot(_mv(R_m, q), _mv(R_n, k)))
    score_rel = float(np.dot(q, _mv(R_rel, k)))
    score_shifted = float(np.dot(_mv(_rope_matrix(m + delta, d_k), q), _mv(_rope_matrix(n + delta, d_k), k)))
    assert abs(score_orig - score_rel) < 1e-12
    assert abs(score_orig - score_shifted) < 1e-12

    # Equivalência com a forma complexa Re[(q e^{i m w})(k e^{i n w})^*]
    q_c = q[0::2] + 1j * q[1::2]
    k_c = k[0::2] + 1j * k[1::2]
    i_idx = np.arange(d_k // 2, dtype=np.float64)
    omega = 10000.0 ** (-2.0 * i_idx / d_k)
    score_complex = float(np.sum(np.real((q_c * np.exp(1j * m * omega)) * np.conj(k_c * np.exp(1j * n * omega)))))
    assert abs(score_complex - score_orig) < 1e-12


def verify_worked_example() -> None:
    """Valida Exemplo 6.1 (rotação de q, k em R^4 nas posições m=5, n=2 e translação para 15, 12)."""
    d_k = 4
    theta = 10000.0
    q = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    k = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float64)

    # Frequências exatas
    w0 = theta ** (-0.0 / 4.0)
    w1 = theta ** (-2.0 / 4.0)
    assert abs(w0 - 1.0) < 1e-12
    assert abs(w1 - 0.01) < 1e-12

    # Normas iniciais
    assert abs(np.linalg.norm(q) - math.sqrt(2.0)) < 1e-12
    assert abs(np.linalg.norm(k) - 2.0) < 1e-12

    # Posições m = 5, n = 2
    q5 = _rope_matrix(5, d_k, theta) @ q
    k2 = _rope_matrix(2, d_k, theta) @ k
    assert np.allclose(q5, [math.cos(5), math.sin(5), math.cos(0.05), math.sin(0.05)], atol=1e-12)
    assert np.allclose(
        k2,
        [
            math.cos(2) - math.sin(2),
            math.sin(2) + math.cos(2),
            math.cos(0.02) + math.sin(0.02),
            math.sin(0.02) - math.cos(0.02),
        ],
        atol=1e-12,
    )
    assert abs(np.linalg.norm(q5) - math.sqrt(2.0)) < 1e-12
    assert abs(np.linalg.norm(k2) - 2.0) < 1e-12

    # Contribuições por plano e produto interno total
    dot_p0 = float(q5[:2] @ k2[:2])
    dot_p1 = float(q5[2:] @ k2[2:])
    score_5_2 = dot_p0 + dot_p1
    assert abs(dot_p0 - (math.cos(3.0) + math.sin(3.0))) < 1e-12
    assert abs(dot_p1 - (math.cos(0.03) - math.sin(0.03))) < 1e-12
    assert abs(dot_p0 - (-0.8488724885)) < 1e-6
    assert abs(dot_p1 - 0.9695548375) < 1e-6
    assert abs(score_5_2 - 0.1206823490) < 1e-6

    # Translação para m' = 15, n' = 12 (mesmo n' - m' = -3)
    q15 = _rope_matrix(15, d_k, theta) @ q
    k12 = _rope_matrix(12, d_k, theta) @ k
    score_15_12 = float(q15 @ k12)
    score_rel = float(q @ (_rope_matrix(-3, d_k, theta) @ k))
    assert abs(score_15_12 - score_5_2) < 1e-12
    assert abs(score_rel - score_5_2) < 1e-12


def verify_codewalk_logic() -> None:
    """Executa e valida a lógica do codewalk cap06-code-rope-lumen no Lumen-Nano (d_k = 32)."""
    torch.manual_seed(7)

    def precompute_rope_freqs(
        seq_len: int, head_dim: int, theta: float = 10000.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert head_dim % 2 == 0
        pair_idx = torch.arange(0, head_dim, 2, dtype=torch.float64)
        inv_freq = 1.0 / (theta ** (pair_idx / head_dim))
        positions = torch.arange(seq_len, dtype=torch.float64)
        angles = torch.outer(positions, inv_freq)
        return angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]

    def apply_rope(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rot_even = x_even * cos - x_odd * sin
        rot_odd = x_even * sin + x_odd * cos
        return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)

    B, h, n_kv, T, d_k, shift = 2, 4, 2, 16, 32, 10
    cos_full, sin_full = precompute_rope_freqs(T + shift, d_k, theta=10000.0)
    cos0, sin0 = cos_full[:, :, :T, :], sin_full[:, :, :T, :]
    cos1, sin1 = cos_full[:, :, shift : shift + T, :], sin_full[:, :, shift : shift + T, :]

    q = torch.randn(B, h, T, d_k, dtype=torch.float64)
    k = torch.randn(B, n_kv, T, d_k, dtype=torch.float64)

    q_rot0 = apply_rope(q, cos0, sin0)
    k_rot0 = apply_rope(k, cos0, sin0)
    q_rot1 = apply_rope(q, cos1, sin1)
    k_rot1 = apply_rope(k, cos1, sin1)

    # 1. Preservação de norma (< 1e-6)
    err_norm_q = (q_rot0.norm(dim=-1) - q.norm(dim=-1)).abs().max().item()
    err_norm_k = (k_rot0.norm(dim=-1) - k.norm(dim=-1)).abs().max().item()
    assert err_norm_q < 1e-6
    assert err_norm_k < 1e-6

    # 2. Invariância de translação em GQA (repetição de n_kv -> h após RoPE) até < 1e-6
    rep = h // n_kv
    scores0 = (q_rot0 @ k_rot0.repeat_interleave(rep, dim=1).transpose(-2, -1)) / (d_k ** 0.5)
    scores1 = (q_rot1 @ k_rot1.repeat_interleave(rep, dim=1).transpose(-2, -1)) / (d_k ** 0.5)
    err_shift = (scores0 - scores1).abs().max().item()
    assert err_shift < 1e-6

    # 3. Equivalência exata com matriz bloco-diagonal R_{\Theta, m}
    k_rep = k.repeat_interleave(rep, dim=1)
    k_rep_rot = apply_rope(k_rep, cos0, sin0)
    assert torch.allclose(k_rep_rot, k_rot0.repeat_interleave(rep, dim=1), atol=1e-6)


def verify_section_4_context_extension() -> None:
    """Valida comprimentos de onda e ciclos r_i do Lumen-7B na Seção 4."""
    d_k = 128
    theta = 10000.0
    T_train = 8192
    lam_0 = 2.0 * math.pi * (theta ** (0.0 / d_k))
    lam_63 = 2.0 * math.pi * (theta ** (126.0 / d_k))
    r_0 = T_train / lam_0
    r_63 = T_train / lam_63
    assert abs(lam_0 - 6.2831853) < 1e-5
    assert abs(r_0 - 1303.7973) < 1e-2
    assert abs(lam_63 - 54410.1431) < 1e-3
    assert abs(r_63 - 0.150560) < 1e-5


def verify_checkpoint_wavelength() -> float:
    """Valida cap06-chk-comprimento-onda-rope e suas armadilhas."""
    d_k = 32
    theta = 10000.0
    i = 8
    omega_8 = theta ** (-2.0 * i / d_k)  # 0.01
    lam_8 = 2.0 * math.pi / omega_8  # 200 * pi ~ 628.3185
    assert abs(omega_8 - 0.01) < 1e-12
    assert abs(lam_8 - 628.3185307) < 1e-5

    # Traps:
    assert abs((1.0 / omega_8) - 100.0) < 1e-12  # esqueceu 2*pi
    assert abs((math.pi / omega_8) - 314.159265) < 1e-4  # usou pi em vez de 2*pi
    assert abs((2.0 * math.pi * 1000.0) - 6283.1853) < 1e-3  # erro de ordem de grandeza

    return round(lam_8, 1)


def verify_ex_01() -> float:
    """Valida Exercício 1 (warmup): frequências, comprimento de onda e norma no Lumen-Nano."""
    d_k = 32
    theta = 10000.0
    w0 = theta ** (0.0)
    w8 = theta ** (-16.0 / 32.0)
    w15 = theta ** (-30.0 / 32.0)
    lam_15 = 2.0 * math.pi / w15
    assert abs(w0 - 1.0) < 1e-12
    assert abs(w8 - 0.01) < 1e-12
    assert abs(lam_15 - 35332.9475) < 1e-3

    q = np.zeros(d_k, dtype=np.float64)
    q[0], q[1] = 3.0, 4.0
    q_rot = _mv(_rope_matrix(100, d_k, theta), q)
    norm_rot = float(np.linalg.norm(q_rot))
    assert abs(norm_rot - 5.0) < 1e-12

    # Traps: 25.0 (norma ao quadrado), 500.0 (multiplicou por m = 100)
    assert abs(float(q @ q) - 25.0) < 1e-12
    assert abs(norm_rot * 100.0 - 500.0) < 1e-12
    return norm_rot


def verify_ex_02() -> float:
    """Valida Exercício 2 (fading / variation_chain): plano 2D, simetria par vs. ímpar."""
    w0 = math.pi / 6.0
    q = np.array([2.0, 0.0], dtype=np.float64)
    k = np.array([2.0, 0.0], dtype=np.float64)

    # (a) m = 5, n = 3
    score_a = float((_rot2(5 * w0) @ q) @ (_rot2(3 * w0) @ k))
    assert abs(score_a - 2.0) < 1e-12

    # (b) m' = 105, n' = 103
    score_b = float((_rot2(105 * w0) @ q) @ (_rot2(103 * w0) @ k))
    assert abs(score_b - 2.0) < 1e-12

    # (c) menor d > 0 para score 0 -> d = 3; menor d > 0 para score -4 -> d = 6
    assert abs(float(q @ (_rot2(-3 * w0) @ k))) < 1e-12
    assert abs(float(q @ (_rot2(-6 * w0) @ k)) - (-4.0)) < 1e-12

    # (d) k_alt = [0, 2]^T -> 4 * sin((m - n) * w0), ímpar em (m - n)
    k_alt = np.array([0.0, 2.0], dtype=np.float64)
    score_d_53 = float((_rot2(5 * w0) @ q) @ (_rot2(3 * w0) @ k_alt))
    score_d_35 = float((_rot2(3 * w0) @ q) @ (_rot2(5 * w0) @ k_alt))
    assert abs(score_d_53 - 2.0 * math.sqrt(3.0)) < 1e-12
    assert abs(score_d_35 - (-2.0 * math.sqrt(3.0))) < 1e-12

    # Traps para item (a): -2.0 (sinal), 2*sqrt(3) (~3.4641, usou seno), 4.0 (sem rotação)
    assert abs(2.0 * math.sqrt(3.0) - 3.4641016) < 1e-5
    assert abs(float(q @ k) - 4.0) < 1e-12
    return score_a


def verify_ex_03() -> float:
    """Valida Exercício 3 (application): escalonamento NTK-aware da base theta no Lumen-7B."""
    d_k = 128
    theta = 10000.0
    s = 4.0
    theta_prime = theta * (s ** (d_k / (d_k - 2.0)))
    assert abs(theta_prime - 40889.9424) < 1e-3

    # Razões de frequência w'_i / w_i em i = 0 e i = 63
    ratio_0 = (theta_prime ** 0.0) / (theta ** 0.0)
    ratio_63 = (theta_prime ** (-126.0 / 128.0)) / (theta ** (-126.0 / 128.0))
    assert abs(ratio_0 - 1.0) < 1e-12
    assert abs(ratio_63 - 0.25) < 1e-12

    # Traps: 40000 (s * theta), 160000 (s^2 * theta), 2500 (theta / s)
    assert int(round(theta * s)) == 40000
    assert int(round(theta * (s**2))) == 160000
    assert int(round(theta / s)) == 2500

    return float(round(theta_prime))


def verify_ex_04() -> None:
    """Valida Exercício 4 (proof / claim_eval): contraexemplos mínimos para (a) e (b)."""
    # (a) Contraexemplo mínimo T = 3 com máscara causal e permutação do prefixo {0, 1}
    d_k = 2
    Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    K = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, -1.0]], dtype=np.float64)
    V = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)

    def causal_out(q_m: np.ndarray, k_m: np.ndarray, v_m: np.ndarray) -> np.ndarray:
        T = q_m.shape[0]
        S = (q_m @ k_m.T) / math.sqrt(d_k)
        S = S + np.triu(np.full((T, T), -1e30), k=1)
        S = S - S.max(axis=-1, keepdims=True)
        P = np.exp(S) / np.exp(S).sum(axis=-1, keepdims=True)
        return P @ v_m

    Pi_ab = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    out_orig = causal_out(Q, K, V)
    out_perm = causal_out(Pi_ab @ Q, Pi_ab @ K, Pi_ab @ V)
    # Posição final t = 2 tem saída estritamente idêntica!
    assert np.allclose(out_orig[2], out_perm[2], atol=1e-12)
    # Posição t = 0 muda (quebra equivariância global)
    assert not np.allclose(out_orig[0], out_perm[0], atol=1e-4)

    # (b) Rotacionar V quebra invariância sob translação global: o_{m+delta} = R_delta @ o_m != o_m
    v_vec = np.array([1.0, 0.0], dtype=np.float64)
    o_m = _rot2(0.0) @ v_vec  # posição n = 0, alfa = 1
    delta = 1
    o_shifted = _rot2(delta * 1.0) @ v_vec
    assert np.allclose(o_shifted, _rot2(delta * 1.0) @ o_m, atol=1e-12)
    assert not np.allclose(o_shifted, o_m, atol=1e-4)


def verify_ex_05() -> float:
    """Valida Exercício 5 (interleaved / synthesis): variância pós-RoPE, economia GQA e tabela FP32."""
    # (a) Variância exata d_k pós-RoPE confirmada analiticamente e por Monte Carlo
    d_k = 128
    R_rel = _rope_matrix(-7, d_k)
    cov_k_rot = _mm(_mm(R_rel, np.eye(d_k)), R_rel.T)
    assert np.allclose(cov_k_rot, np.eye(d_k), atol=1e-12)
    var_dot = float(np.trace(_mm(np.eye(d_k), cov_k_rot)))
    assert abs(var_dot - float(d_k)) < 1e-12

    # Checagem empírica Monte Carlo rápida
    rng = np.random.default_rng(2026)
    N_mc = 50000
    Q_mc = rng.normal(size=(N_mc, d_k))
    K_mc = rng.normal(size=(N_mc, d_k))
    K_rot = np.einsum("ni,ji->nj", K_mc, R_rel)
    dots = np.sum(Q_mc * K_rot, axis=-1)
    assert abs(float(np.var(dots)) - float(d_k)) / float(d_k) < 0.02

    # (b) Economia de rotações em K no GQA do Lumen-7B (h = 32, n_kv = 8, d_k = 128)
    h, n_kv = 32, 8
    coords_before = n_kv * d_k  # 1024
    coords_after = h * d_k  # 4096
    assert coords_before == 1024
    assert coords_after == 4096
    assert coords_after - coords_before == 3072
    assert coords_after // coords_before == 4

    # (c) Tabela pré-computada de (cos, sin) em FP32 para T_max = 8192, d_k = 128
    T_max = 8192
    num_floats = 2 * T_max * (d_k // 2)  # T_max * d_k = 1_048_576
    bytes_fp32 = num_floats * 4  # 4_194_304 B
    mib_fp32 = bytes_fp32 / (1024.0**2)
    assert num_floats == 1_048_576
    assert bytes_fp32 == 4_194_304
    assert abs(mib_fp32 - 4.0) < 1e-12

    # Comparação com KV cache de 1 camada no Lumen-7B em BF16 (2 * T_max * n_kv * d_k * 2 B)
    kv_1layer_bf16_mib = (2 * T_max * n_kv * d_k * 2) / (1024.0**2)
    assert abs(kv_1layer_bf16_mib - 32.0) < 1e-12

    # Traps: 8.0 MiB (duplicou cos/sin em d_k), 2.0 MiB (usou BF16), 128.0 MiB (multiplicou por h=32)
    assert abs((2 * T_max * d_k * 4) / (1024.0**2) - 8.0) < 1e-12
    assert abs((num_floats * 2) / (1024.0**2) - 2.0) < 1e-12
    assert abs(mib_fp32 * h - 128.0) < 1e-12

    return float(mib_fp32)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap06.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed = json.loads(raw)
    checked = 0
    if isinstance(parsed, dict):
        for bid, entry in parsed.items():
            if bid in computed_by_block_id:
                expected = float(entry["expected"])
                got = computed_by_block_id[bid]
                tol = max(1e-9, float(entry.get("tol_abs") or 0.0) * 0.1)
                assert abs(got - expected) <= tol, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                tol = max(1e-9, float(item.get("tol_abs") or 0.0) * 0.1)
                assert abs(got - expected) <= tol, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_section_1_permutation_equivariance()
    verify_section_2_sinusoidal_and_alibi()
    chk_alibi = verify_checkpoint_alibi()
    verify_section_3_rope_properties()
    verify_worked_example()
    verify_codewalk_logic()
    verify_section_4_context_extension()
    chk_lam = verify_checkpoint_wavelength()
    ex01_norm = verify_ex_01()
    ex02_score = verify_ex_02()
    ex03_theta = verify_ex_03()
    verify_ex_04()
    ex05_mib = verify_ex_05()

    validate_env_numeric_checks({
        "cap06-chk-alibi-inclinacao": chk_alibi,
        "cap06-chk-comprimento-onda-rope": chk_lam,
        "cap06-ex-01": ex01_norm,
        "cap06-ex-02": ex02_score,
        "cap06-ex-03": ex03_theta,
        "cap06-ex-05": ex05_mib,
    })
    print("cap06_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
