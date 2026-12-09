from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F


def softmax_stable(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax numericamente estável via deslocamento pelo máximo."""
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def rot2(phi: float) -> np.ndarray:
    """Matriz de rotação 2x2 pelo ângulo phi (em radianos)."""
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def rope_matrix(pos: int, d_k: int, theta: float = 10_000.0) -> np.ndarray:
    """Constrói a matriz ortogonal bloco-diagonal R_{Theta, pos} em R^{d_k x d_k}."""
    assert d_k % 2 == 0
    mat = np.zeros((d_k, d_k), dtype=np.float64)
    for i in range(d_k // 2):
        omega = theta ** (-2.0 * i / d_k)
        mat[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = rot2(pos * omega)
    return mat


def rmsnorm(x: np.ndarray, gamma: np.ndarray | None = None, eps: float = 0.0) -> np.ndarray:
    """RMSNorm ao longo do último eixo."""
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    y = x / rms
    if gamma is not None:
        y = y * gamma
    return y


def silu(z: np.ndarray) -> np.ndarray:
    """Ativação SiLU(z) = z * sigmoid(z)."""
    return z / (1.0 + np.exp(-z))


def verify_ex_01() -> float:
    """Ex 1: escala por cabeça, parâmetros e estado K,V entre MHA (h=8) e GQA (h=16, n_kv=4)."""
    d = 512
    L = 12
    T = 1024
    b = 2  # BF16
    mib = 1024 ** 2

    # Variante A: MHA (h = 8, n_kv = 8)
    h_a, nkv_a = 8, 8
    dk_a = d // h_a
    assert dk_a == 64
    assert math.isclose(math.sqrt(dk_a), 8.0, abs_tol=1e-12)
    p_attn_a = 2 * d * d + 2 * d * nkv_a * dk_a
    assert p_attn_a == 1_048_576
    kv_tok_a_bytes = 2 * L * nkv_a * dk_a * b
    assert kv_tok_a_bytes == 24 * 1024  # 24 KiB
    kv_seq_a_mib = (kv_tok_a_bytes * T) / mib
    assert math.isclose(kv_seq_a_mib, 24.0, abs_tol=1e-12)

    # Variante B: GQA (h = 16, n_kv = 4)
    h_b, nkv_b = 16, 4
    dk_b = d // h_b
    assert dk_b == 32
    assert math.isclose(math.sqrt(dk_b), 4.0 * math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(round(math.sqrt(dk_b), 4), 5.6569, abs_tol=1e-12)
    p_attn_b = 2 * d * d + 2 * d * nkv_b * dk_b
    assert p_attn_b == 655_360
    assert p_attn_a - p_attn_b == 393_216
    kv_tok_b_bytes = 2 * L * nkv_b * dk_b * b
    assert kv_tok_b_bytes == 6 * 1024  # 6 KiB
    kv_seq_b_mib = (kv_tok_b_bytes * T) / mib
    assert math.isclose(kv_seq_b_mib, 6.0, abs_tol=1e-12)

    saved_mib = kv_seq_a_mib - kv_seq_b_mib
    assert math.isclose(saved_mib, 18.0, abs_tol=1e-12)

    # Traps para economia = 18 MiB:
    assert math.isclose(kv_seq_b_mib, 6.0, abs_tol=1e-12)  # custo da Variante B em vez da economia
    assert math.isclose(kv_seq_a_mib, 24.0, abs_tol=1e-12)  # custo da Variante A
    assert math.isclose(saved_mib / 2.0, 9.0, abs_tol=1e-12)  # faltou fator 2 (K,V ou BF16)
    assert math.isclose(saved_mib / L, 1.5, abs_tol=1e-12)  # apenas 1 camada

    return saved_mib


def verify_ex_02() -> float:
    """Ex 2: RMSNorm + rotação RoPE 2D e preservação conjunta de norma."""
    x = np.array([2.0, 4.0, 4.0, 8.0], dtype=np.float64)
    d = len(x)
    rms_x = math.sqrt(float(np.mean(x ** 2)))
    assert math.isclose(rms_x, 5.0, abs_tol=1e-12)

    x_tilde = rmsnorm(x, gamma=np.ones(d), eps=0.0)
    assert np.allclose(x_tilde, [0.4, 0.8, 0.8, 1.6], atol=1e-12)
    assert math.isclose(float(np.linalg.norm(x_tilde)), math.sqrt(d), abs_tol=1e-12)

    R50 = rope_matrix(50, d_k=4, theta=10_000.0)
    assert np.allclose(R50.T @ R50, np.eye(4), atol=1e-12)
    q_rot = R50 @ x_tilde
    assert math.isclose(float(np.linalg.norm(q_rot)), 2.0, abs_tol=1e-12)

    # (c) x' = 3x e gamma' = [4, 4, 1, 1]
    gamma_p = np.array([4.0, 4.0, 1.0, 1.0], dtype=np.float64)
    u = rmsnorm(3.0 * x, gamma=gamma_p, eps=0.0)
    assert np.allclose(u, [1.6, 3.2, 0.8, 1.6], atol=1e-12)
    u_rot = R50 @ u
    norm_u_rot = float(np.linalg.norm(u_rot))
    assert math.isclose(norm_u_rot, 4.0, abs_tol=1e-12)

    # Comutação de R50 com diag(gamma') quando gamma' é constante em cada par 2D
    assert np.allclose(R50 @ (gamma_p * x_tilde), gamma_p * (R50 @ x_tilde), atol=1e-12)

    # Traps para norma = 4.0:
    assert math.isclose(norm_u_rot ** 2, 16.0, abs_tol=1e-12)  # norma ao quadrado
    assert math.isclose(3.0 * norm_u_rot, 12.0, abs_tol=1e-12)  # não cancelou fator 3
    assert math.isclose(float(np.linalg.norm(x_tilde)), 2.0, abs_tol=1e-12)  # esqueceu gamma'
    assert math.isclose(norm_u_rot / math.sqrt(d), 2.0, abs_tol=1e-12)  # RMS em vez de norma L2

    return norm_u_rot


def verify_ex_03() -> float:
    """Ex 3: atenção causal em T=3 (tokens idênticos): sem PE, ALiBi (m1=0.5) e RoPE (w0=pi/2)."""
    Q = np.array([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    K = Q.copy()
    V = np.array([[0.0, 4.0], [4.0, 0.0], [8.0, 4.0]], dtype=np.float64)
    d_k = 2
    scale = math.sqrt(d_k)

    # Máscara causal para linha m = 2 (todas as 3 chaves n = 0, 1, 2 visíveis)
    # (a) Sem posição
    s_no_pe = (Q[2] @ K.T) / scale
    assert np.allclose(s_no_pe, [4.0 / scale] * 3, atol=1e-12)
    p_no_pe = softmax_stable(s_no_pe)
    assert np.allclose(p_no_pe, [1.0 / 3.0] * 3, atol=1e-12)
    o2_no_pe = p_no_pe @ V
    assert np.allclose(o2_no_pe, [4.0, 8.0 / 3.0], atol=1e-12)

    # (b) ALiBi com h = 8, r = 1 => m_1 = 2^(-8*1/8) = 0.5
    m1 = 2.0 ** (-8.0 * 1.0 / 8.0)
    assert math.isclose(m1, 0.5, abs_tol=1e-12)
    dists = np.array([2.0, 1.0, 0.0], dtype=np.float64)
    s_alibi = s_no_pe - m1 * dists
    p_alibi = softmax_stable(s_alibi)
    o2_alibi = p_alibi @ V
    assert np.allclose(
        p_alibi,
        [math.exp(-1.0) / (math.exp(-1.0) + math.exp(-0.5) + 1.0),
         math.exp(-0.5) / (math.exp(-1.0) + math.exp(-0.5) + 1.0),
         1.0 / (math.exp(-1.0) + math.exp(-0.5) + 1.0)],
        atol=1e-12,
    )
    assert math.isclose(round(float(p_alibi[0]), 4), 0.1863, abs_tol=1e-12)
    assert math.isclose(round(float(p_alibi[1]), 4), 0.3072, abs_tol=1e-12)
    assert math.isclose(round(float(p_alibi[2]), 4), 0.5065, abs_tol=1e-12)
    assert math.isclose(round(float(o2_alibi[0]), 4), 5.2806, abs_tol=1e-12)

    # (c) RoPE 2D com omega_0 = pi/2
    omega0 = math.pi / 2.0
    q2_rot = rot2(2 * omega0) @ Q[2]
    K_rot = np.vstack([rot2(n * omega0) @ K[n] for n in range(3)])
    s_rope = (q2_rot @ K_rot.T) / scale
    expected_s_rope = np.array([-2.0 * math.sqrt(2.0), 0.0, 2.0 * math.sqrt(2.0)])
    assert np.allclose(s_rope, expected_s_rope, atol=1e-12)
    p_rope = softmax_stable(s_rope)
    o2_rope = p_rope @ V
    assert math.isclose(round(float(p_rope[0]), 4), 0.0033, abs_tol=1e-12)
    assert math.isclose(round(float(p_rope[1]), 4), 0.0556, abs_tol=1e-12)
    assert math.isclose(round(float(p_rope[2]), 4), 0.9411, abs_tol=1e-12)
    o2_rope_0_rounded = round(float(o2_rope[0]), 4)
    assert math.isclose(o2_rope_0_rounded, 7.7512, abs_tol=1e-12)

    # (d) Translação +10 para posições (10, 11, 12)
    q12_rot = rot2(12 * omega0) @ Q[2]
    K_shift_rot = np.vstack([rot2((n + 10) * omega0) @ K[n] for n in range(3)])
    s_rope_shift = (q12_rot @ K_shift_rot.T) / scale
    assert np.allclose(s_rope_shift, s_rope, atol=1e-12)
    # ALiBi também usa apenas i - j, logo preserva; sem PE não depende de posição
    dists_shift = np.array([12 - 10, 12 - 11, 12 - 12], dtype=np.float64)
    assert np.allclose(dists_shift, dists, atol=1e-12)

    # Traps para O_{2,0}^{RoPE} = 7.7512:
    # Trap 1: esquecer divisor sqrt(2) no RoPE -> scores [-4, 0, 4]
    p_rope_unscaled = softmax_stable(np.array([-4.0, 0.0, 4.0]))
    o2_unscaled_0 = float((p_rope_unscaled @ V)[0])
    assert math.isclose(round(o2_unscaled_0, 4), 7.9254, abs_tol=1e-12)
    # Trap 2: valor do ALiBi (5.2806)
    assert math.isclose(round(float(o2_alibi[0]), 4), 5.2806, abs_tol=1e-12)
    # Trap 3: valor sem posição (4.0)
    assert math.isclose(float(o2_no_pe[0]), 4.0, abs_tol=1e-12)
    # Trap 4: segunda coordenada de o2_rope em vez da primeira
    assert math.isclose(round(float(o2_rope[1]), 4), 3.7775, abs_tol=1e-12)

    return o2_rope_0_rounded


def verify_ex_04() -> float:
    """Ex 4: NTK-aware (s=8), contagem de bandas r_i < 1 e estado K,V no Lumen-7B."""
    L, d, h, n_kv, d_k = 32, 4096, 32, 8, 128
    theta = 10_000.0
    t_train = 8192
    s = 8
    t_new = t_train * s
    assert t_new == 65_536

    # (a) Base NTK-aware
    theta_p = theta * (s ** (d_k / (d_k - 2)))
    assert round(theta_p) == 82_685
    omega_63 = theta ** (-2.0 * 63 / d_k)
    omega_63_p = theta_p ** (-2.0 * 63 / d_k)
    assert math.isclose(omega_63_p / omega_63, 1.0 / s, rel_tol=1e-12)

    # (b) Bandas com r_i = T_treino / lambda_i < 1 no regime original
    slow_pairs = []
    for i in range(d_k // 2):
        lam_i = 2.0 * math.pi * (theta ** (2.0 * i / d_k))
        r_i = t_train / lam_i
        if r_i < 1.0:
            slow_pairs.append(i)
    assert slow_pairs == list(range(50, 64))
    assert len(slow_pairs) == 14
    # Confirma fronteira i=49 vs i=50
    r_49 = t_train / (2.0 * math.pi * (theta ** (2.0 * 49 / d_k)))
    r_50 = t_train / (2.0 * math.pi * (theta ** (2.0 * 50 / d_k)))
    assert r_49 > 1.0 and r_50 < 1.0
    assert math.isclose(round(r_49, 4), 1.1290, abs_tol=1e-12)
    assert math.isclose(round(r_50, 4), 0.9777, abs_tol=1e-12)

    # (c) Estado K,V em T_novo = 65536 (BF16) vs MHA e vs tabela RoPE (FP32)
    gib = 1024 ** 3
    mib = 1024 ** 2
    kv_gqa_gib = (2 * L * n_kv * d_k * 2 * t_new) / gib
    kv_mha_gib = (2 * L * h * d_k * 2 * t_new) / gib
    rope_tab_mib = (2 * t_new * (d_k // 2) * 4) / mib
    assert math.isclose(kv_gqa_gib, 8.0, abs_tol=1e-12)
    assert math.isclose(kv_mha_gib, 32.0, abs_tol=1e-12)
    assert math.isclose(rope_tab_mib, 32.0, abs_tol=1e-12)
    assert math.isclose((kv_gqa_gib * 1024.0) / rope_tab_mib, 256.0, abs_tol=1e-12)

    # Traps para estado K,V GQA = 8.0 GiB:
    assert math.isclose(kv_mha_gib, 32.0, abs_tol=1e-12)  # MHA
    assert math.isclose(kv_gqa_gib / 2.0, 4.0, abs_tol=1e-12)  # faltou fator 2
    assert math.isclose(kv_gqa_gib * 2.0, 16.0, abs_tol=1e-12)  # usou FP32
    assert math.isclose(kv_gqa_gib / s, 1.0, abs_tol=1e-12)  # manteve T_treino

    return kv_gqa_gib


def verify_ex_05() -> None:
    """Ex 5: claim_eval sobre invariância de escala em bloco Pré-RMSNorm + GQA + SwiGLU."""
    x = np.array([1.0, 3.0], dtype=np.float64)
    c = 3.0
    # Cláusula 1: RMSNorm(c*x) == RMSNorm(x)
    assert np.allclose(rmsnorm(c * x), rmsnorm(x), atol=1e-12)

    # Cláusula 2: saída do bloco Pré-Norm muda direção sob x -> c*x (incluindo ramo FFN completo)
    delta = np.array([1.0, 0.0], dtype=np.float64)
    h_1 = x + delta          # [2, 3]
    h_c = c * x + delta      # [4, 9]
    assert not np.allclose(rmsnorm(h_1), rmsnorm(h_c))
    # Saída completa x^(l+1) = h + SwiGLU(RMSNorm_2(h)) com W_gate = W_up = W_down = I_2
    u_1 = rmsnorm(h_1)
    u_c = rmsnorm(h_c)
    x_next_1 = h_1 + silu(u_1) * u_1
    x_next_c = h_c + silu(u_c) * u_c
    assert not np.allclose(x_next_1, x_next_c)

    # Cláusula 3: SwiGLU sob gamma -> 2*gamma (u = [1, 1], W_gate = W_up = W_down = I_2)
    u = np.array([1.0, 1.0], dtype=np.float64)
    y_1 = silu(u) * u
    y_2 = silu(2.0 * u) * (2.0 * u)
    ratio = y_2[0] / y_1[0]
    assert math.isclose(round(float(y_1[0]), 4), 0.7311, abs_tol=1e-12)
    assert math.isclose(round(float(y_2[0]), 4), 3.5232, abs_tol=1e-12)
    assert math.isclose(round(float(ratio), 4), 4.8193, abs_tol=1e-12)
    assert not math.isclose(ratio, 2.0, abs_tol=1e-2)

    # Cláusula 3 (GQA completa): dobrar gamma_1 quadruplica escores pré-softmax e GQA(2u) != 2*GQA(u)
    X_gqa = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    V_gqa = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    s1 = (X_gqa @ X_gqa.T) / math.sqrt(2.0)
    s2 = ((2.0 * X_gqa) @ (2.0 * X_gqa).T) / math.sqrt(2.0)
    assert np.allclose(s2, 4.0 * s1, atol=1e-12)
    assert not np.allclose(softmax_stable(s1, axis=-1), softmax_stable(s2, axis=-1))
    gqa_1 = softmax_stable(s1, axis=-1) @ V_gqa
    gqa_2 = softmax_stable(s2, axis=-1) @ (2.0 * V_gqa)
    assert not np.allclose(gqa_2, 2.0 * gqa_1, atol=1e-2)


def verify_ex_06() -> None:
    """Ex 6: construção de circuito MHA causal de 2 cabeças em d=4, h=2, d_k=2."""
    X = np.array(
        [
            [2.0, 0.0, 2.0, 0.0],
            [4.0, 2.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    # Cabeça 1: média causal uniforme nos canais (0, 1) -> saída (0, 1)
    WQ1 = np.zeros((4, 2), dtype=np.float64)
    WK1 = np.zeros((4, 2), dtype=np.float64)
    WV1 = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=np.float64)
    WO1 = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)

    # Cabeça 2: atenção própria nos canais (2, 3) -> saída (2, 3)
    WQ2 = np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=np.float64)
    WK2 = np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=np.float64)
    WV2 = np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=np.float64)
    WO2 = np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)

    W_QK1 = WQ1 @ WK1.T
    W_OV1 = WV1 @ WO1
    W_QK2 = WQ2 @ WK2.T
    W_OV2 = WV2 @ WO2

    assert np.linalg.matrix_rank(W_QK1) == 0
    assert np.linalg.matrix_rank(W_OV1) == 2
    assert np.linalg.matrix_rank(W_QK2) == 2
    assert np.linalg.matrix_rank(W_OV2) == 2

    mask = np.array([[0.0, -np.inf], [0.0, 0.0]], dtype=np.float64)
    S1 = (X @ W_QK1 @ X.T) / math.sqrt(2.0) + mask
    P1 = softmax_stable(S1, axis=-1)
    assert np.allclose(P1, [[1.0, 0.0], [0.5, 0.5]], atol=1e-12)

    S2 = (X @ W_QK2 @ X.T) / math.sqrt(2.0) + mask
    # Em t=1 (linha 1): [0, 4/sqrt(2)] = [0, 2*sqrt(2)]
    assert math.isclose(S2[1, 0], 0.0, abs_tol=1e-12)
    assert math.isclose(S2[1, 1], 2.0 * math.sqrt(2.0), abs_tol=1e-12)
    P2 = softmax_stable(S2, axis=-1)
    p2_self = 1.0 / (1.0 + math.exp(-2.0 * math.sqrt(2.0)))
    assert math.isclose(P2[1, 1], p2_self, abs_tol=1e-12)
    assert math.isclose(round(p2_self, 4), 0.9442, abs_tol=1e-12)

    Y_sum = P1 @ X @ W_OV1 + P2 @ X @ W_OV2
    H1 = P1 @ (X @ WV1)
    H2 = P2 @ (X @ WV2)
    Y_concat = np.hstack([H1, H2]) @ np.vstack([WO1, WO2])
    assert np.allclose(Y_sum, Y_concat, atol=1e-12)
    assert np.allclose(Y_sum[0], [2.0, 0.0, 2.0, 0.0], atol=1e-12)
    assert np.allclose(Y_sum[1, :2], [3.0, 1.0], atol=1e-12)
    assert math.isclose(round(float(Y_sum[1, 2]), 4), 0.1116, abs_tol=1e-12)
    assert math.isclose(round(float(Y_sum[1, 3]), 4), 1.8884, abs_tol=1e-12)


def verify_ex_07() -> float:
    """Ex 7: reinvestimento de parâmetros GQA na SwiGLU e variante MoE 8x (top-2)."""
    d, h, d_k = 2048, 16, 128
    d_ff = 5632

    # (a) MHA + SwiGLU
    p_attn_mha = 4 * d * d
    p_ffn = 3 * d * d_ff
    p_norm = 2 * d
    n_bloco_mha = p_attn_mha + p_ffn + p_norm
    assert p_attn_mha == 16_777_216
    assert p_ffn == 34_603_008
    assert p_norm == 4_096
    assert n_bloco_mha == 51_384_320

    # (b) GQA (n_kv = 4) + reinvestimento exato em d_ff
    n_kv = 4
    p_attn_gqa = 2 * d * d + 2 * d * n_kv * d_k
    assert p_attn_gqa == 10_485_760
    freed = p_attn_mha - p_attn_gqa
    assert freed == 6_291_456
    assert freed == (3 * d * d) // 2

    delta_dff = freed // (3 * d)
    assert delta_dff == 1024
    assert freed % (3 * d) == 0
    d_ff_new = d_ff + delta_dff
    assert d_ff_new == 6656
    assert d_ff_new % 256 == 0
    assert p_attn_gqa + 3 * d * d_ff_new + p_norm == n_bloco_mha

    # (c) GQA (n_kv = 4) + MoE E=8, k=2 sobre d_ff = 5632
    E, k = 8, 2
    p_router = d * E
    assert p_router == 16_384
    n_bloco_moe_tot = p_attn_gqa + p_norm + p_router + E * p_ffn
    n_bloco_moe_act = p_attn_gqa + p_norm + p_router + k * p_ffn
    assert n_bloco_moe_tot == 287_330_304
    assert n_bloco_moe_act == 79_712_256
    ratio_moe = n_bloco_moe_tot / n_bloco_moe_act
    assert math.isclose(round(ratio_moe, 4), 3.6046, abs_tol=1e-12)

    # Traps para d_ff_new = 6656:
    assert d_ff + (freed // (2 * d)) == 7168  # dividiu por 2d (MLP) em vez de 3d (SwiGLU)
    assert delta_dff == 1024  # informou apenas o acréscimo
    assert d_ff + 2048 == 7680  # usou folga 3d^2 em vez de 1.5d^2
    assert d_ff + 512 == 6144  # metade da folga (só W_K ou só W_V)

    return float(d_ff_new)


def verify_ex_08() -> None:
    """Ex 8: auditoria (critique) de 3 falhas silenciosas no bloco Transformer."""
    # (I) RoPE em V quebra invariância sob translação +Delta
    v0 = np.array([1.0, 0.0], dtype=np.float64)
    delta = 1
    omega0 = 1.0
    o_m = rot2(0.0) @ v0
    o_m_shift = rot2(delta * omega0) @ v0
    assert not np.allclose(o_m, o_m_shift)
    assert np.allclose(o_m_shift, [math.cos(1.0), math.sin(1.0)], atol=1e-12)
    # Desperdício de rotações após repeat_interleave em Lumen-7B: (32 - 8)/32 = 75%
    assert math.isclose((32 - 8) / 32, 0.75, abs_tol=1e-12)

    # (II) masked_fill(future, 0.0) em T = 2 com S_{0,0} = -2
    s_bug = np.array([[-2.0, 0.0], [1.0, 2.0]], dtype=np.float64)
    p_bug = softmax_stable(s_bug, axis=-1)
    leak_prob = float(p_bug[0, 1])
    assert math.isclose(round(leak_prob, 4), 0.8808, abs_tol=1e-12)

    # Checa vazamento de gradiente com PyTorch autograd
    q_t = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64, requires_grad=True)
    k_t = torch.tensor([[[-2.0 * math.sqrt(2.0), 0.0], [1.0, 1.0]]], dtype=torch.float64, requires_grad=True)
    v_t = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64, requires_grad=True)
    scores_t = (q_t @ k_t.transpose(-2, -1)) / math.sqrt(2.0)
    future = torch.triu(torch.ones(2, 2, dtype=torch.bool), diagonal=1)
    scores_zero = scores_t.masked_fill(future, 0.0)
    out_zero = F.softmax(scores_zero, dim=-1) @ v_t
    out_zero[0, 0, :].sum().backward()
    assert v_t.grad is not None and math.isclose(
        float(v_t.grad[0, 1].abs().max().item()), leak_prob, abs_tol=1e-12
    )

    # (III) Switch MoE (k=1) com peso renormalizado => gradiente nulo em W_r
    logits_r = torch.tensor([[2.0, 0.5, -1.0, 0.1]], dtype=torch.float64, requires_grad=True)
    probs_r = F.softmax(logits_r, dim=-1)
    top1 = probs_r[:, :1]
    g_renorm = top1 / top1.sum(dim=-1, keepdim=True)
    y_renorm = (g_renorm * 5.0).sum()
    y_renorm.backward()
    assert logits_r.grad is not None and float(logits_r.grad.abs().max().item()) == 0.0

    # Omitir fator E em L_aux reduz mínimo uniforme de alpha para alpha/E
    E = 8
    alpha = 0.01
    l_with_e = alpha * E * sum((1.0 / E) ** 2 for _ in range(E))
    l_without_e = alpha * sum((1.0 / E) ** 2 for _ in range(E))
    assert math.isclose(l_with_e, alpha, abs_tol=1e-12)
    assert math.isclose(l_without_e, alpha / E, abs_tol=1e-12)


def verify_ex_09() -> float:
    """Ex 9: Jacobiano da RMSNorm, atenuação Pós-Norm (L=12) e saturação Pré-Norm sem RMSNorm final."""
    # (a) z = [2, 2, 2, 2] em R^4
    z = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    d = 4
    r = math.sqrt(float(np.mean(z ** 2)))
    assert math.isclose(r, 2.0, abs_tol=1e-12)

    J_analytic = (1.0 / r) * (np.eye(d) - np.outer(z, z) / float(np.dot(z, z)))
    # Verifica com PyTorch autograd
    z_t = torch.tensor(z, dtype=torch.float64, requires_grad=True)

    def rmsnorm_torch(v: torch.Tensor) -> torch.Tensor:
        return v / torch.sqrt(torch.mean(v ** 2))

    J_torch = torch.autograd.functional.jacobian(rmsnorm_torch, z_t).numpy()
    assert np.allclose(J_analytic, J_torch, atol=1e-12)

    eigvals = np.sort(np.linalg.eigvalsh(J_analytic))
    assert np.allclose(eigvals, [0.0, 0.5, 0.5, 0.5], atol=1e-12)
    assert math.isclose(float(np.linalg.norm(J_analytic, ord=2)), 0.5, abs_tol=1e-12)
    assert np.allclose(J_analytic @ z, np.zeros(d), atol=1e-12)

    # (c) Pós-Norm com L = 12 blocos (2L = 24 subcamadas) e RMS(z_l) = sqrt(2)
    L = 12
    atten = (1.0 / math.sqrt(2.0)) ** (2 * L)
    assert math.isclose(atten, 1.0 / 4096.0, rel_tol=1e-12)
    assert math.isclose(round(atten * 1e4, 4), 2.4414, abs_tol=1e-12)

    # (d) Pré-Norm sem RMSNorm final: RMS(x^(12)) = sqrt(1 + 2*12) = 5
    rms_final = math.sqrt(1 + 2 * L)
    assert math.isclose(rms_final, 5.0, abs_tol=1e-12)

    def j11(delta: float) -> float:
        p1 = 1.0 / (1.0 + math.exp(-delta))
        return p1 * (1.0 - p1)

    j11_base = j11(1.0)
    j11_amp = j11(5.0)
    ratio = j11_base / j11_amp
    assert math.isclose(round(j11_base, 6), 0.196612, abs_tol=1e-12)
    assert math.isclose(round(j11_amp, 6), 0.006648, abs_tol=1e-12)
    ratio_rounded = round(ratio, 2)
    assert math.isclose(ratio_rounded, 29.57, abs_tol=1e-12)

    # Traps para ratio = 29.57:
    # Trap 1: usar L = 12 subcamadas em vez de 2L = 24 => sqrt(13)
    ratio_l_only = j11_base / j11(math.sqrt(13.0))
    assert math.isclose(round(ratio_l_only, 2), 7.63, abs_tol=1e-12)
    # Trap 2: informar J_11(5) ou 1/J_11(5)
    assert math.isclose(round(1.0 / j11_amp, 2), 150.42, abs_tol=1e-12)
    # Trap 3: achar que o gradiente cai linearmente pelo fator RMS = 5
    assert math.isclose(rms_final, 5.0, abs_tol=1e-12)
    # Trap 4: esquecer x^(0) (usando sqrt(24) em vez de sqrt(25))
    ratio_no_x0 = j11_base / j11(math.sqrt(24.0))
    assert math.isclose(round(ratio_no_x0, 2), 26.77, abs_tol=1e-12)

    return ratio_rounded


def verify_ex_10() -> None:
    """Ex 10: claim_eval sobre deslocamento cíclico no RoPE e permutação pré-PE sinusoidal."""
    # Cláusula 1: RoPE não é invariante a deslocamento cíclico (m -> (m + 1) mod 3)
    T = 3
    omega0 = 1.0  # theta = 10000, i = 0
    q = np.array([1.0, 0.0], dtype=np.float64)
    k = np.array([1.0, 0.0], dtype=np.float64)
    # Par (m=0, n=2): diferença n - m = 2 => cos(2)
    s_orig = float((rot2(0 * omega0) @ q) @ (rot2(2 * omega0) @ k))
    # Após shift cíclico +1 mod 3: (m'=1, n'=0): diferença n' - m' = -1 => cos(-1) = cos(1)
    s_cyc = float((rot2(1 * omega0) @ q) @ (rot2(0 * omega0) @ k))
    assert math.isclose(s_orig, math.cos(2.0), abs_tol=1e-12)
    assert math.isclose(s_cyc, math.cos(1.0), abs_tol=1e-12)
    assert not math.isclose(s_orig, s_cyc, abs_tol=1e-2)

    # Cláusula 2: permutar E antes de somar PE != permutar (E + PE)
    E_mat = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    PE = np.array(
        [
            [math.sin(0.0), math.cos(0.0)],
            [math.sin(1.0), math.cos(1.0)],
        ],
        dtype=np.float64,
    )
    Pi = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    def attn_pure(X: np.ndarray) -> np.ndarray:
        return softmax_stable((X @ X.T) / math.sqrt(X.shape[1]), axis=-1) @ X

    # Equivariância na entrada já somada vale:
    assert np.allclose(attn_pure(Pi @ (E_mat + PE)), Pi @ attn_pure(E_mat + PE), atol=1e-12)
    # Mas permutar antes de somar PE quebra:
    out_perm_before = attn_pure((Pi @ E_mat) + PE)
    out_perm_after = Pi @ attn_pure(E_mat + PE)
    assert not np.allclose(out_perm_before, out_perm_after, atol=1e-2)


def verify_ex_11() -> float:
    """Ex 11: construção de cabeças detectoras de distância (d*=1 e d*=2) no mesmo grupo GQA com RoPE."""
    omega0 = math.pi / 4.0
    d_k = 2
    scale = math.sqrt(d_k)

    def build_q(r: float, d_star: int) -> np.ndarray:
        k_base = np.array([r, 0.0], dtype=np.float64)
        return rot2(-d_star * omega0) @ k_base

    # (a)–(b) Verificação de máximo estrito para todo 2 <= m <= 7 e empate periódico em m = 9 / m = 10
    r = 2.0
    k_base = np.array([r, 0.0], dtype=np.float64)
    q1 = build_q(r, 1)
    q2 = build_q(r, 2)
    assert np.allclose(q1, [math.sqrt(2.0), -math.sqrt(2.0)], atol=1e-12)
    assert np.allclose(q2, [0.0, -2.0], atol=1e-12)

    for m_pos in range(2, 8):
        K_m = np.vstack([rot2(n * omega0) @ k_base for n in range(m_pos + 1)])
        s1_m = ((rot2(m_pos * omega0) @ q1) @ K_m.T) / scale
        s2_m = ((rot2(m_pos * omega0) @ q2) @ K_m.T) / scale
        # Máximo estrito em n = m_pos - 1 (Cabeça 1) e n = m_pos - 2 (Cabeça 2)
        for n in range(m_pos + 1):
            if n != m_pos - 1:
                assert s1_m[m_pos - 1] > s1_m[n] + 1e-9
            if n != m_pos - 2:
                assert s2_m[m_pos - 2] > s2_m[n] + 1e-9

    # Confirma o empate periódico (período 2*pi/omega_0 = 8) em m = 9 (Cabeça 1) e m = 10 (Cabeça 2)
    K_10 = np.vstack([rot2(n * omega0) @ k_base for n in range(11)])
    s1_m9 = ((rot2(9 * omega0) @ q1) @ K_10[:10].T) / scale
    assert math.isclose(float(s1_m9[0]), float(s1_m9[8]), abs_tol=1e-12)
    s2_m10 = ((rot2(10 * omega0) @ q2) @ K_10.T) / scale
    assert math.isclose(float(s2_m10[0]), float(s2_m10[8]), abs_tol=1e-12)

    m = 2
    K_rot = K_10[:3]
    s1 = ((rot2(m * omega0) @ q1) @ K_rot.T) / scale
    s2 = ((rot2(m * omega0) @ q2) @ K_rot.T) / scale
    assert np.allclose(s1, [2.0, 2.0 * math.sqrt(2.0), 2.0], atol=1e-12)
    assert np.allclose(s2, [2.0 * math.sqrt(2.0), 2.0, 0.0], atol=1e-12)

    p1 = softmax_stable(s1)
    p2 = softmax_stable(s2)
    assert np.argmax(p1) == 1  # distância 1 (n=1)
    assert np.argmax(p2) == 0  # distância 2 (n=0)
    assert math.isclose(round(float(p1[1]), 4), 0.5338, abs_tol=1e-12)
    assert math.isclose(round(float(p2[0]), 4), 0.6685, abs_tol=1e-12)

    # (c) Valor mínimo de r para P^{(1)}_{2,1} >= 0.90
    # 1 / (1 + 2 * exp(-r^2 * (1/sqrt(2) - 1/2))) = 0.90
    # => exp(r^2 * (sqrt(2) - 1)/2) = 18 => r^2 = 2*(sqrt(2) + 1)*ln(18)
    r_min = math.sqrt(2.0 * (math.sqrt(2.0) + 1.0) * math.log(18.0))
    r_min_rounded = round(r_min, 4)
    assert math.isclose(r_min_rounded, 3.7358, abs_tol=1e-12)

    # Confirmação direta da probabilidade no ponto r_min
    q1_min = build_q(r_min, 1)
    k_min = np.array([r_min, 0.0], dtype=np.float64)
    K_min_rot = np.vstack([rot2(n * omega0) @ k_min for n in range(3)])
    s1_min = ((rot2(m * omega0) @ q1_min) @ K_min_rot.T) / scale
    p1_min = softmax_stable(s1_min)
    assert math.isclose(float(p1_min[1]), 0.90, abs_tol=1e-12)

    # Traps para r_min = 3.7358:
    # Trap 1: informar r^2 = 13.9559 em vez de r
    assert math.isclose(round(r_min ** 2, 4), 13.9559, abs_tol=1e-12)
    # Trap 2: esquecer o fator 2 (duas chaves competidoras n=0 e n=2) -> ln(9)
    r_one_comp = math.sqrt(2.0 * (math.sqrt(2.0) + 1.0) * math.log(9.0))
    assert math.isclose(round(r_one_comp, 4), 3.2572, abs_tol=1e-12)
    # Trap 3: esquecer o divisor sqrt(2) da SDPA -> r^2 * (1 - 1/sqrt(2)) = ln(18)
    r_no_scale = math.sqrt(math.log(18.0) / (1.0 - 1.0 / math.sqrt(2.0)))
    assert math.isclose(round(r_no_scale, 4), 3.1414, abs_tol=1e-12)

    return r_min_rounded


def verify_ex_12() -> float:
    """Ex 12: dinâmica do roteamento MoE (E=8, k=2, N_tok=960), L_aux e token dropping."""
    E, k = 8, 2
    n_tok = 960
    alpha = 0.01

    # (a) Despachos e equilíbrio uniforme
    total_dispatches = k * n_tok
    assert total_dispatches == 1920
    per_exp_unif = total_dispatches // E
    assert per_exp_unif == 240
    l_aux_unif = alpha * E * sum((1.0 / E) ** 2 for _ in range(E))
    assert math.isclose(l_aux_unif, 0.01, abs_tol=1e-12)

    # (b) Desequilíbrio: f = [0.35, 0.35, 0.05*6], P = [0.30, 0.30, (1/15)*6]
    f = np.array([0.35, 0.35] + [0.05] * 6, dtype=np.float64)
    P = np.array([0.30, 0.30] + [1.0 / 15.0] * 6, dtype=np.float64)
    assert math.isclose(float(np.sum(f)), 1.0, abs_tol=1e-12)
    assert math.isclose(float(np.sum(P)), 1.0, abs_tol=1e-12)
    dot_fp = float(np.dot(f, P))
    assert math.isclose(dot_fp, 0.23, abs_tol=1e-12)
    l_aux_imb = alpha * E * dot_fp
    assert math.isclose(l_aux_imb, 0.0184, abs_tol=1e-12)
    assert math.isclose(l_aux_imb / l_aux_unif, 1.84, abs_tol=1e-12)

    # (c) Gradiente dL_aux / dP_e = alpha * E * f_e
    grad_p = alpha * E * f
    assert math.isclose(grad_p[0], 0.028, abs_tol=1e-12)
    assert math.isclose(grad_p[2], 0.004, abs_tol=1e-12)
    assert math.isclose(grad_p[0] / grad_p[2], 7.0, abs_tol=1e-12)

    # (d) Capacidade C_cap = 1.25 * 240 = 300; excessos nos especialistas 1 e 2
    gamma = 1.25
    c_cap = int(round(gamma * per_exp_unif))
    assert c_cap == 300
    counts = np.round(f * total_dispatches).astype(int)
    assert list(counts) == [672, 672, 96, 96, 96, 96, 96, 96]
    dropped_per_overloaded = int(counts[0] - c_cap)
    assert dropped_per_overloaded == 372
    total_dropped = int(np.sum(np.maximum(0, counts - c_cap)))
    assert total_dropped == 744

    # Traps para L_aux = 0.0184:
    assert math.isclose(alpha * dot_fp, 0.0023, abs_tol=1e-12)  # omitiu fator E
    assert math.isclose(alpha * E * float(np.dot(f, f)), 0.0208, abs_tol=1e-12)  # usou f^2 em vez de f*P
    assert math.isclose(alpha * E * float(np.dot(P, P)), 0.01653333, rel_tol=1e-5)  # usou P^2 em vez de f*P
    assert math.isclose(alpha * E * (2 * 0.35 * 0.30), 0.0168, abs_tol=1e-12)  # ignorou os 6 especialistas

    return round(l_aux_imb, 4)


def verify_ex_13() -> None:
    """Ex 13: fronteira (claim_eval): posto de saída em MQA/GQA (posto cheio d) e NTK vs O(T^2)."""
    # Parte (I): MQA com T=3, d=3, h=3, n_kv=1, d_k=1 atingindo saída de posto 3 = d > n_kv*d_k = 1
    T, d, h, d_k = 3, 3, 3, 1
    X = np.eye(3, dtype=np.float64)
    W_K = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    W_V = np.array([[1.0], [2.0], [4.0]], dtype=np.float64)
    K = X @ W_K
    V = X @ W_V

    W_Q_list = [
        np.array([[0.0], [0.0], [0.0]], dtype=np.float64),
        np.array([[0.0], [4.0], [0.0]], dtype=np.float64),
        np.array([[0.0], [0.0], [4.0]], dtype=np.float64),
    ]
    W_O_list = [np.eye(1, 3, k=i, dtype=np.float64) for i in range(h)]

    mask = np.triu(np.full((T, T), -np.inf), k=1)
    Y = np.zeros((T, d), dtype=np.float64)
    for i in range(h):
        Q_i = X @ W_Q_list[i]
        P_i = softmax_stable((Q_i @ K.T) / math.sqrt(d_k) + mask, axis=-1)
        Y += (P_i @ V) @ W_O_list[i]

    assert np.allclose(Y[0], [1.0, 1.0, 1.0], atol=1e-12)
    assert math.isclose(Y[1, 0], 1.5, abs_tol=1e-12)
    assert math.isclose(round(float(Y[1, 1]), 4), 1.9820, abs_tol=1e-12)
    assert math.isclose(Y[1, 2], 1.5, abs_tol=1e-12)
    assert math.isclose(Y[2, 0], 7.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(Y[2, 1], 7.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(round(float(Y[2, 2]), 4), 3.9631, abs_tol=1e-12)

    det_Y = float(np.linalg.det(Y))
    assert math.isclose(round(det_Y, 4), 0.7855, abs_tol=1e-12)
    assert int(np.linalg.matrix_rank(Y)) == 3

    # Sob a restrição P^(1) = P^(2) = P^(3) = P, o posto colapsa para 1:
    P_same = softmax_stable((X @ W_Q_list[0] @ K.T) + mask, axis=-1)
    Y_same = sum((P_same @ V) @ W_O_list[i] for i in range(h))
    assert int(np.linalg.matrix_rank(Y_same)) == 1

    # Parte (II): NTK mantém ortogonalidade (variância 1), mas memória (S,P) cresce s^2 = 16x
    theta_p = 10_000.0 * (4.0 ** (128.0 / 126.0))
    R_m = torch.tensor(rope_matrix(17, d_k=16, theta=theta_p), dtype=torch.float64)
    R_n = torch.tensor(rope_matrix(5, d_k=16, theta=theta_p), dtype=torch.float64)
    R_diff = torch.tensor(rope_matrix(5 - 17, d_k=16, theta=theta_p), dtype=torch.float64)
    assert torch.allclose(R_m.T @ R_m, torch.eye(16, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(R_m.T @ R_n, R_diff, atol=1e-12)
    assert (4 * 8192) ** 2 // (8192 ** 2) == 16


def verify_ex_14() -> float:
    """Ex 14: síntese ponta a ponta da Parte II — projeto do Lumen-Mid-MoE."""
    L = 24
    d = 2048
    h = 16
    n_kv = 4
    d_ff = 5632
    V_size = 32_768
    E = 8
    k = 2
    theta = 10_000.0
    t_train = 4096
    s = 4
    t_new = t_train * s
    b = 2  # BF16
    mib = 1024 ** 2
    gib = 1024 ** 3

    assert t_new == 16_384

    # (a) Atenção, escala, cruzamento T* e memória (S, P) de h=16 cabeças em 1 camada
    d_k = d // h
    assert d_k == 128
    assert math.isclose(1.0 / math.sqrt(d_k), 0.08838835, rel_tol=1e-6)
    t_star = (3 * d) // 2
    assert t_star == 3072
    mem_sp_one_head_gib = (2 * 1 * (t_new ** 2) * b) / gib
    assert math.isclose(mem_sp_one_head_gib, 1.0, abs_tol=1e-12)
    mem_sp_layer_gib = h * mem_sp_one_head_gib
    assert math.isclose(mem_sp_layer_gib, 16.0, abs_tol=1e-12)

    # (b) Base NTK-aware (s=4), período máximo lambda'_63 e estado K,V em T_novo = 16384
    theta_p = theta * (s ** (d_k / (d_k - 2)))
    assert round(theta_p) == 40_890
    lam_63_orig = 2.0 * math.pi * (theta ** (2.0 * 63 / d_k))
    lam_63_new = 2.0 * math.pi * (theta_p ** (2.0 * 63 / d_k))
    assert math.isclose(lam_63_new, 4.0 * lam_63_orig, rel_tol=1e-12)
    assert math.isclose(round(lam_63_new, 1), 217_640.6, abs_tol=0.1)

    kv_seq_mib = (2 * L * n_kv * d_k * b * t_new) / mib
    assert math.isclose(kv_seq_mib, 768.0, abs_tol=1e-12)

    # (c) Anatomia paramétrica completa (untied)
    p_we_wu = 2 * V_size * d
    assert p_we_wu == 134_217_728
    p_gqa = 2 * d * d + 2 * d * n_kv * d_k
    assert p_gqa == 10_485_760
    p_norms_blk = 2 * d
    assert p_norms_blk == 4_096
    p_router = d * E
    assert p_router == 16_384
    p_swiglu = 3 * d * d_ff
    assert p_swiglu == 34_603_008

    n_blk_tot = p_gqa + p_norms_blk + p_router + E * p_swiglu
    n_blk_act = p_gqa + p_norms_blk + p_router + k * p_swiglu
    assert n_blk_tot == 287_330_304
    assert n_blk_act == 79_712_256

    p_norm_f = d
    n_tot = p_we_wu + L * n_blk_tot + p_norm_f
    n_act = p_we_wu + L * n_blk_act + p_norm_f
    assert n_tot == 7_030_147_072
    assert n_act == 2_047_313_920

    ratio = n_tot / n_act
    ratio_rounded = round(ratio, 3)
    assert math.isclose(ratio_rounded, 3.434, abs_tol=1e-12)

    # (d) Colapso MoE top-2 (f1=f2=0.5, P1=P2=0.5) e VRAM de pesos em BF16
    alpha = 0.01
    l_aux_col = alpha * E * (0.5 * 0.5 + 0.5 * 0.5)
    assert math.isclose(l_aux_col, 0.04, abs_tol=1e-12)
    vram_weights_gib = (n_tot * b) / gib
    assert math.isclose(round(vram_weights_gib, 2), 13.09, abs_tol=1e-12)

    # Traps para ratio = 3.434:
    # Trap 1: razão bruta E/k = 4.0 (ignorando GQA, W_E, W_U)
    assert math.isclose(E / k, 4.0, abs_tol=1e-12)
    # Trap 2: razão por bloco ignorando W_E e W_U (3.605)
    assert math.isclose(round(n_blk_tot / n_blk_act, 3), 3.605, abs_tol=1e-12)
    # Trap 3: supor weight tying (W_U = W_E^T)
    n_tot_tied = n_tot - V_size * d
    n_act_tied = n_act - V_size * d
    assert math.isclose(round(n_tot_tied / n_act_tied, 3), 3.516, abs_tol=1e-12)
    # Trap 4: usar MHA em vez de GQA na razão
    delta_mha = (4 * d * d) - p_gqa
    ratio_mha = (n_tot + L * delta_mha) / (n_act + L * delta_mha)
    assert math.isclose(round(ratio_mha, 3), 3.267, abs_tol=1e-12)

    return ratio_rounded


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-02.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                assert abs(got - expected) <= 1e-9, (
                    f"{bid}: expected {expected}, got {got}"
                )
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, (
                    f"{bid}: expected {expected}, got {got}"
                )
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    ex01_saved_mib = verify_ex_01()
    ex02_norm = verify_ex_02()
    ex03_o2_rope = verify_ex_03()
    ex04_kv_gib = verify_ex_04()
    verify_ex_05()
    verify_ex_06()
    ex07_dff_new = verify_ex_07()
    verify_ex_08()
    ex09_ratio = verify_ex_09()
    verify_ex_10()
    ex11_r_min = verify_ex_11()
    ex12_l_aux = verify_ex_12()
    verify_ex_13()
    ex14_ratio = verify_ex_14()

    validate_env_numeric_checks(
        {
            "pratica-parte-02-ex-01": ex01_saved_mib,
            "pratica-parte-02-ex-02": ex02_norm,
            "pratica-parte-02-ex-03": ex03_o2_rope,
            "pratica-parte-02-ex-04": ex04_kv_gib,
            "pratica-parte-02-ex-07": ex07_dff_new,
            "pratica-parte-02-ex-09": ex09_ratio,
            "pratica-parte-02-ex-11": ex11_r_min,
            "pratica-parte-02-ex-12": ex12_l_aux,
            "pratica-parte-02-ex-14": ex14_ratio,
        }
    )
    print("pratica_parte_02_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
