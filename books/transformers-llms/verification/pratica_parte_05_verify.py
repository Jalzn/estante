from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

# Constantes binárias e decimais (cap16–cap19)
KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3
H100_PEAK_FLOPS = 989.0e12      # 989 TFLOP/s em BF16
H100_BW_BYTES_S = 3.35e12       # 3,35 TB/s HBM3
H100_RIDGE = H100_PEAK_FLOPS / H100_BW_BYTES_S  # ~295.2239 FLOP/byte

# Lumen-7B (GQA congelada, cap16–cap19)
LUMEN_7B_L = 32
LUMEN_7B_D = 4_096
LUMEN_7B_H = 32
LUMEN_7B_NKV = 8
LUMEN_7B_DK = 128
LUMEN_7B_PSI = 5_939_400_704
LUMEN_7B_PSI_LIN = 5_670_699_008
LUMEN_7B_PSI_EMB_NORM = 268_701_696

# Lumen-70B (GQA congelada, cap16–cap19)
LUMEN_70B_L = 80
LUMEN_70B_D = 8_192
LUMEN_70B_H = 64
LUMEN_70B_NKV = 8
LUMEN_70B_DK = 128
LUMEN_70B_PSI = 68_989_231_104
LUMEN_70B_PSI_LIN = 68_451_041_280
LUMEN_70B_PSI_EMB_NORM = 538_189_824


def softmax_tau(logits: np.ndarray, tau: float) -> np.ndarray:
    scaled = logits / tau
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def entropy_nats(probs: np.ndarray) -> float:
    p = probs[probs > 0.0]
    return float(-np.sum(p * np.log(p)))


def dH_dtau(logits: np.ndarray, tau: float) -> float:
    p = softmax_tau(logits, tau)
    mean_z = float(np.sum(p * logits))
    var_z = float(np.sum(p * (logits - mean_z) ** 2))
    return var_z / (tau ** 3)


def min_p_support(probs: np.ndarray, p_min: float) -> np.ndarray:
    return probs >= p_min * float(np.max(probs))


def top_p_support_size(probs: np.ndarray, top_p: float) -> int:
    sp = np.sort(probs)[::-1]
    cs = np.cumsum(sp)
    idx = int(np.searchsorted(cs, top_p, side="left"))
    return min(idx + 1, len(probs))


def kv_bytes_per_token(L: int, n_kv: int, d_k: int, bits_per_elem: float) -> float:
    return 2.0 * L * n_kv * d_k * (bits_per_elem / 8.0)


def speculative_speedup(alpha: float, gamma: int, c: float) -> float:
    if abs(1.0 - alpha) < 1e-12:
        expected_tokens = float(gamma + 1)
    else:
        expected_tokens = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)
    return expected_tokens / (gamma * c + 1.0)


def welch_bound(F_num: int, d: int) -> float:
    return math.sqrt((F_num - d) / (d * (F_num - 1)))


def verify_ex_01() -> float:
    """Ex 1 (D1, apply, cap16+cap19): temperatura em min-p, dH/dtau e ECE."""
    z = np.array([3.0, 1.5, 0.0, -1.5], dtype=np.float64)

    # (a) p(1.0), p(1.5), dH/dtau em tau=1.5 e suportes min-p (0.10) vs top-p (0.90)
    p1 = softmax_tau(z, 1.0)
    p15 = softmax_tau(z, 1.5)
    h1 = entropy_nats(p1)
    h15 = entropy_nats(p15)
    dh_15 = dH_dtau(z, 1.5)

    # Conferir derivada por diferenças finitas
    eps = 1e-6
    dh_fd = (entropy_nats(softmax_tau(z, 1.5 + eps)) - entropy_nats(softmax_tau(z, 1.5 - eps))) / (2.0 * eps)
    assert math.isclose(dh_15, dh_fd, rel_tol=1e-7)
    assert h15 > h1

    # Suportes min-p (0.10) e top-p (0.90)
    minp_1 = int(np.sum(min_p_support(p1, 0.10)))     # exp(-1.5) = 0.2231 >= 0.10; exp(-3.0) = 0.0498 < 0.10 -> 2
    minp_15 = int(np.sum(min_p_support(p15, 0.10)))   # exp(-1.0) = 0.3679 >= 0.10; exp(-2.0) = 0.1353 >= 0.10; exp(-3.0)=0.0498 -> 3
    topp_1 = top_p_support_size(p1, 0.90)             # p1[0]=0.7788, p1[0]+p1[1]=0.9526 -> 2
    topp_15 = top_p_support_size(p15, 0.90)           # p15[0]=0.6439, +p15[1]=0.8808, +p15[2]=0.9679 -> 3
    assert minp_1 == 2 and minp_15 == 3
    assert topp_1 == 2 and topp_15 == 3
    assert math.isclose(round(float(p1[0]), 4), 0.7788, abs_tol=1e-12)
    assert math.isclose(round(float(p15[0]), 4), 0.6439, abs_tol=1e-12)
    assert math.isclose(round(dh_15, 4), 0.4111, abs_tol=1e-12)

    # (b) ECE antes e depois do temperature scaling (tau = 1.5)
    n = 100
    w1, w2 = 60 / n, 40 / n
    acc1, acc2 = 45 / 60, 26 / 40  # 0.75, 0.65
    conf1_before, conf2_before = 0.90, 0.70
    conf1_after, conf2_after = 0.78, 0.62

    ece_before = w1 * abs(acc1 - conf1_before) + w2 * abs(acc2 - conf2_before)  # 0.6*0.15 + 0.4*0.05 = 0.11
    ece_after = w1 * abs(acc1 - conf1_after) + w2 * abs(acc2 - conf2_after)     # 0.6*0.03 + 0.4*0.03 = 0.03
    delta_ece = ece_before - ece_after                                           # 0.08
    rel_drop = delta_ece / ece_before                                            # 8/11 ~ 72.73%

    assert math.isclose(ece_before, 0.11, abs_tol=1e-12)
    assert math.isclose(ece_after, 0.03, abs_tol=1e-12)
    assert math.isclose(delta_ece, 0.08, abs_tol=1e-12)
    assert math.isclose(round(rel_drop * 100.0, 2), 72.73, abs_tol=1e-12)

    # Traps para delta_ece = 0.08:
    # 1) Cancelou sinais em ece_after: w1*(0.78-0.75) + w2*(0.62-0.65) = 0.006 -> delta = 0.104
    ece_after_signed = abs(w1 * (conf1_after - acc1) + w2 * (conf2_after - acc2))
    assert math.isclose(ece_before - ece_after_signed, 0.104, abs_tol=1e-12)
    # 2) Média simples sem ponderar por |B_m|/n: before=(0.15+0.05)/2=0.10, after=(0.03+0.03)/2=0.03 -> 0.07
    ece_before_unw = 0.5 * (abs(acc1 - conf1_before) + abs(acc2 - conf2_before))
    ece_after_unw = 0.5 * (abs(acc1 - conf1_after) + abs(acc2 - conf2_after))
    assert math.isclose(ece_before_unw - ece_after_unw, 0.07, abs_tol=1e-12)
    # 3) Informou ECE_depois (0.03) em vez da redução
    assert math.isclose(ece_after, 0.03, abs_tol=1e-12)
    # 4) Informou ECE_antes (0.11) em vez da redução
    assert math.isclose(ece_before, 0.11, abs_tol=1e-12)

    return round(delta_ece, 4)


def verify_ex_02() -> float:
    """Ex 2 (D1, apply, cap16+cap17+cap18): KV cache contíguo vs PagedAttention vs INT4 afim no Lumen-7B."""
    pool_bytes = 32 * GIB
    t_max = 8_192
    t_real = 1_024
    b_block = 16

    # (a) BF16 (16 bits/elem)
    kv_tok_bf16 = kv_bytes_per_token(LUMEN_7B_L, LUMEN_7B_NKV, LUMEN_7B_DK, 16.0)
    assert kv_tok_bf16 == 128 * KIB
    n_contig_bf16 = int(pool_bytes // (kv_tok_bf16 * t_max))
    blocks_per_seq = math.ceil(t_real / b_block)
    block_bytes_bf16 = b_block * kv_tok_bf16
    assert blocks_per_seq == 64
    assert block_bytes_bf16 == 2 * MIB
    n_paged_bf16 = int(pool_bytes // (blocks_per_seq * block_bytes_bf16))
    assert n_contig_bf16 == 32
    assert n_paged_bf16 == 256

    # (b) INT4 afim (g = 128, b_s = 16, b_z = 16 -> 4.25 bits/elem)
    b_ef_int4_afim = 4.0 + (16.0 + 16.0) / 128.0
    assert math.isclose(b_ef_int4_afim, 4.25, abs_tol=1e-12)
    kv_tok_int4 = kv_bytes_per_token(LUMEN_7B_L, LUMEN_7B_NKV, LUMEN_7B_DK, b_ef_int4_afim)
    assert kv_tok_int4 == 34 * KIB
    block_bytes_int4 = b_block * kv_tok_int4
    assert block_bytes_int4 == 544 * KIB
    seq_bytes_int4 = blocks_per_seq * block_bytes_int4
    assert seq_bytes_int4 == 34 * MIB
    b_max_int4 = int(pool_bytes // seq_bytes_int4)
    assert b_max_int4 == 963

    # (c) Fator total de multiplicação sobre contíguo BF16
    factor = b_max_int4 / n_contig_bf16  # 963 / 32 = 30.09375
    assert math.isclose(factor, 30.09375, abs_tol=1e-12)

    # Traps para b_max_int4 = 963:
    # 1) Usou 4.0 bits puros (sem metadados): 32 KiB/tok -> 32 MiB/seq -> 1024
    assert int(pool_bytes // (blocks_per_seq * b_block * kv_bytes_per_token(LUMEN_7B_L, LUMEN_7B_NKV, LUMEN_7B_DK, 4.0))) == 1024
    # 2) Usou 4.125 bits (simétrico, omitiu b_z): 33 KiB/tok -> 33 MiB/seq -> floor(32768/33) = 992
    assert int(pool_bytes // (blocks_per_seq * b_block * kv_bytes_per_token(LUMEN_7B_L, LUMEN_7B_NKV, LUMEN_7B_DK, 4.125))) == 992
    # 3) Arredondou para cima em vez de piso: ceil(32768/34) = 964
    assert math.ceil(pool_bytes / seq_bytes_int4) == 964
    # 4) Manteve BF16 paginado (256)
    assert n_paged_bf16 == 256

    return float(b_max_int4)


def verify_ex_03() -> float:
    """Ex 3 (D2, variation_chain, cap16+cap17+cap18): roofline Lumen-7B + W4A16 + especulativa + chunked prefill."""
    T = 4_096
    kv_seq_bf16_bytes = kv_bytes_per_token(LUMEN_7B_L, LUMEN_7B_NKV, LUMEN_7B_DK, 16.0) * T  # 0.5 GiB
    assert kv_seq_bf16_bytes == 0.5 * GIB

    # (a) B = 1 em BF16
    w_bf16_bytes = 2.0 * LUMEN_7B_PSI
    traffic_bf16 = w_bf16_bytes + kv_seq_bf16_bytes
    tpot_bf16_ms = (traffic_bf16 / H100_BW_BYTES_S) * 1e3
    i_bf16 = (2.0 * LUMEN_7B_PSI) / traffic_bf16
    assert math.isclose(round(tpot_bf16_ms, 3), 3.706, abs_tol=1e-12)
    assert math.isclose(round(i_bf16, 2), 0.96, abs_tol=1e-12)

    # (b) W4A16 simétrico (g=128, 4.125 bits) nas lineares + embeddings/normas em BF16; KV cache em BF16
    b_ef_w4 = 4.0 + 16.0 / 128.0  # 4.125 bits
    w_w4_bytes = LUMEN_7B_PSI_LIN * (b_ef_w4 / 8.0) + LUMEN_7B_PSI_EMB_NORM * 2.0
    w_w4_gib = w_w4_bytes / GIB
    traffic_w4 = w_w4_bytes + kv_seq_bf16_bytes
    tpot_w4_ms = (traffic_w4 / H100_BW_BYTES_S) * 1e3
    s_quant = tpot_bf16_ms / tpot_w4_ms
    i_w4_b1 = (2.0 * LUMEN_7B_PSI) / traffic_w4
    assert math.isclose(round(w_w4_gib, 4), 3.2236, abs_tol=1e-12)
    assert math.isclose(round(tpot_w4_ms, 3), 1.194, abs_tol=1e-12)
    assert math.isclose(round(s_quant, 2), 3.11, abs_tol=1e-12)
    assert math.isclose(round(i_w4_b1, 2), 2.97, abs_tol=1e-12)

    # (c) Acoplando decodificação especulativa (alpha=0.80, gamma=4, c=0.05)
    alpha, gamma, c = 0.80, 4, 0.05
    e_toks = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)  # 3.3616
    s_spec = speculative_speedup(alpha, gamma, c)          # 3.3616 / 1.20 = 2.801333...
    tpot_eff_ms = tpot_w4_ms / s_spec
    tpot_eff_rounded = round(tpot_eff_ms, 3)
    # Checar que 1 + gamma = 5 tokens em W4A16 fica muito abaixo de I* = 295.2
    i_w4_verify = (2.0 * LUMEN_7B_PSI * (gamma + 1)) / traffic_w4
    assert i_w4_verify < 20.0 and i_w4_verify < H100_RIDGE
    assert math.isclose(round(e_toks, 4), 3.3616, abs_tol=1e-12)
    assert math.isclose(round(s_spec, 4), 2.8013, abs_tol=1e-12)
    assert math.isclose(tpot_eff_rounded, 0.426, abs_tol=1e-12)

    # (d) Chunked prefill: C_iter = 512, B_dec = 64 -> sobram 448 tokens/iter para prompt de 4096
    c_iter, b_dec, t_prompt = 512, 64, 4_096
    chunk_prefill = c_iter - b_dec  # 448
    n_iters = math.ceil(t_prompt / chunk_prefill)  # ceil(4096/448) = 10
    assert chunk_prefill == 448
    assert n_iters == 10
    # Intensidade de C_iter = 512 sobre pesos W4A16 + cache: já acima do joelho I* ~ 295.2 para pesos!
    i_chunk_weights = (2.0 * LUMEN_7B_PSI * c_iter) / w_w4_bytes
    assert i_chunk_weights > H100_RIDGE

    # Traps para tpot_eff_rounded = 0.426 ms:
    # 1) Omitiu KV cache (0.5 GiB) no tráfego W4A16 -> (w_w4_bytes/BW*1e3)/s_spec = 0.369 ms
    assert math.isclose(round((w_w4_bytes / H100_BW_BYTES_S * 1e3) / s_spec, 3), 0.369, abs_tol=1e-12)
    # 2) Dividiu apenas por E[#tokens] = 3.3616 sem (gamma*c + 1) -> 0.355 ms
    assert math.isclose(round(tpot_w4_ms / e_toks, 3), 0.355, abs_tol=1e-12)
    # 3) Aplicou especulativa sobre BF16 em vez de W4A16 -> 1.323 ms
    assert math.isclose(round(tpot_bf16_ms / s_spec, 3), 1.323, abs_tol=1e-12)
    # 4) Misturou GiB com GB no tráfego W4A16 -> ((w_w4_gib + 0.5)/3.35) / s_spec = 0.397 ms
    assert math.isclose(round(((w_w4_gib + 0.5) / 3.35) / s_spec, 3), 0.397, abs_tol=1e-12)

    return tpot_eff_rounded


def verify_ex_04() -> float:
    """Ex 4 (D2, apply, cap18+cap19): SmoothQuant sob outlier 64x e impacto no Logit Lens."""
    a = np.array([64.0, 1.0, 1.0, 1.0], dtype=np.float64)
    w = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    qmax = 127

    # (a) W8A8 ingênuo
    s_x = float(np.max(a)) / qmax       # 64/127 ~ 0.503937
    var_x = (s_x ** 2) / 12.0           # ~ 0.021163
    half_step = s_x / 2.0               # 32/127 ~ 0.251969
    assert math.isclose(s_x, 64.0 / 127.0, abs_tol=1e-12)
    assert math.isclose(round(s_x, 4), 0.5039, abs_tol=1e-12)
    assert math.isclose(round(var_x, 5), 0.02116, abs_tol=1e-12)
    assert math.isclose(round(half_step, 4), 0.2520, abs_tol=1e-12)

    # (b) SmoothQuant com alpha = 0.5
    alpha = 0.5
    s_sq = (a ** alpha) / (w ** (1.0 - alpha))  # [16, 2, 2, 2]
    a_tilde = a / s_sq                          # [4, 0.5, 0.5, 0.5]
    w_tilde = w * s_sq                          # [4, 0.5, 0.5, 0.5]
    assert np.allclose(s_sq, [16.0, 2.0, 2.0, 2.0])
    assert np.allclose(a_tilde, [4.0, 0.5, 0.5, 0.5])
    assert np.allclose(w_tilde, [4.0, 0.5, 0.5, 0.5])

    s_x_tilde = float(np.max(a_tilde)) / qmax   # 4/127 ~ 0.031496
    # Passo equivalente na escala original para um canal normal (s_j = 2): s_eff = s_j * s_x_tilde = 8/127
    s_eff_normal = s_sq[1] * s_x_tilde          # 8/127 (redução de 8x na amplitude -> 64x na variância!)
    assert math.isclose(s_x / s_eff_normal, 8.0, abs_tol=1e-12)
    assert math.isclose((s_x / s_eff_normal) ** 2, 64.0, abs_tol=1e-12)
    assert math.isclose(round(s_x_tilde, 5), 0.03150, abs_tol=1e-12)
    # Níveis disponíveis para canais normais: 1/(64/127)=1.984 -> 0.5/(4/127)=15.875 (8x mais níveis)
    assert math.isclose((a_tilde[1] / s_x_tilde) / (a[1] / s_x), 8.0, abs_tol=1e-12)

    # (c) Propagação para o Logit Lens:
    # Sem SmoothQuant, ativação x_2 = 0.24 < 0.2520 zera (erro -0.24). Com W_U[:, 1] amplificando por 4.0,
    # o logit do token alvo cai de z_1 = 2.00 para z_1' = 2.00 - 4.0*0.24 = 1.04, frente a z_2 = 1.00 e z_3 = 0.50.
    x2_val = 0.24
    x2_q_naive = np.round(x2_val / s_x) * s_x       # 0.0
    x2_q_sq = (np.round((x2_val / s_sq[1]) / s_x_tilde) * s_x_tilde) * s_sq[1]  # round(0.12 / (4/127)) = round(3.81)=4 -> 4*(8/127) = 32/127 = 0.251969
    assert x2_q_naive == 0.0
    assert math.isclose(x2_q_sq, 32.0 / 127.0, abs_tol=1e-12)

    gain = 4.0
    z_clean = np.array([2.00, 1.00, 0.50], dtype=np.float64)
    z_naive = np.array([2.00 - gain * (x2_val - x2_q_naive), 1.00, 0.50], dtype=np.float64)  # [1.04, 1.00, 0.50]
    p_clean = softmax_tau(z_clean, 1.0)
    p_naive = softmax_tau(z_naive, 1.0)
    drop_p1 = float(p_clean[0] - p_naive[0])
    drop_rounded = round(drop_p1, 4)

    assert math.isclose(round(float(p_clean[0]), 4), 0.6285, abs_tol=1e-12)
    assert math.isclose(round(float(p_naive[0]), 4), 0.3932, abs_tol=1e-12)
    assert math.isclose(drop_rounded, 0.2354, abs_tol=1e-12)

    # Com SmoothQuant, o erro de x2 é +0.01197 -> z_1_sq = 2.0479 -> p_sq[0] = 0.6396 (erro de apenas +0.0111)
    z_sq = np.array([2.00 - gain * (x2_val - x2_q_sq), 1.00, 0.50], dtype=np.float64)
    p_sq = softmax_tau(z_sq, 1.0)
    assert abs(float(p_sq[0] - p_clean[0])) < 0.012

    # Traps para drop_rounded = 0.2354:
    # 1) Informou p_naive[0] = 0.3932 em vez da queda
    assert math.isclose(round(float(p_naive[0]), 4), 0.3932, abs_tol=1e-12)
    # 2) Informou em pontos percentuais (23.54) em vez de fração decimal
    assert math.isclose(round(drop_p1 * 100.0, 2), 23.54, abs_tol=1e-12)
    # 3) Esqueceu o fator de projeção 4.0 em W_U (usou delta_z = 0.24 -> z_1 = 1.76 -> drop = 0.0575)
    p_nogain = softmax_tau(np.array([1.76, 1.00, 0.50]), 1.0)
    assert math.isclose(round(float(p_clean[0] - p_nogain[0]), 4), 0.0575, abs_tol=1e-12)
    # 4) Inverteu sinal (-0.2354)
    assert math.isclose(round(-drop_p1, 4), -0.2354, abs_tol=1e-12)

    return drop_rounded


def verify_ex_05() -> None:
    """Ex 5 (D2, claim_eval, cap16+cap17+cap18+cap19): 4 teses (F, V, V, F)."""
    # (a) Falsa: min-p NÃO preserva suporte quando tau aumenta
    z = np.array([2.0, 0.0, -3.0], dtype=np.float64)
    p_min = 0.20
    # tau = 1.0: p2/p1 = exp(-2) = 0.1353 < 0.20 -> suporte = 1
    # tau = 2.0: p2/p1 = exp(-1) = 0.3679 >= 0.20 -> suporte = 2
    assert int(np.sum(min_p_support(softmax_tau(z, 1.0), p_min))) == 1
    assert int(np.sum(min_p_support(softmax_tau(z, 2.0), p_min))) == 2

    # (b) Verdadeira: em PagedAttention, W_paged(T_i) <= B_bloco - 1, logo soma <= N*(B_bloco - 1) < N*B_bloco
    b_block = 16
    rng = np.random.default_rng(505)
    lengths = rng.integers(1, 5000, size=200)
    waste = sum(math.ceil(int(t) / b_block) * b_block - int(t) for t in lengths)
    assert waste <= len(lengths) * (b_block - 1) < len(lengths) * b_block

    # (c) Verdadeira: se X^T X é diagonal com entradas > 0, H = 2 X^T X é diagonal, (H^-1)_{q,F} = 0 -> delta_F = 0 (GPTQ == RTN)
    XtX = np.diag([2.0, 5.0, 9.0])
    H_inv = np.linalg.inv(2.0 * XtX)
    off_diag = H_inv - np.diag(np.diag(H_inv))
    assert np.allclose(off_diag, 0.0, atol=1e-15)

    # (d) Falsa: ECE = 0 não implica acurácia próxima de 100%
    # Exemplo: 100 itens com conf = 0.50 e exatamente 50 acertos -> acc = 0.50, ECE = 0.0
    ece_counter = 1.0 * abs(0.50 - 0.50)
    assert ece_counter == 0.0


def verify_ex_06() -> float:
    """Ex 6 (D3, construct, cap16+cap17): especulativa sob temperatura, limites e gamma* ótimo."""
    z_p = np.array([2.4, 1.2, 0.4, 0.0], dtype=np.float64)
    z_q = np.array([1.6, 1.6, 0.4, 0.4], dtype=np.float64)

    # (a) tau = 1.0
    Zp = float(np.sum(np.exp(z_p)))
    Zq = float(np.sum(np.exp(z_q)))
    assert math.isclose(round(Zp, 4), 16.8351, abs_tol=1e-12)
    assert math.isclose(round(Zq, 4), 12.8897, abs_tol=1e-12)
    p = softmax_tau(z_p, 1.0)
    q = softmax_tau(z_q, 1.0)
    beta = float(np.sum(np.minimum(p, q)))
    tv = 0.5 * float(np.sum(np.abs(p - q)))
    assert math.isclose(beta, 1.0 - tv, abs_tol=1e-12)
    residual = np.maximum(0.0, p - q) / (1.0 - beta)
    reconstructed = np.minimum(p, q) + (1.0 - beta) * residual
    assert np.allclose(reconstructed, p, atol=1e-12)
    # Como p[0] > q[0] e p[i] < q[i] para i=1,2,3 (verificar!), residual é [1, 0, 0, 0]
    assert p[0] > q[0] and p[1] < q[1] and p[2] < q[2] and p[3] < q[3]
    assert np.allclose(residual, [1.0, 0.0, 0.0, 0.0], atol=1e-12)
    assert math.isclose(round(beta, 4), 0.7295, abs_tol=1e-12)

    # (b) Limites tau -> 0+ e tau -> inf
    p_low = softmax_tau(z_p, 0.01)
    q_low = softmax_tau(z_q, 0.01)
    beta_low = float(np.sum(np.minimum(p_low, q_low)))
    assert math.isclose(beta_low, 0.5, abs_tol=1e-10)
    p_high = softmax_tau(z_p, 1e5)
    q_high = softmax_tau(z_q, 1e5)
    beta_high = float(np.sum(np.minimum(p_high, q_high)))
    assert math.isclose(beta_high, 1.0, abs_tol=1e-5)

    # (c) Otimização de gamma para alpha = beta(1.0) e c = 0.08
    alpha = beta
    c = 0.08
    speedups = {g: speculative_speedup(alpha, g, c) for g in range(1, 9)}
    gamma_star = max(speedups, key=lambda g: speedups[g])
    assert gamma_star == 5
    s_star = speedups[gamma_star]
    s_star_rounded = round(s_star, 4)
    assert math.isclose(s_star_rounded, 2.2426, abs_tol=1e-12)
    assert speedups[4] < speedups[5] and speedups[6] < speedups[5]
    assert math.isclose(round(speedups[4], 4), 2.2220, abs_tol=1e-12)
    assert math.isclose(round(speedups[6], 4), 2.2232, abs_tol=1e-12)

    # Condição discreta S(g) >= S(g-1) e S(g) >= S(g+1) e custo crítico c_max(gamma*=5) onde S=1
    e_toks_star = (1.0 - alpha ** (gamma_star + 1)) / (1.0 - alpha)
    c_max = (e_toks_star - 1.0) / gamma_star  # (3.1396 - 1)/5 = 0.4279
    assert math.isclose(speculative_speedup(alpha, gamma_star, c_max), 1.0, abs_tol=1e-12)
    assert math.isclose(round(c_max, 4), 0.4279, abs_tol=1e-12)

    # Via alternativa (equação transcendental contínua dS/dgamma = 0):
    def lhs_cont(g: float) -> float:
        return -(alpha ** (g + 1.0)) * math.log(alpha) * (g * c + 1.0)

    def rhs_cont(g: float) -> float:
        return c * (1.0 - alpha ** (g + 1.0))

    assert math.isclose(round(lhs_cont(5.0), 6), 0.066545, abs_tol=1e-12)
    assert math.isclose(round(rhs_cont(5.0), 6), 0.067944, abs_tol=1e-12)
    assert lhs_cont(4.93) - rhs_cont(4.93) > 0.0
    assert lhs_cont(4.94) - rhs_cont(4.94) < 0.0

    # Traps para s_star_rounded = 2.2426:
    # 1) Esqueceu de dividir por (gamma*c + 1) = 1.40 -> E[#tokens] = 3.1396
    assert math.isclose(round(e_toks_star, 4), 3.1396, abs_tol=1e-12)
    # 2) Parou em gamma = 4 (2.2220)
    assert math.isclose(round(speedups[4], 4), 2.2220, abs_tol=1e-12)
    # 3) Usou gamma = 6 (2.2232)
    assert math.isclose(round(speedups[6], 4), 2.2232, abs_tol=1e-12)
    # 4) Usou beta_low = 0.5 em vez de beta(1.0) -> S(0.5, 5, 0.08) = 1.4062
    assert math.isclose(round(speculative_speedup(0.5, 5, c), 4), 1.4062, abs_tol=1e-12)

    return s_star_rounded


def verify_ex_07() -> float:
    """Ex 7 (D3, variation_chain, cap16+cap18): KV cache assimétrico, SQNR e vazão no Lumen-70B (T=16384)."""
    T = 16_384
    b_ef_w4 = 4.0 + 16.0 / 128.0        # 4.125 bits/peso (simétrico)
    b_ef_kv4 = 4.0 + (16.0 + 4.0) / 128.0  # 4.15625 bits/elem (afim b_z=4)

    w_w4_bytes = LUMEN_70B_PSI_LIN * (b_ef_w4 / 8.0) + LUMEN_70B_PSI_EMB_NORM * 2.0
    w_w4_gib = w_w4_bytes / GIB
    assert math.isclose(round(w_w4_gib, 4), 33.8736, abs_tol=1e-12)

    # (a) M_KV/seq e I_max nos 3 formatos de KV cache
    kv_bf16_seq = kv_bytes_per_token(LUMEN_70B_L, LUMEN_70B_NKV, LUMEN_70B_DK, 16.0) * T
    kv_fp8_seq = kv_bytes_per_token(LUMEN_70B_L, LUMEN_70B_NKV, LUMEN_70B_DK, 8.0) * T
    kv_int4_seq = kv_bytes_per_token(LUMEN_70B_L, LUMEN_70B_NKV, LUMEN_70B_DK, b_ef_kv4) * T

    assert math.isclose(kv_bf16_seq / GIB, 5.0, abs_tol=1e-12)
    assert math.isclose(kv_fp8_seq / GIB, 2.5, abs_tol=1e-12)
    assert math.isclose(kv_int4_seq / GIB, 1.298828125, abs_tol=1e-12)

    i_max_bf16 = (2.0 * LUMEN_70B_PSI) / kv_bf16_seq
    i_max_fp8 = (2.0 * LUMEN_70B_PSI) / kv_fp8_seq
    i_max_int4 = (2.0 * LUMEN_70B_PSI) / kv_int4_seq
    assert math.isclose(round(i_max_bf16, 2), 25.70, abs_tol=1e-12)
    assert math.isclose(round(i_max_fp8, 2), 51.40, abs_tol=1e-12)
    assert math.isclose(round(i_max_int4, 2), 98.94, abs_tol=1e-12)

    # (b) B = 16 com KV cache INT4 (4.15625 bits)
    B = 16
    kv_total_bytes = B * kv_int4_seq
    vram_total_bytes = w_w4_bytes + kv_total_bytes
    vram_total_gib = vram_total_bytes / GIB
    vram_total_gb = vram_total_bytes / 1e9
    tpot_ms = (vram_total_bytes / H100_BW_BYTES_S) * 1e3
    throughput = B / (tpot_ms / 1e3)
    throughput_rounded = round(throughput, 1)

    assert vram_total_gib < 80.0
    assert math.isclose(round(kv_total_bytes / GIB, 4), 20.7812, abs_tol=1e-4)  # exact 20.78125
    assert math.isclose(round(vram_total_gib, 3), 54.655, abs_tol=1e-12)
    assert math.isclose(round(vram_total_gb, 3), 58.685, abs_tol=1e-12)
    assert math.isclose(round(tpot_ms, 2), 17.52, abs_tol=1e-12)
    assert math.isclose(throughput_rounded, 913.3, abs_tol=1e-12)

    # (c) Queda de SQNR de INT8 -> INT4
    delta_sqnr_db = 20.0 * math.log10(2.0) * (8 - 4)
    assert math.isclose(round(delta_sqnr_db, 2), 24.08, abs_tol=1e-12)
    assert 2 ** (2 * (8 - 4)) == 256

    # Traps para throughput_rounded = 913.3 tokens/s:
    # 1) Omitiu KV cache no TPOT (leu só pesos 33.8736 GiB) -> B / (w_w4_bytes / BW) = 1473.7
    assert math.isclose(round(B / (w_w4_bytes / H100_BW_BYTES_S), 1), 1473.7, abs_tol=1e-12)
    # 2) Misturou GiB (54.655) como GB decimal -> B / (54.655e9 / 3.35e12) = 980.7
    assert math.isclose(round(B / (vram_total_gib * 1e9 / H100_BW_BYTES_S), 1), 980.7, abs_tol=1e-12)
    # 3) Calculou vazão de 1 usuário (1/TPOT = 57.1) sem multiplicar por B=16
    assert math.isclose(round(1.0 / (tpot_ms / 1e3), 1), 57.1, abs_tol=1e-12)
    # 4) Usou 4.0 bits puros no KV cache (20.0 GiB -> 53.8736 GiB -> 926.6)
    kv_pure4 = B * kv_bytes_per_token(LUMEN_70B_L, LUMEN_70B_NKV, LUMEN_70B_DK, 4.0) * T
    assert math.isclose(round(B / ((w_w4_bytes + kv_pure4) / H100_BW_BYTES_S), 1), 926.6, abs_tol=1e-12)

    return throughput_rounded


def verify_ex_08() -> None:
    """Ex 8 (D3, critique, cap16+cap17+cap18+cap19): 4 falhas silenciosas em relatório de engenharia."""
    # Decisão 1 (cap17): T_sys = 20, B_bloco = 16 -> bloco 1 tem 4 tokens preenchidos e 12 vazios.
    # Sem CoW em best-of-4, todos os 4 ramos escrevem nos mesmos slots 4..15 do bloco físico 1!
    t_sys, b_block = 20, 16
    assert t_sys % b_block == 4  # bloco parcialmente cheio -> CoW obrigatório!

    # Decisão 2 (cap18): escalas s_j^(X) e s_j^(W) no eixo de contração j não fatoram para fora da soma em j
    rng = np.random.default_rng(808)
    X_q = rng.integers(-5, 6, size=(3, 4))
    W_q = rng.integers(-5, 6, size=(4, 2))
    s_j = np.array([1.0, 2.0, 0.5, 4.0])
    exact_sum = (X_q * s_j[None, :]) @ W_q
    wrong_factored = np.mean(s_j) * (X_q @ W_q)
    assert not np.allclose(exact_sum, wrong_factored)

    # Decisão 3 (cap19): 200 pares; 68% na ordem fixa (136/200), mas consistência de 52% (104/200)
    # Se n_AA + n_BB = 104 e n_AB + n_BA = 96, mesmo que TODOS os 96 inconsistentes tenham ido para 1.ª pos (n_AB=96, n_BA=0),
    # n_AA = 136 - 96 = 40, n_BB = 64 -> taxa rigorosa de Quantizado = (40 + 48)/200 = 0.44 < 0.50! (BF16 vence!)
    n_tot = 200
    n_pos1_fixed = 136  # 68%
    n_incons = 96       # 48% inconsistentes (52% consistentes)
    n_aa_worst = n_pos1_fixed - n_incons  # 40
    n_bb_worst = (n_tot - n_incons) - n_aa_worst  # 64
    rigorous_worst = (n_aa_worst + 0.5 * n_incons) / n_tot  # 0.44
    assert math.isclose(rigorous_worst, 0.44, abs_tol=1e-12)

    # Decisão 4 (cap16+cap19): tau = 0.01 converge ao argmax (pode preservar erro factual / repetição)
    z_halluc = np.array([4.0, 3.5, 0.0])  # token 0 errado, token 1 correto
    p_low = softmax_tau(z_halluc, 0.01)
    assert p_low[0] > 0.999999


def verify_ex_09() -> float:
    """Ex 9 (D3, synthesis, cap16+cap17+cap19): RAG com prefix caching, HBM e queda de alucinação."""
    b_block = 16
    block_mib = 2.0  # Lumen-7B BF16: 128 KiB/tok * 16 = 2 MiB/bloco
    t_sys, t_rag, t_gen = 1_024, 2_048, 256
    B = 32

    # (a) Prefix caching: economia de VRAM e de FLOPs de prefill (projeções)
    t_total = t_sys + t_rag + t_gen  # 3328
    t_var = t_rag + t_gen            # 2304
    blk_sys = math.ceil(t_sys / b_block)       # 64
    blk_var = math.ceil(t_var / b_block)       # 144
    blk_total_each = math.ceil(t_total / b_block)  # 208
    assert blk_sys == 64 and blk_var == 144 and blk_total_each == 208

    mem_no_share_gib = (B * blk_total_each * block_mib) / 1024.0            # 13.0 GiB
    mem_share_gib = ((blk_sys + B * blk_var) * block_mib) / 1024.0          # 9.125 GiB
    mem_saved_gib = mem_no_share_gib - mem_share_gib                        # 3.875 GiB
    assert math.isclose(mem_no_share_gib, 13.0, abs_tol=1e-12)
    assert math.isclose(mem_share_gib, 9.125, abs_tol=1e-12)
    assert math.isclose(mem_saved_gib, 3.875, abs_tol=1e-12)
    assert math.isclose(round(mem_saved_gib / mem_no_share_gib * 100.0, 2), 29.81, abs_tol=1e-12)

    # FLOPs de prefill (projeções + atenção causal) para T_p = 3072 vs T_novo = 2048 sobre T_sys = 1024
    # Sem prefix caching: 2*Psi*3072 + 2*L*d*3072^2
    # Com prefix caching: 2*Psi*2048 + 4*L*d*(2048*1024 + 2048^2/2) = 2*Psi*2048 + 2*L*d*(3072^2 - 1024^2)
    flops_no_cache = 2.0 * LUMEN_7B_PSI * (t_sys + t_rag) + 2.0 * LUMEN_7B_L * LUMEN_7B_D * ((t_sys + t_rag) ** 2)
    flops_cache = 2.0 * LUMEN_7B_PSI * t_rag + 2.0 * LUMEN_7B_L * LUMEN_7B_D * (((t_sys + t_rag) ** 2) - (t_sys ** 2))
    ttft_no_cache_ms = (flops_no_cache / H100_PEAK_FLOPS) * 1e3
    ttft_cache_ms = (flops_cache / H100_PEAK_FLOPS) * 1e3
    assert math.isclose(round(ttft_no_cache_ms, 2), 39.40, abs_tol=1e-12)
    assert math.isclose(round(ttft_cache_ms, 2), 26.82, abs_tol=1e-12)

    # (b) Alucinação sem vs com RAG
    w_freq, w_tail = 0.60, 0.40
    p_freq = 0.85
    p_tail_no_rag = 0.15
    err_no_rag = w_freq * (1.0 - p_freq) + w_tail * (1.0 - p_tail_no_rag)  # 0.09 + 0.34 = 0.43

    p_ret = 0.85
    p_fid = 0.92
    p_fail_hit = 0.10
    p_tail_rag = p_ret * p_fid + (1.0 - p_ret) * p_fail_hit  # 0.782 + 0.015 = 0.797
    err_tail_rag = 1.0 - p_tail_rag                           # 0.203
    err_global_rag = w_freq * (1.0 - p_freq) + w_tail * err_tail_rag  # 0.09 + 0.0812 = 0.1712
    drop_global = err_no_rag - err_global_rag                 # 0.2588

    assert math.isclose(err_no_rag, 0.43, abs_tol=1e-12)
    assert math.isclose(p_tail_rag, 0.797, abs_tol=1e-12)
    assert math.isclose(err_global_rag, 0.1712, abs_tol=1e-12)
    assert math.isclose(drop_global, 0.2588, abs_tol=1e-12)

    # (c) Intervalo de penalidade c: abstém em p=0.15, responde em p=0.797
    c_low = p_tail_no_rag / (1.0 - p_tail_no_rag)   # 3/17 ~ 0.1765
    c_high = p_tail_rag / (1.0 - p_tail_rag)        # 797/203 ~ 3.9261
    assert math.isclose(round(c_low, 4), 0.1765, abs_tol=1e-12)
    assert math.isclose(round(c_high, 4), 3.9261, abs_tol=1e-12)

    # Traps para err_global_rag = 0.1712:
    # 1) Informou erro apenas na cauda longa (0.2030) sem ponderar pelos 40% e somar 60% frequentes
    assert math.isclose(err_tail_rag, 0.2030, abs_tol=1e-12)
    # 2) Informou queda global (0.2588) em vez da nova taxa global de erro
    assert math.isclose(drop_global, 0.2588, abs_tol=1e-12)
    # 3) Esqueceu os 10% de acerto quando o recuperador falha -> p_tail_rag=0.782 -> err_global=0.1772
    assert math.isclose(round(w_freq * 0.15 + w_tail * (1.0 - p_ret * p_fid), 4), 0.1772, abs_tol=1e-12)
    # 4) Informou acurácia global com RAG (0.8288) em vez da taxa de erro
    assert math.isclose(round(1.0 - err_global_rag, 4), 0.8288, abs_tol=1e-12)

    return round(err_global_rag, 4)


def verify_ex_10() -> None:
    """Ex 10 (D4, claim_eval, cap16+cap17+cap18+cap19): 4 proposições (V, F, V, F)."""
    # (a) Verdadeira: invariância à translação z -> z + c*1 em temperatura, top-k, top-p, min-p
    z = np.array([2.1, 0.8, -0.3, -1.7])
    for c in [-100.0, 3.7, 50.0]:
        assert np.allclose(softmax_tau(z + c, 0.7), softmax_tau(z, 0.7), atol=1e-14)

    # (b) Falsa: lim_{gamma -> inf} S(alpha, gamma, c) = 0 para alpha < 1 e c > 0
    s_big = speculative_speedup(0.8, 10_000, 0.05)
    assert s_big < 0.02

    # (c) Verdadeira: reescalonamento kappa > 1 em SAE sem ||d_j||_2 = 1 mantém x_hat e reduz ||f||_1 por kappa
    rng = np.random.default_rng(1010)
    d_in, f_lat = 4, 8
    X = rng.normal(size=(16, d_in))
    W_enc = rng.normal(size=(f_lat, d_in))
    b_enc = rng.normal(size=(f_lat,))
    W_dec = rng.normal(size=(d_in, f_lat))
    b_dec = rng.normal(size=(d_in,))

    f1 = np.maximum(0.0, np.einsum("ni,fi->nf", X - b_dec, W_enc) + b_enc)
    xhat1 = np.einsum("nf,df->nd", f1, W_dec) + b_dec

    kappa = 100.0
    f2 = np.maximum(0.0, np.einsum("ni,fi->nf", X - b_dec, W_enc / kappa) + (b_enc / kappa))
    xhat2 = np.einsum("nf,df->nd", f2, W_dec * kappa) + b_dec
    assert np.allclose(xhat1, xhat2, atol=1e-12)
    assert math.isclose(float(np.sum(np.abs(f2))), float(np.sum(np.abs(f1))) / kappa, rel_tol=1e-12)

    # (d) Falsa: contraexemplo numérico realizável onde PPL sobe < 1%, mas acurácia factual cai 20 p.p. e ECE salta para 0.35
    # 95% tokens sintáticos com NLL constante 1.00; 5% tokens factuais com:
    # antes: conf=0.70, acc=0.70 (ECE=0.00), NLL=1.00 >= piso binário -0.70*ln(0.70)-0.30*ln(0.30)=0.6109
    # depois: conf=0.85, acc=0.50 (ECE=0.35), NLL=1.15 >= piso binário -0.50*ln(0.85)-0.50*ln(0.15)=1.0298
    min_nll_before = -(0.70 * math.log(0.70) + 0.30 * math.log(0.30))
    min_nll_after = -(0.50 * math.log(0.85) + 0.50 * math.log(0.15))
    assert 1.00 > min_nll_before and 1.15 > min_nll_after
    assert math.isclose(round(min_nll_after, 4), 1.0298, abs_tol=1e-12)
    nll_before = 0.95 * 1.00 + 0.05 * 1.00
    nll_after = 0.95 * 1.00 + 0.05 * 1.15
    ppl_before = math.exp(nll_before)
    ppl_after = math.exp(nll_after)
    rel_ppl_inc = (ppl_after - ppl_before) / ppl_before
    assert rel_ppl_inc < 0.008  # +0.75% < 1%!


def verify_ex_11() -> float:
    """Ex 11 (D4, construct, cap18+cap19): GPTQ amortecido + cota de Welch + pentágono em R^2."""
    # (a) GPTQ com X^T X = [[5, 4], [4, 5]], lambda = 2 -> H = [[12, 8], [8, 12]], w = [1.4, 1.3]
    XtX = np.array([[5.0, 4.0], [4.0, 5.0]], dtype=np.float64)
    lam = 2.0
    H = 2.0 * XtX + lam * np.eye(2)
    H_inv = np.linalg.inv(H)
    assert np.allclose(H_inv, [[3 / 20, -1 / 10], [-1 / 10, 3 / 20]], atol=1e-12)

    w = np.array([1.4, 1.3], dtype=np.float64)
    w1_q = 1.0
    delta2 = -((w[0] - w1_q) / H_inv[0, 0]) * H_inv[0, 1]  # +4/15 ~ 0.266667
    w2_prime = w[1] + delta2                                # 1.566667 -> rounds to 2
    assert math.isclose(delta2, 4.0 / 15.0, abs_tol=1e-12)
    assert math.isclose(w2_prime, 1.3 + 4.0 / 15.0, abs_tol=1e-12)

    w_rtn = np.array([1.0, 1.0], dtype=np.float64)
    w_gptq = np.array([1.0, 2.0], dtype=np.float64)
    loss_rtn = float((w - w_rtn) @ XtX @ (w - w_rtn))       # 2.21
    loss_gptq = float((w - w_gptq) @ XtX @ (w - w_gptq))    # 1.01
    assert math.isclose(loss_rtn, 2.21, abs_tol=1e-12)
    assert math.isclose(loss_gptq, 1.01, abs_tol=1e-12)
    assert math.isclose(round((loss_rtn - loss_gptq) / loss_rtn * 100.0, 2), 54.30, abs_tol=1e-12)

    # (b) Cota de Welch para d=4 (F=8, F=16) e menor d inteiro para F=256 com mu <= 0.10
    mu_4_8 = welch_bound(8, 4)      # sqrt(4/28) = 1/sqrt(7) ~ 0.377964
    mu_4_16 = welch_bound(16, 4)    # sqrt(12/60) = 1/sqrt(5) ~ 0.447214
    assert math.isclose(round(mu_4_8, 4), 0.3780, abs_tol=1e-12)
    assert math.isclose(round(mu_4_16, 4), 0.4472, abs_tol=1e-12)

    F_target, mu_max = 256, 0.10
    d_exact = F_target / (1.0 + (F_target - 1) * (mu_max ** 2))  # 256 / 3.55 = 72.112676...
    d_min = math.ceil(d_exact)
    assert d_min == 73
    assert welch_bound(F_target, 72) > mu_max
    assert welch_bound(F_target, 73) <= mu_max

    # (c) Pentágono regular em R^2 (F = 5, d = 2)
    angles = np.array([2.0 * math.pi * k / 5.0 for k in range(5)])
    W_pent = np.vstack([np.cos(angles), np.sin(angles)])  # (2, 5)
    G_pent = W_pent.T @ W_pent
    off_pent = np.abs(G_pent - np.eye(5))
    mu_pent = float(np.max(off_pent))  # |cos(144 deg)| = (1 + sqrt(5))/4 ~ 0.809017
    mu_welch_5_2 = welch_bound(5, 2)   # sqrt(3/8) ~ 0.612372
    assert math.isclose(mu_pent, (1.0 + math.sqrt(5.0)) / 4.0, abs_tol=1e-12)
    assert math.isclose(round(mu_pent, 4), 0.8090, abs_tol=1e-12)
    assert math.isclose(round(mu_welch_5_2, 4), 0.6124, abs_tol=1e-12)
    assert mu_pent > mu_welch_5_2

    # Traps para d_min = 73:
    # 1) Usou piso em vez de teto: 72
    assert math.floor(d_exact) == 72
    # 2) Usou aproximação assintótica 1/mu^2 = 100 ignorando F finito
    assert int(round(1.0 / (mu_max ** 2))) == 100
    # 3) Substituiu F-1 por F no denominador: ceil(256 / 3.56) = 72
    assert math.ceil(F_target / (1.0 + F_target * (mu_max ** 2))) == 72
    # 4) Esqueceu de elevar mu ao quadrado (mu em vez de mu^2): ceil(256 / 26.5) = 10
    assert math.ceil(F_target / (1.0 + (F_target - 1) * mu_max)) == 10

    return float(d_min)


def verify_ex_12() -> None:
    """Ex 12 (D4, critique, cap16+cap17+cap18+cap19): autópsia de 4 bugs silenciosos em código."""
    # Bug 1 (cap16): RoPE incremental com offset=0 vs offset=past_len
    def apply_rope(x: torch.Tensor, offset: int = 0, base: float = 10000.0) -> torch.Tensor:
        _, _, T, d_k = x.shape
        freqs = base ** (-torch.arange(0, d_k, 2).float() / d_k)
        ang = torch.outer(torch.arange(offset, offset + T).float(), freqs)
        c, s = ang.cos()[None, None], ang.sin()[None, None]
        xe, xo = x[..., 0::2], x[..., 1::2]
        return torch.stack((xe * c - xo * s, xe * s + xo * c), dim=-1).flatten(-2)

    torch.manual_seed(12)
    q_full = torch.randn(1, 2, 5, 8)
    k_full = torch.randn(1, 2, 5, 8)
    q_last_true = apply_rope(q_full, offset=0)[:, :, -1:, :]
    q_last_bug = apply_rope(q_full[:, :, -1:, :], offset=0)
    q_last_fix = apply_rope(q_full[:, :, -1:, :], offset=4)
    assert torch.allclose(q_last_fix, q_last_true, atol=1e-6)
    assert (q_last_bug - q_last_true).abs().max().item() > 0.5

    # Bug 2 (cap17): residual = np.abs(p - q) em vez de np.maximum(0.0, p - q)
    p = np.array([0.70, 0.30])
    q = np.array([0.20, 0.80])
    beta = float(np.sum(np.minimum(p, q)))  # 0.50
    res_bug = np.abs(p - q) / np.sum(np.abs(p - q))      # [0.5, 0.5]
    res_fix = np.maximum(0.0, p - q) / np.sum(np.maximum(0.0, p - q))  # [1.0, 0.0]
    p_out_bug = np.minimum(p, q) + (1.0 - beta) * res_bug  # [0.45, 0.55] != p!
    p_out_fix = np.minimum(p, q) + (1.0 - beta) * res_fix  # [0.70, 0.30] == p!
    assert np.allclose(p_out_bug, [0.45, 0.55], atol=1e-12)
    assert np.allclose(p_out_fix, p, atol=1e-12)

    # Bug 3 (cap18): SmoothQuant com direção invertida (X * s e W / s)
    rng = np.random.default_rng(1218)
    X = rng.normal(0.0, 0.35, size=(64, 64))
    W = rng.normal(0.0, 0.20, size=(64, 32))
    X[:, 0] *= 100.0
    Y_ref = np.einsum("ij,jk->ik", X, W)
    a_max = np.max(np.abs(X), axis=0)
    w_max = np.max(np.abs(W), axis=1)
    s = (a_max ** 0.5) / (w_max ** 0.5)

    def q_int8(arr: np.ndarray) -> np.ndarray:
        step = float(np.max(np.abs(arr))) / 127.0
        return np.clip(np.round(arr / step), -127, 127) * step

    # Equivalência exata em float antes da quantização passa em ambos!
    assert np.allclose(np.einsum("ij,jk->ik", X * s[None, :], W / s[:, None]), Y_ref, atol=1e-10)
    mse_bug = float(np.mean((Y_ref - np.einsum("ij,jk->ik", q_int8(X * s[None, :]), q_int8(W / s[:, None]))) ** 2))
    mse_fix = float(np.mean((Y_ref - np.einsum("ij,jk->ik", q_int8(X / s[None, :]), q_int8(W * s[:, None]))) ** 2))
    assert mse_bug > 100.0 * mse_fix

    # Bug 4 (cap19): ECE sem abs() cancela superconfiança e subconfiança
    # Bin 1 (50%): conf=0.90, acc=0.70 (-0.20); Bin 2 (50%): conf=0.50, acc=0.70 (+0.20)
    ece_bug = 0.5 * (0.70 - 0.90) + 0.5 * (0.70 - 0.50)  # 0.0!
    ece_fix = 0.5 * abs(0.70 - 0.90) + 0.5 * abs(0.70 - 0.50)  # 0.20!
    assert math.isclose(ece_bug, 0.0, abs_tol=1e-12)
    assert math.isclose(ece_fix, 0.20, abs_tol=1e-12)


def verify_ex_13() -> None:
    """Ex 13 (D5, claim_eval, cap16+cap17+cap18+cap19): fronteira teórica (V, F, V, F)."""
    # (a) Verdadeira: ln Z(beta) convexa e dH/dtau -> 0 tanto em tau -> 0+ quanto tau -> inf
    z = np.array([3.0, 1.5, 0.0])
    assert dH_dtau(z, 0.05) < 1e-8
    assert dH_dtau(z, 1000.0) < 1e-8
    assert dH_dtau(z, 1.0) > 0.5

    # (b) Falsa: decodificação especulativa sobre p_tilde e q_tilde preserva p_tilde MESMO com suportes distintos/disjuntos
    p_tilde = np.array([0.6, 0.4, 0.0, 0.0])
    q_tilde = np.array([0.0, 0.0, 0.5, 0.5])  # suportes disjuntos!
    beta = float(np.sum(np.minimum(p_tilde, q_tilde)))  # 0.0
    residual = np.maximum(0.0, p_tilde - q_tilde) / (1.0 - beta)
    p_out = np.minimum(p_tilde, q_tilde) + (1.0 - beta) * residual
    assert beta == 0.0
    assert np.allclose(p_out, p_tilde, atol=1e-12)

    # (c) Verdadeira: outlier gamma = 2^m multiplica s por 2^m e variância s^2/12 por 2^(2m) (-6.02*m dB -> m bits perdidos)
    m = 6
    gamma = 2 ** m  # 64
    sqnr_loss_db = 10.0 * math.log10(gamma ** 2)
    sqnr_per_bit = 20.0 * math.log10(2.0)
    assert math.isclose(sqnr_loss_db / sqnr_per_bit, float(m), abs_tol=1e-12)

    # (d) Falsa: 1 camada (L=1) não implementa cabeça de indução genérica para distância arbitrária
    # Verificação estrutural: em L=1, K_j = W_K E(x_j) depende só de x_j (e posição j), sem informação de x_{j-1}.
    # Para duas sequências [A, B, ..., A] e [C, B, ..., A] com o mesmo B na mesma posição j, K_j é idêntico!
    E_B = np.array([0.3, -0.7, 0.5, 0.2])
    W_K = np.eye(4)
    k_pos_B_after_A = W_K @ E_B
    k_pos_B_after_C = W_K @ E_B
    assert np.allclose(k_pos_B_after_A, k_pos_B_after_C)


def verify_ex_14() -> float:
    """Ex 14 (D5, synthesis, cap16+cap17+cap18+cap19): projeto ponta a ponta do Lumen-70B em 1 H100."""
    vram_usable_bytes = 76.0 * GIB
    b_block = 16

    # (a) Pesos W4A16 (g=128, 4.125 bits) + emb/norm BF16; KV cache INT4 afim (g=128, b_s=16, b_z=4 -> 4.15625 bits)
    b_ef_w4 = 4.0 + 16.0 / 128.0            # 4.125
    b_ef_kv4 = 4.0 + (16.0 + 4.0) / 128.0   # 4.15625
    w_lin_bytes = LUMEN_70B_PSI_LIN * (b_ef_w4 / 8.0)
    w_emb_bytes = LUMEN_70B_PSI_EMB_NORM * 2.0
    w_lin_gib = w_lin_bytes / GIB           # 32.8711 GiB
    w_emb_gib = w_emb_bytes / GIB           # 1.0025 GiB
    w_bytes = w_lin_bytes + w_emb_bytes
    w_gib = w_bytes / GIB                   # 33.8736 GiB
    assert math.isclose(round(w_lin_gib, 4), 32.8711, abs_tol=1e-12)
    assert math.isclose(round(w_emb_gib, 4), 1.0025, abs_tol=1e-12)
    free_kv_bytes = vram_usable_bytes - w_bytes
    free_kv_gib = free_kv_bytes / GIB       # 42.1264 GiB

    kv_tok_bytes = kv_bytes_per_token(LUMEN_70B_L, LUMEN_70B_NKV, LUMEN_70B_DK, b_ef_kv4)
    assert kv_tok_bytes == 83.125 * KIB
    kv_block_bytes = b_block * kv_tok_bytes
    assert kv_block_bytes == 1_330 * KIB

    # (b) PagedAttention + prefix caching (T_sys=1024, T_var=3072) e chunked prefill (C_iter=512, B_dec=64)
    t_sys, t_var = 1_024, 3_072
    blk_sys = math.ceil(t_sys / b_block)    # 64
    blk_var = math.ceil(t_var / b_block)    # 192
    sys_bytes = blk_sys * kv_block_bytes    # 85120 KiB = 83.125 MiB
    var_bytes = blk_var * kv_block_bytes    # 255360 KiB = 249.375 MiB
    assert math.isclose(sys_bytes / MIB, 83.125, abs_tol=1e-12)
    assert math.isclose(var_bytes / MIB, 249.375, abs_tol=1e-12)

    b_max = int((free_kv_bytes - sys_bytes) // var_bytes)
    assert b_max == 172

    c_iter, b_dec, t_new_prompt = 512, 64, 2_688
    chunk_toks = c_iter - b_dec             # 448
    n_chunks = math.ceil(t_new_prompt / chunk_toks)  # 6 exato
    assert chunk_toks == 448 and n_chunks == 6

    # (c) TPOT em B=1 (T = 4096) sem e com decodificação especulativa (alpha=0.80, gamma=4, c=0.06)
    kv_b1_bytes = (blk_sys + blk_var) * kv_block_bytes  # 256 * 1330 KiB = 332.5 MiB
    assert math.isclose(kv_b1_bytes / MIB, 332.5, abs_tol=1e-12)
    traffic_b1_bytes = w_bytes + kv_b1_bytes
    traffic_b1_gb = traffic_b1_bytes / 1e9
    tpot_no_spec_ms = (traffic_b1_bytes / H100_BW_BYTES_S) * 1e3

    alpha, gamma, c = 0.80, 4, 0.06
    e_toks = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)  # 3.3616
    s_spec = speculative_speedup(alpha, gamma, c)          # 3.3616 / 1.24 = 2.710968
    tpot_eff_ms = tpot_no_spec_ms / s_spec
    tpot_eff_rounded = round(tpot_eff_ms, 3)
    user_tps = 1000.0 / tpot_eff_ms

    assert math.isclose(round(w_gib, 4), 33.8736, abs_tol=1e-12)
    assert math.isclose(round(free_kv_gib, 4), 42.1264, abs_tol=1e-12)
    assert math.isclose(round(traffic_b1_gb, 3), 36.720, abs_tol=1e-12)
    assert math.isclose(round(tpot_no_spec_ms, 3), 10.961, abs_tol=1e-12)
    assert math.isclose(round(s_spec, 4), 2.7110, abs_tol=1e-12)
    assert math.isclose(tpot_eff_rounded, 4.043, abs_tol=1e-12)
    assert math.isclose(round(user_tps, 1), 247.3, abs_tol=1e-12)

    # (d) LLM-as-a-Judge (n=200: 88 AA, 72 BB, 30 AB, 10 BA) e SAE 8x em d=8192 (BF16)
    n_aa, n_bb, n_ab, n_ba = 88, 72, 30, 10
    n_pairs = n_aa + n_bb + n_ab + n_ba
    assert n_pairs == 200
    consistency = (n_aa + n_bb) / n_pairs               # 0.80
    win_rate_rigorous = (n_aa + 0.5 * (n_ab + n_ba)) / n_pairs  # 108/200 = 0.54
    assert math.isclose(consistency, 0.80, abs_tol=1e-12)
    assert math.isclose(win_rate_rigorous, 0.54, abs_tol=1e-12)

    d_70b = LUMEN_70B_D
    f_sae = 8 * d_70b  # 65536
    sae_params = 2 * d_70b * f_sae + f_sae + d_70b
    sae_bf16_gib = (sae_params * 2) / GIB
    assert sae_params == 1_073_815_552
    assert math.isclose(round(sae_bf16_gib, 4), 2.0001, abs_tol=1e-12)

    # Traps para tpot_eff_rounded = 4.043 ms:
    # 1) Omitiu o KV cache (332.5 MiB) no tráfego de B=1 -> (w_bytes/BW*1e3)/s_spec = 4.005 ms
    assert math.isclose(round((w_bytes / H100_BW_BYTES_S * 1e3) / s_spec, 3), 4.005, abs_tol=1e-12)
    # 2) Dividiu por E[#tokens] = 3.3616 esquecendo (gamma*c + 1) = 1.24 -> 3.261 ms
    assert math.isclose(round(tpot_no_spec_ms / e_toks, 3), 3.261, abs_tol=1e-12)
    # 3) Confundiu GiB (34.1983) com GB decimais -> (34.1983/3.35)/s_spec = 3.766 ms
    assert math.isclose(round(((traffic_b1_bytes / GIB) / 3.35) / s_spec, 3), 3.766, abs_tol=1e-12)
    # 4) Informou TPOT sem decodificação especulativa (10.961 ms)
    assert math.isclose(round(tpot_no_spec_ms, 3), 10.961, abs_tol=1e-12)

    return tpot_eff_rounded


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-05.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    ex04 = verify_ex_04()
    verify_ex_05()
    ex06 = verify_ex_06()
    ex07 = verify_ex_07()
    verify_ex_08()
    ex09 = verify_ex_09()
    verify_ex_10()
    ex11 = verify_ex_11()
    verify_ex_12()
    verify_ex_13()
    ex14 = verify_ex_14()

    validate_env_numeric_checks(
        {
            "pratica-parte-05-ex-01": ex01,
            "pratica-parte-05-ex-02": ex02,
            "pratica-parte-05-ex-03": ex03,
            "pratica-parte-05-ex-04": ex04,
            "pratica-parte-05-ex-06": ex06,
            "pratica-parte-05-ex-07": ex07,
            "pratica-parte-05-ex-09": ex09,
            "pratica-parte-05-ex-11": ex11,
            "pratica-parte-05-ex-14": ex14,
        }
    )
    print("pratica_parte_05_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
