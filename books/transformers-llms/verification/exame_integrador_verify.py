from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

# =============================================================================
# Constantes congeladas da familia Lumen-LM e hardware de referencia
# =============================================================================
KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3
TIB = 1024 ** 4
GB_DEC = 10 ** 9
TB_DEC = 10 ** 12

# Hardware de referencia: NVIDIA H100 SXM5 80 GiB (cap10, cap11, cap16, cap18)
H100_VRAM_GIB = 80.0
H100_BF16_FLOPS = 989.0e12       # 989 TFLOP/s BF16 denso
H100_HBM_BW = 3.35e12            # 3,35 TB/s (decimal)
H100_NVLINK_UNI_BW = 450.0e9     # 450 GB/s unidirecional (900 GB/s bidirecional)
H100_I_RIDGE = H100_BF16_FLOPS / H100_HBM_BW  # 295.223880597... FLOP/byte

# Especificacoes congeladas do Lumen-LM (cap07, cap09, cap11, cap12, cap16, cap18)
LUMEN_NANO = dict(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512)
LUMEN_7B = dict(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768)
LUMEN_70B = dict(L=80, d=8192, h=64, n_kv=8, d_ff=28672, V=32768)


def count_lumen_params(
    L: int, d: int, h: int, n_kv: int, d_ff: int, V: int
) -> dict[str, int]:
    """Contabilidade exata de parametros da familia Lumen-LM (cap07, cap09, cap12)."""
    d_k = d // h
    gqa = 2 * d * d + 2 * d * (n_kv * d_k)
    ffn = 3 * d * d_ff
    n_lin_block = gqa + ffn
    norm_block = 2 * d
    block = n_lin_block + norm_block
    non_emb = L * block + d
    emb = V * d
    psi_lin = L * n_lin_block
    psi_emb_norm = 2 * emb + L * norm_block + d
    untied = 2 * emb + non_emb
    assert psi_lin + psi_emb_norm == untied
    return {
        "d_k": d_k,
        "d_kv": n_kv * d_k,
        "gqa": gqa,
        "ffn": ffn,
        "n_lin_block": n_lin_block,
        "norm_block": norm_block,
        "block": block,
        "non_emb": non_emb,
        "emb": emb,
        "psi_lin": psi_lin,
        "psi_emb_norm": psi_emb_norm,
        "tied": emb + non_emb,
        "untied": untied,
    }


P_NANO = count_lumen_params(**LUMEN_NANO)
P_7B = count_lumen_params(**LUMEN_7B)
P_70B = count_lumen_params(**LUMEN_70B)

assert P_7B["untied"] == 5_939_400_704
assert P_7B["psi_lin"] == 5_670_699_008
assert P_7B["psi_emb_norm"] == 268_701_696
assert P_70B["untied"] == 68_989_231_104
assert P_70B["psi_lin"] == 68_451_041_280
assert P_70B["psi_emb_norm"] == 538_189_824


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def lora_params_7lin(L: int, d: int, d_kv: int, d_ff: int, r: int) -> int:
    """Parametros LoRA nas 7 matrizes lineares (Q, K, V, O, gate, up, down) em L blocos."""
    per_block = (2 * (d + d) + 2 * (d + d_kv) + 3 * (d + d_ff)) * r
    return L * per_block


def kv_bytes_per_token(L: int, n_kv: int, d_k: int, b_bytes: float) -> float:
    """Bytes de KV cache por token (Eq. 16.4)."""
    return 2.0 * L * n_kv * d_k * b_bytes


def ring_all_reduce_bytes(msg_bytes: float, P: int) -> float:
    """Volume total enviado/recebido por GPU em 1 Ring All-Reduce (Eq. 11.1)."""
    return 2.0 * ((P - 1) / P) * msg_bytes


def expected_tokens_speculative(alpha: float, gamma: int) -> float:
    """Numero esperado de tokens aceitos por ciclo especulativo (Eq. 17.4)."""
    if math.isclose(alpha, 1.0):
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def speedup_speculative(alpha: float, gamma: int, c: float) -> float:
    """Speedup esperado da decodificacao especulativa (Eq. 17.4)."""
    return expected_tokens_speculative(alpha, gamma) / (1.0 + gamma * c)


# =============================================================================
# Exercicios 01 a 16 do Exame Integrador
# =============================================================================

def verify_ex_01() -> float:
    """Ex 01 (D2, variation_chain, P1+P2+P5: cap01+cap02+cap05+cap16+cap17).

    Fertilidade BPE em portugues propagada para BPB, KV cache GQA/MHA e PagedAttention.
    """
    b_bytes = 12_000
    words = 2_000
    t1, t2 = 4_800, 3_000
    bpb_target = 1.20

    # (a) Fertilidade, taxa de compressao e perda por token para mesma BPB = 1.20
    f1, f2 = t1 / words, t2 / words          # 2.4 e 1.5 tokens/palavra
    r1, r2 = b_bytes / t1, b_bytes / t2      # 2.5 e 4.0 bytes/token
    loss1 = bpb_target * r1 * math.log(2.0)  # 3.0 * ln(2) ~ 2.0794415 nats
    loss2 = bpb_target * r2 * math.log(2.0)  # 4.8 * ln(2) ~ 3.3271065 nats
    ppl1 = math.exp(loss1)                   # 2^3 = 8.0
    ppl2 = math.exp(loss2)                   # 2^4.8 ~ 27.8576

    assert math.isclose(f1, 2.4, abs_tol=1e-12)
    assert math.isclose(f2, 1.5, abs_tol=1e-12)
    assert math.isclose(r1, 2.5, abs_tol=1e-12)
    assert math.isclose(r2, 4.0, abs_tol=1e-12)
    assert math.isclose(ppl1, 8.0, abs_tol=1e-12)
    assert math.isclose(round(ppl2, 4), 27.8576, abs_tol=1e-12)
    assert math.isclose(round(loss1, 4), 2.0794, abs_tol=1e-12)
    assert math.isclose(round(loss2, 4), 3.3271, abs_tol=1e-12)

    # (b) KV cache do Lumen-7B (GQA n_kv=8 vs MHA h=32) em BF16 (b=2)
    kv_tok_gqa = kv_bytes_per_token(32, 8, 128, 2.0)   # 131_072 B = 128 KiB
    kv_tok_mha = kv_bytes_per_token(32, 32, 128, 2.0)  # 524_288 B = 512 KiB
    assert kv_tok_gqa == 128 * KIB
    assert kv_tok_mha == 512 * KIB

    kv_seq1_gqa_mib = (t1 * kv_tok_gqa) / MIB   # 600 MiB
    kv_seq2_gqa_mib = (t2 * kv_tok_gqa) / MIB   # 375 MiB
    kv_seq1_mha_mib = (t1 * kv_tok_mha) / MIB   # 2400 MiB
    kv_seq2_mha_mib = (t2 * kv_tok_mha) / MIB   # 1500 MiB
    assert math.isclose(kv_seq1_gqa_mib, 600.0, abs_tol=1e-12)
    assert math.isclose(kv_seq2_gqa_mib, 375.0, abs_tol=1e-12)
    assert math.isclose(kv_seq1_mha_mib, 2400.0, abs_tol=1e-12)
    assert math.isclose(kv_seq2_mha_mib, 1500.0, abs_tol=1e-12)

    # (c) PagedAttention com B_bloco = 16 tokens em pool de 48 GiB
    b_block = 16
    block_mib = (b_block * kv_tok_gqa) / MIB    # 2 MiB por bloco
    pool_mib = 48 * 1024                        # 49_152 MiB
    pool_blocks = int(pool_mib // block_mib)    # 24_576 blocos

    n_blocks_1 = math.ceil(t1 / b_block)        # 300 blocos (desperdicio 0)
    n_blocks_2 = math.ceil(t2 / b_block)        # 188 blocos (desperdicio 8 tokens = 1 MiB)
    waste_2_tokens = n_blocks_2 * b_block - t2  # 8 tokens
    assert n_blocks_1 == 300
    assert n_blocks_2 == 188
    assert waste_2_tokens == 8

    cap_1 = pool_blocks // n_blocks_1           # 81 sequencias
    cap_2 = pool_blocks // n_blocks_2           # 130 sequencias
    gain_seqs = cap_2 - cap_1                   # 49 sequencias extras
    assert cap_1 == 81
    assert cap_2 == 130
    assert gain_seqs == 49

    # Traps:
    # 1) Esquecer o teto de blocos em T2 (3000/16 = 187.5 -> 49152 // 375 = 131 -> 131 - 81 = 50)
    trap_no_ceil = int(pool_mib // kv_seq2_gqa_mib) - int(pool_mib // kv_seq1_gqa_mib)
    assert trap_no_ceil == 50
    # 2) Usar MHA (n_kv=32) em vez de GQA (n_kv=8): pool de 6144 blocos -> 6144//300=20, 6144//188=32 -> 12
    pool_blocks_mha = int(pool_mib // ((b_block * kv_tok_mha) / MIB))
    trap_mha = (pool_blocks_mha // n_blocks_2) - (pool_blocks_mha // n_blocks_1)
    assert trap_mha == 12
    # 3) Informar a capacidade total de T2 (130) em vez do ganho (49)
    assert cap_2 == 130
    # 4) Esquecer o fator 2 (K e V) ou BF16 -> dobra a capacidade: 261 - 163 = 98
    trap_half_kv = (2 * pool_blocks // n_blocks_2) - (2 * pool_blocks // n_blocks_1)
    assert trap_half_kv == 98

    return float(gain_seqs)


def verify_ex_02() -> None:
    """Ex 02 (D2, claim_eval, P1+P2+P3: cap03+cap07+cap08).

    Fluxo residual Pre-RMSNorm, inicializacao 1/sqrt(2L) e weight tying ao dobrar L vs. d.
    """
    rng = np.random.default_rng(2026)
    sigma_e = 0.02
    sigma_sub_unit = 1.0  # variancia unitaria por subcamada antes da escala 1/sqrt(2L)

    def simulate_logit_var(L: int, d: int, V: int = 256, n_samples: int = 4000) -> tuple[float, float]:
        # x^(0) com variancia sigma_e^2
        x = rng.normal(0.0, sigma_e, size=(n_samples, d))
        scale = 1.0 / math.sqrt(2 * L)
        for _ in range(2 * L):
            # Cada subcamada (atencao ou FFN) recebe vetor de RMS=1 e projeta com escala 1/sqrt(2L)
            delta = rng.normal(0.0, sigma_sub_unit * scale, size=(n_samples, d))
            x = x + delta
        var_x_final = float(np.var(x))
        # RMSNorm_final com gamma = 1
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-6)
        x_norm = x / rms
        # Weight tying W_U = W_E^T, com entradas i.i.d. N(0, sigma_e^2)
        W_E = rng.normal(0.0, sigma_e, size=(V, d))
        logits = np.einsum("nd,vd->nv", x_norm, W_E)
        var_logits = float(np.var(logits))
        return var_x_final, var_logits

    var_x_32_128, var_z_32_128 = simulate_logit_var(L=32, d=128)
    var_x_64_128, var_z_64_128 = simulate_logit_var(L=64, d=128)
    var_x_32_256, var_z_32_256 = simulate_logit_var(L=32, d=256)

    # Teoria: Var(x^(L)) = sigma_e^2 + 1.0 = 1.0004 (invariante em L e d)
    expected_var_x = sigma_e ** 2 + 1.0
    assert abs(var_x_32_128 - expected_var_x) < 0.02
    assert abs(var_x_64_128 - expected_var_x) < 0.02
    assert abs(var_x_32_256 - expected_var_x) < 0.02

    # Teoria: Var(z_v) = d * sigma_e^2 -> 0.0512 para d=128, 0.1024 para d=256
    assert abs(var_z_32_128 - 128 * sigma_e ** 2) < 0.004
    assert abs(var_z_64_128 - 128 * sigma_e ** 2) < 0.004
    assert abs(var_z_32_256 - 256 * sigma_e ** 2) < 0.008
    # Dobrar L preserva Var(z_v); dobrar d dobra Var(z_v)!
    assert abs(var_z_64_128 / var_z_32_128 - 1.0) < 0.08
    assert abs(var_z_32_256 / var_z_32_128 - 2.0) < 0.12

    # Caso numerico da solucao (Lumen-7B d=4096 vs d=8192 com sigma_E = 0.02):
    var_z_4096 = 4096 * (0.02 ** 2)   # 1.6384, std = 1.28
    var_z_8192 = 8192 * (0.02 ** 2)   # 3.2768, std ~ 1.8102
    assert math.isclose(var_z_4096, 1.6384, abs_tol=1e-12)
    assert math.isclose(var_z_8192, 3.2768, abs_tol=1e-12)
    assert math.isclose(math.sqrt(var_z_4096), 1.28, abs_tol=1e-12)


def verify_ex_03() -> float:
    """Ex 03 (D2, critique, P2+P3+P5: cap04+cap05+cap10+cap16).

    Auditoria de relatorio sobre FlashAttention e roofline de decode no Lumen-7B.
    """
    psi = P_7B["untied"]
    B = 4
    T = 4096
    b = 2  # BF16 / FP16

    weights_bytes = b * psi
    kv_bytes_gqa = kv_bytes_per_token(32, 8, 128, b) * T * B  # 2.0 GiB exatos
    total_bytes = weights_bytes + kv_bytes_gqa
    flops_decode = 2 * psi * B

    assert math.isclose(kv_bytes_gqa / GIB, 2.0, abs_tol=1e-12)
    assert math.isclose(round(weights_bytes / GIB, 4), 11.0630, abs_tol=1e-12)
    assert math.isclose(round(total_bytes / GIB, 4), 13.0630, abs_tol=1e-12)

    i_decode = flops_decode / total_bytes
    i_decode_rounded = round(i_decode, 4)
    assert math.isclose(i_decode_rounded, 3.3876, abs_tol=1e-12)

    # Fracao de trafego dos pesos vs KV cache e teto de Amdahl
    frac_weights = weights_bytes / total_bytes  # 0.846896...
    frac_kv = kv_bytes_gqa / total_bytes        # 0.153104...
    amdahl_max_speedup = 1.0 / frac_weights     # 1.18078...
    assert math.isclose(round(frac_weights * 100, 2), 84.69, abs_tol=1e-12)
    assert math.isclose(round(frac_kv * 100, 2), 15.31, abs_tol=1e-12)
    assert math.isclose(round(amdahl_max_speedup, 2), 1.18, abs_tol=1e-12)

    # Tempo minimo de HBM por passo de decode na H100 (3.35 TB/s)
    t_hbm_ms = (total_bytes / H100_HBM_BW) * 1e3  # 4.18695 ms
    t_comp_ms = (flops_decode / H100_BF16_FLOPS) * 1e3  # 0.04804 ms
    assert math.isclose(round(t_hbm_ms, 2), 4.19, abs_tol=1e-12)
    assert math.isclose(round(t_comp_ms, 4), 0.0480, abs_tol=1e-12)

    # Traps:
    # 1) Ignorar M_KV -> 2*Psi*B / (2*Psi) = B = 4.0000
    assert math.isclose(flops_decode / weights_bytes, 4.0, abs_tol=1e-12)
    # 2) Usar MHA (n_kv=32 -> M_KV = 8 GiB) em vez de GQA (n_kv=8 -> 2 GiB)
    kv_bytes_mha = kv_bytes_per_token(32, 32, 128, b) * T * B
    trap_mha = round(flops_decode / (weights_bytes + kv_bytes_mha), 4)
    assert math.isclose(trap_mha, 2.3214, abs_tol=1e-12)
    # 3) Esquecer o fator b=2 bytes nos pesos (usar Psi + M_KV)
    trap_no_b_weights = round(flops_decode / (psi + kv_bytes_gqa), 4)
    assert math.isclose(trap_no_b_weights, 5.8756, abs_tol=1e-12)
    # 4) Esquecer B=4 no numerador (usar 2*Psi / (2*Psi + M_KV))
    trap_no_B = round((2 * psi) / total_bytes, 4)
    assert math.isclose(trap_no_B, 0.8469, abs_tol=1e-12)

    return i_decode_rounded


def verify_ex_04() -> float:
    """Ex 04 (D3, construct, P1+P2+P5: cap01+cap03+cap07+cap16+cap19).

    Temperatura na softmax, NLL/Gibbs, ECE e Logit Lens sem RMSNorm_final.
    """
    dz = math.log(9.0)  # sigma(dz) = 9/10 = 0.90
    a = 0.75            # acuracia real = 3/4

    p1 = sigmoid(dz)
    assert math.isclose(p1, 0.90, abs_tol=1e-12)

    ece_1 = abs(a - p1)  # 0.15
    nll_1 = -(a * math.log(p1) + (1.0 - a) * math.log(1.0 - p1))
    assert math.isclose(ece_1, 0.15, abs_tol=1e-12)
    assert math.isclose(round(nll_1, 4), 0.6547, abs_tol=1e-12)

    # Condicao de calibracao exata e minimo da NLL: sigma(dz / tau*) = a
    # dz / tau* = ln(a / (1 - a)) = ln(3) => tau* = ln(9) / ln(3) = 2.0
    tau_star = dz / math.log(a / (1.0 - a))
    assert math.isclose(tau_star, 2.0, abs_tol=1e-12)

    p_star = sigmoid(dz / tau_star)
    ece_star = abs(a - p_star)
    nll_star = -(a * math.log(p_star) + (1.0 - a) * math.log(1.0 - p_star))
    kl_gain = a * math.log(a / p1) + (1.0 - a) * math.log((1.0 - a) / (1.0 - p1))
    assert math.isclose(p_star, 0.75, abs_tol=1e-12)
    assert math.isclose(ece_star, 0.0, abs_tol=1e-12)
    assert math.isclose(nll_1 - nll_star, kl_gain, abs_tol=1e-12)
    assert math.isclose(round(nll_star, 4), 0.5623, abs_tol=1e-12)
    assert math.isclose(round(kl_gain, 4), 0.0923, abs_tol=1e-12)

    # Verificar que d(NLL)/d(tau) = 0 em tau* = 2.0 e d^2(NLL)/d(tau)^2 > 0
    def nll_of_tau(tau: float) -> float:
        p = sigmoid(dz / tau)
        return -(a * math.log(p) + (1.0 - a) * math.log(1.0 - p))

    eps = 1e-6
    grad_num = (nll_of_tau(tau_star + eps) - nll_of_tau(tau_star - eps)) / (2 * eps)
    hess_num = (nll_of_tau(tau_star + eps) - 2 * nll_of_tau(tau_star) + nll_of_tau(tau_star - eps)) / (eps ** 2)
    assert abs(grad_num) < 1e-8
    assert hess_num > 0.0

    # (c) Logit Lens sem RMSNorm_final: dobrar a norma do vetor residual equivale a tau = 0.5
    z_vec = np.array([2.0, 0.5, -0.5, -2.0], dtype=np.float64)
    def softmax_ent(z: np.ndarray) -> float:
        e = np.exp(z - np.max(z))
        p = e / np.sum(e)
        return float(-np.sum(p * np.log(p)))

    h_base = softmax_ent(z_vec)
    h_2x = softmax_ent(2.0 * z_vec)
    assert h_2x < h_base  # Prop. 16.1: crescer a norma reduz entropia como diminuir tau

    # Traps:
    # 1) Razao linear p1 / a = 0.90 / 0.75 = 1.2
    assert math.isclose(p1 / a, 1.2, abs_tol=1e-12)
    # 2) Inverteu tau*: ln(3)/ln(9) = 0.5
    assert math.isclose(1.0 / tau_star, 0.5, abs_tol=1e-12)
    # 3) Razao de chances sem logaritmo: 9 / 3 = 3.0
    assert math.isclose(9.0 / 3.0, 3.0, abs_tol=1e-12)
    # 4) Informou o ECE inicial (0.15)
    assert math.isclose(ece_1, 0.15, abs_tol=1e-12)

    return round(tau_star, 4)


def verify_ex_05() -> float:
    """Ex 05 (D3, synthesis, P2+P3+P5: cap05+cap06+cap10+cap16).

    GQA + RoPE NTK-aware + FlashAttention + Roofline de decode sob T=32768 no Lumen-7B.
    """
    psi = P_7B["untied"]
    L, d, h, n_kv, d_k = 32, 4096, 32, 8, 128
    theta_0 = 10_000.0
    t_train = 4_096
    t_ext = 32_768
    s = t_ext / t_train  # 8.0

    # (a) Base NTK-aware e comprimento de onda maximo (i = d_k/2 - 1 = 63)
    theta_ntk = theta_0 * (s ** (d_k / (d_k - 2)))
    lam_max_old = 2.0 * math.pi * (theta_0 ** ((d_k - 2) / d_k))
    lam_max_new = 2.0 * math.pi * (theta_ntk ** ((d_k - 2) / d_k))
    assert math.isclose(round(theta_ntk, 2), 82684.62, abs_tol=1e-12)
    assert math.isclose(lam_max_new / lam_max_old, s, rel_tol=1e-12)
    assert math.isclose(round(lam_max_old, 1), 54410.1, abs_tol=1e-12)
    assert math.isclose(round(lam_max_new, 1), 435281.1, abs_tol=1e-12)

    # (b) KV cache por sequencia em BF16 para T = 32768 (GQA vs MHA)
    kv_1seq_gqa_bytes = kv_bytes_per_token(L, n_kv, d_k, 2.0) * t_ext  # 4.0 GiB
    kv_1seq_mha_bytes = kv_bytes_per_token(L, h, d_k, 2.0) * t_ext     # 16.0 GiB
    assert math.isclose(kv_1seq_gqa_bytes / GIB, 4.0, abs_tol=1e-12)
    assert math.isclose(kv_1seq_mha_bytes / GIB, 16.0, abs_tol=1e-12)

    # (c) Matriz S de atencao padrao em prefill (1 camada, B=1, BF16) vs FlashAttention (m, l FP32)
    s_mat_gib = (h * (t_ext ** 2) * 2) / GIB  # 64.0 GiB
    flash_aux_mib = (2 * h * t_ext * 4) / MIB  # 8.0 MiB (m e l em FP32)
    assert math.isclose(s_mat_gib, 64.0, abs_tol=1e-12)
    assert math.isclose(flash_aux_mib, 8.0, abs_tol=1e-12)

    # (d) Lote maximo B_max na H100 (80 GiB - pesos BF16 - 8 GiB reserva) e I_decode
    weights_gib = (2 * psi) / GIB  # 11.0630... GiB
    reserve_gib = 8.0
    avail_kv_gib = H100_VRAM_GIB - weights_gib - reserve_gib  # 60.9370... GiB
    b_max = int(avail_kv_gib // (kv_1seq_gqa_bytes / GIB))  # 15 sequencias
    assert b_max == 15

    kv_total_bytes = b_max * kv_1seq_gqa_bytes  # 60.0 GiB
    total_hbm_bytes = 2 * psi + kv_total_bytes
    i_decode = (2 * psi * b_max) / total_hbm_bytes
    i_asymp = (2 * psi) / kv_1seq_gqa_bytes  # teto quando B -> inf
    i_decode_rounded = round(i_decode, 4)

    assert math.isclose(i_decode_rounded, 2.3352, abs_tol=1e-12)
    assert math.isclose(round(i_asymp, 4), 2.7657, abs_tol=1e-12)
    assert i_decode < H100_I_RIDGE

    # Traps:
    # 1) Ignorar o KV cache no denominador -> I = B_max = 15.0
    assert math.isclose((2 * psi * b_max) / (2 * psi), 15.0, abs_tol=1e-12)
    # 2) Esquecer a reserva de 8 GiB -> B_max = floor(68.937 / 4) = 17 -> I = 2.3787
    b_max_no_res = int((H100_VRAM_GIB - weights_gib) // 4.0)
    assert b_max_no_res == 17
    trap_no_res = round((2 * psi * b_max_no_res) / (2 * psi + b_max_no_res * kv_1seq_gqa_bytes), 4)
    assert math.isclose(trap_no_res, 2.3787, abs_tol=1e-12)
    # 3) Usar MHA (16 GiB/seq -> B_max = 3) -> I = 0.5619
    b_max_mha = int(avail_kv_gib // 16.0)
    assert b_max_mha == 3
    trap_mha = round((2 * psi * b_max_mha) / (2 * psi + b_max_mha * kv_1seq_mha_bytes), 4)
    assert math.isclose(trap_mha, 0.5619, abs_tol=1e-12)
    # 4) Informar o teto assintotico 2*Psi / M_KV,1 = 2.7657
    assert math.isclose(round(i_asymp, 4), 2.7657, abs_tol=1e-12)

    return i_decode_rounded


def verify_ex_06() -> float:
    """Ex 06 (D3, variation_chain, P2+P3: cap04+cap07+cap08+cap09).

    Lumen-7B denso vs. Lumen-MoE-8x2: parametros totais/ativos, FLOPs, memoria e colapso.
    """
    L, d, h, n_kv, d_ff, V = 32, 4096, 32, 8, 11008, 32768
    E, k = 8, 2

    gqa = P_7B["gqa"]                # 41_943_040
    ffn_1 = P_7B["ffn"]              # 135_266_304
    router = d * E                   # 32_768
    norm_block = P_7B["norm_block"]  # 8_192
    emb_unemb_final = 2 * V * d + d  # 268_439_552

    # (a) Parametros totais vs ativos por token no MoE-8x2
    block_tot = gqa + router + E * ffn_1 + norm_block      # 1_124_114_432
    block_act = gqa + router + k * ffn_1 + norm_block      # 312_516_608
    psi_tot = L * block_tot + emb_unemb_final              # 36_240_101_376
    psi_act = L * block_act + emb_unemb_final              # 10_268_971_008
    ratio_tot_act = psi_tot / psi_act
    ratio_rounded = round(ratio_tot_act, 4)

    assert psi_tot == 36_240_101_376
    assert psi_act == 10_268_971_008
    assert math.isclose(ratio_rounded, 3.5291, abs_tol=1e-12)

    # (b) FLOPs de treino por token em T = 8192 (Eq. 9.2 causal: 6*N_lin + 6*d*T por bloco + 6*V*d de W_U)
    T = 8_192
    n_lin_dense_block = gqa + ffn_1
    n_lin_moe_act_block = gqa + router + k * ffn_1
    flops_tok_dense = L * (6 * n_lin_dense_block + 6 * d * T) + 6 * V * d
    flops_tok_moe = L * (6 * n_lin_moe_act_block + 6 * d * T) + 6 * V * d
    flops_ratio = flops_tok_moe / flops_tok_dense  # ~1.6294
    assert math.isclose(round(flops_tok_dense / 1e9, 3), 41.272, abs_tol=1e-12)
    assert math.isclose(round(flops_tok_moe / 1e9, 3), 67.249, abs_tol=1e-12)
    assert math.isclose(round(flops_ratio, 4), 1.6294, abs_tol=1e-12)

    # (c) Memoria estatica de treino 16*Psi em GiB
    mem_dense_gib = (16 * P_7B["untied"]) / GIB  # 88.5040 GiB
    mem_moe_gib = (16 * psi_tot) / GIB           # 540.0196 GiB
    mem_ratio = mem_moe_gib / mem_dense_gib      # 6.1016x
    assert math.isclose(round(mem_dense_gib, 2), 88.50, abs_tol=1e-12)
    assert math.isclose(round(mem_moe_gib, 2), 540.02, abs_tol=1e-12)
    assert math.isclose(round(mem_ratio, 4), 6.1016, abs_tol=1e-12)

    # (d) Colapso de roteamento top-2 (f1=f2=0.5, P1=P2=0.5, 6 especialistas ociosos): Eq. 7.7 e AdamW
    alpha_aux = 0.01
    l_aux_uniform = alpha_aux * E * sum((1.0 / E) * (1.0 / E) for _ in range(E))  # alpha_aux = 0.01
    l_aux_collapse_top2 = alpha_aux * E * (0.5 * 0.5 + 0.5 * 0.5)                 # (E/k)*alpha_aux = 4*alpha_aux = 0.04
    assert math.isclose(l_aux_collapse_top2 / l_aux_uniform, E / k, abs_tol=1e-12)
    assert math.isclose(l_aux_collapse_top2 / l_aux_uniform, 4.0, abs_tol=1e-12)

    # AdamW em 100 passos com g_t = 0, eta = 3e-4, lambda = 0.1
    w0 = 1.0
    w100 = w0 * ((1.0 - 3e-4 * 0.1) ** 100)
    assert w100 < w0
    assert math.isclose(round(w100, 5), 0.99700, abs_tol=1e-12)

    # Traps:
    # 1) Achar que a razao e simplesmente E / k = 8 / 2 = 4.0000
    assert math.isclose(E / k, 4.0, abs_tol=1e-12)
    # 2) Esquecer embeddings/unembedding (so os 32 blocos: 35_971_661_824 / 10_000_531_456 = 3.5970)
    trap_no_emb = round((L * block_tot) / (L * block_act), 4)
    assert math.isclose(trap_no_emb, 3.5970, abs_tol=1e-12)
    # 3) Dividir Psi_tot do MoE por Psi do Lumen-7B denso (6.1016)
    assert math.isclose(round(psi_tot / P_7B["untied"], 4), 6.1016, abs_tol=1e-12)
    # 4) Inverter a razao (Psi_at / Psi_tot = 0.2834)
    assert math.isclose(round(psi_act / psi_tot, 4), 0.2834, abs_tol=1e-12)

    return ratio_rounded


def verify_ex_07() -> None:
    """Ex 07 (D3, critique, P2+P3+P4: cap07+cap08+cap12+cap14).

    Auditoria de 4 decisoes no pipeline pre-treino + LoRA + DPO do Lumen-Nano em PyTorch.
    """
    torch.manual_seed(7)

    # Decisao I (DEFEITUOSA): LoRA com A=0 e B=0 -> gradientes identicamente nulos
    d, r = 16, 4
    W0 = torch.randn(d, d)
    A_zero = torch.zeros(d, r, requires_grad=True)
    B_zero = torch.zeros(r, d, requires_grad=True)
    x = torch.randn(4, d)
    y_target = torch.randn(4, d)
    y = x @ (W0 + (2.0 / r) * (A_zero @ B_zero))
    loss = F.mse_loss(y, y_target)
    loss.backward()
    assert torch.allclose(A_zero.grad, torch.zeros_like(A_zero))
    assert torch.allclose(B_zero.grad, torch.zeros_like(B_zero))

    # Correcao: A aleatorio, B=0 -> grad_B != 0 no passo 1, depois grad_A != 0 no passo 2
    A_ok = (torch.randn(d, r) * 0.05).detach().requires_grad_(True)
    B_ok = torch.zeros(r, d, requires_grad=True)
    y_ok = x @ (W0 + (2.0 / r) * (A_ok @ B_ok))
    F.mse_loss(y_ok, y_target).backward()
    assert torch.allclose(A_ok.grad, torch.zeros_like(A_ok))
    assert float(B_ok.grad.abs().max()) > 1e-3

    # Decisao II (DEFEITUOSA): Adam+L2 acopla decaimento ao pre-condicionador 1/sqrt(v_hat)
    eta, lam, eps = 1e-3, 0.1, 1e-8
    theta_val = 1.0
    g_small, g_large = 1e-4, 1.0
    # Apos 1 passo (m_hat = g_eff, v_hat = g_eff^2 -> passo efetivo no Adam+L2):
    # Com v_hat dominado por g historico (Prop. 8.1): decaimento efetivo = eta * lam * theta / (|g| + eps)
    decay_small = eta * (lam * theta_val) / (g_small + eps)
    decay_large = eta * (lam * theta_val) / (g_large + eps)
    assert decay_small / decay_large > 9000.0  # distorcao de ~10^4x contra peso de gradiente pequeno!

    # Decisao III (INVARIANTE/CORRETA matematicamente em DPO deterministico):
    beta = 0.2
    lp_th_x, lp_ref_x = -22.5, -24.1
    lp_th_w, lp_ref_w = -12.0, -14.0
    lp_th_l, lp_ref_l = -30.0, -31.0
    margin_masked = beta * ((lp_th_w - lp_ref_w) - (lp_th_l - lp_ref_l))
    margin_unmasked = beta * (((lp_th_x + lp_th_w) - (lp_ref_x + lp_ref_w)) - ((lp_th_x + lp_th_l) - (lp_ref_x + lp_ref_l)))
    assert math.isclose(margin_masked, margin_unmasked, abs_tol=1e-12)

    # Decisao IV (DEFEITUOSA): Pre-RMSNorm sem escala 1/sqrt(2L) faz Var(x^(L)) crescer linearmente com L
    rng = np.random.default_rng(17)
    L_deep = 64
    x_unscaled = rng.normal(0.0, 0.02, size=(2000, 64))
    x_scaled = x_unscaled.copy()
    for _ in range(2 * L_deep):
        delta = rng.normal(0.0, 1.0, size=(2000, 64))
        x_unscaled = x_unscaled + delta
        x_scaled = x_scaled + delta / math.sqrt(2 * L_deep)
    assert np.var(x_unscaled) > 100.0 * np.var(x_scaled)  # ~128x maior!


def verify_ex_08() -> float:
    """Ex 08 (D3, claim_eval, P1+P3+P5: cap02+cap03+cap09+cap16).

    Avaliacao de tese: aumentar |V| de 32768 para 131072 no Lumen-7B vs. ciclo de vida e memoria.
    """
    d = 4096
    V1, V2 = 32_768, 131_072
    psi1 = P_7B["untied"]
    emb1 = V1 * d
    emb2 = V2 * d
    delta_emb = emb2 - emb1  # 402_653_184

    psi2 = psi1 + 2 * delta_emb  # 6_744_707_072 (+13.56%)
    assert psi2 == 6_744_707_072
    mem_inc_pct = ((psi2 - psi1) / psi1) * 100.0
    assert math.isclose(round(mem_inc_pct, 2), 13.56, abs_tol=1e-12)

    # Parametros que entram em matmul por token (corpo + W_U; exclui lookup W_E)
    n_mm1 = psi1 - emb1  # 5_805_182_976
    n_mm2 = psi2 - emb2  # 6_207_836_160
    assert n_mm1 == 5_805_182_976
    assert n_mm2 == 6_207_836_160

    flop_inc_pct = ((n_mm2 - n_mm1) / n_mm1) * 100.0  # +6.9361%
    assert math.isclose(round(flop_inc_pct, 2), 6.94, abs_tol=1e-12)

    # Reducao minima de tokens delta_min (%) para empatar C_total = (6D + 2D_inf) * N_matmul:
    # N_mm2 * (1 - delta) = N_mm1  =>  delta_min = 1 - N_mm1 / N_mm2
    delta_min_pct = (1.0 - n_mm1 / n_mm2) * 100.0
    delta_min_rounded = round(delta_min_pct, 2)
    assert math.isclose(delta_min_rounded, 6.49, abs_tol=1e-12)

    # Cenario com reducao de 15% nos tokens (fator 0.85): ganho liquido em FLOPs = 1 - 1.06936*0.85 = 9.10%
    ratio_15 = (n_mm2 / n_mm1) * 0.85
    assert math.isclose(round((1.0 - ratio_15) * 100.0, 2), 9.10, abs_tol=1e-12)
    # Cenario com reducao de apenas 5% nos tokens: prejuizo de +1.59% em FLOPs!
    ratio_05 = (n_mm2 / n_mm1) * 0.95
    assert ratio_05 > 1.0
    assert math.isclose(round((ratio_05 - 1.0) * 100.0, 2), 1.59, abs_tol=1e-12)

    # Memoria estatica BF16 (2*Psi) sobe de 11.06 GiB para 12.56 GiB
    assert math.isclose(round((2 * psi1) / GIB, 2), 11.06, abs_tol=1e-12)
    assert math.isclose(round((2 * psi2) / GIB, 2), 12.56, abs_tol=1e-12)

    # Traps:
    # 1) Incluir W_E no matmul (usar Psi total: 1 - psi1/psi2 = 11.94%)
    trap_with_we = round((1.0 - psi1 / psi2) * 100.0, 2)
    assert math.isclose(trap_with_we, 11.94, abs_tol=1e-12)
    # 2) Informar o aumento relativo (n_mm2 - n_mm1)/n_mm1 = 6.94% em vez de (n_mm2 - n_mm1)/n_mm2
    assert math.isclose(round(flop_inc_pct, 2), 6.94, abs_tol=1e-12)
    # 3) Informar o aumento de memoria estatica (13.56%)
    assert math.isclose(round(mem_inc_pct, 2), 13.56, abs_tol=1e-12)
    # 4) Informar o ganho liquido no cenario de 15% (9.10%)
    assert math.isclose(round((1.0 - ratio_15) * 100.0, 2), 9.10, abs_tol=1e-12)

    return delta_min_rounded


def verify_ex_09() -> float:
    """Ex 09 (D4, synthesis, P3+P4+P5: cap09+cap11+cap12+cap18).

    Ciclo completo do Lumen-70B: Chinchilla, Paralelismo 3D+ZeRO-1, QLoRA e AWQ 4-bit.
    """
    psi = P_70B["untied"]
    psi_lin = P_70B["psi_lin"]
    psi_emb_norm = P_70B["psi_emb_norm"]

    # (a) Pre-treino Chinchilla (D = 20*Psi) em 512 H100 a 45% MFU
    D_ch = 20.0 * psi
    C_ch = 6.0 * psi * D_ch
    eff_flops = 512 * H100_BF16_FLOPS * 0.45
    days_ch = (C_ch / eff_flops) / 86_400.0
    assert math.isclose(round(D_ch / 1e12, 4), 1.3798, abs_tol=1e-12)
    assert math.isclose(round(C_ch / 1e23, 4), 5.7114, abs_tol=1e-12)
    assert math.isclose(round(days_ch, 2), 29.01, abs_tol=1e-12)

    # (b) Paralelismo 3D (N_t=8, N_p=8, N_d=8) + ZeRO-1 (Eq. 11.6) e bolha 1F1B com m=32 (Eq. 11.4)
    nt, np_, nd, m_micro = 8, 8, 8, 32
    mem_3d_z1_gib = ((4.0 * psi) / (nt * np_) + (12.0 * psi) / (nt * np_ * nd)) / GIB
    bubble_1f1b = (np_ - 1) / (m_micro + np_ - 1)  # 7/39 ~ 17.95%
    assert math.isclose(round(mem_3d_z1_gib, 4), 5.5216, abs_tol=1e-12)
    assert math.isclose(round(bubble_1f1b * 100.0, 2), 17.95, abs_tol=1e-12)

    # (c) QLoRA (NF4 dupla quantizacao B1=64, B2=256 + LoRA r=16 nas 7 matrizes lineares)
    b_dq = 4.0 + 8.0 / 64.0 + 32.0 / (64.0 * 256.0)  # 4.126953125 bits/peso
    psi_lora = lora_params_7lin(80, 8192, 1024, 28672, r=16)  # 207_093_760
    assert psi_lora == 207_093_760
    mem_qlora_bytes = (b_dq / 8.0) * psi_lin + 2.0 * psi_emb_norm + 16.0 * psi_lora
    mem_qlora_gib = mem_qlora_bytes / GIB
    assert math.isclose(round(mem_qlora_gib, 4), 36.9751, abs_tol=1e-12)
    assert mem_qlora_gib < H100_VRAM_GIB  # cabe em 1 H100 de 80 GiB!

    # (d) Inferencia AWQ INT4 simetrica por grupo g=128 (b_s=16 bits) em psi_lin + BF16 em psi_emb_norm
    b_awq = 4.0 + 16.0 / 128.0  # 4.125 bits/peso
    mem_awq_bytes = (b_awq / 8.0) * psi_lin + 2.0 * psi_emb_norm
    mem_awq_gib = mem_awq_bytes / GIB
    mem_awq_rounded = round(mem_awq_gib, 4)
    assert math.isclose(b_awq, 4.125, abs_tol=1e-12)
    assert math.isclose(mem_awq_rounded, 33.8736, abs_tol=1e-12)

    # Traps:
    # 1) Esquecer embeddings/unembedding/normas em BF16 (so psi_lin em AWQ = 32.8711 GiB)
    trap_no_emb = round(((b_awq / 8.0) * psi_lin) / GIB, 4)
    assert math.isclose(trap_no_emb, 32.8711, abs_tol=1e-12)
    # 2) Esquecer sobrecarga de escala b_s/g (usar 4.0 bits em psi_lin + BF16 em emb/norm = 32.8775 GiB)
    trap_no_scale = round(((4.0 / 8.0) * psi_lin + 2.0 * psi_emb_norm) / GIB, 4)
    assert math.isclose(trap_no_scale, 32.8775, abs_tol=1e-12)
    # 3) Quantizar tambem embeddings/normas em 4.125 bits (33.1295 GiB)
    trap_all_4bit = round(((b_awq / 8.0) * psi) / GIB, 4)
    assert math.isclose(trap_all_4bit, 33.1295, abs_tol=1e-12)
    # 4) Dividir por 10^9 (GB decimal) em vez de 2^30 (GiB binario): 36.3714
    trap_decimal = round(mem_awq_bytes / GB_DEC, 4)
    assert math.isclose(trap_decimal, 36.3714, abs_tol=1e-12)

    return mem_awq_rounded


def verify_ex_10() -> float:
    """Ex 10 (D4, construct, P2+P3: cap04+cap06+cap10+cap11).

    Context Parallelism (Ring Attention) sobre FlashAttention + RoPE no Lumen-7B.
    """
    T = 65_536
    N_c = 4
    T_c = T // N_c  # 16_384
    n_kv, h, d_k = 8, 32, 128

    # (a) Equivalencia numerica do online softmax em anel sobre N_c=4 blocos (escala didatica T=32, d_k=8)
    rng = np.random.default_rng(10)
    T_sim, d_sim = 32, 8
    Q = rng.normal(size=(T_sim, d_sim))
    K = rng.normal(size=(T_sim, d_sim))
    V = rng.normal(size=(T_sim, d_sim))

    # Aplica RoPE com indices globais 0..T_sim-1
    def apply_rope(x: np.ndarray, pos: np.ndarray, theta: float = 10_000.0) -> np.ndarray:
        out = np.empty_like(x)
        half = x.shape[-1] // 2
        freqs = theta ** (-2.0 * np.arange(half) / x.shape[-1])
        angles = pos[:, None] * freqs[None, :]
        c, s_ang = np.cos(angles), np.sin(angles)
        x0, x1 = x[:, 0::2], x[:, 1::2]
        out[:, 0::2] = x0 * c - x1 * s_ang
        out[:, 1::2] = x0 * s_ang + x1 * c
        return out

    pos_global = np.arange(T_sim)
    Q_r = apply_rope(Q, pos_global)
    K_r = apply_rope(K, pos_global)

    # Referencia global causal
    scores = np.einsum("id,jd->ij", Q_r, K_r) / math.sqrt(d_sim)
    mask = np.triu(np.ones((T_sim, T_sim), dtype=bool), k=1)
    scores[mask] = -np.inf
    probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    probs /= np.sum(probs, axis=-1, keepdims=True)
    O_ref = np.einsum("ij,jd->id", probs, V)

    # Simulacao Ring Attention (4 GPUs, online softmax bloco a bloco com mascara causal global)
    chunk = T_sim // N_c
    O_ring = np.zeros_like(O_ref)
    for r_gpu in range(N_c):
        q_idx = np.arange(r_gpu * chunk, (r_gpu + 1) * chunk)
        q_loc = Q_r[q_idx]
        m_i = np.full((chunk, 1), -np.inf)
        l_i = np.zeros((chunk, 1))
        o_i = np.zeros((chunk, d_sim))
        for step in range(N_c):
            src = (r_gpu - step) % N_c
            k_idx = np.arange(src * chunk, (src + 1) * chunk)
            # Mascara causal: so atende onde k_idx <= q_idx
            valid = k_idx[None, :] <= q_idx[:, None]
            if not np.any(valid):
                continue
            s_blk = np.einsum("id,jd->ij", q_loc, K_r[k_idx]) / math.sqrt(d_sim)
            s_blk = np.where(valid, s_blk, -np.inf)
            m_blk = np.max(s_blk, axis=-1, keepdims=True)
            m_new = np.maximum(m_i, m_blk)
            alpha = np.where(np.isneginf(m_i), 0.0, np.exp(m_i - m_new))
            p_blk = np.where(np.isneginf(s_blk), 0.0, np.exp(s_blk - m_new))
            l_new = alpha * l_i + np.sum(p_blk, axis=-1, keepdims=True)
            o_i = alpha * o_i + np.einsum("ij,jd->id", p_blk, V[k_idx])
            m_i, l_i = m_new, l_new
        O_ring[q_idx] = o_i / l_i

    assert np.allclose(O_ring, O_ref, atol=1e-12)

    # (b) Verificar que RoPE com indices locais [0..chunk-1] QUEBRA a invariancia relativa!
    pos_local = np.tile(np.arange(chunk), N_c)
    Q_bad = apply_rope(Q, pos_local)
    K_bad = apply_rope(K, pos_local)
    scores_bad = np.einsum("id,jd->ij", Q_bad, K_bad) / math.sqrt(d_sim)
    scores_bad[mask] = -np.inf
    assert not np.allclose(scores_bad[chunk:, :chunk], scores[chunk:, :chunk], atol=1e-3)

    # (c) Carga causal contigua vs pareamento simetrico em 2*N_c = 8 fatias
    # Numero exato de pares causais (m >= n) em cada fatia de tamanho S_f = T / 8 = 8192
    # Contiguo (blocos de T/4): proporcoes exatas no continuo = (2r+1)/16 -> 1, 3, 5, 7 (razao 7:1)
    # Contagem discreta exata:
    def causal_pairs_for_indices(idxs: np.ndarray) -> int:
        # Para cada query na posicao m (0-based), ha (m + 1) chaves validas
        return int(np.sum(idxs + 1))

    contig_loads = [causal_pairs_for_indices(np.arange(r * T_c, (r + 1) * T_c)) for r in range(N_c)]
    ratio_contig = contig_loads[-1] / contig_loads[0]
    assert abs(ratio_contig - 7.0) < 1e-3  # 6.9997... -> 7:1

    # Pareamento simetrico em 8 fatias: GPU r recebe fatias {r, 7 - r}
    slice_len = T // (2 * N_c)  # 8192
    balanced_loads = []
    for r in range(N_c):
        idx_a = np.arange(r * slice_len, (r + 1) * slice_len)
        idx_b = np.arange((2 * N_c - 1 - r) * slice_len, (2 * N_c - r) * slice_len)
        balanced_loads.append(causal_pairs_for_indices(np.concatenate([idx_a, idx_b])))
    assert len(set(balanced_loads)) == 1  # carga 100% identica nas 4 GPUs!

    # (d) Volume de (K, V) em BF16 enviado por GPU em 1 bloco do Lumen-7B (N_c - 1 = 3 saltos)
    kv_chunk_bytes = 2 * T_c * n_kv * d_k * 2        # 67_108_864 B = 64 MiB por salto
    total_sent_bytes = (N_c - 1) * kv_chunk_bytes    # 201_326_592 B = 192 MiB
    total_sent_mib = total_sent_bytes / MIB
    assert math.isclose(kv_chunk_bytes / MIB, 64.0, abs_tol=1e-12)
    assert math.isclose(total_sent_mib, 192.0, abs_tol=1e-12)

    # Matriz T x T evitada (1 camada, BF16): 32 * 65536^2 * 2 = 256 GiB
    s_mat_gib = (h * (T ** 2) * 2) / GIB
    assert math.isclose(s_mat_gib, 256.0, abs_tol=1e-12)

    # Traps:
    # 1) Multiplicar por N_c = 4 em vez de N_c - 1 = 3 -> 256 MiB
    assert math.isclose((N_c * kv_chunk_bytes) / MIB, 256.0, abs_tol=1e-12)
    # 2) Esquecer fator 2 (enviar so K ou esquecer BF16 = 2 B) -> 96 MiB
    assert math.isclose(total_sent_mib / 2.0, 96.0, abs_tol=1e-12)
    # 3) Usar MHA (h=32) em vez de GQA (n_kv=8) -> 768 MiB
    assert math.isclose(total_sent_mib * 4.0, 768.0, abs_tol=1e-12)
    # 4) Informar apenas 1 salto (64 MiB)
    assert math.isclose(kv_chunk_bytes / MIB, 64.0, abs_tol=1e-12)

    return float(total_sent_mib)


def verify_ex_11() -> float:
    """Ex 11 (D4, synthesis, P4+P5: cap12+cap13+cap14+cap15+cap16+cap17).

    Memoria PPO vs DPO vs GRPO/LoRA + best-of-N CoT + decodificacao especulativa.
    """
    psi = P_7B["untied"]

    # (a) Memoria estatica no Lumen-7B (GiB)
    mem_ppo_gib = (36 * psi) / GIB   # 199.1339 GiB
    mem_dpo_gib = (18 * psi) / GIB   # 99.5670 GiB
    mem_grpo_gib = (18 * psi) / GIB  # 99.5670 GiB
    psi_lora = lora_params_7lin(32, 4096, 1024, 11008, r=16)  # 36_831_232
    assert psi_lora == 36_831_232
    # Em GRPO+LoRA, desligar adaptadores recupera pi_ref sem duplicar pesos base: 2*Psi + 16*Psi_LoRA
    mem_grpo_lora_gib = (2 * psi + 16 * psi_lora) / GIB  # 11.6118 GiB
    assert math.isclose(round(mem_ppo_gib, 2), 199.13, abs_tol=1e-12)
    assert math.isclose(round(mem_dpo_gib, 2), 99.57, abs_tol=1e-12)
    assert math.isclose(round(mem_grpo_gib, 2), 99.57, abs_tol=1e-12)
    assert math.isclose(round(mem_grpo_lora_gib, 4), 11.6118, abs_tol=1e-12)
    assert math.isclose(round(mem_ppo_gib / mem_grpo_lora_gib, 2), 17.15, abs_tol=1e-12)

    # (b) Best-of-N com p = 0.20 para atingir P(sucesso) >= 0.90 (Eq. 15.6)
    p_unit = 0.20
    n_min = math.ceil(math.log(1.0 - 0.90) / math.log(1.0 - p_unit))  # ceil(10.31885) = 11
    assert n_min == 11
    assert 1.0 - (1.0 - p_unit) ** 10 < 0.90
    assert 1.0 - (1.0 - p_unit) ** 11 >= 0.90
    total_tokens_cot = n_min * 512  # 5_632 tokens
    assert total_tokens_cot == 5_632

    # (c) Decodificacao especulativa: gamma = 4, alpha = 0.80, c = 0.08 (Eq. 17.4)
    alpha, gamma, c = 0.80, 4, 0.08
    e_tok = expected_tokens_speculative(alpha, gamma)  # 3.3616
    cost_cycle = 1.0 + gamma * c                       # 1.32
    speedup = speedup_speculative(alpha, gamma, c)     # 2.546666...
    speedup_rounded = round(speedup, 4)

    assert math.isclose(e_tok, 3.3616, abs_tol=1e-12)
    assert math.isclose(cost_cycle, 1.32, abs_tol=1e-12)
    assert math.isclose(speedup_rounded, 2.5467, abs_tol=1e-12)

    # Traps:
    # 1) Esquecer o denominador (1 + gamma*c) e informar E[#tokens] = 3.3616
    assert math.isclose(round(e_tok, 4), 3.3616, abs_tol=1e-12)
    # 2) Esquecer o token bonus (somar k=1..gamma: 2.3616 / 1.32 = 1.7891)
    trap_no_bonus = round((e_tok - 1.0) / cost_cycle, 4)
    assert math.isclose(trap_no_bonus, 1.7891, abs_tol=1e-12)
    # 3) Usar (1 + c) em vez de (1 + gamma*c) no denominador: 3.3616 / 1.08 = 3.1126
    trap_1_plus_c = round(e_tok / (1.0 + c), 4)
    assert math.isclose(trap_1_plus_c, 3.1126, abs_tol=1e-12)
    # 4) Usar limite gamma -> infinito (1/(1-alpha) = 5) / 1.32 = 3.7879
    trap_inf_gamma = round((1.0 / (1.0 - alpha)) / cost_cycle, 4)
    assert math.isclose(trap_inf_gamma, 3.7879, abs_tol=1e-12)

    return speedup_rounded


def verify_ex_12() -> float:
    """Ex 12 (D4, variation_chain, P2+P3+P5: cap03+cap07+cap10+cap18).

    Outliers em Pre-RMSNorm, SmoothQuant, AWQ e FP16/BF16.
    """
    max_x_out = 40.0
    max_x_norm = 1.0
    max_w = 1.0
    alpha_sq = 0.5
    qmax_int8 = 127.0

    # (a) Quantizacao simetrica INT8 por tensor antes vs depois do SmoothQuant (Eq. 18.1, 18.2, 18.5)
    s_x_before = max_x_out / qmax_int8
    mse_before = (s_x_before ** 2) / 12.0

    # Fatores de migracao SmoothQuant: s_j = max|X_j|^alpha / max|W_j|^(1-alpha)
    s_out = (max_x_out ** alpha_sq) / (max_w ** (1.0 - alpha_sq))    # sqrt(40) ~ 6.3246
    s_norm = (max_x_norm ** alpha_sq) / (max_w ** (1.0 - alpha_sq))  # 1.0

    max_x_tilde_out = max_x_out / s_out    # sqrt(40)
    max_w_tilde_out = max_w * s_out        # sqrt(40)
    max_x_tilde_norm = max_x_norm / s_norm # 1.0
    assert math.isclose(max_x_tilde_out, math.sqrt(40.0), abs_tol=1e-12)
    assert math.isclose(max_w_tilde_out, math.sqrt(40.0), abs_tol=1e-12)
    assert math.isclose(max_x_tilde_norm, 1.0, abs_tol=1e-12)

    s_x_after = max_x_tilde_out / qmax_int8
    mse_after = (s_x_after ** 2) / 12.0

    mse_reduction = mse_before / mse_after  # 40.0 exato
    sqnr_gain_db = 10.0 * math.log10(mse_reduction)  # 16.0206 dB
    assert math.isclose(mse_reduction, 40.0, abs_tol=1e-12)
    assert math.isclose(round(sqnr_gain_db, 2), 16.02, abs_tol=1e-12)

    # (b) Verificacao exata da absorcao de diag(s)^(-1) em gamma da Pre-RMSNorm (Eq. 7.1)
    rng = np.random.default_rng(12)
    X_in = rng.normal(size=(8, 16))
    gamma_rms = rng.uniform(0.5, 1.5, size=(16,))
    gamma_rms[0] = 40.0  # canal outlier amplificado pelo ganho da RMSNorm
    W = rng.uniform(-1.0, 1.0, size=(16, 16))

    rms = np.sqrt(np.mean(X_in ** 2, axis=-1, keepdims=True) + 1e-6)
    X_rms = (X_in / rms) * gamma_rms
    Y_ref = np.einsum("td,dk->tk", X_rms, W)

    s_vec = np.ones(16)
    s_vec[0] = s_out
    gamma_fused = gamma_rms / s_vec
    W_fused = s_vec[:, None] * W
    Y_fused = np.einsum("td,dk->tk", (X_in / rms) * gamma_fused, W_fused)
    assert np.allclose(Y_ref, Y_fused, atol=1e-11)

    # (d) Limite de representacao FP16 vs BF16 (Eq. 10.1)
    fp16_max = (2.0 - 2.0 ** (-10)) * (2.0 ** 15)  # 65504.0
    assert math.isclose(fp16_max, 65504.0, abs_tol=1e-12)

    # Traps:
    # 1) Informar a reducao do passo s_X (sqrt(40) ~ 6.3246) em vez do MSE quadratico
    assert math.isclose(round(math.sqrt(40.0), 4), 6.3246, abs_tol=1e-12)
    # 2) Informar o ganho em dB (16.0206) em vez da razao linear
    assert math.isclose(round(sqnr_gain_db, 4), 16.0206, abs_tol=1e-12)
    # 3) Elevar 40^2 = 1600 esquecendo de dividir pelo novo maximo (sqrt(40))^2 = 40
    assert math.isclose(max_x_out ** 2, 1600.0, abs_tol=1e-12)
    # 4) Inverter a razao (1/40 = 0.025)
    assert math.isclose(1.0 / mse_reduction, 0.025, abs_tol=1e-12)

    return float(mse_reduction)


def verify_ex_13() -> None:
    """Ex 13 (D4, claim_eval, P1+P4+P5: cap01+cap13+cap14+cap19).

    Assimetria KL direta vs. reversa, colapso mode-seeking, Goodhart e degradacao de ECE.
    """
    pi_ref = np.array([0.45, 0.45, 0.10], dtype=np.float64)
    r_proxy = np.array([1.0, 0.0, 2.0], dtype=np.float64)

    def pi_star(beta: float) -> np.ndarray:
        unnorm = pi_ref * np.exp(r_proxy / beta)
        return unnorm / np.sum(unnorm)

    def kl(p: np.ndarray, q: np.ndarray) -> float:
        return float(np.sum(p * np.log(p / q)))

    def entropy(p: np.ndarray) -> float:
        return float(-np.sum(p * np.log(p)))

    p_b2 = pi_star(2.0)
    p_b05 = pi_star(0.5)
    p_b01 = pi_star(0.1)

    # Em beta = 2.0: preserva cobertura moderada
    assert np.allclose(np.round(p_b2, 4), [0.5069, 0.3074, 0.1857], atol=1e-4)
    assert math.isclose(round(kl(p_b2, pi_ref), 4), 0.0581, abs_tol=1e-4)
    assert math.isclose(round(entropy(p_b2), 4), 1.0197, abs_tol=1e-4)

    # Em beta = 0.5: modo y_3 domina com 59.1%, modo y_2 colapsa para 4.9%
    assert np.allclose(np.round(p_b05, 4), [0.3601, 0.0487, 0.5912], atol=1e-4)
    kl_rev_05 = kl(p_b05, pi_ref)
    kl_fwd_05 = kl(pi_ref, p_b05)
    assert math.isclose(round(kl_rev_05, 4), 0.8620, abs_tol=1e-4)
    assert math.isclose(round(kl_fwd_05, 4), 0.9230, abs_tol=1e-4)

    # Em beta = 0.1: colapso quase total em y_3 (99.98%)
    # KL reversa permanece finita (~ ln(10) = 2.3026), mas KL direta explode (> 11 nats)!
    kl_rev_01 = kl(p_b01, pi_ref)
    kl_fwd_01 = kl(pi_ref, p_b01)
    assert p_b01[2] > 0.9997
    assert math.isclose(round(kl_rev_01, 4), 2.3003, abs_tol=1e-3)
    assert kl_fwd_01 > 11.0

    # Impacto sobre ECE quando a acuracia real de y_3 e apenas 0.50 (recompensa proxy enviesada):
    # Sob pi_ref (modo escolhido y_1/y_2 com confianca 0.45 e acuracia 0.45 -> ECE=0),
    # sob pi*(beta=0.1) a confianca salta para 0.9998 com acuracia 0.50 -> ECE ~ 0.50!
    ece_collapsed = abs(0.50 - float(p_b01[2]))
    assert math.isclose(round(ece_collapsed, 4), 0.4998, abs_tol=1e-3)


def verify_ex_14() -> None:
    """Ex 14 (D5, critique, P1+P2+P4+P5: cap03+cap05+cap12+cap19).

    Auditoria mecanicista de protocolo de seguranca: QK/OV, Logit Lens, SAE e RAG.
    """
    rng = np.random.default_rng(14)
    d, V = 16, 64

    # (a) Logit Lens com vs sem RMSNorm_final quando a norma cresce 3x entre camadas
    x_l8 = rng.normal(0.0, 1.0, size=(d,))
    x_l24 = 3.0 * x_l8  # mesma direcao, norma 3x maior
    W_U = rng.normal(0.0, 0.5, size=(d, V))

    def softmax_np(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - np.max(z))
        return e / np.sum(e)

    def ent_np(p: np.ndarray) -> float:
        return float(-np.sum(p * np.log(p + 1e-15)))

    # Sem RMSNorm_final: entropia cai drasticamente apesar da direcao identica!
    p_l8_raw = softmax_np(np.einsum("d,dv->v", x_l8, W_U))
    p_l24_raw = softmax_np(np.einsum("d,dv->v", x_l24, W_U))
    assert ent_np(p_l24_raw) < 0.5 * ent_np(p_l8_raw)

    # Com RMSNorm_final (Eq. 19.3): distribuicoes identicas!
    def rmsnorm(v: np.ndarray) -> np.ndarray:
        return v / math.sqrt(float(np.mean(v ** 2)) + 1e-12)

    p_l8_norm = softmax_np(np.einsum("d,dv->v", rmsnorm(x_l8), W_U))
    p_l24_norm = softmax_np(np.einsum("d,dv->v", rmsnorm(x_l24), W_U))
    assert np.allclose(p_l8_norm, p_l24_norm, atol=1e-12)

    # (b) SAE overcomplete (M=4d) com erro residual e ataque fora do suporte monitorado
    M = 4 * d
    W_dec = rng.normal(size=(d, M))
    W_dec /= np.linalg.norm(W_dec, axis=0, keepdims=True)
    W_enc = W_dec.T.copy()
    # Ativacao limpa reconstruida com atributo 0 (recusa) inativo
    # Perturbacao adversarial paralela a um componente residual nao coberto ou limiarizado por b_enc
    b_enc = np.full(M, -0.5)
    x_clean = 0.2 * W_dec[:, 1]
    f_clean = np.maximum(0.0, np.einsum("md,d->m", W_enc, x_clean) + b_enc)
    x_hat_clean = np.einsum("dm,m->d", W_dec, f_clean)
    err_clean = np.linalg.norm(x_clean - x_hat_clean)
    assert f_clean[0] == 0.0  # atributo de recusa zerado
    assert err_clean > 0.1    # sinal inteiro de amplitude 0.2 passa pelo erro residual sem disparar o SAE!

    # (c) RAG com recuperador imperfeito e injecao indireta (Eq. 19.2)
    # p_eta = [0.60 (doc correto), 0.40 (doc contaminado)]
    # p_theta(y_correto | doc_correto) = 0.95, p_theta(y_correto | doc_contaminado) = 0.05
    p_rag_correto = 0.60 * 0.95 + 0.40 * 0.05  # 0.59 (41% de massa vai para resposta errada/injetada!)
    assert math.isclose(p_rag_correto, 0.59, abs_tol=1e-12)


def verify_ex_15() -> float:
    """Ex 15 (D5, construct, P1+P4+P5: cap01+cap14+cap15+cap17).

    Recompensa implicita DPO + desigualdade de Pinsker + piso de speedup na especulativa.
    """
    # (a) e (b) Verificacao numerica da identidade alpha = 1 - TV(p, q) >= 1 - sqrt(0.5 * KL(p||q))
    rng = np.random.default_rng(15)
    for _ in range(200):
        q = rng.dirichlet(np.ones(8))
        # Perturbacao controlada via recompensa impl. r_t e beta
        r_t = rng.normal(0.0, 0.4, size=8)
        beta = 1.0
        p = q * np.exp(r_t / beta)
        p /= np.sum(p)

        alpha_exact = float(np.sum(np.minimum(p, q)))
        tv = 0.5 * float(np.sum(np.abs(p - q)))
        kl_pq = float(np.sum(p * np.log(p / q)))
        pinsker_bound = 1.0 - math.sqrt(0.5 * kl_pq)

        assert math.isclose(alpha_exact, 1.0 - tv, abs_tol=1e-12)
        assert alpha_exact >= pinsker_bound - 1e-12

        # Razao de aceitacao passo a passo = min(1, exp(delta_r_hat / beta))
        delta_r_hat = beta * np.log(p / q)
        acc_via_r = np.minimum(1.0, np.exp(delta_r_hat / beta))
        assert np.allclose(acc_via_r, np.minimum(1.0, p / q), atol=1e-12)

    # (c) Aplicacao numerica: KL = 0.045 nat/token, gamma = 4, c = 0.10
    kl_avg = 0.045
    gamma = 4
    c = 0.10
    alpha_min = 1.0 - math.sqrt(0.5 * kl_avg)  # 1 - sqrt(0.0225) = 0.85 exato!
    assert math.isclose(alpha_min, 0.85, abs_tol=1e-12)

    e_tok_min = expected_tokens_speculative(alpha_min, gamma)  # 3.70863125
    s_min = speedup_speculative(alpha_min, gamma, c)           # 2.6490223214...
    s_min_rounded = round(s_min, 4)
    assert math.isclose(e_tok_min, 3.70863125, abs_tol=1e-12)
    assert math.isclose(s_min_rounded, 2.6490, abs_tol=1e-12)

    # (d) Trade-off quando KL sobe 4x (0.18 nat/token)
    kl_high = 0.18
    alpha_high = 1.0 - math.sqrt(0.5 * kl_high)  # 0.70 exato
    s_high = speedup_speculative(alpha_high, gamma, c)  # 1.9808...
    drop_pct = (1.0 - s_high / s_min) * 100.0           # 25.23%
    assert math.isclose(alpha_high, 0.70, abs_tol=1e-12)
    assert math.isclose(round(s_high, 4), 1.9808, abs_tol=1e-12)
    assert math.isclose(round(drop_pct, 2), 25.23, abs_tol=1e-12)

    # Se c = 1.0 (rascunho do mesmo porte que alvo), S < 1 sempre para alpha < 1!
    assert speedup_speculative(alpha_min, gamma, 1.0) < 1.0

    # Traps:
    # 1) Esquecer o denominador (1 + gamma*c = 1.40) -> 3.7086
    assert math.isclose(round(e_tok_min, 4), 3.7086, abs_tol=1e-12)
    # 2) Esquecer o fator 1/2 dentro da raiz de Pinsker -> alpha = 1 - sqrt(0.045) = 0.787868 -> S = 2.3450
    alpha_no_half = 1.0 - math.sqrt(kl_avg)
    trap_no_half = round(speedup_speculative(alpha_no_half, gamma, c), 4)
    assert math.isclose(trap_no_half, 2.3450, abs_tol=1e-12)
    # 3) Usar (1 + c = 1.10) no denominador em vez de (1 + gamma*c = 1.40) -> 3.3715
    trap_1_plus_c = round(e_tok_min / (1.0 + c), 4)
    assert math.isclose(trap_1_plus_c, 3.3715, abs_tol=1e-12)
    # 4) Esquecer o token bonus -> (3.70863125 - 1) / 1.40 = 1.9347
    trap_no_bonus = round((e_tok_min - 1.0) / (1.0 + gamma * c), 4)
    assert math.isclose(trap_no_bonus, 1.9347, abs_tol=1e-12)

    return s_min_rounded


def verify_ex_16() -> float:
    """Ex 16 (D5, synthesis, TODAS AS 5 PARTES P1..P5: cap02+cap05+cap07+cap09+cap11+cap15+cap16+cap17+cap18).

    Projeto ponta a ponta de serving do Lumen-70B em 1 no de 8 H100 SXM5 (Config A vs Config B).
    """
    psi = P_70B["untied"]
    psi_lin = P_70B["psi_lin"]
    psi_emb_norm = P_70B["psi_emb_norm"]
    L, d, n_kv, d_k = 80, 8192, 8, 128
    B_tot = 32
    T = 8_192
    b_block = 16
    fert_pt = 1.5  # tokens/palavra

    # Blocos PagedAttention por sequencia (exato: 512 blocos)
    blocks_per_seq = math.ceil(T / b_block)
    assert blocks_per_seq == 512

    # --- Config A: BF16 pesos + BF16 KV cache, TP=8 (1 replica com B=32) ---
    nt_a = 8
    w_a_total = 2.0 * psi
    w_a_gpu = w_a_total / nt_a  # 16.0628 GiB
    kv_a_total = kv_bytes_per_token(L, n_kv, d_k, 2.0) * T * B_tot  # 80.0 GiB
    kv_a_gpu = kv_a_total / nt_a                                    # 10.0 GiB
    mem_a_gpu_bytes = w_a_gpu + kv_a_gpu
    t_hbm_a_ms = (mem_a_gpu_bytes / H100_HBM_BW) * 1e3

    # 2 All-Reduce por bloco x 80 blocos = 160 All-Reduce sobre ativações BF16 (B * d * 2)
    msg_a = B_tot * d * 2.0  # 524_288 B
    comm_a_bytes = 2 * L * ring_all_reduce_bytes(msg_a, nt_a)
    t_comm_a_ms = (comm_a_bytes / H100_NVLINK_UNI_BW) * 1e3
    tpot_a_ms = t_hbm_a_ms + t_comm_a_ms
    thr_a_tps = B_tot / (tpot_a_ms * 1e-3)

    assert int(mem_a_gpu_bytes) == 27_984_726_016
    assert math.isclose(round(w_a_gpu / GIB, 4), 16.0628, abs_tol=1e-12)
    assert math.isclose(kv_a_gpu / GIB, 10.0, abs_tol=1e-12)
    assert math.isclose(round(t_hbm_a_ms, 4), 8.3536, abs_tol=1e-12)
    assert math.isclose(round(t_comm_a_ms, 4), 0.3262, abs_tol=1e-12)
    assert math.isclose(round(tpot_a_ms, 4), 8.6799, abs_tol=1e-12)
    assert math.isclose(round(thr_a_tps, 1), 3686.7, abs_tol=1e-12)

    # --- Config B: AWQ INT4 g=128 (4.125 bits) em psi_lin + BF16 em psi_emb_norm + KV INT8, TP=4 x 2 replicas (B_rep=16) ---
    nt_b = 4
    n_rep = 2
    B_rep = B_tot // n_rep  # 16
    b_awq = 4.0 + 16.0 / 128.0  # 4.125 bits
    w_b_total = (b_awq / 8.0) * psi_lin + 2.0 * psi_emb_norm  # 36_371_447_808 B = 33.8736 GiB
    w_b_gpu = w_b_total / nt_b                                # 8.4684 GiB
    kv_b_rep_total = kv_bytes_per_token(L, n_kv, d_k, 1.0) * T * B_rep  # 20.0 GiB por replica
    kv_b_gpu = kv_b_rep_total / nt_b                                    # 5.0 GiB por GPU
    mem_b_gpu_bytes = w_b_gpu + kv_b_gpu
    t_hbm_b_ms = (mem_b_gpu_bytes / H100_HBM_BW) * 1e3

    msg_b = B_rep * d * 2.0  # 262_144 B
    comm_b_bytes = 2 * L * ring_all_reduce_bytes(msg_b, nt_b)
    t_comm_b_ms = (comm_b_bytes / H100_NVLINK_UNI_BW) * 1e3
    tpot_b_ms = t_hbm_b_ms + t_comm_b_ms
    tpot_b_rounded = round(tpot_b_ms, 4)

    thr_b_tps = (n_rep * B_rep) / (tpot_b_ms * 1e-3)
    thr_b_wps = thr_b_tps / fert_pt
    speedup_ba = thr_b_tps / thr_a_tps

    assert int(mem_b_gpu_bytes) == 14_461_571_072
    assert math.isclose(round(w_b_gpu / GIB, 4), 8.4684, abs_tol=1e-12)
    assert math.isclose(kv_b_gpu / GIB, 5.0, abs_tol=1e-12)
    assert math.isclose(round(mem_b_gpu_bytes / GIB, 4), 13.4684, abs_tol=1e-12)
    assert math.isclose(round(t_hbm_b_ms, 4), 4.3169, abs_tol=1e-12)
    assert math.isclose(round(t_comm_b_ms, 4), 0.1398, abs_tol=1e-12)
    assert math.isclose(tpot_b_rounded, 4.4567, abs_tol=1e-12)
    assert tpot_b_ms < 25.0  # SLA <= 25 ms amplamente atendido
    assert math.isclose(round(thr_b_tps, 1), 7180.2, abs_tol=1e-12)
    assert math.isclose(round(thr_b_wps, 1), 4786.8, abs_tol=1e-12)
    assert math.isclose(round(speedup_ba, 2), 1.95, abs_tol=1e-12)

    # Traps:
    # 1) Omitir os 160 All-Reduce em NVLink -> apenas tempo HBM = 4.3169 ms
    assert math.isclose(round(t_hbm_b_ms, 4), 4.3169, abs_tol=1e-12)
    # 2) Manter KV cache em BF16 na Config B (10 GiB/GPU de KV em vez de 5 GiB) -> 6.0593 ms
    trap_kv_bf16 = round((((w_b_gpu + 2 * kv_b_gpu) / H100_HBM_BW) * 1e3) + t_comm_b_ms, 4)
    assert math.isclose(trap_kv_bf16, 6.0593, abs_tol=1e-12)
    # 3) Informar o TPOT da Config A (8.6799 ms)
    assert math.isclose(round(tpot_a_ms, 4), 8.6799, abs_tol=1e-12)
    # 4) Esquecer a sobrecarga de escalas b_s/g no AWQ (usar 4.0 bits exatos) -> 4.3769 ms
    w_b_no_scale = ((4.0 / 8.0) * psi_lin + 2.0 * psi_emb_norm) / nt_b
    trap_no_scale = round((((w_b_no_scale + kv_b_gpu) / H100_HBM_BW) * 1e3) + t_comm_b_ms, 4)
    assert math.isclose(trap_no_scale, 4.3769, abs_tol=1e-12)

    return tpot_b_rounded


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de exame-integrador.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_ex_02()
    ex03 = verify_ex_03()
    ex04 = verify_ex_04()
    ex05 = verify_ex_05()
    ex06 = verify_ex_06()
    verify_ex_07()
    ex08 = verify_ex_08()
    ex09 = verify_ex_09()
    ex10 = verify_ex_10()
    ex11 = verify_ex_11()
    ex12 = verify_ex_12()
    verify_ex_13()
    verify_ex_14()
    ex15 = verify_ex_15()
    ex16 = verify_ex_16()

    validate_env_numeric_checks(
        {
            "exame-integrador-ex-01": ex01,
            "exame-integrador-ex-03": ex03,
            "exame-integrador-ex-04": ex04,
            "exame-integrador-ex-05": ex05,
            "exame-integrador-ex-06": ex06,
            "exame-integrador-ex-08": ex08,
            "exame-integrador-ex-09": ex09,
            "exame-integrador-ex-10": ex10,
            "exame-integrador-ex-11": ex11,
            "exame-integrador-ex-12": ex12,
            "exame-integrador-ex-15": ex15,
            "exame-integrador-ex-16": ex16,
        }
    )
    print("exame_integrador_verify.py: todas as 16 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
