from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

# Constantes congeladas da Parte III (cap07–cap11)
GIB = 1024 ** 3
MIB = 1024 ** 2
KIB = 1024

# Hoffmann et al. (2022) — Abordagem 3 (cap09)
E_CHIN = 1.69
A_CHIN = 406.4
B_CHIN = 410.7
ALPHA_CHIN = 0.34
BETA_CHIN = 0.28

# Família Lumen-LM (cap07, cap09, cap11)
LUMEN_NANO_D = 128
LUMEN_7B_PSI = 5_939_400_704
LUMEN_7B_N_NON_EMB = 5_670_965_248
LUMEN_70B_PSI = 68_989_231_104

# Hardware de referência H100 SXM5 (cap10, cap11)
H100_BF16_PEAK = 989e12       # FLOP/s
H100_FP8_PEAK = 1_979e12      # FLOP/s
H100_HBM_BW = 3.35e12         # B/s
NVLINK_BW_UNI = 450e9         # B/s unidirecional
IB_BW_UNI = 50e9              # B/s unidirecional


def hoffmann_loss(N: float, D: float) -> float:
    return E_CHIN + A_CHIN / (N ** ALPHA_CHIN) + B_CHIN / (D ** BETA_CHIN)


def hoffmann_opt(C: float) -> tuple[float, float, float]:
    a = BETA_CHIN / (ALPHA_CHIN + BETA_CHIN)
    b = ALPHA_CHIN / (ALPHA_CHIN + BETA_CHIN)
    G = ((ALPHA_CHIN * A_CHIN) / (BETA_CHIN * B_CHIN)) ** (1.0 / (ALPHA_CHIN + BETA_CHIN))
    N_opt = G * ((C / 6.0) ** a)
    D_opt = (1.0 / G) * ((C / 6.0) ** b)
    return N_opt, D_opt, hoffmann_loss(N_opt, D_opt)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def verify_ex_01() -> float:
    """Ex 1 (D1, apply, cap08+cap10): swamping em BF16 sob transferência muP."""
    d_base = 128
    d_target = 4096
    eta_base = 8.0e-3
    m = d_target / d_base
    assert m == 32.0

    eta_hidden = eta_base / m
    assert math.isclose(eta_hidden, 2.5e-4, abs_tol=1e-15)
    eta_emb = eta_base
    assert math.isclose(eta_emb, 8.0e-3, abs_tol=1e-15)

    # w = 0.25 = 2^-2
    w = 0.25
    e_w = -2
    p_bf16 = 7
    p_fp32 = 23

    ulp_bf16 = 2.0 ** (e_w - p_bf16)       # 2^-9 = 1/512 = 0.001953125
    tau_bf16 = 0.5 * ulp_bf16              # 2^-10 = 1/1024 = 0.0009765625
    assert math.isclose(ulp_bf16, 1.0 / 512.0, abs_tol=1e-15)
    assert math.isclose(tau_bf16, 1.0 / 1024.0, abs_tol=1e-15)

    # Verificação empírica direta em PyTorch bfloat16
    w_bf16 = torch.tensor(w, dtype=torch.bfloat16)
    updated_bf16 = (w_bf16 + torch.tensor(eta_hidden, dtype=torch.bfloat16)).item()
    assert updated_bf16 == w, f"Esperava swamping completo, obteve {updated_bf16}"

    # Em FP32
    ulp_fp32 = 2.0 ** (e_w - p_fp32)       # 2^-25
    tau_fp32 = 0.5 * ulp_fp32              # 2^-26 ~ 1.490116e-8
    assert tau_fp32 < eta_hidden
    assert math.isclose(eta_hidden / tau_fp32, 16777.216, rel_tol=1e-9)
    w_fp32 = torch.tensor(w, dtype=torch.float32)
    updated_fp32 = (w_fp32 + torch.tensor(eta_hidden, dtype=torch.float32)).item()
    assert math.isclose(updated_fp32, w + eta_hidden, abs_tol=1e-7)

    # Razão tau_bf16 / |Delta w|
    ratio = tau_bf16 / eta_hidden
    assert math.isclose(ratio, 3.90625, abs_tol=1e-12)

    # Traps:
    # 1) Usou ulp inteiro em vez de 0.5 * ulp -> 7.8125
    assert math.isclose(ulp_bf16 / eta_hidden, 7.8125, abs_tol=1e-12)
    # 2) Usou w = 1.0 em vez de w = 0.25 -> 15.625
    assert math.isclose((2.0 ** -8) / eta_hidden, 15.625, abs_tol=1e-12)
    # 3) Dividiu eta_base por sqrt(m) em vez de m -> ratio = 0.690534...
    eta_sqrt_m = eta_base / math.sqrt(m)
    assert math.isclose(tau_bf16 / eta_sqrt_m, 0.690533966, rel_tol=1e-6)
    # 4) Usou FP16 (p = 10) em vez de BF16 (p = 7) -> (2^-13) / 2.5e-4 = 0.48828125
    tau_fp16 = 0.5 * (2.0 ** (e_w - 10))
    assert math.isclose(tau_fp16 / eta_hidden, 0.48828125, abs_tol=1e-12)

    return ratio


def verify_ex_02() -> float:
    """Ex 2 (D1, apply, cap09+cap11): 16*Psi, ZeRO-1/3 e tempo de anel InfiniBand no Lumen-7B."""
    psi = LUMEN_7B_PSI
    N_d = 16

    m_ddp_gib = (16 * psi) / GIB
    m_z1_gib = (4 * psi + 12 * psi / N_d) / GIB
    m_z3_gib = (16 * psi / N_d) / GIB

    assert math.isclose(m_ddp_gib, 88.50396728515625, abs_tol=1e-9)
    assert math.isclose(m_z1_gib, 26.27461528778076, abs_tol=1e-9)
    assert math.isclose(m_z3_gib, 5.531497955322266, abs_tol=1e-9)

    ring_factor = (N_d - 1) / N_d  # 15/16
    b = 2  # BF16

    vol_z1_bytes = 2 * ring_factor * psi * b
    vol_z3_bytes = 3 * ring_factor * psi * b
    assert vol_z1_bytes == 22_272_752_640.0
    assert vol_z3_bytes == 33_409_128_960.0
    assert math.isclose(vol_z1_bytes / 1e9, 22.27275264, abs_tol=1e-9)
    assert math.isclose(vol_z3_bytes / 1e9, 33.40912896, abs_tol=1e-9)
    assert math.isclose(vol_z1_bytes / GIB, 20.743117332458496, abs_tol=1e-9)
    assert math.isclose(vol_z3_bytes / GIB, 31.114675998687744, abs_tol=1e-9)

    time_z3_ms = (vol_z3_bytes / IB_BW_UNI) * 1000.0
    assert math.isclose(time_z3_ms, 668.1825792, abs_tol=1e-9)
    time_z3_rounded = round(time_z3_ms, 2)
    assert math.isclose(time_z3_rounded, 668.18, abs_tol=1e-12)

    # Traps:
    # 1) Omitiu o fator finito (N_d - 1)/N_d -> 712.73 ms
    t_no_ring = (3 * psi * b / IB_BW_UNI) * 1000.0
    assert math.isclose(round(t_no_ring, 2), 712.73, abs_tol=1e-12)
    # 2) Usou ZeRO-1 (2*Psi) em vez de ZeRO-3 (3*Psi) -> 445.46 ms
    t_z1 = (vol_z1_bytes / IB_BW_UNI) * 1000.0
    assert math.isclose(round(t_z1, 2), 445.46, abs_tol=1e-12)
    # 3) Esqueceu de multiplicar por 2 bytes/elemento (BF16) -> 334.09 ms
    assert math.isclose(round(time_z3_ms / 2.0, 2), 334.09, abs_tol=1e-12)
    # 4) Usou banda NVLink (450 GB/s) em vez de InfiniBand (50 GB/s) -> 74.24 ms
    t_nvlink = (vol_z3_bytes / NVLINK_BW_UNI) * 1000.0
    assert math.isclose(round(t_nvlink, 2), 74.24, abs_tol=1e-12)

    return time_z3_rounded


def verify_ex_03() -> float:
    """Ex 3 (D2, variation_chain, cap08+cap09): agenda WSD estendida e equilíbrio de overtraining."""
    N1 = 10e9
    B_tok = 2e6
    eta_max = 3e-4
    eta_min = 3e-5
    T_w = 2_000

    # (a) Corrida A: D_A = 200B (20 N)
    D_A = 200e9
    T_tot_A = int(D_A // B_tok)
    T_s_A = int(0.9 * T_tot_A)
    assert T_tot_A == 100_000 and T_s_A == 90_000
    C_A = 6.0 * N1 * D_A
    assert math.isclose(C_A, 1.2e22, rel_tol=1e-12)
    L_A = hoffmann_loss(N1, D_A)
    assert math.isclose(round(L_A, 4), 2.1331, abs_tol=1e-12)

    # (b) Corrida B: D_B = 2.0T (200 N) retomando do patamar estável WSD
    D_B = 2.0e12
    T_tot_B = int(D_B // B_tok)
    T_s_B = int(0.9 * T_tot_B)
    assert T_tot_B == 1_000_000 and T_s_B == 900_000
    t_probe = 950_000
    eta_probe = eta_min + (eta_max - eta_min) * (T_tot_B - t_probe) / (T_tot_B - T_s_B)
    assert math.isclose(eta_probe, 1.65e-4, abs_tol=1e-15)
    C_B = 6.0 * N1 * D_B
    assert math.isclose(C_B, 1.2e23, rel_tol=1e-12)
    L_B = hoffmann_loss(N1, D_B)
    assert math.isclose(round(L_B, 4), 1.9994, abs_tol=1e-12)

    # (c) Modelo maior N2 = 20B atingindo exatamente L_B
    N2 = 20e9
    rem_for_D2 = L_B - E_CHIN - A_CHIN / (N2 ** ALPHA_CHIN)
    D2 = (B_CHIN / rem_for_D2) ** (1.0 / BETA_CHIN)
    assert math.isclose(D2 / 1e9, 954.680135, rel_tol=1e-5)
    assert math.isclose(hoffmann_loss(N2, D2), L_B, abs_tol=1e-12)
    C_2 = 6.0 * N2 * D2
    assert math.isclose(round((C_B / C_2 - 1.0) * 100.0, 2), 4.75, abs_tol=1e-12)

    # Equilíbrio de inferência D_inf^* = 3 (N1 D_B - N2 D2) / (N2 - N1)
    D_inf_star = 3.0 * (N1 * D_B - N2 * D2) / (N2 - N1)
    D_inf_star_T = D_inf_star / 1e12
    D_inf_rounded = round(D_inf_star_T, 3)
    assert math.isclose(D_inf_star_T, 0.27191919, rel_tol=1e-5)
    assert math.isclose(D_inf_rounded, 0.272, abs_tol=1e-12)

    # Sanity check: custo total idêntico em D_inf^*
    C_tot_1 = 6.0 * N1 * D_B + 2.0 * N1 * D_inf_star
    C_tot_2 = 6.0 * N2 * D2 + 2.0 * N2 * D_inf_star
    assert math.isclose(C_tot_1, C_tot_2, rel_tol=1e-12)

    # Traps:
    # 1) Omitiu fator 3 -> 0.091 T
    assert math.isclose(round(D_inf_star_T / 3.0, 3), 0.091, abs_tol=1e-12)
    # 2) Usou fator 6 (6ND vs 1ND_inf) -> 0.544 T
    assert math.isclose(round(D_inf_star_T * 2.0, 3), 0.544, abs_tol=1e-12)
    # 3) Informou D2 em trilhões -> 0.955 T
    assert math.isclose(round(D2 / 1e12, 3), 0.955, abs_tol=1e-12)

    return D_inf_rounded


def verify_ex_04() -> float:
    """Ex 4 (D2, apply, cap10+cap11): ativações no estágio 0 com FlashAttention + SP no Lumen-70B."""
    L = 80
    d = 8_192
    h = 64
    n_kv = 8
    d_k = 128
    N_t = 8
    p = 4
    B_mu = 1
    T = 16_384
    b = 2  # BF16

    h_loc = h // N_t
    n_kv_loc = n_kv // N_t
    assert h_loc == 8 and n_kv_loc == 1

    # (a) 1 bloco: SDPA (S, P) em BF16 vs FlashAttention L em FP32 por GPU
    sdpa_1blk_bytes = 2 * B_mu * h_loc * (T ** 2) * b
    assert sdpa_1blk_bytes == 8 * GIB
    flash_l_1blk_bytes = B_mu * h_loc * T * 4
    assert flash_l_1blk_bytes == 512 * KIB  # 0.5 MiB
    flash_l_1blk_mib = flash_l_1blk_bytes / MIB
    assert math.isclose(flash_l_1blk_mib, 0.5, abs_tol=1e-12)
    assert sdpa_1blk_bytes / flash_l_1blk_bytes == T

    # (b) Estágio 0 no 1F1B (p microlotes em voo, L/p camadas/estágio -> L entradas salvas)
    input_1blk_bytes = B_mu * T * d * b
    assert input_1blk_bytes == 256 * MIB
    saved_no_sp_bytes = p * (L // p) * input_1blk_bytes
    saved_sp_bytes = saved_no_sp_bytes // N_t
    assert saved_no_sp_bytes == 20 * GIB
    assert saved_sp_bytes == 2_560 * MIB  # 2.5 GiB

    # (c) Memória combinada no estágio 0 (80 entradas salvas + buffer auxiliar do bloco ativo)
    total_naive_gib = (saved_no_sp_bytes + sdpa_1blk_bytes) / GIB
    assert math.isclose(total_naive_gib, 28.0, abs_tol=1e-12)
    total_opt_mib = (saved_sp_bytes + flash_l_1blk_bytes) / MIB
    assert math.isclose(total_opt_mib, 2560.5, abs_tol=1e-12)

    # Traps para 2560.5 MiB:
    # 1) Omitiu SP (20 GiB + 0.5 MiB = 20480.5 MiB)
    assert math.isclose((saved_no_sp_bytes + flash_l_1blk_bytes) / MIB, 20480.5, abs_tol=1e-12)
    # 2) Contou apenas L/p = 20 camadas sem multiplicar pelos p = 4 microlotes em voo (640.5 MiB)
    assert math.isclose(((L // p) * input_1blk_bytes / N_t + flash_l_1blk_bytes) / MIB, 640.5, abs_tol=1e-12)
    # 3) Omitiu o buffer L do FlashAttention (2560.0 MiB) — trap sutil não usado se tol=0.2; melhor usar 10752 MiB (SP sem Flash)
    total_sp_no_flash_mib = (saved_sp_bytes + sdpa_1blk_bytes) / MIB
    assert math.isclose(total_sp_no_flash_mib, 10752.0, abs_tol=1e-12)
    # 4) Contou todas as 64 cabeças sem dividir por N_t = 8 no buffer L (2564.0 MiB)
    assert math.isclose((saved_sp_bytes + B_mu * h * T * 4) / MIB, 2564.0, abs_tol=1e-12)

    return total_opt_mib


def verify_ex_05() -> None:
    """Ex 5 (D2, claim_eval, cap08+cap10): loss scaling + clipping e BF16 sem cópia mestra."""
    # (I) Contraexemplo numérico: g = [0.6, 0.8] (||g||_2 = 1.0), c = 1.0, S_loss = 1024
    g = np.array([0.6, 0.8], dtype=np.float64)
    c = 1.0
    S = 1024.0
    norm_g = float(np.linalg.norm(g))
    assert math.isclose(norm_g, 1.0, abs_tol=1e-12)

    # Ordem correta: desescalar por 1/S, depois recortar em c -> não dispara (norma = 1.0 <= 1.0)
    g_scaled = S * g
    g_unscaled = g_scaled / S
    factor_correct = min(1.0, c / float(np.linalg.norm(g_unscaled)))
    g_correct = factor_correct * g_unscaled
    assert np.allclose(g_correct, g, atol=1e-12)

    # Ordem errada: recortar g_scaled em c=1.0, depois dividir por S -> reduz gradiente em S^2? Não:
    # clip(S*g, c) = (c / (S * ||g||)) * (S * g) = (c / ||g||) * g; dividindo por S dá (c / (S * ||g||)) * g = g / S!
    factor_wrong = min(1.0, c / float(np.linalg.norm(g_scaled)))
    g_wrong = (factor_wrong * g_scaled) / S
    assert np.allclose(g_wrong, g / S, atol=1e-12)
    assert math.isclose(float(np.linalg.norm(g_wrong)), 1.0 / S, abs_tol=1e-12)

    # Caso limite onde coincidem: ||g||_2 <= c / S (nenhum recorte dispara em ambas as ordens)
    g_tiny = np.array([0.0003, 0.0004], dtype=np.float64)  # ||g|| = 5e-4 <= 1/1024 ~ 9.77e-4
    assert float(np.linalg.norm(S * g_tiny)) < c
    assert np.allclose((min(1.0, c / float(np.linalg.norm(S * g_tiny))) * (S * g_tiny)) / S, g_tiny, atol=1e-12)

    # (II) BF16: mesma faixa de expoente do FP32 (8 bits), mas swamping sem mestre FP32
    f_bf16 = torch.finfo(torch.bfloat16)
    f_fp32 = torch.finfo(torch.float32)
    assert math.isclose(f_bf16.tiny, f_fp32.tiny, rel_tol=1e-6)
    w = torch.tensor(1.0, dtype=torch.bfloat16)
    dw = torch.tensor(3e-4, dtype=torch.bfloat16)
    assert (w + dw).item() == 1.0


def verify_ex_06() -> float:
    """Ex 6 (D3, construct, cap08+cap09): Lagrange sob custo de ciclo de vida 6ND + 2ND_inf."""
    N = 6.0e9
    D = 1.2e12  # 200 N

    lhs = ALPHA_CHIN * A_CHIN * (N ** (-ALPHA_CHIN))
    rhs = BETA_CHIN * B_CHIN * (D ** (-BETA_CHIN))
    ratio = lhs / rhs
    assert ratio > 1.0, f"Esperava ratio > 1, obteve {ratio}"

    # Condição de primeira ordem: (alpha A N^-alpha) / (beta B D^-beta) = 1 + D_inf / (3D)
    D_inf = 3.0 * D * (ratio - 1.0)
    D_inf_T = D_inf / 1e12
    D_inf_rounded = round(D_inf_T, 3)

    # Verificação independente minimizando L(N', D') numericamente sob C_tot fixo
    C_tot = 6.0 * N * D + 2.0 * N * D_inf
    # Para qualquer N', D'(N') = (C_tot / (2 N') - D_inf) / 3
    eps_rel = 1e-4
    L_star = hoffmann_loss(N, D)
    for mult in (1.0 - eps_rel, 1.0 + eps_rel):
        Np = N * mult
        Dp = (C_tot / (2.0 * Np) - D_inf) / 3.0
        assert hoffmann_loss(Np, Dp) > L_star, "Ponto não é mínimo local estrito!"

    # Conferir a derivada direcional dL/dN = 0 no ótimo
    dD_dN = -(3.0 * D + D_inf) / (3.0 * N)
    dL_dN = -ALPHA_CHIN * A_CHIN * (N ** (-ALPHA_CHIN - 1.0)) - BETA_CHIN * B_CHIN * (D ** (-BETA_CHIN - 1.0)) * dD_dN
    assert abs(dL_dN) < 1e-22

    # Conferir caso D_inf = 0 (ótimo puro de Chinchilla para o mesmo N = 6B)
    D_chin_for_N6B = ((BETA_CHIN * B_CHIN) / (ALPHA_CHIN * A_CHIN) * (N ** ALPHA_CHIN)) ** (1.0 / BETA_CHIN)
    assert D_chin_for_N6B < D  # Chinchilla usa menos tokens que 1.2T

    # Traps:
    # 1) Esqueceu o fator 3 em D_inf = 3D(ratio - 1) -> D_inf / 3
    trap_no_3 = round(D_inf_T / 3.0, 3)
    # 2) Esqueceu de subtrair 1 (usou 3D * ratio) -> 3D * ratio
    trap_no_minus1 = round((3.0 * D * ratio) / 1e12, 3)
    # 3) Usou fator 6 em vez de 3 (6D * (ratio - 1))
    trap_6 = round(2.0 * D_inf_T, 3)
    assert trap_no_3 != D_inf_rounded and trap_no_minus1 != D_inf_rounded and trap_6 != D_inf_rounded

    return D_inf_rounded


def verify_ex_07() -> float:
    """Ex 7 (D3, variation_chain, cap09+cap10): Roofline BF16 vs FP8, tiling FlashAttention e saturação."""
    d_k = 128
    T = 8_192
    M_bytes = 64 * KIB  # 65,536 B

    # (a) Pontos de joelho Roofline
    I_star_bf16 = H100_BF16_PEAK / H100_HBM_BW
    I_star_fp8 = H100_FP8_PEAK / H100_HBM_BW
    assert math.isclose(round(I_star_bf16, 2), 295.22, abs_tol=1e-12)
    assert math.isclose(round(I_star_fp8, 2), 590.75, abs_tol=1e-12)

    # (b) Tiling (B_r, B_c) pela Eq. (10.4)
    M_bf16 = M_bytes // 2
    B_c_bf16 = math.ceil(M_bf16 / (4 * d_k))
    B_r_bf16 = min(B_c_bf16, d_k)
    assert B_c_bf16 == 64 and B_r_bf16 == 64

    M_fp8 = M_bytes // 1
    B_c_fp8 = math.ceil(M_fp8 / (4 * d_k))
    B_r_fp8 = min(B_c_fp8, d_k)
    assert B_c_fp8 == 128 and B_r_fp8 == 128

    # (c) Tráfego HBM causal (loop externo em Q) e intensidade aritmética por cabeça
    flops_causal = 2 * (T ** 2) * d_k  # forward causal = metade de 4 T^2 d_k
    assert flops_causal == 17_179_869_184

    T_r_bf16 = T // B_r_bf16  # 128
    T_r_fp8 = T // B_r_fp8    # 64
    assert T_r_bf16 == 128 and T_r_fp8 == 64

    # Elementos lidos/escritos: Q (Td_k) + O (Td_k) + sum_{i=1}^{T_r} i * 2 B_c d_k = (T_r + 3) T d_k
    bytes_bf16 = (T_r_bf16 + 3) * T * d_k * 2 + 4 * T
    bytes_fp8 = (T_r_fp8 + 3) * T * d_k * 1 + 4 * T
    assert bytes_bf16 == 274_759_680
    assert bytes_fp8 == 70_287_360

    I_bf16 = flops_causal / bytes_bf16
    I_fp8 = flops_causal / bytes_fp8
    I_fp8_rounded = round(I_fp8, 2)
    assert math.isclose(round(I_bf16, 2), 62.53, abs_tol=1e-12)
    assert math.isclose(I_fp8_rounded, 244.42, abs_tol=1e-12)
    assert I_bf16 < I_star_bf16 and I_fp8 < I_star_fp8

    # Razão de redução de bytes (BF16 -> FP8)
    bw_speedup = bytes_bf16 / bytes_fp8
    assert math.isclose(round(bw_speedup, 2), 3.91, abs_tol=1e-12)

    # (d) Limite assintótico quando T -> inf com B_c fixo:
    # I_fp8(T) = (2 T^2 d_k) / ((T/B_c + 3) T d_k * b) -> 2 B_c / b = 256 FLOP/byte < 590.75
    I_asymp_fp8 = 2.0 * B_c_fp8 / 1.0
    I_asymp_bf16 = 2.0 * B_c_bf16 / 2.0
    assert I_asymp_fp8 == 256.0 < I_star_fp8
    assert I_asymp_bf16 == 64.0 < I_star_bf16

    # Traps para I_fp8 = 244.42:
    # 1) Usou 4 T^2 d_k (denso em vez de causal) -> 488.85
    assert math.isclose(round((4 * T * T * d_k) / bytes_fp8, 2), 488.85, abs_tol=1e-12)
    # 2) Manteve B_r = B_c = 64 de BF16 ao trocar para FP8 (esqueceu que SRAM dobra em elementos) -> 125.04
    bytes_fp8_wrong_tile = (T_r_bf16 + 3) * T * d_k * 1 + 4 * T
    assert math.isclose(round(flops_causal / bytes_fp8_wrong_tile, 2), 125.04, abs_tol=1e-12)
    # 3) Calculou I_bf16 em vez de I_fp8 -> 62.53
    assert math.isclose(round(I_bf16, 2), 62.53, abs_tol=1e-12)
    # 4) Assintótico 256.0 ignorando os termos +3 T d_k e +4T
    assert math.isclose(I_asymp_fp8, 256.0, abs_tol=1e-12)

    return I_fp8_rounded


def verify_ex_08() -> None:
    """Ex 8 (D3, critique, cap08+cap09+cap11): auditoria de 3 erros em relatório do Lumen-7B."""
    psi = LUMEN_7B_PSI
    L = 32
    d = 4_096
    V = 32_768
    D = 200e9
    N_d = 8

    # Item 1: Pesos BF16 vs DDP vs ZeRO-1/2/3 em 8 GPUs de 80 GiB
    w_bf16_gib = (2 * psi) / GIB
    ddp_gib = (16 * psi) / GIB
    z1_gib = (4 * psi + 12 * psi / N_d) / GIB
    z2_gib = (2 * psi + 14 * psi / N_d) / GIB
    z3_gib = (16 * psi / N_d) / GIB
    assert math.isclose(round(w_bf16_gib, 2), 11.06, abs_tol=1e-12)
    assert math.isclose(round(ddp_gib, 2), 88.50, abs_tol=1e-12)
    assert ddp_gib > 80.0
    assert math.isclose(round(z1_gib, 2), 30.42, abs_tol=1e-12)
    assert math.isclose(round(z2_gib, 2), 20.74, abs_tol=1e-12)
    assert math.isclose(round(z3_gib, 2), 11.06, abs_tol=1e-12)

    # Item 2: sigma_res está correto (0.02/sqrt(64) = 0.0025), mas Adam+L2 em todos os pesos está errado
    sigma_res = 0.02 / math.sqrt(2 * L)
    assert math.isclose(sigma_res, 0.0025, abs_tol=1e-12)
    n_rmsnorm = (2 * L + 1) * d
    n_emb_unemb = 2 * V * d
    n_no_decay = n_rmsnorm + n_emb_unemb
    assert n_rmsnorm == 266_240
    assert n_emb_unemb == 268_435_456
    assert n_no_decay == 268_701_696

    # Item 3: 6*Psi*D (errado com checkpointing) vs 8*Psi*D (correto)
    c_wrong = 6.0 * psi * D
    c_right = 8.0 * psi * D
    cluster_flops_s = N_d * 400e12  # 3.2 PFLOP/s
    days_wrong = c_wrong / (cluster_flops_s * 86_400.0)
    days_right = c_right / (cluster_flops_s * 86_400.0)
    assert math.isclose(round(c_wrong / 1e21, 2), 7.13, abs_tol=1e-12)
    assert math.isclose(round(c_right / 1e21, 2), 9.50, abs_tol=1e-12)
    assert math.isclose(round(days_wrong, 2), 25.78, abs_tol=1e-12)
    assert math.isclose(round(days_right, 2), 34.37, abs_tol=1e-12)
    assert math.isclose(days_right / days_wrong, 4.0 / 3.0, rel_tol=1e-12)


def verify_ex_09() -> float:
    """Ex 9 (D3, synthesis, cap08+cap09+cap11): Lumen-7B em 32 GPUs (3D + ZeRO-1 + 1F1B + muP + cosseno)."""
    psi = LUMEN_7B_PSI
    N_non_emb = LUMEN_7B_N_NON_EMB
    L = 32
    d = 4_096
    h = 32
    n_kv = 8

    N_t, N_p, N_d = 4, 2, 4
    assert N_t * N_p * N_d == 32
    assert n_kv % N_t == 0 and L % N_p == 0

    B_global = 256
    B_mu = 2
    T = 4_096
    assert B_global % (N_d * B_mu) == 0
    m = B_global // (N_d * B_mu)
    assert m == 32

    # (a) Memória estática 3D + ZeRO-1 e bolha 1F1B
    mem_gpu_gib = (4 * psi / (N_t * N_p) + 12 * psi / (N_t * N_p * N_d)) / GIB
    assert math.isclose(round(mem_gpu_gib, 3), 4.840, abs_tol=1e-12)
    f_bubble = (N_p - 1) / (m + N_p - 1)  # 1/33
    assert math.isclose(f_bubble, 1.0 / 33.0, abs_tol=1e-12)
    assert math.isclose(round(f_bubble * 100.0, 2), 3.03, abs_tol=1e-12)

    # (b) muP e agenda cosseno no ponto médio
    eta_base = 9.6e-3
    eta_hidden = eta_base / (d / LUMEN_NANO_D)
    eta_min = 0.1 * eta_hidden
    assert math.isclose(eta_hidden, 3.0e-4, abs_tol=1e-15)
    T_w = 5_000
    T_tot = 500_000
    t_mid = 252_500
    u = (t_mid - T_w) / (T_tot - T_w)
    assert math.isclose(u, 0.5, abs_tol=1e-12)
    eta_mid = eta_min + 0.5 * (eta_hidden - eta_min) * (1.0 + math.cos(math.pi * u))
    assert math.isclose(eta_mid, 1.65e-4, abs_tol=1e-15)

    # (c) Tempo de parede (8 N_non_emb D com desconto da bolha) e perda Hoffmann
    D = T_tot * B_global * T  # 500_000 * 1_048_576 = 524_288_000_000
    assert D == 524_288_000_000
    C_real = 8.0 * N_non_emb * D
    active_flops_s = 32 * 450e12
    sustained_flops_s = active_flops_s * (1.0 - f_bubble)
    days = C_real / (sustained_flops_s * 86_400.0)
    days_rounded = round(days, 2)

    L_final = hoffmann_loss(N_non_emb, D)
    ppl_final = math.exp(L_final)

    # Traps:
    # 1) Ignorou a bolha 1F1B (1 - 1/33)
    days_no_bubble = C_real / (active_flops_s * 86_400.0)
    # 2) Usou 6ND em vez de 8ND (esqueceu checkpointing)
    days_6nd = (6.0 * N_non_emb * D) / (sustained_flops_s * 86_400.0)
    # 3) Usou Psi untied em vez de N_non_emb
    days_psi = (8.0 * psi * D) / (sustained_flops_s * 86_400.0)

    assert math.isclose(days_rounded, 19.72, abs_tol=1e-12)
    assert math.isclose(round(days_no_bubble, 2), 19.12, abs_tol=1e-12)
    assert math.isclose(round(days_6nd, 2), 14.79, abs_tol=1e-12)
    assert math.isclose(round(days_psi, 2), 20.65, abs_tol=1e-12)
    assert math.isclose(round(L_final, 4), 2.1010, abs_tol=1e-12)

    return days_rounded


def verify_ex_10() -> None:
    """Ex 10 (D4, claim_eval, cap09+cap10+cap11): 1F1B estágio 0, FlashAttention+ckpt e Ring Attention."""
    # (I) Estágio 0 no 1F1B: p * (L/p) * (2 B_mu T d) = L * (2 B_mu T d), invariante a p
    L, B_mu, T, d, b = 80, 2, 4096, 8192, 2
    mem_p4 = 4 * (L // 4) * (B_mu * T * d * b)
    mem_p8 = 8 * (L // 8) * (B_mu * T * d * b)
    assert mem_p4 == mem_p8 == 10 * GIB
    # Mas no último estágio (s = p - 1), há apenas 1 microlote em voo: (L/p) reduz à metade
    mem_last_p4 = 1 * (L // 4) * (B_mu * T * d * b)
    mem_last_p8 = 1 * (L // 8) * (B_mu * T * d * b)
    assert mem_last_p8 == mem_last_p4 // 2

    # (II) No Lumen-7B em T = 4096 (causal): projeções lineares são ~91.4% dos FLOPs de forward do bloco
    n_lin_7b = 177_209_344
    fwd_lin = 2 * n_lin_7b
    fwd_attn_causal = 2 * 4096 * 4096  # 2 d T por token
    share_lin = fwd_lin / (fwd_lin + fwd_attn_causal)
    assert math.isclose(round(share_lin * 100.0, 2), 91.35, abs_tol=1e-12)

    # (III) Associatividade e comutatividade do online softmax sobre permutações arbitrárias
    rng = np.random.default_rng(10)
    s = rng.normal(size=12)
    V = rng.normal(size=(12, 4))
    # Referência global
    m_ref = np.max(s)
    p_ref = np.exp(s - m_ref)
    o_ref = (p_ref @ V) / np.sum(p_ref)

    # Partição em 3 blocos válidos + 1 bloco totalmente mascarado (-inf) sob permutações
    s_masked = np.full(4, -np.inf, dtype=np.float64)
    V_masked = rng.normal(size=(4, 4))
    blocks = [(s[0:4], V[0:4]), (s[4:8], V[4:8]), (s[8:12], V[8:12]), (s_masked, V_masked)]
    for perm in ([0, 1, 2, 3], [3, 2, 0, 1], [1, 3, 2, 0], [2, 1, 0, 3]):
        m_acc = -np.inf
        l_acc = 0.0
        o_acc = np.zeros(4)
        for idx in perm:
            sb, Vb = blocks[idx]
            mb = float(np.max(sb))
            valid = math.isfinite(mb)
            if not valid:
                continue
            pb = np.exp(sb - mb)
            lb = float(np.sum(pb))
            m_new = max(m_acc, mb)
            alpha = 0.0 if not math.isfinite(m_acc) else math.exp(m_acc - m_new)
            beta = math.exp(mb - m_new)
            l_acc = alpha * l_acc + beta * lb
            o_acc = alpha * o_acc + beta * (pb @ Vb)
            m_acc = m_new
        assert np.allclose(o_acc / l_acc, o_ref, atol=1e-14)


def verify_ex_11() -> float:
    """Ex 11 (D4, construct, cap10+cap11): fusão LSE sigmoidal do Ring Attention em 2 GPUs."""
    s_A = np.array([2.0, 4.0], dtype=np.float64)
    V_A = np.array([[1.0, 0.0], [3.0, 2.0]], dtype=np.float64)
    s_B = np.array([5.0, 3.0], dtype=np.float64)
    V_B = np.array([[0.0, 4.0], [2.0, 6.0]], dtype=np.float64)

    # Estatísticas locais em cada GPU
    m_A = float(np.max(s_A))
    p_A = np.exp(s_A - m_A)
    l_A = float(np.sum(p_A))
    L_A = m_A + math.log(l_A)
    o_A = (p_A @ V_A) / l_A

    m_B = float(np.max(s_B))
    p_B = np.exp(s_B - m_B)
    l_B = float(np.sum(p_B))
    L_B = m_B + math.log(l_B)
    o_B = (p_B @ V_B) / l_B

    # L_B - L_A é exatamente 1.0!
    assert math.isclose(L_B - L_A, 1.0, abs_tol=1e-14)
    w_A = sigmoid(L_A - L_B)  # sigmoid(-1)
    w_B = sigmoid(L_B - L_A)  # sigmoid(+1)
    assert math.isclose(w_A + w_B, 1.0, abs_tol=1e-15)
    assert math.isclose(round(w_B, 4), 0.7311, abs_tol=1e-12)
    assert math.isclose(round(w_A, 4), 0.2689, abs_tol=1e-12)

    o_AB = w_A * o_A + w_B * o_B
    L_AB = max(L_A, L_B) + math.log(1.0 + math.exp(-abs(L_A - L_B)))

    # Verificação contra softmax global monolítica
    s_all = np.concatenate([s_A, s_B])
    V_all = np.vstack([V_A, V_B])
    m_all = float(np.max(s_all))
    e_all = np.exp(s_all - m_all)
    o_ref = (e_all @ V_all) / float(np.sum(e_all))
    L_ref = m_all + math.log(float(np.sum(e_all)))
    assert np.allclose(o_AB, o_ref, atol=1e-14)
    assert math.isclose(L_AB, L_ref, abs_tol=1e-14)

    # Teste numérico de associatividade em 3 blocos
    s_C = np.array([1.5, 4.5], dtype=np.float64)
    V_C = np.array([[5.0, -1.0], [2.0, 3.0]], dtype=np.float64)

    def local_summary(sv: np.ndarray, vv: np.ndarray) -> tuple[float, np.ndarray]:
        mv = float(np.max(sv))
        ev = np.exp(sv - mv)
        lv = float(np.sum(ev))
        return mv + math.log(lv), (ev @ vv) / lv

    def merge(a: tuple[float, np.ndarray], b: tuple[float, np.ndarray]) -> tuple[float, np.ndarray]:
        La, oa = a
        Lb, ob = b
        Lab = max(La, Lb) + math.log(1.0 + math.exp(-abs(La - Lb)))
        oab = sigmoid(La - Lb) * oa + sigmoid(Lb - La) * ob
        return Lab, oab

    sumA, sumB, sumC = local_summary(s_A, V_A), local_summary(s_B, V_B), local_summary(s_C, V_C)
    L_left, o_left = merge(merge(sumA, sumB), sumC)
    L_right, o_right = merge(sumA, merge(sumB, sumC))
    assert math.isclose(L_left, L_right, abs_tol=1e-14)
    assert np.allclose(o_left, o_right, atol=1e-14)

    # (d) Ring Attention no Lumen-70B (n_kv=8, d_k=128, T=65536, N_c=8, BF16, B_mu=1)
    T_long = 65_536
    N_c = 8
    shard_tokens = T_long // N_c  # 8192
    n_kv_70b = 8
    d_k_70b = 128
    hop_bytes = 2 * shard_tokens * n_kv_70b * d_k_70b * 2  # K e V em BF16
    assert hop_bytes == 32 * MIB
    total_ring_mib = (N_c - 1) * (hop_bytes / MIB)
    assert math.isclose(total_ring_mib, 224.0, abs_tol=1e-12)

    o1_rounded = round(float(o_AB[0]), 4)
    o2_rounded = round(float(o_AB[1]), 4)

    # Traps para o1:
    # 1) Média simples (o_A + o_B)/2 -> 1.5000
    trap_mean = round(float(0.5 * (o_A[0] + o_B[0])), 4)
    # 2) Trocou os pesos sigmoid(L_B - L_A) e sigmoid(L_A - L_B)
    trap_swapped = round(float(w_B * o_A[0] + w_A * o_B[0]), 4)
    # 3) Informou o2 em vez de o1
    # 4) Usou apenas a saída do bloco B (o_B[0])
    assert math.isclose(o1_rounded, 0.9170, abs_tol=1e-12)
    assert math.isclose(o2_rounded, 3.5723, abs_tol=1e-12)
    assert math.isclose(trap_mean, 1.5, abs_tol=1e-12)
    assert math.isclose(trap_swapped, 2.0830, abs_tol=1e-12)
    assert math.isclose(round(float(o_B[0]), 4), 0.2384, abs_tol=1e-12)

    return o1_rounded


def verify_ex_12() -> None:
    """Ex 12 (D4, critique, cap08+cap10+cap11): caça a 3 bugs silenciosos em passo distribuído TP+BF16+AdamW."""
    # Contraexemplo numérico do Bug 1 (omissão de All-Reduce de dX no backward do Megatron TP)
    # SwiGLU simplificada sem não linearidade ou com SiLU exata em d=2, d_ff=2, N_t=2
    x_mono = torch.tensor([1.0, 1.0], requires_grad=True)
    W_gate = torch.eye(2)
    W_up = torch.eye(2)
    W_down = torch.tensor([[1.0, 0.0], [2.0, 0.0]])  # saída y = [SiLU(1)*1 + 2*SiLU(1), 0]
    y_mono = (F.silu(x_mono @ W_gate) * (x_mono @ W_up)) @ W_down
    loss_mono = y_mono[0]
    loss_mono.backward()
    gx_true = x_mono.grad.detach().clone()

    # TP N_t = 2: rank 0 tem coluna 0 de W_gate/W_up e linha 0 de W_down; rank 1 tem coluna 1 / linha 1
    x0 = torch.tensor([1.0, 1.0], requires_grad=True)
    x1 = torch.tensor([1.0, 1.0], requires_grad=True)
    y0 = (F.silu(x0 @ W_gate[:, 0:1]) * (x0 @ W_up[:, 0:1])) @ W_down[0:1, :]
    y1 = (F.silu(x1 @ W_gate[:, 1:2]) * (x1 @ W_up[:, 1:2])) @ W_down[1:2, :]
    loss_tp = (y0 + y1)[0]
    loss_tp.backward()

    # Sem All-Reduce em dX: rank 0 só enxerga x0.grad = [c, 0], rank 1 só enxerga x1.grad = [0, 2c]
    # Com All-Reduce: x0.grad + x1.grad == gx_true!
    s1 = sigmoid(1.0)
    dsilu_1 = s1 * (1.0 + 1.0 * (1.0 - s1))  # d/dz [z * silu(z)] = z * dsilu(z) + silu(z)
    c_val = dsilu_1 + s1  # d/dz [z * silu(z)] em z=1
    assert math.isclose(c_val, float(gx_true[0].item()), abs_tol=1e-6)
    assert math.isclose(2.0 * c_val, float(gx_true[1].item()), abs_tol=1e-6)
    assert torch.allclose(x0.grad, torch.tensor([c_val, 0.0]), atol=1e-6)
    assert torch.allclose(x1.grad, torch.tensor([0.0, 2.0 * c_val]), atol=1e-6)
    assert torch.allclose(x0.grad + x1.grad, gx_true, atol=1e-6)

    # Contraexemplo do Bug 2: recorte local independente vs recorte global TP
    # Rank 0 tem ||g_shard0|| = 3.0, Rank 1 tem ||g_shard1|| = 4.0, replicado ||g_rep|| = 0.0, c = 1.0
    g_s0, g_s1 = 3.0, 4.0
    global_norm = math.sqrt(g_s0 ** 2 + g_s1 ** 2)
    assert math.isclose(global_norm, 5.0, abs_tol=1e-12)
    # Global: escala ambos por 1/5 = 0.2 -> [0.6, 0.8] (preserva razão 3/4 = 0.75)
    # Local independente: escala rank 0 por 1/3 e rank 1 por 1/4 -> [1.0, 1.0] (razão vira 1.0, norma global vira sqrt(2) > 1!)
    assert math.isclose(math.sqrt(1.0 ** 2 + 1.0 ** 2), math.sqrt(2.0), abs_tol=1e-12)
    # Se somar g_rep^2 em todos os ranks sem separar, g_rep^2 é contado N_t vezes!
    g_rep = 1.0
    true_sq = g_rep ** 2 + g_s0 ** 2 + g_s1 ** 2      # 1 + 9 + 16 = 26
    naive_sq = (g_rep ** 2 + g_s0 ** 2) + (g_rep ** 2 + g_s1 ** 2)  # 27 (conta g_rep^2 2x)
    assert true_sq == 26.0 and naive_sq == 27.0

    # Contraexemplo do Bug 3: BF16 in-place + Adam+L2 acoplado (já verificado via Ex 1 e Ex 5)
    w_bf16 = torch.tensor(1.0, dtype=torch.bfloat16)
    assert (w_bf16 - torch.tensor(1e-4, dtype=torch.bfloat16)).item() == 1.0


def verify_ex_13() -> None:
    """Ex 13 (D5, claim_eval, cap08+cap09+cap10+cap11): 4 teses de fronteira da Parte III."""
    # (I) Dobrar largura d -> 2d com L, d_k fixos, d_ff = (8/3)d, n_kv = h/4
    for d in (3072, 6144):
        n_lin = 2 * d * d + 2 * d * (d // 4) + 3 * d * (8 * d // 3)
        assert n_lin == int(10.5 * d * d)
    n1 = 10.5 * (3072 ** 2)
    n2 = 10.5 * (6144 ** 2)
    assert n2 / n1 == 4.0
    # T*_denso / d = N_lin / (2 d^2) = 5.25 constante
    assert (n1 / (2 * 3072)) / 3072 == (n2 / (2 * 6144)) / 6144 == 5.25
    # C = 6 N D com D = 20 N -> C2 / C1 = 16
    assert (6 * n2 * 20 * n2) / (6 * n1 * 20 * n1) == 16.0

    # (II) QK-Norm em d_k = 128: cota máxima sqrt(128) ~ 11.3137; exp(sqrt(128)) > 65504 (overflow em FP16!)
    s_max = math.sqrt(128.0)
    exp_s_max = math.exp(s_max)
    fp16_max = float(torch.finfo(torch.float16).max)
    bf16_max = float(torch.finfo(torch.bfloat16).max)
    assert math.isclose(round(s_max, 4), 11.3137, abs_tol=1e-12)
    assert fp16_max == 65_504.0
    assert exp_s_max > fp16_max, "Esperava overflow de exp(sqrt(128)) em FP16!"
    assert math.isclose(round(exp_s_max, 1), 81937.2, abs_tol=1e-12)
    assert exp_s_max < bf16_max
    # Conferir overflow real em torch.float16
    assert torch.isinf(torch.exp(torch.tensor(s_max, dtype=torch.float16))).item()
    assert torch.isfinite(torch.exp(torch.tensor(s_max, dtype=torch.bfloat16))).item()

    # (III) Memória estática 3D+ZeRO-3 = 16*Psi / N_GPU, mas N_t > 8 viola GQA (n_kv=8) e sai do NVLink (9x)
    assert NVLINK_BW_UNI / IB_BW_UNI == 9.0

    # (IV) Equivalência exata DDP (N_d=1, acumulação) vs ZeRO-2 (N_d=8) em float64
    rng = np.random.default_rng(13)
    theta0 = rng.normal(size=16)
    grads_micro = rng.normal(size=(8, 16))
    lr, wd, b1, b2, eps = 3e-4, 0.1, 0.9, 0.95, 1e-8

    # Trajetória DDP (média dos 8 microlotes)
    g_avg = grads_micro.mean(axis=0)
    m_ddp = (1 - b1) * g_avg
    v_ddp = (1 - b2) * (g_avg ** 2)
    m_hat = m_ddp / (1 - b1)
    v_hat = v_ddp / (1 - b2)
    theta_ddp = (1 - lr * wd) * theta0 - lr * m_hat / (np.sqrt(v_hat) + eps)

    # Trajetória ZeRO-2: cada uma das 8 GPUs recebe 2 coordenadas após Reduce-Scatter, atualiza local e faz All-Gather
    shards = []
    for r in range(8):
        sl = slice(2 * r, 2 * r + 2)
        g_r = grads_micro[:, sl].mean(axis=0)
        m_r = (1 - b1) * g_r
        v_r = (1 - b2) * (g_r ** 2)
        th_r = (1 - lr * wd) * theta0[sl] - lr * (m_r / (1 - b1)) / (np.sqrt(v_r / (1 - b2)) + eps)
        shards.append(th_r)
    theta_z2 = np.concatenate(shards)
    assert np.allclose(theta_ddp, theta_z2, atol=1e-15)


def verify_ex_14() -> float:
    """Ex 14 (D5, synthesis, cap08+cap09+cap10+cap11): projeto ponta a ponta do Lumen-25B em 128 GPUs."""
    # Arquitetura Lumen-25B (untied, sem viés)
    L = 64
    d = 6_144
    h = 48
    n_kv = 8
    d_k = d // h
    d_ff = 16_384  # exato (8/3) * d
    V = 32_768
    assert d_k == 128 and 3 * d_ff == 8 * d

    # (a) cap08: init residual, muP, grupos AdamW e z-loss inicial
    sigma_res = 0.02 / math.sqrt(2 * L)
    assert math.isclose(round(sigma_res, 6), 0.001768, abs_tol=1e-12)
    m_width = d / LUMEN_NANO_D
    assert m_width == 48.0
    eta_base = 9.6e-3
    eta_hidden = eta_base / m_width
    assert math.isclose(eta_hidden, 2.0e-4, abs_tol=1e-15)

    p_gqa = 2 * d * d + 2 * d * (n_kv * d_k)
    p_swiglu = 3 * d * d_ff
    n_lin_blk = p_gqa + p_swiglu
    p_norms_blk = 2 * d
    n_blk = n_lin_blk + p_norms_blk
    n_non_emb = L * n_blk + d
    p_we_wu = 2 * V * d
    psi_total = n_non_emb + p_we_wu
    n_no_decay = p_we_wu + (2 * L + 1) * d

    assert p_gqa == 88_080_384
    assert p_swiglu == 301_989_888
    assert n_lin_blk == 390_070_272
    assert n_non_emb == 24_965_289_984
    assert psi_total == 25_367_943_168
    assert n_no_decay == 403_445_760
    assert n_no_decay + L * n_lin_blk == psi_total

    # z-loss inicial em logits z = 0 (lambda_z = 1e-4)
    ce_init = math.log(V)
    z_loss_init = 1e-4 * (ce_init ** 2)
    assert math.isclose(round(ce_init, 4), 10.3972, abs_tol=1e-12)
    assert math.isclose(round(z_loss_init, 5), 0.01081, abs_tol=1e-12)

    # (b) cap09: 16*Psi, T*_causal, C0 = 3e23 FLOPs, D e perda Hoffmann
    mem_16psi_gib = (16 * psi_total) / GIB
    assert math.isclose(round(mem_16psi_gib, 2), 378.01, abs_tol=1e-12)
    t_star_causal = n_lin_blk / d
    assert t_star_causal == 63_488.0

    C0 = 3.0e23
    N_opt_C0, D_opt_C0, L_opt_C0 = hoffmann_opt(C0)
    D_train = C0 / (6.0 * n_non_emb)
    L_train = hoffmann_loss(n_non_emb, D_train)
    assert math.isclose(round(N_opt_C0 / 1e9, 2), 23.98, abs_tol=1e-12)
    assert math.isclose(round(D_train / 1e12, 3), 2.003, abs_tol=1e-12)
    assert math.isclose(round(L_train, 4), 1.9561, abs_tol=1e-12)
    assert math.isclose(round(L_opt_C0, 4), 1.9561, abs_tol=1e-12)
    assert abs(L_train - L_opt_C0) < 1e-4  # Lumen-25B está praticamente no mínimo exato de 3e23!

    # (c) cap10: SDPA vs FlashAttention por bloco sob N_t = 8 (T = 8192, B_mu = 2) e swamping em w = 1.0
    N_t, N_p, N_d = 8, 4, 4
    assert N_t * N_p * N_d == 128
    assert n_kv % N_t == 0 and h % N_t == 0 and L % N_p == 0
    h_loc = h // N_t  # 6 cabeças/GPU
    T = 8_192
    B_mu = 2
    sdpa_gpu_1blk_gib = (2 * B_mu * h_loc * (T ** 2) * 2) / GIB
    flash_l_gpu_1blk_kib = (B_mu * h_loc * T * 4) / KIB
    assert math.isclose(sdpa_gpu_1blk_gib, 3.0, abs_tol=1e-12)
    assert math.isclose(flash_l_gpu_1blk_kib, 384.0, abs_tol=1e-12)
    tau_bf16_w1 = 0.5 * (2.0 ** -7)  # 2^-8 = 0.00390625
    assert eta_hidden < tau_bf16_w1  # 2e-4 < 3.90625e-3 (swamping sem mestre FP32)
    assert math.isclose(tau_bf16_w1 / eta_hidden, 19.53125, abs_tol=1e-12)

    # (d) cap11: 3D + ZeRO-1 + 1F1B + activation checkpointing em 128 GPUs
    B_global = 256
    m = B_global // (N_d * B_mu)
    assert m == 32
    f_bubble = (N_p - 1) / (m + N_p - 1)  # 3/35
    assert math.isclose(f_bubble, 3.0 / 35.0, abs_tol=1e-12)

    static_3d_z1_gib = (4 * psi_total / (N_t * N_p) + 12 * psi_total / (N_t * N_p * N_d)) / GIB
    act_stage0_gib = (L * 2 * B_mu * T * d) / GIB
    assert math.isclose(round(static_3d_z1_gib, 2), 5.17, abs_tol=1e-12)
    assert math.isclose(act_stage0_gib, 12.0, abs_tol=1e-12)

    # Tempo de parede real com C_real = 8 N_non_emb D = (4/3) C0 = 4e23 FLOPs
    C_real = 8.0 * n_non_emb * D_train
    assert math.isclose(C_real, 4.0e23, rel_tol=1e-12)
    active_cluster_flops = 128 * (0.40 * H100_BF16_PEAK)
    sustained_cluster_flops = active_cluster_flops * (1.0 - f_bubble)
    assert math.isclose(round(sustained_cluster_flops / 1e16, 4), 4.6297, abs_tol=1e-12)
    days = C_real / (sustained_cluster_flops * 86_400.0)
    days_rounded = round(days, 2)

    # Traps:
    # 1) Omitiu checkpointing (usou C0 = 3e23 em vez de 4e23) -> 75.00 dias
    days_6nd = C0 / (sustained_cluster_flops * 86_400.0)
    # 2) Omitiu a bolha 1F1B (3/35) -> 91.43 dias
    days_no_bubble = C_real / (active_cluster_flops * 86_400.0)
    # 3) Omitiu MFU de 40% (usou pico nominal 989 TFLOP/s) -> 40.00 dias
    days_no_mfu = C_real / (128 * H100_BF16_PEAK * (1.0 - f_bubble) * 86_400.0)
    # 4) Omitiu ambos (6ND e sem bolha) -> 68.57 dias
    days_6nd_no_bubble = C0 / (active_cluster_flops * 86_400.0)

    assert math.isclose(days_rounded, 100.00, abs_tol=1e-12)
    assert math.isclose(round(days_6nd, 2), 75.00, abs_tol=1e-12)
    assert math.isclose(round(days_no_bubble, 2), 91.43, abs_tol=1e-12)
    assert math.isclose(round(days_no_mfu, 2), 40.00, abs_tol=1e-12)
    assert math.isclose(round(days_6nd_no_bubble, 2), 68.57, abs_tol=1e-12)

    return days_rounded


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-03.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01_ratio = verify_ex_01()
    ex02_ms = verify_ex_02()
    ex03_d_inf = verify_ex_03()
    ex04_mib = verify_ex_04()
    verify_ex_05()
    ex06_d_inf = verify_ex_06()
    ex07_i_fp8 = verify_ex_07()
    verify_ex_08()
    ex09_days = verify_ex_09()
    verify_ex_10()
    ex11_o1 = verify_ex_11()
    verify_ex_12()
    verify_ex_13()
    ex14_days = verify_ex_14()

    validate_env_numeric_checks(
        {
            "pratica-parte-03-ex-01": ex01_ratio,
            "pratica-parte-03-ex-02": ex02_ms,
            "pratica-parte-03-ex-03": ex03_d_inf,
            "pratica-parte-03-ex-04": ex04_mib,
            "pratica-parte-03-ex-06": ex06_d_inf,
            "pratica-parte-03-ex-07": ex07_i_fp8,
            "pratica-parte-03-ex-09": ex09_days,
            "pratica-parte-03-ex-11": ex11_o1,
            "pratica-parte-03-ex-14": ex14_days,
        }
    )
    print("pratica_parte_03_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
