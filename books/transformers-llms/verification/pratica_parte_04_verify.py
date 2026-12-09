from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

# Constantes congeladas da família Lumen-LM (cap12–cap15)
GIB = 1024 ** 3
MIB = 1024 ** 2

# Lumen-7B (cap12–cap15)
LUMEN_7B_L = 32
LUMEN_7B_D = 4_096
LUMEN_7B_H = 32
LUMEN_7B_NKV = 8
LUMEN_7B_DK = 128
LUMEN_7B_DKV = 1_024
LUMEN_7B_DFF = 11_008
LUMEN_7B_PSI = 5_939_400_704
LUMEN_7B_PSI_LIN = 5_670_699_008
LUMEN_7B_PSI_EMB_NORM = 268_701_696
LUMEN_7B_PSI_RM = 5_805_187_072

# Lumen-70B (cap12)
LUMEN_70B_L = 80
LUMEN_70B_D = 8_192
LUMEN_70B_H = 64
LUMEN_70B_NKV = 8
LUMEN_70B_DK = 128
LUMEN_70B_DKV = 1_024
LUMEN_70B_DFF = 28_672
LUMEN_70B_PSI = 68_989_231_104
LUMEN_70B_PSI_LIN = 68_451_041_280
LUMEN_70B_PSI_EMB_NORM = 538_189_824

# Dupla quantização QLoRA (B1=64, B2=256)
B1_DQ = 64
B2_DQ = 256
B_DQ_BITS = 4.0 + 8.0 / B1_DQ + 32.0 / (B1_DQ * B2_DQ)  # 4.126953125 bits/peso


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def k3(u: float) -> float:
    return u - math.log(u) - 1.0


def lora_params_7lin(L: int, d: int, d_kv: int, d_ff: int, r: int) -> int:
    """Parâmetros LoRA nas 7 matrizes lineares (Q, K, V, O, gate, up, down) em L blocos."""
    per_block = (
        2 * (d + d)          # W_Q, W_O: (d, d)
        + 2 * (d + d_kv)     # W_K, W_V: (d, d_kv)
        + 3 * (d + d_ff)     # W_gate, W_up, W_down: (d, d_ff) ou (d_ff, d)
    ) * r
    return L * per_block


def verify_ex_01() -> float:
    """Ex 1 (D1, apply, cap12+cap14): máscara assistant-only em DPO vs. distorção no SimPO."""
    len_x, len_w, len_l = 20, 20, 60
    lp_theta_x, lp_ref_x = -40.0, -44.0
    lp_theta_w, lp_ref_w = -16.0, -18.0
    lp_theta_l, lp_ref_l = -54.0, -55.0

    # (a) DPO com e sem máscara (beta = 0.5)
    beta_dpo = 0.5
    r_hat_w = beta_dpo * (lp_theta_w - lp_ref_w)   # 0.5 * (+2.0) = 1.0
    r_hat_l = beta_dpo * (lp_theta_l - lp_ref_l)   # 0.5 * (+1.0) = 0.5
    delta_dpo = r_hat_w - r_hat_l                   # 0.5
    w_theta = sigmoid(-delta_dpo)                   # sigmoid(-0.5) ~ 0.377541
    assert math.isclose(r_hat_w, 1.0, abs_tol=1e-12)
    assert math.isclose(r_hat_l, 0.5, abs_tol=1e-12)
    assert math.isclose(delta_dpo, 0.5, abs_tol=1e-12)
    assert math.isclose(round(w_theta, 4), 0.3775, abs_tol=1e-12)

    # Sem máscara: soma lp_theta_x e lp_ref_x em ambas
    r_hat_w_nomask = beta_dpo * ((lp_theta_x + lp_theta_w) - (lp_ref_x + lp_ref_w))  # 3.0
    r_hat_l_nomask = beta_dpo * ((lp_theta_x + lp_theta_l) - (lp_ref_x + lp_ref_l))  # 2.5
    assert math.isclose(r_hat_w_nomask - r_hat_l_nomask, delta_dpo, abs_tol=1e-12)

    # (b) SimPO com máscara (beta = 2.0, gamma = 0.5)
    beta_simpo, gamma = 2.0, 0.5
    mean_w_masc = lp_theta_w / len_w               # -0.80
    mean_l_masc = lp_theta_l / len_l               # -0.90
    delta_simpo_masc = beta_simpo * (mean_w_masc - mean_l_masc) - gamma  # -0.30
    assert math.isclose(mean_w_masc, -0.80, abs_tol=1e-12)
    assert math.isclose(mean_l_masc, -0.90, abs_tol=1e-12)
    assert math.isclose(delta_simpo_masc, -0.30, abs_tol=1e-12)

    # (c) SimPO sem máscara (inclui prompt no numerador e denominador)
    mean_w_sem = (lp_theta_x + lp_theta_w) / (len_x + len_w)   # -56 / 40 = -1.40
    mean_l_sem = (lp_theta_x + lp_theta_l) / (len_x + len_l)   # -94 / 80 = -1.175
    delta_simpo_sem = beta_simpo * (mean_w_sem - mean_l_sem) - gamma     # -0.95
    assert math.isclose(mean_w_sem, -1.40, abs_tol=1e-12)
    assert math.isclose(mean_l_sem, -1.175, abs_tol=1e-12)
    assert math.isclose(delta_simpo_sem, -0.95, abs_tol=1e-12)

    distortion = delta_simpo_sem - delta_simpo_masc  # -0.65
    assert math.isclose(distortion, -0.65, abs_tol=1e-12)

    # Verificação das perdas SimPO
    loss_masc = -math.log(sigmoid(delta_simpo_masc))
    loss_sem = -math.log(sigmoid(delta_simpo_sem))
    assert math.isclose(round(loss_masc, 4), 0.8544, abs_tol=1e-12)
    assert math.isclose(round(loss_sem, 4), 1.2770, abs_tol=1e-12)

    # Traps:
    # 1) Informou apenas delta_simpo_sem = -0.95
    assert math.isclose(delta_simpo_sem, -0.95, abs_tol=1e-12)
    # 2) Informou valor positivo +0.65 (inverteu ordem da subtração)
    assert math.isclose(-distortion, 0.65, abs_tol=1e-12)
    # 3) Esqueceu de multiplicar por beta_simpo = 2.0 -> -0.325
    assert math.isclose(distortion / 2.0, -0.325, abs_tol=1e-12)
    # 4) Informou apenas delta_simpo_masc = -0.30
    assert math.isclose(delta_simpo_masc, -0.30, abs_tol=1e-12)

    return round(distortion, 4)


def verify_ex_02() -> float:
    """Ex 2 (D1, apply, cap13+cap15): KL por token do PPO vs. vantagem em grupo e k3 do GRPO."""
    G = 8
    rewards = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    beta = 0.05
    eps = 0.2
    pi_old = 0.25
    pi_theta = 0.50
    pi_ref = 0.20

    # (a) Vantagens populacionais
    r_bar = float(rewards.mean())      # 3/8 = 0.375
    sigma_r = float(rewards.std(ddof=0))  # sqrt(15)/8
    a_plus = (1.0 - r_bar) / sigma_r   # sqrt(5/3)
    a_minus = (0.0 - r_bar) / sigma_r  # -sqrt(3/5)
    assert math.isclose(r_bar, 0.375, abs_tol=1e-12)
    assert math.isclose(a_plus, math.sqrt(5.0 / 3.0), abs_tol=1e-12)
    assert math.isclose(a_minus, -math.sqrt(3.0 / 5.0), abs_tol=1e-12)
    assert math.isclose(3 * a_plus + 5 * a_minus, 0.0, abs_tol=1e-12)

    # (b) Recompensa KL do PPO vs. penalidade -beta * k3(u) do GRPO
    r_kl_ppo = -beta * math.log(pi_theta / pi_ref)       # -0.05 * ln(2.5) ~ -0.045815
    u = pi_ref / pi_theta                                # 0.40
    k3_u = k3(u)                                         # 0.40 - ln(0.40) - 1 ~ 0.316291
    pen_grpo = -beta * k3_u                              # ~ -0.015815
    assert math.isclose(u, 0.40, abs_tol=1e-12)
    assert math.isclose(round(r_kl_ppo, 6), -0.045815, abs_tol=1e-12)
    assert math.isclose(round(k3_u, 6), 0.316291, abs_tol=1e-12)
    assert math.isclose(round(pen_grpo, 6), -0.015815, abs_tol=1e-12)

    # (c) Contribuição do token ao objetivo GRPO
    rho = pi_theta / pi_old  # 2.0 > 1.2
    surr = min(rho * a_plus, min(max(rho, 1.0 - eps), 1.0 + eps) * a_plus)  # 1.2 * sqrt(5/3)
    obj_token = surr - beta * k3_u
    obj_rounded = round(obj_token, 4)
    assert math.isclose(rho, 2.0, abs_tol=1e-12)
    assert math.isclose(surr, 1.2 * math.sqrt(5.0 / 3.0), abs_tol=1e-12)
    assert math.isclose(obj_rounded, 1.5334, abs_tol=1e-12)

    # Traps:
    # 1) Esqueceu o recorte PPO (usou rho = 2.0) -> 2.5662
    trap_noclip = round(rho * a_plus - beta * k3_u, 4)
    assert math.isclose(trap_noclip, 2.5662, abs_tol=1e-12)
    # 2) Usou desvio-padrão amostral (G - 1 = 7) -> 1.4333
    a_plus_sample = (1.0 - r_bar) / float(rewards.std(ddof=1))
    trap_sample = round(1.2 * a_plus_sample - beta * k3_u, 4)
    assert math.isclose(trap_sample, 1.4333, abs_tol=1e-12)
    # 3) Usou -beta * ln(pi_theta/pi_ref) do PPO em vez de -beta * k3(u) -> 1.5034
    trap_ppo_kl = round(surr + r_kl_ppo, 4)
    assert math.isclose(trap_ppo_kl, 1.5034, abs_tol=1e-12)
    # 4) Inverteu u = pi_theta / pi_ref = 2.5 -> 1.5200
    trap_inv_u = round(surr - beta * k3(pi_theta / pi_ref), 4)
    assert math.isclose(trap_inv_u, 1.5200, abs_tol=1e-12)

    return obj_rounded


def verify_ex_03() -> float:
    """Ex 3 (D2, variation_chain, cap12+cap13+cap14+cap15): Lumen-70B sob treino completo, LoRA e QLoRA (r=32)."""
    psi = LUMEN_70B_PSI
    psi_lin = LUMEN_70B_PSI_LIN
    psi_emb_norm = LUMEN_70B_PSI_EMB_NORM
    assert psi_lin + psi_emb_norm == psi

    # (a) Treino completo
    ppo_full = 36 * psi / GIB
    dpo_grpo_full = 18 * psi / GIB
    simpo_full = 16 * psi / GIB
    assert math.isclose(round(ppo_full, 2), 2313.04, abs_tol=1e-12)
    assert math.isclose(round(dpo_grpo_full, 2), 1156.52, abs_tol=1e-12)
    assert math.isclose(round(simpo_full, 2), 1028.02, abs_tol=1e-12)

    # (b) LoRA BF16 (r = 32, 7 lineares) com base compartilhada
    r = 32
    psi_lora = lora_params_7lin(LUMEN_70B_L, LUMEN_70B_D, LUMEN_70B_DKV, LUMEN_70B_DFF, r)
    assert psi_lora == 414_187_520
    base_bf16 = 2 * psi / GIB
    lora_states = 16 * psi_lora / GIB
    dpo_grpo_lora = base_bf16 + lora_states
    ppo_lora = 2 * dpo_grpo_lora
    assert math.isclose(round(base_bf16, 2), 128.50, abs_tol=1e-12)
    assert math.isclose(round(lora_states, 2), 6.17, abs_tol=1e-12)
    assert math.isclose(round(dpo_grpo_lora, 2), 134.67, abs_tol=1e-12)
    assert math.isclose(round(ppo_lora, 2), 269.35, abs_tol=1e-12)

    # (c) QLoRA NF4 + DQ (r = 32, 7 lineares) com base compartilhada
    base_qlora = ((B_DQ_BITS / 8.0) * psi_lin + 2.0 * psi_emb_norm) / GIB
    grpo_qlora = base_qlora + lora_states
    ppo_qlora = 2.0 * grpo_qlora
    ppo_qlora_rounded = round(ppo_qlora, 2)
    assert math.isclose(round(base_qlora, 2), 33.89, abs_tol=1e-12)
    assert math.isclose(round(grpo_qlora, 2), 40.06, abs_tol=1e-12)
    assert math.isclose(ppo_qlora_rounded, 80.12, abs_tol=1e-12)
    assert grpo_qlora < 80.0 and ppo_qlora > 80.0

    # Traps para 80.12 GiB:
    # 1) Informou apenas GRPO/DPO + QLoRA (1 base + 1 adaptador) -> 40.06
    assert math.isclose(round(grpo_qlora, 2), 40.06, abs_tol=1e-12)
    # 2) Não compartilhou as bases (4 bases NF4+DQ + 2 adaptadores) -> 147.90
    trap_noshare = round(4.0 * base_qlora + 2.0 * lora_states, 2)
    assert math.isclose(trap_noshare, 147.90, abs_tol=1e-12)
    # 3) Usou 4.5 bits sem dupla quantização -> 86.07
    base_nodq = ((4.5 / 8.0) * psi_lin + 2.0 * psi_emb_norm) / GIB
    trap_nodq = round(2.0 * (base_nodq + lora_states), 2)
    assert math.isclose(trap_nodq, 86.07, abs_tol=1e-12)
    # 4) Omitiu os estados LoRA do crítico (2 bases + 1 adaptador) -> 73.95
    trap_nocritic_lora = round(2.0 * base_qlora + lora_states, 2)
    assert math.isclose(trap_nocritic_lora, 73.95, abs_tol=1e-12)

    return ppo_qlora_rounded


def verify_ex_04() -> float:
    """Ex 4 (D2, apply, cap13+cap14): política ótima fechada, KL e limiar de Goodhart."""
    pi_ref = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    r = np.array([0.0, 1.0, 2.0, 4.0], dtype=np.float64)

    results = {}
    for beta in (1.0, 2.0):
        unnorm = pi_ref * np.exp(r / beta)
        Z = float(unnorm.sum())
        pi_star = unnorm / Z
        exp_r = float((pi_star * r).sum())
        kl_direct = float((pi_star * np.log(pi_star / pi_ref)).sum())
        kl_formula = exp_r / beta - math.log(Z)
        assert math.isclose(kl_direct, kl_formula, abs_tol=1e-12)
        J_val = exp_r - beta * kl_direct
        assert math.isclose(J_val, beta * math.log(Z), abs_tol=1e-12)
        results[beta] = (Z, pi_star, exp_r, kl_direct, math.sqrt(kl_direct), J_val)

    Z1, p1, er1, kl1, d1, J1 = results[1.0]
    Z2, p2, er2, kl2, d2, J2 = results[2.0]

    assert math.isclose(round(Z1, 4), 16.4264, abs_tol=1e-12)
    assert math.isclose(round(er1, 4), 3.5901, abs_tol=1e-12)
    assert math.isclose(round(kl1, 4), 0.7912, abs_tol=1e-12)
    assert math.isclose(round(d1, 4), 0.8895, abs_tol=1e-12)
    assert math.isclose(round(J1, 4), 2.7989, abs_tol=1e-12)

    assert math.isclose(round(Z2, 4), 3.1890, abs_tol=1e-12)
    assert math.isclose(round(er2, 4), 2.8725, abs_tol=1e-12)
    assert math.isclose(round(kl2, 4), 0.2765, abs_tol=1e-12)
    assert math.isclose(round(d2, 4), 0.5259, abs_tol=1e-12)
    assert math.isclose(round(J2, 4), 2.3194, abs_tol=1e-12)

    # Limiar de Goodhart d* = 0.75 (KL* = 0.5625)
    assert d2 < 0.75 < d1

    kl1_rounded = round(kl1, 4)

    # Traps para kl1 = 0.7912:
    # 1) Informou d1 = sqrt(KL) = 0.8895
    assert math.isclose(round(d1, 4), 0.8895, abs_tol=1e-12)
    # 2) Informou KL para beta = 2.0 (0.2765)
    assert math.isclose(round(kl2, 4), 0.2765, abs_tol=1e-12)
    # 3) Calculou KL direta D_KL(pi_ref || pi*) em vez da reversa -> 1.0489
    kl_forward = float((pi_ref * np.log(pi_ref / p1)).sum())
    assert math.isclose(round(kl_forward, 4), 1.0489, abs_tol=1e-12)
    # 4) Usou log2 (bits) em vez de ln (nats) -> 1.1415
    assert math.isclose(round(kl1 / math.log(2.0), 4), 1.1415, abs_tol=1e-12)

    return kl1_rounded


def verify_ex_05() -> None:
    """Ex 5 (D2, claim_eval, cap12+cap13+cap14+cap15): LoRA r->2r, invariância c(x) e SimPO gamma=0."""
    # (I) Dobrar posto r -> 2r preservando Delta W dobra Psi_LoRA
    d_in, d_out, r, alpha = 64, 64, 4, 8.0
    torch.manual_seed(5)
    W0 = torch.randn(d_in, d_out, dtype=torch.float64)
    A = torch.randn(d_in, r, dtype=torch.float64)
    B = torch.randn(r, d_out, dtype=torch.float64)
    delta_w = (alpha / r) * (A @ B)
    # Embutir em posto 2r com colunas/linhas nulas e compensar escala 2x (alpha/(2r) * 2*A2@B2 = delta_w)
    A2 = torch.cat([2.0 * A, torch.zeros(d_in, r, dtype=torch.float64)], dim=1)
    B2 = torch.cat([B, torch.zeros(r, d_out, dtype=torch.float64)], dim=0)
    assert torch.allclose(W0 + (alpha / (2 * r)) * (A2 @ B2), W0 + delta_w, atol=1e-12)
    assert A2.numel() + B2.numel() == 2 * (A.numel() + B.numel())

    # (II) Invariância sob c(x) em Bradley-Terry, pi* e GRPO
    r_vec = np.array([1.2, 0.4, 2.1, -0.3], dtype=np.float64)
    c_x = 7.5
    r_shift = r_vec + c_x
    # (a) Bradley-Terry
    assert math.isclose(sigmoid(r_vec[2] - r_vec[0]), sigmoid(r_shift[2] - r_shift[0]), abs_tol=1e-15)
    # (b) pi*
    pi_ref = np.array([0.1, 0.3, 0.4, 0.2], dtype=np.float64)
    beta = 0.5
    p_orig = (pi_ref * np.exp(r_vec / beta))
    p_orig /= p_orig.sum()
    p_shift = (pi_ref * np.exp(r_shift / beta))
    p_shift /= p_shift.sum()
    assert np.allclose(p_orig, p_shift, atol=1e-15)
    # (c) GRPO
    adv_orig = (r_vec - r_vec.mean()) / r_vec.std(ddof=0)
    adv_shift = (r_shift - r_shift.mean()) / r_shift.std(ddof=0)
    assert np.allclose(adv_orig, adv_shift, atol=1e-15)

    # (III) Contraexemplo SimPO (gamma = 0) != pi*: 2 respostas de mesmo comprimento, r = [0, 0], pi_ref = [0.9, 0.1]
    # Preferência BT verdadeira: P(y1 > y2) = sigma(0) = 0.5.
    # pi* = pi_ref = [0.9, 0.1]. Mas no SimPO com gamma=0, gradiente zera sse pi_theta(y1) == pi_theta(y2) = 0.5!
    p_star = np.array([0.9, 0.1])
    beta_s = 1.0
    # Gradiente esperado SimPO (gamma = 0) em p_star: 0.5 * sigma(log(0.1/0.9)) - 0.5 * sigma(log(0.9/0.1)) != 0
    grad_simpo_at_pstar = 0.5 * sigmoid(beta_s * math.log(0.1 / 0.9)) - 0.5 * sigmoid(beta_s * math.log(0.9 / 0.1))
    assert abs(grad_simpo_at_pstar) > 0.3  # ~ -0.40 != 0!
    grad_simpo_at_unif = 0.5 * sigmoid(0.0) - 0.5 * sigmoid(0.0)
    assert math.isclose(grad_simpo_at_unif, 0.0, abs_tol=1e-15)


def verify_ex_06() -> float:
    """Ex 6 (D3, construct, cap13+cap14): calibração fechada de beta* para inverter pi_ref."""
    pi_ref = np.array([0.80, 0.20], dtype=np.float64)
    r = np.array([0.0, 2.0], dtype=np.float64)

    # (a) & (b) pi*(y2) = sigma(2/beta - ln 4) = 0.80 = sigma(ln 4) => beta* = 1 / ln(4)
    beta_star = 1.0 / math.log(4.0)
    assert math.isclose(sigmoid(2.0 / beta_star - math.log(4.0)), 0.80, abs_tol=1e-15)

    unnorm = pi_ref * np.exp(r / beta_star)
    Z = float(unnorm.sum())
    pi_star = unnorm / Z
    assert np.allclose(pi_star, np.array([0.20, 0.80]), atol=1e-15)
    assert math.isclose(Z, 4.0, abs_tol=1e-14)  # 0.8 + 0.2 * 16 = 4.0 exato!

    # (c) KL, recompensa implícita e estacionariedade DPO
    kl_val = float((pi_star * np.log(pi_star / pi_ref)).sum())
    assert math.isclose(kl_val, 0.6 * math.log(4.0), abs_tol=1e-15)
    assert math.isclose(round(kl_val, 4), 0.8318, abs_tol=1e-12)

    r_hat_diff = beta_star * (math.log(pi_star[1] / pi_ref[1]) - math.log(pi_star[0] / pi_ref[0]))
    assert math.isclose(r_hat_diff, 2.0, abs_tol=1e-14)

    p_bt = sigmoid(2.0)
    expected_dpo_balance = p_bt * sigmoid(-r_hat_diff) - (1.0 - p_bt) * sigmoid(r_hat_diff)
    assert math.isclose(expected_dpo_balance, 0.0, abs_tol=1e-15)

    beta_rounded = round(beta_star, 4)
    assert math.isclose(beta_rounded, 0.7213, abs_tol=1e-12)

    # Traps para beta* = 0.7213:
    # 1) Esqueceu o prior ln(4) da referência (2/beta = ln 4 -> 1.4427)
    assert math.isclose(round(2.0 / math.log(4.0), 4), 1.4427, abs_tol=1e-12)
    # 2) Usou log10(4) em vez de ln(4) -> 1.6610
    assert math.isclose(round(1.0 / math.log10(4.0), 4), 1.6610, abs_tol=1e-12)
    # 3) Usou log2(4) = 2 -> 0.5000
    assert math.isclose(round(1.0 / math.log2(4.0), 4), 0.5000, abs_tol=1e-12)
    # 4) Inverteu 1/ln(4) -> ln(4) = 1.3863
    assert math.isclose(round(math.log(4.0), 4), 1.3863, abs_tol=1e-12)

    return beta_rounded


def verify_ex_07() -> float:
    """Ex 7 (D3, variation_chain, cap13+cap15): viés de comprimento no GRPO vs. normalização global por token."""
    rewards = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    lengths = np.array([100, 100, 100, 500], dtype=np.float64)
    G = 4
    eps = 0.2

    adv = (rewards - rewards.mean()) / rewards.std(ddof=0)
    assert np.allclose(adv, np.array([1.0, 1.0, -1.0, -1.0]), atol=1e-15)

    # (a) Peso absoluto por token em seq-norm
    w_tok_seq = 1.0 / (G * lengths)
    assert np.allclose(w_tok_seq, np.array([0.0025, 0.0025, 0.0025, 0.0005]), atol=1e-15)
    assert math.isclose(w_tok_seq[2] / w_tok_seq[3], 5.0, abs_tol=1e-12)

    # (b) Peso total da resposta o4 em seq-norm vs. tok-norm
    total_len = float(lengths.sum())  # 800
    assert total_len == 800.0
    w_o4_seq = lengths[3] * (adv[3] / (G * lengths[3]))  # -0.25
    w_o4_tok = lengths[3] * (adv[3] / total_len)         # -0.625
    assert math.isclose(w_o4_seq, -0.25, abs_tol=1e-12)
    assert math.isclose(w_o4_tok, -0.625, abs_tol=1e-12)

    # (c) Segunda época PPO: rhos = [1.30, 1.10, 0.70, 1.25]
    rhos = np.array([1.30, 1.10, 0.70, 1.25], dtype=np.float64)
    clipped = np.clip(rhos, 1.0 - eps, 1.0 + eps)
    surr = np.minimum(rhos * adv, clipped * adv)
    assert np.allclose(surr, np.array([1.20, 1.10, -0.80, -1.25]), atol=1e-15)

    j_seq = float(surr.mean())
    j_tok = float((lengths * surr).sum() / total_len)
    assert math.isclose(j_seq, 0.0625, abs_tol=1e-12)
    assert math.isclose(j_tok, -0.59375, abs_tol=1e-12)

    # (d) Troca: rho_3 = 1.25, rho_4 = 0.75 -> o3 ativa (-1.25), o4 recortada (-0.80)
    rhos_d = np.array([1.30, 1.10, 1.25, 0.75], dtype=np.float64)
    surr_d = np.minimum(rhos_d * adv, np.clip(rhos_d, 0.8, 1.2) * adv)
    assert np.allclose(surr_d, np.array([1.20, 1.10, -1.25, -0.80]), atol=1e-15)
    j_tok_d = float((lengths * surr_d).sum() / total_len)  # (120+110-125-400)/800 = -295/800 = -0.36875
    assert math.isclose(j_tok_d, -0.36875, abs_tol=1e-12)

    # Traps para j_tok = -0.59375:
    # 1) Recortou o4 para -1.20 (ignorou assimetria do min com A<0) -> -0.5625
    trap_clip_o4 = float((lengths * np.array([1.20, 1.10, -0.80, -1.20])).sum() / total_len)
    assert math.isclose(trap_clip_o4, -0.5625, abs_tol=1e-12)
    # 2) Informou J_seq = +0.0625
    assert math.isclose(j_seq, 0.0625, abs_tol=1e-12)
    # 3) Não recortou nenhum termo (usou rho * A puro) -> -0.56875
    trap_noclip = float((lengths * (rhos * adv)).sum() / total_len)
    assert math.isclose(trap_noclip, -0.56875, abs_tol=1e-12)
    # 4) Recortou o1 mas não recortou o3 (usou -0.70 em o3) -> -0.58125
    trap_o3 = float((lengths * np.array([1.20, 1.10, -0.70, -1.25])).sum() / total_len)
    assert math.isclose(trap_o3, -0.58125, abs_tol=1e-12)

    return j_tok


def verify_ex_08() -> None:
    """Ex 8 (D3, critique, cap12+cap13+cap14): 4 defeitos silenciosos em SFT + LoRA + DPO no Lumen-7B."""
    # Defeito 2: carregar segunda cópia BF16 no Lumen-7B ocupa 22.13 GiB só de pesos base
    two_bases_bf16 = (4 * LUMEN_7B_PSI) / GIB
    one_base_bf16 = (2 * LUMEN_7B_PSI) / GIB
    assert math.isclose(round(one_base_bf16, 2), 11.06, abs_tol=1e-12)
    assert math.isclose(round(two_bases_bf16, 2), 22.13, abs_tol=1e-12)

    # Defeito 2 (init A, B ~ N): Delta W != 0 em t = 0
    torch.manual_seed(8)
    A = torch.randn(16, 4) * 0.05
    B = torch.randn(4, 16) * 0.05
    assert float((A @ B).abs().max().item()) > 0.0

    # Defeito 3: remover pi_ref altera o peso w_theta mesmo com grad(log pi_ref) = 0
    beta = 0.2
    pi_w, pi_l = -10.0, -12.0
    ref_w, ref_l = -14.0, -11.0
    # Com pi_ref: r_hat_w = 0.8, r_hat_l = -0.2, delta = +1.0, w = sigma(-1.0) ~ 0.2689
    w_true = sigmoid(-(beta * ((pi_w - ref_w) - (pi_l - ref_l))))
    # Sem pi_ref: delta_sem = 0.2 * (-10 - (-12)) = +0.4, w = sigma(-0.4) ~ 0.4013
    w_noref = sigmoid(-(beta * (pi_w - pi_l)))
    assert math.isclose(round(w_true, 4), 0.2689, abs_tol=1e-12)
    assert math.isclose(round(w_noref, 4), 0.4013, abs_tol=1e-12)
    assert abs(w_true - w_noref) > 0.13

    # Defeito 4: perda DPO em margem +4.2 é ~ 0.0149 nats mesmo com queda de log pi(y_w) de -24 para -41
    loss_dpo_42 = -math.log(sigmoid(4.2))
    assert math.isclose(round(loss_dpo_42, 4), 0.0149, abs_tol=1e-12)


def verify_ex_09() -> float:
    """Ex 9 (D3, synthesis, cap13+cap15): CoT, ORM vs. PRM, modelo menor vs. maior e erro BT do ORM."""
    steps_k = 5
    m_per_step = 64
    M = steps_k * m_per_step  # 320
    q7 = 0.65
    q70 = 0.90

    # (a) Profundidade serial e taxa de acerto em passe único
    d_ser_7 = LUMEN_7B_L * (M + 1)      # 32 * 321 = 10_272
    d_ser_70 = LUMEN_70B_L * (M + 1)    # 80 * 321 = 25_680
    p7 = q7 ** steps_k                  # 0.1160290625
    p70 = q70 ** steps_k                # 0.59049
    assert d_ser_7 == 10_272 and d_ser_70 == 25_680
    assert math.isclose(round(p7 * 100, 2), 11.60, abs_tol=1e-12)
    assert math.isclose(round(p70 * 100, 2), 59.05, abs_tol=1e-12)

    # (b) Menor N_ORM e menor B_PRM para atingir >= p70
    n_exact = math.log(1.0 - p70) / math.log(1.0 - p7)  # 7.2390...
    assert math.isclose(round(n_exact, 4), 7.2390, abs_tol=1e-12)
    N_orm = math.ceil(n_exact)
    assert N_orm == 8
    assert 1.0 - (1.0 - p7) ** 7 < p70 <= 1.0 - (1.0 - p7) ** 8
    assert math.isclose(round((1.0 - (1.0 - p7) ** 7) * 100, 2), 57.82, abs_tol=1e-12)
    assert math.isclose(round((1.0 - (1.0 - p7) ** 8) * 100, 2), 62.72, abs_tol=1e-12)

    p_prm_b2 = (1.0 - (1.0 - q7) ** 2) ** steps_k   # 0.8775^5 = 0.520278
    p_prm_b3 = (1.0 - (1.0 - q7) ** 3) ** steps_k   # 0.957125^5 = 0.803236
    assert p_prm_b2 < p70 <= p_prm_b3
    B_prm = 3
    assert math.isclose(round(p_prm_b2 * 100, 2), 52.03, abs_tol=1e-12)
    assert math.isclose(round(p_prm_b3 * 100, 2), 80.32, abs_tol=1e-12)

    # (c) Custos em unidades de tokens do Lumen-7B (10x por token no 70B)
    cost_70b = 10 * M          # 3200
    cost_orm = N_orm * M       # 2560
    cost_prm = B_prm * M       # 960
    assert cost_70b == 3200 and cost_orm == 2560 and cost_prm == 960
    ratio_70b_prm = cost_70b / cost_prm  # 10 / 3 = 3.3333...
    ratio_rounded = round(ratio_70b_prm, 2)
    assert math.isclose(ratio_rounded, 3.33, abs_tol=1e-12)

    # (d) ORM Bradley-Terry imperfeito com margem Delta r = 1.2
    p_orm_pick = sigmoid(1.2)
    assert math.isclose(round(p_orm_pick, 4), 0.7685, abs_tol=1e-12)

    # Traps para 3.33:
    # 1) Aceitou B = 2 sem conferir que 52.03% < 59.05% -> 5.00
    assert math.isclose(cost_70b / (2 * M), 5.00, abs_tol=1e-12)
    # 2) Informou razão contra ORM (N = 8) em vez de PRM -> 1.25
    assert math.isclose(cost_70b / cost_orm, 1.25, abs_tol=1e-12)
    # 3) Inverteu a razão (custo PRM / custo 70B) -> 0.30
    assert math.isclose(cost_prm / cost_70b, 0.30, abs_tol=1e-12)
    # 4) Omitiu o fator 10x de FLOPs do 70B (calculou 1/3) -> 0.33
    assert math.isclose(round(1.0 / B_prm, 2), 0.33, abs_tol=1e-12)

    return ratio_rounded


def verify_ex_10() -> None:
    """Ex 10 (D4, claim_eval, cap12+cap13+cap14+cap15): QLoRA merge, GAE telescópico, DPO ângulo e k3 off-policy."""
    # (I) Re-quantizar W_merged em níveis discretos NF4 introduz erro != 0
    nf4_grid = np.array([
        -1.0, -0.6961928, -0.52507305, -0.39491749, -0.28444138, -0.18477343,
        -0.09105004, 0.0, 0.0795803, 0.1609302, 0.2461123, 0.33791524,
        0.44070983, 0.562617, 0.72295684, 1.0,
    ], dtype=np.float64)
    w0_q = 0.0795803
    delta_w = 0.035  # adaptador BF16
    w_exact = w0_q + delta_w  # 0.1145803
    w_requant = nf4_grid[int(np.argmin(np.abs(nf4_grid - w_exact)))]  # 0.0795803
    assert abs(w_requant - w_exact) > 0.03

    # (II) GAE com gamma=1, lambda=1: soma telescópica independente de V(s_{t+1..T})
    rng = np.random.default_rng(10)
    R = rng.normal(size=6)
    V1 = rng.normal(size=6)
    V2 = V1.copy()
    V2[1:] += rng.normal(scale=5.0, size=5)  # perturba todos os V futuros, mantém V(s_1)

    def gae_t1(rewards: np.ndarray, values: np.ndarray) -> float:
        T = len(rewards)
        a = 0.0
        for t in range(T - 1, -1, -1):
            next_v = 0.0 if t == T - 1 else values[t + 1]
            delta = rewards[t] + next_v - values[t]
            a = delta + a
        return a

    a1_v1 = gae_t1(R, V1)
    a1_v2 = gae_t1(R, V2)
    assert math.isclose(a1_v1, a1_v2, abs_tol=1e-14)
    assert math.isclose(a1_v1, float(R.sum() - V1[0]), abs_tol=1e-14)

    # (III) Ângulo agudo mas log pi(y_w) ainda sobe: g_w = [2, 0], g_l = [1, 0]
    g_w = np.array([2.0, 0.0])
    g_l = np.array([1.0, 0.0])
    assert float(g_w @ g_l) == 2.0 > 0.0
    assert float(g_w @ (g_w - g_l)) == 2.0 > 0.0

    # (IV) k3 sob pi_old != pi_theta é enviesado
    pi_theta = np.array([0.8, 0.2])
    pi_ref = np.array([0.5, 0.5])
    pi_old = np.array([0.4, 0.6])
    u = pi_ref / pi_theta  # [0.625, 2.5]
    k3_vals = u - np.log(u) - 1.0
    kl_true = float((pi_theta * np.log(pi_theta / pi_ref)).sum())
    e_on = float((pi_theta * k3_vals).sum())
    e_off = float((pi_old * k3_vals).sum())
    assert math.isclose(e_on, kl_true, abs_tol=1e-14)
    assert math.isclose(round(kl_true, 6), 0.192745, abs_tol=1e-12)
    assert math.isclose(round(e_off, 6), 0.388227, abs_tol=1e-12)
    assert abs(e_off - kl_true) > 0.19


def verify_ex_11() -> float:
    """Ex 11 (D4, construct, cap13+cap14+cap15): variância exata de k1 vs. k3 e estacionariedade."""
    pi_theta = np.array([0.6, 0.4], dtype=np.float64)
    pi_ref = np.array([0.5, 0.5], dtype=np.float64)
    u = pi_ref / pi_theta  # [5/6, 5/4]

    # (a) KL exata
    kl_exact = float((pi_theta * np.log(pi_theta / pi_ref)).sum())
    assert math.isclose(round(kl_exact, 6), 0.020136, abs_tol=1e-12)

    # (b) Esperança e variância exata de k1 e k3
    k1_vals = -np.log(u)
    k3_vals = u - np.log(u) - 1.0
    e_k1 = float((pi_theta * k1_vals).sum())
    e_k3 = float((pi_theta * k3_vals).sum())
    assert math.isclose(e_k1, kl_exact, abs_tol=1e-15)
    assert math.isclose(e_k3, kl_exact, abs_tol=1e-15)

    var_k1 = float((pi_theta * (k1_vals - e_k1) ** 2).sum())
    var_k3 = float((pi_theta * (k3_vals - e_k3) ** 2).sum())
    # Fórmula fechada Bernoulli p(1-p)(x1 - x2)^2
    assert math.isclose(var_k1, 0.24 * (k1_vals[0] - k1_vals[1]) ** 2, abs_tol=1e-15)
    assert math.isclose(var_k3, 0.24 * (k3_vals[0] - k3_vals[1]) ** 2, abs_tol=1e-15)

    ratio_var = var_k1 / var_k3
    ratio_rounded = round(ratio_var, 2)
    assert math.isclose(round(var_k1, 6), 0.039456, abs_tol=1e-12)
    assert math.isclose(round(var_k3, 8), 0.00003011, abs_tol=1e-12)
    assert math.isclose(ratio_rounded, 1310.24, abs_tol=1e-12)

    # (c) Verificação numérica da lei de escala:
    # (1) Regime genérico (referência assimétrica pi_ref = (0.7, 0.3)): Var(k1)/Var(k3) = Theta(delta^-2) -> ~100x ao reduzir eps 10x
    def _var_ratio(pr: np.ndarray, eps_d: float) -> float:
        pt = np.array([pr[0] + eps_d, pr[1] - eps_d], dtype=np.float64)
        uu = pr / pt
        p0p1 = float(pt[0] * pt[1])
        v1 = p0p1 * ((-math.log(uu[0])) - (-math.log(uu[1]))) ** 2
        v3 = p0p1 * (k3(uu[0]) - k3(uu[1])) ** 2
        return v1 / v3

    pi_ref_asym = np.array([0.7, 0.3], dtype=np.float64)
    jump_asym = _var_ratio(pi_ref_asym, 0.001) / _var_ratio(pi_ref_asym, 0.01)
    assert 90.0 < jump_asym < 120.0, f"Esperava ~100x no regime genérico, obteve {jump_asym}"
    assert math.isclose(round(jump_asym, 1), 109.3, abs_tol=1e-12)

    # (2) Regime simétrico exato pi_ref = (0.5, 0.5): termo quadratico cancela -> Var(k3) = Theta(eps^6), ganho Theta(eps^-4) (~10.725x)
    jump_sym = _var_ratio(pi_ref, 0.01) / _var_ratio(pi_ref, 0.1)
    assert 9_000.0 < jump_sym < 12_000.0, f"Esperava ~10725x no caso simétrico, obteve {jump_sym}"
    assert math.isclose(round(jump_sym), 10_725, abs_tol=1)

    # (d) Em grupo homogêneo GRPO com beta > 0, gradiente on-policy de beta * E_{pi_theta}[k3] = beta * (pi_theta - pi_ref)
    logits = torch.tensor([math.log(0.6), math.log(0.4)], dtype=torch.float64, requires_grad=True)
    log_ref = torch.tensor([math.log(0.5), math.log(0.5)], dtype=torch.float64)
    log_p = F.log_softmax(logits, dim=0)
    log_u = log_ref - log_p
    loss_kl_only = 0.04 * (F.softmax(logits.detach(), dim=0) * (torch.exp(log_u) - log_u - 1.0)).sum()
    loss_kl_only.backward()
    # Gradiente exato = beta * (pi_theta - pi_ref) = [0.004, -0.004]
    assert torch.allclose(logits.grad, torch.tensor([0.004, -0.004], dtype=torch.float64), atol=1e-12)

    # Traps para 1310.24:
    # 1) Calculou razão dos desvios-padrão (sqrt) em vez das variâncias -> 36.20
    assert math.isclose(round(math.sqrt(ratio_var), 2), 36.20, abs_tol=1e-12)
    # 2) Usou 2º momento E[k^2] em vez de variância Var(k) = E[k^2] - E[k]^2 -> 91.52
    m2_k1 = float((pi_theta * k1_vals ** 2).sum())
    m2_k3 = float((pi_theta * k3_vals ** 2).sum())
    assert math.isclose(round(m2_k1 / m2_k3, 2), 91.52, abs_tol=1e-12)
    # 3) Usou k2 = 0.5*(ln u)^2 em vez de k3 -> Var(k1)/Var(k2) = 2400.33
    k2_vals = 0.5 * (np.log(u) ** 2)
    var_k2 = 0.24 * (k2_vals[0] - k2_vals[1]) ** 2
    assert math.isclose(round(var_k1 / var_k2, 2), 2400.33, abs_tol=1e-12)

    return ratio_rounded


def verify_ex_12() -> None:
    """Ex 12 (D4, critique, cap12+cap13+cap14+cap15): 4 bugs silenciosos em treinador unificado."""
    # Bug 1: GAE na direção crescente (for t in range(T)) vs. reversa (range(T-1, -1, -1))
    R = torch.tensor([[0.0, 0.0, 1.0]])
    V = torch.tensor([[0.0, 0.0, 0.0]])
    lam = 0.9
    # Correto (reverso): A = [0.81, 0.9, 1.0]
    adv_ok = torch.zeros_like(R)
    gae = torch.zeros(1)
    next_v = torch.zeros(1)
    for t in range(2, -1, -1):
        delta = R[:, t] + next_v - V[:, t]
        gae = delta + lam * gae
        adv_ok[:, t] = gae
        next_v = V[:, t]
    # Bugado (crescente): A = [0.0, 0.0, 1.0] -> zero crédito nos tokens anteriores!
    adv_bug = torch.zeros_like(R)
    gae_b = torch.zeros(1)
    for t in range(3):
        next_v_b = V[:, t + 1] if t < 2 else torch.zeros(1)
        delta_b = R[:, t] + next_v_b - V[:, t]
        gae_b = delta_b + lam * gae_b
        adv_bug[:, t] = gae_b
    assert torch.allclose(adv_ok, torch.tensor([[0.81, 0.9, 1.0]]), atol=1e-6)
    assert torch.allclose(adv_bug, torch.tensor([[0.0, 0.0, 1.0]]), atol=1e-6)

    # Bug 2: PPO com torch.maximum em vez de torch.minimum
    rho, A_pos, A_neg, eps = 1.5, 1.0, -1.0, 0.2
    clip_rho = 1.2
    assert min(rho * A_pos, clip_rho * A_pos) == 1.2 and max(rho * A_pos, clip_rho * A_pos) == 1.5
    assert min(rho * A_neg, clip_rho * A_neg) == -1.5 and max(rho * A_neg, clip_rho * A_neg) == -1.2

    # Bug 3: sequence_logprobs sem deslocamento causal (logits[:, :-1] vs. labels[:, 1:])
    torch.manual_seed(12)
    logits = torch.randn(1, 5, 8)
    labels = torch.tensor([[1, 2, 3, 4, 5]])
    mask = torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.float32)
    lp_ok = (F.log_softmax(logits[:, :-1, :], dim=-1).gather(-1, labels[:, 1:].unsqueeze(-1)).squeeze(-1) * mask[:, 1:]).sum()
    lp_bug = (F.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1) * mask).sum()
    assert not torch.allclose(lp_ok, lp_bug)

    # Bug 4: kl_k3 com sinal invertido log_u = logp_theta - logp_ref => E[chi^2] - D_KL != D_KL, mas sempre >= 0!
    pi_t = np.array([0.8, 0.2])
    pi_r = np.array([0.2, 0.8])
    kl_true = float((pi_t * np.log(pi_t / pi_r)).sum())
    log_u_bug = np.log(pi_t) - np.log(pi_r)  # sinal invertido!
    k3_bug = np.exp(log_u_bug) - log_u_bug - 1.0
    assert float(k3_bug.min()) >= 0.0  # passa silenciosamente no assert >= 0!
    e_bug = float((pi_t * k3_bug).sum())
    chi2 = float((pi_t * (pi_t / pi_r - 1.0)).sum())
    assert math.isclose(e_bug, chi2 - kl_true, abs_tol=1e-12)
    assert math.isclose(round(kl_true, 4), 0.8318, abs_tol=1e-12)
    assert math.isclose(round(e_bug, 4), 1.4182, abs_tol=1e-12)


def verify_ex_13() -> None:
    """Ex 13 (D5, claim_eval, cap12+cap13+cap14+cap15): 4 teses de fronteira da Parte IV."""
    # (I) Posto 1 em W_U (d x |V|) só gera variação unidimensional nos logits para uma entrada x fixa
    d, V = 4, 3
    torch.manual_seed(13)
    x = torch.randn(2, d, dtype=torch.float64)
    A = torch.randn(d, 1, dtype=torch.float64)
    B = torch.randn(1, V, dtype=torch.float64)
    delta_logits = ((x @ A) @ B).numpy()
    assert np.linalg.matrix_rank(delta_logits) <= 1
    # Mas recompensas alvo [0, 1, 0] no prompt 1 e [0, 0, 1] no prompt 2 exigem matriz de posto 2!
    target_r = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.linalg.matrix_rank(target_r) == 2

    # (II) DPO diverge sob preferência determinística; IPO estaciona em u* = 1 / (2*beta)
    beta = 0.25
    u_star_ipo = 1.0 / (2.0 * beta)  # 2.0
    assert math.isclose(u_star_ipo, 2.0, abs_tol=1e-15)
    # Derivada do DPO em u = 100 ainda é estritamente negativa
    grad_dpo_100 = -beta * sigmoid(-beta * 100.0)
    assert grad_dpo_100 < 0.0
    # Derivada do IPO zera em u = 2.0 e inverte sinal acima de 2.0
    assert math.isclose(2.0 * (u_star_ipo - 1.0 / (2.0 * beta)), 0.0, abs_tol=1e-15)
    assert 2.0 * (2.5 - 1.0 / (2.0 * beta)) > 0.0

    # (III) Grupo homogêneo zera vantagem e gradiente de política no GRPO com beta = 0
    for r_hom in (np.zeros(8), np.ones(8)):
        adv_hom = (r_hom - r_hom.mean()) / (r_hom.std(ddof=0) + 1e-8)
        assert np.allclose(adv_hom, 0.0, atol=1e-15)

    # (IV) Profundidade serial: 2L é O(1) vs. L(n + 1) = Theta(L * n)
    L = 32
    assert 2 * L == 64 and L * (256 + 1) == 8_224


def verify_ex_14() -> float:
    """Ex 14 (D5, synthesis, cap12+cap13+cap14+cap15): projeto ponta a ponta de pós-treinamento do Lumen-7B."""
    # (a) SFT + QLoRA (r = 32)
    T, t_prompt, t_resp = 1_024, 768, 256
    nll_prompt, nll_resp = 3.6, 1.2
    loss_sft = nll_resp
    loss_unmasked = (t_prompt * nll_prompt + t_resp * nll_resp) / T
    loss_bug_divT = (t_resp * nll_resp) / T
    assert math.isclose(loss_sft, 1.2, abs_tol=1e-12)
    assert math.isclose(loss_unmasked, 3.0, abs_tol=1e-12)
    assert math.isclose(loss_bug_divT, 0.3, abs_tol=1e-12)

    psi_lora_32 = lora_params_7lin(LUMEN_7B_L, LUMEN_7B_D, LUMEN_7B_DKV, LUMEN_7B_DFF, 32)
    assert psi_lora_32 == 73_662_464
    base_qlora_7b = ((B_DQ_BITS / 8.0) * LUMEN_7B_PSI_LIN + 2.0 * LUMEN_7B_PSI_EMB_NORM) / GIB
    lora_32_gib = (16 * psi_lora_32) / GIB
    m_qlora_32 = base_qlora_7b + lora_32_gib
    assert math.isclose(round(base_qlora_7b, 2), 3.22, abs_tol=1e-12)
    assert math.isclose(round(lora_32_gib, 2), 1.10, abs_tol=1e-12)
    assert math.isclose(round(m_qlora_32, 2), 4.32, abs_tol=1e-12)

    # (b) PPO exato vs. DPO/GRPO vs. SimPO no teto de 120 GiB
    m_ppo_exact = (18 * LUMEN_7B_PSI + 18 * LUMEN_7B_PSI_RM) / GIB
    m_dpo_grpo = (18 * LUMEN_7B_PSI) / GIB
    m_simpo = (16 * LUMEN_7B_PSI) / GIB
    excess_ppo = m_ppo_exact - 120.0
    assert math.isclose(round(m_ppo_exact, 2), 196.88, abs_tol=1e-12)
    assert math.isclose(round(excess_ppo, 2), 76.88, abs_tol=1e-12)
    assert math.isclose(round(m_dpo_grpo, 2), 99.57, abs_tol=1e-12)
    assert math.isclose(round(m_simpo, 2), 88.50, abs_tol=1e-12)
    assert m_dpo_grpo <= 120.0 and m_simpo <= 120.0 and m_ppo_exact > 120.0

    # (c) GRPO (G=8, 2 acertos, beta=0.04, eps=0.2)
    r_grp = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    a_plus = float((1.0 - r_grp.mean()) / r_grp.std(ddof=0))    # sqrt(3)
    a_minus = float((0.0 - r_grp.mean()) / r_grp.std(ddof=0))   # -1/sqrt(3)
    assert math.isclose(a_plus, math.sqrt(3.0), abs_tol=1e-12)
    assert math.isclose(a_minus, -1.0 / math.sqrt(3.0), abs_tol=1e-12)

    rho = 0.44 / 0.40  # 1.10 (dentro de [0.8, 1.2])
    u = 0.22 / 0.44    # 0.50
    k3_half = k3(u)    # ln(2) - 0.5 ~ 0.193147
    contrib = rho * a_plus - 0.04 * k3_half
    assert math.isclose(rho, 1.10, abs_tol=1e-12)
    assert math.isclose(u, 0.50, abs_tol=1e-12)
    assert math.isclose(round(k3_half, 6), 0.193147, abs_tol=1e-12)
    assert math.isclose(round(contrib, 4), 1.8975, abs_tol=1e-12)

    # (d) CoT D_serial e pass@4 (n=16, c=4)
    M = 511
    d_serial = LUMEN_7B_L * (M + 1)  # 32 * 512 = 16_384
    assert d_serial == 16_384

    n, c, k = 16, 4, 4
    pass_at_4 = 1.0 - math.comb(n - c, k) / math.comb(n, k)  # 1 - 495/1820 = 265/364
    # Verificação independente por produto sequencial sem reposição
    p_fail_seq = (12 / 16) * (11 / 15) * (10 / 14) * (9 / 13)
    assert math.isclose(pass_at_4, 1.0 - p_fail_seq, abs_tol=1e-15)
    assert math.comb(12, 4) == 495 and math.comb(16, 4) == 1_820
    pass_at_4_rounded = round(pass_at_4, 4)
    assert math.isclose(pass_at_4_rounded, 0.7280, abs_tol=1e-12)

    # Traps para pass@4 = 0.7280:
    # 1) Estimador com reposição 1 - (1 - 4/16)^4 = 0.6836
    assert math.isclose(round(1.0 - (0.75 ** 4), 4), 0.6836, abs_tol=1e-12)
    # 2) Esqueceu de subtrair de 1 (probabilidade de falha = 495/1820 = 0.2720)
    assert math.isclose(round(495 / 1820, 4), 0.2720, abs_tol=1e-12)
    # 3) Aproximação linear k * (c/n) = 1.0000
    assert math.isclose(k * (c / n), 1.0, abs_tol=1e-12)
    # 4) Informou pass@1 = c/n = 0.2500
    assert math.isclose(c / n, 0.25, abs_tol=1e-12)

    return pass_at_4_rounded


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-04.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01_dist = verify_ex_01()
    ex02_obj = verify_ex_02()
    ex03_ppo_qlora = verify_ex_03()
    ex04_kl1 = verify_ex_04()
    verify_ex_05()
    ex06_beta = verify_ex_06()
    ex07_jtok = verify_ex_07()
    verify_ex_08()
    ex09_ratio = verify_ex_09()
    verify_ex_10()
    ex11_var_ratio = verify_ex_11()
    verify_ex_12()
    verify_ex_13()
    ex14_pass4 = verify_ex_14()

    validate_env_numeric_checks(
        {
            "pratica-parte-04-ex-01": ex01_dist,
            "pratica-parte-04-ex-02": ex02_obj,
            "pratica-parte-04-ex-03": ex03_ppo_qlora,
            "pratica-parte-04-ex-04": ex04_kl1,
            "pratica-parte-04-ex-06": ex06_beta,
            "pratica-parte-04-ex-07": ex07_jtok,
            "pratica-parte-04-ex-09": ex09_ratio,
            "pratica-parte-04-ex-11": ex11_var_ratio,
            "pratica-parte-04-ex-14": ex14_pass4,
        }
    )
    print("pratica_parte_04_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
