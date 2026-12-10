from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
import torch.nn.functional as F


# ============================================================================
# 1. Parametros congelados do Prisma-8B e modelo de custo multimodal
# ============================================================================

def prisma_8b_train_coeffs() -> dict[str, float]:
    """Coeficientes de custo de treino (forward + backward = 3x forward) no Prisma-8B.

    ViT (estilo SigLIP-SO400M): L_v=27, d_v=1152, d_ff_v=4304, P=14.
    Quadro padrao de 448x504 -> N_v = 32*36 = 1152 patches -> PatchMerger 2x2 -> N_v' = 288 tokens.
    LLM 8B (GQA + SwiGLU): L=32, d=4096, h=32, n_kv=8 (d_kv=1024), d_ff=14336.
    """
    # ViT forward por quadro (N_v = 1152 patches): lineares + atencao bidirecional
    nv = 1152
    lv, dv, dff_v = 27, 1152, 4304
    vit_lin_fwd = nv * lv * (8 * dv * dv + 4 * dv * dff_v)
    vit_attn_fwd = 4 * lv * (nv ** 2) * dv
    # Conector PatchMerger 2x2: Linear(4*dv, d) + Linear(d, d) para N_v' = 288 tokens
    nv_out, d = 288, 4096
    conn_fwd = nv_out * 2 * (4 * dv * d + d * d)
    # Treino completo (3x forward) em TFLOPs por quadro/imagem
    alpha_tflops = 3.0 * (vit_lin_fwd + vit_attn_fwd + conn_fwd) / 1e12

    # LLM forward linear por token (identico a cap07_verify.py)
    l_llm, h, n_kv, d_ff = 32, 32, 8, 14336
    dk = d // h
    d_kv = n_kv * dk
    llm_lin_fwd_per_tok = l_llm * 2 * (2 * d * d + 2 * d * d_kv + 3 * d * d_ff)
    beta_tflops = 3.0 * llm_lin_fwd_per_tok / 1e12

    # LLM atencao causal quadratica: forward = 2 * L * d * T^2, treino (3x) = 6 * L * d * T^2
    gamma_tflops = 6.0 * l_llm * d / 1e12

    return {
        "vit_lin_fwd_gflops": vit_lin_fwd / 1e9,
        "vit_attn_fwd_gflops": vit_attn_fwd / 1e9,
        "conn_fwd_gflops": conn_fwd / 1e9,
        "alpha": alpha_tflops,      # ~3.399 TFLOPs / quadro (usamos 3.40 TFLOPs na tabela resumida)
        "beta": beta_tflops,        # ~0.041876 TFLOPs / token
        "gamma": gamma_tflops,      # 7.86432e-7 TFLOPs / token^2
    }


def sample_cost(k_frames: int, t_tokens: int, alpha: float, beta: float, gamma: float) -> float:
    """Custo C_i = alpha * K_i + beta * T_i + gamma * T_i^2 (Equacao 11.1)."""
    return alpha * k_frames + beta * t_tokens + gamma * (t_tokens ** 2)


def step_efficiency(loads: list[float]) -> float:
    """Eficiencia de passo sincrono eta_step = media(C_r) / max(C_r) (Equacao 11.2)."""
    max_load = max(loads)
    if max_load <= 0.0:
        return 1.0
    return (sum(loads) / len(loads)) / max_load


def comm_bytes_ulysses_layer(
    seq_len: int, p_sp: int, d: int = 4096, d_kv: int = 1024, b_bytes: int = 2
) -> float:
    """Volume enviado por GPU em 1 camada no forward do DeepSpeed-Ulysses (Equacao 11.4)."""
    return ((p_sp - 1) / float(p_sp)) * (seq_len / float(p_sp)) * 2.0 * (d + d_kv) * b_bytes


def comm_bytes_ring_layer(
    seq_len: int, p_sp: int, d_kv: int = 1024, b_bytes: int = 2
) -> float:
    """Volume enviado por GPU em 1 camada no forward do Ring Attention (Equacao 11.5)."""
    return (p_sp - 1) * (seq_len / float(p_sp)) * 2.0 * d_kv * b_bytes


# ============================================================================
# 2. Funcoes espelho do codewalk (LPT multimodal + Ring Attention online softmax)
# ============================================================================

def lpt_pack_multimodal(
    samples: list[tuple[int, int]],
    num_ranks: int,
    alpha: float = 3.40,
    beta: float = 0.04188,
    gamma: float = 7.864e-7,
) -> tuple[list[list[int]], list[float], float]:
    """Empacotamento guloso LPT de amostras (K_i, T_i) em num_ranks GPUs."""
    costs = [alpha * k + beta * t + gamma * (t ** 2) for k, t in samples]
    order = sorted(range(len(samples)), key=lambda i: costs[i], reverse=True)
    bins: list[list[int]] = [[] for _ in range(num_ranks)]
    loads = [0.0] * num_ranks
    for idx in order:
        r = min(range(num_ranks), key=lambda j: loads[j])
        bins[r].append(idx)
        loads[r] += costs[idx]
    eta = (sum(loads) / num_ranks) / max(loads)
    return bins, loads, eta


def ring_attention_sim(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_ranks: int,
    causal: bool = True,
) -> torch.Tensor:
    """Simula Ring Attention em num_ranks blocos com online softmax exata."""
    b, h, t, dk = q.shape
    blk = t // num_ranks
    scale = 1.0 / math.sqrt(dk)
    q_chunks = q.chunk(num_ranks, dim=2)
    k_chunks = list(k.chunk(num_ranks, dim=2))
    v_chunks = list(v.chunk(num_ranks, dim=2))

    # Estado local de cada rank: acumulador o_r, soma exponencial l_r e maximo m_r
    o_acc = [torch.zeros_like(q_chunks[r]) for r in range(num_ranks)]
    l_acc = [torch.zeros(b, h, blk, 1, dtype=q.dtype) for _ in range(num_ranks)]
    m_acc = [torch.full((b, h, blk, 1), float("-inf"), dtype=q.dtype) for _ in range(num_ranks)]
    diag_mask = torch.triu(torch.full((blk, blk), float("-inf"), dtype=q.dtype), diagonal=1)

    for step in range(num_ranks):
        for r in range(num_ranks):
            src = (r - step) % num_ranks  # bloco KV recebido na rodada step
            if causal and src > r:
                continue  # bloco estritamente futuro: ignorado na mascara causal
            scores = torch.matmul(q_chunks[r], k_chunks[src].transpose(-2, -1)) * scale
            if causal and src == r:
                scores = scores + diag_mask
            m_blk = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_acc[r], m_blk)
            p_blk = torch.exp(scores - m_new)
            alpha_corr = torch.exp(m_acc[r] - m_new)
            l_acc[r] = l_acc[r] * alpha_corr + p_blk.sum(dim=-1, keepdim=True)
            o_acc[r] = o_acc[r] * alpha_corr + torch.matmul(p_blk, v_chunks[src])
            m_acc[r] = m_new

    return torch.cat([o_acc[r] / l_acc[r] for r in range(num_ranks)], dim=2)


# ============================================================================
# 3. Verificacoes das formulas, proposicao, checkpoints, worked_example e codewalk
# ============================================================================

def verify_theory_and_checkpoints() -> None:
    """Valida coeficientes do Prisma-8B, Equacoes (11.1)-(11.5), Proposicao 11.1 e checkpoints."""
    c = prisma_8b_train_coeffs()
    assert math.isclose(c["alpha"], 3.399, abs_tol=0.01)
    assert math.isclose(c["beta"], 0.041876, abs_tol=1e-5)
    assert math.isclose(c["gamma"], 7.86432e-7, abs_tol=1e-10)

    # Gancho: 16 quadros * 288 tokens = 4608 tokens visuais
    assert 16 * 288 == 4608

    # Equacao (11.2) extremo: 1 GPU concentra carga, 63 com carga ~0 -> eta -> 1/64 = 1.5625%
    assert math.isclose(1.0 / 64.0 * 100.0, 1.5625, abs_tol=1e-6)

    # Proposicao 11.1: garantia de Graham para LPT: 4/3 - 1/(3G)
    for g in [4, 8, 16, 64]:
        graham = 4.0 / 3.0 - 1.0 / (3.0 * g)
        assert graham < 4.0 / 3.0
        assert 1.0 / graham > 0.75

    # Equacao (11.3): volume de desacoplamento ViT -> LLM por imagem (N_v'=288, d=4096, BF16)
    bytes_per_img = 288 * 4096 * 2
    mib_per_img = bytes_per_img / (1024.0 ** 2)
    assert bytes_per_img == 2_359_296
    assert math.isclose(mib_per_img, 2.25, abs_tol=1e-9)
    assert math.isclose(4 * mib_per_img, 9.0, abs_tol=1e-9)

    # Checkpoint 1: 16 GPUs, 2 GPUs com 8 imagens cada (K_tot=16), 14 GPUs com 0 imagens
    loads_before = [8.0, 8.0] + [0.0] * 14
    loads_after = [1.0] * 16
    assert math.isclose(step_efficiency(loads_before), 0.125, abs_tol=1e-9)
    assert math.isclose(step_efficiency(loads_after), 1.0, abs_tol=1e-9)

    # Razao exata Ring / Ulysses = P_sp * d_kv / (d + d_kv)
    for p_sp in [2, 4, 8]:
        v_u = comm_bytes_ulysses_layer(16384, p_sp)
        v_r = comm_bytes_ring_layer(16384, p_sp)
        expected_ratio = (p_sp * 1024.0) / (4096.0 + 1024.0)
        assert math.isclose(v_r / v_u, expected_ratio, rel_tol=1e-12)

    # Checkpoint 2: Prisma-8B tem n_kv=8; para P_sp=16, Ulysses exige replicar K,V 2x
    assert 16 // 8 == 2
    # Custo de replicacao 2x de K,V no Ulysses: largura K,V dobra de 2*d_kv para 4*d_kv -> 2*(d + 2*d_kv)
    v_u_16_rep = ((16 - 1) / 16.0) * (16384 / 16.0) * 2.0 * (4096 + 2 * 1024) * 2
    v_u_16_naive = comm_bytes_ulysses_layer(16384, 16)
    assert math.isclose(v_u_16_rep / v_u_16_naive, 6144.0 / 5120.0, rel_tol=1e-12)
    assert math.isclose(v_u_16_rep / (1024.0 ** 2), 22.5, abs_tol=1e-9)


def verify_worked_example() -> None:
    """Valida cap11-we-equilibrio-comm: eficiencia em 4 GPUs e Ulysses vs Ring em T=16384."""
    alpha, beta, gamma = 3.40, 0.04188, 7.864e-7

    # Parte A: 4 GPUs heterogeneas (texto puro, 1 img, 4 imgs, video 12 quadros)
    micro_4 = [(0, 256), (1, 512), (4, 1536), (12, 4096)]
    c_4 = [sample_cost(k, t, alpha, beta, gamma) for k, t in micro_4]
    assert math.isclose(c_4[0], 10.7728, abs_tol=0.01)
    assert math.isclose(c_4[1], 25.0487, abs_tol=0.01)
    assert math.isclose(c_4[2], 79.7830, abs_tol=0.01)
    assert math.isclose(c_4[3], 225.5341, abs_tol=0.01)

    total_4 = sum(c_4)
    mean_4 = total_4 / 4.0
    eta_naive = step_efficiency(c_4)
    assert math.isclose(total_4, 341.1386, abs_tol=0.02)
    assert math.isclose(mean_4, 85.2847, abs_tol=0.02)
    assert math.isclose(eta_naive * 100.0, 37.8145, abs_tol=0.02)

    # Desacoplamento ViT sobre os K_tot = 17 quadros -> [5, 4, 4, 4]
    k_tot = sum(k for k, _ in micro_4)
    assert k_tot == 17
    eta_vit_before = (17.0 / 4.0) / 12.0
    eta_vit_after = (17.0 / 4.0) / 5.0
    assert math.isclose(eta_vit_before * 100.0, 35.4167, abs_tol=0.01)
    assert math.isclose(eta_vit_after * 100.0, 85.0, abs_tol=1e-6)
    # Mas sem balancear o LLM (GPU 3 continua com T=4096):
    # GPU 3 passa de 225.5341 para 5*3.40 + (225.5341 - 12*3.40) = 201.7341 TFLOPs
    c_gpu3_vit_only = 5 * alpha + (c_4[3] - 12 * alpha)
    assert math.isclose(c_gpu3_vit_only, 201.7341, abs_tol=0.02)
    eta_vit_only = mean_4 / c_gpu3_vit_only
    assert math.isclose(eta_vit_only * 100.0, 42.2758, abs_tol=0.02)

    # Buffer global de 10 amostras (2 videos 12q, 4 docs 4img, 2 imgs 1img, 2 textos)
    # Balanceamento LPT acoplado vs. desacoplamento do ViT + LPT no LLM
    buf_10 = (
        [(12, 4096)] * 2
        + [(4, 1536)] * 4
        + [(1, 512)] * 2
        + [(0, 256)] * 2
    )
    _, loads_lpt_10, eta_lpt_10 = lpt_pack_multimodal(
        buf_10, num_ranks=4, alpha=alpha, beta=beta, gamma=gamma
    )
    assert math.isclose(loads_lpt_10[0], 225.5341, abs_tol=0.01)
    assert math.isclose(loads_lpt_10[2], 195.3876, abs_tol=0.01)
    assert math.isclose(eta_lpt_10 * 100.0, 93.3166, abs_tol=0.02)

    # Desacoplamento ViT + LPT no LLM sobre buf_10
    k_tot_10 = sum(k for k, _ in buf_10)
    assert k_tot_10 == 42
    vit_per_gpu_10 = [11 * alpha, 11 * alpha, 10 * alpha, 10 * alpha]
    eta_vit_10 = step_efficiency(vit_per_gpu_10)
    assert math.isclose(eta_vit_10 * 100.0, 95.4545, abs_tol=0.01)
    _, llm_loads_10, eta_llm_10 = lpt_pack_multimodal(
        [(0, t) for _, t in buf_10], num_ranks=4, alpha=0.0, beta=beta, gamma=gamma
    )
    assert math.isclose(llm_loads_10[0], 184.7341, abs_tol=0.01)
    assert math.isclose(llm_loads_10[2], 164.7876, abs_tol=0.01)
    assert math.isclose(eta_llm_10 * 100.0, 94.6013, abs_tol=0.02)
    t_eff_10 = (sum(vit_per_gpu_10) + sum(llm_loads_10)) / (
        4.0 * (max(vit_per_gpu_10) + max(llm_loads_10))
    )
    assert math.isclose(t_eff_10 * 100.0, 94.7450, abs_tol=0.02)
    assert math.isclose(t_eff_10 / eta_naive, 2.5055, abs_tol=0.02)

    # Parte B: Ulysses vs Ring para T = 16384 no Prisma-8B (d=4096, d_kv=1024, b=2)
    mib = 1024.0 ** 2
    u_4 = comm_bytes_ulysses_layer(16384, 4) / mib
    r_4 = comm_bytes_ring_layer(16384, 4) / mib
    u_8 = comm_bytes_ulysses_layer(16384, 8) / mib
    r_8 = comm_bytes_ring_layer(16384, 8) / mib
    assert math.isclose(u_4, 60.0, abs_tol=1e-9)
    assert math.isclose(r_4, 48.0, abs_tol=1e-9)
    assert math.isclose(u_8, 35.0, abs_tol=1e-9)
    assert math.isclose(r_8, 56.0, abs_tol=1e-9)
    # 32 camadas em GiB
    assert math.isclose(32 * u_4 / 1024.0, 1.875, abs_tol=1e-9)
    assert math.isclose(32 * r_4 / 1024.0, 1.500, abs_tol=1e-9)
    assert math.isclose(32 * u_8 / 1024.0, 1.09375, abs_tol=1e-9)
    assert math.isclose(32 * r_8 / 1024.0, 1.750, abs_tol=1e-9)


def verify_codewalk_lpt_and_ring() -> None:
    """Executa e audita LPT multimodal + Ring Attention com online softmax contra SDPA padrao."""
    # 1) Balanceamento guloso LPT no buffer de 10 amostras
    samples = [(12, 4096)] * 2 + [(4, 1536)] * 4 + [(1, 512)] * 2 + [(0, 256)] * 2
    # Sem balanceamento (distribuicao sequencial por bloco):
    # GPU0 recebe os 2 videos + 1 doc -> super sobrecarregada!
    naive_bins = [samples[0:3], samples[3:6], samples[6:8], samples[8:10]]
    naive_loads = [sum(sample_cost(k, t, 3.40, 0.04188, 7.864e-7) for k, t in b) for b in naive_bins]
    eta_seq = step_efficiency(naive_loads)
    _, lpt_loads, eta_lpt = lpt_pack_multimodal(samples, num_ranks=4)
    assert eta_seq < 0.45
    assert eta_lpt > 0.93
    assert math.isclose(eta_lpt, 0.9332, abs_tol=1e-3)

    # 2) Equivalencia numerica exata de Ring Attention (causal e bidirecional) vs SDPA padrao
    torch.manual_seed(11)
    q = torch.randn(2, 4, 32, 16)
    k = torch.randn(2, 4, 32, 16)
    v = torch.randn(2, 4, 32, 16)

    out_ring_causal = ring_attention_sim(q, k, v, num_ranks=4, causal=True)
    out_ref_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    max_err_causal = float((out_ring_causal - out_ref_causal).abs().max().item())
    assert torch.allclose(out_ring_causal, out_ref_causal, atol=1e-5)
    assert max_err_causal < 1e-6

    out_ring_full = ring_attention_sim(q, k, v, num_ranks=4, causal=False)
    out_ref_full = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    max_err_full = float((out_ring_full - out_ref_full).abs().max().item())
    assert torch.allclose(out_ring_full, out_ref_full, atol=1e-5)
    assert max_err_full < 1e-6


# ============================================================================
# 4. Verificacao dos 5 exercicios Paper-First e oraculos numericos
# ============================================================================

def verify_ex_01() -> float:
    """cap11-ex-01: 8 GPUs (7 texto puro K=0, T=512; 1 clipe K=8, T=2560) no Prisma-8B."""
    alpha, beta, gamma = 3.40, 0.04188, 7.864e-7
    c_txt = sample_cost(0, 512, alpha, beta, gamma)
    c_vid = sample_cost(8, 2560, alpha, beta, gamma)
    assert math.isclose(c_txt, 21.6487, abs_tol=0.01)
    assert math.isclose(c_vid, 139.5666, abs_tol=0.01)

    loads = [c_txt] * 7 + [c_vid]
    eta_pct = step_efficiency(loads) * 100.0
    idle_pct = 100.0 - eta_pct
    assert math.isclose(eta_pct, 26.0725, abs_tol=0.01)
    assert math.isclose(idle_pct, 73.9275, abs_tol=0.01)

    # Traps estritamente disjuntos
    # Trap 0: esqueceu o custo do ViT (alpha * K = 0)
    c_vid_no_vit = sample_cost(0, 2560, alpha, beta, gamma)
    trap_no_vit = step_efficiency([c_txt] * 7 + [c_vid_no_vit]) * 100.0
    assert math.isclose(trap_no_vit, 29.3579, abs_tol=0.01)

    # Trap 1: esqueceu o termo quadratico gamma * T^2
    c_txt_lin = sample_cost(0, 512, alpha, beta, 0.0)
    c_vid_lin = sample_cost(8, 2560, alpha, beta, 0.0)
    trap_no_quad = step_efficiency([c_txt_lin] * 7 + [c_vid_lin]) * 100.0
    assert math.isclose(trap_no_quad, 26.4623, abs_tol=0.01)  # muito perto de 26.07? 0.39 > 0.10, mas vamos preferir trap ainda mais nitido!

    # Trap 1 alternativo (muito mais nitido e real): usou razao min/max em vez de media/max
    trap_min_max = (c_txt / c_vid) * 100.0
    assert math.isclose(trap_min_max, 15.5114, abs_tol=0.01)

    # Trap 2: informou a fracao ociosa (1 - eta_step) em vez da eficiencia
    trap_idle = idle_pct
    assert math.isclose(trap_idle, 73.9275, abs_tol=0.01)

    # Trap 3: esqueceu de dividir por G=8 (ou usou 1/8 = 12.50% supondo custo nulo nas 7 GPUs)
    trap_zero_others = (1.0 / 8.0) * 100.0
    assert math.isclose(trap_zero_others, 12.50, abs_tol=0.01)

    return eta_pct


def verify_ex_02() -> float:
    """cap11-ex-02: Ulysses vs Ring para T=32768, P_sp=8 no Prisma-8B + limiar critico P_sp*."""
    mib = 1024.0 ** 2
    v_u = comm_bytes_ulysses_layer(32768, 8, d=4096, d_kv=1024, b_bytes=2) / mib
    v_r = comm_bytes_ring_layer(32768, 8, d_kv=1024, b_bytes=2) / mib
    assert math.isclose(v_u, 70.0, abs_tol=1e-9)
    assert math.isclose(v_r, 112.0, abs_tol=1e-9)

    # Limiar de cruzamento V_Ring = V_Ulysses <=> P_sp* = (d + d_kv) / d_kv = 5
    p_star = (4096 + 1024) / 1024.0
    assert math.isclose(p_star, 5.0, abs_tol=1e-12)
    assert math.isclose(
        comm_bytes_ulysses_layer(32768, 5), comm_bytes_ring_layer(32768, 5), rel_tol=1e-12
    )

    # Traps estritamente disjuntos (expected = 70.0 MiB)
    # Trap 0: esqueceu fator (P_sp - 1)/P_sp = 7/8 -> 80.0 MiB
    trap_no_factor = (32768 / 8.0) * 2.0 * (4096 + 1024) * 2 / mib
    assert math.isclose(trap_no_factor, 80.0, abs_tol=1e-9)
    # Trap 1: contou apenas o 1o All-to-All (Q,K,V = d + 2*d_kv = 6144), esquecendo retorno O -> 42.0 MiB
    trap_one_a2a = (7.0 / 8.0) * (32768 / 8.0) * (4096 + 2 * 1024) * 2 / mib
    assert math.isclose(trap_one_a2a, 42.0, abs_tol=1e-9)
    # Trap 2: usou MHA (d_kv = d = 4096) em vez de GQA -> 112.0 MiB (tambem coincide com Ring!)
    trap_mha = comm_bytes_ulysses_layer(32768, 8, d=4096, d_kv=4096, b_bytes=2) / mib
    assert math.isclose(trap_mha, 112.0, abs_tol=1e-9)
    # Trap 3: esqueceu K,V e enviou apenas Q e O -> 56.0 MiB
    trap_qo_only = (7.0 / 8.0) * (32768 / 8.0) * (2 * 4096) * 2 / mib
    assert math.isclose(trap_qo_only, 56.0, abs_tol=1e-9)

    return v_u


def verify_ex_03() -> None:
    """cap11-ex-03 (claim_eval): desequilibrio causal no Ring contiguo + efeito da mascara hibrida."""
    p_sp = 8
    blk = 16
    t_tot = p_sp * blk
    # Particao contigua sob mascara causal: rank r avalia r blocos cheios + 1 triangulo
    # Pares ativos no rank r: r * blk^2 + blk*(blk+1)/2
    pairs_contig = [r * blk * blk + blk * (blk + 1) // 2 for r in range(p_sp)]
    # Razao assintotica (blk grande): (2*p_sp - 1) : 1 = 15 : 1
    ratio_asymp = (2 * p_sp - 1) / 1.0
    assert ratio_asymp == 15.0
    # Para blk grande (ex.: blk=1024), razao real -> 14.986 ~ 15
    blk_big = 1024
    p_first = blk_big * (blk_big + 1) // 2
    p_last = (p_sp - 1) * blk_big * blk_big + blk_big * (blk_big + 1) // 2
    assert math.isclose(p_last / float(p_first), 14.9863, abs_tol=1e-3)
    # Eficiencia causal contigua em P_sp=8:
    eta_contig = step_efficiency([float(x) for x in pairs_contig])
    assert math.isclose(eta_contig, 8.0588 / 15.0588, abs_tol=0.01)

    # Mascara hibrida sobre prefixo visual V = [0, 2*blk) (ranks 0 e 1):
    # Adiciona pares futuros dentro de [0, 2*blk), aumentando a carga dos ranks 0 e 1
    m_causal = torch.triu(torch.full((t_tot, t_tot), float("-inf")), diagonal=1)
    m_hib = m_causal.clone()
    nv = 2 * blk
    m_hib[:nv, :nv] = 0.0
    rank0_causal = int((m_causal[:blk, :] == 0.0).sum().item())
    rank0_hib = int((m_hib[:blk, :] == 0.0).sum().item())
    assert rank0_hib > rank0_causal
    assert rank0_hib - rank0_causal == blk * (nv - 1) - blk * (blk - 1) // 2


def verify_ex_04() -> None:
    """cap11-ex-04 (critique): diagnostico de TP=8 no ViT + Ulysses P=16 > n_kv=8 + NaViT sem desacoplamento."""
    # 1) TP=8 no ViT (d_v=1152, h_v=16): d_v/8 = 144, apenas 2 cabecas por GPU, 27 camadas x 2 All-Reduce = 54 coletivas
    assert 1152 // 8 == 144
    assert 16 // 8 == 2
    assert 27 * 2 == 54

    # 2) Ulysses P_sp=16 com n_kv=8 no Prisma-8B: fator de replicacao KV = 2x
    assert 16 > 8 and 16 // 8 == 2
    # 3) Hibrido corrigido: Ulysses P_u=8 (intra-no NVLink) x Ring P_r=2 (inter-no IB) -> P_sp = 16
    assert 8 * 2 == 16
    # Volume inter-no no Ring P_r=2 para T=16384 (cada GPU troca 1 bloco de T/16 com par no outro no):
    # Por camada: (2-1) * (T/16) * 2 * d_kv * 2? Nao: com 2 nos em Ring sobre fatia de 8192 por no
    # (cada GPU do no 0 pareia com GPU homologa do no 1 com 1/8 das cabecas ou fatia T/16):
    # No USP hibrido (P_u=8 intra-no, P_r=2 inter-no): cada GPU detem h/8=4 cabecas Q e n_kv/8=1 cabeca KV (d_kv_local=128)
    # e fatia T/2=8192 durante a fase de atencao em anel inter-no!
    # Logo cada GPU envia no link IB apenas 1 bloco KV de (T/2) * 2 * (d_kv/8) * 2 bytes = 8192 * 2 * 128 * 2 = 4.0 MiB/camada!
    ib_bytes_per_gpu_layer = (16384 // 2) * 2 * (1024 // 8) * 2
    assert math.isclose(ib_bytes_per_gpu_layer / (1024.0 ** 2), 4.0, abs_tol=1e-9)


def verify_ex_05() -> None:
    """cap11-ex-05 (construct): Zig-Zag Ring Attention balanceando 100% dos pares causais."""
    for p_sp, t_tot in [(4, 16), (4, 32), (8, 64)]:
        n_sub = 2 * p_sp
        s = t_tot // n_sub  # tokens por sub-bloco
        m_causal = torch.triu(torch.full((t_tot, t_tot), float("-inf")), diagonal=1)

        # Atribuicao zig-zag: rank r recebe sub-blocos r e (2*p_sp - 1 - r)
        rank_pairs = []
        for r in range(p_sp):
            b1 = r
            b2 = n_sub - 1 - r
            rows_1 = m_causal[b1 * s : (b1 + 1) * s, :]
            rows_2 = m_causal[b2 * s : (b2 + 1) * s, :]
            cnt = int((rows_1 == 0.0).sum().item() + (rows_2 == 0.0).sum().item())
            rank_pairs.append(cnt)

        # Prova: todos os ranks avaliam exatamente o mesmo numero de pares causais!
        # Formula fechada: s^2 * (2*p_sp) + s -> espere:
        # Sub-bloco b (0-based) tem linhas b*s .. b*s + s - 1; numero de colunas ativas na linha i eh i+1.
        # Soma em b1 e b2 com b1 + b2 = 2*p_sp - 1:
        #   sum_{k=0}^{s-1} [(b1*s + k + 1) + (b2*s + k + 1)]
        # = sum_{k=0}^{s-1} [(2*p_sp - 1)*s + 2k + 2]
        # = s^2 * (2*p_sp - 1) + s * (s + 1) = 2 * p_sp * s^2 + s = T * s + s?
        # Conferir: T = 2*p_sp*s => 2*p_sp*s^2 + s = T*s + s = s*(T + 1)!
        # E somando sobre p_sp ranks: p_sp * s * (T + 1) = (T/2) * (T + 1) = T*(T+1)/2! PERFEITO!!
        expected_per_rank = s * (t_tot + 1)
        assert all(c == expected_per_rank for c in rank_pairs)
        assert sum(rank_pairs) == t_tot * (t_tot + 1) // 2

    # Caso concreto pedido no item (c): P_sp = 4, T = 16 => s = 2, cada rank avalia 2*(16+1) = 34 pares, soma = 136
    assert 2 * (16 + 1) == 34
    assert 4 * 34 == 16 * 17 // 2 == 136


# ============================================================================
# 5. Validacao estrita de ESTANTE_NUMERIC_CHECKS_JSON (disjuncao de intervalos)
# ============================================================================

def _intervals_disjoint(a_val: float, a_tol: float, b_val: float, b_tol: float) -> bool:
    """Verifica disjuncao estrita entre [a - tol_a, a + tol_a] e [b - tol_b, b + tol_b]."""
    return abs(a_val - b_val) > (a_tol + b_tol)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Confere expected e disjuncao estrita de traps em ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed: Any = json.loads(raw)
    if isinstance(parsed, dict):
        items = [{"blockId": k, **v} for k, v in parsed.items() if isinstance(v, dict)]
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("Formato inesperado em ESTANTE_NUMERIC_CHECKS_JSON")

    for item in items:
        bid = item.get("blockId") or item.get("id")
        if bid not in computed_by_block_id:
            continue
        expected = float(item["expected"])
        tol = float(item.get("tol_abs") or 1e-9)
        assert abs(computed_by_block_id[bid] - expected) <= max(tol, 1e-9), (
            f"Divergencia em {bid}: calculado={computed_by_block_id[bid]} vs expected={expected}"
        )

        traps = item.get("traps") or []
        intervals: list[tuple[str, float, float]] = [("expected", expected, tol)]
        for idx, trap in enumerate(traps):
            t_val = float(trap["value"])
            t_tol = float(trap.get("tol_abs") or 1e-9)
            for prev_name, prev_val, prev_tol in intervals:
                assert _intervals_disjoint(prev_val, prev_tol, t_val, t_tol), (
                    f"Sobreposicao em {bid}: {prev_name}=({prev_val}, +-{prev_tol}) "
                    f"colide com trap[{idx}]=({t_val}, +-{t_tol})"
                )
            intervals.append((f"trap[{idx}]", t_val, t_tol))


def main() -> None:
    verify_theory_and_checkpoints()
    verify_worked_example()
    verify_codewalk_lpt_and_ring()
    ex01_eta = verify_ex_01()
    ex02_ulysses = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    local_checks = [
        {
            "blockId": "cap11-ex-01",
            "expected": 26.07,
            "tol_abs": 0.05,
            "traps": [
                {"value": 29.36, "tol_abs": 0.05},
                {"value": 15.51, "tol_abs": 0.05},
                {"value": 73.93, "tol_abs": 0.05},
                {"value": 12.50, "tol_abs": 0.05},
            ],
        },
        {
            "blockId": "cap11-ex-02",
            "expected": 70.0,
            "tol_abs": 0.05,
            "traps": [
                {"value": 80.0, "tol_abs": 0.05},
                {"value": 42.0, "tol_abs": 0.05},
                {"value": 112.0, "tol_abs": 0.05},
                {"value": 56.0, "tol_abs": 0.05},
            ],
        },
    ]
    computed = {
        "cap11-ex-01": ex01_eta,
        "cap11-ex-02": ex02_ulysses,
    }
    if not os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON"):
        os.environ["ESTANTE_NUMERIC_CHECKS_JSON"] = json.dumps(local_checks)
    validate_env_numeric_checks(computed)
    print("cap11_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
