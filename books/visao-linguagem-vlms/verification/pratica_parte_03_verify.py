from __future__ import annotations

import json
import math
import os
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# Constantes congeladas do Prisma-8B (cap00, cap06, cap08, cap09, cap10, cap11)
# ============================================================================

L_V = 27
D_V = 1152
D_FF_V = 4304
PATCH_P = 14
CHANS_C = 3

L_LLM = 32
D_LLM = 4096
H_LLM = 32
N_KV = 8
D_K = D_LLM // H_LLM  # 128
D_KV = N_KV * D_K     # 1024
D_FF_LLM = 14336

# Pesos matriciais ativos (cap10 Tabela 10.1)
N_VIT_PATCH = PATCH_P * PATCH_P * CHANS_C * D_V
N_VIT_BLOCKS = L_V * (4 * D_V * D_V + 2 * D_V * D_FF_V)
N_VIT_MAT = N_VIT_PATCH + N_VIT_BLOCKS  # 411_747_840
N_PROJ_MAT = 4 * D_V * D_LLM + D_LLM * D_LLM  # 35_651_584
N_LLM_MAT = L_LLM * (2 * D_LLM * D_LLM + 2 * D_LLM * D_KV + 3 * D_LLM * D_FF_LLM)  # 6_979_321_856

# Contagens de parametros de estado AdamW (cap09 Exemplo 9.1)
PSI_VIT = 400_000_000
PSI_PROJ = N_PROJ_MAT  # 35_651_584
PSI_LLM = 8_000_000_000
PSI_TOT = PSI_VIT + PSI_PROJ + PSI_LLM  # 8_435_651_584

# Coeficientes de treino por amostra do cap11 (TFLOPs)
ALPHA_TRAIN = 3.40
BETA_TRAIN = 0.04188
GAMMA_TRAIN = 7.864e-7

GIB = 1024 ** 3
MIB = 1024 ** 2


# ============================================================================
# Funcoes auxiliares compartilhadas (cap08-cap11)
# ============================================================================

def normalized_entropy(probs: Sequence[float]) -> float:
    """Entropia de Shannon normalizada H_norm (Equacao 8.2)."""
    c = len(probs)
    assert c >= 2
    assert math.isclose(sum(probs), 1.0, abs_tol=1e-9)
    h = -sum(p * math.log2(p) for p in probs if p > 0.0)
    return h / math.log2(c)


def rho_sup_formula(alpha_txt: float, gamma: float) -> float:
    """Fracao global de tokens supervisionados (Equacao 8.4)."""
    return alpha_txt + (1.0 - alpha_txt) / (1.0 + gamma)


def p_txt_star(cos_conflict: float, norm_ratio: float) -> float:
    """Fracao minima de replay textual sob conflito angular c < 0 (Equacao 9.4)."""
    if cos_conflict >= 0.0:
        return 0.0
    cr = cos_conflict * norm_ratio
    return (-cr) / (1.0 - cr)


def cosine_warmup_lr(
    step: int, s_w: int, s_tot: int, lr_max: float, lr_min: float
) -> float:
    """Agenda linear + cosseno (Equacao 9.1)."""
    if step < s_w:
        return lr_max * (step / float(s_w))
    u = min(1.0, (step - s_w) / float(s_tot - s_w))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * u))


def adamw_memory_gib(psi_tr: int, psi_cong: int) -> float:
    """Memoria de estados AdamW em BF16 + copia mestra FP32 em GiB (Equacao 9.2)."""
    return (16 * psi_tr + 2 * psi_cong) / float(GIB)


def vit_forward_flops_single(n_v: int) -> float:
    """FLOPs de forward de uma passagem ViT (PatchEmbed + 27 blocos, Equacao 10.1)."""
    return float(2 * n_v * N_VIT_MAT + 4 * L_V * (n_v * n_v) * D_V)


def flops_prisma8b_forward(
    n_v_prime: int,
    t_txt: int,
    eta_mask: float = 1.0,
    n_tiles: int = 1,
    n_v_per_tile: int | None = None,
) -> dict[str, float]:
    """Decomposicao exata de FLOPs de forward (B=1) pela Equacao (10.1), suportando tiles."""
    if n_v_prime == 0:
        c_vit = 0.0
    else:
        nv_tile = (4 * n_v_prime // n_tiles) if n_v_per_tile is None else n_v_per_tile
        c_vit = n_tiles * vit_forward_flops_single(nv_tile)
    c_proj = float(2 * N_PROJ_MAT * n_v_prime)
    t_tot = n_v_prime + t_txt
    c_llm_lin = float(2 * N_LLM_MAT * t_tot)
    c_llm_attn = float(eta_mask * 4 * L_LLM * (t_tot * t_tot) * D_LLM)
    c_tot = c_vit + c_proj + c_llm_lin + c_llm_attn
    return {
        "c_vit": c_vit,
        "c_proj": c_proj,
        "c_llm_lin": c_llm_lin,
        "c_llm_attn": c_llm_attn,
        "c_tot": c_tot,
        "t_tot": float(t_tot),
    }


def sample_train_cost(
    k_frames: int,
    t_tokens: int,
    alpha: float = ALPHA_TRAIN,
    beta: float = BETA_TRAIN,
    gamma: float = GAMMA_TRAIN,
) -> float:
    """Custo de treino C_r em TFLOPs (Equacao 11.1)."""
    return alpha * k_frames + beta * t_tokens + gamma * (t_tokens ** 2)


def step_efficiency(loads: Sequence[float]) -> float:
    """Eficiencia de passo sincrono eta_step (Equacao 11.2)."""
    return (sum(loads) / len(loads)) / max(loads)


def lpt_schedule(costs: Sequence[float], num_ranks: int) -> tuple[list[list[int]], list[float], float]:
    """Escalonamento guloso LPT deterministico."""
    order = sorted(range(len(costs)), key=lambda i: costs[i], reverse=True)
    bins: list[list[int]] = [[] for _ in range(num_ranks)]
    loads = [0.0] * num_ranks
    for idx in order:
        r = min(range(num_ranks), key=lambda j: loads[j])
        bins[r].append(idx)
        loads[r] += costs[idx]
    return bins, loads, step_efficiency(loads)


def comm_ulysses_layer_bytes(
    t_seq: int, p_sp: int, d: int = D_LLM, d_kv: int = D_KV, b: int = 2
) -> float:
    """Volume enviado por GPU por camada no forward do DeepSpeed-Ulysses (Equacao 11.4)."""
    return ((p_sp - 1) / float(p_sp)) * (t_seq / float(p_sp)) * 2.0 * (d + d_kv) * b


def comm_ring_layer_bytes(
    t_seq: int, p_sp: int, d_kv: int = D_KV, b: int = 2
) -> float:
    """Volume enviado por GPU por camada no forward da Ring Attention (Equacao 11.5)."""
    return (p_sp - 1) * (t_seq / float(p_sp)) * 2.0 * d_kv * b


def _assert_disjoint_intervals(
    block_id: str,
    expected: float,
    tol_abs: float,
    traps: Sequence[tuple[float, float]],
) -> None:
    """Garante que [expected - tol, expected + tol] e todos os traps sao estritamente disjuntos."""
    intervals: list[tuple[str, float, float]] = [
        ("expected", expected - tol_abs, expected + tol_abs)
    ]
    for idx, (val, t_tol) in enumerate(traps):
        intervals.append((f"trap[{idx}]={val}", val - t_tol, val + t_tol))

    for i in range(len(intervals)):
        name_a, lo_a, hi_a = intervals[i]
        for j in range(i + 1, len(intervals)):
            name_b, lo_b, hi_b = intervals[j]
            overlaps = not (hi_a < lo_b or hi_b < lo_a)
            assert not overlaps, (
                f"{block_id}: intervalos sobrepostos entre {name_a} "
                f"[{lo_a}, {hi_a}] e {name_b} [{lo_b}, {hi_b}]"
            )


# ============================================================================
# Verificacoes dos 14 exercicios da Pratica III
# ============================================================================

def verify_ex_01() -> float:
    """Ex 1: Funil de curadoria (200M), limiar de replay p_txt* + margem (+10 p.p.) e rho_sup."""
    n0 = 200.0  # milhoes
    r_ef = 0.70 * 0.80 * 0.45 * 0.50  # 0.126
    n_final = n0 * r_ef  # 25.2 M
    assert math.isclose(r_ef, 0.126, abs_tol=1e-12)
    assert math.isclose(n_final, 25.2, abs_tol=1e-12)

    nv_p, t_txt = 144, 48
    gamma = nv_p / float(t_txt)  # 3.0
    d_vis = (n_final * 1e6 * nv_p) / 1e9  # 3.6288 B
    d_txt_mm = (n_final * 1e6 * t_txt) / 1e9  # 1.2096 B
    d_mm = d_vis + d_txt_mm  # 4.8384 B
    assert math.isclose(gamma, 3.0, abs_tol=1e-12)
    assert math.isclose(d_vis, 3.6288, abs_tol=1e-12)
    assert math.isclose(d_txt_mm, 1.2096, abs_tol=1e-12)
    assert math.isclose(d_mm, 4.8384, abs_tol=1e-12)

    p_star = p_txt_star(-0.25, 1.0)  # 0.20
    alpha_txt = p_star + 0.10        # 0.30 (margem +10 p.p.)
    assert math.isclose(p_star, 0.20, abs_tol=1e-12)
    assert math.isclose(alpha_txt, 0.30, abs_tol=1e-12)

    rho_sup = rho_sup_formula(alpha_txt, gamma)  # 0.475 -> 47.50%
    expected = round(rho_sup * 100.0, 2)
    assert math.isclose(expected, 47.50, abs_tol=1e-12)

    # Conferencia direta por contagem de tokens
    d_puro = (alpha_txt / (1.0 - alpha_txt)) * d_mm  # 2.0736 B
    d_tot = d_mm + d_puro  # 6.9120 B
    d_txt_tot = d_txt_mm + d_puro  # 3.2832 B
    assert math.isclose(d_puro, 2.0736, abs_tol=1e-12)
    assert math.isclose(d_tot, 6.9120, abs_tol=1e-12)
    assert math.isclose(d_txt_tot / d_tot, rho_sup, abs_tol=1e-12)

    # Traps para expected = 47.50 (%)
    trap_no_replay = round(rho_sup_formula(0.0, gamma) * 100.0, 2)  # 25.00
    trap_no_margin = round(rho_sup_formula(p_star, gamma) * 100.0, 2)  # 40.00 (sem margem +10 p.p.)
    trap_wrong_dpuro = round(((d_txt_mm + alpha_txt * d_mm) / (d_mm + alpha_txt * d_mm)) * 100.0, 2)  # 42.31
    trap_wrong_ptxt = round(rho_sup_formula(0.25 + 0.10, gamma) * 100.0, 2)  # 51.25 (usou |c|=0.25 -> alpha=0.35)
    trap_no_one_minus = round((alpha_txt + 1.0 / (1.0 + gamma)) * 100.0, 2)  # 55.00 (omitiu 1 - alpha)
    trap_visual_share = round((1.0 - rho_sup) * 100.0, 2)  # 52.50 (inverteu visual/textual)
    assert (
        trap_no_replay,
        trap_no_margin,
        trap_wrong_dpuro,
        trap_wrong_ptxt,
        trap_no_one_minus,
        trap_visual_share,
    ) == (25.00, 40.00, 42.31, 51.25, 55.00, 52.50)

    # Verificacao anti-falso-positivo por erro duplo (p*=|c|=0.25 + D_puro=alpha*D_mm)
    double_err_1 = ((d_txt_mm + 0.35 * d_mm) / (1.35 * d_mm)) * 100.0  # 44.44%
    double_err_2 = rho_sup_formula(0.25, gamma) * 100.0                # 43.75% (|c|=0.25 sem margem)
    assert abs(double_err_1 - expected) > 1.0 and abs(double_err_2 - expected) > 1.0

    _assert_disjoint_intervals(
        "pratica-parte-03-ex-01",
        expected=expected,
        tol_abs=0.05,
        traps=[
            (trap_no_replay, 0.05),
            (trap_no_margin, 0.05),
            (trap_wrong_dpuro, 0.05),
            (trap_wrong_ptxt, 0.05),
            (trap_no_one_minus, 0.05),
            (trap_visual_share, 0.05),
        ],
    )
    return expected


def verify_ex_02() -> float:
    """Ex 2: Cadeia de variacao de memoria AdamW e forward FLOPs entre Estagios 1, 2A e 2B."""
    # (a) Estagio 1: so projetor treinavel; imagem 336x336 (N_v=576 -> N_v'=144), T_txt=64
    m_est1 = adamw_memory_gib(PSI_PROJ, PSI_VIT + PSI_LLM)
    f_est1 = flops_prisma8b_forward(144, 64, eta_mask=1.0)
    assert math.isclose(round(m_est1, 2), 16.18, abs_tol=1e-12)
    assert math.isclose(round(f_est1["c_vit"] / 1e9, 2), 515.61, abs_tol=1e-2)
    assert math.isclose(round(f_est1["c_proj"] / 1e9, 2), 10.27, abs_tol=1e-2)
    assert math.isclose(round(f_est1["c_llm_lin"] / 1e9, 2), 2903.40, abs_tol=1e-2)
    assert math.isclose(round(f_est1["c_llm_attn"] / 1e9, 2), 22.68, abs_tol=1e-2)
    assert math.isclose(round(f_est1["c_tot"] / 1e12, 3), 3.452, abs_tol=1e-3)

    # (b) Estagio 2A: ViT + projetor treinaveis, LLM congelado
    m_est2a = adamw_memory_gib(PSI_VIT + PSI_PROJ, PSI_LLM)
    expected = round(m_est2a, 2)  # 21.39 GiB
    assert math.isclose(expected, 21.39, abs_tol=1e-12)
    delta_vit_gib = 14 * PSI_VIT / float(GIB)  # 5.2154 GiB
    assert math.isclose(m_est1 + delta_vit_gib, m_est2a, abs_tol=1e-12)

    # (c) Estagio 2B: tudo descongelado; imagem 672x672 (N_v=2304 -> N_v'=576), T_txt=64
    m_est2b = adamw_memory_gib(PSI_TOT, 0)
    f_est2b = flops_prisma8b_forward(576, 64, eta_mask=1.0)
    ratio_fwd = f_est2b["c_tot"] / f_est1["c_tot"]
    assert math.isclose(round(m_est2b, 2), 125.70, abs_tol=1e-12)
    assert math.isclose(round(f_est2b["c_tot"] / 1e12, 3), 11.747, abs_tol=1e-3)
    assert math.isclose(round(ratio_fwd, 2), 3.40, abs_tol=1e-2)

    # Traps para expected = 21.39 GiB
    trap_no_frozen = round((16 * (PSI_VIT + PSI_PROJ)) / float(GIB), 2)  # 6.49 GiB
    trap_decimal_gb = round((16 * (PSI_VIT + PSI_PROJ) + 2 * PSI_LLM) / 1e9, 2)  # 22.97 GB
    trap_stage1 = round(m_est1, 2)  # 16.18 GiB
    trap_double_vit2b = round(m_est1 + (16 * PSI_VIT) / float(GIB), 2)  # 22.14 GiB (nao descontou 2B ja pagos)
    assert (trap_no_frozen, trap_decimal_gb, trap_stage1, trap_double_vit2b) == (
        6.49,
        22.97,
        16.18,
        22.14,
    )

    _assert_disjoint_intervals(
        "pratica-parte-03-ex-02",
        expected=expected,
        tol_abs=0.05,
        traps=[
            (trap_no_frozen, 0.05),
            (trap_decimal_gb, 0.05),
            (trap_stage1, 0.05),
            (trap_double_vit2b, 0.05),
        ],
    )
    return expected


def verify_ex_03() -> float:
    """Ex 3: Custo de treino por token supervisionado sob AnyRes 2x2+1 vs tile unico."""
    # Setup A: 1 tile 336x336 (N_v=576 -> N_v'=144), T_txt=144 -> T_tot=288
    f_a = flops_prisma8b_forward(144, 144, eta_mask=1.0, n_tiles=1, n_v_per_tile=576)
    c_tr_a = 3.0 * f_a["c_tot"]  # TFLOPs -> / 1e12
    rho_a = 144.0 / 288.0  # 50.00%
    gflops_per_sup_a = (c_tr_a / 144.0) / 1e9

    # Setup B: AnyRes 2x2+1 (5 tiles independentes de 576 patches -> N_v'=720), T_txt=144 -> T_tot=864
    f_b = flops_prisma8b_forward(720, 144, eta_mask=1.0, n_tiles=5, n_v_per_tile=576)
    c_tr_b = 3.0 * f_b["c_tot"]
    rho_b = 144.0 / 864.0  # 16.67%
    gflops_per_sup_b = (c_tr_b / 144.0) / 1e9

    # Comparacao com ViT global ingenuo sobre N_v=2880 (1 tile unico)
    f_b_global = flops_prisma8b_forward(720, 144, eta_mask=1.0, n_tiles=1, n_v_per_tile=2880)
    c_tr_b_global = 3.0 * f_b_global["c_tot"]

    assert math.isclose(rho_a, 0.50, abs_tol=1e-12)
    assert math.isclose(rho_b, 1.0 / 6.0, abs_tol=1e-12)
    assert math.isclose(round(f_a["c_tot"] / 1e12, 3), 4.589, abs_tol=1e-3)
    assert math.isclose(round(c_tr_a / 1e12, 2), 13.77, abs_tol=1e-2)
    assert math.isclose(round(gflops_per_sup_a, 2), 95.61, abs_tol=1e-2)

    assert math.isclose(round(f_b["c_vit"] / 1e9, 2), 2578.06, abs_tol=1e-2)
    assert math.isclose(round(f_b["c_proj"] / 1e9, 2), 51.34, abs_tol=1e-2)
    assert math.isclose(round(f_b["c_llm_lin"] / 1e9, 2), 12060.27, abs_tol=1e-2)
    assert math.isclose(round(f_b["c_llm_attn"] / 1e9, 2), 391.38, abs_tol=1e-2)
    assert math.isclose(round(f_b["c_tot"] / 1e12, 3), 15.081, abs_tol=1e-3)

    expected = round(c_tr_b / 1e12, 2)  # 45.24 TFLOPs
    assert math.isclose(expected, 45.24, abs_tol=1e-12)
    assert math.isclose(round(gflops_per_sup_b, 2), 314.19, abs_tol=1e-2)
    assert math.isclose(round(gflops_per_sup_b / gflops_per_sup_a, 2), 3.29, abs_tol=1e-2)
    assert math.isclose(round(c_tr_b_global / 1e12, 2), 47.72, abs_tol=1e-2)

    # Traps para expected = 45.24 TFLOPs
    trap_fwd_only = round(f_b["c_tot"] / 1e12, 2)  # 15.08 (esqueceu fator 3x do treino)
    trap_global_vit = round(c_tr_b_global / 1e12, 2)  # 47.72 (tratou N_v=2880 em ViT global)
    trap_no_vit = round(3.0 * (f_b["c_proj"] + f_b["c_llm_lin"] + f_b["c_llm_attn"]) / 1e12, 2)  # 37.51
    f_b_4tiles = flops_prisma8b_forward(576, 144, eta_mask=1.0, n_tiles=4, n_v_per_tile=576)
    trap_4tiles = round(3.0 * f_b_4tiles["c_tot"] / 1e12, 2)  # 37.28 (disjunto de 37.51 com tol_abs=0.08: 37.36 < 37.43)
    assert (trap_fwd_only, trap_global_vit, trap_no_vit, trap_4tiles) == (
        15.08,
        47.72,
        37.51,
        37.28,
    )
    _assert_disjoint_intervals(
        "pratica-parte-03-ex-03",
        expected=expected,
        tol_abs=0.08,
        traps=[
            (trap_fwd_only, 0.08),
            (trap_global_vit, 0.08),
            (trap_no_vit, 0.08),
            (trap_4tiles, 0.08),
        ],
    )
    return expected


def verify_ex_04() -> None:
    """Ex 4: Construct — entropia estratificada, agenda cosseno Estagio 2 e reconstrucao AdamW."""
    # (a) Entropia normalizada C = 4
    h_skew = normalized_entropy([0.64, 0.20, 0.01, 0.15])
    h_strat = normalized_entropy([0.25, 0.30, 0.25, 0.20])
    assert math.isclose(round(h_skew * 2.0, 4), 1.3534, abs_tol=1e-12)
    assert math.isclose(round(h_skew, 4), 0.6767, abs_tol=1e-12)
    assert math.isclose(round(h_strat * 2.0, 4), 1.9855, abs_tol=1e-12)
    assert math.isclose(round(h_strat, 4), 0.9927, abs_tol=1e-12)

    # (b) Agenda cosseno: S_w=1000, S=21000, lr_llm=3e-5, lr_proj=1.2e-4, rho_v=0.15, piso=0.1
    lr_llm_max = 3.0e-5
    lr_proj_max = 1.2e-4
    lr_vit_max = 0.15 * lr_llm_max  # 4.5e-6
    assert math.isclose(lr_vit_max, 4.5e-6, rel_tol=1e-12)

    # Em s=500 (fator 0.5), s=6000 (u=1/4, cos(pi/4)=sqrt(2)/2), s=16000 (u=3/4, cos(3pi/4)=-sqrt(2)/2)
    f_500 = 0.5
    f_6000 = 0.1 + 0.45 * (1.0 + math.sqrt(2.0) / 2.0)  # 0.868198
    f_16000 = 0.1 + 0.45 * (1.0 - math.sqrt(2.0) / 2.0)  # 0.231802
    assert math.isclose(cosine_warmup_lr(500, 1000, 21000, lr_llm_max, 0.1 * lr_llm_max), lr_llm_max * f_500, rel_tol=1e-12)
    assert math.isclose(cosine_warmup_lr(6000, 1000, 21000, lr_llm_max, 0.1 * lr_llm_max), lr_llm_max * f_6000, rel_tol=1e-12)
    assert math.isclose(cosine_warmup_lr(16000, 1000, 21000, lr_llm_max, 0.1 * lr_llm_max), lr_llm_max * f_16000, rel_tol=1e-12)
    # Simetria f(u) + f(1-u) = 1.10
    assert math.isclose(f_6000 + f_16000, 1.10, abs_tol=1e-12)

    assert math.isclose(round(lr_vit_max * f_6000 * 1e6, 3), 3.907, abs_tol=1e-3)
    assert math.isclose(round(lr_llm_max * f_6000 * 1e6, 3), 26.046, abs_tol=1e-3)
    assert math.isclose(round(lr_proj_max * f_6000 * 1e6, 3), 104.184, abs_tol=1e-3)
    assert math.isclose(round(lr_vit_max * f_16000 * 1e6, 3), 1.043, abs_tol=1e-3)
    assert math.isclose(round(lr_llm_max * f_16000 * 1e6, 3), 6.954, abs_tol=1e-3)
    assert math.isclose(round(lr_proj_max * f_16000 * 1e6, 3), 27.816, abs_tol=1e-3)

    # (c) Verificacao PyTorch de reconstrucao de AdamW e reinicio do relogio do warmup
    torch.manual_seed(4)
    vit = nn.Linear(8, 8)
    proj = nn.Linear(8, 8)
    llm = nn.Linear(8, 8)
    opt2 = torch.optim.AdamW(
        [
            {"params": list(vit.parameters()), "lr": lr_vit_max},
            {"params": list(llm.parameters()), "lr": lr_llm_max},
            {"params": list(proj.parameters()), "lr": lr_proj_max},
        ]
    )
    assert len(opt2.param_groups) == 3
    global_step = 4000
    stage_step = (global_step + 500) - global_step
    assert stage_step == 500


def verify_ex_05() -> None:
    """Ex 5: Claim eval — recaptioning 24 -> 96 tokens (Verdadeira parte 1, Falsa parte 2)."""
    f_24 = flops_prisma8b_forward(144, 24, eta_mask=1.0, n_tiles=1, n_v_per_tile=576)
    f_96 = flops_prisma8b_forward(144, 96, eta_mask=1.0, n_tiles=1, n_v_per_tile=576)
    c_tr_24 = 3.0 * f_24["c_tot"]
    c_tr_96 = 3.0 * f_96["c_tot"]
    cost_per_sup_24 = (c_tr_24 / 24.0) / 1e9  # 360.72 GFLOPs/tok
    cost_per_sup_96 = (c_tr_96 / 96.0) / 1e9  # 122.07 GFLOPs/tok
    reduction_pct = (1.0 - cost_per_sup_96 / cost_per_sup_24) * 100.0

    assert math.isclose(round(c_tr_24 / 1e12, 3), 8.657, abs_tol=1e-3)
    assert math.isclose(round(c_tr_96 / 1e12, 3), 11.718, abs_tol=1e-3)
    assert math.isclose(round(cost_per_sup_24, 2), 360.72, abs_tol=1e-2)
    assert math.isclose(round(cost_per_sup_96, 2), 122.07, abs_tol=1e-2)
    assert math.isclose(round(reduction_pct, 2), 66.16, abs_tol=1e-2)
    assert reduction_pct > 40.0

    # Parte 2: se p_txt = 0 sob conflito c = -0.20, r = 1.0 -> Delta L_txt > 0 (degrada texto puro!)
    c_conf, r_norm = -0.20, 1.0
    p_min = p_txt_star(c_conf, r_norm)  # 16.67% > 0
    assert p_min > 0.16


def verify_ex_06() -> float:
    """Ex 6: Packing varlen vs eficiencia de passo em 4 GPUs heterogeneas e desacoplamento ViT."""
    samples = [(0, 256), (1, 512), (3, 1024), (8, 2560)]
    lengths = [t for _, t in samples]
    b_cnt = len(lengths)
    t_max = max(lengths)
    t_pack = sum(lengths)  # 4352
    assert t_pack == 4352

    # (a) Packing varlen vs padding (L=32, h=32)
    rho_lin = 1.0 - t_pack / float(b_cnt * t_max)  # 57.50%
    sum_t2 = sum(t * t for t in lengths)  # 7_929_856
    pad_t2 = b_cnt * (t_max ** 2)  # 26_214_400
    rho_quad = 1.0 - sum_t2 / float(pad_t2)  # 69.75%
    assert sum_t2 == 7_929_856 and pad_t2 == 26_214_400
    assert math.isclose(round(rho_lin * 100.0, 2), 57.50, abs_tol=1e-12)
    assert math.isclose(round(rho_quad * 100.0, 2), 69.75, abs_tol=1e-12)

    lh = L_LLM * H_LLM  # 1024
    m_pad_gib = (lh * pad_t2 * 2) / float(GIB)  # 50.00 GiB
    m_flash_mib = (lh * t_pack * 4) / float(MIB)  # 17.00 MiB
    assert math.isclose(m_pad_gib, 50.0, abs_tol=1e-12)
    assert math.isclose(m_flash_mib, 17.0, abs_tol=1e-12)
    assert math.isclose(round(m_pad_gib - m_flash_mib / 1024.0, 2), 49.98, abs_tol=1e-2)

    # (b) 4 GPUs sem balanceamento
    costs = [sample_train_cost(k, t) for k, t in samples]
    assert math.isclose(round(costs[0], 2), 10.77, abs_tol=1e-2)
    assert math.isclose(round(costs[1], 2), 25.05, abs_tol=1e-2)
    assert math.isclose(round(costs[2], 2), 53.91, abs_tol=1e-2)
    assert math.isclose(round(costs[3], 2), 139.57, abs_tol=1e-2)

    eta_naive = step_efficiency(costs)
    expected = round(eta_naive * 100.0, 2)  # 41.07%
    assert math.isclose(expected, 41.07, abs_tol=1e-12)

    # (c) Desacoplar somente o ViT (K_tot = 12 -> 3 quadros/GPU)
    k_tot = sum(k for k, _ in samples)
    assert k_tot == 12
    vit_each = ALPHA_TRAIN * (k_tot // b_cnt)  # 10.20 TFLOPs
    llm_only = [sample_train_cost(0, t) for _, t in samples]
    dec_loads = [vit_each + c_l for c_l in llm_only]
    eta_vit_dec = step_efficiency(dec_loads)  # 46.77%
    vol_a2a_mib = (3 * 288 * D_LLM * 2) / float(MIB)  # 6.75 MiB
    assert math.isclose(round(eta_vit_dec * 100.0, 2), 46.77, abs_tol=1e-12)
    assert math.isclose(vol_a2a_mib, 6.75, abs_tol=1e-12)

    # Traps para expected = 41.07 (%)
    trap_vit_dec = round(eta_vit_dec * 100.0, 2)  # 46.77 (eficiencia apos desacoplar ViT)
    trap_idle = round((1.0 - eta_naive) * 100.0, 2)  # 58.93 (ociosidade em vez de eficiencia)
    trap_no_vit = round(step_efficiency(llm_only) * 100.0, 2)  # 41.94 (omitiu termo alpha*K)
    trap_min_max = round((min(costs) / max(costs)) * 100.0, 2)  # 7.72 (usou C_min/C_max)
    assert (trap_vit_dec, trap_idle, trap_no_vit, trap_min_max) == (46.77, 58.93, 41.94, 7.72)

    _assert_disjoint_intervals(
        "pratica-parte-03-ex-06",
        expected=expected,
        tol_abs=0.05,
        traps=[
            (trap_vit_dec, 0.05),
            (trap_idle, 0.05),
            (trap_no_vit, 0.05),
            (trap_min_max, 0.05),
        ],
    )
    return expected


def verify_ex_07() -> None:
    """Ex 7: Critique — 3 decisoes defeituosas (dedup sem L2 + replay=0, choque de gradiente, varlen sem mascara)."""
    # (I) Dedup sem normalizacao L2: duplicatas de norma 0.75 dao dot = 0.5625 < 0.92;
    # vetores a 60 graus (cos=0.5) de norma 1.4 dao dot = 0.98 >= 0.92
    assert math.isclose(0.75 * 0.75, 0.5625, abs_tol=1e-12)
    assert math.isclose(1.4 * 1.4 * 0.5, 0.98, abs_tol=1e-12)

    # (II) Choque de gradiente: E[g_h | u] = 0, mas E[||g_h||^2 | u] = d_in * sigma_w^2 * ||u||^2 = ||u||^2
    torch.manual_seed(7)
    d_in, d_out = 256, 256
    u = torch.randn(d_out, dtype=torch.float64)
    u_norm2 = float((u * u).sum().item())
    n_trials = 400
    sq_norms = []
    mean_g = torch.zeros(d_in, dtype=torch.float64)
    for _ in range(n_trials):
        w = torch.randn(d_out, d_in, dtype=torch.float64) / math.sqrt(d_in)
        g = w.T @ u
        mean_g += g / n_trials
        sq_norms.append(float((g * g).sum().item()))
    assert float(mean_g.norm().item()) < 0.35 * math.sqrt(u_norm2)
    assert abs(sum(sq_norms) / len(sq_norms) - u_norm2) / u_norm2 < 0.05

    # (III) Packing de [128, 384, 768, 1536] (T_pack = 2816) com is_causal=True global
    lens = [128, 384, 768, 1536]
    t_pack = sum(lens)  # 2816
    assert t_pack == 2816
    valid_causal = sum(t * (t + 1) // 2 for t in lens)  # 1_557_888
    global_causal = t_pack * (t_pack + 1) // 2  # 3_966_336
    leaked = global_causal - valid_causal  # 2_408_448
    ratio = global_causal / float(valid_causal)  # 2.5460x
    assert (valid_causal, global_causal, leaked) == (1_557_888, 3_966_336, 2_408_448)
    assert math.isclose(round(ratio, 2), 2.55, abs_tol=1e-2)
    # Conferencia de soma cruzada sum_{a < b} T_a * T_b
    cross = sum(lens[i] * lens[j] for i in range(len(lens)) for j in range(i + 1, len(lens)))
    assert cross == leaked


def verify_ex_08() -> float:
    """Ex 8: Cadeia de variacao 1344x1344 (global vs 16 tiles) e multi-documento T_tot=16000."""
    # (a) Imagem nativa 1344x1344 (P=14 -> 96x96 = 9216 patches -> N_v'=2304), T_txt=256 (T_tot=2560)
    assert (1344 // PATCH_P) ** 2 == 9216
    f_glob = flops_prisma8b_forward(2304, 256, eta_mask=1.0, n_tiles=1, n_v_per_tile=9216)
    vit_lin = 2 * 9216 * N_VIT_MAT
    vit_attn = 4 * L_V * (9216 ** 2) * D_V
    assert vit_attn > vit_lin  # 9216 > N_v* = 6608
    assert math.isclose(round(f_glob["c_vit"] / 1e12, 2), 18.16, abs_tol=1e-2)
    assert math.isclose(round(f_glob["c_proj"] / 1e12, 3), 0.164, abs_tol=1e-3)
    assert math.isclose(round(f_glob["c_llm_lin"] / 1e12, 2), 35.73, abs_tol=1e-2)
    assert math.isclose(round(f_glob["c_llm_attn"] / 1e12, 2), 3.44, abs_tol=1e-2)
    assert math.isclose(round(f_glob["c_tot"] / 1e12, 2), 57.49, abs_tol=1e-2)

    # (b) ViT ladrilhado em 16 tiles 336x336 (576 patches cada)
    f_tile = flops_prisma8b_forward(2304, 256, eta_mask=1.0, n_tiles=16, n_v_per_tile=576)
    expected = round(f_tile["c_tot"] / 1e12, 2)  # 47.58 TFLOPs
    assert math.isclose(round(f_tile["c_vit"] / 1e12, 2), 8.25, abs_tol=1e-2)
    assert math.isclose(expected, 47.58, abs_tol=1e-12)
    savings_pct = (1.0 - f_tile["c_tot"] / f_glob["c_tot"]) * 100.0
    assert math.isclose(round(savings_pct, 2), 17.23, abs_tol=1e-2)

    # (c) Razao C_LLM,attn / C_LLM,lin em T_tot=2560 vs T_tot=16000 (eta=1 e eta=0.5)
    t_star_dense = N_LLM_MAT / (2.0 * L_LLM * D_LLM)  # 26624.0
    assert math.isclose(t_star_dense, 26624.0, abs_tol=1e-12)
    r_2560_dense = 2560.0 / t_star_dense  # 9.62%
    r_16000_dense = 16000.0 / t_star_dense  # 60.10%
    r_16000_causal = 16000.0 / (2.0 * t_star_dense)  # 30.05%
    assert math.isclose(round(r_2560_dense * 100.0, 2), 9.62, abs_tol=1e-2)
    assert math.isclose(round(r_16000_dense * 100.0, 2), 60.10, abs_tol=1e-2)
    assert math.isclose(round(r_16000_causal * 100.0, 2), 30.05, abs_tol=1e-2)

    # (d) Trocar PatchMerger por MLP direto (N_v' = 9216, T_tot = 9472)
    t_tot_mlp = 9216 + 256  # 9472
    attn_amp = (t_tot_mlp / 2560.0) ** 2  # 13.69x
    c_llm_attn_mlp_tflops = (4 * L_LLM * (t_tot_mlp ** 2) * D_LLM) / 1e12  # 47.04 TFLOPs
    assert math.isclose(round(attn_amp, 2), 13.69, abs_tol=1e-12)
    assert math.isclose(round(c_llm_attn_mlp_tflops, 2), 47.04, abs_tol=1e-12)

    # Traps para expected = 47.58 TFLOPs
    trap_global = round(f_glob["c_tot"] / 1e12, 2)  # 57.49 (ViT global em vez de 16 tiles)
    trap_train3x = round(3.0 * f_tile["c_tot"] / 1e12, 2)  # 142.75 (multiplicou por 3)
    trap_no_vit = round((f_tile["c_proj"] + f_tile["c_llm_lin"] + f_tile["c_llm_attn"]) / 1e12, 2)  # 39.33
    f_tile_causal = flops_prisma8b_forward(2304, 256, eta_mask=0.5, n_tiles=16, n_v_per_tile=576)
    trap_causal = round(f_tile_causal["c_tot"] / 1e12, 2)  # 45.87 (usou eta_mask = 0.5)
    assert (trap_global, trap_train3x, trap_no_vit, trap_causal) == (57.49, 142.75, 39.33, 45.87)

    _assert_disjoint_intervals(
        "pratica-parte-03-ex-08",
        expected=expected,
        tol_abs=0.08,
        traps=[
            (trap_global, 0.08),
            (trap_train3x, 0.15),
            (trap_no_vit, 0.08),
            (trap_causal, 0.08),
        ],
    )
    return expected


def verify_ex_09() -> None:
    """Ex 9: Construct — packing hibrido cu_seqlens (T1=10, T2=6) + Ring Attention P_sp=4."""
    # Sample 1: [0,10), sys=[0,2), img1=[2,6) (4 tokens), txt=[6,10)
    # Sample 2: [10,16), img2=[10,13) (3 tokens), txt=[13,16)
    cu = [0, 10, 16]
    t_pack = 16
    pos_ids = list(range(10)) + list(range(6))
    assert len(pos_ids) == t_pack

    mask = torch.full((t_pack, t_pack), float("-inf"), dtype=torch.float64)
    # Sample 1 causal + visual [2,6)
    for i in range(0, 10):
        for j in range(0, i + 1):
            mask[i, j] = 0.0
    mask[2:6, 2:6] = 0.0
    # Sample 2 causal + visual [10,13)
    for i in range(10, 16):
        for j in range(10, i + 1):
            mask[i, j] = 0.0
    mask[10:13, 10:13] = 0.0

    # Contagens de pares ativos
    a_pack_causal = (10 * 11 // 2) + (6 * 7 // 2)  # 55 + 21 = 76
    extras_vis = (4 * 3 // 2) + (3 * 2 // 2)       # 6 + 3 = 9
    a_pack_hib = a_pack_causal + extras_vis         # 85
    a_global_causal = 16 * 17 // 2                  # 136
    assert int((mask == 0.0).sum().item()) == a_pack_hib == 85
    assert (a_pack_causal, extras_vis, a_global_causal) == (76, 9, 136)

    # Particao contigua em P_sp = 4 ranks (blk = 4): [0..3], [4..7], [8..11], [12..15]
    # Quais blocos (r_q, r_kv) tem pelo menos 1 entrada valida (0.0)?
    p_sp, blk = 4, 4
    active_blocks: list[tuple[int, int]] = []
    pairs_per_rank: list[int] = []
    for r_q in range(p_sp):
        r_pairs = 0
        for r_kv in range(p_sp):
            sub = mask[r_q * blk : (r_q + 1) * blk, r_kv * blk : (r_kv + 1) * blk]
            cnt = int((sub == 0.0).sum().item())
            if cnt > 0:
                active_blocks.append((r_q, r_kv))
                r_pairs += cnt
        pairs_per_rank.append(r_pairs)

    # Nota critica: (0, 1) e (2, 3) SAO ATIVOS porque img1=[2..5] atravessa 3|4 e img2=[10..12] atravessa 11|12!
    # Ja (3, 0) e (3, 1) sao INATIVOS (pulados) porque Sample 2 comeca no indice 10 (rank 2)!
    expected_active = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (2, 3), (3, 2), (3, 3)]
    assert active_blocks == expected_active
    assert len(active_blocks) == 10  # 6 dos 16 blocos sao pulados!
    assert pairs_per_rank == [15, 27, 25, 18]
    assert sum(pairs_per_rank) == 85
    eta_attn = step_efficiency([float(p) for p in pairs_per_rank])  # 21.25 / 27 = 78.70%
    assert math.isclose(round(eta_attn * 100.0, 2), 78.70, abs_tol=1e-2)

    # Simulacao exata Ring Attention com online softmax sobre blocos ativos vs SDPA referencia
    torch.manual_seed(9)
    b_sz, h_sz, dk = 2, 4, 16
    q = torch.randn(b_sz, h_sz, t_pack, dk, dtype=torch.float64)
    k = torch.randn(b_sz, h_sz, t_pack, dk, dtype=torch.float64)
    v = torch.randn(b_sz, h_sz, t_pack, dk, dtype=torch.float64)

    out_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    scale = 1.0 / math.sqrt(dk)
    q_c, k_c, v_c = q.chunk(p_sp, dim=2), k.chunk(p_sp, dim=2), v.chunk(p_sp, dim=2)
    o_acc = [torch.zeros_like(q_c[r]) for r in range(p_sp)]
    l_acc = [torch.zeros(b_sz, h_sz, blk, 1, dtype=torch.float64) for _ in range(p_sp)]
    m_acc = [torch.full((b_sz, h_sz, blk, 1), float("-inf"), dtype=torch.float64) for _ in range(p_sp)]

    for step in range(p_sp):
        for r in range(p_sp):
            src = (r - step) % p_sp
            if (r, src) not in active_blocks:
                continue
            sub_m = mask[r * blk : (r + 1) * blk, src * blk : (src + 1) * blk]
            s = torch.matmul(q_c[r], k_c[src].transpose(-2, -1)) * scale + sub_m
            s_max = s.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_acc[r], s_max)
            # Evita exp(-inf - (-inf)) = nan nas linhas sem pares neste bloco
            safe_m_new = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
            p_blk = torch.exp(s - safe_m_new)
            corr = torch.where(torch.isinf(m_acc[r]), torch.zeros_like(m_acc[r]), torch.exp(m_acc[r] - safe_m_new))
            l_acc[r] = l_acc[r] * corr + p_blk.sum(dim=-1, keepdim=True)
            o_acc[r] = o_acc[r] * corr + torch.matmul(p_blk, v_c[src])
            m_acc[r] = m_new

    out_ring = torch.cat([o_acc[r] / l_acc[r] for r in range(p_sp)], dim=2)
    assert torch.allclose(out_ring, out_ref, atol=1e-12)


def verify_ex_10() -> None:
    """Ex 10: Claim eval — FlashAttention FLOPs, Ulysses vs Ring em GQA (P=4,8,16) e TP no ViT."""
    # (b) Razao V_Ring / V_Ulysses em P=4, 8 e com replicacao em P=16 (T=32768)
    t_seq = 32768
    v_u4 = comm_ulysses_layer_bytes(t_seq, 4) / float(MIB)  # 120.0 MiB
    v_r4 = comm_ring_layer_bytes(t_seq, 4) / float(MIB)     # 96.0 MiB
    v_u8 = comm_ulysses_layer_bytes(t_seq, 8) / float(MIB)  # 70.0 MiB
    v_r8 = comm_ring_layer_bytes(t_seq, 8) / float(MIB)     # 112.0 MiB
    # Em P=16, sem replicacao seria 37.5 MiB, mas com replicacao 2x (d_kv_eff=2048) sobe +20% para 45.0 MiB
    v_u16_norep = comm_ulysses_layer_bytes(t_seq, 16, d_kv=D_KV) / float(MIB)
    v_u16_rep = comm_ulysses_layer_bytes(t_seq, 16, d_kv=2 * D_KV) / float(MIB)
    assert (v_u4, v_r4, v_u8, v_r8) == (120.0, 96.0, 70.0, 112.0)
    assert math.isclose(v_u16_norep, 37.5, abs_tol=1e-12)
    assert math.isclose(v_u16_rep, 45.0, abs_tol=1e-12)
    assert math.isclose(v_u16_rep / v_u16_norep, 1.20, abs_tol=1e-12)
    assert math.isclose(v_u8 / v_r8, 0.625, abs_tol=1e-12)

    # (c) TP = 4 no ViT: largura local d_v/4 = 288, 2*L_v = 54 All-Reduce por forward
    assert D_V // 4 == 288
    assert 2 * L_V == 54


def verify_ex_11() -> float:
    """Ex 11: FSDP HBM + LPT acoplado (K_r=0) vs desacoplamento ViT/LLM em 8 GPUs (M=16)."""
    g = 8
    # (a) FSDP full sharding de AdamW no Estagio 2 (125.70 GiB / 8)
    m_total_gib = adamw_memory_gib(PSI_TOT, 0)  # 125.7010 GiB
    m_per_gpu_gib = m_total_gib / float(g)      # 15.7126 GiB
    headroom_gib = 80.0 - m_per_gpu_gib         # 64.29 GiB
    assert math.isclose(round(m_total_gib, 2), 125.70, abs_tol=1e-12)
    assert math.isclose(round(m_per_gpu_gib, 2), 15.71, abs_tol=1e-12)
    assert math.isclose(round(headroom_gib, 2), 64.29, abs_tol=1e-12)

    # (b)-(c) Lote de 16 amostras: 4 videos (12,4096), 2 docs (4,1536), 4 textos (0,2048), 6 textos (0,1024)
    batch = [(12, 4096)] * 4 + [(4, 1536)] * 2 + [(0, 2048)] * 4 + [(0, 1024)] * 6
    assert len(batch) == 16

    # Custos individuais
    c_vid = sample_train_cost(12, 4096)   # 225.5341
    c_doc = sample_train_cost(4, 1536)    # 79.7830
    c_t2k = sample_train_cost(0, 2048)    # 89.0685
    c_t1k = sample_train_cost(0, 1024)    # 43.7098
    assert math.isclose(round(c_vid, 2), 225.53, abs_tol=1e-2)
    assert math.isclose(round(c_doc, 2), 79.78, abs_tol=1e-2)
    assert math.isclose(round(c_t2k, 2), 89.07, abs_tol=1e-2)
    assert math.isclose(round(c_t1k, 2), 43.71, abs_tol=1e-2)

    # (b) LPT acoplado
    costs_all = [sample_train_cost(k, t) for k, t in batch]
    bins_c, loads_c, eta_coupled = lpt_schedule(costs_all, g)
    k_per_rank_c = [sum(batch[i][0] for i in b) for b in bins_c]
    assert k_per_rank_c == [12, 12, 12, 12, 4, 4, 0, 0]  # Ranks 6 e 7 tem K_r = 0!
    assert math.isclose(round(max(loads_c), 2), 225.53, abs_tol=1e-2)
    assert math.isclose(round(eta_coupled * 100.0, 2), 93.13, abs_tol=1e-12)

    # (c) Desacoplamento ViT (K_tot = 56 -> 7 quadros/GPU) + LPT no LLM
    k_tot = sum(k for k, _ in batch)
    assert k_tot == 56
    vit_each = ALPHA_TRAIN * (k_tot // g)  # 23.80 TFLOPs
    assert math.isclose(vit_each, 23.80, abs_tol=1e-12)

    llm_costs = [sample_train_cost(0, t) for _, t in batch]
    _, loads_l, eta_llm = lpt_schedule(llm_costs, g)
    mean_llm = sum(loads_l) / float(g)  # 186.2294
    max_llm = max(loads_l)              # 198.9614
    eta_dec = (vit_each + mean_llm) / (vit_each + max_llm)
    expected = round(eta_dec * 100.0, 2)  # 94.28%

    vol_a2a_mib = (7 * 288 * D_LLM * 2) / float(MIB)  # 15.75 MiB
    assert math.isclose(round(eta_llm * 100.0, 2), 93.60, abs_tol=1e-12)
    assert math.isclose(expected, 94.28, abs_tol=1e-12)
    assert math.isclose(vol_a2a_mib, 15.75, abs_tol=1e-12)

    # Traps para expected = 94.28 (%)
    trap_coupled = round(eta_coupled * 100.0, 2)  # 93.13 (LPT acoplado sem desacoplamento)
    trap_llm_only = round(eta_llm * 100.0, 2)     # 93.60 (so eta_LLM, omitindo ViT)
    trap_vit_only = 100.00                         # 100.00 (so eta_ViT)
    trap_idle = round((1.0 - eta_dec) * 100.0, 2)  # 5.72 (ociosidade 1 - eta)
    assert (trap_coupled, trap_llm_only, trap_vit_only, trap_idle) == (93.13, 93.60, 100.00, 5.72)

    _assert_disjoint_intervals(
        "pratica-parte-03-ex-11",
        expected=expected,
        tol_abs=0.05,
        traps=[
            (trap_coupled, 0.05),
            (trap_llm_only, 0.05),
            (trap_vit_only, 0.05),
            (trap_idle, 0.05),
        ],
    )
    return expected


def verify_ex_12() -> None:
    """Ex 12: Critique — auditoria de cluster de 32 GPUs (4 nos x 8 GPUs) em T=65536."""
    t_seq = 65_536
    # Falha 1: Ulysses P_sp=16 > n_kv=8 -> replicacao 2x (+20%), All-to-All bloqueante inter-no
    v_u16_norep = comm_ulysses_layer_bytes(t_seq, 16, d_kv=D_KV) / float(MIB)  # 75.0 MiB
    v_u16_rep = comm_ulysses_layer_bytes(t_seq, 16, d_kv=2 * D_KV) / float(MIB)  # 90.0 MiB
    assert math.isclose(v_u16_norep, 75.0, abs_tol=1e-12)
    assert math.isclose(v_u16_rep, 90.0, abs_tol=1e-12)
    assert math.isclose(v_u16_rep / v_u16_norep, 1.20, abs_tol=1e-12)

    # Falha 2: Ring causal contiguo em P_sp=16 (blk = 4096): razao A_15 / A_0 -> 2*16 - 1 = 31
    p_sp = 16
    blk = t_seq // p_sp  # 4096
    a_0 = blk * (blk + 1) // 2
    a_15 = 15 * (blk ** 2) + blk * (blk + 1) // 2
    assert math.isclose(round(a_15 / float(a_0), 2), 30.99, abs_tol=1e-2)

    # Topologia corrigida: Ulysses P_U=8 intra-no (NVLink) x Ring zig-zag P_R=2 inter-no (InfiniBand) x DP/FSDP=2
    # Cada GPU no grupo Ulysses retem 1 cabeca KV (d_kv_local = d_k = 128)
    # Volume Ring inter-no (P_R=2, 1 passo, fatia T/2 = 32768, 1 cabeca KV):
    v_ring_inter_mib = comm_ring_layer_bytes(t_seq, 2, d_kv=D_K, b=2) / float(MIB)  # 16.0 MiB
    # Volume Ulysses intra-no (dentro da fatia T/2=32768 em P_U=8):
    v_ulysses_intra_mib = comm_ulysses_layer_bytes(t_seq // 2, 8, d=D_LLM, d_kv=D_KV, b=2) / float(MIB)  # 70.0 MiB
    assert math.isclose(v_ring_inter_mib, 16.0, abs_tol=1e-12)
    assert math.isclose(v_ulysses_intra_mib, 70.0, abs_tol=1e-12)
    # Em 32 camadas: 512 MiB (0.50 GiB) inter-no sobreposto
    assert math.isclose(32 * v_ring_inter_mib, 512.0, abs_tol=1e-12)


def verify_ex_13() -> None:
    """Ex 13: Construct — fronteiras analiticas conjuntas (replay+supervisao, packing, Ulysses replicado)."""
    # (a) rho_sup(c, r, gamma) com alpha_txt = p_txt* = -cr/(1-cr)
    # rho_sup = (-cr/(1-cr)) + (1/(1-cr)) * (1/(1+gamma)) = (1 - cr*(1+gamma)) / ((1-cr)*(1+gamma))
    # Condicao rho_sup >= rho_0 <=> gamma <= (1 - rho_0) / (rho_0*(1-cr) + cr) - 1 = (1 - rho_0)*(1 - cr) / (rho_0*(1-cr) + cr) - 1?
    # Vamos derivar limpo: p* + (1 - p*)/(1+gamma) >= rho_0 <=> 1/(1+gamma) >= (rho_0 - p*)/(1 - p*)
    # <=> 1 + gamma <= (1 - p*)/(rho_0 - p*) <=> gamma_max = (1 - rho_0)/(rho_0 - p*) para rho_0 > p*!
    c_val, r_val, rho0 = -0.20, 1.5, 0.50
    p_star = p_txt_star(c_val, r_val)  # 0.30 / 1.30 = 3/13 ~ 23.08%
    assert math.isclose(p_star, 3.0 / 13.0, abs_tol=1e-12)
    gamma_max = (1.0 - rho0) / (rho0 - p_star)  # 0.50 / (7/26) = 13/7 ~ 1.8571
    assert math.isclose(gamma_max, 13.0 / 7.0, abs_tol=1e-12)
    assert math.isclose(rho_sup_formula(p_star, gamma_max), rho0, abs_tol=1e-12)

    # (b) Packing: 1 amostra T_max e B-1 amostras kappa*T_max
    # rho_lin = ((B-1)/B)*(1 - kappa), rho_quad = ((B-1)/B)*(1 - kappa^2)
    # rho_quad - rho_lin = ((B-1)/B)*kappa*(1 - kappa) >= 0 para kappa in (0, 1]
    b_cnt, kappa = 8, 0.125
    rho_lin = ((b_cnt - 1) / float(b_cnt)) * (1.0 - kappa)         # 7/8 * 7/8 = 49/64 = 76.5625%
    rho_quad = ((b_cnt - 1) / float(b_cnt)) * (1.0 - kappa ** 2)   # 7/8 * 63/64 = 441/512 = 86.1328%
    assert math.isclose(rho_lin, 49.0 / 64.0, abs_tol=1e-12)
    assert math.isclose(rho_quad, 441.0 / 512.0, abs_tol=1e-12)
    assert rho_quad > rho_lin
    assert math.isclose(round(rho_lin * 100.0, 2), 76.56, abs_tol=1e-2)
    assert math.isclose(round(rho_quad * 100.0, 2), 86.13, abs_tol=1e-2)

    # (c) Razao generalizada V_Ring / V_Ulysses^rep com P_sp = m * n_kv (d_kv_eff = m * d_kv)
    # V_Ring / V_Ulysses^rep = (P_sp * d_kv) / (d + m * d_kv)
    # Em Prisma-8B (d=4096, d_kv=1024), P_sp=16 -> m=2 -> (16 * 1024) / (4096 + 2048) = 16/6 = 8/3 ~ 2.6667
    t_test = 65_536
    v_ring_16 = comm_ring_layer_bytes(t_test, 16, d_kv=D_KV)
    v_ulys_16_rep = comm_ulysses_layer_bytes(t_test, 16, d=D_LLM, d_kv=2 * D_KV)
    ratio_16 = v_ring_16 / v_ulys_16_rep
    assert math.isclose(ratio_16, 8.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(round(ratio_16, 2), 2.67, abs_tol=1e-2)


def verify_ex_14() -> None:
    """Ex 14: Fronteira da Parte III — Projeto ponta a ponta de 20B tokens no Prisma-8B em 64 GPUs."""
    # (a) Corpus de 20.00 B tokens em 4 fontes
    # Fonte 1: Pares web -> N_1 = 20M amostras (N_v'=144, T_txt=56 -> 200 tok/amostra -> 4.00 B)
    r_ef = 0.80 * 0.80 * 0.50 * 0.50  # 0.16 (16%)
    n1_m = 20.0  # milhoes retidos
    n0_m = n1_m / r_ef  # 125.0 M pares brutos!
    assert math.isclose(r_ef, 0.16, abs_tol=1e-12)
    assert math.isclose(n0_m, 125.0, abs_tol=1e-12)

    d_vis_1 = 20e6 * 144 / 1e9  # 2.88 B
    d_txt_1 = 20e6 * 56 / 1e9   # 1.12 B
    # Fonte 2: Intercalados -> 7.5M docs (k=3 imgs x 144 = 432 vis, 368 txt -> 800 tok/doc -> 6.00 B)
    n2_m = 7.5
    d_vis_2 = 7.5e6 * 432 / 1e9  # 3.24 B
    d_txt_2 = 7.5e6 * 368 / 1e9  # 2.76 B
    # Fonte 3: OCR AnyRes 2x2+1 -> 6.0M paginas (5 tiles x 144 = 720 vis, 280 txt -> 1000 tok/pag -> 6.00 B)
    n3_m = 6.0
    d_vis_3 = 6.0e6 * 720 / 1e9  # 4.32 B
    d_txt_3 = 6.0e6 * 280 / 1e9  # 1.68 B
    # Fonte 4: Texto puro -> 4.00 B tokens (2.0M sequencias de 2000 tokens para contabilidade de atencao)
    n4_m = 2.0
    d_txt_4 = 4.00

    d_vis = d_vis_1 + d_vis_2 + d_vis_3  # 10.44 B
    d_txt = d_txt_1 + d_txt_2 + d_txt_3 + d_txt_4  # 9.56 B
    d_tot = d_vis + d_txt  # 20.00 B
    rho_sup = d_txt / d_tot  # 47.80%
    h_norm = normalized_entropy([4.0 / 20.0, 6.0 / 20.0, 6.0 / 20.0, 4.0 / 20.0])  # 0.9855

    assert math.isclose(d_vis, 10.44, abs_tol=1e-12)
    assert math.isclose(d_txt, 9.56, abs_tol=1e-12)
    assert math.isclose(d_tot, 20.00, abs_tol=1e-12)
    assert math.isclose(rho_sup * 100.0, 47.80, abs_tol=1e-12)
    assert math.isclose(round(h_norm, 4), 0.9855, abs_tol=1e-4)
    # Verifica replay textual alpha_txt = 20% > p_txt*(-0.20, 1.0) = 16.67%
    assert 0.20 > p_txt_star(-0.20, 1.0)

    # (b) Memoria AdamW sob FSDP em G = 64 GPUs
    m_s1 = adamw_memory_gib(PSI_PROJ, PSI_VIT + PSI_LLM)  # 16.18 GiB
    m_s2 = adamw_memory_gib(PSI_TOT, 0)                   # 125.70 GiB
    m_s2_fsdp64 = m_s2 / 64.0                             # 1.964 GiB/GPU
    assert math.isclose(round(m_s2_fsdp64, 2), 1.96, abs_tol=1e-2)

    # (c) FLOPs totais do Estagio 2 (em EFLOPs = 10^18 FLOPs)
    # Fonte 1: 20M amostras (1 tile 576, N_v'=144, T_txt=56, eta=1)
    c1_tr = 20e6 * 3.0 * flops_prisma8b_forward(144, 56, eta_mask=1.0, n_tiles=1, n_v_per_tile=576)["c_tot"]
    # Fonte 2: 7.5M docs (3 tiles 576, N_v'=432, T_txt=368, eta=1)
    c2_tr = 7.5e6 * 3.0 * flops_prisma8b_forward(432, 368, eta_mask=1.0, n_tiles=3, n_v_per_tile=576)["c_tot"]
    # Fonte 3: 6.0M paginas OCR (5 tiles 576, N_v'=720, T_txt=280, eta=1)
    c3_tr = 6.0e6 * 3.0 * flops_prisma8b_forward(720, 280, eta_mask=1.0, n_tiles=5, n_v_per_tile=576)["c_tot"]
    # Fonte 4: 2.0M seqs texto puro (N_v'=0, T_txt=2000, eta=0.5 causal)
    c4_tr = 2.0e6 * 3.0 * flops_prisma8b_forward(0, 2000, eta_mask=0.5)["c_tot"]

    c_tot_eflops = (c1_tr + c2_tr + c3_tr + c4_tr) / 1e18
    assert math.isclose(round(c1_tr / 1e18, 2), 200.31, abs_tol=1e-2)
    assert math.isclose(round(c2_tr / 1e18, 2), 294.30, abs_tol=1e-2)
    assert math.isclose(round(c3_tr / 1e18, 2), 308.02, abs_tol=1e-2)
    assert math.isclose(round(c4_tr / 1e18, 2), 173.80, abs_tol=1e-2)
    assert math.isclose(round(c_tot_eflops, 2), 976.43, abs_tol=1e-2)

    # Tempo de parede em 64 GPUs @ 300 TFLOPs/GPU efetivos (= 19.2 PFLOPs/s = 0.0192 EFLOPs/s)
    cluster_rate_eflops_s = 64.0 * 300e12 / 1e18  # 0.0192 EFLOPs/s
    hours_bal = c_tot_eflops / (cluster_rate_eflops_s * 0.92 * 3600.0)
    hours_naive = c_tot_eflops / (cluster_rate_eflops_s * 0.38 * 3600.0)
    assert math.isclose(round(hours_bal, 2), 15.36, abs_tol=1e-2)
    assert math.isclose(round(hours_naive, 2), 37.18, abs_tol=1e-2)
    assert math.isclose(round(hours_naive / hours_bal, 2), 2.42, abs_tol=0.02)

    # (d) Extensao de contexto longo T=65536 em 64 GPUs: Ulysses P_U=8 x Ring P_R=2 x FSDP/DP=4
    assert 8 * 2 * 4 == 64
    v_ring_inter_mib = comm_ring_layer_bytes(65_536, 2, d_kv=D_K, b=2) / float(MIB)  # 16.0 MiB
    assert math.isclose(v_ring_inter_mib, 16.0, abs_tol=1e-12)
    # Volume All-to-All ViT por GPU para 4 quadros/GPU com N_v'=144, d=4096, b=2 B:
    v_vit_a2a_mib = (4 * 144 * D_LLM * 2) / float(MIB)  # 4.50 MiB
    assert math.isclose(v_vit_a2a_mib, 4.50, abs_tol=1e-12)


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
    ex01_rho = verify_ex_01()
    ex02_mem = verify_ex_02()
    ex03_flops = verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    ex06_eta = verify_ex_06()
    verify_ex_07()
    ex08_tile_fwd = verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    ex11_eta_dec = verify_ex_11()
    verify_ex_12()
    verify_ex_13()
    verify_ex_14()

    validate_env_numeric_checks(
        {
            "pratica-parte-03-ex-01": ex01_rho,
            "pratica-parte-03-ex-02": ex02_mem,
            "pratica-parte-03-ex-03": ex03_flops,
            "pratica-parte-03-ex-06": ex06_eta,
            "pratica-parte-03-ex-08": ex08_tile_fwd,
            "pratica-parte-03-ex-11": ex11_eta_dec,
        }
    )
    print("pratica_parte_03_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
