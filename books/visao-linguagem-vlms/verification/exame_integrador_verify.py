from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# Constantes congeladas do Prisma-Nano, Prisma-8B e NVIDIA H100 SXM5
# (alinhadas a cap00, cap01, cap06, cap07, cap09, cap10, cap12, cap15, cap16, cap17)
# ============================================================================

KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3

# Hardware de referencia: NVIDIA H100 SXM5 80 GiB
H100_VRAM_GIB = 80.0
H100_FLOPS = 989.0e12      # 989 TFLOP/s BF16 denso (decimal)
H100_BW = 3.35e12          # 3,35 TB/s HBM3 (decimal)
H100_I_RIDGE = H100_FLOPS / H100_BW  # 295.223880597... FLOP/byte

# Prisma-Nano (cap00, cap07)
NANO_L_V = 2
NANO_D_V = 96
NANO_H_V = 4
NANO_D_FF_V = 384
NANO_P = 16
NANO_L = 4
NANO_D = 128
NANO_H = 4
NANO_N_KV = 2
NANO_D_K = NANO_D // NANO_H  # 32
NANO_D_FF = 384
NANO_VOCAB = 512

# Prisma-8B (cap00, cap06, cap09, cap10, cap12, cap15, cap16, cap17)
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
VOCAB_8B = 128256
BYTES_BF16 = 2

# Pesos matriciais ativos do Prisma-8B (cap10 Tabela 10.1, cap16, cap17)
N_VIT_PATCH = PATCH_P * PATCH_P * CHANS_C * D_V
N_VIT_BLOCKS = L_V * (4 * D_V * D_V + 2 * D_V * D_FF_V)
N_VIT_MAT = N_VIT_PATCH + N_VIT_BLOCKS                      # 411_747_840
N_PROJ_MAT = 4 * D_V * D_LLM + D_LLM * D_LLM                # 35_651_584
N_LLM_LAYER = 2 * D_LLM * D_LLM + 2 * D_LLM * D_KV + 3 * D_LLM * D_FF_LLM
N_LLM_MAT = L_LLM * N_LLM_LAYER                             # 6_979_321_856
N_LLM_NONMAT = 2 * VOCAB_8B * D_LLM + (2 * L_LLM + 1) * D_LLM  # 1_050_939_392
N_LLM_TOTAL = N_LLM_MAT + N_LLM_NONMAT                      # 8_030_261_248
N_TOTAL_8B = N_VIT_MAT + N_PROJ_MAT + N_LLM_TOTAL           # 8_477_660_672
N_LLM_DEC_NONMAT = VOCAB_8B * D_LLM + (2 * L_LLM + 1) * D_LLM  # 525_602_816
N_LLM_DEC_ACTIVE = N_LLM_MAT + N_LLM_DEC_NONMAT             # 7_504_924_672
M_PESOS_DEC_BF16_BYTES = N_LLM_DEC_ACTIVE * BYTES_BF16      # 15_009_849_344 B (cap16)
M_LLM_TOT_BF16_BYTES = N_LLM_TOTAL * BYTES_BF16             # 16_060_522_496 B = 14.96 GiB (cap17 Tab 17.1)

# Contagens nominais AdamW (cap09, cap12)
PSI_VIT_NOM = 400_000_000
PSI_PROJ = N_PROJ_MAT                                       # 35_651_584
PSI_LLM_NOM = 8_000_000_000
PSI_TOT_NOM = PSI_VIT_NOM + PSI_PROJ + PSI_LLM_NOM          # 8_435_651_584

# Constantes LoRA por camada no Prisma-8B (cap12)
LORA_LLM_7LIN_PER_LAYER_R1 = (
    2 * (D_LLM + D_LLM) + 2 * (D_LLM + D_KV) + 3 * (D_LLM + D_FF_LLM)
)  # 81_920
LORA_VIT_6LIN_PER_LAYER_R1 = 4 * (D_V + D_V) + 2 * (D_V + D_FF_V)  # 20_128

# KV cache e limiares do Prisma-8B (cap10, cap15, cap16, cap17)
KV_BYTES_PER_TOK_LAYER = 2 * N_KV * D_K * BYTES_BF16        # 4096 B = 4 KiB
KV_BYTES_PER_TOK = L_LLM * KV_BYTES_PER_TOK_LAYER           # 131_072 B = 128 KiB
TOKENS_PER_GIB_KV = GIB // KV_BYTES_PER_TOK                 # 8_192
T_STAR_HYB = N_LLM_MAT / float(2 * L_LLM * D_LLM)           # 26_624.0
T_STAR_CAUSAL = N_LLM_MAT / float(L_LLM * D_LLM)            # 53_248.0
WINDOW_32K = 32_768


# ============================================================================
# Utilitarios compartilhados
# ============================================================================

def _assert_disjoint_intervals(
    label: str,
    expected: float,
    tol_abs: float,
    traps: Sequence[tuple[float, float]],
) -> None:
    """Garante disjuncao estrita entre [expected +- tol_abs] e todos os traps."""
    intervals: list[tuple[str, float, float]] = [
        ("expected", expected - tol_abs, expected + tol_abs)
    ]
    for idx, (val, t_tol) in enumerate(traps):
        intervals.append((f"trap[{idx}]={val}", val - t_tol, val + t_tol))
    for i in range(len(intervals)):
        name_i, lo_i, hi_i = intervals[i]
        for j in range(i + 1, len(intervals)):
            name_j, lo_j, hi_j = intervals[j]
            assert hi_i < lo_j or hi_j < lo_i, (
                f"{label}: sobreposicao entre {name_i} [{lo_i}, {hi_i}] e "
                f"{name_j} [{lo_j}, {hi_j}]"
            )


def stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def llm_layer_flops(t_len: int, eta_mask: float = 1.0) -> float:
    return float(2 * N_LLM_LAYER * t_len + 4 * eta_mask * D_LLM * (t_len * t_len))


def bytes_per_weight_affine(bits: int, group_size: int) -> float:
    """Escala FP16 (16 bits) + ponto zero FP16 (16 bits) por grupo g."""
    return (bits + 32.0 / group_size) / 8.0


def box_iou_giou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> tuple[float, float]:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    iou = inter / union if union > 0.0 else 0.0
    cx1, cy1 = min(ax1, bx1), min(ay1, by1)
    cx2, cy2 = max(ax2, bx2), max(ay2, by2)
    area_c = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    giou = iou - (area_c - union) / area_c if area_c > 0.0 else iou
    return iou, giou


def levenshtein_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def anls_score(pred: str, target: str, threshold: float = 0.5) -> float:
    denom = max(len(pred), len(target))
    if denom == 0:
        return 1.0
    nl = levenshtein_distance(pred, target) / float(denom)
    return 1.0 - nl if nl < threshold else 0.0


def apply_mrope_3d(
    x: torch.Tensor,
    pos_3d: torch.Tensor,
    idx_t: list[int],
    idx_y: list[int],
    idx_x: list[int],
    theta: float = 10_000.0,
) -> torch.Tensor:
    """Aplica M-RoPE 3D com particao explicita dos 64 pares (d_k = 128)."""
    d_k = x.shape[-1]
    half = d_k // 2
    freqs = theta ** (-2.0 * torch.arange(half, dtype=x.dtype) / d_k)
    angles = torch.empty(x.shape[2], half, dtype=x.dtype)
    for k in idx_t:
        angles[:, k] = pos_3d[0].to(x.dtype) * freqs[k]
    for k in idx_y:
        angles[:, k] = pos_3d[1].to(x.dtype) * freqs[k]
    for k in idx_x:
        angles[:, k] = pos_3d[2].to(x.dtype) * freqs[k]
    cos_a = torch.cos(angles)[None, None, :, :]
    sin_a = torch.sin(angles)[None, None, :, :]
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos_a - x1 * sin_a
    out[..., 1::2] = x0 * sin_a + x1 * cos_a
    return out


# ============================================================================
# Verificacao dos 16 problemas transversais do Exame Integrador
# ============================================================================

def verify_ex_01() -> float:
    """Ex 01 (N2, variation_chain, P1+P2+P3+P5: cap01+cap02+cap06+cap10+cap16).

    AnyRes 2x4+1 (S=336, P=14) -> PatchMerger 2x2 -> FLOPs Prisma-8B -> FastV (K=2, R=0.5).
    """
    r_tiles, c_tiles, s_tile = 2, 4, 336
    n_tiles = r_tiles * c_tiles + 1                  # 9 ladrilhos
    nv_tile = (s_tile // PATCH_P) ** 2               # 24 * 24 = 576
    nv_tot = n_tiles * nv_tile                       # 5_184
    nvp_tot = nv_tot // 4                            # 1_296
    t_txt = 128
    t0 = nvp_tot + t_txt                             # 1_424

    assert (n_tiles, nv_tile, nv_tot, nvp_tot, t0) == (9, 576, 5_184, 1_296, 1_424)
    # Contraste com redimensionamento fixo 336x336 (1 ladrilho -> Nv'=144)
    assert nvp_tot // 144 == 9

    # (b) FLOPs de forward (ViT por ladrilho independente de 576 patches, PatchMerger, LLM eta=1.0)
    c_vit_tile = 2.0 * N_VIT_MAT * nv_tile + 4.0 * L_V * (nv_tile ** 2) * D_V
    c_vit = n_tiles * c_vit_tile
    c_proj = 2.0 * N_PROJ_MAT * nvp_tot
    c_llm_base = L_LLM * llm_layer_flops(t0, eta_mask=1.0)
    c_tot_base = c_vit + c_proj + c_llm_base
    alpha_vis = (c_vit + c_proj) / c_tot_base

    # (c) FastV (K=2, R=0.5)
    k_prune, r_ret = 2, 0.5
    n_ret = math.ceil(r_ret * nvp_tot)               # 648
    t1 = n_ret + t_txt                               # 776
    assert (n_ret, t1) == (648, 776)

    c_llm_fastv = k_prune * llm_layer_flops(t0, 1.0) + (L_LLM - k_prune) * llm_layer_flops(t1, 1.0)
    c_tot_fastv = c_vit + c_proj + c_llm_fastv
    red_llm_pct = 100.0 * (1.0 - c_llm_fastv / c_llm_base)
    red_vlm_pct = 100.0 * (1.0 - c_tot_fastv / c_tot_base)
    # Identidade de Amdahl (Eq. 16.3): Delta_VLM = (1 - alpha_vis) * Delta_LLM
    assert math.isclose(red_vlm_pct, (1.0 - alpha_vis) * red_llm_pct, rel_tol=1e-12)

    expected = round(red_vlm_pct, 2)

    # Conferir arredondamentos intermediarios
    c_vit_t = round(c_vit / 1e12, 3)
    c_proj_t = round(c_proj / 1e12, 3)
    c_llm_base_t = round(c_llm_base / 1e12, 3)
    c_tot_base_t = round(c_tot_base / 1e12, 3)
    c_llm_fv_t = round(c_llm_fastv / 1e12, 3)
    c_tot_fv_t = round(c_tot_fastv / 1e12, 3)
    alpha_vis_pct = round(100.0 * alpha_vis, 2)
    red_llm_r = round(red_llm_pct, 2)

    # Traps (todos disjuntos de expected):
    # 1) Informar a reducao apenas do LLM (ignorando o piso de Amdahl do ViT+proj)
    trap_llm_only = red_llm_r
    # 2) Esquecer o ladrilho global (+1) em AnyRes (usar 8 ladrilhos: Nv'=1152)
    nvp_8 = 8 * 144
    c_vit_8 = 8 * c_vit_tile
    c_proj_8 = 2.0 * N_PROJ_MAT * nvp_8
    t0_8, t1_8 = nvp_8 + t_txt, (nvp_8 // 2) + t_txt
    c_llm_8_b = L_LLM * llm_layer_flops(t0_8, 1.0)
    c_llm_8_f = k_prune * llm_layer_flops(t0_8, 1.0) + (L_LLM - k_prune) * llm_layer_flops(t1_8, 1.0)
    trap_no_global = round(100.0 * (c_llm_8_b - c_llm_8_f) / (c_vit_8 + c_proj_8 + c_llm_8_b), 2)
    # 3) Usar ViT global sobre todos os 5184 patches de uma vez (em vez de por ladrilho)
    c_vit_glob = 2.0 * N_VIT_MAT * nv_tot + 4.0 * L_V * (nv_tot ** 2) * D_V
    trap_vit_global = round(100.0 * (c_llm_base - c_llm_fastv) / (c_vit_glob + c_proj + c_llm_base), 2)
    # 4) Informar a fracao restante rho_VLM = 100 - Delta_VLM
    trap_remaining = round(100.0 - red_vlm_pct, 2)
    # 5) Podar tambem T_txt pela metade (T1 = T0/2 = 712)
    c_llm_txt_cut = k_prune * llm_layer_flops(t0, 1.0) + (L_LLM - k_prune) * llm_layer_flops(t0 // 2, 1.0)
    trap_cut_txt = round(100.0 * (c_llm_base - c_llm_txt_cut) / c_tot_base, 2)

    _assert_disjoint_intervals(
        "exame-integrador-ex-01",
        expected=expected,
        tol_abs=0.10,
        traps=[
            (trap_llm_only, 0.10),
            (trap_no_global, 0.10),
            (trap_vit_global, 0.10),
            (trap_remaining, 0.10),
            (trap_cut_txt, 0.10),
        ],
    )
    print(
        f"[Ex01] c_vit={c_vit_t}T, c_proj={c_proj_t}T, c_llm_base={c_llm_base_t}T, "
        f"c_tot_base={c_tot_base_t}T, alpha_vis={alpha_vis_pct}%, c_llm_fv={c_llm_fv_t}T, "
        f"c_tot_fv={c_tot_fv_t}T, red_llm={red_llm_r}%, expected={expected}%, "
        f"traps=({trap_llm_only}, {trap_no_global}, {trap_vit_global}, {trap_remaining}, {trap_cut_txt})"
    )
    return expected


def verify_ex_02() -> None:
    """Ex 02 (N2, claim_eval, P1+P2+P4+P5: cap03+cap04+cap13+cap18).

    Invariancia do InfoNCE ao modality gap (delta=0.6), registers e cegueira visual do DPO.
    """
    rng = np.random.default_rng(42)
    B, d_e = 6, 16
    V = rng.normal(size=(B, d_e))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    T = rng.normal(size=(B, d_e))
    T /= np.linalg.norm(T, axis=1, keepdims=True)

    delta = 0.6
    scale = math.sqrt(1.0 - delta ** 2)  # 0.8
    V_gap = np.concatenate([scale * V, np.full((B, 1), +delta)], axis=1)
    T_gap = np.concatenate([scale * T, np.full((B, 1), -delta)], axis=1)

    # Normas continuam unitarias
    assert np.allclose(np.linalg.norm(V_gap, axis=1), 1.0, atol=1e-12)
    assert np.allclose(np.linalg.norm(T_gap, axis=1), 1.0, atol=1e-12)

    # Identidade da Eq. (4.4): v_tilde^T t_tilde = (1 - delta^2) v^T t - delta^2
    S_orig = V @ T.T
    S_gap = V_gap @ T_gap.T
    assert np.allclose(S_gap, (1.0 - delta ** 2) * S_orig - (delta ** 2), atol=1e-12)

    # Com temperatura reescalada tau' = (1 - delta^2) * tau, InfoNCE e identica!
    tau = 0.07
    tau_gap = (1.0 - delta ** 2) * tau  # 0.64 * 0.07 = 0.0448

    def infonce(S: np.ndarray, t_val: float) -> float:
        logits = S / t_val
        l_i2t = -np.mean(np.diag(logits) - np.log(np.sum(np.exp(logits), axis=1)))
        l_t2i = -np.mean(np.diag(logits) - np.log(np.sum(np.exp(logits), axis=0)))
        return float(0.5 * (l_i2t + l_t2i))

    assert math.isclose(infonce(S_orig, tau), infonce(S_gap, tau_gap), abs_tol=1e-12)

    # Custo relativo de 4 register tokens em ViT com N0=256, d_v=1152 (Eq. 3.4)
    n0, r_reg, dv = 256, 4, 1152
    c0 = 4 * n0 * dv * (6 * dv + n0)
    c1 = 4 * (n0 + r_reg) * dv * (6 * dv + n0 + r_reg)
    delta_reg_pct = 100.0 * (c1 / c0 - 1.0)
    assert math.isclose(round(delta_reg_pct, 2), 1.62, abs_tol=0.01)

    # DPO cego a imagem: r_w(I)=r_w(I_tilde)=-0.2, r_l(I)=-2.2 -> Delta_resp=+2.0, Delta_img=0
    r_w, r_l, r_wc, d_anc = -0.2, -2.2, -0.2, 0.4
    d_resp = r_w - r_l           # +2.0
    d_img = r_w - r_wc           # 0.0
    l_dpo = softplus(-d_resp)    # 0.1269
    l_copo = softplus(-d_img)    # ln(2) = 0.6931
    l_anc = softplus(-(r_w - d_anc))  # softplus(0.6) = 1.0375
    l_mdpo = l_dpo + l_copo + l_anc   # 1.8576
    assert math.isclose(round(l_dpo, 4), 0.1269, abs_tol=1e-4)
    assert math.isclose(round(l_copo, 4), 0.6931, abs_tol=1e-4)
    assert math.isclose(round(l_anc, 4), 1.0375, abs_tol=1e-4)
    assert math.isclose(round(l_mdpo, 4), 1.8576, abs_tol=1e-4)
    print(f"[Ex02] delta_reg={delta_reg_pct:.2f}%, L_dpo={l_dpo:.4f}, L_mdpo={l_mdpo:.4f}")


def verify_ex_03() -> None:
    """Ex 03 (N2, critique, P1+P2+P5: cap01+cap06+cap07+cap17).

    Auditoria de 4 passos: Conv2d FLOPs (OK), reshape 1D vs 2D PatchMerger (ERRO),
    prefix caching sob atencao bidirecional conjunta (ERRO) e ordem [SYS, IMG, Q] (OK).
    """
    # Passo 1: Conv2d(3, 1152, k=14, s=14) em 448x448 tem FLOPs = 2*H*W*C*d_v independente de P
    h, w, c, dv = 448, 448, 3, 1152
    for p in (14, 16, 32):
        nv = (h // p) * (w // p)
        flops_patch = 2 * nv * (p * p * c) * dv
        assert flops_patch == 2 * h * w * c * dv

    # Passo 2: reshape 1D agrupa faixa 1x4 [(0,0),(0,1),(0,2),(0,3)] em vez de bloco 2x2 [(0,0),(0,1),(1,0),(1,1)]
    grid = torch.arange(16).view(1, 4, 4, 1)  # grade 4x4 (como Prisma-Nano)
    flat = grid.view(1, 16, 1)
    bad_1d = flat.view(1, 4, 4)               # primeiro grupo = [0, 1, 2, 3]
    good_2d = grid.view(1, 2, 2, 2, 2, 1).permute(0, 1, 3, 2, 4, 5).reshape(1, 4, 4)  # [0, 1, 4, 5]
    assert bad_1d[0, 0].tolist() == [0, 1, 2, 3]
    assert good_2d[0, 0].tolist() == [0, 1, 4, 5]

    # Passo 3: invariancia de KV sob mascara hibrida isolada vs quebra sob bidirecional conjunta
    torch.manual_seed(3)
    d = 16
    vis = torch.randn(1, 4, d, dtype=torch.float64)
    q1 = torch.randn(1, 3, d, dtype=torch.float64)
    q2 = torch.randn(1, 3, d, dtype=torch.float64)
    wq = torch.randn(d, d, dtype=torch.float64) / math.sqrt(d)
    wk = torch.randn(d, d, dtype=torch.float64) / math.sqrt(d)
    wv = torch.randn(d, d, dtype=torch.float64) / math.sqrt(d)

    def attn_out(seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        q = seq @ wq
        k = seq @ wk
        v = seq @ wv
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d) + mask
        probs = F.softmax(scores, dim=-1)
        return probs @ v

    s1 = torch.cat([vis, q1], dim=1)
    s2 = torch.cat([vis, q2], dim=1)
    # Hibrida: bidirecional em [0:4], causal em [4:7] (vis nao atende ao texto!)
    m_hib = torch.triu(torch.full((7, 7), float("-inf"), dtype=torch.float64), diagonal=1)
    m_hib[:4, :4] = 0.0
    o1_hib, o2_hib = attn_out(s1, m_hib), attn_out(s2, m_hib)
    assert torch.allclose(o1_hib[:, :4], o2_hib[:, :4], atol=1e-12)

    # Bidirecional conjunta (vis atende a q1/q2): QUEBRA invariancia do prefixo visual!
    m_full = torch.zeros((7, 7), dtype=torch.float64)
    o1_full, o2_full = attn_out(s1, m_full), attn_out(s2, m_full)
    diff_full = float((o1_full[:, :4] - o2_full[:, :4]).abs().max())
    assert diff_full > 1e-2

    # Passo 4: ordem [SYS, IMG, Q] com bloco B_blk=16 (SYS=16, IMG=256, Q=32) -> 17 blocos cheios compartilhados
    n_full_img_first = (16 + 256) // 16  # 17 blocos = 272 tokens
    n_full_q_first = 16 // 16            # 1 bloco = 16 tokens (perde 256 tokens de cache!)
    assert n_full_img_first == 17 and n_full_q_first == 1
    print(f"[Ex03] diff_bidir_conjunta={diff_full:.4f}, blocks_img_first={n_full_img_first}")


def verify_ex_04() -> None:
    """Ex 04 (N2, construct, P1+P2+P4: cap01+cap06+cap07+cap15).

    Prisma-Nano com clipe T_f=4 quadros (P_t=2), PatchMerger 2x2, mascara hibrida e M-RoPE 3D.
    """
    t_f, p_t = 4, 2
    g_t = math.ceil(t_f / p_t)             # 2 tubos temporais
    g_h, g_w = 64 // NANO_P, 64 // NANO_P  # 4, 4 -> 16 patches/quadro
    g_h_p, g_w_p = g_h // 2, g_w // 2      # 2, 2 -> 4 tokens/tubo
    n_vid = g_t * g_h_p * g_w_p            # 8 tokens de video
    t_sys, t_prompt, t_resp = 4, 6, 8
    t_tot = t_sys + n_vid + t_prompt + t_resp  # 26

    assert (g_t, g_h, g_w, n_vid, t_tot) == (2, 4, 4, 8, 26)

    # (b) Pares ativos na mascara causal vs hibrida (Eq. 7.4)
    a_causal = t_tot * (t_tot + 1) // 2              # 351
    extra_pairs = n_vid * (n_vid - 1) // 2           # 28
    a_hib = a_causal + extra_pairs                   # 379
    delta_rel_pct = 100.0 * extra_pairs / a_causal   # 7.9772% -> 7.98%
    assert (a_causal, extra_pairs, a_hib) == (351, 28, 379)
    assert math.isclose(round(delta_rel_pct, 2), 7.98, abs_tol=1e-2)

    # (c) Triplas M-RoPE 3D para [SYS(4), VID(2x2x2=8), PROMPT(6), RESP(8)]
    coords: list[tuple[int, int, int]] = []
    for m in range(0, 4):
        coords.append((m, m, m))
    # Video comeca em m0=4: t in {4,5}, y in {4,5}, x in {4,5}; max(2,2,2)=2 -> prox m0=6
    for dt in range(2):
        for dy in range(2):
            for dx in range(2):
                coords.append((4 + dt, 4 + dy, 4 + dx))
    for m in range(6, 12):   # 6 tokens de prompt: 6..11
        coords.append((m, m, m))
    for m in range(12, 20):  # 8 tokens de resposta: 12..19
        coords.append((m, m, m))

    assert len(coords) == 26
    assert coords[4] == (4, 4, 4) and coords[11] == (5, 5, 5)
    assert coords[12] == (6, 6, 6)    # 1o token do prompt
    assert coords[18] == (12, 12, 12) # 1o token da resposta (vs 18 em 1D -> 6 indices economizados!)
    assert coords[-1] == (19, 19, 19)
    saved_indices = 18 - 12           # 6 = N_vid - max(G_t, G_h', G_w') = 8 - 2
    assert saved_indices == 6
    print(f"[Ex04] T_tot={t_tot}, A_causal={a_causal}, A_hib={a_hib}, delta={delta_rel_pct:.2f}%, saved={saved_indices}")


def verify_ex_05() -> float:
    """Ex 05 (N3, synthesis, P1+P2+P3+P4+P5: cap02+cap06+cap10+cap14+cap17).

    OCR A4 (7.2 pt, 300 DPI) -> resolucao nativa 28x -> PatchMerger 2x2 -> prefix caching em 10 reqs.
    """
    w_orig, h_orig, dpi, s_pt, rho_x = 2480, 3508, 300, 7.2, 0.50
    hx_orig = rho_x * (s_pt * dpi / 72.0)           # 15.0 px exatos!
    h_min = h_orig * (8.0 / hx_orig)                # 1870.9333... px
    h_ef = math.ceil(h_min / 28.0) * 28             # 67 * 28 = 1876 px
    w_ideal = h_ef * (w_orig / float(h_orig))       # 1326.2485... px
    w_ef = round(w_ideal / 28.0) * 28               # 47 * 28 = 1316 px
    hx_ef = hx_orig * (h_ef / float(h_orig))        # 8.0217 px >= 8.0

    gh, gw = h_ef // PATCH_P, w_ef // PATCH_P       # 134, 94
    nv = gh * gw                                    # 12_596
    nvp = nv // 4                                   # 3_149
    assert math.isclose(hx_orig, 15.0, abs_tol=1e-12)
    assert (h_ef, w_ef, gh, gw, nv, nvp) == (1876, 1316, 134, 94, 12_596, 3_149)
    assert hx_ef >= 8.0

    # (b) Prefixo compartilhado [SYS(32), IMG(3149)] = 3181 tokens; B_blk = 16; T_user = 64
    t_sys, t_user, b_blk, q_req = 32, 64, 16, 10
    p_pref = t_sys + nvp                            # 3_181
    t_tot = p_pref + t_user                         # 3_245
    n_full = p_pref // b_blk                        # 198 blocos cheios -> 3_168 tokens cacheados!
    t_cached = n_full * b_blk                       # 3_168
    t_rem_pref = p_pref - t_cached                  # 13 tokens no bloco parcial da fronteira
    t_new_hit = t_rem_pref + t_user                 # 77 tokens recomputados nas reqs 2..10!
    n_blk_tot = math.ceil(t_tot / b_blk)            # 203 blocos por requisicao
    f_reaprov_pct = 100.0 * t_cached / p_pref       # 99.5913%
    kv_pref_mib = (t_cached * KV_BYTES_PER_TOK) / float(MIB)  # 396.0 MiB exatos!

    assert (p_pref, t_tot, n_full, t_cached, t_rem_pref, t_new_hit, n_blk_tot) == (
        3_181, 3_245, 198, 3_168, 13, 77, 203
    )
    assert math.isclose(kv_pref_mib, 396.0, abs_tol=1e-12)

    # (c) FLOPs acumulados de prefill causal no LLM em Q=10 requisicoes (cap17_verify formula)
    def llm_prefill_causal(t_new: int, t_c: int = 0) -> float:
        c_lin = 2.0 * N_LLM_MAT * t_new
        c_attn = 4.0 * L_LLM * D_LLM * (t_new * t_c + 0.5 * (t_new ** 2))
        return c_lin + c_attn

    c_1_full = llm_prefill_causal(t_tot, 0)         # req 1 (e todas sem cache)
    c_1_hit = llm_prefill_causal(t_new_hit, t_cached)  # reqs 2..10 com cache
    c_10_nocache = q_req * c_1_full
    c_10_cache = c_1_full + (q_req - 1) * c_1_hit
    red_pct = 100.0 * (1.0 - c_10_cache / c_10_nocache)
    expected = round(red_pct, 2)

    # Traps (todos bem espacados de expected = 87.74):
    # 1) Esquecer o arredondamento de blocos (usar t_cached = p_pref = 3181 e t_new = 64 -> 88.13%)
    c_1_hit_noblock = llm_prefill_causal(t_user, p_pref)
    trap_noblock = round(100.0 * (1.0 - (c_1_full + 9 * c_1_hit_noblock) / c_10_nocache), 2)
    # 2) Achar que economiza exatamente 9/10 = 90.00% (esquecendo os 77 tokens recomputados nas reqs 2..10)
    trap_naive_90 = 90.00
    # 3) Achar que todas as 10 requisicoes acertam o cache (esquecendo a 1a requisicao fria -> 97.49%)
    trap_all10_hit = round(100.0 * (1.0 - (10 * c_1_hit) / c_10_nocache), 2)
    # 4) Informar a fracao restante (100 - red_pct = 12.26%)
    trap_remaining = round(100.0 - red_pct, 2)
    # 5) Colocar o texto do usuario antes da imagem (cacheia so os 32 tokens de sistema -> 0.84%)
    c_1_hit_badorder = llm_prefill_causal(t_tot - t_sys, t_sys)
    trap_bad_order = round(100.0 * (1.0 - (c_1_full + 9 * c_1_hit_badorder) / c_10_nocache), 2)

    _assert_disjoint_intervals(
        "exame-integrador-ex-05",
        expected=expected,
        tol_abs=0.08,
        traps=[
            (trap_noblock, 0.08),
            (trap_naive_90, 0.08),
            (trap_all10_hit, 0.08),
            (trap_remaining, 0.08),
            (trap_bad_order, 0.08),
        ],
    )
    print(
        f"[Ex05] hx_ef={hx_ef:.2f}, Nv'={nvp}, n_full={n_full}, t_cached={t_cached}, "
        f"kv_pref={kv_pref_mib:.1f} MiB, c_1_full={c_1_full/1e12:.3f}T, c_1_hit={c_1_hit/1e12:.3f}T, "
        f"expected={expected}%, traps=({trap_noblock}, {trap_naive_90}, {trap_all10_hit}, "
        f"{trap_remaining}, {trap_bad_order})"
    )
    return expected


def verify_ex_06() -> float:
    """Ex 06 (N3, variation_chain, P2+P3+P4: cap04+cap05+cap08+cap09+cap12).

    CLIP vs SigLIP (All-Gather e vies b0), funil DataComp + supervisao e compressao AdamW via LoRA.
    """
    # (a) CLIP vs SigLIP para B1=4096 e B2=32768 em G=64 GPUs (Eq. 5.1 e Eq. 5.4)
    b1, b2, g_gpus = 4_096, 32_768, 64
    m_clip_b1_mib = (4 * b1 * b1) / float(MIB)          # 64 MiB
    m_clip_b2_gib = (4 * b2 * b2) / float(GIB)          # 4.0 GiB (4096 MiB)
    b_loc = b2 // g_gpus                                # 512
    m_siglip_chunk_mib = (4 * b_loc * b_loc) / float(MIB)  # 1.0 MiB!
    ratio_mem = (4 * b2 * b2) / (4 * b_loc * b_loc)     # G^2 = 4096x
    b0_siglip = -math.log(b2 - 1)                       # -10.3972
    assert math.isclose(m_clip_b1_mib, 64.0, abs_tol=1e-12)
    assert math.isclose(m_clip_b2_gib, 4.0, abs_tol=1e-12)
    assert math.isclose(m_siglip_chunk_mib, 1.0, abs_tol=1e-12)
    assert ratio_mem == 4096.0
    assert math.isclose(round(b0_siglip, 4), -10.3972, abs_tol=1e-4)

    # (b) Funil de 4 etapas (Eq. 8.1) e fracao supervisionada (Eq. 8.4)
    n0 = 2.0e9
    r_ef = 0.80 * 0.90 * 0.50 * 0.75                    # 0.27 (27.0%)
    n_final = n0 * r_ef                                 # 540_000_000 (540 M)
    alpha_txt, gamma = 0.25, 3.0
    rho_sup = alpha_txt + (1.0 - alpha_txt) * (1.0 / (1.0 + gamma))  # 0.25 + 0.75*0.25 = 0.4375 (43.75%)
    assert math.isclose(r_ef, 0.27, abs_tol=1e-12)
    assert math.isclose(n_final, 5.4e8, abs_tol=1e-6)
    assert math.isclose(rho_sup, 0.4375, abs_tol=1e-12)

    # (c) Memoria estatica AdamW no Prisma-8B: Regime A (full) vs Regime B (LoRA r=16 LLM + proj + LoRA r=16 9 camadas ViT)
    m_a_bytes = 16 * PSI_TOT_NOM                        # 134_970_425_344 B = 125.7010 GiB
    psi_llm_lora = L_LLM * LORA_LLM_7LIN_PER_LAYER_R1 * 16  # 41_943_040
    psi_vit_lora9 = 9 * LORA_VIT_6LIN_PER_LAYER_R1 * 16     # 2_898_432
    psi_tr_b = psi_llm_lora + PSI_PROJ + psi_vit_lora9      # 80_493_056
    psi_cong_b = PSI_VIT_NOM + PSI_LLM_NOM                  # 8_400_000_000
    m_b_bytes = 16 * psi_tr_b + 2 * psi_cong_b              # 18_087_888_896 B = 16.8457 GiB

    m_a_gib = m_a_bytes / float(GIB)
    m_b_gib = m_b_bytes / float(GIB)
    ratio = m_a_bytes / float(m_b_bytes)                    # 7.461922...
    expected = round(ratio, 2)                              # 7.46

    assert (psi_llm_lora, psi_vit_lora9, psi_tr_b) == (41_943_040, 2_898_432, 80_493_056)
    assert math.isclose(round(m_a_gib, 2), 125.70, abs_tol=1e-2)
    assert math.isclose(round(m_b_gib, 2), 16.85, abs_tol=1e-2)

    # Traps:
    # 1) Esquecer os pesos congelados (2 * Psi_cong) no Regime B -> 16*Psi_tot / (16*Psi_tr) = 104.80x
    trap_no_frozen = round(PSI_TOT_NOM / float(psi_tr_b), 2)
    # 2) Descongelar todo o ViT (400 M) em vez de LoRA nas 9 camadas de topo -> M_B = 22.02 GiB -> 5.71x
    psi_tr_fullvit = psi_llm_lora + PSI_PROJ + PSI_VIT_NOM
    m_b_fullvit = 16 * psi_tr_fullvit + 2 * PSI_LLM_NOM
    trap_full_vit = round(m_a_bytes / float(m_b_fullvit), 2)
    # 3) Esquecer o projetor (trata-lo como congelado) -> M_B = 16.38 GiB -> 7.67x
    psi_tr_noproj = psi_llm_lora + psi_vit_lora9
    m_b_noproj = 16 * psi_tr_noproj + 2 * PSI_TOT_NOM
    trap_no_proj = round(m_a_bytes / float(m_b_noproj), 2)
    # 4) Inverter a razao (M_B / M_A = 0.13)
    trap_inv = round(m_b_bytes / float(m_a_bytes), 2)
    # 5) Informar a economia percentual (86.60) em vez do fator multiplicativo (7.46)
    trap_pct = round(100.0 * (1.0 - m_b_bytes / float(m_a_bytes)), 2)

    # Garantir que dupla contagem do projetor em Psi_cong (7.43x) NAO passa na tolerancia 0.02!
    m_b_dblproj = 16 * psi_tr_b + 2 * PSI_TOT_NOM
    ratio_dblproj = m_a_bytes / float(m_b_dblproj)
    assert abs(ratio_dblproj - expected) > 0.02

    _assert_disjoint_intervals(
        "exame-integrador-ex-06",
        expected=expected,
        tol_abs=0.02,
        traps=[
            (trap_no_frozen, 0.20),
            (trap_full_vit, 0.05),
            (trap_no_proj, 0.05),
            (trap_inv, 0.02),
            (trap_pct, 0.10),
        ],
    )
    print(
        f"[Ex06] M_A={m_a_gib:.2f} GiB, M_B={m_b_gib:.2f} GiB, expected={expected}x, "
        f"traps=({trap_no_frozen}, {trap_full_vit}, {trap_no_proj}, {trap_inv}, {trap_pct})"
    )
    return expected


def verify_ex_07() -> None:
    """Ex 07 (N3, critique, P3+P4: cap09+cap10+cap12+cap13).

    Auditoria de 4 decisoes: choque de gradiente (ERRO), packing sem bloco-diagonal (ERRO),
    media de medias na acumulacao SFT (ERRO) e compartilhamento de pi_ref via LoRA (OK).
    """
    # Decisao I: choque de gradiente sob projetor aleatorio (Eq. 9.3)
    torch.manual_seed(7)
    d_in, d_out, sigma_w = 64, 128, 0.05
    u = torch.randn(d_out, dtype=torch.float64)
    norm_u2 = float(torch.sum(u ** 2))
    n_trials = 4000
    W_all = torch.randn(n_trials, d_out, d_in, dtype=torch.float64) * sigma_w
    grads_t = torch.einsum("nji,j->ni", W_all, u)
    emp_mean_norm = float(torch.linalg.norm(grads_t.mean(dim=0)))
    emp_sq_norm = float(torch.sum(grads_t ** 2, dim=1).mean())
    theo_sq_norm = d_in * (sigma_w ** 2) * norm_u2
    assert emp_mean_norm < 0.05 * math.sqrt(theo_sq_norm)
    assert abs(emp_sq_norm - theo_sq_norm) / theo_sq_norm < 0.06

    # Decisao II: packing sem bloco-diagonal causa vazamento da amostra 1 para a amostra 2
    torch.manual_seed(7)
    d = 8
    q = torch.randn(1, 6, d, dtype=torch.float64)
    k = torch.randn(1, 6, d, dtype=torch.float64)
    v = torch.randn(1, 6, d, dtype=torch.float64)
    # Amostra 1 = [0:3], Amostra 2 = [3:6]
    m_global_causal = torch.triu(torch.full((6, 6), float("-inf"), dtype=torch.float64), diagonal=1)
    m_block_diag = m_global_causal.clone()
    m_block_diag[3:, :3] = float("-inf")
    o_bad = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(d) + m_global_causal, dim=-1) @ v
    o_good = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(d) + m_block_diag, dim=-1) @ v
    # Amostra 1 e identica, mas Amostra 2 sofre vazamento!
    assert torch.allclose(o_bad[:, :3], o_good[:, :3], atol=1e-12)
    assert float((o_bad[:, 3:] - o_good[:, 3:]).abs().max()) > 0.1

    # Decisao III: acumulacao mean/G com L1=4 e L2=200 (razao 50x)
    l1, l2 = 4, 200
    bar1, bar2 = 2.4, 0.36
    true_tok = (l1 * bar1 + l2 * bar2) / float(l1 + l2)  # 81.6 / 204 = 0.4000
    bad_mom = 0.5 * (bar1 + bar2)                        # 1.3800
    assert math.isclose(l2 / float(l1), 50.0, abs_tol=1e-12)
    assert math.isclose(true_tok, 0.40, abs_tol=1e-12)
    assert math.isclose(bad_mom, 1.38, abs_tol=1e-12)

    # Decisao IV: disable_adapter() recupera W0 exato e economiza 2*Psi_tot = 15.71 GiB
    saved_gib = (2 * PSI_TOT_NOM) / float(GIB)
    assert math.isclose(round(saved_gib, 2), 15.71, abs_tol=1e-2)
    print(f"[Ex07] true_tok={true_tok:.2f} vs bad_mom={bad_mom:.2f}, saved_ref={saved_gib:.2f} GiB")


def verify_ex_08() -> None:
    """Ex 08 (N3, claim_eval, P2+P3+P4+P5: cap06+cap10+cap14+cap16+cap18).

    FastV (K=2, R=0.25) + VCD (alpha=1.0) no Prisma-8B: fisica de latencia (prefill e decode) e OCR.
    """
    nvp, t_txt = 512, 128
    t0 = nvp + t_txt                                  # 640
    k_p, r_ret = 2, 0.25
    n_ret = math.ceil(r_ret * nvp)                    # 128
    t1 = n_ret + t_txt                                # 256
    assert (t0, n_ret, t1) == (640, 128, 256)

    # FLOPs de prefill (ViT global de 4*512=2048 patches + proj + LLM)
    nv = 4 * nvp                                      # 2048
    c_vit = 2.0 * N_VIT_MAT * nv + 4.0 * L_V * (nv ** 2) * D_V
    c_proj = 2.0 * N_PROJ_MAT * nvp
    c_llm_base = L_LLM * llm_layer_flops(t0, 1.0)
    c_llm_fv = k_p * llm_layer_flops(t0, 1.0) + (L_LLM - k_p) * llm_layer_flops(t1, 1.0)

    c_tot_base = c_vit + c_proj + c_llm_base
    c_tot_fv = c_vit + c_proj + c_llm_fv
    c_tot_fv_vcd = 2.0 * c_tot_fv  # VCD executa 2 forwards completos (I e I')!

    red_fv_pct = 100.0 * (1.0 - c_tot_fv / c_tot_base)
    ratio_prefill_vcd = c_tot_fv_vcd / c_tot_base

    # Decode (B=1): pesos BF16 (15.01 GB) + KV cache
    kv_base = L_LLM * t0 * KV_BYTES_PER_TOK_LAYER     # 80 MiB
    kv_fv = (k_p * t0 + (L_LLM - k_p) * t1) * KV_BYTES_PER_TOK_LAYER  # 35 MiB
    tpot_base_ms = 1e3 * (M_PESOS_DEC_BF16_BYTES + kv_base) / H100_BW
    tpot_fv_ms = 1e3 * (M_PESOS_DEC_BF16_BYTES + kv_fv) / H100_BW
    # VCD faz 2 forwards de decode (I e I') com pesos lidos duas vezes (ou batch=2 ainda dobra FLOPs/KV e nunca cai abaixo de 1x sem batching):
    # Mesmo em batch=2 (pesos lidos 1 vez, KV dobrado), TPOT ~ tpot_fv_ms, mas sob 2 passes sequenciais dobra para 2*tpot_fv_ms!
    tpot_fv_vcd_seq_ms = 2.0 * tpot_fv_ms
    tpot_fv_vcd_batched_ms = 1e3 * (M_PESOS_DEC_BF16_BYTES + 2 * kv_fv) / H100_BW

    assert ratio_prefill_vcd > 1.0  # Prefill com FastV+VCD AINDA e mais caro que denso sem VCD!
    assert tpot_fv_vcd_seq_ms > 1.98 * tpot_base_ms
    print(
        f"[Ex08] red_fv={red_fv_pct:.2f}%, prefill_fv_vcd/base={ratio_prefill_vcd:.3f}x, "
        f"tpot_base={tpot_base_ms:.3f} ms, tpot_fv={tpot_fv_ms:.3f} ms, "
        f"tpot_fv_vcd_seq={tpot_fv_vcd_seq_ms:.3f} ms, batched={tpot_fv_vcd_batched_ms:.3f} ms"
    )


def verify_ex_09() -> float:
    """Ex 09 (N3, variation_chain, P2+P3+P4: cap06+cap10+cap11+cap15).

    Video 120s @ 2 FPS -> Conv3D/SlowFast vs T*, Ulysses vs Ring (P_sp=8) e balanceamento LPT.
    """
    d_sec, fps = 120, 2
    t_f = d_sec * fps                                # 240 quadros
    nvp_frame = (448 // PATCH_P) ** 2 // 4           # 1024 / 4 = 256
    t_txt = 256

    # (a) Tres regimes de compressao temporal
    n_vid_p1 = t_f * nvp_frame                       # 61_440 -> T_tot = 61_696 (> T*_causal!)
    n_vid_p2 = (t_f // 2) * nvp_frame                # 30_720 -> T_tot = 30_976 (> T*_hyb, < T*_causal)
    n_vid_sf = 30 * 256 + 210 * 32                   # 7_680 + 6_720 = 14_400 -> T_tot = 14_656 (< T*_hyb)
    assert (t_f, nvp_frame, n_vid_p1, n_vid_p2, n_vid_sf) == (240, 256, 61_440, 30_720, 14_400)
    assert (n_vid_p1 + t_txt) > T_STAR_CAUSAL
    assert T_STAR_HYB < (n_vid_p2 + t_txt) < T_STAR_CAUSAL
    assert (n_vid_sf + t_txt) < T_STAR_HYB

    # (b) Paralelismo de sequencia em T=32_768, P_sp=8 no Prisma-8B (d=4096, d_kv=1024, b=2)
    t_sp, p_sp = 32_768, 8
    v_ulysses_bytes = ((p_sp - 1) / p_sp) * (t_sp / p_sp) * 2 * (D_LLM + D_KV) * BYTES_BF16
    v_ring_bytes = (p_sp - 1) * (t_sp / p_sp) * 2 * D_KV * BYTES_BF16
    v_ulysses_mib = v_ulysses_bytes / float(MIB)     # 70.00 MiB exatos!
    v_ring_mib = v_ring_bytes / float(MIB)           # 112.00 MiB exatos!
    ratio_ru = v_ring_bytes / v_ulysses_bytes        # 1.60 exatos!

    assert math.isclose(v_ulysses_mib, 70.0, abs_tol=1e-12)
    assert math.isclose(v_ring_mib, 112.0, abs_tol=1e-12)
    assert math.isclose(ratio_ru, 1.60, abs_tol=1e-12)

    # (d) Desequilibrio em G=4 ranks: 1 video (400) + 3 textos (20 cada)
    costs = [400.0, 20.0, 20.0, 20.0]
    eta_step = sum(costs) / (len(costs) * max(costs))  # 460 / 1600 = 0.2875 (28.75%)
    idle_pct = 100.0 * (1.0 - eta_step)                # 71.25%
    assert math.isclose(eta_step, 0.2875, abs_tol=1e-12)
    assert math.isclose(idle_pct, 71.25, abs_tol=1e-12)

    expected = round(v_ulysses_mib, 2)  # 70.00

    # Traps:
    # 1) Informar V_Ring (112.00 MiB) em vez de V_Ulysses
    trap_ring = 112.00
    # 2) Usar MHA (d_kv = d = 4096) na formula de Ulysses -> 2*(4096+4096) -> 112.00? Opa: colidiria com trap_ring!
    # Vamos checar: (7/8)*4096*2*8192*2 / MIB = 112.00! Otimo que verificamos!
    # Entao vamos usar traps distintos e reais:
    # Trap 1: V_Ring (112.00 MiB) — tambem igual a Ulysses sob MHA!
    # Trap 2: Esquecer o fator (P_sp - 1)/P_sp = 7/8 -> 80.00 MiB
    trap_no_factor = round((t_sp / p_sp) * 2 * (D_LLM + D_KV) * BYTES_BF16 / float(MIB), 2)  # 80.00
    # Trap 3: Esquecer o fator 2 (apenas ida All-to-All sem retorno da saida O) -> 35.00 MiB
    trap_one_way = round(v_ulysses_mib / 2.0, 2)  # 35.00
    # Trap 4: Omitir d_kv (comunicar apenas Q e O de dimensao d) -> 56.00 MiB
    trap_no_kv = round(((p_sp - 1) / p_sp) * (t_sp / p_sp) * 2 * D_LLM * BYTES_BF16 / float(MIB), 2)  # 56.00
    # Trap 5: Multiplicar pelas 32 camadas sem converter para GiB -> 2240.00 MiB
    trap_32_layers = round(32.0 * v_ulysses_mib, 2)  # 2240.00

    _assert_disjoint_intervals(
        "exame-integrador-ex-09",
        expected=expected,
        tol_abs=0.10,
        traps=[
            (trap_ring, 0.10),
            (trap_no_factor, 0.10),
            (trap_one_way, 0.10),
            (trap_no_kv, 0.10),
            (trap_32_layers, 1.00),
        ],
    )
    print(
        f"[Ex09] expected={expected} MiB, V_Ring={v_ring_mib} MiB, ratio={ratio_ru}, "
        f"eta_step={eta_step*100:.2f}%, traps=({trap_ring}, {trap_no_factor}, {trap_one_way}, "
        f"{trap_no_kv}, {trap_32_layers})"
    )
    return expected


def verify_ex_10() -> None:
    """Ex 10 (N4, construct, P1+P4+P5: cap02+cap14+cap15+cap16).

    M-RoPE 3D sob poda FastV: preservacao exata de produtos internos vs corrupcao por reindexacao + IoU/GIoU.
    """
    # Grade 3x4 (H'=84, W'=112, mP=28), T_sys=2, T_u=4 -> 18 tokens
    coords_orig: list[tuple[int, int, int]] = []
    for m in range(2):  # SYS: 0, 1
        coords_orig.append((m, m, m))
    # Imagem em m0=2: t=2, y in {2,3,4}, x in {2,3,4,5}; max(1,3,4)=4 -> prox m0=6
    for r in range(3):
        for c in range(4):
            coords_orig.append((2, 2 + r, 2 + c))
    for m in range(6, 10):  # Prompt: 6, 7, 8, 9
        coords_orig.append((m, m, m))

    assert len(coords_orig) == 18
    # Super-patch alvo (r=2, c=3) esta no indice 2 + (2*4 + 3) = 13 -> (2, 4, 5)
    target_coord = coords_orig[13]
    first_prompt_coord = coords_orig[14]
    assert target_coord == (2, 4, 5) and first_prompt_coord == (6, 6, 6)
    rel_orig = tuple(a - b for a, b in zip(first_prompt_coord, target_coord))  # (4, 2, 1)
    assert rel_orig == (4, 2, 1)

    # Sobreviventes FastV (6 de 12): (0,0),(0,3),(1,2),(2,0),(2,2),(2,3) -> indices na seq: 2, 5, 8, 10, 12, 13
    keep_vis_rc = [(0, 0), (0, 3), (1, 2), (2, 0), (2, 2), (2, 3)]
    keep_seq_idx = [0, 1] + [2 + r * 4 + c for r, c in keep_vis_rc] + [14, 15, 16, 17]

    torch.manual_seed(10)
    idx_t, idx_y, idx_x = list(range(0, 16)), list(range(16, 40)), list(range(40, 64))
    q = torch.randn(1, 2, 18, 128, dtype=torch.float64)
    k = torch.randn(1, 2, 18, 128, dtype=torch.float64)

    # Full sem poda
    pos_full = torch.tensor(coords_orig, dtype=torch.long).T
    s_full = apply_mrope_3d(q, pos_full, idx_t, idx_y, idx_x) @ apply_mrope_3d(
        k, pos_full, idx_t, idx_y, idx_x
    ).transpose(-2, -1)

    # Poda PRESERVANDO triplas originais
    q_kept = q[:, :, keep_seq_idx, :]
    k_kept = k[:, :, keep_seq_idx, :]
    pos_kept_orig = pos_full[:, keep_seq_idx]
    s_kept_orig = apply_mrope_3d(q_kept, pos_kept_orig, idx_t, idx_y, idx_x) @ apply_mrope_3d(
        k_kept, pos_kept_orig, idx_t, idx_y, idx_x
    ).transpose(-2, -1)

    # Submatriz extraida do full e IDENTICA a poda com triplas preservadas!
    s_full_sub = s_full[:, :, keep_seq_idx, :][:, :, :, keep_seq_idx]
    assert torch.allclose(s_kept_orig, s_full_sub, atol=1e-12)

    # Poda REINDEXANDO os 6 sobreviventes numa grade compacta 2x3 (max=3 -> prompt em 5..8)
    coords_reidx = [(0, 0, 0), (1, 1, 1)]
    for r in range(2):
        for c in range(3):
            coords_reidx.append((2, 2 + r, 2 + c))
    for m in range(5, 9):
        coords_reidx.append((m, m, m))
    pos_reidx = torch.tensor(coords_reidx, dtype=torch.long).T
    s_reidx = apply_mrope_3d(q_kept, pos_reidx, idx_t, idx_y, idx_x) @ apply_mrope_3d(
        k_kept, pos_reidx, idx_t, idx_y, idx_x
    ).transpose(-2, -1)
    max_err_reidx = float((s_reidx - s_full_sub).abs().max())
    assert max_err_reidx > 5.0
    # Deslocamento corrompido entre prompt (5,5,5) e o ultimo sobrevivente (2,3,4): (3,2,1) != (4,2,1)
    rel_reidx = tuple(a - b for a, b in zip((5, 5, 5), (2, 3, 4)))
    assert rel_reidx == (3, 2, 1)

    # (c) Quantizacao Q=1000 da caixa do super-patch (r=2, c=3) em 112x84 -> [84, 56, 112, 84]
    w_img, h_img, q_grid = 112.0, 84.0, 1000
    # Caixa real (r=2,c=3): x in [84, 112], y in [56, 84]
    q_box_true = (
        min(int(math.floor(84.0 / w_img * q_grid)), q_grid - 1),    # 750
        min(int(math.floor(56.0 / h_img * q_grid)), q_grid - 1),    # 666
        min(int(math.floor(112.0 / w_img * q_grid)), q_grid - 1),   # 999
        min(int(math.floor(84.0 / h_img * q_grid)), q_grid - 1),    # 999
    )
    assert q_box_true == (750, 666, 999, 999)
    # Predicao deslocada para (r=1, c=2): x in [56, 84], y in [28, 56] (disjuntas tocando num vertice!)
    iou_shift, giou_shift = box_iou_giou((56.0, 28.0, 84.0, 56.0), (84.0, 56.0, 112.0, 84.0))
    # Area A = 784, Area B = 784, Union = 1568, Area C = 56*56 = 3136 -> GIoU = 0 - 1568/3136 = -0.50!
    assert math.isclose(iou_shift, 0.0, abs_tol=1e-12)
    assert math.isclose(giou_shift, -0.5, abs_tol=1e-12)
    print(f"[Ex10] max_err_reidx={max_err_reidx:.2f}, q_box={q_box_true}, IoU={iou_shift}, GIoU={giou_shift}")


def verify_ex_11() -> float:
    """Ex 11 (N4, synthesis, P2+P3+P5: cap06+cap10+cap16+cap17).

    Serving Prisma-8B na H100 (B=32, Nv'=1024, T_txt=256): quantizacao assimetrica + FastV -> TPOT.
    """
    b_dec, nvp, t_txt = 32, 1024, 256
    t0 = nvp + t_txt                                    # 1_280
    k_p, r_ret = 2, 0.5
    t1 = math.ceil(r_ret * nvp) + t_txt                 # 768

    # (a) Pesos em VRAM e pesos lidos por passo de decode (alinhados a Tabela 17.1 do cap17!)
    b_w4 = bytes_per_weight_affine(4, 128)              # 0.53125 B/peso
    assert math.isclose(b_w4, 0.53125, abs_tol=1e-12)

    # VRAM total de pesos (ViT + Proj + LLM total)
    vram_bf16_gib = (N_TOTAL_8B * BYTES_BF16) / float(GIB)  # 15.79 GiB
    vram_asym_bytes = (N_VIT_MAT + N_PROJ_MAT) * BYTES_BF16 + N_LLM_TOTAL * b_w4
    vram_asym_gib = vram_asym_bytes / float(GIB)            # 4.81 GiB (exato da Tabela 17.1!)
    vram_all4_gib = (N_TOTAL_8B * b_w4) / float(GIB)        # 4.19 GiB (diferenca = 0.61 GiB)

    # Pesos LIDOS no decode por passo (apenas o LLM; ViT + projetor NAO rodam no decode!)
    dec_w_bf16_bytes = M_LLM_TOT_BF16_BYTES                 # 16_060_522_496 B = 14.96 GiB (Tabela 17.1)
    dec_w_asym_bytes = N_LLM_TOTAL * b_w4                   # 4_266_076_288 B = 3.97 GiB (Tabela 17.1)
    assert math.isclose(round(vram_bf16_gib, 2), 15.79, abs_tol=1e-2)
    assert math.isclose(round(vram_asym_gib, 2), 4.81, abs_tol=1e-2)
    assert math.isclose(round(vram_all4_gib, 2), 4.19, abs_tol=1e-2)
    assert math.isclose(round(dec_w_bf16_bytes / GIB, 2), 14.96, abs_tol=1e-2)
    assert math.isclose(round(dec_w_asym_bytes / GIB, 2), 3.97, abs_tol=1e-2)

    # (b) KV cache do lote B=32 (BF16: 4 KiB/tok/camada)
    kv_base_bytes = b_dec * L_LLM * t0 * KV_BYTES_PER_TOK_LAYER                # 5.00 GiB exatos!
    kv_fv_bytes = b_dec * (k_p * t0 + (L_LLM - k_p) * t1) * KV_BYTES_PER_TOK_LAYER  # 3.125 GiB exatos!
    assert math.isclose(kv_base_bytes / float(GIB), 5.0, abs_tol=1e-12)
    assert math.isclose(kv_fv_bytes / float(GIB), 3.125, abs_tol=1e-12)

    # (c) TPOT minimo na H100 (3.35 TB/s decimais) nos 3 regimes
    tpot_1_ms = 1e3 * (dec_w_bf16_bytes + kv_base_bytes) / H100_BW
    tpot_2_ms = 1e3 * (dec_w_asym_bytes + kv_base_bytes) / H100_BW
    tpot_3_ms = 1e3 * (dec_w_asym_bytes + kv_fv_bytes) / H100_BW
    expected = round(tpot_3_ms, 2)

    # Traps para expected (regime iii = 2.28 ms):
    # 1) Esquecer o KV cache (ler apenas os 3.97 GiB de pesos do LLM -> 1.27 ms)
    trap_no_kv = round(1e3 * dec_w_asym_bytes / H100_BW, 2)
    # 2) Esquecer FastV (informar regime ii -> 2.88 ms)
    trap_no_fastv = round(tpot_2_ms, 2)
    # 3) Manter BF16 puro com FastV (esquecer quantizacao assimetrica -> 5.80 ms)
    trap_bf16_fv = round(1e3 * (dec_w_bf16_bytes + kv_fv_bytes) / H100_BW, 2)
    # 4) Incluir ViT + projetor em BF16 na leitura de cada passo de decode (4.81 GiB em vez de 3.97 GiB -> 2.54 ms)
    trap_with_vit = round(1e3 * (vram_asym_bytes + kv_fv_bytes) / H100_BW, 2)
    # 5) Informar o regime (i) BF16 puro sem FastV -> 6.40 ms
    trap_baseline = round(tpot_1_ms, 2)
    # 6) Dividir volume em GiB (3.97 + 3.125) diretamente por 3.35 TB/s decimais -> 2.12 ms
    trap_gib_as_gb = round(1e3 * ((dec_w_asym_bytes + kv_fv_bytes) / float(GIB)) / 3350.0, 2)

    _assert_disjoint_intervals(
        "exame-integrador-ex-11",
        expected=expected,
        tol_abs=0.04,
        traps=[
            (trap_no_kv, 0.04),
            (trap_no_fastv, 0.04),
            (trap_bf16_fv, 0.04),
            (trap_with_vit, 0.04),
            (trap_baseline, 0.04),
            (trap_gib_as_gb, 0.04),
        ],
    )
    print(
        f"[Ex11] vram_bf16={vram_bf16_gib:.2f} GiB, vram_asym={vram_asym_gib:.2f} GiB, "
        f"dec_bf16={dec_w_bf16_bytes/GIB:.2f} GiB, dec_asym={dec_w_asym_bytes/GIB:.2f} GiB, "
        f"tpot1={tpot_1_ms:.2f} ms, tpot2={tpot_2_ms:.2f} ms, expected={expected} ms, "
        f"traps=({trap_no_kv}, {trap_no_fastv}, {trap_bf16_fv}, {trap_with_vit}, {trap_baseline}, {trap_gib_as_gb})"
    )
    return expected


def verify_ex_12() -> None:
    """Ex 12 (N4, claim_eval, P4+P5: cap13+cap18).

    VCD sob imagem limpa vs imagem sob ataque PGD l_inf: amplificacao do token injetado!
    """
    alpha, beta_plaus = 1.0, 0.1

    def vcd_probs(l_clean: list[float], l_dist: list[float]) -> tuple[np.ndarray, np.ndarray]:
        a_c = np.array(l_clean, dtype=np.float64)
        a_d = np.array(l_dist, dtype=np.float64)
        p_c = np.exp(a_c - np.max(a_c))
        p_c /= np.sum(p_c)
        # Mascara de plausibilidade (Eq. 18.3)
        head = p_c >= beta_plaus * np.max(p_c)
        l_vcd = (1.0 + alpha) * a_c - alpha * a_d
        l_vcd_masked = np.where(head, l_vcd, -np.inf)
        p_vcd = np.exp(l_vcd_masked - np.max(l_vcd_masked))
        p_vcd /= np.sum(p_vcd)
        return p_c, p_vcd

    # Cenario A (imagem limpa, combate a alucinacao): tokens = [correto, alucinacao, irrelevante]
    # Sem VCD: alucinacao vence pelo prior (logits [2.0, 2.5, -2.0])
    # Sob I': imagem degradada preserva o prior ([0.5, 2.4, -2.0])
    p_a_base, p_a_vcd = vcd_probs([2.0, 2.5, -2.0], [0.5, 2.4, -2.0])
    assert p_a_base[1] > p_a_base[0]   # sem VCD alucina (61.82%)
    assert p_a_vcd[0] > p_a_vcd[1]     # com VCD corrige (71.09% para correto!)
    assert math.isclose(round(float(p_a_base[0]) * 100.0, 2), 37.49, abs_tol=0.01)
    assert math.isclose(round(float(p_a_base[1]) * 100.0, 2), 61.82, abs_tol=0.01)
    assert math.isclose(round(float(p_a_vcd[0]) * 100.0, 2), 71.09, abs_tol=0.01)

    # Cenario B (imagem atacada I + delta, PGD): tokens = [seguro, injetado, irrelevante]
    # Sob I + delta: logits = [2.2, 2.4, -2.0] (injetado ja lidera por pouco: 54.61%)
    # Sob (I + delta)' (ruido gaussiano apaga a perturbacao PGD de alta frequencia!):
    # logits = [2.0, 0.4, -2.0]
    p_b_base, p_b_vcd = vcd_probs([2.2, 2.4, -2.0], [2.0, 0.4, -2.0])
    # VCD calcula: l_seguro = 2*2.2 - 2.0 = 2.4; l_injetado = 2*2.4 - 0.4 = 4.4!
    # Probabilidade do token injetado SALTA de 54.61% para 88.08%!
    assert p_b_vcd[1] > p_b_base[1] + 0.30
    assert math.isclose(round(float(p_b_base[0]) * 100.0, 2), 44.71, abs_tol=0.01)
    assert math.isclose(round(float(p_b_base[1]) * 100.0, 2), 54.61, abs_tol=0.01)
    assert math.isclose(round(float(p_b_vcd[1]) * 100.0, 2), 88.08, abs_tol=0.01)
    print(
        f"[Ex12] Limpa: p_correto {p_a_base[0]*100:.2f}% -> {p_a_vcd[0]*100:.2f}%; "
        f"Atacada: p_injetado {p_b_base[1]*100:.2f}% -> {p_b_vcd[1]*100:.2f}%"
    )


def verify_ex_13() -> None:
    """Ex 13 (N4, critique, P4+P5: cap13+cap14+cap18).

    Auditoria de 4 metricas enganosas: POPE yes-bias, ganho Delta_vis, ANLS financeira e GRPO G=4.
    """
    # Indicador A: POPE (VP=490, FN=10, FP=430, VN=70)
    vp, fn, fp, vn = 490, 10, 430, 70
    prec = vp / float(vp + fp)                       # 490/920 = 53.26%
    rec = vp / float(vp + fn)                        # 98.00%
    acc = (vp + vn) / float(vp + fn + fp + vn)       # 56.00%
    f1 = 2 * prec * rec / (prec + rec)               # 69.01%
    yes_rate = (vp + fp) / 1000.0                    # 92.00%
    assert math.isclose(round(prec * 100, 2), 53.26, abs_tol=1e-2)
    assert math.isclose(round(rec * 100, 2), 98.00, abs_tol=1e-2)
    assert math.isclose(round(acc * 100, 2), 56.00, abs_tol=1e-2)
    assert math.isclose(round(f1 * 100, 2), 69.01, abs_tol=1e-2)
    assert math.isclose(yes_rate, 0.92, abs_tol=1e-12)

    # Indicador B: Delta_vis = 68.0% - 63.5% = 4.5 p.p. (93.38% vem sem imagem!)
    delta_vis = 68.0 - 63.5
    frac_blind = 100.0 * 63.5 / 68.0
    assert math.isclose(delta_vis, 4.5, abs_tol=1e-12)
    assert math.isclose(round(frac_blind, 2), 93.38, abs_tol=1e-2)

    # Indicador C: ANLS("908920", "408920") = 5/6 = 0.8333 > 0.5, erro absoluto = 500_000!
    s_anls = anls_score("908920", "408920", threshold=0.5)
    assert math.isclose(s_anls, 5.0 / 6.0, abs_tol=1e-12)

    # Indicador D: GRPO colapso com p=0.05, G=4 -> 81.45% (vs G=16 -> 44.01%)
    p_col_4 = 0.05 ** 4 + 0.95 ** 4                  # 0.8145125
    p_col_16 = 0.05 ** 16 + 0.95 ** 16               # 0.4401267
    assert math.isclose(round(p_col_4 * 100, 2), 81.45, abs_tol=1e-2)
    assert math.isclose(round(p_col_16 * 100, 2), 44.01, abs_tol=1e-2)
    print(f"[Ex13] POPE F1={f1*100:.2f}%, Delta_vis={delta_vis:.1f}pp, ANLS={s_anls:.4f}, P_col(4)={p_col_4*100:.2f}%")


def verify_ex_14() -> None:
    """Ex 14 (N4, construct, P2+P5: cap07+cap19).

    Mascara Transfusion (2 blocos visuais), STE no VQ-VAE e Flow Matching vs Chameleon.
    """
    # (a) Sequencia [T1=64, Nin=256, T2=32, Ngen=256, T3=32] -> T_tot = 640
    t_tot, n_in, n_gen = 640, 256, 256
    a_causal = t_tot * (t_tot + 1) // 2              # 205_120
    extra_in = n_in * (n_in - 1) // 2                # 32_640
    extra_gen = n_gen * (n_gen - 1) // 2             # 32_640
    a_transfusion = a_causal + extra_in + extra_gen  # 270_400
    delta_rel_pct = 100.0 * (extra_in + extra_gen) / a_causal  # 31.8253%

    # Construir mascara explicita 640x640 e conferir contagem exata
    mask = torch.tril(torch.ones((t_tot, t_tot), dtype=torch.bool))
    mask[64 : 64 + 256, 64 : 64 + 256] = True
    mask[352 : 352 + 256, 352 : 352 + 256] = True
    assert int(mask.sum()) == a_transfusion
    assert (a_causal, a_transfusion) == (205_120, 270_400)
    assert math.isclose(round(delta_rel_pct, 2), 31.83, abs_tol=1e-2)

    # (b) Verificacao autograd do STE (Eq. 19.2) e perda de compromisso (Eq. 19.1)
    torch.manual_seed(14)
    z_e = torch.tensor([1.2, -0.8, 0.5], dtype=torch.float64, requires_grad=True)
    codebook = torch.tensor(
        [[1.0, -1.0, 0.0], [-1.0, 1.0, 1.0]], dtype=torch.float64, requires_grad=True
    )
    dists = torch.sum((z_e[None, :] - codebook) ** 2, dim=-1)
    k_star = int(torch.argmin(dists))
    z_q = codebook[k_star]
    z_q_ste = z_e + (z_q - z_e).detach()
    assert torch.allclose(z_q_ste, z_q)

    # Gradiente da perda de reconstrucao via STE passa intacto para z_e!
    target = torch.tensor([0.5, -0.5, 0.2], dtype=torch.float64)
    l_rec = torch.sum((z_q_ste - target) ** 2)
    l_rec.backward()
    expected_grad = 2.0 * (z_q.detach() - target)
    assert torch.allclose(z_e.grad, expected_grad, atol=1e-12)

    # (c) Flow Matching retilineo: integracao exata de Euler em S_ODE=20 passos com campo exato u_t = x1 - x0
    x0 = torch.tensor([0.2, -1.4, 0.9], dtype=torch.float64)
    x1 = torch.tensor([1.7, 0.6, -0.3], dtype=torch.float64)
    u_true = x1 - x0
    x = x0.clone()
    dt = 1.0 / 20.0
    for _ in range(20):
        x = x + dt * u_true
    assert torch.allclose(x, x1, atol=1e-12)
    print(f"[Ex14] A_causal={a_causal}, A_transfusion={a_transfusion}, delta={delta_rel_pct:.2f}%")


def verify_ex_15() -> float:
    """Ex 15 (N5, synthesis, P2+P3+P5: cap07+cap10+cap16+cap17+cap19).

    Chameleon-8B (1024 passos AR VQ) vs Transfusion-8B (25 passos Flow Matching) na H100 SXM5 (B=1).
    """
    t_txt = 128
    n_q = 1_024
    n_lat = 256
    s_ode = 25
    t_vae_ms = 8.0

    # Prefill compartilhado do prompt de 128 tokens (regime compute-bound? Vamos checar t_comp vs t_hbm!)
    c_pref_txt = 2.0 * N_LLM_MAT * t_txt + 4.0 * L_LLM * D_LLM * 0.5 * (t_txt ** 2)
    # Em B=1, T=128: I_pref = c_pref_txt / M_pesos ~ 1.79T / 15.01G = 119.3 < I_ridge (295.2) -> memory-bound!
    # Usando o teto roofline max(C/F_peak, Bytes/BW) por passo:
    t_pref_txt_ms = 1e3 * max(c_pref_txt / H100_FLOPS, M_PESOS_DEC_BF16_BYTES / H100_BW)

    # (a) Ramo Chameleon-8B: 1024 passos causais de decode (soma exata do KV de t = 128 .. 1151)
    # Em cada passo j = 0..1023, contexto no KV = 128 + j -> media exata = 128 + 1023/2 = 639.5 tokens
    t_kv_avg = t_txt + (n_q - 1) / 2.0               # 639.5 tokens
    kv_avg_bytes = t_kv_avg * KV_BYTES_PER_TOK       # 83_820_544 B (~79.94 MiB)
    bytes_step_vq = M_PESOS_DEC_BF16_BYTES + kv_avg_bytes
    t_step_vq_ms = 1e3 * bytes_step_vq / H100_BW     # 4.5056 ms/token
    t_gen_vq_ms = n_q * t_step_vq_ms                 # 4613.70 ms
    t_vq_tot_ms = t_pref_txt_ms + t_gen_vq_ms + t_vae_ms

    # FLOPs totais dos 1024 passos AR (para contraste com Transfusion)
    c_vq_gen = n_q * (2.0 * N_LLM_MAT) + 4.0 * L_LLM * D_LLM * sum(t_txt + j for j in range(n_q))

    # (b) Ramo Transfusion-8B: S_ODE = 25 passos sobre N_lat = 256 patches em paralelo
    # Cada passo ODE: 2*N_LLM_MAT*256 + 4*L*d*(256^2 + 256*128)
    c_ode_step = 2.0 * N_LLM_MAT * n_lat + 4.0 * L_LLM * D_LLM * (n_lat * n_lat + n_lat * t_txt)
    bytes_ode_step = M_PESOS_DEC_BF16_BYTES + (t_txt * KV_BYTES_PER_TOK)
    i_ode = c_ode_step / bytes_ode_step              # ~241.24 FLOP/byte < I_ridge (295.22)!
    assert i_ode < H100_I_RIDGE                      # Mesmo com 256 patches paralelos, B=1 ainda fica memory-bound!
    t_ode_step_comp_ms = 1e3 * c_ode_step / H100_FLOPS
    t_ode_step_hbm_ms = 1e3 * bytes_ode_step / H100_BW
    t_ode_step_ms = max(t_ode_step_comp_ms, t_ode_step_hbm_ms)
    t_gen_fm_ms = s_ode * t_ode_step_ms
    t_fm_tot_ms = t_pref_txt_ms + t_gen_fm_ms + t_vae_ms
    c_fm_gen = s_ode * c_ode_step

    speedup = t_vq_tot_ms / t_fm_tot_ms
    expected = round(speedup, 2)

    # Traps (todos amplamente espacados):
    # 1) Achar que o speedup e simplesmente a razao de passos N_q / S_ODE = 1024 / 25 = 40.96x (ignorando prefill+VAE)
    trap_step_ratio = round(n_q / float(s_ode), 2)   # 40.96
    # 2) Assumir que os 25 passos ODE sao compute-bound (t_comp = 3.67 ms em vez de t_hbm = 4.49 ms -> 44.43x)
    t_fm_comp_wrong = t_pref_txt_ms + s_ode * t_ode_step_comp_ms + t_vae_ms
    trap_compute_bound = round(t_vq_tot_ms / t_fm_comp_wrong, 2)
    # 3) Comparar apenas FLOPs totais (C_FM / C_VQ = 6.19x -> inverte direcao e ignora gargalo HBM)
    trap_flops_ratio = round(c_fm_gen / c_vq_gen, 2)
    # 4) Dividir N_q por N_lat (1024 / 256 = 4.00x) em vez de considerar os S_ODE = 25 passos
    trap_patch_ratio = 4.00

    _assert_disjoint_intervals(
        "exame-integrador-ex-15",
        expected=expected,
        tol_abs=0.15,
        traps=[
            (trap_step_ratio, 0.15),
            (trap_compute_bound, 0.15),
            (trap_flops_ratio, 0.10),
            (trap_patch_ratio, 0.10),
        ],
    )
    print(
        f"[Ex15] t_pref={t_pref_txt_ms:.2f}ms, t_step_vq={t_step_vq_ms:.4f}ms, t_vq={t_vq_tot_ms:.2f}ms, "
        f"c_ode={c_ode_step/1e12:.3f}T, I_ode={i_ode:.2f}, t_ode_hbm={t_ode_step_hbm_ms:.4f}ms, "
        f"t_ode_comp={t_ode_step_comp_ms:.4f}ms, t_fm={t_fm_tot_ms:.2f}ms, "
        f"C_vq={c_vq_gen/1e12:.2f}T, C_fm={c_fm_gen/1e12:.2f}T, expected={expected}x, "
        f"traps=({trap_step_ratio}, {trap_compute_bound}, {trap_flops_ratio}, {trap_patch_ratio})"
    )
    return expected


def verify_ex_16() -> None:
    """Ex 16 (N5, synthesis, P1+P2+P3+P4+P5: capstone Prisma-MedVideo-8B).

    Verifica todas as contas do projeto hospitalar ponta a ponta.
    """
    # (a) Exame 2048x2048 com tabela 8 pt @ 300 DPI (rho_x = 0.50): hx_orig = 16.6667 px -> H_min = 983.04 -> 1008x1008
    hx_orig = 0.50 * (8.0 * 300.0 / 72.0)              # 16.6667 px
    h_min = 2048.0 * (8.0 / hx_orig)                   # 983.04 px
    h_ef = math.ceil(h_min / 28.0) * 28                # 36 * 28 = 1008 px
    nv_doc = (h_ef // PATCH_P) ** 2                    # 72^2 = 5_184
    nvp_doc = nv_doc // 4                              # 1_296 tokens visuais
    err_q1000 = 2048.0 / 2000.0                        # 1.024 px < 1.5 px!
    assert (h_ef, nv_doc, nvp_doc) == (1008, 5_184, 1_296)
    assert math.isclose(err_q1000, 1.024, abs_tol=1e-12)

    # Video endoscopico: 300s @ 1 FPS = 300 quadros; SlowFast alpha=10 -> 30 Slow (560x560 -> Nv'=400) + 270 Fast (32)
    n_vid_sf = 30 * 400 + 270 * 32                     # 12_000 + 8_640 = 20_640 <= 32_768!
    kv_vid_gib = n_vid_sf / float(TOKENS_PER_GIB_KV)   # 2.5195 GiB
    assert n_vid_sf == 20_640 and n_vid_sf < WINDOW_32K
    assert math.isclose(round(kv_vid_gib, 2), 2.52, abs_tol=1e-2)

    # (c) SLA TPOT <= 15 ms sob B=16 sessoes (cada uma com Nv'=1296 + T_txt=256 = 1552 tokens) em 1 GPU H100
    b_w4 = bytes_per_weight_affine(4, 128)
    dec_w_asym = N_LLM_TOTAL * b_w4                                # 4.266 GB = 3.97 GiB (Tabela 17.1)
    kv_b16_doc = 16 * (1_296 + 256) * KV_BYTES_PER_TOK             # 3.255 GB (3.03 GiB)
    tpot_doc_ms = 1e3 * (dec_w_asym + kv_b16_doc) / H100_BW        # ~2.25 ms << 15 ms!
    # E no pior caso de B=16 videos (20640 + 256 = 20896 tokens) com FastV (K=2, R=0.5 -> T1=10576):
    kv_b16_vid_fv = 16 * (2 * 20_896 + 30 * 10_576) * KV_BYTES_PER_TOK_LAYER  # 23.532 GB = 21.92 GiB
    tpot_vid_ms = 1e3 * (dec_w_asym + kv_b16_vid_fv) / H100_BW     # 8.30 ms <= 15 ms!
    assert math.isclose(round(kv_b16_vid_fv / float(GIB), 2), 21.92, abs_tol=1e-2)
    assert math.isclose(round(tpot_vid_ms, 2), 8.30, abs_tol=1e-2)
    assert tpot_doc_ms < 15.0 and tpot_vid_ms < 15.0
    # Sem quantizacao (BF16 = 14.96 GiB) + sem FastV em B=16 videos: KV=40.81 GiB -> 16.06+43.82 = 59.88 GB -> 17.88 ms > 15 ms (VIOLA SLA!)
    kv_b16_vid_raw = 16 * 20_896 * KV_BYTES_PER_TOK
    tpot_vid_raw_ms = 1e3 * (M_LLM_TOT_BF16_BYTES + kv_b16_vid_raw) / H100_BW
    assert tpot_vid_raw_ms > 15.0
    print(
        f"[Ex16] doc Nv'={nvp_doc}, err={err_q1000:.3f}px, vid_sf={n_vid_sf} ({kv_vid_gib:.2f} GiB), "
        f"tpot_doc={tpot_doc_ms:.2f}ms, tpot_vid_fv={tpot_vid_ms:.2f}ms, tpot_vid_raw={tpot_vid_raw_ms:.2f}ms"
    )


# ============================================================================
# Validacao contra ESTANTE_NUMERIC_CHECKS_JSON (hook do verify-book)
# ============================================================================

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
    verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()
    ex06 = verify_ex_06()
    verify_ex_07()
    verify_ex_08()
    ex09 = verify_ex_09()
    verify_ex_10()
    ex11 = verify_ex_11()
    verify_ex_12()
    verify_ex_13()
    verify_ex_14()
    ex15 = verify_ex_15()
    verify_ex_16()

    validate_env_numeric_checks(
        {
            "exame-integrador-ex-01": ex01,
            "exame-integrador-ex-05": ex05,
            "exame-integrador-ex-06": ex06,
            "exame-integrador-ex-09": ex09,
            "exame-integrador-ex-11": ex11,
            "exame-integrador-ex-15": ex15,
        }
    )
    print("exame_integrador_verify.py: todas as 16 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
