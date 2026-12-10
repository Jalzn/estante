from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# Constantes congeladas do Prisma-8B e H100 (SPEC.md, cap10, cap16-cap19)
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
VOCAB_V = 128_256

# Pesos matriciais ativos (cap10 Tabela 10.1 e cap17 Tabela 17.1)
N_VIT_PATCH = PATCH_P * PATCH_P * CHANS_C * D_V
N_VIT_BLOCKS = L_V * (4 * D_V * D_V + 2 * D_V * D_FF_V)
N_VIT_MAT = N_VIT_PATCH + N_VIT_BLOCKS  # 411_747_840
N_PROJ_MAT = 4 * D_V * D_LLM + D_LLM * D_LLM  # 35_651_584
N_LLM_MAT_PER_LAYER = (
    2 * D_LLM * D_LLM + 2 * D_LLM * D_KV + 3 * D_LLM * D_FF_LLM
)  # 218_103_808
N_LLM_MAT = L_LLM * N_LLM_MAT_PER_LAYER  # 6_979_321_856

# Pesos completos do Prisma-8B (cap17 Tabela 17.1)
N_LLM_NON_MAT = 2 * VOCAB_V * D_LLM + (2 * L_LLM + 1) * D_LLM  # 1_050_939_392
N_LLM_TOTAL = N_LLM_MAT + N_LLM_NON_MAT  # 8_030_261_248
N_VIT_TOTAL = N_VIT_MAT
N_PROJ_TOTAL = N_PROJ_MAT
N_PRISMA8B_TOTAL = N_VIT_TOTAL + N_PROJ_TOTAL + N_LLM_TOTAL  # 8_477_660_672

# Pesos ativos lidos no decode em cap16 (7,505B -> 15,010 GB) vs todos os pesos LLM em cap17 (8,030B -> 14,9575 GiB)
N_DEC_ACTIVE_CAP16 = N_LLM_MAT + VOCAB_V * D_LLM + (2 * L_LLM + 1) * D_LLM  # 7_504_966_656
M_DEC_CAP16_GB = (2 * N_DEC_ACTIVE_CAP16) / 1e9  # 15.009933... GB

# Hardware H100 SXM5 (cap16, cap17 e vlm-inference-pruning-lab.tsx)
H100_BF16_TFLOPS = 989.0
H100_HBM_TBPS = 3.35
H100_VRAM_GIB = 80.0

# KV cache do Prisma-8B em BF16
KV_KIB_PER_TOKEN_LAYER = 4  # 2 * 8 * 128 * 2 B = 4096 B = 4 KiB
KV_KIB_PER_TOKEN_TOTAL = L_LLM * KV_KIB_PER_TOKEN_LAYER  # 128 KiB
KV_BYTES_PER_TOKEN = KV_KIB_PER_TOKEN_TOTAL * 1024  # 131_072 B
TOKENS_PER_GIB_KV = (1024 ** 3) // KV_BYTES_PER_TOKEN  # 8_192

# Constante de pesos BF16 do widget vlm-inference-pruning-lab.tsx (8.030.261.248 pesos LLM BF16 = 14,9575 GiB = 16,0605 GB)
WIDGET_PRISMA_8B_WEIGHTS_GIB = (N_LLM_TOTAL * 2.0) / float(1024 ** 3)  # 14.9575267... GiB

KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3


# ============================================================================
# Funcoes auxiliares compartilhadas (cap16-cap19 e vlm-inference-pruning-lab)
# ============================================================================

def prisma8b_layer_prefill_flops(seq_len: int, eta_mask: float = 1.0) -> float:
    """FLOPs de prefill em 1 camada do Prisma-8B para 1 sequencia de comprimento seq_len."""
    linear_flops = 2.0 * N_LLM_MAT_PER_LAYER * seq_len
    attn_flops = 4.0 * eta_mask * seq_len * seq_len * D_LLM
    return linear_flops + attn_flops


def compute_inference_pruning(
    visual_tokens: int,
    text_tokens: int,
    prune_layer_k: int,
    retain_ratio: float,
    batch_size: int,
) -> dict[str, float]:
    """Espelho exato de computeInferencePruning em vlm-inference-pruning-lab.tsx."""
    nv = max(256, min(4096, round(visual_tokens)))
    ntxt = max(64, min(1024, round(text_tokens)))
    k = max(1, min(16, round(prune_layer_k)))
    r = max(0.1, min(1.0, float(retain_ratio)))
    b = max(1, min(32, round(batch_size)))

    kept_vis = nv if r >= 1.0 - 1e-9 else min(nv, math.ceil(r * nv))
    pruned_vis = nv - kept_vis

    seq_before = nv + ntxt
    seq_after = kept_vis + ntxt

    flops_before = prisma8b_layer_prefill_flops(seq_before, eta_mask=1.0)
    flops_after = prisma8b_layer_prefill_flops(seq_after, eta_mask=1.0)
    rem_layers = L_LLM - k

    base_flops = b * L_LLM * flops_before
    fastv_flops = b * (k * flops_before + rem_layers * flops_after)

    base_tflops = base_flops / 1e12
    fastv_tflops = fastv_flops / 1e12
    flops_red = 1.0 - fastv_flops / base_flops
    speedup = base_flops / fastv_flops

    base_kv_kib = b * L_LLM * seq_before * KV_KIB_PER_TOKEN_LAYER
    fastv_kv_kib = b * (k * seq_before + rem_layers * seq_after) * KV_KIB_PER_TOKEN_LAYER
    base_kv_mib = base_kv_kib / 1024.0
    base_kv_gib = base_kv_mib / 1024.0
    fastv_kv_mib = fastv_kv_kib / 1024.0
    fastv_kv_gib = fastv_kv_mib / 1024.0
    kv_red = 1.0 - fastv_kv_kib / float(base_kv_kib)

    base_ttft_ms = (base_tflops / H100_BF16_TFLOPS) * 1000.0
    fastv_ttft_ms = (fastv_tflops / H100_BF16_TFLOPS) * 1000.0

    weights_bytes = WIDGET_PRISMA_8B_WEIGHTS_GIB * GIB
    base_kv_bytes = base_kv_kib * KIB
    fastv_kv_bytes = fastv_kv_kib * KIB
    hbm_bytes_per_ms = (H100_HBM_TBPS * 1e12) / 1000.0

    base_tpot_ms = (weights_bytes + base_kv_bytes) / hbm_bytes_per_ms
    fastv_tpot_ms = (weights_bytes + fastv_kv_bytes) / hbm_bytes_per_ms
    kv_bw_share = fastv_kv_bytes / (weights_bytes + fastv_kv_bytes)

    alpha_k = 0.28 + 0.22 / float(k)
    eff_r = kept_vis / float(nv)
    attn_ret = 1.0 if eff_r >= 1.0 - 1e-9 else (eff_r ** alpha_k)

    return {
        "kept_vis": float(kept_vis),
        "pruned_vis": float(pruned_vis),
        "seq_before": float(seq_before),
        "seq_after": float(seq_after),
        "base_tflops": base_tflops,
        "fastv_tflops": fastv_tflops,
        "flops_red": flops_red,
        "speedup": speedup,
        "base_kv_mib": base_kv_mib,
        "base_kv_gib": base_kv_gib,
        "fastv_kv_mib": fastv_kv_mib,
        "fastv_kv_gib": fastv_kv_gib,
        "kv_red": kv_red,
        "base_ttft_ms": base_ttft_ms,
        "fastv_ttft_ms": fastv_ttft_ms,
        "base_tpot_ms": base_tpot_ms,
        "fastv_tpot_ms": fastv_tpot_ms,
        "kv_bw_share": kv_bw_share,
        "attn_ret": attn_ret,
    }


def vit_forward_flops_single(n_v: int) -> float:
    return float(2 * n_v * N_VIT_MAT + 4 * L_V * (n_v * n_v) * D_V)


def b_eff_group(bits: int, group_size: int) -> float:
    """Bytes efetivos por peso na quantizacao afim por grupo (cap17 Eq. 17.3)."""
    return (bits + 32.0 / float(group_size)) / 8.0


def quant_weights_gib(b_vit: float, b_proj: float, b_llm: float) -> dict[str, float]:
    m_vit = (N_VIT_TOTAL * b_vit) / float(GIB)
    m_proj = (N_PROJ_TOTAL * b_proj) / float(GIB)
    m_llm = (N_LLM_TOTAL * b_llm) / float(GIB)
    return {
        "vit": m_vit,
        "proj": m_proj,
        "llm": m_llm,
        "total": m_vit + m_proj + m_llm,
    }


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
# Verificacoes dos 14 exercicios da Pratica V
# ============================================================================

def verify_ex_01() -> float:
    """Ex 1: Paginacao PagedAttention, FastV (K=2, R=50%) em lote B=8 e prefix caching."""
    nv, ntxt, b_blk = 1536, 192, 16
    t0 = nv + ntxt  # 1728
    assert t0 == 1728
    n_blk_0 = math.ceil(t0 / b_blk)  # 108
    f_int_0 = (n_blk_0 * b_blk - t0) / float(n_blk_0 * b_blk)
    kv_base_1_mib = (t0 * KV_KIB_PER_TOKEN_TOTAL) / 1024.0  # 216.0 MiB
    assert (n_blk_0, f_int_0, kv_base_1_mib) == (108, 0.0, 216.0)

    # (b) FastV K=2, R=0.5 em B=8
    k, r, bsz = 2, 0.5, 8
    nv_ret = math.ceil(r * nv)  # 768
    t1 = nv_ret + ntxt  # 960
    n_blk_1 = math.ceil(t1 / b_blk)  # 60
    assert (nv_ret, t1, n_blk_1) == (768, 960, 60)
    kv_1_mib = ((k * t0 + (L_LLM - k) * t1) * KV_KIB_PER_TOKEN_LAYER) / 1024.0  # 126.0 MiB
    expected = round(bsz * kv_1_mib, 2)  # 1008.0 MiB
    assert math.isclose(kv_1_mib, 126.0, abs_tol=1e-12)
    assert math.isclose(expected, 1008.0, abs_tol=1e-12)

    # (c) M=4 perguntas distintas (T_q=64), sem poda, prefix caching causal
    m_turns, t_q = 4, 64
    t_turn = nv + t_q  # 1600
    n_full_vis = nv // b_blk  # 96 paginas exatas
    p_hit = n_full_vis * b_blk  # 1536
    hit_rate = ((m_turns - 1) * p_hit) / float(m_turns * t_turn)  # 4608 / 6400 = 0.72
    assert (t_turn, n_full_vis, p_hit) == (1600, 96, 1536)
    assert math.isclose(hit_rate, 0.72, abs_tol=1e-12)

    # Traps para expected = 1008.0 MiB
    trap_base = round(bsz * kv_base_1_mib, 2)  # 1728.0 (sem poda)
    trap_all32 = round(bsz * (L_LLM * t1 * KV_KIB_PER_TOKEN_LAYER) / 1024.0, 2)  # 960.0 (podou L1..L2)
    trap_k4 = round(bsz * ((4 * t0 + 28 * t1) * KV_KIB_PER_TOKEN_LAYER) / 1024.0, 2)  # 1056.0 (K=4)
    trap_prune_txt = round(bsz * ((k * t0 + 30 * (t0 // 2)) * KV_KIB_PER_TOKEN_LAYER) / 1024.0, 2)  # 918.0 (podou texto tb)
    trap_b1 = round(kv_1_mib, 2)  # 126.0 (esqueceu B=8)
    assert (trap_base, trap_all32, trap_k4, trap_prune_txt, trap_b1) == (
        1728.0,
        960.0,
        1056.0,
        918.0,
        126.0,
    )
    _assert_disjoint_intervals(
        "pratica-parte-05-ex-01",
        expected=expected,
        tol_abs=0.5,
        traps=[
            (trap_base, 1.0),
            (trap_all32, 1.0),
            (trap_k4, 1.0),
            (trap_prune_txt, 1.0),
            (trap_b1, 1.0),
        ],
    )
    return expected


def verify_ex_02() -> float:
    """Ex 2: Cadeia de variacao no vlm-inference-pruning-lab (3 presets + B=32)."""
    # (a) Sem poda (linha de base): Nv'=1024, T_txt=256, K=2, R=1.0, B=4
    p_base = compute_inference_pruning(1024, 256, 2, 1.0, 4)
    assert math.isclose(round(p_base["base_tflops"], 2), 74.90, abs_tol=1e-9)
    assert math.isclose(round(p_base["base_ttft_ms"], 2), 75.74, abs_tol=1e-9)
    assert math.isclose(p_base["base_kv_mib"], 640.0, abs_tol=1e-12)
    assert math.isclose(round(p_base["base_tpot_ms"], 2), 4.99, abs_tol=1e-9)

    # (b) FastV padrao (K = 2, R = 50%): Nv'=1024, T_txt=256, K=2, R=0.5, B=4
    p_std = compute_inference_pruning(1024, 256, 2, 0.5, 4)
    assert math.isclose(round(p_std["fastv_tflops"], 2), 46.04, abs_tol=1e-9)
    assert math.isclose(round(p_std["flops_red"] * 100.0, 2), 38.53, abs_tol=1e-9)
    assert math.isclose(round(p_std["speedup"], 2), 1.63, abs_tol=1e-9)
    assert math.isclose(p_std["fastv_kv_mib"], 400.0, abs_tol=1e-12)
    assert math.isclose(round(p_std["kv_red"] * 100.0, 2), 37.50, abs_tol=1e-9)
    assert math.isclose(round(p_std["attn_ret"] * 100.0, 1), 76.3, abs_tol=1e-9)
    assert math.isclose(round(p_std["fastv_tpot_ms"], 2), 4.92, abs_tol=1e-9)

    # (c) Poda agressiva 4K (K = 2, R = 25%): Nv'=4096, T_txt=256, K=2, R=0.25, B=4
    p_4k = compute_inference_pruning(4096, 256, 2, 0.25, 4)
    expected = round(p_4k["fastv_ttft_ms"], 2)  # 88.87 ms
    assert math.isclose(round(p_4k["base_tflops"], 2), 282.71, abs_tol=1e-9)
    assert math.isclose(round(p_4k["fastv_tflops"], 2), 87.89, abs_tol=1e-9)
    assert math.isclose(round(p_4k["base_ttft_ms"], 2), 285.86, abs_tol=1e-9)
    assert math.isclose(expected, 88.87, abs_tol=1e-9)
    assert math.isclose(round(p_4k["flops_red"] * 100.0, 2), 68.91, abs_tol=1e-9)
    assert math.isclose(round(p_4k["speedup"], 2), 3.22, abs_tol=1e-9)
    assert math.isclose(round(p_4k["attn_ret"] * 100.0, 1), 58.2, abs_tol=1e-9)
    assert math.isclose(round(p_4k["base_tpot_ms"], 2), 5.48, abs_tol=1e-9)
    assert math.isclose(round(p_4k["fastv_tpot_ms"], 2), 5.02, abs_tol=1e-9)
    assert math.isclose(
        round((1.0 - p_4k["fastv_tpot_ms"] / p_4k["base_tpot_ms"]) * 100.0, 2),
        8.23,
        abs_tol=1e-9,
    )

    # (d) Subir B=4 -> B=32 em Poda agressiva 4K
    p_4k_b32 = compute_inference_pruning(4096, 256, 2, 0.25, 32)
    assert math.isclose(round(p_4k_b32["base_kv_gib"], 2), 17.00, abs_tol=1e-9)
    assert math.isclose(round(p_4k_b32["fastv_kv_gib"], 2), 5.75, abs_tol=1e-9)
    assert math.isclose(round(p_4k_b32["base_tpot_ms"], 2), 10.24, abs_tol=1e-9)
    assert math.isclose(round(p_4k_b32["fastv_tpot_ms"], 2), 6.64, abs_tol=1e-9)
    assert math.isclose(round(p_4k_b32["kv_bw_share"] * 100.0, 1), 27.8, abs_tol=1e-9)

    # Traps para expected = 88.87 ms
    trap_base_4k = round(p_4k["base_ttft_ms"], 2)  # 285.86 (sem poda)
    trap_b1 = round(p_4k["fastv_ttft_ms"] / 4.0, 2)  # 22.22 (esqueceu B=4)
    trap_std_ttft = round(p_std["fastv_ttft_ms"], 2)  # 46.55 (usou FastV padrao Nv'=1024)
    trap_no_quad = round(
        (4 * (2 * 2 * N_LLM_MAT_PER_LAYER * 4352 + 30 * 2 * N_LLM_MAT_PER_LAYER * 1280) / 1e12)
        / H100_BF16_TFLOPS
        * 1000.0,
        2,
    )  # 83.10 (omitiu termo quadratico 4*T^2*d)
    trap_all32_pruned = round(
        (4 * L_LLM * prisma8b_layer_prefill_flops(1280) / 1e12) / H100_BF16_TFLOPS * 1000.0,
        2,
    )  # 75.74 (esqueceu manter T0 nas K=2 camadas)
    assert (trap_base_4k, trap_b1, trap_std_ttft, trap_no_quad, trap_all32_pruned) == (
        285.86,
        22.22,
        46.55,
        83.10,
        75.74,
    )
    _assert_disjoint_intervals(
        "pratica-parte-05-ex-02",
        expected=expected,
        tol_abs=0.25,
        traps=[
            (trap_base_4k, 0.50),
            (trap_b1, 0.25),
            (trap_std_ttft, 0.25),
            (trap_no_quad, 0.25),
            (trap_all32_pruned, 0.25),
        ],
    )
    return expected


def verify_ex_03() -> float:
    """Ex 3: ToMe no ViT do Prisma-8B, volume RDMA em EPD e atencao proporcional."""
    n_v, r = 1296, 32
    n_out = n_v - L_V * r  # 1296 - 864 = 432
    s_bar = n_v / float(n_out)  # 3.0
    v_base_mib = (n_v * D_LLM * 2) / float(MIB)  # 10.125 MiB
    v_tome_mib = (n_out * D_LLM * 2) / float(MIB)  # 3.375 MiB
    t_base_ms = (n_v * D_LLM * 2) / 50e9 * 1000.0  # 0.2123 ms
    t_tome_ms = (n_out * D_LLM * 2) / 50e9 * 1000.0  # 0.0708 ms
    assert (n_out, s_bar, v_base_mib, v_tome_mib) == (432, 3.0, 10.125, 3.375)
    assert math.isclose(round(t_base_ms, 4), 0.2123, abs_tol=1e-4)
    assert math.isclose(round(t_tome_ms, 4), 0.0708, abs_tol=1e-4)

    # (b) Atencao proporcional: s = [7, 2, 4, 1], logits = [0, ln 3, ln 2, ln 4]
    s_vec = torch.tensor([7.0, 2.0, 4.0, 1.0], dtype=torch.float64)
    logits = torch.tensor([0.0, math.log(3.0), math.log(2.0), math.log(4.0)], dtype=torch.float64)
    p_prop = F.softmax(logits + torch.log(s_vec), dim=-1)
    expected = round(float(p_prop[2]) * 100.0, 2)  # 8/25 = 32.00%
    assert [round(float(x) * 100.0, 2) for x in p_prop] == [28.0, 24.0, 32.0, 16.0]
    assert math.isclose(expected, 32.0, abs_tol=1e-12)

    # Traps para expected = 32.00%
    p_no_log = F.softmax(logits, dim=-1)
    trap_no_log = round(float(p_no_log[2]) * 100.0, 2)  # 20.00%
    trap_mass_only = round(float(s_vec[2] / s_vec.sum()) * 100.0, 2)  # 28.57%
    p_add_s = F.softmax(logits + s_vec, dim=-1)
    trap_add_s = round(float(p_add_s[2]) * 100.0, 2)  # 8.81%
    trap_tok2 = round(float(p_prop[1]) * 100.0, 2)  # 24.00%
    assert (trap_no_log, trap_mass_only, trap_add_s, trap_tok2) == (20.0, 28.57, 8.81, 24.0)
    _assert_disjoint_intervals(
        "pratica-parte-05-ex-03",
        expected=expected,
        tol_abs=0.10,
        traps=[
            (trap_no_log, 0.10),
            (trap_mass_only, 0.10),
            (trap_add_s, 0.10),
            (trap_tok2, 0.10),
        ],
    )
    return expected


def verify_ex_04() -> None:
    """Ex 4: Claim eval — FastV + prefix cache (F), mascara hibrida 2 imagens (V), ViT INT4 TPOT (F)."""
    # (b) Teste numerico PyTorch de invariancia de imagem_1 sob mascara hibrida ao trocar imagem_2
    torch.manual_seed(4)
    d = 16
    sys_h = torch.randn(1, 2, d)
    img1_h = torch.randn(1, 4, d)
    img2_a = torch.randn(1, 4, d)
    img2_b = torch.randn(1, 4, d)
    q_h = torch.randn(1, 3, d)
    seq_a = torch.cat([sys_h, img1_h, img2_a, q_h], dim=1)  # T=13
    seq_b = torch.cat([sys_h, img1_h, img2_b, q_h], dim=1)
    t_tot = seq_a.size(1)
    mask = torch.triu(torch.full((t_tot, t_tot), float("-inf")), diagonal=1)
    mask[2:6, 2:6] = 0.0   # bloco bidirecional imagem_1
    mask[6:10, 6:10] = 0.0  # bloco bidirecional imagem_2

    wq = nn.Linear(d, d, bias=False)
    wk = nn.Linear(d, d, bias=False)
    wv = nn.Linear(d, d, bias=False)
    out_a = F.scaled_dot_product_attention(wq(seq_a), wk(seq_a), wv(seq_a), attn_mask=mask)
    out_b = F.scaled_dot_product_attention(wq(seq_b), wk(seq_b), wv(seq_b), attn_mask=mask)
    # imagem_1 (indices 2..5) e rigorosamente invariante; imagem_2 (6..9) e pergunta (10..12) mudam
    assert torch.allclose(out_a[:, 2:6], out_b[:, 2:6], atol=1e-6)
    assert float((out_a[:, 6:10] - out_b[:, 6:10]).detach().abs().max()) > 0.1

    # (c) Fracao de pesos de ViT + PatchMerger no Prisma-8B e economia marginal All-INT4 vs Assim
    frac_vis_proj = (N_VIT_TOTAL + N_PROJ_TOTAL) / float(N_PRISMA8B_TOTAL)  # 5.277%
    q_bf16 = quant_weights_gib(2.0, 2.0, 2.0)
    q_assim = quant_weights_gib(2.0, 2.0, b_eff_group(4, 128))
    q_all4 = quant_weights_gib(b_eff_group(4, 128), b_eff_group(4, 128), b_eff_group(4, 128))
    assert math.isclose(round(frac_vis_proj * 100.0, 2), 5.28, abs_tol=1e-2)
    assert math.isclose(round(q_assim["total"] - q_all4["total"], 3), 0.612, abs_tol=1e-3)
    assert math.isclose(round(q_bf16["total"], 2), 15.79, abs_tol=1e-2)


def verify_ex_05() -> None:
    """Ex 5: Cadeia de variacao — BF16 vs W4A16, VCD 2x, prefix cache deterministico e mDPO."""
    b_sz, t0 = 16, 1280
    kv_1x_gib = (b_sz * t0) / float(TOKENS_PER_GIB_KV)  # 2.50 GiB
    kv_2x_gib = 2.0 * kv_1x_gib  # 5.00 GiB
    assert math.isclose(kv_1x_gib, 2.5, abs_tol=1e-12)
    assert math.isclose(kv_2x_gib, 5.0, abs_tol=1e-12)

    q_bf16 = quant_weights_gib(2.0, 2.0, 2.0)
    q_assim = quant_weights_gib(2.0, 2.0, b_eff_group(4, 128))
    hbm_bytes_per_ms = (H100_HBM_TBPS * 1e12) / 1000.0

    # (a) BF16 sem VCD vs BF16 com VCD (decode le apenas LLM + KV)
    tpot_bf16_novcd = ((q_bf16["llm"] + kv_1x_gib) * GIB) / hbm_bytes_per_ms  # 5.5956 -> 5.60 ms
    tpot_bf16_vcd = ((q_bf16["llm"] + kv_2x_gib) * GIB) / hbm_bytes_per_ms    # 6.3969 -> 6.40 ms
    assert math.isclose(round(tpot_bf16_novcd, 2), 5.60, abs_tol=1e-2)
    assert math.isclose(round(tpot_bf16_vcd, 2), 6.40, abs_tol=1e-2)

    # (b) W4A16 assimetrica + VCD em B=16
    vram_assim_vcd = q_assim["total"] + kv_2x_gib  # 4.8065 + 5.0 = 9.81 GiB
    tpot_assim_vcd = ((q_assim["llm"] + kv_2x_gib) * GIB) / hbm_bytes_per_ms  # 2.8760 -> 2.88 ms
    assert math.isclose(round(vram_assim_vcd, 2), 9.81, abs_tol=1e-2)
    assert math.isclose(round(tpot_assim_vcd, 2), 2.88, abs_tol=1e-2)
    assert tpot_assim_vcd < tpot_bf16_novcd

    # (d) Trocar VCD por mDPO (1x KV) mantendo W4A16 em B=16; B_max em 65 GiB livres (80 - 10 - 4.81 = 65.19)
    tpot_assim_mdpo = ((q_assim["llm"] + kv_1x_gib) * GIB) / hbm_bytes_per_ms  # 2.0747 -> 2.07 ms
    kv_per_req_1x = t0 / float(TOKENS_PER_GIB_KV)  # 0.15625 GiB
    kv_per_req_2x = 2.0 * kv_per_req_1x            # 0.31250 GiB
    free_kv_gib = H100_VRAM_GIB - 10.0 - q_assim["total"]  # 65.1935 GiB
    bmax_vcd = int(free_kv_gib // kv_per_req_2x)   # 208
    bmax_mdpo = int(free_kv_gib // kv_per_req_1x)  # 417
    assert math.isclose(round(tpot_assim_mdpo, 2), 2.07, abs_tol=1e-2)
    assert (bmax_vcd, bmax_mdpo) == (208, 417)


def verify_ex_06() -> float:
    """Ex 6: Auditoria POPE Adversarial, Delta_vis em DocVQA e limiar alpha* na VCD."""
    # (a) POPE N=800 (400 pos, 400 neg)
    # Modelo A: VP=368, VN=152 -> FN=32, FP=248
    vp_a, vn_a, fn_a, fp_a = 368, 152, 32, 248
    acc_a = (vp_a + vn_a) / 800.0       # 0.6500
    yes_a = (vp_a + fp_a) / 800.0       # 0.7700
    prec_a = vp_a / float(vp_a + fp_a)  # 368/616 = 0.5974
    rec_a = vp_a / float(vp_a + fn_a)   # 0.9200
    f1_a = 2 * prec_a * rec_a / (prec_a + rec_a)  # 92/127 = 0.7244
    assert math.isclose(acc_a, 0.65, abs_tol=1e-12)
    assert math.isclose(yes_a, 0.77, abs_tol=1e-12)
    assert math.isclose(round(prec_a, 4), 0.5974, abs_tol=1e-4)
    assert math.isclose(rec_a, 0.92, abs_tol=1e-12)
    assert math.isclose(round(f1_a, 4), 0.7244, abs_tol=1e-4)

    # Modelo B: VP=340, VN=340 -> FN=60, FP=60
    acc_b = (340 + 340) / 800.0  # 0.85
    yes_b = (340 + 60) / 800.0   # 0.50
    f1_b = 340 / 400.0           # 0.85
    assert (acc_b, yes_b, f1_b) == (0.85, 0.50, 0.85)

    # (b) Delta_vis em DocVQA (ANLS)
    dvis_a = 0.74 - 0.38  # 0.36
    dvis_b = 0.81 - 0.29  # 0.52
    assert math.isclose(dvis_a, 0.36, abs_tol=1e-12)
    assert math.isclose(dvis_b, 0.52, abs_tol=1e-12)

    # (c) VCD com beta_plaus = 0.10
    l_orig = torch.tensor([3.60, 2.70, 1.40, -2.40], dtype=torch.float64)
    l_dist = torch.tensor([3.20, 0.80, 1.00, -14.00], dtype=torch.float64)
    p_orig = F.softmax(l_orig, dim=-1)
    mask = p_orig >= 0.10 * p_orig.max()
    assert mask.tolist() == [True, True, True, False]

    # l_real(alpha) >= l_hal(alpha): 2.70 + 1.90*a >= 3.60 + 0.40*a => 1.50*a >= 0.90 => a* = 0.60
    delta_real = float(l_orig[1] - l_dist[1])  # 1.90
    delta_hal = float(l_orig[0] - l_dist[0])   # 0.40
    gap = float(l_orig[0] - l_orig[1])         # 0.90
    expected = round(gap / (delta_real - delta_hal), 2)  # 0.60
    assert math.isclose(expected, 0.60, abs_tol=1e-12)
    # Verifica empate exato em alpha = 0.60
    l_vcd_star = (1.0 + expected) * l_orig - expected * l_dist
    assert math.isclose(float(l_vcd_star[0]), float(l_vcd_star[1]), abs_tol=1e-12)
    assert math.isclose(float(l_vcd_star[0]), 3.84, abs_tol=1e-12)

    # Traps para expected = 0.60
    trap_ignore_hal = round(gap / delta_real, 2)               # 0.47
    trap_add_deltas = round(gap / (delta_real + delta_hal), 2) # 0.39
    trap_plus_one = round(1.0 + expected, 2)                   # 1.60
    trap_div_hal = round(gap / delta_hal, 2)                   # 2.25
    assert (trap_ignore_hal, trap_add_deltas, trap_plus_one, trap_div_hal) == (
        0.47,
        0.39,
        1.60,
        2.25,
    )
    _assert_disjoint_intervals(
        "pratica-parte-05-ex-06",
        expected=expected,
        tol_abs=0.01,
        traps=[
            (trap_ignore_hal, 0.01),
            (trap_add_deltas, 0.01),
            (trap_plus_one, 0.01),
            (trap_div_hal, 0.01),
        ],
    )
    return expected


def verify_ex_07() -> None:
    """Ex 7: Critique — 3 bugs silenciosos em FastV (pos_ids/sort), ToMe (+s vs +log s) e VQ STE."""
    # Bug 1: FastV reindexando pos_ids = arange(T1) e sem .sort() nos indices visuais
    pos_orig = torch.arange(14).unsqueeze(0)  # 10 vis (0..9) + 4 txt (10..13)
    # Suponha que top-2 scores visuais sejam indices [9, 1] (fora de ordem, Delta x original = 8)
    keep_vis_unsorted = torch.tensor([[9, 1]])
    keep_vis_sorted = keep_vis_unsorted.sort(dim=-1).values  # [[1, 9]]
    txt_idx = torch.arange(10, 14).unsqueeze(0)
    keep_all_bug = torch.cat([keep_vis_unsorted, txt_idx], dim=1)
    keep_all_fix = torch.cat([keep_vis_sorted, txt_idx], dim=1)
    pos_bug = torch.arange(keep_all_bug.size(1)).unsqueeze(0)  # [0, 1, 2, 3, 4, 5]
    pos_fix = pos_orig.gather(1, keep_all_fix)                 # [1, 9, 10, 11, 12, 13]
    assert int(pos_bug[0, 1] - pos_bug[0, 0]) == 1
    assert int(pos_fix[0, 1] - pos_fix[0, 0]) == 8

    # Bug 2: ToMe somando +sizes em vez de +log(sizes) com s=[4, 1], logits=[0, 0]
    logits = torch.tensor([0.0, 0.0], dtype=torch.float64)
    sizes = torch.tensor([4.0, 1.0], dtype=torch.float64)
    p_bug = F.softmax(logits + sizes, dim=-1)
    p_fix = F.softmax(logits + torch.log(sizes), dim=-1)
    assert math.isclose(round(float(p_bug[0]) * 100.0, 2), 95.26, abs_tol=1e-2)
    assert math.isclose(round(float(p_fix[0]) * 100.0, 2), 80.00, abs_tol=1e-2)
    assert math.isclose(round(float(p_bug[0] - p_fix[0]) * 100.0, 2), 15.26, abs_tol=1e-2)

    # Bug 3: VQ-VAE escrevendo z_q_st = z_e + (z_q - z_e) SEM .detach()
    torch.manual_seed(7)
    cb = nn.Embedding(8, 4)
    z_e_bug = torch.randn(2, 4, requires_grad=True)
    idx = torch.cdist(z_e_bug, cb.weight).argmin(dim=-1)
    z_q = cb(idx)
    z_q_st_bug = z_e_bug + (z_q - z_e_bug)  # bug: sem .detach()!
    assert torch.allclose(z_q_st_bug, z_q)  # forward parece correto!
    loss_rec_bug = z_q_st_bug.pow(2).mean()
    loss_rec_bug.backward()
    # Gradiente em z_e_bug zera exatamente!
    assert z_e_bug.grad is not None and torch.allclose(z_e_bug.grad, torch.zeros_like(z_e_bug))

    cb2 = nn.Embedding(8, 4)
    cb2.weight.data.copy_(cb.weight.data)
    z_e_fix = z_e_bug.detach().clone().requires_grad_(True)
    z_q2 = cb2(idx)
    z_q_st_fix = z_e_fix + (z_q2 - z_e_fix).detach()
    z_q_st_fix.retain_grad()
    loss_rec_fix = z_q_st_fix.pow(2).mean()
    loss_rec_fix.backward()
    assert z_e_fix.grad is not None and torch.allclose(z_e_fix.grad, z_q_st_fix.grad, atol=1e-7)
    assert float(z_e_fix.grad.abs().max()) > 0.05


def verify_ex_08() -> None:
    """Ex 8: Construct — amplificacao de outliers na quantizacao + prefix cache deterministico VCD."""
    # (a) Analitico + Monte Carlo: g=128, kappa=25
    g, kappa = 128, 25.0
    var_ratio_theory = (kappa ** 2 + (g - 1)) / float(g)  # 752 / 128 = 5.875x
    assert math.isclose(var_ratio_theory, 5.875, abs_tol=1e-12)

    # Confirmacao numerica em PyTorch: smoothing x1'=x1/k, w1'=k*w1 restaura erro base
    torch.manual_seed(8)
    x_base = torch.randn(64, g)
    w_base = torch.randn(64, g)
    x_out = x_base.clone()
    w_out = w_base.clone()
    x_out[:, 0] *= kappa
    w_out[:, 0] /= kappa

    def qdq(w: torch.Tensor) -> torch.Tensor:
        wmin = w.amin(dim=-1, keepdim=True)
        wmax = w.amax(dim=-1, keepdim=True)
        s = (wmax - wmin).clamp(min=1e-8) / 15.0
        q = torch.round((w - wmin) / s).clamp(0, 15)
        return q * s + wmin

    def rel_mse(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(((a - b) ** 2).mean() / (a ** 2).mean())

    e_base = rel_mse(x_base @ w_base.T, x_base @ qdq(w_base).T)
    e_out = rel_mse(x_out @ w_out.T, x_out @ qdq(w_out).T)
    # Channel smoothing com alpha = kappa: x' = x_out / [kappa, 1...], w' = w_out * [kappa, 1...]
    scale_ch = torch.ones(1, g)
    scale_ch[0, 0] = kappa
    x_sm = x_out / scale_ch
    w_sm = w_out * scale_ch
    assert torch.allclose(x_out @ w_out.T, x_sm @ w_sm.T, atol=1e-5)
    e_sm = rel_mse(x_sm @ w_sm.T, x_sm @ qdq(w_sm).T)
    assert e_out > 4.5 * e_base
    assert math.isclose(e_sm, e_base, rel_tol=1e-5)

    # (b) Prefix caching deterministico para VCD: Nv'=1008, T_q=48, M=5 turnos, B_blk=16
    nv, tq, m_turns, b_blk = 1008, 48, 5, 16
    t_turn = nv + tq  # 1056 = 66 * 16 (fragmentacao 0%)
    n_pages_vis = nv // b_blk   # 63
    n_pages_turn = t_turn // b_blk  # 66
    assert (t_turn, n_pages_vis, n_pages_turn, t_turn % b_blk) == (1056, 63, 66, 0)
    # Taxa global de acerto nos dois ramos (I e I') com seed deterministica derivada de SHA-256(I)
    hits_total = 2 * (m_turns - 1) * nv   # 8064
    toks_total = 2 * m_turns * t_turn     # 10560
    hit_rate = hits_total / float(toks_total)  # 0.763636...
    assert math.isclose(round(hit_rate * 100.0, 2), 76.36, abs_tol=1e-2)

    # FLOPs acumulados em 5 turnos (eta_mask=0.5, 7 recortes AnyRes -> Nv_tile=576 -> 144*7=1008)
    c_enc_1 = 7 * vit_forward_flops_single(576) + 2 * N_PROJ_MAT * nv  # 3.681 TFLOPs
    c_llm_cold = (2 * N_LLM_MAT * t_turn + 2 * L_LLM * (t_turn ** 2) * D_LLM)
    c_llm_warm = (2 * N_LLM_MAT * tq + 4 * L_LLM * D_LLM * (tq * nv + 0.5 * tq * tq))
    c_vcd_nocache = 2 * m_turns * (c_enc_1 + c_llm_cold) / 1e12  # 187.14 TFLOPs
    c_vcd_cache = 2 * ((c_enc_1 + c_llm_cold) + (m_turns - 1) * c_llm_warm) / 1e12  # 43.00 TFLOPs
    red_pct = 100.0 * (1.0 - c_vcd_cache / c_vcd_nocache)  # 77.02%
    assert math.isclose(round(c_llm_cold / 1e12, 3), 15.033, abs_tol=1e-9)
    assert math.isclose(round((c_enc_1 + c_llm_cold) / 1e12, 3), 18.714, abs_tol=1e-9)
    assert math.isclose(round(c_llm_warm / 1e12, 3), 0.696, abs_tol=1e-9)
    assert math.isclose(round(c_vcd_nocache, 2), 187.14, abs_tol=1e-9)
    assert math.isclose(round(c_vcd_cache, 2), 43.00, abs_tol=1e-9)
    assert math.isclose(round(red_pct, 2), 77.02, abs_tol=1e-9)

    # Checagem deterministica SHA-256
    img_bytes = b"prisma-vlm-doc-08"
    h1 = hashlib.sha256(img_bytes + b":vcd:Td500").hexdigest()
    h2 = hashlib.sha256(img_bytes + b":vcd:Td500").hexdigest()
    assert h1 == h2


def verify_ex_09() -> float:
    """Ex 9: Cadeia de variacao na fronteira unificada — VQ-VAE, FSQ, Transfusion e leitura HBM."""
    # (a) VQ-VAE f=8, K_cb=16384 em 512x512
    nq_a = (512 // 8) ** 2  # 4096
    bits_a = math.log2(16384)  # 14
    bpp_a = bits_a / (8 ** 2)  # 0.21875
    comp_a = 24.0 / bpp_a      # 109.714...
    kv_a_mib = (nq_a * KV_KIB_PER_TOKEN_TOTAL) / 1024.0  # 512.0 MiB
    assert (nq_a, bits_a, bpp_a, kv_a_mib) == (4096, 14.0, 0.21875, 512.0)
    assert math.isclose(round(comp_a, 2), 109.71, abs_tol=1e-2)

    # (b) FSQ [8, 8, 5, 5, 5], f=16 em 512x512
    k_fsq = 8 * 8 * 5 * 5 * 5  # 8000
    bpp_fsq = math.log2(k_fsq) / (16 ** 2)  # 0.050647...
    nq_b = (512 // 16) ** 2  # 1024
    assert (k_fsq, nq_b) == (8000, 1024)
    assert math.isclose(round(bpp_fsq, 4), 0.0506, abs_tol=1e-4)

    # (c) Transfusion sobre latente 64x64, DiT p=2 -> N_q=1024, T_txt=128
    nq_c, t_txt = (64 // 2) ** 2, 128  # 1024, 128
    t_tot = nq_c + t_txt  # 1152
    a_causal = t_tot * (t_tot + 1) // 2  # 664_128
    a_extra = nq_c * (nq_c - 1) // 2     # 523_776
    a_hib = a_causal + a_extra           # 1_187_904
    assert (nq_c, a_causal, a_extra, a_hib) == (1024, 664_128, 523_776, 1_187_904)

    # Perda unificada L_unif = L_LM + lam * ||v_theta - (x1 - x0)||_2^2
    l_lm, lam = 1.95, 5.0
    x1 = torch.tensor([2.5, -1.5, 0.5], dtype=torch.float64)
    x0 = torch.tensor([-0.5, 1.5, -0.5], dtype=torch.float64)
    v_th = torch.tensor([2.4, -2.2, 1.5], dtype=torch.float64)
    u_t = x1 - x0  # [3.0, -3.0, 1.0]
    res = v_th - u_t  # [-0.6, 0.8, 0.5]
    l_fm = float((res ** 2).sum())  # 0.36 + 0.64 + 0.25 = 1.25
    expected = round(l_lm + lam * l_fm, 2)  # 8.20
    assert math.isclose(l_fm, 1.25, abs_tol=1e-12)
    assert math.isclose(expected, 8.20, abs_tol=1e-12)

    # (d) Leitura acumulada de pesos BF16 (15.01 GB/passo): 1024 passos vs 25 passos
    read_cham_gb = 1024 * 15.01  # 15370.24 GB
    read_tran_gb = 25 * 15.01    # 375.25 GB
    ratio_read = 1024.0 / 25.0   # 40.96x
    assert math.isclose(round(read_cham_gb, 2), 15370.24, abs_tol=1e-2)
    assert math.isclose(round(read_tran_gb, 2), 375.25, abs_tol=1e-2)
    assert math.isclose(ratio_read, 40.96, abs_tol=1e-12)

    # Traps para expected = 8.20
    trap_no_lam = round(l_lm + l_fm, 2)                         # 3.20
    trap_mean_coord = round(l_lm + lam * (l_fm / 3.0), 2)       # 4.03
    trap_l2_norm = round(l_lm + lam * math.sqrt(l_fm), 2)       # 7.54
    trap_flip_ut = round(l_lm + lam * float(((v_th - (x0 - x1)) ** 2).sum()), 2)  # 314.20
    assert (trap_no_lam, trap_mean_coord, trap_l2_norm, trap_flip_ut) == (
        3.20,
        4.03,
        7.54,
        314.20,
    )
    _assert_disjoint_intervals(
        "pratica-parte-05-ex-09",
        expected=expected,
        tol_abs=0.02,
        traps=[
            (trap_no_lam, 0.02),
            (trap_mean_coord, 0.02),
            (trap_l2_norm, 0.02),
            (trap_flip_ut, 0.10),
        ],
    )
    return expected


def verify_ex_10() -> None:
    """Ex 10: Claim eval — VQ-VAE imune a PGD/injecao (F), Show-o bidirecional (V), VCD em CLIP (F)."""
    # (c) Contraexemplo numerico: CLIP bag-of-words onde w_hal cai mais no ruido que w_real
    # l(I) = [2.2 (hal), 1.8 (real)], l(I') = [1.0 (hal), 0.9 (real)] -> Delta_hal=1.2 > Delta_real=0.9
    l_i = torch.tensor([2.2, 1.8], dtype=torch.float64)
    l_ip = torch.tensor([1.0, 0.9], dtype=torch.float64)
    l_vcd = 2.0 * l_i - l_ip  # [3.4, 2.7] -> margem alucinada aumenta de 0.4 para 0.7!
    assert math.isclose(float(l_i[0] - l_i[1]), 0.4, abs_tol=1e-12)
    assert math.isclose(float(l_vcd[0] - l_vcd[1]), 0.7, abs_tol=1e-12)


def verify_ex_11() -> float:
    """Ex 11: Synthesis — H100 servindo video 60s com FastV + W4A16 + VCD 2x."""
    # Video: 60s @ 1 FPS -> Tf=60; Conv 3D Pt=2 -> Gt=30; 256 tok/par -> N_vid=7680; T_txt=256 -> T0=7936
    n_vid, t_txt = 30 * 256, 256
    t0 = n_vid + t_txt  # 7936
    assert (n_vid, t0) == (7680, 7936)

    q_bf16 = quant_weights_gib(2.0, 2.0, 2.0)
    q_assim = quant_weights_gib(2.0, 2.0, b_eff_group(4, 128))
    hbm_bytes_per_ms = (H100_HBM_TBPS * 1e12) / 1000.0
    reserve_gib = 10.0

    # (a) BF16 puro, sem FastV, sem VCD
    kv_base_1_gib = t0 / float(TOKENS_PER_GIB_KV)  # 0.96875 GiB
    bmax_base = int((H100_VRAM_GIB - reserve_gib - q_bf16["total"]) // kv_base_1_gib)  # 55
    tpot_base_bmax = ((q_bf16["llm"] + bmax_base * kv_base_1_gib) * GIB) / hbm_bytes_per_ms  # 21.87 ms
    tpot_base_b32 = ((q_bf16["llm"] + 32 * kv_base_1_gib) * GIB) / hbm_bytes_per_ms          # 14.73 ms
    assert math.isclose(kv_base_1_gib, 0.96875, abs_tol=1e-12)
    assert bmax_base == 55
    assert math.isclose(round(tpot_base_bmax, 2), 21.87, abs_tol=1e-2)
    assert math.isclose(round(tpot_base_b32, 2), 14.73, abs_tol=1e-2)

    # (b) W4A16 assimetrica + FastV (K=2, R=25%) + VCD (2x KV)
    nv_ret = math.ceil(0.25 * n_vid)  # 1920
    t1 = nv_ret + t_txt               # 2176
    t_avg = (2 * t0 + 30 * t1) / 32.0  # 2536.0
    kv_1branch_gib = t_avg / float(TOKENS_PER_GIB_KV)  # 0.3095703125 GiB
    kv_vcd_1_gib = 2.0 * kv_1branch_gib                # 0.619140625 GiB
    bmax_otim = int((H100_VRAM_GIB - reserve_gib - q_assim["total"]) // kv_vcd_1_gib)  # 105
    kv_vcd_b32_gib = 32 * kv_vcd_1_gib  # 19.8125 GiB
    tpot_otim_b32 = ((q_assim["llm"] + kv_vcd_b32_gib) * GIB) / hbm_bytes_per_ms  # 7.6238 -> 7.62 ms
    expected = round(tpot_otim_b32, 2)
    assert (nv_ret, t1, t_avg, bmax_otim) == (1920, 2176, 2536.0, 105)
    assert math.isclose(kv_vcd_b32_gib, 19.8125, abs_tol=1e-12)
    assert math.isclose(expected, 7.62, abs_tol=1e-2)

    # (c) Throughput agregado em B=32 (tokens/s)
    tps_base = 32.0 * 1000.0 / tpot_base_b32  # 2172.4 tok/s
    tps_otim = 32.0 * 1000.0 / tpot_otim_b32  # 4197.4 tok/s
    speedup_tps = tps_otim / tps_base         # 1.93x
    assert math.isclose(round(tps_base, 1), 2172.4, abs_tol=0.2)
    assert math.isclose(round(tps_otim, 1), 4197.4, abs_tol=0.2)
    assert math.isclose(round(speedup_tps, 2), 1.93, abs_tol=0.02)

    # Traps para expected = 7.62 ms
    trap_no_vcd = round(((q_assim["llm"] + 32 * kv_1branch_gib) * GIB) / hbm_bytes_per_ms, 2)  # 4.45
    trap_gib_as_gb = round((q_assim["llm"] + kv_vcd_b32_gib) / H100_HBM_TBPS, 2)               # 7.10
    trap_with_vit = round(((q_assim["total"] + kv_vcd_b32_gib) * GIB) / hbm_bytes_per_ms, 2)   # 7.89
    trap_bf16_w = round(((q_bf16["llm"] + kv_vcd_b32_gib) * GIB) / hbm_bytes_per_ms, 2)        # 11.14
    trap_no_fastv = round(((q_assim["llm"] + 64 * kv_base_1_gib) * GIB) / hbm_bytes_per_ms, 2) # 21.15
    assert (trap_no_vcd, trap_gib_as_gb, trap_with_vit, trap_bf16_w, trap_no_fastv) == (
        4.45,
        7.10,
        7.89,
        11.14,
        21.15,
    )
    _assert_disjoint_intervals(
        "pratica-parte-05-ex-11",
        expected=expected,
        tol_abs=0.05,
        traps=[
            (trap_no_vcd, 0.05),
            (trap_gib_as_gb, 0.05),
            (trap_with_vit, 0.05),
            (trap_bf16_w, 0.05),
            (trap_no_fastv, 0.05),
        ],
    )
    return expected


def verify_ex_12() -> None:
    """Ex 12: Critique — auditoria de 4 decisoes industriais (FastV K=1, Prefix-LM+All-INT4, VCD/POPE, VQ-VAE)."""
    # Decisao A: 4K nativo Nv=16384 -> Nv'=4096, T_txt=256 -> T0=4352; FastV K=1, R=15%
    c_vit = vit_forward_flops_single(16384)
    c_proj = 2.0 * N_PROJ_MAT * 4096
    c_enc = c_vit + c_proj  # 47.181 TFLOPs
    c_llm_0 = L_LLM * prisma8b_layer_prefill_flops(4352, eta_mask=1.0)  # 70.678 TFLOPs
    c_vlm_0 = c_enc + c_llm_0  # 117.860 TFLOPs
    alpha_enc = c_enc / c_vlm_0  # 40.03%
    nv_ret = math.ceil(0.15 * 4096)  # 615
    t1 = nv_ret + 256  # 871
    c_llm_fv = (1 * prisma8b_layer_prefill_flops(4352) + 31 * prisma8b_layer_prefill_flops(t1))
    red_llm = 1.0 - c_llm_fv / c_llm_0  # 79.67%
    red_vlm = (1.0 - alpha_enc) * red_llm  # 47.77% (muito abaixo de 80%!)
    attn_ret_k1 = (nv_ret / 4096.0) ** (0.28 + 0.22 / 1.0)  # 38.75%
    assert math.isclose(round(alpha_enc * 100.0, 2), 40.03, abs_tol=1e-9)
    assert math.isclose(round(red_llm * 100.0, 2), 79.67, abs_tol=1e-9)
    assert math.isclose(round(red_vlm * 100.0, 2), 47.77, abs_tol=1e-9)
    assert math.isclose(round(attn_ret_k1 * 100.0, 2), 38.75, abs_tol=1e-9)

    # Decisao B: All-INT4 economiza apenas 0.612 GiB sobre W4A16 assimetrica
    q_assim = quant_weights_gib(2.0, 2.0, b_eff_group(4, 128))
    q_all4 = quant_weights_gib(b_eff_group(4, 128), b_eff_group(4, 128), b_eff_group(4, 128))
    assert math.isclose(round(q_assim["total"] - q_all4["total"], 3), 0.612, abs_tol=1e-3)

    # Decisao C: POPE balanceado (N=1000) com Rev=96% (VP=480, FN=20) e FP=440 -> Prec=52.17%, Yes=92%, Acc=54%
    prec_c = 480.0 / (480.0 + 440.0)
    yes_c = (480.0 + 440.0) / 1000.0
    acc_c = (480.0 + 60.0) / 1000.0
    assert math.isclose(round(prec_c * 100.0, 2), 52.17, abs_tol=1e-2)
    assert math.isclose(yes_c, 0.92, abs_tol=1e-12)
    assert math.isclose(acc_c, 0.54, abs_tol=1e-12)

    # Decisao D: bpp Chameleon f=16, K_cb=8192 -> 13/256 = 0.05078
    assert math.isclose(round(13.0 / 256.0, 4), 0.0508, abs_tol=1e-4)


def verify_ex_13() -> None:
    """Ex 13: Construct — provas formais de ToMe (+log m), VCD (limiar alpha* e V_head) e Flow Matching."""
    # (a) Conservacao exata de atencao no ToMe para m=8 identicos + n=8 distintos
    torch.manual_seed(13)
    d = 16
    q = torch.randn(1, 1, d, dtype=torch.float64)
    k_dup = torch.randn(1, 1, d, dtype=torch.float64)
    v_dup = torch.randn(1, 1, d, dtype=torch.float64)
    k_rest = torch.randn(1, 8, d, dtype=torch.float64)
    v_rest = torch.randn(1, 8, d, dtype=torch.float64)

    k_orig = torch.cat([k_dup.expand(1, 8, d), k_rest], dim=1)
    v_orig = torch.cat([v_dup.expand(1, 8, d), v_rest], dim=1)
    a_orig = F.softmax((q @ k_orig.transpose(-1, -2)) / math.sqrt(d), dim=-1)
    o_orig = a_orig @ v_orig

    k_merged = torch.cat([k_dup, k_rest], dim=1)
    v_merged = torch.cat([v_dup, v_rest], dim=1)
    sizes = torch.tensor([[[8.0] + [1.0] * 8]], dtype=torch.float64)
    a_prop = F.softmax((q @ k_merged.transpose(-1, -2)) / math.sqrt(d) + torch.log(sizes), dim=-1)
    o_prop = a_prop @ v_merged
    assert torch.allclose(o_orig, o_prop, atol=1e-12)

    # Caso logits iguais: m=8, n=8 -> p_com = 8/16 = 50%, p_sem = 1/9 = 11.11%, desvio = 38.89 p.p.
    m, n = 8, 8
    p_com = m / float(m + n)     # 0.50
    p_sem = 1.0 / float(1 + n)   # 1/9 = 0.1111...
    diff_pp = (p_com - p_sem) * 100.0  # 38.89 p.p.
    assert math.isclose(p_com, 0.50, abs_tol=1e-12)
    assert math.isclose(round(p_sem * 100.0, 2), 11.11, abs_tol=1e-2)
    assert math.isclose(round(diff_pp, 2), 38.89, abs_tol=1e-2)

    # (b) VCD: Du = 2.0, Ds = 0.8, eta = 0.2 -> alpha* = (2.0 - 0.8) / (0.8 * 0.8) = 1.2 / 0.64 = 1.875
    du, ds, eta = 2.0, 0.8, 0.2
    alpha_star = (du - ds) / ((1.0 - eta) * ds)  # 1.875
    assert math.isclose(alpha_star, 1.875, abs_tol=1e-12)
    # Limiar de sobrevivencia em V_head para beta_plaus = 0.10: Du - Ds <= ln(1 / beta_plaus) = ln(10)
    max_gap_vhead = math.log(1.0 / 0.10)  # 2.302585...
    assert math.isclose(round(max_gap_vhead, 4), 2.3026, abs_tol=1e-4)
    assert (du - ds) < max_gap_vhead

    # (c) Flow Matching: erro de velocidade constante e_vec -> erro final em S passos = e_vec independente de S
    x0 = torch.tensor([-1.0, 2.0], dtype=torch.float64)
    x1 = torch.tensor([3.0, -2.0], dtype=torch.float64)
    u_true = x1 - x0
    e_vec = torch.tensor([0.3, -0.4], dtype=torch.float64)  # ||e_vec||_2 = 0.5
    for steps in (1, 10, 50):
        dt = 1.0 / float(steps)
        xt = x0.clone()
        for _ in range(steps):
            xt = xt + dt * (u_true + e_vec)
        assert torch.allclose(xt - x1, e_vec, atol=1e-12)
        assert math.isclose(float(torch.linalg.norm(xt - x1)), 0.5, abs_tol=1e-12)


def verify_ex_14() -> None:
    """Ex 14: Fronteira da Parte V — Projeto ponta a ponta do Prisma-8B Unificado em 2x H100."""
    # (a) 16 recortes AnyRes 336x336 (576 -> 144 tok cada) => Nv' = 2304 (144 paginas exatas), M=5, T_q=64
    n_tiles, n_v_tile, n_v_prime, t_q, m_turns = 16, 576, 2304, 64, 5
    t0 = n_v_prime + t_q  # 2368
    assert n_v_prime == 16 * 144 and n_v_prime % 16 == 0 and t0 == 2368

    c_vit = n_tiles * vit_forward_flops_single(n_v_tile)  # 8.250 TFLOPs
    c_proj = 2.0 * N_PROJ_MAT * n_v_prime                 # 0.164 TFLOPs
    c_enc = c_vit + c_proj                                # 8.414 TFLOPs
    c_llm_cold = L_LLM * prisma8b_layer_prefill_flops(t0, eta_mask=0.5)  # 34.524 TFLOPs
    c_vlm_cold = c_enc + c_llm_cold                       # 42.938 TFLOPs
    ttft_cold_ms = (c_vlm_cold / 1e12) / H100_BF16_TFLOPS * 1000.0  # 43.42 ms

    c_llm_warm = 2 * N_LLM_MAT * t_q + 4 * L_LLM * D_LLM * (t_q * n_v_prime + 0.5 * t_q * t_q)  # 0.972 TFLOPs
    ttft_warm_ms = (c_llm_warm / 1e12) / H100_BF16_TFLOPS * 1000.0  # 0.98 ms

    c_5_nocache = m_turns * c_vlm_cold / 1e12                     # 214.69 TFLOPs
    c_5_cache = (c_vlm_cold + (m_turns - 1) * c_llm_warm) / 1e12  # 46.83 TFLOPs
    red_5_pct = 100.0 * (1.0 - c_5_cache / c_5_nocache)           # 78.19%

    assert math.isclose(round(c_vit / 1e12, 3), 8.250, abs_tol=1e-9)
    assert math.isclose(round(c_proj / 1e12, 3), 0.164, abs_tol=1e-9)
    assert math.isclose(round(c_llm_cold / 1e12, 3), 34.524, abs_tol=1e-9)
    assert math.isclose(round(c_vlm_cold / 1e12, 3), 42.938, abs_tol=1e-9)
    assert math.isclose(round(ttft_cold_ms, 2), 43.42, abs_tol=1e-9)
    assert math.isclose(round(c_llm_warm / 1e12, 3), 0.972, abs_tol=1e-9)
    assert math.isclose(round(ttft_warm_ms, 2), 0.98, abs_tol=1e-9)
    assert math.isclose(round(c_5_nocache, 2), 214.69, abs_tol=1e-9)
    assert math.isclose(round(c_5_cache, 2), 46.83, abs_tol=1e-9)
    assert math.isclose(round(red_5_pct, 2), 78.19, abs_tol=1e-9)

    # Turno unico sem reuso com FastV (K=2, R=50%, eta_mask=0.5)
    t1_fv = (n_v_prime // 2) + t_q  # 1152 + 64 = 1216
    c_llm_fv = (
        2 * prisma8b_layer_prefill_flops(t0, eta_mask=0.5)
        + 30 * prisma8b_layer_prefill_flops(t1_fv, eta_mask=0.5)
    )  # 18.434 TFLOPs
    red_llm_fv = 1.0 - c_llm_fv / c_llm_cold  # 46.61%
    alpha_enc = c_enc / c_vlm_cold            # 19.60%
    red_vlm_fv = (1.0 - alpha_enc) * red_llm_fv  # 37.47%
    ttft_fv_ms = ((c_enc + c_llm_fv) / 1e12) / H100_BF16_TFLOPS * 1000.0  # 27.15 ms
    assert t1_fv == 1216
    assert math.isclose(round(alpha_enc * 100.0, 2), 19.60, abs_tol=1e-9)
    assert math.isclose(round(red_llm_fv * 100.0, 2), 46.61, abs_tol=1e-9)
    assert math.isclose(round(red_vlm_fv * 100.0, 2), 37.47, abs_tol=1e-9)
    assert math.isclose(round(ttft_fv_ms, 2), 27.15, abs_tol=1e-9)

    # (b) No Decode dedicado (GPU 2, 80 GiB, 10 GiB reserva): W4A16 LLM only (3.9731 GiB)
    # 8 plantas x 2304 tok compartilhadas por 32 usuarios (4/planta), 256 txt/usuario
    q_assim = quant_weights_gib(2.0, 2.0, b_eff_group(4, 128))
    hbm_bytes_per_ms = (H100_HBM_TBPS * 1e12) / 1000.0
    kv_nocow_gib = (32 * (2304 + 256)) / float(TOKENS_PER_GIB_KV)        # 10.00 GiB
    kv_cow_gib = (8 * 2304 + 32 * 256) / float(TOKENS_PER_GIB_KV)        # 3.25 GiB
    red_cow_pct = 100.0 * (1.0 - kv_cow_gib / kv_nocow_gib)              # 67.50%
    free_gpu2_gib = H100_VRAM_GIB - 10.0 - q_assim["llm"] - kv_cow_gib   # 62.78 GiB
    tpot_gpu2_ms = ((q_assim["llm"] + kv_cow_gib) * GIB) / hbm_bytes_per_ms  # 2.32 ms
    assert math.isclose(kv_nocow_gib, 10.0, abs_tol=1e-12)
    assert math.isclose(kv_cow_gib, 3.25, abs_tol=1e-12)
    assert math.isclose(red_cow_pct, 67.5, abs_tol=1e-12)
    assert math.isclose(round(free_gpu2_gib, 2), 62.78, abs_tol=1e-9)
    assert math.isclose(round(tpot_gpu2_ms, 2), 2.32, abs_tol=1e-9)

    # (c) Delta_vis = 84% - 32% = +52 p.p.; eps = 8/255 = 8 niveis de 0..255
    assert 84 - 32 == 52
    assert math.isclose(round(8.0 / 255.0, 4), 0.0314, abs_tol=1e-4)

    # (d) Extensao Transfusion: 256 patches (16x16) apos m_max=160 -> t=161, y,x in 161..176, pos-<EOI> = (177,177,177)
    m_next_img = 161
    m_after_eoi = m_next_img + 16  # 177
    kv_gen_mib = (256 * KV_KIB_PER_TOKEN_TOTAL) / 1024.0  # 32.0 MiB
    # 20 passos de Euler sobre 256 patches em W4A16 (leitura de pesos = 20 * 3.9731 GiB) vs 1024 passos VQ-VAE
    read_euler_gib = 20 * q_assim["llm"]     # 79.46 GiB
    read_vq_gib = 1024 * q_assim["llm"]      # 4068.45 GiB
    ratio_steps = 1024.0 / 20.0              # 51.2x
    assert (m_after_eoi, kv_gen_mib) == (177, 32.0)
    assert math.isclose(round(read_euler_gib, 2), 79.46, abs_tol=0.02)
    assert math.isclose(round(read_vq_gib, 2), 4068.45, abs_tol=0.05)
    assert math.isclose(ratio_steps, 51.2, abs_tol=1e-12)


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
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    ex06_val = verify_ex_06()
    verify_ex_07()
    verify_ex_08()
    ex09_val = verify_ex_09()
    verify_ex_10()
    ex11_val = verify_ex_11()
    verify_ex_12()
    verify_ex_13()
    verify_ex_14()

    validate_env_numeric_checks(
        {
            "pratica-parte-05-ex-01": ex01_val,
            "pratica-parte-05-ex-02": ex02_val,
            "pratica-parte-05-ex-03": ex03_val,
            "pratica-parte-05-ex-06": ex06_val,
            "pratica-parte-05-ex-09": ex09_val,
            "pratica-parte-05-ex-11": ex11_val,
        }
    )
    print("pratica_parte_05_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
