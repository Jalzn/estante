from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# Constantes congeladas dos widgets e do fio condutor Prisma-8B / Prisma-Nano
# ============================================================================

POSITIVE_DIAG_SIM = 0.85
EASY_NEGATIVE_SIM = 0.10
MATRIX_BATCH_SIZE = 4

PRISMA_8B_DV = 1152
PRISMA_8B_DFF_V = 4304
PRISMA_8B_LV = 27
PRISMA_8B_PATCH = 14

PRISMA_8B_D = 4096
PRISMA_8B_LAYERS = 32
PRISMA_8B_HEADS = 32
PRISMA_8B_KV_HEADS = 8
PRISMA_8B_DK = PRISMA_8B_D // PRISMA_8B_HEADS  # 128
PRISMA_8B_DFF = 14336
PRISMA_8B_KV_BYTES_PER_TOKEN = 2 * PRISMA_8B_LAYERS * PRISMA_8B_KV_HEADS * PRISMA_8B_DK * 2  # 131_072 B = 128 KiB
PRISMA_8B_KV_MIB_PER_TOKEN = PRISMA_8B_KV_BYTES_PER_TOKEN / (1024 * 1024)  # 0.125 MiB
REF_TEXT_TOKENS = 128


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _softmax(vals: Sequence[float]) -> list[float]:
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps)
    return [e / s for e in exps]


def _js_round(x: float) -> int:
    return int(math.floor(x + 0.5))


@dataclass(frozen=True)
class ContrastiveMatrixResult:
    loss_type: str
    temperature: float
    logit_scale: float
    siglip_bias: float
    hard_negative_sim: float
    infonce_probs: tuple[tuple[float, ...], ...]
    siglip_probs: tuple[tuple[float, ...], ...]
    infonce_loss: float
    siglip_loss: float
    infonce_diag_prob: float
    siglip_diag_prob: float
    normalized_entropy: float
    infonce_hard_neg_grad: float
    infonce_easy_neg_grad: float
    siglip_hard_neg_grad: float
    siglip_easy_neg_grad: float
    hard_to_easy_grad_ratio: float


def compute_contrastive_matrix(
    loss_type: str = "infonce",
    temperature: float = 0.07,
    siglip_bias: float = -10.0,
    hard_negative_sim: float = 0.60,
) -> ContrastiveMatrixResult:
    """Espelho exato de computeContrastiveMatrix em contrastive-clip-lab.tsx."""
    tau = max(0.01, min(0.5, temperature))
    bias = max(-15.0, min(0.0, siglip_bias))
    hard_sim = max(0.0, min(0.95, hard_negative_sim))
    logit_scale = 1.0 / tau

    cos_mat: list[list[float]] = []
    for i in range(MATRIX_BATCH_SIZE):
        row: list[float] = []
        for j in range(MATRIX_BATCH_SIZE):
            if i == j:
                row.append(POSITIVE_DIAG_SIM)
            elif (i // 2) == (j // 2):
                row.append(hard_sim)
            else:
                row.append(EASY_NEGATIVE_SIM)
        cos_mat.append(row)

    infonce_probs = [_softmax([s * logit_scale for s in row]) for row in cos_mat]
    col_probs = [
        _softmax([cos_mat[i][j] * logit_scale for i in range(MATRIX_BATCH_SIZE)])
        for j in range(MATRIX_BATCH_SIZE)
    ]

    row_ce_sum = 0.0
    col_ce_sum = 0.0
    diag_sum = 0.0
    norm_ent_sum = 0.0
    max_ent = math.log(MATRIX_BATCH_SIZE)

    for i in range(MATRIX_BATCH_SIZE):
        pii = max(infonce_probs[i][i], 1e-15)
        qii = max(col_probs[i][i], 1e-15)
        row_ce_sum += -math.log(pii)
        col_ce_sum += -math.log(qii)
        diag_sum += infonce_probs[i][i]
        h = 0.0
        for j in range(MATRIX_BATCH_SIZE):
            p = infonce_probs[i][j]
            if p > 1e-15:
                h += -p * math.log(p)
        norm_ent_sum += h / max_ent

    infonce_loss = 0.5 * (row_ce_sum / MATRIX_BATCH_SIZE + col_ce_sum / MATRIX_BATCH_SIZE)
    infonce_diag_prob = diag_sum / MATRIX_BATCH_SIZE
    norm_entropy = max(0.0, min(1.0, norm_ent_sum / MATRIX_BATCH_SIZE))

    infonce_hard_grad = infonce_probs[0][1] * logit_scale
    infonce_easy_grad = infonce_probs[0][2] * logit_scale

    siglip_probs: list[list[float]] = []
    siglip_loss_sum = 0.0
    siglip_diag_sum = 0.0
    for i in range(MATRIX_BATCH_SIZE):
        prow: list[float] = []
        for j in range(MATRIX_BATCH_SIZE):
            logit = logit_scale * cos_mat[i][j] + bias
            prob = _stable_sigmoid(logit)
            prow.append(prob)
            z = 1.0 if i == j else -1.0
            siglip_loss_sum += _softplus(-z * logit)
            if i == j:
                siglip_diag_sum += prob
        siglip_probs.append(prow)

    siglip_loss = siglip_loss_sum / MATRIX_BATCH_SIZE
    siglip_diag_prob = siglip_diag_sum / MATRIX_BATCH_SIZE
    siglip_hard_grad = siglip_probs[0][1] * logit_scale
    siglip_easy_grad = siglip_probs[0][2] * logit_scale

    hard_grad = infonce_hard_grad if loss_type == "infonce" else siglip_hard_grad
    easy_grad = infonce_easy_grad if loss_type == "infonce" else siglip_easy_grad
    ratio = hard_grad / easy_grad if easy_grad > 1e-9 else 9999.0

    return ContrastiveMatrixResult(
        loss_type=loss_type,
        temperature=tau,
        logit_scale=logit_scale,
        siglip_bias=bias,
        hard_negative_sim=hard_sim,
        infonce_probs=tuple(tuple(r) for r in infonce_probs),
        siglip_probs=tuple(tuple(r) for r in siglip_probs),
        infonce_loss=infonce_loss,
        siglip_loss=siglip_loss,
        infonce_diag_prob=infonce_diag_prob,
        siglip_diag_prob=siglip_diag_prob,
        normalized_entropy=norm_entropy,
        infonce_hard_neg_grad=infonce_hard_grad,
        infonce_easy_neg_grad=infonce_easy_grad,
        siglip_hard_neg_grad=siglip_hard_grad,
        siglip_easy_neg_grad=siglip_easy_grad,
        hard_to_easy_grad_ratio=ratio,
    )


def prisma8b_prefill_flops(seq_len: int) -> int:
    """Espelho exato de prisma8bPrefillFlops em connector-budget-lab.tsx."""
    linear_per_tok_per_layer = 2 * (
        2 * PRISMA_8B_D * PRISMA_8B_D
        + 2 * PRISMA_8B_D * (PRISMA_8B_D * PRISMA_8B_KV_HEADS // PRISMA_8B_HEADS)
        + 3 * PRISMA_8B_D * PRISMA_8B_DFF
    )
    attn_quad_per_layer = 4 * seq_len * seq_len * PRISMA_8B_D
    return PRISMA_8B_LAYERS * (linear_per_tok_per_layer * seq_len + attn_quad_per_layer)


TEXT_ONLY_PREFILL_FLOPS = prisma8b_prefill_flops(REF_TEXT_TOKENS)


@dataclass(frozen=True)
class ConnectorBudgetResult:
    connector: str
    raw_patches: int
    query_count: int
    output_tokens: int
    compression_factor: float
    kv_cache_mib: float
    total_seq_tokens: int
    relative_prefill_flops: float
    prefill_tflops: float
    ocr_score: int


def compute_connector_budget(
    connector: str = "patch_merger",
    raw_patches: int = 1024,
    query_count: int = 64,
) -> ConnectorBudgetResult:
    """Espelho exato de computeConnectorBudget em connector-budget-lab.tsx."""
    nv = max(256, min(4096, raw_patches))
    q = max(32, min(256, query_count))

    if connector == "mlp":
        out_toks = nv
        ocr = _js_round(max(90.0, min(98.0, 90.0 + 8.0 * min(1.0, nv / 1024.0))))
    elif connector == "patch_merger":
        out_toks = math.ceil(nv / 4)
        ocr = _js_round(max(80.0, min(90.0, 80.0 + 10.0 * min(1.0, nv / 1024.0))))
    elif connector == "perceiver":
        out_toks = q
        ratio = q / nv
        ocr = _js_round(max(38.0, min(76.0, 38.0 + 42.0 * min(1.0, math.sqrt(ratio * 4.0)))))
    else:  # qformer
        out_toks = q
        ratio = q / nv
        ocr = _js_round(max(30.0, min(66.0, 30.0 + 36.0 * min(1.0, math.sqrt(ratio * 4.0)))))

    comp = nv / out_toks
    kv_mib = out_toks * PRISMA_8B_KV_MIB_PER_TOKEN
    tot_seq = out_toks + REF_TEXT_TOKENS
    flops = prisma8b_prefill_flops(tot_seq)
    rel_flops = flops / TEXT_ONLY_PREFILL_FLOPS
    tflops = flops / 1e12

    return ConnectorBudgetResult(
        connector=connector,
        raw_patches=nv,
        query_count=q,
        output_tokens=out_toks,
        compression_factor=comp,
        kv_cache_mib=kv_mib,
        total_seq_tokens=tot_seq,
        relative_prefill_flops=rel_flops,
        prefill_tflops=tflops,
        ocr_score=ocr,
    )


def vit_block_flops(n_tokens: int, d_v: int, d_ff: int) -> int:
    """FLOPs de um bloco ViT: N*(8*d_v^2 + 4*d_v*d_ff) + 4*N^2*d_v."""
    return n_tokens * (8 * d_v * d_v + 4 * d_v * d_ff) + 4 * n_tokens * n_tokens * d_v


def siglip_so400m_tile_flops(n_patches: int) -> int:
    """FLOPs totais (PatchEmbed + 27 blocos) de um tile no SigLIP-SO400M (P=14, C=3)."""
    patch_embed = 2 * n_patches * (PRISMA_8B_PATCH * PRISMA_8B_PATCH * 3) * PRISMA_8B_DV
    blocks = PRISMA_8B_LV * vit_block_flops(n_patches, PRISMA_8B_DV, PRISMA_8B_DFF_V)
    return patch_embed + blocks


def hybrid_mask_stats(t_tot: int, nv_list: Sequence[int]) -> tuple[int, int, int, float]:
    """Retorna (A_causal, pares_extras, A_hib, delta_rel_pct) para blocos visuais disjuntos."""
    a_causal = t_tot * (t_tot + 1) // 2
    extras = sum(nv * (nv - 1) // 2 for nv in nv_list)
    a_hib = a_causal + extras
    delta_pct = 100.0 * extras / a_causal
    return a_causal, extras, a_hib, delta_pct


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
# Verificacoes dos 14 exercicios da Pratica II
# ============================================================================

def verify_ex_01() -> float:
    """Ex 1: Contrastive CLIP Lab — CLIP padrao vs SigLIP (b=-10, negativos dificeis)."""
    clip_std = compute_contrastive_matrix("infonce", 0.07, -10.0, 0.60)
    siglip_hard = compute_contrastive_matrix("siglip", 0.07, -10.0, 0.78)

    # (a) CLIP padrao (tau=0.07, s_hard=0.60)
    assert math.isclose(round(clip_std.infonce_diag_prob * 100.0, 2), 97.26, abs_tol=1e-12)
    assert math.isclose(round(clip_std.infonce_probs[0][1], 4), 0.0273, abs_tol=1e-12)
    assert math.isclose(round(clip_std.infonce_loss, 4), 0.0278, abs_tol=1e-12)
    assert math.isclose(round(clip_std.infonce_hard_neg_grad, 4), 0.3907, abs_tol=1e-12)

    # (b) SigLIP (b=-10, tau=0.07, s_hard=0.78)
    s_star = -siglip_hard.siglip_bias * siglip_hard.temperature
    assert math.isclose(s_star, 0.70, abs_tol=1e-12)
    t_scale = 1.0 / 0.07
    u_pos = t_scale * 0.85 - 10.0  # 15/7 ~ 2.142857
    u_hard = t_scale * 0.78 - 10.0  # 8/7 ~ 1.142857
    u_easy = t_scale * 0.10 - 10.0  # -60/7 ~ -8.571429
    assert math.isclose(u_pos, 15.0 / 7.0, rel_tol=1e-12)
    assert math.isclose(u_hard, 8.0 / 7.0, rel_tol=1e-12)
    assert math.isclose(u_easy, -60.0 / 7.0, rel_tol=1e-12)

    assert math.isclose(round(siglip_hard.siglip_diag_prob, 4), 0.8950, abs_tol=1e-12)
    assert math.isclose(round(siglip_hard.siglip_probs[0][1], 4), 0.7582, abs_tol=1e-12)
    assert math.isclose(round(siglip_hard.siglip_loss, 4), 1.5310, abs_tol=1e-12)

    expected = round(siglip_hard.siglip_hard_neg_grad, 2)  # 10.83
    assert math.isclose(expected, 10.83, abs_tol=1e-12)

    # Comparacao com InfoNCE na mesma matriz (s_hard=0.78, tau=0.07)
    assert math.isclose(round(siglip_hard.infonce_hard_neg_grad, 2), 3.84, abs_tol=1e-12)

    # Traps para expected = 10.83
    trap_prob_only = round(siglip_hard.siglip_probs[0][1], 2)  # 0.76 (esqueceu multiplicar por t = 1/tau)
    trap_infonce = round(siglip_hard.infonce_hard_neg_grad, 2)  # 3.84 (calculou InfoNCE em vez de SigLIP)
    trap_pos_grad = round((1.0 - siglip_hard.siglip_diag_prob) * t_scale, 2)  # 1.50 (gradiente da diagonal positiva)
    trap_div_b = round(siglip_hard.siglip_hard_neg_grad / 4.0, 2)  # 2.71 (dividiu por B = 4 alem da escala por celula)
    assert (trap_prob_only, trap_infonce, trap_pos_grad, trap_div_b) == (0.76, 3.84, 1.50, 2.71)

    _assert_disjoint_intervals(
        "pratica-parte-02-ex-01",
        expected=expected,
        tol_abs=0.05,
        traps=[(trap_prob_only, 0.05), (trap_infonce, 0.05), (trap_pos_grad, 0.05), (trap_div_b, 0.05)],
    )
    return expected


def verify_ex_02() -> float:
    """Ex 2: Cadeia de variacao no Connector Budget Lab (LLaVA MLP, Qwen2-VL PatchMerger, BLIP-2/Flamingo)."""
    llava = compute_connector_budget("mlp", 2304, 64)
    qwen = compute_connector_budget("patch_merger", 2304, 64)
    blip = compute_connector_budget("qformer", 1024, 64)
    perc_low = compute_connector_budget("perceiver", 1024, 64)
    perc_high = compute_connector_budget("perceiver", 2304, 64)

    assert (llava.output_tokens, llava.kv_cache_mib) == (2304, 288.0)
    assert (qwen.output_tokens, qwen.kv_cache_mib) == (576, 72.0)
    assert (blip.output_tokens, blip.kv_cache_mib) == (64, 8.0)
    assert (perc_low.output_tokens, perc_low.kv_cache_mib) == (64, 8.0)
    assert (perc_high.output_tokens, perc_high.kv_cache_mib) == (64, 8.0)

    assert math.isclose(round(llava.relative_prefill_flops, 2), 20.64, abs_tol=1e-12)
    assert math.isclose(round(qwen.relative_prefill_flops, 2), 5.62, abs_tol=1e-12)
    assert math.isclose(round(blip.relative_prefill_flops, 2), 1.50, abs_tol=1e-12)
    assert math.isclose(round(llava.prefill_tflops, 2), 37.05, abs_tol=1e-12)
    assert math.isclose(round(qwen.prefill_tflops, 2), 10.09, abs_tol=1e-12)
    assert math.isclose(round(blip.prefill_tflops, 2), 2.70, abs_tol=1e-12)
    assert (llava.ocr_score, qwen.ocr_score, blip.ocr_score, perc_low.ocr_score, perc_high.ocr_score) == (
        98,
        90,
        48,
        59,
        52,
    )

    # Item (d): mascara hibrida com T_txt = 256 em Qwen2-VL (N_v'=576) vs BLIP-2 (N_v'=64)
    ac_q, ex_q, ah_q, d_q = hybrid_mask_stats(576 + 256, [576])
    ac_b, ex_b, ah_b, d_b = hybrid_mask_stats(64 + 256, [64])
    assert (ac_q, ex_q, ah_q) == (346_528, 165_600, 512_128)
    assert (ac_b, ex_b, ah_b) == (51_360, 2_016, 53_376)
    assert math.isclose(round(d_q, 2), 47.79, abs_tol=1e-12)
    assert math.isclose(round(d_b, 2), 3.93, abs_tol=1e-12)

    # Oraculo: KV cache visual em MiB do Qwen2-VL (PatchMerger 2x2) sobre 2304 patches = 72.0 MiB
    expected = qwen.kv_cache_mib  # 72.0
    trap_mlp = llava.kv_cache_mib  # 288.0
    trap_div2 = 288.0 / 2.0  # 144.0
    trap_q64 = blip.kv_cache_mib  # 8.0
    trap_no_kv2 = 36.0  # esqueceu fator 2 de K e V
    assert (trap_mlp, trap_div2, trap_q64, trap_no_kv2) == (288.0, 144.0, 8.0, 36.0)

    _assert_disjoint_intervals(
        "pratica-parte-02-ex-02",
        expected=expected,
        tol_abs=0.1,
        traps=[(trap_mlp, 0.1), (trap_div2, 0.1), (trap_q64, 0.1), (trap_no_kv2, 0.1)],
    )
    return expected


def verify_ex_03() -> float:
    """Ex 3: Invariancia sob modality gap ortogonal (delta=0.60) no CLIP e no SigLIP."""
    delta = 0.60
    one_minus_d2 = 1.0 - delta * delta  # 0.64
    d2 = delta * delta  # 0.36
    tau = 0.10
    t = 1.0 / tau  # 10.0
    b = -10.0

    # (a) Cossenos deslocados para c_pos = 0.85 e c_neg = 0.25
    c_pos, c_neg = 0.85, 0.25
    c_pos_gap = one_minus_d2 * c_pos - d2  # 0.544 - 0.36 = 0.184
    c_neg_gap = one_minus_d2 * c_neg - d2  # 0.160 - 0.36 = -0.200
    assert math.isclose(c_pos_gap, 0.184, abs_tol=1e-12)
    assert math.isclose(c_neg_gap, -0.200, abs_tol=1e-12)

    # (b) Temperatura compensada tau' e t' = 1/tau'
    tau_prime = one_minus_d2 * tau  # 0.064
    t_prime = 1.0 / tau_prime  # 15.625
    assert math.isclose(tau_prime, 0.064, abs_tol=1e-12)
    assert math.isclose(t_prime, 15.625, abs_tol=1e-12)

    # (c) Vies compensado b' no SigLIP para manter u_ij = t*c_ij + b exato!
    # u'_ij = t' * ((1-d^2)*c_ij - d^2) + b' = t*c_ij - t'*d^2 + b'
    # Logo b' = b + t' * d^2 = b + t * d^2 / (1 - d^2) = -10 + 15.625 * 0.36 = -10 + 5.625 = -4.375
    b_prime = b + t_prime * d2
    assert math.isclose(b_prime, -4.375, abs_tol=1e-12)

    # Confirmacao numerica em PyTorch sobre lote sintetico B=8
    torch.manual_seed(2026)
    B_batch, d_e = 8, 16
    v = F.normalize(torch.randn(B_batch, d_e, dtype=torch.float64), dim=-1)
    t_emb = F.normalize(torch.randn(B_batch, d_e, dtype=torch.float64), dim=-1)
    c_scale = math.sqrt(one_minus_d2)
    v_gap = torch.cat([c_scale * v, torch.full((B_batch, 1), delta, dtype=torch.float64)], dim=-1)
    t_gap = torch.cat([c_scale * t_emb, torch.full((B_batch, 1), -delta, dtype=torch.float64)], dim=-1)

    u_orig = t * (v @ t_emb.T) + b
    u_fixed = t_prime * (v_gap @ t_gap.T) + b_prime
    assert torch.allclose(u_orig, u_fixed, atol=1e-12)

    # Se mantivesse b = -10.0 sem compensar, todos os logits cairiam em -5.625
    u_unfixed = t_prime * (v_gap @ t_gap.T) + b
    assert torch.allclose(u_orig - u_unfixed, torch.full_like(u_orig, 5.625), atol=1e-12)

    # Traps para expected = -4.375
    trap_sub = b - t_prime * d2  # -15.625 (sinal errado ou divisao b/(1-d^2), coincidentes quando b=-t)
    trap_old_t = b + t * d2  # -6.400 (usou t antigo ou b*(1-d^2), coincidentes quando b=-t)
    trap_only_shift = 5.625  # informou apenas o deslocamento +5.625 sem somar a b = -10
    trap_linear_delta = b + t_prime * delta  # -0.625 (usou delta em vez de delta^2)
    assert math.isclose(trap_sub, b / one_minus_d2, abs_tol=1e-12)
    assert math.isclose(trap_old_t, b * one_minus_d2, abs_tol=1e-12)
    assert math.isclose(trap_sub, -15.625, abs_tol=1e-12)
    assert math.isclose(trap_old_t, -6.4, abs_tol=1e-12)
    assert math.isclose(trap_only_shift, 5.625, abs_tol=1e-12)
    assert math.isclose(trap_linear_delta, -0.625, abs_tol=1e-12)

    _assert_disjoint_intervals(
        "pratica-parte-02-ex-03",
        expected=b_prime,
        tol_abs=0.01,
        traps=[(trap_sub, 0.01), (trap_old_t, 0.01), (trap_only_shift, 0.01), (trap_linear_delta, 0.01)],
    )
    return b_prime


def verify_ex_04() -> None:
    """Ex 4: Construct — SigLIP-SO400M (sem MAP) + PatchMerger 2x2 em grade retangular 20x30."""
    H, W, P = 280, 420, 14
    gh, gw = H // P, W // P
    assert (gh, gw) == (20, 30)
    nv = gh * gw
    assert nv == 600
    nv_out = (gh // 2) * (gw // 2)
    assert nv_out == 150

    d_v, d_mid, d = 1152, 4096, 4096
    # Parametros com LayerNorm(d_v) + Linear(4*d_v, d_mid) + Linear(d_mid, d)
    params_pm = 2 * d_v + d_mid * (4 * d_v + 1) + d * (d_mid + 1)
    assert params_pm == 35_662_080

    # Verificacao dos 4 indices 1D que formam o bloco (r=1, c=2) na grade fundida 10x15
    # Linhas 2*r = 2 e 2*r+1 = 3; colunas 2*c = 4 e 2*c+1 = 5
    idx_tl = 2 * gw + 4  # 64
    idx_tr = 2 * gw + 5  # 65
    idx_bl = 3 * gw + 4  # 94
    idx_br = 3 * gw + 5  # 95
    assert (idx_tl, idx_tr, idx_bl, idx_br) == (64, 65, 94, 95)

    # Confirmacao exata em PyTorch com marcador de indice
    ids = torch.arange(nv).view(1, nv, 1)
    merged = ids.view(1, gh // 2, 2, gw // 2, 2, 1).permute(0, 1, 3, 2, 4, 5).reshape(1, nv_out, 4)
    block_1d_pos = 1 * (gw // 2) + 2  # 17
    assert block_1d_pos == 17
    assert merged[0, block_1d_pos].tolist() == [64, 65, 94, 95]

    # Contraste com o reshape 1D errado na mesma posicao 17: [68, 69, 70, 71]
    wrong = ids.reshape(1, nv_out, 4)
    assert wrong[0, block_1d_pos].tolist() == [68, 69, 70, 71]


def verify_ex_05() -> None:
    """Ex 5: Claim eval — zero-shot com vies b, memoria chunked D vs D^2 e normalizacao l2 no SigLIP."""
    # (a) Verdadeira: sigma(t*s + b) e estritamente crescente em s para t > 0
    t = 10.0
    sims = np.array([0.22, 0.35, 0.18, 0.31])
    for b in (-15.0, -10.0, 0.0, 5.0):
        probs = np.array([_stable_sigmoid(t * float(s) + b) for s in sims])
        assert int(np.argmax(probs)) == int(np.argmax(sims)) == 1

    # (b) Falsa: em B=32768, D=16, fatiamento por linhas ocupa 4*(B^2/D) = 256 MiB, chunked ocupa 4*(B/D)^2 = 16 MiB
    B_val, D_val = 32_768, 16
    mem_row_sharded_mib = 4 * (B_val // D_val) * B_val / (1024 ** 2)
    mem_chunked_mib = 4 * ((B_val // D_val) ** 2) / (1024 ** 2)
    assert math.isclose(mem_row_sharded_mib, 256.0, abs_tol=1e-12)
    assert math.isclose(mem_chunked_mib, 16.0, abs_tol=1e-12)
    assert math.isclose(mem_row_sharded_mib / mem_chunked_mib, float(D_val), abs_tol=1e-12)

    # (c) Falsa: sem normalizacao l2, inflar ||v|| = ||t|| = R faz u_ii = t*R^2*c_ii + b -> +inf
    # mesmo para c_ii = 0.05 (quase ortogonal!), zerando a perda sem alinhar o angulo
    c_small = 0.05
    loss_r1 = _softplus(-(10.0 * (1.0 ** 2) * c_small - 10.0))
    loss_r20 = _softplus(-(10.0 * (20.0 ** 2) * c_small - 10.0))
    assert loss_r1 > 9.0 and loss_r20 < 1e-40


def verify_ex_06() -> float:
    """Ex 6: Orcamento integrado Prisma-8B em imagem 560x560 (P=14) + PatchMerger 2x2 + mascara hibrida."""
    H, W, P = 560, 560, 14
    gh, gw = H // P, W // P
    assert (gh, gw) == (40, 40)
    nv = gh * gw  # 1600
    nv_prime = nv // 4  # 400
    assert (nv, nv_prime) == (1600, 400)

    kv_pm_mib = nv_prime * PRISMA_8B_KV_MIB_PER_TOKEN  # 50.0 MiB
    kv_ef_mib = nv * PRISMA_8B_KV_MIB_PER_TOKEN  # 200.0 MiB
    assert math.isclose(kv_pm_mib, 50.0, abs_tol=1e-12)
    assert math.isclose(kv_ef_mib, 200.0, abs_tol=1e-12)

    t_sys, t_prompt, t_resp = 24, 112, 64
    t_txt = t_sys + t_prompt + t_resp  # 200
    t_tot = nv_prime + t_txt  # 600
    assert (t_txt, t_tot) == (200, 600)

    a_causal, extras, a_hib, delta_pct = hybrid_mask_stats(t_tot, [nv_prime])
    assert (a_causal, extras, a_hib) == (180_300, 79_800, 260_100)
    expected = round(delta_pct, 2)  # 44.26
    assert math.isclose(expected, 44.26, abs_tol=1e-12)

    # Em early fusion sem compressao (N_v'=1600, T_tot=1800)
    ac_ef, ex_ef, ah_ef, d_ef = hybrid_mask_stats(nv + t_txt, [nv])
    assert (ac_ef, ex_ef, ah_ef) == (1_620_900, 1_279_200, 2_900_100)
    assert math.isclose(round(d_ef, 2), 78.92, abs_tol=1e-12)

    # Traps para expected = 44.26 (%)
    trap_div_t2 = round(100.0 * extras / (t_tot * t_tot), 2)  # 22.17 (dividiu por T_tot^2)
    trap_no_half = round(100.0 * (nv_prime * (nv_prime - 1)) / a_causal, 2)  # 88.52 (esqueceu /2 nos pares extras)
    trap_asymp = round(100.0 * (nv_prime / t_tot) ** 2, 2)  # 44.44 (usou aproximacao (N_v'/T_tot)^2)
    trap_div_ahib = round(100.0 * extras / a_hib, 2)  # 30.68 (dividiu por A_hib em vez de A_causal)
    trap_ef = round(d_ef, 2)  # 78.92 (esqueceu compressao 2x2 do PatchMerger)
    assert (trap_div_t2, trap_no_half, trap_asymp, trap_div_ahib, trap_ef) == (
        22.17,
        88.52,
        44.44,
        30.68,
        78.92,
    )

    _assert_disjoint_intervals(
        "pratica-parte-02-ex-06",
        expected=expected,
        tol_abs=0.05,
        traps=[
            (trap_div_t2, 0.05),
            (trap_no_half, 0.05),
            (trap_asymp, 0.05),
            (trap_div_ahib, 0.05),
            (trap_ef, 0.05),
        ],
    )
    return expected


def verify_ex_07() -> None:
    """Ex 7: Critique — 3 bugs silenciosos no pipeline CLIP + PatchMerger + mascara hibrida."""
    # Bug 1: sem normalizacao l2 e sem clamp em logit_scale
    torch.manual_seed(10)
    v_raw = torch.randn(4, 32) * 10.0
    t_raw = torch.randn(4, 32) * 10.0
    assert (v_raw @ t_raw.T).abs().max().item() > 100.0
    v_norm = F.normalize(v_raw, dim=-1)
    t_norm = F.normalize(t_raw, dim=-1)
    assert (v_norm @ t_norm.T).abs().max().item() <= 1.0 + 1e-6

    # Bug 2: reshape 1D agrupa [0,1,2,3] em vez de [0,1,4,5] em grade 4x4
    gh, gw, dv = 4, 4, 2
    grid = torch.arange(gh * gw).view(1, gh * gw, 1).expand(1, gh * gw, dv)
    buggy = grid.reshape(1, 4, 4 * dv)
    fixed = grid.view(1, gh // 2, 2, gw // 2, 2, dv).permute(0, 1, 3, 2, 4, 5).reshape(1, 4, 4 * dv)
    assert buggy[0, 0, ::dv].tolist() == [0, 1, 2, 3]
    assert fixed[0, 0, ::dv].tolist() == [0, 1, 4, 5]

    # Bug 3: mask[:, v0:v0+nv] = 0.0 vaza imagem para o sistema [0:v0]
    t_tot, v0, nv = 12, 3, 4
    m_bug = torch.triu(torch.full((t_tot, t_tot), float("-inf")), diagonal=1)
    m_bug[:, v0 : v0 + nv] = 0.0
    # Entradas vazadas no sistema: v0 * nv = 3 * 4 = 12 entradas que deveriam ser -inf
    leaked = int((m_bug[:v0, v0 : v0 + nv] == 0.0).sum().item())
    assert leaked == 12

    m_fix = torch.triu(torch.full((t_tot, t_tot), float("-inf")), diagonal=1)
    m_fix[v0 : v0 + nv, v0 : v0 + nv] = 0.0
    assert int((m_fix[:v0, v0 : v0 + nv] == 0.0).sum().item()) == 0
    assert int((m_fix == 0.0).sum().item()) == (12 * 13 // 2) + (4 * 3 // 2) == 84


def verify_ex_08() -> float:
    """Ex 8: Cadeia de variacao no contrastive-clip-lab (s_hard=0.75, tau=0.05 vs 0.25, b=-12 vs -15)."""
    c_low = compute_contrastive_matrix("infonce", 0.05, -12.0, 0.75)
    c_high = compute_contrastive_matrix("infonce", 0.25, -12.0, 0.75)
    s_b12 = compute_contrastive_matrix("siglip", 0.05, -12.0, 0.75)
    s_b15 = compute_contrastive_matrix("siglip", 0.05, -15.0, 0.75)

    # (a) InfoNCE em tau=0.05 vs tau=0.25 (s_hard=0.75)
    # Em tau=0.05 (t=20): logits = [17, 15, 2, 2], diffs = [0, -2, -15, -15]
    assert math.isclose(round(c_low.infonce_diag_prob, 4), 0.8808, abs_tol=1e-12)
    assert math.isclose(round(c_low.infonce_probs[0][1], 4), 0.1192, abs_tol=1e-12)
    assert math.isclose(round(c_low.infonce_loss, 4), 0.1269, abs_tol=1e-12)
    assert math.isclose(round(c_low.infonce_hard_neg_grad, 4), 2.3841, abs_tol=1e-12)
    # Razao dificil/facil = exp((0.75 - 0.10)/0.05) = exp(13) = 442_413.39
    assert math.isclose(c_low.hard_to_easy_grad_ratio, math.exp(13.0), rel_tol=1e-9)

    # Em tau=0.25 (t=4): logits = [3.4, 3.0, 0.4, 0.4], diffs = [0, -0.4, -3.0, -3.0]
    assert math.isclose(round(c_high.infonce_diag_prob, 4), 0.5650, abs_tol=1e-12)
    assert math.isclose(round(c_high.infonce_loss, 4), 0.5709, abs_tol=1e-12)
    assert math.isclose(c_high.hard_to_easy_grad_ratio, math.exp(2.6), rel_tol=1e-9)
    assert math.isclose(round(c_high.hard_to_easy_grad_ratio, 2), 13.46, abs_tol=1e-12)

    # (b) SigLIP em tau=0.05 (t=20): b=-12 (s*=0.60) vs b=-15 (s*=0.75)
    # b=-12: u_pos = 5, u_hard = 3, u_easy = -10
    assert math.isclose(20.0 * 0.85 - 12.0, 5.0, abs_tol=1e-12)
    assert math.isclose(20.0 * 0.75 - 12.0, 3.0, abs_tol=1e-12)
    assert math.isclose(20.0 * 0.10 - 12.0, -10.0, abs_tol=1e-12)
    assert math.isclose(round(s_b12.siglip_diag_prob, 4), 0.9933, abs_tol=1e-12)
    assert math.isclose(round(s_b12.siglip_probs[0][1], 4), 0.9526, abs_tol=1e-12)
    assert math.isclose(round(s_b12.siglip_hard_neg_grad, 2), 19.05, abs_tol=1e-12)
    assert math.isclose(round(s_b12.siglip_loss, 4), 3.0554, abs_tol=1e-12)

    # b=-15: u_pos = 2, u_hard = 0, u_easy = -13
    assert math.isclose(20.0 * 0.85 - 15.0, 2.0, abs_tol=1e-12)
    assert math.isclose(20.0 * 0.75 - 15.0, 0.0, abs_tol=1e-12)
    assert math.isclose(20.0 * 0.10 - 15.0, -13.0, abs_tol=1e-12)
    assert math.isclose(round(s_b15.siglip_diag_prob, 4), 0.8808, abs_tol=1e-12)
    assert math.isclose(s_b15.siglip_probs[0][1], 0.5, abs_tol=1e-12)
    assert math.isclose(s_b15.siglip_hard_neg_grad, 10.0, abs_tol=1e-12)
    assert math.isclose(round(s_b15.siglip_loss, 4), 0.8201, abs_tol=1e-12)

    # Oraculo: perda SigLIP em tau=0.05, b=-12.0, s_hard=0.75 -> 3.055 (3 casas)
    expected = round(s_b12.siglip_loss, 3)  # 3.055
    assert math.isclose(expected, 3.055, abs_tol=1e-12)

    # Traps para expected = 3.055
    trap_div_b2 = round(s_b12.siglip_loss / 4.0, 3)  # 0.764 (dividiu por B^2 = 16 em vez de B = 4)
    trap_sum_total = round(s_b12.siglip_loss * 4.0, 3)  # 12.222 (esqueceu dividir por B = 4)
    trap_b15 = round(s_b15.siglip_loss, 3)  # 0.820 (calculou para b = -15.0 em vez de b = -12.0)
    trap_infonce = round(c_low.infonce_loss, 3)  # 0.127 (calculou InfoNCE em vez de SigLIP)
    assert (trap_div_b2, trap_sum_total, trap_b15, trap_infonce) == (0.764, 12.222, 0.820, 0.127)

    # Tolerancia 0.0055 aceita arredondamento intermediario de 2-4 casas (3.055..3.060),
    # mas rejeita quem omitir o termo positivo da diagonal (ln(1+e^3) ~= 3.0486).
    only_hard_term = _softplus(3.0)
    assert abs(only_hard_term - expected) > 0.0055

    _assert_disjoint_intervals(
        "pratica-parte-02-ex-08",
        expected=expected,
        tol_abs=0.0055,
        traps=[(trap_div_b2, 0.01), (trap_sum_total, 0.05), (trap_b15, 0.01), (trap_infonce, 0.01)],
    )
    return expected


def verify_ex_09() -> None:
    """Ex 9: Construct — Mascara multi-imagem hibrida + prefix caching + conectores heterogeneos."""
    t_tot = 500
    n1, n2 = 256, 64
    a_causal, extras, a_hib, delta_pct = hybrid_mask_stats(t_tot, [n1, n2])
    assert a_causal == 125_250
    assert n1 * (n1 - 1) // 2 == 32_640
    assert n2 * (n2 - 1) // 2 == 2_016
    assert extras == 34_656
    assert a_hib == 159_906
    assert math.isclose(round(delta_pct, 2), 27.67, abs_tol=1e-12)

    # Teste PyTorch de invariancia de KV cache da imagem 1 sob troca da imagem 2 e da pergunta
    torch.manual_seed(9)
    d = 16
    t_small = 14
    spans = [(2, 4), (8, 3)]  # img1 em [2,6), img2 em [8,11)

    def build_multi_image_prefix_mask(t_len: int, img_spans: Sequence[tuple[int, int]]) -> torch.Tensor:
        m = torch.triu(torch.full((t_len, t_len), float("-inf")), diagonal=1)
        for s, n in img_spans:
            m[s : s + n, s : s + n] = 0.0
        return m

    mask = build_multi_image_prefix_mask(t_small, spans)
    assert int((mask == 0.0).sum().item()) == (14 * 15 // 2) + (4 * 3 // 2) + (3 * 2 // 2) == 114

    x1 = torch.randn(1, t_small, d)
    x2 = x1.clone()
    x2[:, 6:, :] = torch.randn(1, t_small - 6, d)  # muda texto intermediario, img2 e resposta

    w_q = nn.Linear(d, d, bias=False)
    w_k = nn.Linear(d, d, bias=False)
    w_v = nn.Linear(d, d, bias=False)
    with torch.no_grad():
        o1 = F.scaled_dot_product_attention(w_q(x1), w_k(x1), w_v(x1), attn_mask=mask)
        o2 = F.scaled_dot_product_attention(w_q(x2), w_k(x2), w_v(x2), attn_mask=mask)
    assert torch.allclose(o1[:, :6, :], o2[:, :6, :], atol=1e-6)  # sistema + img1 100% invariantes!
    assert not torch.allclose(o1[:, 8:11, :], o2[:, 8:11, :], atol=1e-3)


def verify_ex_10() -> None:
    """Ex 10: Claim eval — parametros PatchMerger vs MLP, cache hibrido restrito a V, perda discreta."""
    # (a) Falsa: no Prisma-8B, PatchMerger (35.66M) tem MAIS parametros que MLP (21.50M)
    dv, d = PRISMA_8B_DV, PRISMA_8B_D
    p_mlp = d * (dv + 1) + d * (d + 1)
    p_pm = 2 * dv + d * (4 * dv + 1) + d * (d + 1)
    assert p_mlp == 21_504_000 and p_pm == 35_662_080
    assert p_pm > p_mlp
    delta_params = p_pm - p_mlp
    assert delta_params == 2 * dv + 3 * dv * d == 14_158_080

    # (b) Verdadeira: verificado na invariancia de estados visuais sob mascara restrita a V
    torch.manual_seed(10)
    mask = torch.triu(torch.full((10, 10), float("-inf")), diagonal=1)
    mask[2:6, 2:6] = 0.0
    x_a = torch.randn(1, 10, 8)
    x_b = x_a.clone()
    x_b[:, 6:, :] = torch.randn(1, 4, 8)  # muda a pergunta
    with torch.no_grad():
        y_a = F.scaled_dot_product_attention(x_a, x_a, x_a, attn_mask=mask)
        y_b = F.scaled_dot_product_attention(x_b, x_b, x_b, attn_mask=mask)
    assert torch.allclose(y_a[:, 2:6, :], y_b[:, 2:6, :], atol=1e-6)


def verify_ex_11() -> float:
    """Ex 11: Cadeia de variacao quantitativa no Prisma-8B (N_v=3072, Q=128, T_txt=128)."""
    nv, q = 3072, 128
    mlp = compute_connector_budget("mlp", nv, q)
    pm = compute_connector_budget("patch_merger", nv, q)
    perc = compute_connector_budget("perceiver", nv, q)

    # (a) Prompt so-texto T_txt = 128
    lin_per_tok = 32 * 2 * (2 * 4096**2 + 2 * 4096 * 1024 + 3 * 4096 * 14336)
    assert lin_per_tok == 13_958_643_712
    attn_txt = 32 * 4 * (128**2) * 4096
    assert attn_txt == 8_589_934_592
    assert TEXT_ONLY_PREFILL_FLOPS == lin_per_tok * 128 + attn_txt == 1_795_296_329_728
    txt_tflops = TEXT_ONLY_PREFILL_FLOPS / 1e12
    assert math.isclose(round(txt_tflops, 4), 1.7953, abs_tol=1e-12)

    # (b) Comparacao dos tres conectores em N_v = 3072, Q = 128
    assert (mlp.output_tokens, pm.output_tokens, perc.output_tokens) == (3072, 768, 128)
    assert (mlp.kv_cache_mib, pm.kv_cache_mib, perc.kv_cache_mib) == (384.0, 96.0, 16.0)
    assert (mlp.total_seq_tokens, pm.total_seq_tokens, perc.total_seq_tokens) == (3200, 896, 256)

    assert math.isclose(round(mlp.prefill_tflops, 2), 50.04, abs_tol=1e-12)
    assert math.isclose(round(pm.prefill_tflops, 2), 12.93, abs_tol=1e-12)
    assert math.isclose(round(perc.prefill_tflops, 2), 3.61, abs_tol=1e-12)
    lin_896_tflops = (lin_per_tok * 896) / 1e12
    attn_896_tflops = (32 * 4 * (896**2) * 4096) / 1e12
    assert math.isclose(round(lin_896_tflops, 4), 12.5069, abs_tol=1e-12)
    assert math.isclose(round(attn_896_tflops, 4), 0.4209, abs_tol=1e-12)
    assert math.isclose(round(lin_896_tflops + attn_896_tflops, 4), 12.9279, abs_tol=1e-12)

    assert math.isclose(round(mlp.relative_prefill_flops, 2), 27.87, abs_tol=1e-12)
    expected = round(pm.relative_prefill_flops, 2)  # 7.20
    assert math.isclose(expected, 7.20, abs_tol=1e-12)
    assert math.isclose(round(perc.relative_prefill_flops, 2), 2.01, abs_tol=1e-12)

    # (c) ViT SigLIP-SO400M (3 tiles de 1024 patches) + LLM (PatchMerger) vs Early Fusion (3072 tokens no LLM)
    vit_3tiles_tflops = (3 * siglip_so400m_tile_flops(1024)) / 1e12
    assert math.isclose(round(vit_3tiles_tflops, 2), 2.92, abs_tol=1e-12)
    modular_total_tflops = vit_3tiles_tflops + pm.prefill_tflops
    early_fusion_tflops = mlp.prefill_tflops  # mesmo T_tot = 3200 no LLM, sem ViT
    savings_factor = early_fusion_tflops / modular_total_tflops
    assert math.isclose(round(modular_total_tflops, 2), 15.85, abs_tol=1e-12)
    assert math.isclose(round(savings_factor, 2), 3.16, abs_tol=1e-12)

    # Traps para expected = 7.20 (x)
    trap_linear_only = round(896 / 128, 2)  # 7.00 (ignorou termo quadratico de atencao 4*L*T^2*d)
    trap_no_text = round(768 / 128, 2)  # 6.00 (esqueceu somar T_txt = 128 ao sequenciamento total)
    trap_mlp = round(mlp.relative_prefill_flops, 2)  # 27.87 (calculou para MLP sem fusao 2x2)
    trap_perc = round(perc.relative_prefill_flops, 2)  # 2.01 (calculou para Perceiver Q=128)
    trap_tflops = round(pm.prefill_tflops, 2)  # 12.93 (informou TFLOPs absolutos em vez do fator relativo)
    assert (trap_linear_only, trap_no_text, trap_mlp, trap_perc, trap_tflops) == (
        7.00,
        6.00,
        27.87,
        2.01,
        12.93,
    )

    _assert_disjoint_intervals(
        "pratica-parte-02-ex-11",
        expected=expected,
        tol_abs=0.05,
        traps=[
            (trap_linear_only, 0.05),
            (trap_no_text, 0.05),
            (trap_mlp, 0.1),
            (trap_perc, 0.05),
            (trap_tflops, 0.1),
        ],
    )
    return expected


def verify_ex_12() -> None:
    """Ex 12: Critique — 3 otimizacoes duvidosas (InfoNCE local, remover QK-Norm, pseudo-rotulos)."""
    # (I) InfoNCE local em B=32768, D=8: cada par ve b_loc - 1 = 4095 negativos em vez de 32767
    B_glob, D_gpus = 32_768, 8
    b_loc = B_glob // D_gpus
    neg_lost = (B_glob - 1) - (b_loc - 1)
    assert (b_loc, neg_lost) == (4096, 28_672)
    assert math.isclose(100.0 * neg_lost / (B_glob - 1), 87.50267, abs_tol=1e-4)

    # Piso ln(4096) vs ln(32768)
    assert math.isclose(round(math.log(b_loc), 4), 8.3178, abs_tol=1e-12)
    assert math.isclose(round(math.log(B_glob), 4), 10.3972, abs_tol=1e-12)

    # (II) Deriva de norma por fator gamma=4 eleva q^T k imagem-imagem em 16x; RMSNorm cancela gamma exatamente
    torch.manual_seed(12)
    d_k = 64
    q = torch.randn(d_k, dtype=torch.float64)
    k = torch.randn(d_k, dtype=torch.float64)
    gamma = 4.0
    raw_ratio = float(torch.dot(gamma * q, gamma * k) / torch.dot(q, k))
    assert math.isclose(raw_ratio, 16.0, rel_tol=1e-12)

    def rms_norm(x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt((x * x).mean())

    s_orig = float(torch.dot(rms_norm(q), rms_norm(k)) / math.sqrt(d_k))
    s_scaled = float(torch.dot(rms_norm(gamma * q), rms_norm(gamma * k)) / math.sqrt(d_k))
    assert math.isclose(s_orig, s_scaled, rel_tol=1e-12)


def verify_ex_13() -> None:
    """Ex 13: Claim eval — (a) Falso negativo perfeito em InfoNCE vs SigLIP; (b) Injetividade PatchMerger vs Perceiver."""
    # (a) Falso negativo perfeito: B=4, t=10 (tau=0.10), b=-5
    # Caso 1 (t_2 ortogonal): c = [1.0, 0.0, 0.0, 0.0]
    # Caso 2 (falso negativo t_2 = t_1): c = [1.0, 1.0, 0.0, 0.0]
    t = 10.0
    b = -5.0
    c_clean = [1.0, 0.0, 0.0, 0.0]
    c_fn = [1.0, 1.0, 0.0, 0.0]

    p_clean_nce = _softmax([t * c for c in c_clean])
    p_fn_nce = _softmax([t * c for c in c_fn])
    # Na InfoNCE, peso positivo (1 - P_11) salta de ~0.000136 para ~0.500023 (fator ~3672x)
    assert (1.0 - p_clean_nce[0]) < 2e-4
    assert math.isclose(round(1.0 - p_fn_nce[0], 6), 0.500023, abs_tol=1e-6)
    assert round((1.0 - p_fn_nce[0]) / (1.0 - p_clean_nce[0])) == 3672
    # E o peso sobre o 3o negativo t_3 cai exatamente pela metade (fator ~2x)
    assert math.isclose(p_fn_nce[2] / p_clean_nce[2], (math.exp(10.0) + 3.0) / (2.0 * math.exp(10.0) + 2.0), rel_tol=1e-12)
    assert math.isclose(p_fn_nce[2] / p_clean_nce[2], 0.5000, abs_tol=1e-3)

    # No SigLIP, sigma(t*c_1j + b) para j=1 e j=3 permanece rigorosamente identico!
    p_clean_sig = [_stable_sigmoid(t * c + b) for c in c_clean]
    p_fn_sig = [_stable_sigmoid(t * c + b) for c in c_fn]
    assert math.isclose(1.0 - p_clean_sig[0], 1.0 - p_fn_sig[0], abs_tol=1e-15)
    assert math.isclose(p_clean_sig[2], p_fn_sig[2], abs_tol=1e-15)

    # (b) Dimensoes e posto: N_v = 4*Q, d >= 4*d_v vs gargalo d_c = d_v
    Q, dv, d = 8, 12, 48
    nv = 4 * Q  # 32
    dom_dim = nv * dv  # 384
    pm_out_dim = Q * d  # 384
    perc_bottleneck_dim = Q * dv  # 96
    assert dom_dim == pm_out_dim == 384
    assert dom_dim - perc_bottleneck_dim == 3 * Q * dv == 288 > 0

    # Verifica injetividade de PatchMerger linear (W1 = I_{4*dv})
    rng = np.random.default_rng(13)
    h1 = rng.normal(size=(nv, dv))
    h2 = rng.normal(size=(nv, dv))
    pm1 = h1.reshape(Q, 4 * dv)
    pm2 = h2.reshape(Q, 4 * dv)
    assert np.allclose(pm1.reshape(nv, dv), h1)
    assert not np.allclose(pm1, pm2)


def verify_ex_14() -> None:
    """Ex 14: Fronteira da Parte II — Projeto ponta a ponta do Prisma-8B (cap04+cap05+cap06+cap07)."""
    # (a) Pre-treino contrastivo B=32768, D=64, d_e=1152
    B, D, d_e = 32_768, 64, 1152
    b_loc = B // D  # 512
    mem_clip_mib = 4 * B * B / (1024 ** 2)  # 4096.0 MiB = 4.0 GiB
    mem_siglip_mib = 4 * b_loc * b_loc / (1024 ** 2)  # 1.0 MiB
    ring_block_mib = b_loc * d_e * 2 / (1024 ** 2)  # 1.125 MiB
    ring_total_mib = (D - 1) * ring_block_mib  # 70.875 MiB
    b_star = -math.log(B - 1)  # -10.3972
    assert (b_loc, mem_clip_mib, mem_siglip_mib) == (512, 4096.0, 1.0)
    assert math.isclose(ring_block_mib, 1.125, abs_tol=1e-12)
    assert math.isclose(ring_total_mib, 70.875, abs_tol=1e-12)
    assert math.isclose(round(b_star, 4), -10.3972, abs_tol=1e-12)

    # (b) Pagina tecnica: 4 tiles 336x336 (P=14 -> 576 patches/tile, N_v = 2304), T_txt = 256 (32 + 160 + 64)
    nv = 4 * 576  # 2304
    t_txt = 32 + 160 + 64  # 256
    assert (nv, t_txt) == (2304, 256)

    # Parametros PatchMerger 2x2 com LayerNorm(d_v) + d_mid = d = 4096
    p_pm = 2 * PRISMA_8B_DV + PRISMA_8B_D * (4 * PRISMA_8B_DV + 1) + PRISMA_8B_D * (PRISMA_8B_D + 1)
    assert p_pm == 35_662_080

    # Tokens, KV cache e mascara hibrida para PatchMerger (576), Perceiver (64) e Early Fusion (2304)
    kv_pm = 576 * PRISMA_8B_KV_MIB_PER_TOKEN  # 72.0 MiB
    kv_perc = 64 * PRISMA_8B_KV_MIB_PER_TOKEN  # 8.0 MiB
    kv_ef = 2304 * PRISMA_8B_KV_MIB_PER_TOKEN  # 288.0 MiB
    assert (kv_pm, kv_perc, kv_ef) == (72.0, 8.0, 288.0)

    ac_pm, ex_pm, ah_pm, d_pm = hybrid_mask_stats(576 + t_txt, [576])
    ac_perc, ex_perc, ah_perc, d_perc = hybrid_mask_stats(64 + t_txt, [64])
    ac_ef, ex_ef, ah_ef, d_ef = hybrid_mask_stats(2304 + t_txt, [2304])
    assert (ac_pm, ex_pm, ah_pm) == (346_528, 165_600, 512_128)
    assert math.isclose(round(d_pm, 2), 47.79, abs_tol=1e-12)
    assert (ac_perc, ex_perc, ah_perc) == (51_360, 2_016, 53_376)
    assert math.isclose(round(d_perc, 2), 3.93, abs_tol=1e-12)
    assert (ac_ef, ex_ef, ah_ef) == (3_278_080, 2_653_056, 5_931_136)
    assert math.isclose(round(d_ef, 2), 80.93, abs_tol=1e-12)

    # TFLOPs totais (ViT 4 tiles de 576 patches + LLM prefill em T_tot)
    vit_4tiles_tflops = (4 * siglip_so400m_tile_flops(576)) / 1e12  # 2.062 TFLOPs
    llm_pm_tflops = prisma8b_prefill_flops(576 + t_txt) / 1e12  # 11.977 TFLOPs
    llm_perc_tflops = prisma8b_prefill_flops(64 + t_txt) / 1e12  # 4.520 TFLOPs
    llm_ef_tflops = prisma8b_prefill_flops(2304 + t_txt) / 1e12  # 39.170 TFLOPs

    tot_pm = vit_4tiles_tflops + llm_pm_tflops  # 14.04 TFLOPs
    tot_perc = vit_4tiles_tflops + llm_perc_tflops  # 6.58 TFLOPs (desprezando <0.2 TFLOPs do conector)
    tot_ef = llm_ef_tflops  # 39.17 TFLOPs

    assert math.isclose(round(vit_4tiles_tflops, 3), 2.062, abs_tol=1e-12)
    assert math.isclose(round(llm_pm_tflops, 3), 11.977, abs_tol=1e-12)
    assert math.isclose(round(llm_perc_tflops, 3), 4.520, abs_tol=1e-12)
    assert math.isclose(round(llm_ef_tflops, 3), 39.170, abs_tol=1e-12)
    assert math.isclose(round(tot_pm, 2), 14.04, abs_tol=1e-12)
    assert math.isclose(round(tot_perc, 2), 6.58, abs_tol=1e-12)
    assert math.isclose(round(tot_ef / tot_pm, 2), 2.79, abs_tol=1e-12)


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
    ex01_grad = verify_ex_01()
    ex02_kv_mib = verify_ex_02()
    ex03_b_prime = verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    ex06_delta_pct = verify_ex_06()
    verify_ex_07()
    ex08_siglip_loss = verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    ex11_rel_flops = verify_ex_11()
    verify_ex_12()
    verify_ex_13()
    verify_ex_14()

    validate_env_numeric_checks(
        {
            "pratica-parte-02-ex-01": ex01_grad,
            "pratica-parte-02-ex-02": ex02_kv_mib,
            "pratica-parte-02-ex-03": ex03_b_prime,
            "pratica-parte-02-ex-06": ex06_delta_pct,
            "pratica-parte-02-ex-08": ex08_siglip_loss,
            "pratica-parte-02-ex-11": ex11_rel_flops,
        }
    )
    print("pratica_parte_02_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
