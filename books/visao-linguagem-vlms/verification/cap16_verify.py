from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
import torch.nn.functional as F

# Constantes congeladas do Prisma-8B (cap00, cap06, cap10, cap15)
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

N_VIT_PATCH = PATCH_P * PATCH_P * CHANS_C * D_V
N_VIT_BLOCKS = L_V * (4 * D_V * D_V + 2 * D_V * D_FF_V)
N_VIT_MAT = N_VIT_PATCH + N_VIT_BLOCKS
N_PROJ_MAT = 4 * D_V * D_LLM + D_LLM * D_LLM

N_LLM_LAYER = 2 * D_LLM * D_LLM + 2 * D_LLM * D_KV + 3 * D_LLM * D_FF_LLM
N_LLM_MAT = L_LLM * N_LLM_LAYER
# Pesos ativos lidos por passo de decode (blocos + lm_head + RMSNorm; exclui lookup tok_embed)
N_LLM_DEC_ACTIVE = N_LLM_MAT + VOCAB_8B * D_LLM + (2 * L_LLM + 1) * D_LLM
M_PESOS_DEC_BYTES = N_LLM_DEC_ACTIVE * BYTES_BF16

KV_BYTES_PER_TOK_LAYER = 2 * N_KV * D_K * BYTES_BF16  # 4096 B = 4 KiB
KV_BYTES_PER_TOK = L_LLM * KV_BYTES_PER_TOK_LAYER     # 131072 B = 128 KiB
TOKENS_PER_GIB = (1024**3) // KV_BYTES_PER_TOK        # 8192

# H100 SXM5 BF16 (unidades decimais de throughput/banda)
H100_FLOPS = 989e12   # 989 TFLOP/s
H100_BW = 3.35e12     # 3.35 TB/s


def _check_intervals_disjoint(
    label: str,
    expected: float,
    tol_exp: float,
    traps: list[tuple[float, float]],
) -> None:
    """Garante disjuncao estrita entre [expected +- tol] e todos os traps."""
    intervals: list[tuple[str, float, float]] = [
        ("expected", expected - tol_exp, expected + tol_exp)
    ]
    for idx, (val, tol) in enumerate(traps):
        intervals.append((f"trap[{idx}]={val}", val - tol, val + tol))
    for i in range(len(intervals)):
        name_i, lo_i, hi_i = intervals[i]
        for j in range(i + 1, len(intervals)):
            name_j, lo_j, hi_j = intervals[j]
            assert hi_i < lo_j or hi_j < lo_i, (
                f"{label}: sobreposicao entre {name_i} [{lo_i}, {hi_i}] e "
                f"{name_j} [{lo_j}, {hi_j}]"
            )


def llm_layer_flops(t_len: int, eta_mask: float = 1.0) -> float:
    """FLOPs de prefill em 1 camada do Prisma-8B para comprimento t_len."""
    return float(2 * N_LLM_LAYER * t_len + 4 * eta_mask * D_LLM * (t_len * t_len))


def vit_and_proj_flops(n_v_prime: int, n_v: int | None = None) -> tuple[float, float]:
    """FLOPs do ViT (global) e PatchMerger 2x2 para 1 amostra."""
    nv = 4 * n_v_prime if n_v is None else n_v
    c_vit = float(2 * N_VIT_MAT * nv + 4 * L_V * (nv * nv) * D_V)
    c_proj = float(2 * N_PROJ_MAT * n_v_prime)
    return c_vit, c_proj


def fastv_metrics(
    n_v_prime: int,
    t_txt: int,
    prune_k: int,
    retain_r: float,
    batch_size: int = 1,
    eta_mask: float = 1.0,
    c_vit_override: float | None = None,
) -> dict[str, float]:
    """Metricas fechadas de FLOPs, KV cache, TTFT e TPOT sob FastV (K, R)."""
    t0 = n_v_prime + t_txt
    n_ret = math.ceil(retain_r * n_v_prime)
    t1 = n_ret + t_txt

    c_vit, c_proj = vit_and_proj_flops(n_v_prime)
    if c_vit_override is not None:
        c_vit = c_vit_override

    c_llm_base = L_LLM * llm_layer_flops(t0, eta_mask)
    c_llm_fastv = prune_k * llm_layer_flops(t0, eta_mask) + (L_LLM - prune_k) * llm_layer_flops(
        t1, eta_mask
    )
    c_tot_base = c_vit + c_proj + c_llm_base
    c_tot_fastv = c_vit + c_proj + c_llm_fastv

    kv_vis_base = float(batch_size * L_LLM * n_v_prime * KV_BYTES_PER_TOK_LAYER)
    kv_vis_fastv = float(
        batch_size * (prune_k * n_v_prime + (L_LLM - prune_k) * n_ret) * KV_BYTES_PER_TOK_LAYER
    )
    kv_tot_base = float(batch_size * L_LLM * t0 * KV_BYTES_PER_TOK_LAYER)
    kv_tot_fastv = float(
        batch_size * (prune_k * t0 + (L_LLM - prune_k) * t1) * KV_BYTES_PER_TOK_LAYER
    )

    ttft_base_ms = 1e3 * (batch_size * c_tot_base) / H100_FLOPS
    ttft_fastv_ms = 1e3 * (batch_size * c_tot_fastv) / H100_FLOPS
    tpot_base_ms = 1e3 * (M_PESOS_DEC_BYTES + kv_tot_base) / H100_BW
    tpot_fastv_ms = 1e3 * (M_PESOS_DEC_BYTES + kv_tot_fastv) / H100_BW

    return {
        "t0": float(t0),
        "n_ret": float(n_ret),
        "t1": float(t1),
        "c_vit": c_vit,
        "c_proj": c_proj,
        "c_llm_base": c_llm_base,
        "c_llm_fastv": c_llm_fastv,
        "c_tot_base": c_tot_base,
        "c_tot_fastv": c_tot_fastv,
        "rel_llm_pct": 100.0 * c_llm_fastv / c_llm_base,
        "save_llm_pct": 100.0 * (1.0 - c_llm_fastv / c_llm_base),
        "save_tot_pct": 100.0 * (1.0 - c_tot_fastv / c_tot_base),
        "rel_kv_vis_pct": 100.0 * kv_vis_fastv / kv_vis_base,
        "save_kv_vis_pct": 100.0 * (1.0 - kv_vis_fastv / kv_vis_base),
        "kv_vis_base_mib": kv_vis_base / (1024**2),
        "kv_vis_fastv_mib": kv_vis_fastv / (1024**2),
        "kv_tot_base_mib": kv_tot_base / (1024**2),
        "kv_tot_fastv_mib": kv_tot_fastv / (1024**2),
        "kv_tot_base_bytes": kv_tot_base,
        "kv_tot_fastv_bytes": kv_tot_fastv,
        "ttft_base_ms": ttft_base_ms,
        "ttft_fastv_ms": ttft_fastv_ms,
        "tpot_base_ms": tpot_base_ms,
        "tpot_fastv_ms": tpot_fastv_ms,
    }


def fastv_prune_visual_tokens(
    hidden: torch.Tensor,
    attn_weights: torch.Tensor,
    n_vis: int,
    retain_ratio: float,
    pos_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Poda FastV apos camada K mantendo 100% do texto e pos_ids originais."""
    bsz, t_tot, dim = hidden.shape
    n_keep = max(1, math.ceil(retain_ratio * n_vis))
    vis_scores = attn_weights[:, :, :, :n_vis].mean(dim=(1, 2))
    keep_vis = vis_scores.topk(n_keep, dim=-1).indices.sort(dim=-1).values
    txt_idx = torch.arange(n_vis, t_tot, device=hidden.device).expand(bsz, -1)
    keep_all = torch.cat([keep_vis, txt_idx], dim=1)
    idx_exp = keep_all.unsqueeze(-1).expand(-1, -1, dim)
    return hidden.gather(1, idx_exp), pos_ids.gather(1, keep_all), keep_vis


def bipartite_token_merge(
    x: torch.Tensor,
    keys: torch.Tensor,
    r: int,
    sizes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fusao bipartida ToMe reduzindo N em r tokens com conservacao de massa."""
    bsz, n_tok, dim = x.shape
    if sizes is None:
        sizes = torch.ones((bsz, n_tok), dtype=x.dtype, device=x.device)
    a, b = x[:, 0::2], x[:, 1::2]
    s_a, s_b = sizes[:, 0::2], sizes[:, 1::2]
    r = min(r, a.size(1))
    k_a = F.normalize(keys[:, 0::2], dim=-1)
    k_b = F.normalize(keys[:, 1::2], dim=-1)
    node_max, node_idx = (k_a @ k_b.transpose(-1, -2)).max(dim=-1)
    edge_order = node_max.argsort(dim=-1, descending=True)
    src_idx, unm_idx = edge_order[:, :r], edge_order[:, r:]
    dst_idx = node_idx.gather(1, src_idx)

    src_w = s_a.gather(1, src_idx)
    src_xw = (a * s_a.unsqueeze(-1)).gather(
        1, src_idx.unsqueeze(-1).expand(-1, -1, dim)
    )
    dst_xw = (b * s_b.unsqueeze(-1)).scatter_add(
        1, dst_idx.unsqueeze(-1).expand(-1, -1, dim), src_xw
    )
    dst_s = s_b.scatter_add(1, dst_idx, src_w)
    unm_a = a.gather(1, unm_idx.unsqueeze(-1).expand(-1, -1, dim))
    unm_s = s_a.gather(1, unm_idx)
    x_out = torch.cat([unm_a, dst_xw / dst_s.unsqueeze(-1)], dim=1)
    return x_out, torch.cat([unm_s, dst_s], dim=1)


def verify_section_1_roofline_and_phases() -> None:
    """Valida constantes do Prisma-8B, joelho Roofline H100 e extremos da Eq. (16.1)."""
    assert KV_BYTES_PER_TOK_LAYER == 4096
    assert KV_BYTES_PER_TOK == 131_072
    assert TOKENS_PER_GIB == 8192
    assert N_LLM_DEC_ACTIVE == 7_504_924_672
    assert math.isclose(M_PESOS_DEC_BYTES / 1e9, 15.009849, abs_tol=1e-4)
    assert math.isclose(2 * N_LLM_LAYER / 1e9, 0.436207616, rel_tol=1e-9)

    knee = H100_FLOPS / H100_BW
    assert math.isclose(knee, 295.22388, abs_tol=1e-3)

    # Extremo 1: B=1, T=1280 -> 160 MiB (~0.1678 GB), TPOT = 4.53 ms
    kv_1 = 1280 * KV_BYTES_PER_TOK
    assert kv_1 == 160 * (1024**2)
    assert math.isclose(100.0 * kv_1 / M_PESOS_DEC_BYTES, 1.1177, abs_tol=0.05)
    tpot_1 = 1e3 * (M_PESOS_DEC_BYTES + kv_1) / H100_BW
    assert math.isclose(tpot_1, 4.5306, abs_tol=0.01)

    # Extremo 2: B=16, T=7936 -> 15.50 GiB (16.643 GB), TPOT = 9.45 ms
    kv_16 = 16 * 7936 * KV_BYTES_PER_TOK
    assert math.isclose(kv_16 / (1024**3), 15.50, abs_tol=1e-12)
    assert math.isclose(kv_16 / 1e9, 16.642998, abs_tol=1e-3)
    tpot_16 = 1e3 * (M_PESOS_DEC_BYTES + kv_16) / H100_BW
    assert math.isclose(tpot_16, 9.4486, abs_tol=0.01)


def verify_chart_series() -> None:
    """Valida todas as 4 series e 6 pontos do grafico cap16-chart-pruning e Proposicao."""
    rs = [1.0, 0.75, 0.50, 0.35, 0.25, 0.15]
    exp_flops_k8 = [100.0, 84.45, 69.17, 60.18, 54.17, 48.27]
    exp_kv_k8 = [100.0, 81.25, 62.50, 51.29, 43.75, 36.28]
    exp_flops_k2 = [100.0, 80.56, 61.47, 50.22, 42.72, 35.34]
    exp_kv_k2 = [100.0, 76.56, 53.13, 39.12, 29.69, 20.35]

    for idx, r_val in enumerate(rs):
        m8 = fastv_metrics(1024, 256, 8, r_val)
        m2 = fastv_metrics(1024, 256, 2, r_val)
        assert math.isclose(m8["rel_llm_pct"], exp_flops_k8[idx], abs_tol=0.01)
        assert math.isclose(m8["rel_kv_vis_pct"], exp_kv_k8[idx], abs_tol=0.01)
        assert math.isclose(m2["rel_llm_pct"], exp_flops_k2[idx], abs_tol=0.01)
        assert math.isclose(m2["rel_kv_vis_pct"], exp_kv_k2[idx], abs_tol=0.01)

        # Verifica as cotas da Proposicao cap16-prop-limites-fastv
        for k_val, m in ((2, m2), (8, m8)):
            gamma = m["t1"] / m["t0"]
            lo = (k_val / L_LLM) + (1.0 - k_val / L_LLM) * (gamma**2)
            hi = (k_val / L_LLM) + (1.0 - k_val / L_LLM) * gamma
            rho = m["rel_llm_pct"] / 100.0
            assert lo - 1e-12 <= rho <= hi + 1e-12
            alpha_enc = (m["c_vit"] + m["c_proj"]) / m["c_tot_base"]
            delta_pred = (1.0 - alpha_enc) * (1.0 - rho)
            assert math.isclose(100.0 * delta_pred, m["save_tot_pct"], abs_tol=1e-9)

    # Diferenca citada na prosa em R=50% entre K=8 e K=2
    m8_50 = fastv_metrics(1024, 256, 8, 0.50)
    m2_50 = fastv_metrics(1024, 256, 2, 0.50)
    assert math.isclose(m8_50["rel_llm_pct"] - m2_50["rel_llm_pct"], 7.70, abs_tol=0.02)
    assert math.isclose(m8_50["rel_kv_vis_pct"] - m2_50["rel_kv_vis_pct"], 9.375, abs_tol=0.01)

    # Checkpoint 1 (cap16-chk-fastv-amdahl)
    assert math.isclose((1.0 - 0.40) * 70.0, 42.0, abs_tol=1e-12)


def verify_section_3_tome_and_checkpoint() -> None:
    """Valida equivalencia exata da atencao proporcional ToMe (Eq. 16.4) e Checkpoint 2."""
    # Checkpoint 2: 4 patches identicos fundidos (s=4) + 1 objeto (s=1), logits [0, 0]
    logits_merged = torch.tensor([0.0, 0.0], dtype=torch.float64)
    sizes = torch.tensor([4.0, 1.0], dtype=torch.float64)
    p_no_log = torch.softmax(logits_merged, dim=-1)
    p_prop = torch.softmax(logits_merged + torch.log(sizes), dim=-1)
    assert math.isclose(float(p_no_log[0]), 0.50, abs_tol=1e-12)
    assert math.isclose(float(p_prop[0]), 0.80, abs_tol=1e-12)
    assert math.isclose(float(p_prop[1]), 0.20, abs_tol=1e-12)

    # Equivalencia exata contra 5 patches originais (4 identicos + 1 distinto)
    logits_orig = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    p_orig = torch.softmax(logits_orig, dim=-1)
    assert math.isclose(float(p_orig[:4].sum()), float(p_prop[0]), abs_tol=1e-12)
    assert math.isclose(float(p_orig[4]), float(p_prop[1]), abs_tol=1e-12)


def verify_worked_example() -> None:
    """Valida Exemplo 16.1 (cap16-we-fastv-h100): FastV K=2, R=50%, B=4 na H100."""
    m = fastv_metrics(1024, 256, prune_k=2, retain_r=0.50, batch_size=4, eta_mask=1.0)
    assert m["t0"] == 1280 and m["n_ret"] == 512 and m["t1"] == 768

    # Passo 1: baseline
    assert math.isclose(llm_layer_flops(1280) / 1e9, 585.1893, abs_tol=0.01)
    assert math.isclose(m["c_vit"] / 1e12, 5.4604, abs_tol=0.005)
    assert math.isclose(m["c_proj"] / 1e12, 0.0730, abs_tol=0.002)
    assert math.isclose(m["c_llm_base"] / 1e12, 18.7261, abs_tol=0.005)
    assert math.isclose(m["c_tot_base"] / 1e12, 24.2595, abs_tol=0.005)
    assert math.isclose(m["ttft_base_ms"], 98.12, abs_tol=0.01)
    assert math.isclose(m["kv_tot_base_mib"], 640.0, abs_tol=1e-9)
    assert math.isclose(m["kv_vis_base_mib"], 512.0, abs_tol=1e-9)
    assert math.isclose(m["kv_tot_base_bytes"] / 1e9, 0.671089, abs_tol=0.001)
    assert math.isclose(m["tpot_base_ms"], 4.681, abs_tol=0.002)

    # Passo 2: FastV K=2, R=50%
    assert math.isclose(llm_layer_flops(768) / 1e9, 344.6719, abs_tol=0.01)
    assert math.isclose(m["c_llm_fastv"] / 1e12, 11.5105, abs_tol=0.005)
    assert math.isclose(m["save_llm_pct"], 38.53, abs_tol=0.01)
    assert math.isclose(m["kv_tot_fastv_mib"], 400.0, abs_tol=1e-9)
    assert math.isclose(100.0 * (1.0 - 400.0 / 640.0), 37.50, abs_tol=1e-9)
    assert math.isclose(m["kv_vis_fastv_mib"], 272.0, abs_tol=1e-9)
    assert math.isclose(m["save_kv_vis_pct"], 46.875, abs_tol=1e-6)

    # Passo 3: TTFT ponta a ponta (Amdahl) e TPOT
    alpha_enc = (m["c_vit"] + m["c_proj"]) / m["c_tot_base"]
    assert math.isclose(100.0 * alpha_enc, 22.81, abs_tol=0.02)
    assert math.isclose(m["c_tot_fastv"] / 1e12, 17.0439, abs_tol=0.005)
    assert math.isclose(m["save_tot_pct"], 29.74, abs_tol=0.01)
    assert math.isclose(m["ttft_fastv_ms"], 68.93, abs_tol=0.01)
    assert math.isclose(m["ttft_base_ms"] / m["ttft_fastv_ms"], 1.4234, abs_tol=0.01)
    assert math.isclose(m["kv_tot_fastv_bytes"] / 1e9, 0.41943, abs_tol=0.001)
    assert math.isclose(m["tpot_fastv_ms"], 4.606, abs_tol=0.002)
    assert math.isclose(100.0 * (1.0 - m["tpot_fastv_ms"] / m["tpot_base_ms"]), 1.60, abs_tol=0.02)

    # Passo 4 (faded): video N_v'=7680, T_txt=256, B=4, K=2, R=50%
    mv = fastv_metrics(7680, 256, prune_k=2, retain_r=0.50, batch_size=4, eta_mask=1.0)
    assert math.isclose(mv["kv_tot_base_mib"] / 1024.0, 3.875, abs_tol=1e-9)
    assert math.isclose(mv["kv_tot_fastv_mib"] / 1024.0, 2.1171875, abs_tol=1e-6)
    assert math.isclose(mv["tpot_base_ms"], 5.723, abs_tol=0.002)
    assert math.isclose(mv["tpot_fastv_ms"], 5.159, abs_tol=0.002)
    assert math.isclose(100.0 * (1.0 - mv["tpot_fastv_ms"] / mv["tpot_base_ms"]), 9.85, abs_tol=0.02)


def verify_codewalk_logic() -> None:
    """Audita o codewalk cap16-code-fastv-tome e casos de borda."""
    torch.manual_seed(16)
    bsz, n_v, t_txt, heads, dim = 2, 16, 6, 4, 32
    h = torch.randn(bsz, n_v + t_txt, dim)
    attn = torch.softmax(torch.randn(bsz, heads, n_v + t_txt, n_v + t_txt), dim=-1)
    pos = torch.arange(n_v + t_txt).expand(bsz, -1)

    h_p, pos_p, keep_v = fastv_prune_visual_tokens(h, attn, n_v, 0.5, pos)
    assert h_p.shape == (bsz, 8 + t_txt, dim)
    assert torch.equal(h_p[:, 8:], h[:, n_v:])
    assert torch.equal(pos_p[:, :8], keep_v)
    assert torch.equal(pos_p[:, 8:], pos[:, n_v:])
    # Ordem espacial crescente preservada
    assert (keep_v[:, 1:] > keep_v[:, :-1]).all()

    # ToMe: reducao exata, conservacao de massa e momento de 1a ordem
    x_v, k_v = torch.randn(bsz, n_v, dim), torch.randn(bsz, n_v, dim)
    s0 = torch.ones(bsz, n_v)
    x_m, s_m = bipartite_token_merge(x_v, k_v, r=4, sizes=s0)
    assert x_m.shape == (bsz, n_v - 4, dim)
    assert torch.allclose(s_m.sum(dim=-1), s0.sum(dim=-1))
    assert torch.allclose(
        (x_m * s_m.unsqueeze(-1)).sum(dim=1),
        (x_v * s0.unsqueeze(-1)).sum(dim=1),
        atol=1e-5,
    )

    # Caso de colisao multipla em B (todos os keys identicos)
    k_same = torch.ones(1, 8, 8)
    x_same = torch.ones(1, 8, 8) * 3.5
    xm2, sm2 = bipartite_token_merge(x_same, k_same, r=3)
    assert xm2.shape == (1, 5, 8)
    assert math.isclose(float(sm2.sum()), 8.0, abs_tol=1e-9)
    assert torch.allclose(xm2, torch.full_like(xm2, 3.5), atol=1e-6)


def verify_ex_01() -> float:
    """Valida Exercicio 1 (cap16-ex-01) e disjuncao estrita do numeric_check."""
    m = fastv_metrics(2048, 512, prune_k=4, retain_r=0.25, batch_size=1, eta_mask=1.0)
    assert m["n_ret"] == 512 and m["t1"] == 1024
    assert math.isclose(m["save_kv_vis_pct"], 65.625, abs_tol=1e-6)
    assert math.isclose(llm_layer_flops(2560) / 1e9, 1224.0652, abs_tol=0.01)
    assert math.isclose(llm_layer_flops(1024) / 1e9, 463.8565, abs_tol=0.01)

    expected = round(m["save_llm_pct"], 2)  # 54.34
    assert math.isclose(m["save_llm_pct"], 54.3421, abs_tol=1e-3)

    # Traps exatos
    trap_retained = m["rel_llm_pct"]                                          # 45.66
    trap_kv_vis_only = 100.0 * (1.0 - 4 / L_LLM) * (1.0 - 0.25)               # 65.625
    trap_k0 = 100.0 * (1.0 - llm_layer_flops(1024) / llm_layer_flops(2560))   # 62.105
    trap_k2 = fastv_metrics(2048, 512, prune_k=2, retain_r=0.25)["save_llm_pct"]  # 58.224

    assert math.isclose(trap_retained, 45.6579, abs_tol=1e-3)
    assert math.isclose(trap_kv_vis_only, 65.625, abs_tol=1e-6)
    assert math.isclose(trap_k0, 62.1052, abs_tol=1e-3)
    assert math.isclose(trap_k2, 58.2237, abs_tol=1e-3)

    _check_intervals_disjoint(
        "cap16-ex-01",
        expected=expected,
        tol_exp=0.15,
        traps=[
            (round(trap_retained, 2), 0.15),
            (65.63, 0.15),
            (round(trap_k0, 2), 0.15),
            (round(trap_k2, 2), 0.15),
        ],
    )
    return m["save_llm_pct"]


def verify_ex_02() -> None:
    """Valida Exercicio 2 (cap16-ex-02): cadeia de variacao no decode em video."""
    m1 = fastv_metrics(7680, 256, prune_k=2, retain_r=0.25, batch_size=1)
    m16 = fastv_metrics(7680, 256, prune_k=2, retain_r=0.25, batch_size=16)

    # (a) B=1
    kv1_gib = m1["kv_tot_base_mib"] / 1024.0
    assert math.isclose(kv1_gib, 0.96875, abs_tol=1e-12)
    assert math.isclose(m1["kv_tot_base_bytes"] / 1e9, 1.0402, abs_tol=0.001)
    assert math.isclose(m1["tpot_base_ms"], 4.791, abs_tol=0.002)

    # (b) B=16 sem poda
    assert math.isclose(m16["kv_tot_base_mib"] / 1024.0, 15.50, abs_tol=1e-12)
    assert math.isclose(m16["kv_tot_base_bytes"] / 1e9, 16.643, abs_tol=0.002)
    assert m16["kv_tot_base_bytes"] > M_PESOS_DEC_BYTES
    assert math.isclose(m16["tpot_base_ms"], 9.449, abs_tol=0.002)

    # (c) B=16 com FastV K=2, R=25%
    t_eff = (2 * 7936 + 30 * 2176) / 32.0
    assert t_eff == 2536.0
    kv1_fv_gib = t_eff / TOKENS_PER_GIB
    assert math.isclose(kv1_fv_gib, 0.3095703125, abs_tol=1e-12)
    assert math.isclose(m16["kv_tot_fastv_mib"] / 1024.0, 4.953125, abs_tol=1e-9)
    assert math.isclose(m16["kv_tot_fastv_bytes"] / 1e9, 5.3184, abs_tol=0.002)
    assert math.isclose(m16["tpot_fastv_ms"], 6.068, abs_tol=0.002)
    assert math.isclose(100.0 * (1.0 - m16["tpot_fastv_ms"] / m16["tpot_base_ms"]), 35.78, abs_tol=0.02)

    # (d) B_max em 60 GiB
    b_max_base = int(60.0 // kv1_gib)
    b_max_fv = int(60.0 // kv1_fv_gib)
    assert b_max_base == 61
    assert b_max_fv == 193
    assert math.isclose(b_max_fv / b_max_base, 3.1639, abs_tol=0.01)


def verify_ex_03() -> None:
    """Valida Exercicio 3 (cap16-ex-03): claim_eval 4K nativo e Lei de Amdahl."""
    m = fastv_metrics(4096, 128, prune_k=2, retain_r=0.25, batch_size=1, eta_mask=1.0)
    assert math.isclose(m["c_vit"] / 1e12, 46.89, abs_tol=0.02)
    assert math.isclose(m["c_proj"] / 1e12, 0.29, abs_tol=0.01)
    assert math.isclose(m["c_llm_base"] / 1e12, 68.32, abs_tol=0.02)
    assert math.isclose(m["c_tot_base"] / 1e12, 115.50, abs_tol=0.02)

    alpha_enc = (m["c_vit"] + m["c_proj"]) / m["c_tot_base"]
    assert math.isclose(100.0 * alpha_enc, 40.85, abs_tol=0.02)
    assert math.isclose(m["c_llm_fastv"] / 1e12, 20.00, abs_tol=0.02)
    assert math.isclose(m["c_tot_fastv"] / 1e12, 67.18, abs_tol=0.02)
    assert math.isclose(m["save_llm_pct"], 70.73, abs_tol=0.02)
    assert math.isclose(m["save_tot_pct"], 41.83, abs_tol=0.02)
    assert m["save_tot_pct"] < 65.0
    assert 100.0 * (1.0 - alpha_enc) < 65.0


def verify_ex_04() -> float:
    """Valida Exercicio 4 (cap16-ex-04): ToMe + atencao proporcional e disjuncao."""
    n_out = 1024 - 27 * 24
    assert n_out == 376
    assert math.isclose(100.0 * (1.0 - n_out / 1024.0), 63.28125, abs_tol=1e-6)
    assert math.isclose(1024.0 / n_out, 2.723404, abs_tol=1e-4)

    logits = torch.tensor([0.0, math.log(2.0), math.log(3.0)], dtype=torch.float64)
    sizes = torch.tensor([3.0, 2.0, 1.0], dtype=torch.float64)
    p_prop = torch.softmax(logits + torch.log(sizes), dim=-1)
    p1_pct = float(p_prop[0]) * 100.0
    assert math.isclose(p1_pct, 30.0, abs_tol=1e-9)
    assert math.isclose(float(p_prop[1]) * 100.0, 40.0, abs_tol=1e-9)
    assert math.isclose(float(p_prop[2]) * 100.0, 30.0, abs_tol=1e-9)

    # Sanity check expandido (6 patches originais)
    logits_exp = torch.tensor([0.0, 0.0, 0.0, math.log(2.0), math.log(2.0), math.log(3.0)], dtype=torch.float64)
    p_exp = torch.softmax(logits_exp, dim=-1)
    assert math.isclose(float(p_exp[:3].sum()) * 100.0, 30.0, abs_tol=1e-9)

    # Traps exatos
    trap_no_log = float(torch.softmax(logits, dim=-1)[0]) * 100.0   # 16.6667
    trap_mass_only = float(sizes[0] / sizes.sum()) * 100.0          # 50.0
    trap_tok2 = float(p_prop[1]) * 100.0                            # 40.0
    trap_unif = 100.0 / 3.0                                         # 33.3333

    _check_intervals_disjoint(
        "cap16-ex-04",
        expected=30.0,
        tol_exp=0.1,
        traps=[
            (round(trap_no_log, 2), 0.15),
            (trap_mass_only, 0.1),
            (trap_tok2, 0.1),
            (round(trap_unif, 2), 0.15),
        ],
    )
    return p1_pct


def verify_ex_05() -> None:
    """Valida Exercicio 5 (cap16-ex-05): video longo 120 fatias (interleaved cap15+cap10+cap06)."""
    c_vit_slice = float(2 * N_VIT_MAT * 1024 + 4 * L_V * (1024**2) * D_V)
    c_vit_120 = 120.0 * c_vit_slice
    m = fastv_metrics(
        30720,
        256,
        prune_k=2,
        retain_r=0.25,
        batch_size=2,
        eta_mask=1.0,
        c_vit_override=c_vit_120,
    )
    assert m["t0"] == 30976 and m["n_ret"] == 7680 and m["t1"] == 7936
    assert math.isclose(m["c_vit"] / 1e12, 116.85, abs_tol=0.01)
    assert math.isclose(m["c_proj"] / 1e12, 2.19, abs_tol=0.01)
    assert math.isclose(m["c_llm_base"] / 1e12, 935.44, abs_tol=0.02)
    assert math.isclose(m["c_tot_base"] / 1e12, 1054.48, abs_tol=0.02)
    assert math.isclose(m["ttft_base_ms"] / 1e3, 2.132, abs_tol=0.002)

    assert math.isclose(llm_layer_flops(7936) / 1e12, 4.494, abs_tol=0.002)
    assert math.isclose(m["c_llm_fastv"] / 1e12, 193.27, abs_tol=0.02)
    assert math.isclose(m["save_llm_pct"], 79.34, abs_tol=0.02)
    assert math.isclose(m["c_tot_fastv"] / 1e12, 312.31, abs_tol=0.02)
    assert math.isclose(m["save_tot_pct"], 70.38, abs_tol=0.02)
    assert math.isclose(m["ttft_fastv_ms"] / 1e3, 0.632, abs_tol=0.002)
    assert math.isclose(m["ttft_base_ms"] / m["ttft_fastv_ms"], 3.376, abs_tol=0.01)

    # (b) KV cache e TPOT em B=2
    assert math.isclose(m["kv_tot_base_mib"] / 1024.0, 7.5625, abs_tol=1e-9)
    assert math.isclose(m["kv_tot_fastv_mib"] / 1024.0, 2.2890625, abs_tol=1e-6)
    assert math.isclose(m["tpot_base_ms"], 6.904, abs_tol=0.002)
    assert math.isclose(m["tpot_fastv_ms"], 5.214, abs_tol=0.002)
    assert math.isclose(100.0 * (1.0 - m["tpot_fastv_ms"] / m["tpot_base_ms"]), 24.48, abs_tol=0.02)

    # (c) Ganho superlinear: 79.34% > 69.73%
    avg_tok_save = 100.0 * (1.0 - (2 * 30976 + 30 * 7936) / (32 * 30976))
    assert math.isclose(avg_tok_save, 69.73, abs_tol=0.02)
    assert m["save_llm_pct"] > avg_tok_save + 9.0
    gamma = 7936.0 / 30976.0
    assert math.isclose(gamma**2, 0.06564, abs_tol=1e-4)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Confere expected e disjuncao estrita de traps contra ESTANTE_NUMERIC_CHECKS_JSON."""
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

    checked = 0
    for item in items:
        bid = item.get("blockId") or item.get("id")
        if bid not in computed_by_block_id:
            continue
        expected = float(item["expected"])
        got = computed_by_block_id[bid]
        tol_abs = float(item.get("tol_abs") or 0.0)
        tol_rel = float(item.get("tol_rel") or 0.0)
        tol_exp = max(tol_abs, tol_rel * abs(expected), 1e-9)
        assert abs(got - expected) <= tol_exp, f"{bid}: expected {expected}, got {got}"

        traps_spec: list[tuple[float, float]] = []
        for trap in item.get("traps") or []:
            t_val = float(trap["value"])
            t_tol = max(
                float(trap.get("tol_abs") or 0.0),
                float(trap.get("tol_rel") or 0.0) * abs(t_val),
                1e-9,
            )
            traps_spec.append((t_val, t_tol))
        _check_intervals_disjoint(bid, expected, tol_exp, traps_spec)
        checked += 1

    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_section_1_roofline_and_phases()
    verify_chart_series()
    verify_section_3_tome_and_checkpoint()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_val = verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    ex04_val = verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap16-ex-01": ex01_val,
            "cap16-ex-04": ex04_val,
        }
    )
    print("cap16_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
