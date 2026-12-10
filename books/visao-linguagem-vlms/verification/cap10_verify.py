from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
import torch.nn.functional as F

# Constantes congeladas do Prisma-8B (cap00, cap01, cap06, cap07)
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

# Pesos matriciais ativos (excluindo lookup tok_embed, vieses e normas)
N_VIT_PATCH = PATCH_P * PATCH_P * CHANS_C * D_V
N_VIT_BLOCKS = L_V * (4 * D_V * D_V + 2 * D_V * D_FF_V)
N_VIT_MAT = N_VIT_PATCH + N_VIT_BLOCKS
N_PROJ_MAT = 4 * D_V * D_LLM + D_LLM * D_LLM
N_LLM_MAT = L_LLM * (2 * D_LLM * D_LLM + 2 * D_LLM * D_KV + 3 * D_LLM * D_FF_LLM)
N_LLM_TOTAL = N_LLM_MAT + 2 * VOCAB_8B * D_LLM + (2 * L_LLM + 1) * D_LLM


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


def flops_prisma8b_forward(
    n_v_prime: int,
    t_txt: int = 128,
    eta_mask: float = 1.0,
    n_v: int | None = None,
) -> dict[str, float]:
    """Decomposicao exata de FLOPs de forward (B=1) pela Equacao (10.1)."""
    nv = 4 * n_v_prime if n_v is None else n_v
    t_tot = n_v_prime + t_txt
    c_vit_patch = float(2 * nv * N_VIT_PATCH)
    c_vit_lin = float(2 * nv * N_VIT_BLOCKS)
    c_vit_attn = float(4 * L_V * (nv * nv) * D_V)
    c_vit = c_vit_patch + c_vit_lin + c_vit_attn
    c_proj = float(2 * N_PROJ_MAT * n_v_prime)
    c_llm_lin = float(2 * N_LLM_MAT * t_tot)
    c_llm_attn = float(eta_mask * 4 * L_LLM * (t_tot * t_tot) * D_LLM)
    c_tot = c_vit + c_proj + c_llm_lin + c_llm_attn
    return {
        "n_v": float(nv),
        "t_tot": float(t_tot),
        "c_vit_patch": c_vit_patch,
        "c_vit_lin": c_vit_lin,
        "c_vit_attn": c_vit_attn,
        "c_vit": c_vit,
        "c_proj": c_proj,
        "c_llm_lin": c_llm_lin,
        "c_llm_attn": c_llm_attn,
        "c_tot": c_tot,
    }


def verify_section_1_flops_and_thresholds() -> None:
    """Valida Tabela 10.1, Equacoes (10.1)-(10.2) e casos extremos da Secao 1."""
    assert N_VIT_MAT == 411_747_840
    assert N_PROJ_MAT == 35_651_584
    assert N_LLM_MAT == 6_979_321_856
    assert N_LLM_TOTAL == 8_030_261_248

    assert math.isclose(2 * N_VIT_MAT / 1e9, 0.82349568, rel_tol=1e-9)
    assert math.isclose(2 * N_PROJ_MAT / 1e9, 0.071303168, rel_tol=1e-9)
    assert math.isclose(2 * N_LLM_MAT / 1e9, 13.958643712, rel_tol=1e-9)
    assert math.isclose((2 * N_LLM_MAT) / (2 * N_VIT_MAT), 16.95047594, rel_tol=1e-6)

    # Coeficientes quadraticos
    assert 4 * L_V * D_V == 124_416
    assert 4 * L_LLM * D_LLM == 524_288

    # Extremo 1: sem imagem (N_v = N_v' = 0)
    r0 = flops_prisma8b_forward(0, t_txt=128, eta_mask=1.0)
    assert r0["c_vit"] == 0.0 and r0["c_proj"] == 0.0
    assert r0["c_tot"] == r0["c_llm_lin"] + r0["c_llm_attn"]

    # Extremo 2: imagem 224x224 (N_v = 256 -> N_v' = 64, T_txt = 128)
    r64 = flops_prisma8b_forward(64, t_txt=128, eta_mask=1.0)
    assert math.isclose(r64["c_tot"] / 1e12, 2.923, abs_tol=0.002)
    assert math.isclose(100.0 * r64["c_vit"] / r64["c_tot"], 7.49, abs_tol=0.01)
    assert math.isclose(100.0 * r64["c_proj"] / r64["c_tot"], 0.16, abs_tol=0.01)
    assert math.isclose(100.0 * r64["c_llm_lin"] / r64["c_tot"], 91.69, abs_tol=0.01)

    # Equacao (10.2): limiares quadraticos N_v* e T*
    n_v_star = 2 * D_V + D_FF_V
    assert n_v_star == 6608
    assert n_v_star / 4 == 1652.0
    t_star_dense = N_LLM_MAT / (2 * 1.0 * L_LLM * D_LLM)
    t_star_causal = N_LLM_MAT / (2 * 0.5 * L_LLM * D_LLM)
    assert t_star_dense == 26624.0
    assert t_star_causal == 53248.0


def verify_chart_series() -> None:
    """Valida todas as 3 series e 7 pontos do grafico cap10-chart-flops-vlm."""
    n_vp_list = [64, 144, 256, 576, 1024, 2048, 4096]
    expected_llm_lin = [91.69, 87.05, 83.37, 77.46, 72.08, 63.15, 51.05]
    expected_vit = [7.49, 11.82, 15.14, 20.16, 24.48, 31.38, 40.60]
    expected_llm_attn = [0.66, 0.89, 1.20, 2.05, 3.12, 5.16, 8.10]

    for idx, nvp in enumerate(n_vp_list):
        res = flops_prisma8b_forward(nvp, t_txt=128, eta_mask=1.0)
        tot = res["c_tot"]
        pct_llm_lin = round(100.0 * res["c_llm_lin"] / tot, 2)
        pct_vit = round(100.0 * res["c_vit"] / tot, 2)
        pct_llm_attn = round(100.0 * res["c_llm_attn"] / tot, 2)
        pct_proj = 100.0 * res["c_proj"] / tot

        assert pct_llm_lin == expected_llm_lin[idx], (nvp, pct_llm_lin)
        assert pct_vit == expected_vit[idx], (nvp, pct_vit)
        assert pct_llm_attn == expected_llm_attn[idx], (nvp, pct_llm_attn)
        assert 0.15 <= pct_proj <= 0.34, (nvp, pct_proj)

    # Checa valores citados na prosa apos o grafico e no Checkpoint 1
    r4096 = flops_prisma8b_forward(4096, t_txt=128, eta_mask=1.0)
    assert math.isclose(r4096["c_tot"] / 1e12, 115.50, abs_tol=0.02)
    assert math.isclose(100.0 * r4096["c_vit_attn"] / r4096["c_tot"], 28.9, abs_tol=0.1)
    assert math.isclose(100.0 * r4096["c_proj"] / r4096["c_tot"], 0.25, abs_tol=0.01)
    assert math.isclose(8.10 / 0.66, 12.27, abs_tol=0.1)

    # Checkpoint 1: 16384^2 vs 28 * 576^2
    assert math.isclose((16384**2) / (28 * (576**2)), 28.901, abs_tol=0.05)


def verify_section_2_packing_and_proposition() -> None:
    """Valida Equacao (10.3), Proposicao 10.1 (forward + gradientes) e Checkpoint 2."""
    # Caso extremo: 1 amostra 2048 + 3 textos curtos 128
    lens_ext = [128, 128, 128, 2048]
    rho_quad_ext = 1.0 - sum(t * t for t in lens_ext) / (len(lens_ext) * (2048**2))
    assert rho_quad_ext > 0.74

    # Checkpoint 2: 4 amostras de 512
    assert 4 * (512**2) == 1_048_576
    assert (2048**2) == 4_194_304
    assert (2048**2) - 4 * (512**2) == 3_145_728
    assert (2048**2) // (4 * (512**2)) == 4

    # Proposicao 10.1: equivalencia exata forward e gradientes cruzados nulos
    torch.manual_seed(123)
    lens = [5, 7, 4]
    h, dk = 2, 8
    qs = [torch.randn(t, h, dk, requires_grad=True) for t in lens]
    ks = [torch.randn(t, h, dk, requires_grad=True) for t in lens]
    vs = [torch.randn(t, h, dk, requires_grad=True) for t in lens]

    cu = torch.tensor([0] + lens, dtype=torch.int32).cumsum(0)
    t_pack = int(cu[-1].item())
    mask = torch.full((t_pack, t_pack), float("-inf"))
    for b in range(len(lens)):
        s, e = int(cu[b].item()), int(cu[b + 1].item())
        mask[s:e, s:e] = 0.0

    q_p = torch.cat(qs, dim=0).transpose(0, 1).unsqueeze(0)
    k_p = torch.cat(ks, dim=0).transpose(0, 1).unsqueeze(0)
    v_p = torch.cat(vs, dim=0).transpose(0, 1).unsqueeze(0)
    out_p = F.scaled_dot_product_attention(q_p, k_p, v_p, attn_mask=mask).squeeze(0).transpose(0, 1)

    # Gradiente da saida do bloco 1 (indice [5:12]) em relacao as amostras 0 e 2 deve ser zero
    loss_b1 = out_p[5:12].sum()
    loss_b1.backward()
    assert torch.equal(qs[0].grad, torch.zeros_like(qs[0]))
    assert torch.equal(ks[0].grad, torch.zeros_like(ks[0]))
    assert torch.equal(vs[0].grad, torch.zeros_like(vs[0]))
    assert torch.equal(qs[2].grad, torch.zeros_like(qs[2]))
    assert qs[1].grad.abs().max().item() > 0.0


def verify_worked_example() -> None:
    """Valida Exemplo 10.1 (cap10-we-orcamento-prisma8b)."""
    # (a) N_v = 2304 -> N_v' = 576, T_txt = 128 (T_tot = 704)
    res = flops_prisma8b_forward(576, t_txt=128, eta_mask=1.0)
    assert math.isclose(res["c_vit_patch"] / 1e9, 3.1213, abs_tol=0.005)
    assert math.isclose(res["c_vit_lin"] / 1e9, 1894.2127, abs_tol=0.01)
    assert math.isclose(res["c_vit_attn"] / 1e9, 660.4519, abs_tol=0.01)
    assert math.isclose(res["c_vit"] / 1e9, 2557.7859, abs_tol=0.01)
    assert math.isclose(100.0 * res["c_vit_attn"] / res["c_vit"], 25.82, abs_tol=0.01)
    assert math.isclose(res["c_proj"] / 1e9, 41.0706, abs_tol=0.01)
    assert math.isclose(res["c_llm_lin"] / 1e9, 9826.8852, abs_tol=0.01)
    assert math.isclose(res["c_llm_attn"] / 1e9, 259.8455, abs_tol=0.01)
    assert math.isclose(res["c_tot"] / 1e9, 12685.5872, abs_tol=0.02)
    assert math.isclose(res["c_tot"] / 1e12, 12.69, abs_tol=0.01)
    assert math.isclose(3.0 * res["c_tot"] / 1e12, 38.06, abs_tol=0.01)

    # Ajuste exato para mascara hibrida (cap07)
    a_hib = 704 * 705 // 2 + 576 * 575 // 2
    assert a_hib == 413_760
    assert math.isclose(100.0 * a_hib / (704**2), 83.48, abs_tol=0.01)
    c_llm_attn_hib = 4 * L_LLM * a_hib * D_LLM
    assert math.isclose(c_llm_attn_hib / 1e9, 216.9294, abs_tol=0.01)

    # (b) Packing [256, 512, 1024, 2048]
    lens = [256, 512, 1024, 2048]
    tok_pad = len(lens) * max(lens)
    tok_pack = sum(lens)
    assert tok_pad == 8192 and tok_pack == 3840
    assert math.isclose(100.0 * (1.0 - tok_pack / tok_pad), 53.125, abs_tol=1e-9)

    pairs_pad = len(lens) * (max(lens) ** 2)
    pairs_pack = sum(t * t for t in lens)
    assert pairs_pad == 16_777_216 and pairs_pack == 5_570_560
    assert math.isclose(100.0 * (1.0 - pairs_pack / pairs_pad), 66.796875, abs_tol=1e-9)
    assert math.isclose(pairs_pad / pairs_pack, 3.0117647, abs_tol=1e-5)

    mem_p_pad_gib = L_LLM * H_LLM * pairs_pad * 2 / (1024**3)
    mem_p_pack_gib = L_LLM * H_LLM * pairs_pack * 2 / (1024**3)
    mem_lse_pack_mib = L_LLM * H_LLM * tok_pack * 4 / (1024**2)
    assert math.isclose(mem_p_pad_gib, 32.0, abs_tol=1e-12)
    assert math.isclose(mem_p_pack_gib, 10.625, abs_tol=1e-12)
    assert math.isclose(mem_lse_pack_mib, 15.0, abs_tol=1e-12)
    assert math.isclose((mem_p_pad_gib * 1024.0) / mem_lse_pack_mib, 2184.5333, abs_tol=0.05)


def verify_codewalk_logic() -> None:
    """Executa e audita o codewalk cap10-code-packing-varlen (bidirecional e causal)."""

    def pack_varlen_multimodal(
        seqs: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lengths = [s.size(0) for s in seqs]
        cu_seqlens = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0)
        packed = torch.cat(seqs, dim=0)
        pos_ids = torch.cat([torch.arange(t, dtype=torch.long) for t in lengths])
        return packed, cu_seqlens, pos_ids

    def build_block_diag_mask(cu_seqlens: torch.Tensor, causal: bool = False) -> torch.Tensor:
        t_pack = int(cu_seqlens[-1].item())
        mask = torch.full((t_pack, t_pack), float("-inf"))
        for b in range(cu_seqlens.numel() - 1):
            s, e = int(cu_seqlens[b].item()), int(cu_seqlens[b + 1].item())
            blk = torch.zeros((e - s, e - s))
            if causal:
                blk = torch.triu(torch.full((e - s, e - s), float("-inf")), diagonal=1)
            mask[s:e, s:e] = blk
        return mask

    def varlen_block_attention(
        q_pack: torch.Tensor,
        k_pack: torch.Tensor,
        v_pack: torch.Tensor,
        cu_seqlens: torch.Tensor,
        causal: bool = False,
    ) -> torch.Tensor:
        mask = build_block_diag_mask(cu_seqlens, causal=causal).to(q_pack.device)
        q = q_pack.transpose(0, 1).unsqueeze(0)
        k = k_pack.transpose(0, 1).unsqueeze(0)
        v = v_pack.transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return out.squeeze(0).transpose(0, 1)

    torch.manual_seed(10)
    lengths, h, dk = [16, 32, 64, 128], 4, 32
    q_list = [torch.randn(t, h, dk) for t in lengths]
    k_list = [torch.randn(t, h, dk) for t in lengths]
    v_list = [torch.randn(t, h, dk) for t in lengths]

    q_p, cu, pos = pack_varlen_multimodal(q_list)
    k_p, _, _ = pack_varlen_multimodal(k_list)
    v_p, _, _ = pack_varlen_multimodal(v_list)

    assert cu.tolist() == [0, 16, 48, 112, 240]
    assert pos[0].item() == 0 and pos[16].item() == 0 and pos[48].item() == 0 and pos[112].item() == 0

    for causal_flag in (False, True):
        out_packed = varlen_block_attention(q_p, k_p, v_p, cu, causal=causal_flag)
        out_ref = torch.cat(
            [
                F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    is_causal=causal_flag,
                )
                .squeeze(0)
                .transpose(0, 1)
                for q, k, v in zip(q_list, k_list, v_list)
            ],
            dim=0,
        )
        assert torch.allclose(out_packed, out_ref, atol=1e-6)

    # Confirma vazamento significativo quando a mascara bloco-diagonal e omitida
    out_bug = (
        F.scaled_dot_product_attention(
            q_p.transpose(0, 1).unsqueeze(0),
            k_p.transpose(0, 1).unsqueeze(0),
            v_p.transpose(0, 1).unsqueeze(0),
            is_causal=True,
        )
        .squeeze(0)
        .transpose(0, 1)
    )
    out_causal_ref = varlen_block_attention(q_p, k_p, v_p, cu, causal=True)
    assert (out_bug - out_causal_ref).abs().max().item() > 0.1

    pairs_pad = len(lengths) * (max(lengths) ** 2)
    pairs_pack = sum(t * t for t in lengths)
    assert pairs_pad == 65_536 and pairs_pack == 21_760
    assert math.isclose(100.0 * (1.0 - pairs_pack / pairs_pad), 66.796875, abs_tol=1e-9)


def verify_ex_01() -> float:
    """Valida Exercicio 1: forward total em TFLOPs para N_v=1024 -> N_v'=256, T_txt=128."""
    r = flops_prisma8b_forward(256, t_txt=128, eta_mask=1.0)
    assert math.isclose(r["c_vit_lin"] + r["c_vit_patch"], 843.25957632e9, rel_tol=1e-6)
    assert math.isclose(r["c_vit_attn"], 130.459631616e9, rel_tol=1e-6)
    assert math.isclose(r["c_vit"] / 1e9, 973.7192, abs_tol=0.01)
    assert math.isclose(r["c_proj"] / 1e9, 18.2536, abs_tol=0.01)
    assert math.isclose(r["c_llm_lin"] / 1e9, 5360.1192, abs_tol=0.01)
    assert math.isclose(r["c_llm_attn"] / 1e9, 77.3094, abs_tol=0.01)
    expected_tf = r["c_tot"] / 1e12  # 6.429401
    assert math.isclose(expected_tf, 6.429401, abs_tol=1e-5)

    # Traps
    trap_train_3x = 3.0 * expected_tf
    trap_no_merge = (
        r["c_vit"]
        + 2 * N_PROJ_MAT * 1024
        + 2 * N_LLM_MAT * (1024 + 128)
        + 4 * L_LLM * ((1024 + 128) ** 2) * D_LLM
    ) / 1e12
    trap_no_vit = (r["c_proj"] + r["c_llm_lin"] + r["c_llm_attn"]) / 1e12
    trap_8b_full = (r["c_vit"] + r["c_proj"] + 2 * N_LLM_TOTAL * 384 + r["c_llm_attn"]) / 1e12

    assert math.isclose(trap_train_3x, 19.2882, abs_tol=1e-3)
    assert math.isclose(trap_no_merge, 17.8229, abs_tol=1e-3)
    assert math.isclose(trap_no_vit, 5.4557, abs_tol=1e-3)
    assert math.isclose(trap_8b_full, 7.2365, abs_tol=1e-3)

    _check_intervals_disjoint(
        "cap10-ex-01",
        round(expected_tf, 4),
        0.03,
        [
            (round(trap_train_3x, 4), 0.08),
            (round(trap_no_merge, 4), 0.08),
            (round(trap_no_vit, 4), 0.05),
            (round(trap_8b_full, 4), 0.05),
        ],
    )
    return expected_tf


def verify_ex_02() -> None:
    """Valida Exercicio 2: cadeia de variacao ViT global vs AnyRes e M* multi-imagem."""
    # (a) N_v = 9216 global vs 16 tiles de 576
    vit_attn_global = 4 * L_V * (9216**2) * D_V
    vit_attn_tiles = 16 * 4 * L_V * (576**2) * D_V
    assert math.isclose(vit_attn_global / 1e12, 10.5672, abs_tol=0.01)
    assert math.isclose(vit_attn_tiles / 1e12, 0.6605, abs_tol=0.005)
    assert vit_attn_global // vit_attn_tiles == 16

    # (c) 144 * M* + 128 = T* = 26624
    t_star = N_LLM_MAT // (2 * L_LLM * D_LLM)
    assert t_star == 26_624
    assert (t_star - 128) % 144 == 0
    m_star = (t_star - 128) // 144
    assert m_star == 184

    # Sanity check em M = 184
    t_tot = 144 * m_star + 128
    llm_lin = 2 * N_LLM_MAT * t_tot
    llm_attn = 4 * L_LLM * (t_tot**2) * D_LLM
    assert llm_lin == llm_attn
    assert math.isclose(llm_lin / 1e12, 371.635, abs_tol=0.02)


def verify_ex_03() -> float:
    """Valida Exercicio 3: packing [128, 256, 512, 512, 2048] e economia HBM."""
    lens = [128, 256, 512, 512, 2048]
    b_size = len(lens)
    t_max = max(lens)
    sum_t = sum(lens)
    sum_t2 = sum(t * t for t in lens)
    pad_t = b_size * t_max
    pad_t2 = b_size * (t_max**2)

    assert sum_t == 3456 and pad_t == 10_240
    assert sum_t2 == 4_800_512 and pad_t2 == 20_971_520

    rho_lin_pct = 100.0 * (1.0 - sum_t / pad_t)
    rho_quad_pct = 100.0 * (1.0 - sum_t2 / pad_t2)
    assert math.isclose(rho_lin_pct, 66.25, abs_tol=1e-9)
    assert math.isclose(rho_quad_pct, 77.109375, abs_tol=1e-9)

    mem_p_pad_gib = L_LLM * H_LLM * pad_t2 * 2 / (1024**3)
    mem_lse_pack_mib = L_LLM * H_LLM * sum_t * 4 / (1024**2)
    saved_gib = mem_p_pad_gib - mem_lse_pack_mib / 1024.0
    assert math.isclose(mem_p_pad_gib, 40.0, abs_tol=1e-12)
    assert math.isclose(mem_lse_pack_mib, 13.5, abs_tol=1e-12)
    assert math.isclose(saved_gib, 39.9868164, abs_tol=1e-5)

    trap_retained = 100.0 - rho_quad_pct
    trap_lin = rho_lin_pct
    trap_no_mask = 100.0 * (1.0 - (sum_t**2) / pad_t2)
    assert math.isclose(trap_retained, 22.890625, abs_tol=1e-6)
    assert math.isclose(trap_no_mask, 43.046875, abs_tol=1e-6)

    _check_intervals_disjoint(
        "cap10-ex-03",
        round(rho_quad_pct, 2),
        0.08,
        [
            (round(trap_retained, 2), 0.08),
            (round(trap_lin, 2), 0.08),
            (round(trap_no_mask, 2), 0.08),
        ],
    )
    return rho_quad_pct


def verify_ex_04() -> None:
    """Valida Exercicio 4 (claim_eval): impacto real da mascara hibrida sobre C_VLM."""
    for nvp, exp_attn_pct, exp_tot_pct in [(576, 66.73, 0.69), (4096, 93.99, 3.97)]:
        t_tot = nvp + 128
        a_causal = t_tot * (t_tot + 1) // 2
        a_hib = a_causal + nvp * (nvp - 1) // 2
        r_causal = flops_prisma8b_forward(nvp, 128, eta_mask=a_causal / (t_tot**2))
        r_hib = flops_prisma8b_forward(nvp, 128, eta_mask=a_hib / (t_tot**2))

        attn_gain = 100.0 * (r_hib["c_llm_attn"] - r_causal["c_llm_attn"]) / r_causal["c_llm_attn"]
        tot_gain = 100.0 * (r_hib["c_tot"] - r_causal["c_tot"]) / r_causal["c_tot"]
        assert math.isclose(attn_gain, exp_attn_pct, abs_tol=0.02)
        assert math.isclose(tot_gain, exp_tot_pct, abs_tol=0.02)


def verify_ex_05() -> None:
    """Valida Exercicio 5 (critique): vazamento causal sem mascara bloco-diagonal."""
    lens = [256, 512, 1024, 2048]
    t_pack = sum(lens)
    assert t_pack == 3840

    pairs_valid = sum(t * (t + 1) // 2 for t in lens)
    pairs_bug = t_pack * (t_pack + 1) // 2
    pairs_leak = pairs_bug - pairs_valid
    cross_pairs = sum(
        lens[i] * lens[j] for i in range(len(lens)) for j in range(i + 1, len(lens))
    )
    assert pairs_valid == 2_787_200
    assert pairs_bug == 7_374_720
    assert pairs_leak == 4_587_520 == cross_pairs
    assert math.isclose(pairs_bug / pairs_valid, 2.6459, abs_tol=1e-3)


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
    verify_section_1_flops_and_thresholds()
    verify_chart_series()
    verify_section_2_packing_and_proposition()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_val = verify_ex_01()
    verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap10-ex-01": ex01_val,
            "cap10-ex-03": ex03_val,
        }
    )
    print("cap10_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
