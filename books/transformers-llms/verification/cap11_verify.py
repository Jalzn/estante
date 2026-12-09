from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GIB = 1024 ** 3
MIB = 1024 ** 2
TIB = 1024 ** 4
GB_DEC = 10 ** 9

# Especificações congeladas do Lumen-LM (Wave Rollup 2 + cap07/cap09)
LUMEN_NANO = dict(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512)
LUMEN_7B = dict(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768)
LUMEN_70B = dict(L=80, d=8192, h=64, n_kv=8, d_ff=28672, V=32768)


def count_lumen_params(L: int, d: int, h: int, n_kv: int, d_ff: int, V: int) -> dict[str, int]:
    d_k = d // h
    gqa = 2 * d * d + 2 * d * (n_kv * d_k)
    ffn = 3 * d * d_ff
    norm_block = 2 * d
    block = gqa + ffn + norm_block
    non_emb = L * block + d
    emb = V * d
    return {
        "gqa": gqa,
        "ffn": ffn,
        "norm_block": norm_block,
        "block": block,
        "non_emb": non_emb,
        "emb": emb,
        "tied": emb + non_emb,
        "untied": 2 * emb + non_emb,
    }


PSI_7B = count_lumen_params(**LUMEN_7B)["untied"]
PSI_70B = count_lumen_params(**LUMEN_70B)["untied"]


def ring_reduce_scatter_bytes(msg_bytes: float, P: int) -> float:
    return ((P - 1) / P) * msg_bytes


def ring_all_gather_bytes(msg_bytes: float, P: int) -> float:
    return ((P - 1) / P) * msg_bytes


def ring_all_reduce_bytes(msg_bytes: float, P: int) -> float:
    return ring_reduce_scatter_bytes(msg_bytes, P) + ring_all_gather_bytes(msg_bytes, P)


def zero_static_memory_bytes(psi: int, n_d: int, stage: int, n_model: int = 1) -> float:
    """Memória estática (bytes/GPU) em treino misto BF16/FP32 (16*psi total)."""
    psi_local = psi / n_model
    if stage == 0:  # DDP
        return 16.0 * psi_local
    if stage == 1:  # ZeRO-1 (otimizador particionado)
        return 4.0 * psi_local + (12.0 * psi_local) / n_d
    if stage == 2:  # ZeRO-2 (otimizador + gradientes particionados)
        return 2.0 * psi_local + (14.0 * psi_local) / n_d
    if stage == 3:  # ZeRO-3 / FSDP (tudo particionado)
        return (16.0 * psi_local) / n_d
    raise ValueError(f"stage inválido: {stage}")


def pipeline_bubble_fraction(p: int, m: int, v: int = 1) -> float:
    return (p - 1) / (v * m + p - 1)


def verify_section_1_collectives() -> None:
    """Valida estados estáticos Lumen-7B/70B, coletivos em anel e topologia NVLink vs. IB."""
    assert PSI_7B == 5_939_400_704
    assert PSI_70B == 68_989_231_104

    mem_7b_gib = (16 * PSI_7B) / GIB
    mem_70b_gib = (16 * PSI_70B) / GIB
    mem_70b_tib = (16 * PSI_70B) / TIB
    assert abs(mem_7b_gib - 88.5039672852) < 1e-8
    assert mem_7b_gib > 80.0
    assert abs(mem_70b_gib - 1028.0196533203) < 1e-8
    assert abs(mem_70b_tib - 1.0039254427) < 1e-8
    assert mem_70b_gib > 1024.0

    # Primitivas coletivas em anel: P=1, P=2, P=8, P=64
    assert ring_all_reduce_bytes(1024.0, 1) == 0.0
    assert abs(ring_all_reduce_bytes(100.0, 2) - 100.0) < 1e-12
    assert abs(ring_reduce_scatter_bytes(100.0, 8) - 87.5) < 1e-12
    assert abs(ring_all_gather_bytes(100.0, 8) - 87.5) < 1e-12
    assert abs(ring_all_reduce_bytes(100.0, 8) - 175.0) < 1e-12
    assert abs(ring_all_reduce_bytes(1.0, 100000) - 2.0) < 1e-4

    # Contraste físico NVLink (900 GB/s bidirecional = 450 GB/s unidirecional) vs. IB NDR (50 GB/s unidirecional)
    nvlink_bi = 900.0
    nvlink_uni = 450.0
    ib_uni = 50.0
    ib_bi = 100.0
    assert nvlink_uni / ib_uni == 9.0
    assert nvlink_bi / ib_bi == 9.0


def verify_section_2_zero_and_checkpoint() -> float:
    """Valida tabela DDP/ZeRO-1/2/3 e checkpoint cap11-chk-zero-comunicacao."""
    # Tabela para Lumen-7B em N_d = 8 e Lumen-70B em N_d = 64
    z0_7b_8 = zero_static_memory_bytes(PSI_7B, 8, 0) / GIB
    z1_7b_8 = zero_static_memory_bytes(PSI_7B, 8, 1) / GIB
    z2_7b_8 = zero_static_memory_bytes(PSI_7B, 8, 2) / GIB
    z3_7b_8 = zero_static_memory_bytes(PSI_7B, 8, 3) / GIB
    assert abs(z0_7b_8 - 88.5039672852) < 1e-8
    assert abs(z1_7b_8 - 30.4232387543) < 1e-8
    assert abs(z2_7b_8 - 20.7431173325) < 1e-8
    assert abs(z3_7b_8 - 11.0629959106) < 1e-8

    z0_70b_64 = zero_static_memory_bytes(PSI_70B, 64, 0) / GIB
    z1_70b_64 = zero_static_memory_bytes(PSI_70B, 64, 1) / GIB
    z2_70b_64 = zero_static_memory_bytes(PSI_70B, 64, 2) / GIB
    z3_70b_64 = zero_static_memory_bytes(PSI_70B, 64, 3) / GIB
    assert abs(z0_70b_64 - 1028.0196533203) < 1e-8
    assert abs(z1_70b_64 - 269.0520186424) < 1e-8
    assert abs(z2_70b_64 - 142.5574128628) < 1e-8
    assert abs(z3_70b_64 - 16.0628070831) < 1e-8

    # Razão de comunicação: ZeRO-3 (3*Psi) vs. DDP/ZeRO-1/ZeRO-2 (2*Psi)
    assert abs(3.0 / 2.0 - 1.5) < 1e-12

    # Checkpoint cap11-chk-zero-comunicacao: Lumen-7B, ZeRO-2, N_d = 8 -> 20.7431173325 GiB
    # Traps: DDP (88.50), ZeRO-1 (30.42), ZeRO-3 (11.06), esquecer 2*Psi pesos (9.68)
    trap_only_sharded = ((14.0 * PSI_7B) / 8.0) / GIB
    assert abs(trap_only_sharded - 9.6801214218) < 1e-8
    assert abs(z2_7b_8 - ((2.0 * PSI_7B) / GIB + trap_only_sharded)) < 1e-12

    return z2_7b_8


def verify_section_3_tp_and_pipeline() -> None:
    """Valida equivalência algébrica do TP (GQA + SwiGLU) e derivação da bolha 1F1B."""
    torch.manual_seed(11)
    B, T = 2, 6
    d, h, n_kv, d_ff = LUMEN_NANO["d"], LUMEN_NANO["h"], LUMEN_NANO["n_kv"], LUMEN_NANO["d_ff"]
    d_k = d // h
    nt = 2

    # 1. Equivalência TP para GQA (colunas em W_Q, W_K, W_V; linhas em W_O)
    x_mono = torch.randn(B, T, d, dtype=torch.float64, requires_grad=True)
    Wq = torch.randn(d, h * d_k, dtype=torch.float64, requires_grad=True)
    Wk = torch.randn(d, n_kv * d_k, dtype=torch.float64, requires_grad=True)
    Wv = torch.randn(d, n_kv * d_k, dtype=torch.float64, requires_grad=True)
    Wo = torch.randn(h * d_k, d, dtype=torch.float64, requires_grad=True)

    def gqa_mono(x: torch.Tensor) -> torch.Tensor:
        q = (x @ Wq).view(B, T, h, d_k).transpose(1, 2)
        k = (x @ Wk).view(B, T, n_kv, d_k).transpose(1, 2).repeat_interleave(h // n_kv, dim=1)
        v = (x @ Wv).view(B, T, n_kv, d_k).transpose(1, 2).repeat_interleave(h // n_kv, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return out.transpose(1, 2).contiguous().view(B, T, d) @ Wo

    y_mono = gqa_mono(x_mono)
    g_out = torch.randn_like(y_mono)
    (y_mono * g_out).sum().backward()

    # Versão TP (nt = 2): cada rank guarda h/2 cabeças Q e n_kv/2 cabeças K,V
    x_tp = x_mono.detach().clone().requires_grad_(True)
    Wq_shards = [w.detach().clone().requires_grad_(True) for w in Wq.chunk(nt, dim=1)]
    Wk_shards = [w.detach().clone().requires_grad_(True) for w in Wk.chunk(nt, dim=1)]
    Wv_shards = [w.detach().clone().requires_grad_(True) for w in Wv.chunk(nt, dim=1)]
    Wo_shards = [w.detach().clone().requires_grad_(True) for w in Wo.chunk(nt, dim=0)]

    h_loc, nkv_loc = h // nt, n_kv // nt
    partials = []
    for r in range(nt):
        qr = (x_tp @ Wq_shards[r]).view(B, T, h_loc, d_k).transpose(1, 2)
        kr = (x_tp @ Wk_shards[r]).view(B, T, nkv_loc, d_k).transpose(1, 2).repeat_interleave(h_loc // nkv_loc, dim=1)
        vr = (x_tp @ Wv_shards[r]).view(B, T, nkv_loc, d_k).transpose(1, 2).repeat_interleave(h_loc // nkv_loc, dim=1)
        outr = F.scaled_dot_product_attention(qr, kr, vr, is_causal=True)
        partials.append(outr.transpose(1, 2).contiguous().view(B, T, h_loc * d_k) @ Wo_shards[r])
    y_tp = sum(partials)
    (y_tp * g_out).sum().backward()

    assert (y_mono - y_tp).abs().max().item() < 1e-12
    assert x_mono.grad is not None and x_tp.grad is not None
    assert (x_mono.grad - x_tp.grad).abs().max().item() < 1e-12
    assert (Wq.grad - torch.cat([w.grad for w in Wq_shards], dim=1)).abs().max().item() < 1e-12
    assert (Wk.grad - torch.cat([w.grad for w in Wk_shards], dim=1)).abs().max().item() < 1e-12
    assert (Wv.grad - torch.cat([w.grad for w in Wv_shards], dim=1)).abs().max().item() < 1e-12
    assert (Wo.grad - torch.cat([w.grad for w in Wo_shards], dim=0)).abs().max().item() < 1e-12

    # 2. Bolha de pipeline GPipe / 1F1B / 1F1B intercalado
    assert pipeline_bubble_fraction(1, 32) == 0.0
    assert abs(pipeline_bubble_fraction(4, 1) - 0.75) < 1e-12
    assert abs(pipeline_bubble_fraction(4, 32) - 3.0 / 35.0) < 1e-12
    assert abs(pipeline_bubble_fraction(4, 32, v=2) - 3.0 / 67.0) < 1e-12

    # Independência de t_b / t_f
    for tf, tb in [(1.0, 2.0), (1.0, 3.0), (2.5, 4.1)]:
        p, m = 4, 32
        t_bubble = (p - 1) * (tf + tb)
        t_total = (m + p - 1) * (tf + tb)
        assert abs((t_bubble / t_total) - pipeline_bubble_fraction(p, m)) < 1e-12


def verify_section_4_cp_checkpointing() -> None:
    """Valida equivalência de volume SP vs. TP e custo +33.3% do activation checkpointing."""
    for nt in [2, 4, 8]:
        M = 128.0 * MIB
        # SP substitui 1 All-Reduce (2*(nt-1)/nt * M) por 1 All-Gather + 1 Reduce-Scatter
        vol_tp = ring_all_reduce_bytes(M, nt)
        vol_sp = ring_all_gather_bytes(M, nt) + ring_reduce_scatter_bytes(M, nt)
        assert abs(vol_tp - vol_sp) < 1e-9

    # Activation checkpointing: 6ND -> 8ND (+33.33%)
    c_std = 6.0
    c_ckpt = 2.0 + 2.0 + 4.0
    assert c_ckpt == 8.0
    assert abs((c_ckpt - c_std) / c_std - 1.0 / 3.0) < 1e-12


def verify_worked_example() -> None:
    """Valida Exemplo 11.1: Lumen-70B em 64 GPUs (Nt=8, Np=4, Nd=2, ZeRO-1, 1F1B)."""
    N_t, N_p, N_d = 8, 4, 2
    assert N_t * N_p * N_d == 64
    L, d, h, n_kv = LUMEN_70B["L"], LUMEN_70B["d"], LUMEN_70B["h"], LUMEN_70B["n_kv"]
    assert h % N_t == 0 and n_kv % N_t == 0 and L % N_p == 0
    layers_per_stage = L // N_p
    assert layers_per_stage == 20

    # Passo 1 — Estados estáticos
    mem_total_gib = (16 * PSI_70B) / GIB
    mem_no_zero_gib = zero_static_memory_bytes(PSI_70B, N_d, 0, n_model=N_t * N_p) / GIB
    mem_z1_gib = zero_static_memory_bytes(PSI_70B, N_d, 1, n_model=N_t * N_p) / GIB
    mem_pg_gib = (4.0 * PSI_70B / (N_t * N_p)) / GIB
    mem_opt_gib = (12.0 * PSI_70B / (N_t * N_p * N_d)) / GIB
    assert abs(mem_total_gib - 1028.0196533203) < 1e-8
    assert abs(mem_no_zero_gib - 32.1256141663) < 1e-8
    assert abs(mem_pg_gib - 8.0314035416) < 1e-8
    assert abs(mem_opt_gib - 12.0471053123) < 1e-8
    assert abs(mem_z1_gib - 20.0785088539) < 1e-8
    assert abs(mem_z1_gib - (mem_pg_gib + mem_opt_gib)) < 1e-12

    # Passo 2 — Tráfego coletivo (TP intra-nó vs. PP inter-nó)
    B_global, T, B_mu = 128, 4096, 2
    m = B_global // (N_d * B_mu)
    assert m == 32
    assert B_global * T == 524_288

    act_bytes = B_mu * T * d * 2  # BF16
    act_mib = act_bytes / MIB
    assert act_mib == 128.0
    ar_bytes = ring_all_reduce_bytes(act_bytes, N_t)
    ar_mib = ar_bytes / MIB
    assert abs(ar_mib - 224.0) < 1e-12
    # 2 All-Reduce por bloco * 20 blocos por estágio = 40 All-Reduce no forward
    tp_fwd_stage_mib = 2 * layers_per_stage * ar_mib
    assert abs(tp_fwd_stage_mib - 8960.0) < 1e-12
    assert abs((tp_fwd_stage_mib / 1024.0) - 8.75) < 1e-12
    # PP envia 1 tensor de fronteira por microlote no forward (128 MiB)
    assert abs(tp_fwd_stage_mib / act_mib - 70.0) < 1e-12

    # Passo 3 — Bolha 1F1B e ativações retidas (estágio 0 com checkpointing por bloco)
    f_bubble = pipeline_bubble_fraction(N_p, m)
    assert abs(f_bubble - 3.0 / 35.0) < 1e-12
    assert abs(f_bubble * 100.0 - 8.5714285714) < 1e-6
    assert abs((1.0 - f_bubble) * 100.0 - 91.4285714286) < 1e-6

    # Sem SP: p * (L/p) * act_bytes = L * act_bytes = 80 * 128 MiB = 10.0 GiB
    act_1f1b_gib = (N_p * layers_per_stage * act_bytes) / GIB
    assert abs(act_1f1b_gib - 10.0) < 1e-12
    act_1f1b_sp_gib = act_1f1b_gib / N_t
    assert abs(act_1f1b_sp_gib - 1.25) < 1e-12

    # Passo 4 — Teto de memória (80 GiB)
    workspace_gib = 12.0
    total_used_gib = mem_z1_gib + act_1f1b_gib + workspace_gib
    headroom_gib = 80.0 - total_used_gib
    assert abs(total_used_gib - 42.0785088539) < 1e-8
    assert abs(headroom_gib - 37.9214911461) < 1e-8
    assert abs((headroom_gib / 80.0) * 100.0 - 47.4018639326) < 1e-6


def verify_codewalk_megatron_tp() -> None:
    """Valida equivalência exata (forward e backward) do codewalk cap11-code-megatron-tp."""
    torch.manual_seed(11)
    B, T, d, d_ff = 2, 16, LUMEN_NANO["d"], LUMEN_NANO["d_ff"]

    for nt in (2, 4, 8):
        x_ref = torch.randn(B, T, d, requires_grad=True)
        w_gate = (torch.randn(d, d_ff) * 0.02).detach().requires_grad_(True)
        w_up = (torch.randn(d, d_ff) * 0.02).detach().requires_grad_(True)
        w_down = (torch.randn(d_ff, d) * 0.02).detach().requires_grad_(True)

        # Versão monolítica (SwiGLU completa)
        y_ref = (F.silu(x_ref @ w_gate) * (x_ref @ w_up)) @ w_down
        g_out = torch.randn_like(y_ref)
        (y_ref * g_out).sum().backward()

        # Versão Megatron TP (coluna em W_gate/W_up; linha em W_down; 1 All-Reduce)
        x_tp = x_ref.detach().clone().requires_grad_(True)
        wg_s = [w.detach().clone().requires_grad_(True) for w in w_gate.chunk(nt, dim=1)]
        wu_s = [w.detach().clone().requires_grad_(True) for w in w_up.chunk(nt, dim=1)]
        wd_s = [w.detach().clone().requires_grad_(True) for w in w_down.chunk(nt, dim=0)]

        partials = []
        for r in range(nt):
            h_r = F.silu(x_tp @ wg_s[r]) * (x_tp @ wu_s[r])
            partials.append(h_r @ wd_s[r])
        y_tp = torch.stack(partials, dim=0).sum(dim=0)  # All-Reduce (soma)
        (y_tp * g_out).sum().backward()

        diff_fwd = (y_ref - y_tp).abs().max().item()
        assert x_ref.grad is not None and x_tp.grad is not None
        diff_gx = (x_ref.grad - x_tp.grad).abs().max().item()
        diff_gwg = (w_gate.grad - torch.cat([w.grad for w in wg_s], dim=1)).abs().max().item()
        diff_gwu = (w_up.grad - torch.cat([w.grad for w in wu_s], dim=1)).abs().max().item()
        diff_gwd = (w_down.grad - torch.cat([w.grad for w in wd_s], dim=0)).abs().max().item()

        assert diff_fwd < 1e-6, f"nt={nt} diff_fwd={diff_fwd}"
        assert diff_gx < 1e-6, f"nt={nt} diff_gx={diff_gx}"
        assert diff_gwg < 1e-6, f"nt={nt} diff_gwg={diff_gwg}"
        assert diff_gwu < 1e-6, f"nt={nt} diff_gwu={diff_gwu}"
        assert diff_gwd < 1e-6, f"nt={nt} diff_gwd={diff_gwd}"


def verify_ex_01() -> float:
    """Ex. 1 (warmup/apply): Anel All-Reduce M=1 GiB, P=8 em NVLink vs. InfiniBand."""
    M = 1.0 * GIB
    P = 8
    vol_bytes = ring_all_reduce_bytes(M, P)
    vol_gib = vol_bytes / GIB
    assert abs(vol_gib - 1.75) < 1e-12
    assert vol_bytes == 1_879_048_192.0

    t_nvlink_ms = (vol_bytes / (450.0 * GB_DEC)) * 1e3
    t_ib_ms = (vol_bytes / (50.0 * GB_DEC)) * 1e3
    assert abs(t_nvlink_ms - 4.1756626489) < 1e-6
    assert abs(t_ib_ms - 37.58096384) < 1e-12
    assert abs(t_ib_ms / t_nvlink_ms - 9.0) < 1e-12

    # Traps:
    trap_no_factor2 = (ring_reduce_scatter_bytes(M, P) / (50.0 * GB_DEC)) * 1e3  # 18.79048192
    trap_no_pm1 = ((2.0 * M) / (50.0 * GB_DEC)) * 1e3  # 42.94967296
    trap_dec_gb = ((1.75 * GB_DEC) / (50.0 * GB_DEC)) * 1e3  # 35.0
    assert abs(trap_no_factor2 - 18.79048192) < 1e-8
    assert abs(trap_no_pm1 - 42.94967296) < 1e-8
    assert abs(trap_dec_gb - 35.0) < 1e-12

    return t_ib_ms


def verify_ex_02() -> float:
    """Ex. 2 (fading/variation_chain): Fronteira ZeRO-1/2/3 no Lumen-7B em GPUs de 24 GiB."""
    limit_gib = 16.0
    z1 = zero_static_memory_bytes(PSI_7B, 8, 1) / GIB
    z2 = zero_static_memory_bytes(PSI_7B, 8, 2) / GIB
    z3 = zero_static_memory_bytes(PSI_7B, 8, 3) / GIB
    assert z1 > limit_gib and z2 > limit_gib and z3 <= limit_gib

    # Menor N_d inteiro para ZeRO-2 <= 16 GiB
    # 2*Psi + 14*Psi/N_d <= 16 GiB => N_d >= 14*Psi / (16 GiB - 2*Psi)
    n_d_cont = (14.0 * PSI_7B) / (limit_gib * GIB - 2.0 * PSI_7B)
    assert abs(n_d_cont - 15.6858228134) < 1e-8
    n_d_min = math.ceil(n_d_cont)
    assert n_d_min == 16
    assert (n_d_min & (n_d_min - 1)) == 0  # potência de 2

    z2_16 = zero_static_memory_bytes(PSI_7B, 16, 2) / GIB
    assert abs(z2_16 - 15.9030566216) < 1e-8
    assert z2_16 <= limit_gib
    z2_15 = zero_static_memory_bytes(PSI_7B, 15, 2) / GIB
    assert z2_15 > limit_gib

    # Comparação de volume de comunicação (elementos de parâmetro por GPU)
    comm_z3_8 = 3.0 * (7.0 / 8.0)   # 2.625 * Psi
    comm_z2_16 = 2.0 * (15.0 / 16.0)  # 1.875 * Psi
    assert abs(comm_z3_8 - 2.625) < 1e-12
    assert abs(comm_z2_16 - 1.875) < 1e-12
    reduction_pct = (1.0 - comm_z2_16 / comm_z3_8) * 100.0
    assert abs(reduction_pct - (2.0 / 7.0) * 100.0) < 1e-9  # 28.5714%

    return float(n_d_min)


def verify_ex_03() -> None:
    """Ex. 3 (diagnosis/claim_eval): TP=16 entre dois nós no Lumen-70B vs. TP=8, PP=2."""
    h, n_kv, d_ff = LUMEN_70B["h"], LUMEN_70B["n_kv"], LUMEN_70B["d_ff"]
    assert h % 16 == 0
    assert d_ff % 16 == 0
    assert n_kv % 16 != 0  # 8 não é divisível por 16!
    assert n_kv % 8 == 0   # 1 cabeça K,V por GPU em Nt=8

    # Comparação com Nt=8, Np=2, m=16
    f_bubble_alt = pipeline_bubble_fraction(2, 16)
    assert abs(f_bubble_alt - 1.0 / 17.0) < 1e-12
    assert abs(f_bubble_alt * 100.0 - 5.8823529412) < 1e-6


def verify_ex_04() -> float:
    """Ex. 4 (application/critique): Dobrar p=4->8 cortando m=32->16 e 1F1B intercalado."""
    f_before = pipeline_bubble_fraction(4, 32) * 100.0
    f_after = pipeline_bubble_fraction(8, 16) * 100.0
    assert abs(f_before - (300.0 / 35.0)) < 1e-12
    assert abs(f_after - (700.0 / 23.0)) < 1e-12
    assert abs(f_after / f_before - 3.5507246377) < 1e-6

    # Memória de ativações 1F1B no estágio 0: p * (L/p) * (2 * B_mu * T * d) = L * 2 * B_mu * T * d
    # Dobrar B_mu dobra exatamente a memória (fator 2x)
    L = LUMEN_70B["L"]
    mem_before = 4 * (L // 4) * 1
    mem_after = 8 * (L // 8) * 2
    assert mem_after / mem_before == 2.0

    # 1F1B intercalado: (p - 1) / (v*m + p - 1) < 0.10 com p=8, m=16
    for v in range(1, 4):
        assert pipeline_bubble_fraction(8, 16, v=v) >= 0.10
    assert pipeline_bubble_fraction(8, 16, v=4) < 0.10
    assert abs(pipeline_bubble_fraction(8, 16, v=4) * 100.0 - (700.0 / 71.0)) < 1e-12
    # Nota de divisibilidade para L=80: 8*4=32 não divide 80, mas 8*5=40 divide 80 (2 camadas/bloco virtual)
    assert L % (8 * 4) != 0 and L % (8 * 5) == 0
    assert abs(pipeline_bubble_fraction(8, 16, v=5) * 100.0 - (700.0 / 87.0)) < 1e-12

    # Traps:
    trap_linear = (7.0 / 16.0) * 100.0  # 43.75%
    trap_double = 2.0 * f_before        # 17.14%
    trap_keep_m = pipeline_bubble_fraction(8, 32) * 100.0  # 17.95%
    trap_p_over = (8.0 / (16.0 + 8.0)) * 100.0  # 33.33%
    assert abs(trap_linear - 43.75) < 1e-12
    assert abs(trap_double - 17.1428571429) < 1e-6
    assert abs(trap_keep_m - 17.9487179487) < 1e-6
    assert abs(trap_p_over - 33.3333333333) < 1e-6

    return f_after


def verify_ex_05() -> float:
    """Ex. 5 (interleaved/synthesis cap07+cap09+cap10+cap11): Lumen-70B Chinchilla em 256 GPUs."""
    N_t, N_p, N_d = 8, 4, 8
    assert N_t * N_p * N_d == 256
    B_global, T, B_mu = 512, 4096, 2

    # (a) Memória estática ZeRO-1 + microlotes + bolha
    mem_z1_gib = zero_static_memory_bytes(PSI_70B, N_d, 1, n_model=N_t * N_p) / GIB
    assert abs(mem_z1_gib - 11.0431798697) < 1e-8
    m = B_global // (N_d * B_mu)
    assert m == 32
    f_bubble = pipeline_bubble_fraction(N_p, m)
    assert abs(f_bubble - 3.0 / 35.0) < 1e-12

    # (b) Chinchilla D = 20 * Psi, C_real = 8 * Psi * D (com checkpointing +33.3%)
    D = 20 * PSI_70B
    assert D == 1_379_784_622_080
    C_base = 6.0 * PSI_70B * D
    C_real = 8.0 * PSI_70B * D
    assert abs(C_base / 1e23 - 5.7114168100) < 1e-8
    assert abs(C_real / 1e23 - 7.6152224133) < 1e-8

    throughput_cluster = 256.0 * 400.0e12  # 1.024e17 FLOP/s
    assert abs(throughput_cluster - 1.024e17) < 1.0
    time_s = C_real / throughput_cluster
    time_days = time_s / 86400.0
    assert abs(time_days - 86.0733870139) < 1e-8

    # (c) Sem FlashAttention em T = 32768, h_loc = 8, B_mu = 2: S e P em BF16
    T_long = 32768
    h_loc = LUMEN_70B["h"] // N_t
    assert h_loc == 8
    sp_bytes = 2 * B_mu * h_loc * (T_long ** 2) * 2  # S e P em BF16
    assert abs(sp_bytes / GIB - 64.0) < 1e-12

    # Traps:
    trap_no_ckpt = (C_base / throughput_cluster) / 86400.0  # 64.5550 dias
    trap_peak = (C_real / (256.0 * 1000.0e12)) / 86400.0    # 34.4294 dias
    psi_round = 70e9
    trap_70b_round = ((8.0 * psi_round * (20.0 * psi_round)) / throughput_cluster) / 86400.0  # 88.6140 dias
    assert abs(trap_no_ckpt - 64.5550402604) < 1e-8
    assert abs(trap_peak - 34.4293548056) < 1e-8
    assert abs(trap_70b_round - 88.6140046296) < 1e-8

    return time_days


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap11.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (tol <= 1e-9)."""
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
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_section_1_collectives()
    chk_zero = verify_section_2_zero_and_checkpoint()
    verify_section_3_tp_and_pipeline()
    verify_section_4_cp_checkpointing()
    verify_worked_example()
    verify_codewalk_megatron_tp()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    verify_ex_03()
    ex04 = verify_ex_04()
    ex05 = verify_ex_05()

    computed = {
        "cap11-chk-zero-comunicacao": chk_zero,
        "cap11-ex-01": ex01,
        "cap11-ex-02": ex02,
        "cap11-ex-04": ex04,
        "cap11-ex-05": ex05,
    }
    validate_env_numeric_checks(computed)
    print("cap11_verify.py: todas as verificacoes passaram com sucesso.")
    for k, v in computed.items():
        print(f"  {k}: {v:.10f}")


if __name__ == "__main__":
    main()
