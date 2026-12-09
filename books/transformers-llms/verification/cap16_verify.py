from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3
GB_DEC = 10 ** 9

# Hardware de referência (cap10): H100 SXM5
PI_H100 = 989e12       # FLOP/s (BF16 denso)
BW_H100 = 3.35e12      # bytes/s (HBM3)
I_RIDGE = PI_H100 / BW_H100  # 295.223880597... FLOP/byte

# Especificações congeladas do Lumen-LM (Wave Rollup 4)
LUMEN_NANO = dict(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512)
LUMEN_7B = dict(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768)
LUMEN_70B = dict(L=80, d=8192, h=64, n_kv=8, d_ff=28672, V=32768)


def count_lumen_params(L: int, d: int, h: int, n_kv: int, d_ff: int, V: int) -> int:
    d_k = d // h
    gqa = 2 * d * d + 2 * d * (n_kv * d_k)
    ffn = 3 * d * d_ff
    norm_block = 2 * d
    non_emb = L * (gqa + ffn + norm_block) + d
    emb = V * d
    return 2 * emb + non_emb


PSI_7B = count_lumen_params(**LUMEN_7B)
PSI_7B_MHA = count_lumen_params(L=32, d=4096, h=32, n_kv=32, d_ff=11008, V=32768)
PSI_70B = count_lumen_params(**LUMEN_70B)
PSI_70B_MHA = count_lumen_params(L=80, d=8192, h=64, n_kv=64, d_ff=28672, V=32768)


def softmax_tau(logits: np.ndarray, tau: float) -> np.ndarray:
    scaled = logits / tau
    e = np.exp(scaled - np.max(scaled))
    return e / np.sum(e)


def shannon_entropy(probs: np.ndarray) -> float:
    mask = probs > 0.0
    return float(-np.sum(probs[mask] * np.log(probs[mask])))


def kv_cache_bytes(L: int, n_kv: int, d_k: int, T: int, B: int, b: int = 2) -> int:
    return 2 * L * n_kv * d_k * T * B * b


def verify_section_1_sampling_and_checkpoint() -> float:
    """Valida derivada dH/dtau = Var(Z)/tau^3, limites e checkpoint cap16-chk-truncamento-suporte."""
    # 1. Verificação numérica da identidade dH/dtau = Var_{p(tau)}(Z) / tau^3
    z = np.array([3.1, 1.8, 0.5, -0.4, -1.2], dtype=np.float64)
    eps = 1e-6
    prev_h = -1.0
    for tau in (0.25, 0.5, 0.8, 1.0, 1.5, 2.5, 5.0):
        p = softmax_tau(z, tau)
        h_val = shannon_entropy(p)
        assert h_val > prev_h
        prev_h = h_val
        mean_z = float(np.sum(p * z))
        var_z = float(np.sum(p * (z - mean_z) ** 2))
        analytic = var_z / (tau ** 3)
        numeric = (shannon_entropy(softmax_tau(z, tau + eps)) - shannon_entropy(softmax_tau(z, tau - eps))) / (2.0 * eps)
        assert abs(analytic - numeric) <= 1e-7
        assert analytic > 0.0

    # Caso limite: logits constantes -> derivada nula e entropia constante ln(|V|)
    z_const = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    for tau in (0.1, 1.0, 10.0):
        p_c = softmax_tau(z_const, tau)
        assert abs(shannon_entropy(p_c) - math.log(4.0)) <= 1e-12

    # Limites extremos tau -> 0+ e tau -> inf
    assert softmax_tau(z, 1e-3)[0] > 0.999999
    assert abs(shannon_entropy(softmax_tau(z, 1e4)) - math.log(len(z))) < 1e-6

    # 2. Checkpoint 1 (cap16-chk-truncamento-suporte): p = [0.60, 0.25, 0.10, 0.03, 0.02], min-p = 0.10
    p_chk = np.array([0.60, 0.25, 0.10, 0.03, 0.02], dtype=np.float64)
    assert abs(float(p_chk.sum()) - 1.0) <= 1e-12
    thr = 0.10 * p_chk[0]  # 0.06
    keep_minp = p_chk >= thr
    assert int(keep_minp.sum()) == 3
    mass_minp = float(p_chk[keep_minp].sum())  # 0.95
    assert abs(mass_minp - 0.95) <= 1e-12
    expected_p1 = float(p_chk[0] / mass_minp)  # 12/19 = 0.631578947368...
    assert abs(expected_p1 - 12.0 / 19.0) <= 1e-12

    # Traps do checkpoint 1
    trap_topp_085 = 0.60 / 0.85  # 12/17 = 0.705882352941...
    trap_no_renorm = 0.60
    trap_keep_4 = 0.60 / 0.98    # 30/49 = 0.612244897959...
    assert abs(trap_topp_085 - 12.0 / 17.0) <= 1e-12
    assert abs(trap_no_renorm - 0.60) <= 1e-12
    assert abs(trap_keep_4 - 30.0 / 49.0) <= 1e-12

    return expected_p1


def verify_section_2_kv_cache_and_table() -> None:
    """Valida contabilidade exata do KV cache no Lumen-7B e Lumen-70B e tabela de capacidade."""
    assert PSI_7B == 5_939_400_704
    assert PSI_7B_MHA == 6_744_707_072
    assert PSI_70B == 68_989_231_104
    assert PSI_70B_MHA == 78_384_472_064

    # Lumen-7B (L=32, d_k=128, BF16 b=2)
    kv_7b_mha_tok = kv_cache_bytes(32, 32, 128, 1, 1, 2)
    kv_7b_gqa_tok = kv_cache_bytes(32, 8, 128, 1, 1, 2)
    kv_7b_mqa_tok = kv_cache_bytes(32, 1, 128, 1, 1, 2)
    assert kv_7b_mha_tok == 512 * KIB
    assert kv_7b_gqa_tok == 128 * KIB
    assert kv_7b_mqa_tok == 16 * KIB
    assert kv_7b_mha_tok // kv_7b_gqa_tok == 4
    assert kv_cache_bytes(32, 8, 128, 8192, 1, 2) == 1 * GIB
    assert kv_cache_bytes(32, 32, 128, 8192, 1, 2) == 4 * GIB
    assert kv_cache_bytes(32, 1, 128, 8192, 1, 2) == 128 * MIB

    # Lumen-70B (L=80, d_k=128, BF16 b=2)
    kv_70b_mha_tok = kv_cache_bytes(80, 64, 128, 1, 1, 2)
    kv_70b_gqa_tok = kv_cache_bytes(80, 8, 128, 1, 1, 2)
    assert kv_70b_mha_tok == int(2.5 * MIB)
    assert kv_70b_gqa_tok == 320 * KIB
    assert kv_70b_mha_tok // kv_70b_gqa_tok == 8
    assert kv_cache_bytes(80, 8, 128, 8192, 1, 2) == int(2.5 * GIB)
    assert kv_cache_bytes(80, 64, 128, 8192, 1, 2) == 20 * GIB

    # Capacidade em H100 (80 GiB) no Lumen-7B para T = 4096 e T = 8192
    w_7b_gqa_gib = (2 * PSI_7B) / GIB
    w_7b_mha_gib = (2 * PSI_7B_MHA) / GIB
    assert abs(w_7b_gqa_gib - 11.062995910644531) <= 1e-12
    assert abs(w_7b_mha_gib - 12.562995910644531) <= 1e-12

    assert math.floor((80.0 - w_7b_gqa_gib) / 0.5) == 137   # GQA T=4096
    assert math.floor((80.0 - w_7b_mha_gib) / 2.0) == 33    # MHA T=4096
    assert math.floor((80.0 - w_7b_gqa_gib) / 1.0) == 68    # GQA T=8192
    assert math.floor((80.0 - w_7b_mha_gib) / 4.0) == 16    # MHA T=8192


def verify_section_3_chart_and_checkpoint() -> float:
    """Valida gráfico cap16-chart-roofline-kv, fallback do lab e checkpoint cap16-chk-teto-vram-lote."""
    assert abs(I_RIDGE - 295.2238805970149) <= 1e-9

    batches = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    T = 4096
    kv_gqa_seq = kv_cache_bytes(32, 8, 128, T, 1, 2)   # 0.5 GiB
    kv_mha_seq = kv_cache_bytes(32, 32, 128, T, 1, 2)  # 2.0 GiB
    w_gqa = 2 * PSI_7B
    w_mha = 2 * PSI_7B_MHA

    i_gqa = [round((2 * PSI_7B * B) / (w_gqa + B * kv_gqa_seq), 2) for B in batches]
    i_mha = [round((2 * PSI_7B_MHA * B) / (w_mha + B * kv_mha_seq), 2) for B in batches]
    tps_gqa = [round(B / ((w_gqa + B * kv_gqa_seq) / BW_H100), 1) for B in batches]
    tps_mha = [round(B / ((w_mha + B * kv_mha_seq) / BW_H100), 1) for B in batches]

    # Prefill causal no Lumen-7B GQA (T_p = 4096): compute-bound -> vazão constante
    f_prefill_1 = 2 * PSI_7B * T + 2 * 32 * 4096 * (T ** 2)
    tps_prefill_val = round(T / (f_prefill_1 / PI_H100), 1)
    tps_prefill = [tps_prefill_val for _ in batches]

    assert i_gqa == [0.96, 1.83, 3.39, 5.88, 9.29, 13.08, 16.44, 18.87, 20.37, 21.21]
    assert i_mha == [0.86, 1.52, 2.44, 3.52, 4.51, 5.25, 5.72, 5.99, 6.13, 6.21]
    assert tps_gqa == [269.8, 517.3, 955.3, 1657.0, 2618.6, 3689.1, 4636.8, 5320.2, 5743.5, 5981.4]
    assert tps_mha == [214.2, 376.7, 606.9, 873.8, 1120.2, 1304.0, 1420.5, 1487.0, 1522.6, 1541.1]
    assert tps_prefill_val == 76355.7
    assert all(v > 0 for v in i_gqa + i_mha + tps_gqa + tps_mha + tps_prefill)

    # Tetos assintóticos (B -> inf) em T = 4096
    i_asymp_gqa = (2 * PSI_7B) / kv_gqa_seq
    i_asymp_mha = (2 * PSI_7B_MHA) / kv_mha_seq
    tps_asymp_gqa = BW_H100 / kv_gqa_seq
    tps_asymp_mha = BW_H100 / kv_mha_seq
    assert abs(i_asymp_gqa - 22.125991821289062) <= 1e-9
    assert abs(i_asymp_mha - 6.281497955322266) <= 1e-9
    assert abs(tps_asymp_gqa - 6239.861249923706) <= 1e-6
    assert abs(tps_asymp_mha - 1559.9653124809265) <= 1e-6

    # Utilização aritmética em B = 1 (fratura produtiva: < 0,4%)
    util_b1 = i_gqa[0] / I_RIDGE
    assert 0.003 < util_b1 < 0.004

    # Fallback do lab: B = 8, T = 4096, gqa8 vs mha
    tpot_lab_gqa_ms = ((w_gqa + 8 * kv_gqa_seq) / BW_H100) * 1e3
    tpot_lab_mha_ms = ((w_mha + 8 * kv_mha_seq) / BW_H100) * 1e3
    assert abs(tpot_lab_gqa_ms - 4.827990657910448) <= 1e-9
    assert abs(tpot_lab_mha_ms - 9.155009948656716) <= 1e-9

    # Checkpoint 2 (cap16-chk-teto-vram-lote): B_max em 80 GiB para Lumen-7B GQA, T = 8192
    b_max = math.floor((80.0 - (w_gqa / GIB)) / 1.0)
    assert b_max == 68
    return float(b_max)


def verify_worked_example() -> None:
    """Valida cap16-we-amostragem-kv-roofline (amostragem em 5 logits + Lumen-7B B=8, T_p=4096)."""
    # Parte A: z = [2.4, 1.2, 0.4, 0.2, 0.0], tau = 0.8
    z = np.array([2.4, 1.2, 0.4, 0.2, 0.0], dtype=np.float64)
    tau = 0.8
    p = softmax_tau(z, tau)
    assert np.allclose(p, [0.70475636, 0.15725240, 0.05784992, 0.04505357, 0.03508775], atol=1e-7)
    cs = np.cumsum(p)
    assert cs[1] < 0.90 and cs[2] >= 0.90  # top-p = 0.90 mantém 3 tokens
    p_topp = p[:3] / p[:3].sum()
    assert abs(float(p[:3].sum()) - 0.91985868) <= 1e-7
    assert np.allclose(p_topp, [0.76615721, 0.17095278, 0.06289001], atol=1e-7)

    thr = 0.10 * p[0]  # 0.07047564
    mask_minp = p >= thr
    assert int(mask_minp.sum()) == 2  # min-p = 0.10 mantém apenas 2 tokens
    p_minp = p[mask_minp] / p[mask_minp].sum()
    assert abs(float(p[mask_minp].sum()) - 0.86200876) <= 1e-7
    assert np.allclose(p_minp, [0.81757448, 0.18242552], atol=1e-7)

    # Parte B: Lumen-7B GQA, B = 8, T_p = 4096, BF16, H100 SXM5
    B, T_p = 8, 4096
    mkv = kv_cache_bytes(32, 8, 128, T_p, B, 2)
    assert mkv == 4 * GIB
    w_bytes = 2 * PSI_7B
    tot_bytes = w_bytes + mkv
    assert abs(tot_bytes / GIB - 15.062995910644531) <= 1e-12
    assert abs(tot_bytes / GB_DEC - 16.173768704) <= 1e-9

    f_lin = 2 * PSI_7B * T_p * B
    f_attn = 2 * 32 * 4096 * (T_p ** 2) * B
    f_tot = f_lin + f_attn
    ttft_lin_ms = (f_lin / PI_H100) * 1e3
    ttft_tot_ms = (f_tot / PI_H100) * 1e3
    assert abs(f_lin / 1e12 - 389.244564537344) <= 1e-9
    assert abs(f_attn / 1e12 - 35.184372088832) <= 1e-9
    assert abs(ttft_lin_ms - 393.5738771863944) <= 1e-6
    assert abs(ttft_tot_ms - 429.1495820284894) <= 1e-6

    i_dec = (2 * PSI_7B * B) / tot_bytes
    tpot_ms = (tot_bytes / BW_H100) * 1e3
    tps_agg = B / (tot_bytes / BW_H100)
    tps_user = 1.0 / (tot_bytes / BW_H100)
    assert abs(i_dec - 5.8755886153174455) <= 1e-9
    assert abs(tpot_ms - 4.827990657910448) <= 1e-9
    assert abs(tps_agg - 1657.0040347721795) <= 1e-6
    assert abs(tps_user - 207.12550434652243) <= 1e-6


def verify_codewalk_kv_cache() -> None:
    """Espelho exato do codewalk executável cap16-code-kv-cache-sampling em PyTorch."""
    def apply_rope(x: torch.Tensor, offset: int = 0, base: float = 10000.0) -> torch.Tensor:
        _, _, T, d_k = x.shape
        freqs = base ** (-torch.arange(0, d_k, 2, device=x.device).float() / d_k)
        ang = torch.outer(torch.arange(offset, offset + T, device=x.device).float(), freqs)
        c, s = ang.cos()[None, None], ang.sin()[None, None]
        xe, xo = x[..., 0::2], x[..., 1::2]
        return torch.stack((xe * c - xo * s, xe * s + xo * c), dim=-1).flatten(-2)

    class RMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps, self.gamma = eps, nn.Parameter(torch.ones(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.gamma

    class CachedGQA(nn.Module):
        def __init__(self, d: int, h: int, n_kv: int) -> None:
            super().__init__()
            self.h, self.n_kv, self.d_k = h, n_kv, d // h
            self.w_q, self.w_o = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
            self.w_k = nn.Linear(d, n_kv * self.d_k, bias=False)
            self.w_v = nn.Linear(d, n_kv * self.d_k, bias=False)

        def forward(self, x: torch.Tensor, kv=None):
            B, T, d = x.shape
            off = 0 if kv is None else kv[0].size(2)
            q = apply_rope(self.w_q(x).view(B, T, self.h, self.d_k).transpose(1, 2), off)
            k = apply_rope(self.w_k(x).view(B, T, self.n_kv, self.d_k).transpose(1, 2), off)
            v = self.w_v(x).view(B, T, self.n_kv, self.d_k).transpose(1, 2)
            if kv is not None:
                k, v = torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2)
            rep = self.h // self.n_kv
            out = F.scaled_dot_product_attention(
                q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=(T > 1)
            )
            return self.w_o(out.transpose(1, 2).contiguous().view(B, T, d)), (k, v)

    class CachedBlock(nn.Module):
        def __init__(self, d: int, h: int, n_kv: int, d_ff: int) -> None:
            super().__init__()
            self.n1, self.attn, self.n2 = RMSNorm(d), CachedGQA(d, h, n_kv), RMSNorm(d)
            self.wg, self.wu = nn.Linear(d, d_ff, bias=False), nn.Linear(d, d_ff, bias=False)
            self.wd = nn.Linear(d_ff, d, bias=False)

        def forward(self, x: torch.Tensor, kv=None):
            h, new_kv = self.attn(self.n1(x), kv)
            x = x + h
            x = x + self.wd(F.silu(self.wg(self.n2(x))) * self.wu(self.n2(x)))
            return x, new_kv

    class LumenNanoCached(nn.Module):
        def __init__(self, V: int = 512, L: int = 4, d: int = 128, h: int = 4, n_kv: int = 2, d_ff: int = 384):
            super().__init__()
            self.w_e = nn.Embedding(V, d)
            self.blocks = nn.ModuleList([CachedBlock(d, h, n_kv, d_ff) for _ in range(L)])
            self.nf = RMSNorm(d)
            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(m.weight, std=0.02)

        def forward(self, ids: torch.Tensor, cache=None):
            x, next_cache = self.w_e(ids), []
            for i, blk in enumerate(self.blocks):
                x, kv = blk(x, None if cache is None else cache[i])
                next_cache.append(kv)
            return F.linear(self.nf(x), self.w_e.weight), next_cache

    def filter_probs(logits: torch.Tensor, tau: float = 0.8, top_p: float = 0.9, min_p: float = 0.05) -> torch.Tensor:
        probs = F.softmax(logits / tau, dim=-1)
        sp, idx = probs.sort(dim=-1, descending=True)
        keep = ((sp.cumsum(dim=-1) - sp) < top_p) & (sp >= min_p * sp[..., :1])
        keep[..., 0] = True
        filt = torch.where(keep, sp, 0.0)
        return torch.zeros_like(probs).scatter(-1, idx, filt / filt.sum(dim=-1, keepdim=True))

    torch.manual_seed(16)
    model = LumenNanoCached().eval()
    prompt = torch.randint(0, 512, (1, 6))
    with torch.no_grad():
        logits, cache = model(prompt)
        seq, max_diff = prompt.clone(), 0.0
        for _ in range(5):
            nxt = torch.multinomial(filter_probs(logits[:, -1, :]), num_samples=1)
            seq = torch.cat([seq, nxt], dim=1)
            logits, cache = model(nxt, cache)
            full_logits, _ = model(seq)
            max_diff = max(max_diff, (logits[:, -1, :] - full_logits[:, -1, :]).abs().max().item())

    assert seq.size(1) == 11
    assert tuple(cache[0][0].shape) == (1, 2, 11, 32)
    assert max_diff < 1e-5

    # Valida também filter_probs isolado contra Exemplo 16.1
    z_we = torch.tensor([[2.4, 1.2, 0.4, 0.2, 0.0]])
    p_topp = filter_probs(z_we, tau=0.8, top_p=0.90, min_p=0.0)
    p_minp = filter_probs(z_we, tau=0.8, top_p=1.0, min_p=0.10)
    assert int((p_topp > 0).sum().item()) == 3
    assert int((p_minp > 0).sum().item()) == 2
    assert abs(float(p_topp.sum().item()) - 1.0) <= 1e-6
    assert abs(float(p_minp.sum().item()) - 1.0) <= 1e-6


def verify_ex_01() -> float:
    """Ex. 1 (warmup): memória do KV cache do Lumen-70B (GQA vs MHA) em B=16, T=4096."""
    kv_tok_gqa = kv_cache_bytes(80, 8, 128, 1, 1, 2)
    assert kv_tok_gqa == 320 * KIB
    kv_16_4k_gqa_gib = kv_cache_bytes(80, 8, 128, 4096, 16, 2) / GIB
    kv_16_4k_mha_gib = kv_cache_bytes(80, 64, 128, 4096, 16, 2) / GIB
    assert abs(kv_16_4k_gqa_gib - 20.0) <= 1e-12
    assert abs(kv_16_4k_mha_gib - 160.0) <= 1e-12

    # Traps
    assert abs(kv_16_4k_mha_gib - 160.0) <= 1e-12
    assert abs(kv_16_4k_gqa_gib / 2.0 - 10.0) <= 1e-12
    assert abs(kv_cache_bytes(80, 8, 128, 8192, 16, 2) / GIB - 40.0) <= 1e-12
    assert abs(kv_cache_bytes(80, 8, 128, 4096, 1, 2) / GIB - 1.25) <= 1e-12
    return kv_16_4k_gqa_gib


def verify_ex_02() -> float:
    """Ex. 2 (fading): z = [2, 1, 0, -1], dH/dtau em tau=1, entropia em tau=0.5 e top-p vs min-p."""
    z = np.array([2.0, 1.0, 0.0, -1.0], dtype=np.float64)
    p1 = softmax_tau(z, 1.0)
    h1 = shannon_entropy(p1)
    ez1 = float(np.sum(p1 * z))
    var1 = float(np.sum(p1 * (z - ez1) ** 2))
    dh_dtau_1 = var1 / (1.0 ** 3)

    # Checagem por diferenças finitas
    eps = 1e-6
    fd = (shannon_entropy(softmax_tau(z, 1.0 + eps)) - shannon_entropy(softmax_tau(z, 1.0 - eps))) / (2.0 * eps)
    assert abs(dh_dtau_1 - fd) <= 1e-8
    assert abs(h1 - 0.9475369639754255) <= 1e-12
    assert abs(ez1 - 1.4926527345857699) <= 1e-12
    assert abs(dh_dtau_1 - 0.616586274855508) <= 1e-12

    p05 = softmax_tau(z, 0.5)
    h05 = shannon_entropy(p05)
    assert abs(p05[0] - 0.8649548767993754) <= 1e-12
    assert abs(h05 - 0.45542862285338365) <= 1e-12
    assert h05 < h1

    # (c) top-p = 0.90 vs min-p = 0.20 em tau = 1.0
    cs = np.cumsum(p1)
    assert cs[1] < 0.90 and cs[2] >= 0.90  # 3 tokens
    assert int(np.sum(p1 >= 0.20 * p1[0])) == 2  # 2 tokens

    # Trap variância uniforme
    assert abs(float(np.var(z)) - 1.25) <= 1e-12
    return dh_dtau_1


def verify_ex_03() -> float:
    """Ex. 3 (application): Lumen-7B GQA em T=8192 (B=1, B=32, teto assintótico e prefill)."""
    T = 8192
    mkv_seq = kv_cache_bytes(32, 8, 128, T, 1, 2)  # 1 GiB
    w_7b = 2 * PSI_7B

    # B = 1
    bytes_1 = w_7b + mkv_seq
    i_1 = (2 * PSI_7B * 1) / bytes_1
    tpot_1_ms = (bytes_1 / BW_H100) * 1e3
    assert abs(i_1 - 0.9171018536848223) <= 1e-9
    assert abs(tpot_1_ms - 3.866430815522388) <= 1e-9

    # B = 32
    bytes_32 = w_7b + 32 * mkv_seq
    i_32 = (2 * PSI_7B * 32) / bytes_32
    tpot_32_ms = (bytes_32 / BW_H100) * 1e3
    tps_32 = 32.0 / (bytes_32 / BW_H100)
    assert abs(i_32 - 8.220883421005029) <= 1e-9
    assert abs(tpot_32_ms - 13.80254918686567) <= 1e-9
    assert abs(tps_32 - 2318.412314042017) <= 1e-6

    # Limites assintóticos B -> inf
    i_max = (2 * PSI_7B) / mkv_seq
    tps_max = BW_H100 / mkv_seq
    assert abs(i_max - 11.062995910644531) <= 1e-9
    assert abs(tps_max - 3119.930624961853) <= 1e-6

    # Prefill causal T_p = 8192
    f_pre_8k = 2 * PSI_7B * T + 2 * 32 * 4096 * (T ** 2)
    tps_pre_8k = T / (f_pre_8k / PI_H100)
    assert abs(tps_pre_8k - 70510.47344691865) <= 1e-6

    # Traps
    trap_weights_only = (w_7b / BW_H100) * 1e3                   # 3.545910868 ms
    trap_kv_only = ((32 * mkv_seq) / BW_H100) * 1e3              # 10.256638319 ms
    trap_gib_as_gb = ((bytes_32 / GIB) * GB_DEC / BW_H100) * 1e3  # 12.854625645 ms
    assert abs(trap_weights_only - 3.5459108680597016) <= 1e-9
    assert abs(trap_kv_only - 10.256638318805969) <= 1e-9
    assert abs(trap_gib_as_gb - 12.854625644968518) <= 1e-9

    return tpot_32_ms


def verify_ex_04() -> None:
    """Ex. 4 (proof / claim_eval): queda de entropia sob truncamento de cauda e falha de invariância de top-p sob tau."""
    # (a) H(p_tilde) <= H(p) + ln(Q) para todo prefixo ordenado S com massa Q
    rng = np.random.default_rng(16)
    for _ in range(5000):
        k = int(rng.integers(3, 16))
        p = softmax_tau(rng.normal(0.0, rng.uniform(0.2, 2.5), size=k), 1.0)
        p = np.sort(p)[::-1]
        h_p = shannon_entropy(p)
        for m in range(1, k):
            q_mass = float(p[:m].sum())
            p_tilde = p[:m] / q_mass
            h_tilde = shannon_entropy(p_tilde)
            assert h_tilde <= h_p + math.log(q_mass) + 1e-12
            assert h_tilde <= h_p + 1e-12

    # (b) Contraexemplo estrito: z = [1.0, 0.2, 0.0], p = 0.70, tau = 1.0 vs 0.5
    z = np.array([1.0, 0.2, 0.0], dtype=np.float64)
    p_1 = softmax_tau(z, 1.0)
    p_05 = softmax_tau(z, 0.5)
    assert p_1[0] < 0.70 and (p_1[0] + p_1[1]) >= 0.70  # |V^(0.70)| = 2 em tau = 1.0
    assert p_05[0] >= 0.70                            # |V^(0.70)| = 1 em tau = 0.5
    assert abs(p_1[0] - 0.5502946151303707) <= 1e-9
    assert abs(p_05[0] - 0.7478135047934406) <= 1e-9


def verify_ex_05() -> float:
    """Ex. 5 (interleaved): Lumen-70B em 4x H100 (320 GiB, 13,40 TB/s), T_final = 4096, B = 32."""
    w_gqa = 2 * PSI_70B
    w_mha = 2 * PSI_70B_MHA
    free_gqa_gib = 320.0 - (w_gqa / GIB)
    free_mha_gib = 320.0 - (w_mha / GIB)
    kv_gqa_4k = kv_cache_bytes(80, 8, 128, 4096, 1, 2)   # 1.25 GiB
    kv_mha_4k = kv_cache_bytes(80, 64, 128, 4096, 1, 2)  # 10.0 GiB

    assert abs(w_gqa / GIB - 128.50245666503906) <= 1e-9
    assert abs(free_gqa_gib - 191.49754333496094) <= 1e-9
    assert abs(kv_gqa_4k / GIB - 1.25) <= 1e-12
    assert abs(kv_mha_4k / GIB - 10.0) <= 1e-12
    assert math.floor(free_gqa_gib / 1.25) == 153
    assert math.floor(free_mha_gib / 10.0) == 17

    B = 32
    bw_4 = 4.0 * BW_H100  # 13.40 TB/s
    bytes_tot = w_gqa + B * kv_gqa_4k
    i_dec = (2 * PSI_70B * B) / bytes_tot
    tpot_ms = (bytes_tot / bw_4) * 1e3
    tps_agg = B / (bytes_tot / bw_4)

    assert abs(bytes_tot / GIB - 168.50245666503906) <= 1e-9
    assert abs(i_dec - 24.40367158240029) <= 1e-9
    assert abs(tpot_ms - 13.502099639402985) <= 1e-9
    assert abs(tps_agg - 2370.0017667337347) <= 1e-6

    # Traps
    trap_1gpu = (bytes_tot / BW_H100) * 1e3                        # 54.008398558 ms
    trap_weights_only = (w_gqa / bw_4) * 1e3                       # 10.296900165 ms
    trap_mha_kv = ((w_gqa + B * kv_mha_4k) / bw_4) * 1e3           # 35.938495962 ms
    trap_gib_as_gb = ((bytes_tot / GIB) * GB_DEC / bw_4) * 1e3     # 12.574810199 ms
    assert abs(trap_1gpu - 54.00839855761194) <= 1e-9
    assert abs(trap_weights_only - 10.296900164776119) <= 1e-9
    assert abs(trap_mha_kv - 35.93849596179104) <= 1e-9
    assert abs(trap_gib_as_gb - 12.574810198883512) <= 1e-9

    return tpot_ms


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap16.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (tol <= 1e-9)."""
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
    chk1 = verify_section_1_sampling_and_checkpoint()
    verify_section_2_kv_cache_and_table()
    chk2 = verify_section_3_chart_and_checkpoint()
    verify_worked_example()
    verify_codewalk_kv_cache()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    computed = {
        "cap16-chk-truncamento-suporte": chk1,
        "cap16-chk-teto-vram-lote": chk2,
        "cap16-ex-01": ex01,
        "cap16-ex-02": ex02,
        "cap16-ex-03": ex03,
        "cap16-ex-05": ex05,
    }
    validate_env_numeric_checks(computed)
    print("cap16_verify.py: todas as verificacoes passaram com sucesso.")
    for k, v in computed.items():
        print(f"  {k}: {v:.12f}")


if __name__ == "__main__":
    main()
