from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any

import torch


# ============================================================================
# 1. Constantes congeladas do Prisma-8B (cap00, cap06, cap10)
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
VOCAB_8B = 128256
BYTES_BF16 = 2

GIB = 1024 ** 3
MIB = 1024 ** 2
KV_BYTES_PER_TOKEN = 2 * L_LLM * N_KV * D_K * BYTES_BF16  # 131_072 B = 128 KiB

# Contagem exata de pesos (identica a cap10_verify.py)
N_VIT_PATCH = PATCH_P * PATCH_P * CHANS_C * D_V
N_VIT_BLOCKS = L_V * (4 * D_V * D_V + 2 * D_V * D_FF_V)
N_VIT_MAT = N_VIT_PATCH + N_VIT_BLOCKS                    # 411_747_840
N_PROJ_MAT = 4 * D_V * D_LLM + D_LLM * D_LLM              # 35_651_584
N_LLM_MAT = L_LLM * (
    2 * D_LLM * D_LLM + 2 * D_LLM * D_KV + 3 * D_LLM * D_FF_LLM
)                                                         # 6_979_321_856
N_LLM_NONMAT = 2 * VOCAB_8B * D_LLM + (2 * L_LLM + 1) * D_LLM  # 1_050_939_392
N_LLM_TOTAL = N_LLM_MAT + N_LLM_NONMAT                    # 8_030_261_248
N_TOTAL_8B = N_VIT_MAT + N_PROJ_MAT + N_LLM_TOTAL         # 8_477_660_672


def bytes_per_weight_affine(bits: int, group_size: int) -> float:
    """Bytes efetivos por peso na quantizacao afim por grupo (escala + zero em FP16 = 32 bits)."""
    return (bits + 32.0 / group_size) / 8.0


def encode_doc_flops(n_tiles: int, nv_tile: int = 576) -> tuple[float, float, float]:
    """FLOPs de forward do ViT e do PatchMerger 2x2 para n_tiles recortes AnyRes."""
    nvp_tile = nv_tile // 4
    c_vit_tile = 2.0 * N_VIT_MAT * nv_tile + 4.0 * L_V * (nv_tile ** 2) * D_V
    c_vit = n_tiles * c_vit_tile
    c_proj = 2.0 * N_PROJ_MAT * (n_tiles * nvp_tile)
    return c_vit, c_proj, c_vit + c_proj


def llm_prefill_flops_causal(t_new: int, t_cached: int = 0) -> tuple[float, float, float]:
    """FLOPs de prefill causal no LLM Prisma-8B para t_new tokens com t_cached em prefix cache."""
    c_lin = 2.0 * N_LLM_MAT * t_new
    c_attn = 4.0 * L_LLM * D_LLM * (t_new * t_cached + 0.5 * (t_new ** 2))
    return c_lin, c_attn, c_lin + c_attn


# ============================================================================
# 2. Espelho executavel do codewalk (cap17-code-cache-quant)
# ============================================================================

class VisualPrefixCache:
    def __init__(self, block_size: int = 16) -> None:
        self.block_size = block_size
        self.table: dict[str, int] = {}
        self.hits = self.misses = self.wasted_slots = 0

    def _hash_image(self, img: torch.Tensor) -> str:
        return hashlib.sha256(img.contiguous().numpy().tobytes()).hexdigest()

    def query(
        self,
        img: torch.Tensor,
        n_vis: int,
        text_ids: list[int],
        image_first: bool = True,
    ) -> tuple[int, int]:
        img_sig = self._hash_image(img)
        vis_toks = [f"{img_sig}:{i}" for i in range(n_vis)]
        txt_toks = [f"t:{t}" for t in text_ids]
        seq = vis_toks + txt_toks if image_first else txt_toks + vis_toks
        n_full = len(seq) // self.block_size
        n_blk = math.ceil(len(seq) / self.block_size)
        self.wasted_slots += n_blk * self.block_size - len(seq)
        prev_h, hit_toks = "ROOT", 0
        for b in range(n_full):
            chunk = "|".join(seq[b * self.block_size : (b + 1) * self.block_size])
            h = hashlib.sha256(f"{prev_h}|{chunk}".encode()).hexdigest()
            if h in self.table:
                hit_toks += self.block_size
            else:
                self.table[h] = len(self.table)
            prev_h = h
        miss_toks = len(seq) - hit_toks
        self.hits += hit_toks
        self.misses += miss_toks
        return hit_toks, miss_toks


def quantize_dequantize_group(
    w: torch.Tensor, bits: int = 4, group_size: int = 128
) -> torch.Tensor:
    shape = w.shape
    wg = w.reshape(-1, group_size)
    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    qmax = (1 << bits) - 1
    scale = (w_max - w_min).clamp(min=1e-8) / qmax
    q = torch.round((wg - w_min) / scale).clamp(0, qmax)
    return (q * scale + w_min).reshape(shape)


def rel_mse(ref: torch.Tensor, approx: torch.Tensor) -> float:
    return float(((ref - approx) ** 2).mean() / (ref ** 2).mean())


# ============================================================================
# 3. Verificacoes de teoria, Tabela 17.1, Proposicao 17.1, checkpoints e codewalk
# ============================================================================

def verify_theory_table_and_checkpoints() -> None:
    """Valida Secoes 1-3, Equacoes (17.1)-(17.3), Proposicao 17.1, Tabela 17.1 e checkpoints."""
    assert N_VIT_MAT == 411_747_840
    assert N_PROJ_MAT == 35_651_584
    assert N_LLM_MAT == 6_979_321_856
    assert N_LLM_NONMAT == 1_050_939_392
    assert N_LLM_TOTAL == 8_030_261_248
    assert N_TOTAL_8B == 8_477_660_672
    assert KV_BYTES_PER_TOKEN == 131_072

    # Secao 1: Eq. (17.1) volume Encode -> Prefill para N_v' = 1008, d = 4096, BF16
    v_enc_pref = 1008 * D_LLM * BYTES_BF16
    assert v_enc_pref == 8_257_536
    assert math.isclose(v_enc_pref / MIB, 7.875, abs_tol=1e-12)
    t_rdma_ms = (v_enc_pref / 50e9) * 1000.0
    assert t_rdma_ms < 0.17
    assert math.ceil(1050 / 256) == 5

    # Secao 2: Eq. (17.2) extremos de paginacao com B_blk = 16
    assert 1008 % 16 == 0 and 1008 // 16 == 63
    n_blk_1009 = math.ceil(1009 / 16)
    assert n_blk_1009 == 64
    f_int_1009 = (n_blk_1009 * 16 - 1009) / (n_blk_1009 * 16)
    assert math.isclose(f_int_1009 * 100.0, 1.46484375, abs_tol=1e-6)

    # Proposicao 17.1: teste numerico explicito de invariancia causal / hibrida visual vs quebra bidirecional
    torch.manual_seed(171)
    n_sys, n_vis, n_q, d_toy = 2, 4, 3, 8
    t_tot = n_sys + n_vis + n_q
    h_sys = torch.randn(n_sys, d_toy)
    h_vis = torch.randn(n_vis, d_toy)
    h_q1 = torch.randn(n_q, d_toy)
    h_q2 = torch.randn(n_q, d_toy)
    x1 = torch.cat([h_sys, h_vis, h_q1], dim=0)
    x2 = torch.cat([h_sys, h_vis, h_q2], dim=0)
    wq = torch.randn(d_toy, d_toy) / math.sqrt(d_toy)
    wk = torch.randn(d_toy, d_toy) / math.sqrt(d_toy)
    wv = torch.randn(d_toy, d_toy) / math.sqrt(d_toy)

    def attn_step(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = x @ wq, x @ wk, x @ wv
        scores = (q @ k.T) / math.sqrt(d_toy) + mask
        p = torch.softmax(scores, dim=-1)
        return p @ v, k, v

    m_causal = torch.triu(torch.full((t_tot, t_tot), float("-inf")), diagonal=1)
    m_hib_vis = m_causal.clone()
    m_hib_vis[n_sys : n_sys + n_vis, n_sys : n_sys + n_vis] = 0.0
    m_prefix_lm = m_causal.clone()
    m_prefix_lm[:, :] = 0.0  # bidirecional conjunto sobre [sys, imagem, pergunta]

    # Causal e hibrida visual preservam K_v, V_v e H_v exatamente
    for m in (m_causal, m_hib_vis):
        o1, _, _ = attn_step(x1, m)
        o2, _, _ = attn_step(x2, m)
        assert torch.allclose(o1[n_sys : n_sys + n_vis], o2[n_sys : n_sys + n_vis], atol=1e-7)
        # Camada 2: K_v e V_v identicos
        _, k1_l2, v1_l2 = attn_step(o1, m)
        _, k2_l2, v2_l2 = attn_step(o2, m)
        assert torch.allclose(k1_l2[n_sys : n_sys + n_vis], k2_l2[n_sys : n_sys + n_vis], atol=1e-7)
        assert torch.allclose(v1_l2[n_sys : n_sys + n_vis], v2_l2[n_sys : n_sys + n_vis], atol=1e-7)

    # Prefix-LM conjunto [imagem + pergunta] quebra H_v e K_v/V_v na camada 2
    o1_p, _, _ = attn_step(x1, m_prefix_lm)
    o2_p, _, _ = attn_step(x2, m_prefix_lm)
    diff_p = float((o1_p[n_sys : n_sys + n_vis] - o2_p[n_sys : n_sys + n_vis]).abs().max().item())
    assert diff_p > 1e-3

    # Checkpoint 1: template invertido [pergunta, imagem] -> 0% hit visual
    cache_inv = VisualPrefixCache(block_size=16)
    img_dummy = torch.randn(3, 16, 16)
    for turn in range(6):
        hits, _ = cache_inv.query(
            img_dummy, n_vis=1008, text_ids=[100 * turn + j for j in range(42)], image_first=False
        )
        assert hits == 0

    # Secao 3: participacoes exatas e Tabela 17.1
    assert math.isclose(100.0 * N_VIT_MAT / N_TOTAL_8B, 4.8568568, abs_tol=1e-4)
    assert math.isclose(100.0 * N_PROJ_MAT / N_TOTAL_8B, 0.4205356, abs_tol=1e-4)
    assert math.isclose(100.0 * N_LLM_TOTAL / N_TOTAL_8B, 94.7226076, abs_tol=1e-4)

    b_int4_128 = bytes_per_weight_affine(4, 128)
    assert math.isclose(b_int4_128, 0.53125, abs_tol=1e-12)

    m_vit_bf16 = N_VIT_MAT * 2.0 / GIB
    m_proj_bf16 = N_PROJ_MAT * 2.0 / GIB
    m_llm_bf16 = N_LLM_TOTAL * 2.0 / GIB
    m_bf16 = N_TOTAL_8B * 2.0 / GIB
    m_w8 = N_TOTAL_8B * 1.0 / GIB
    m_llm_int4 = N_LLM_TOTAL * b_int4_128 / GIB
    m_asym = m_vit_bf16 + m_proj_bf16 + m_llm_int4
    m_all4 = N_TOTAL_8B * b_int4_128 / GIB

    assert math.isclose(m_vit_bf16, 0.76694, abs_tol=1e-4)
    assert math.isclose(m_proj_bf16, 0.06641, abs_tol=1e-4)
    assert math.isclose(m_llm_bf16, 14.9575, abs_tol=1e-3)
    assert math.isclose(m_bf16, 15.7909, abs_tol=1e-3)
    assert math.isclose(m_w8, 7.8954, abs_tol=1e-3)
    assert math.isclose(m_llm_int4, 3.9731, abs_tol=1e-3)
    assert math.isclose(m_asym, 4.8064, abs_tol=1e-3)
    assert math.isclose(m_all4, 4.1945, abs_tol=1e-3)
    assert math.isclose(100.0 * (1.0 - m_asym / m_bf16), 69.56, abs_tol=0.02)
    assert math.isclose(100.0 * (1.0 - m_all4 / m_bf16), 73.44, abs_tol=0.02)

    # Custo extra de proteger ViT + PatchMerger em BF16 e Prisma-72B
    extra_gib = m_asym - m_all4
    assert math.isclose(extra_gib, 0.61196, abs_tol=1e-4)
    assert math.isclose(extra_gib * 1024.0, 626.64, abs_tol=0.1)
    assert math.isclose(100.0 * (m_bf16 - m_asym) / (m_bf16 - m_all4), 94.7226, abs_tol=0.01)
    frac_72b = 72.0e9 / (72.0e9 + N_VIT_MAT + N_PROJ_MAT)
    assert math.isclose(frac_72b * 100.0, 99.38, abs_tol=0.02)


def verify_worked_example() -> None:
    """Valida Exemplo 17.1 (cap17-we-serving-quant): 6 turnos em Prisma-8B + quantizacao assimetrica."""
    n_tiles, nv_tile, nvp, t_q, b_blk, m_turns = 7, 576, 1008, 42, 16, 6
    t_turn = nvp + t_q
    assert n_tiles * (nv_tile // 4) == nvp
    assert t_turn == 1050
    assert nvp // b_blk == 63 and nvp % b_blk == 0

    # Passo 1: paginacao, fragmentacao e hit rate
    n_blk = math.ceil(t_turn / b_blk)
    assert n_blk == 66
    wasted = n_blk * b_blk - t_turn
    assert wasted == 6
    f_int = 100.0 * wasted / (n_blk * b_blk)
    assert math.isclose(f_int, 0.56818, abs_tol=1e-4)
    hit_rate = 100.0 * ((m_turns - 1) * nvp) / (m_turns * t_turn)
    assert math.isclose(hit_rate, 80.0, abs_tol=1e-12)

    # Passo 2: FLOPs e TTFT a 500 TFLOP/s
    c_vit, c_proj, c_enc = encode_doc_flops(n_tiles, nv_tile)
    c_llm_lin_cold, c_llm_attn_cold, c_llm_cold = llm_prefill_flops_causal(t_turn, 0)
    c_cold = c_enc + c_llm_cold

    c_llm_lin_warm, c_llm_attn_warm, c_warm = llm_prefill_flops_causal(t_q, nvp)

    assert math.isclose(c_vit / 1e12, 3.6093, abs_tol=1e-3)
    assert math.isclose(c_proj / 1e12, 0.0719, abs_tol=1e-3)
    assert math.isclose(c_enc / 1e12, 3.6812, abs_tol=1e-3)
    assert math.isclose(c_llm_lin_cold / 1e12, 14.6566, abs_tol=1e-3)
    assert math.isclose(c_llm_attn_cold / 1e12, 0.2890, abs_tol=1e-3)
    assert math.isclose(c_llm_cold / 1e12, 14.9456, abs_tol=1e-3)
    assert math.isclose(c_cold / 1e12, 18.6267, abs_tol=1e-3)
    assert math.isclose(c_llm_lin_warm / 1e12, 0.5863, abs_tol=1e-3)
    assert math.isclose(c_llm_attn_warm / 1e12, 0.0227, abs_tol=1e-3)
    assert math.isclose(c_warm / 1e12, 0.6089, abs_tol=1e-3)

    c6_no = m_turns * c_cold
    c6_yes = c_cold + (m_turns - 1) * c_warm
    save_pct = 100.0 * (1.0 - c6_yes / c6_no)
    assert math.isclose(c6_no / 1e12, 111.7605, abs_tol=1e-2)
    assert math.isclose(c6_yes / 1e12, 21.6714, abs_tol=1e-2)
    assert math.isclose(save_pct, 80.61, abs_tol=0.01)

    # Verifica tambem os pontos exatos do grafico cap17-chart-prefix-cache-flops (Turnos 1..6)
    chart_no_cache = [18.63, 37.25, 55.88, 74.51, 93.13, 111.76]
    chart_cache = [18.63, 19.24, 19.84, 20.45, 21.06, 21.67]
    for k in range(1, 7):
        val_no = (k * c_cold) / 1e12
        val_yes = (c_cold + (k - 1) * c_warm) / 1e12
        assert math.isclose(val_no, chart_no_cache[k - 1], abs_tol=0.01)
        assert math.isclose(val_yes, chart_cache[k - 1], abs_tol=0.01)

    ttft_cold_ms = (c_cold / 1e12) / 500.0 * 1000.0
    ttft_warm_ms = (c_warm / 1e12) / 500.0 * 1000.0
    assert math.isclose(ttft_cold_ms, 37.25, abs_tol=0.02)
    assert math.isclose(ttft_warm_ms, 1.22, abs_tol=0.02)
    assert math.isclose(ttft_cold_ms / ttft_warm_ms, 30.59, abs_tol=0.05)

    # Passo 3 e 4: VRAM assimetrica e banda de decode
    b4 = bytes_per_weight_affine(4, 128)
    m_bf16 = N_TOTAL_8B * 2.0 / GIB
    m_asym = ((N_VIT_MAT + N_PROJ_MAT) * 2.0 + N_LLM_TOTAL * b4) / GIB
    m_all4 = N_TOTAL_8B * b4 / GIB
    assert math.isclose(m_asym - m_all4, 0.6120, abs_tol=1e-3)
    assert math.isclose(100.0 * (m_bf16 - m_asym) / (m_bf16 - m_all4), 94.72, abs_tol=0.01)
    assert math.isclose((N_LLM_TOTAL * 2.0) / (N_LLM_TOTAL * b4), 3.7647, abs_tol=0.01)


def verify_codewalk_cache_and_quant() -> None:
    """Executa e audita o bloco codewalk cap17-code-cache-quant."""
    torch.manual_seed(17)
    cache = VisualPrefixCache(block_size=16)
    doc_img = torch.randn(3, 32, 32)
    for turn in range(6):
        q_ids = [1000 * turn + j for j in range(42)]
        h, m = cache.query(doc_img, n_vis=1008, text_ids=q_ids)
        if turn == 0:
            assert h == 0 and m == 1050
        else:
            assert h == 1008 and m == 42
    hit_rate = cache.hits / (cache.hits + cache.misses)
    frag = cache.wasted_slots / (6 * math.ceil(1050 / 16) * 16)
    assert math.isclose(hit_rate, 0.80, abs_tol=1e-9)
    assert math.isclose(frag, 6.0 / 1056.0, abs_tol=1e-9)

    x_llm, w_llm = torch.randn(32, 128), torch.randn(64, 128)
    x_proj, w_proj = x_llm.clone(), w_llm.clone()
    x_proj[:, 0] *= 25.0
    w_proj[:, 0] /= 25.0
    err_llm = rel_mse(x_llm @ w_llm.T, x_llm @ quantize_dequantize_group(w_llm).T)
    err_proj = rel_mse(x_proj @ w_proj.T, x_proj @ quantize_dequantize_group(w_proj).T)
    err_bf16 = rel_mse(x_proj @ w_proj.T, x_proj @ w_proj.to(torch.bfloat16).float().T)
    assert math.isclose(err_llm, 0.0107, abs_tol=0.001)
    assert math.isclose(err_proj, 0.0642, abs_tol=0.001)
    assert err_proj > 5.0 * err_llm
    assert err_bf16 < 1e-5


# ============================================================================
# 4. Verificacao dos 5 exercicios Paper-First
# ============================================================================

def verify_ex_01() -> float:
    """cap17-ex-01: N_v'=780, T_q=36, B_blk=16, M=5 turnos."""
    nvp, t_q, b_blk, m_turns = 780, 36, 16, 5
    n_full = nvp // b_blk
    rem = nvp % b_blk
    assert n_full == 48 and rem == 12
    hit_warm = n_full * b_blk
    t_turn = nvp + t_q
    assert hit_warm == 768 and t_turn == 816 and t_turn % b_blk == 0

    hit_rate = 100.0 * (m_turns - 1) * hit_warm / (m_turns * t_turn)
    assert math.isclose(hit_rate, 75.2941176, abs_tol=1e-5)

    # Conferencia via VisualPrefixCache real
    torch.manual_seed(101)
    cache = VisualPrefixCache(block_size=16)
    img = torch.randn(3, 16, 16)
    for turn in range(m_turns):
        h, _ = cache.query(img, n_vis=nvp, text_ids=[1000 * turn + j for j in range(t_q)])
        assert h == (0 if turn == 0 else 768)
    assert math.isclose(100.0 * cache.hits / (cache.hits + cache.misses), hit_rate, abs_tol=1e-9)

    # Traps exatos
    trap_all_vis = 100.0 * (m_turns - 1) * nvp / (m_turns * t_turn)       # 76.47
    trap_turn1 = 100.0 * m_turns * hit_warm / (m_turns * t_turn)          # 94.12
    trap_miss = 100.0 - hit_rate                                          # 24.71
    trap_vis_only = 100.0 * (m_turns - 1) * hit_warm / (m_turns * nvp)    # 78.77
    assert math.isclose(trap_all_vis, 76.4706, abs_tol=1e-3)
    assert math.isclose(trap_turn1, 94.1176, abs_tol=1e-3)
    assert math.isclose(trap_miss, 24.7059, abs_tol=1e-3)
    assert math.isclose(trap_vis_only, 78.7692, abs_tol=1e-3)
    return hit_rate


def verify_ex_02() -> float:
    """cap17-ex-02: Prisma-8B W4A16 g=64 apenas em N_LLM_MAT; restante em BF16."""
    b64 = bytes_per_weight_affine(4, 64)
    assert math.isclose(b64, 0.5625, abs_tol=1e-12)

    bytes_int4 = N_LLM_MAT * b64
    n_protected = N_VIT_MAT + N_PROJ_MAT + N_LLM_NONMAT
    bytes_bf16 = n_protected * 2.0
    m_gib = (bytes_int4 + bytes_bf16) / GIB
    assert math.isclose(bytes_int4 / GIB, 3.65625, abs_tol=1e-5)
    assert math.isclose(bytes_bf16 / GIB, 2.79087, abs_tol=1e-5)
    assert math.isclose(m_gib, 6.44712, abs_tol=1e-4)

    # Traps exatos
    trap_all_llm = (N_LLM_TOTAL * b64 + (N_VIT_MAT + N_PROJ_MAT) * 2.0) / GIB
    trap_no_meta = (N_LLM_MAT * 0.5 + bytes_bf16) / GIB
    trap_gb = (bytes_int4 + bytes_bf16) / 1e9
    trap_quant_vis = ((N_LLM_MAT + N_VIT_MAT + N_PROJ_MAT) * b64 + N_LLM_NONMAT * 2.0) / GIB
    assert math.isclose(trap_all_llm, 5.0402, abs_tol=1e-3)
    assert math.isclose(trap_no_meta, 6.0409, abs_tol=1e-3)
    assert math.isclose(trap_gb, 6.9225, abs_tol=1e-3)
    assert math.isclose(trap_quant_vis, 5.8482, abs_tol=1e-3)
    return m_gib


def verify_ex_03() -> None:
    """cap17-ex-03 (claim_eval): hibrida visual preserva cache entre perguntas; Prefix-LM conjunto quebra."""
    # Verificacao de dependencia em profundidade L=2 com 2 perguntas distintas
    torch.manual_seed(303)
    n_sys, n_vis, n_q, d = 1, 5, 4, 8
    t_tot = n_sys + n_vis + n_q
    base_sys = torch.randn(n_sys, d)
    base_vis = torch.randn(n_vis, d)
    x1 = torch.cat([base_sys, base_vis, torch.randn(n_q, d)], dim=0)
    x2 = torch.cat([base_sys, base_vis, torch.randn(n_q, d)], dim=0)

    m_causal = torch.triu(torch.full((t_tot, t_tot), float("-inf")), diagonal=1)
    m_hib = m_causal.clone()
    m_hib[n_sys : n_sys + n_vis, n_sys : n_sys + n_vis] = 0.0
    m_joint = torch.zeros(t_tot, t_tot)

    w = torch.randn(d, d) / math.sqrt(d)
    for mask, expect_equal in ((m_hib, True), (m_joint, False)):
        s1 = (x1 @ w) @ (x1 @ w).T / math.sqrt(d) + mask
        s2 = (x2 @ w) @ (x2 @ w).T / math.sqrt(d) + mask
        y1 = torch.softmax(s1, dim=-1) @ x1
        y2 = torch.softmax(s2, dim=-1) @ x2
        diff = float((y1[n_sys : n_sys + n_vis] - y2[n_sys : n_sys + n_vis]).abs().max().item())
        if expect_equal:
            assert diff < 1e-6
        else:
            assert diff > 1e-3


def verify_ex_04() -> None:
    """cap17-ex-04 (critique): auditoria do no de 4 GPUs com N_v'=2016 (14 recortes AnyRes)."""
    n_tiles, nv_tile, nvp = 14, 576, 2016
    assert n_tiles * (nv_tile // 4) == nvp
    assert nvp % 16 == 0 and nvp // 16 == 126
    _, _, c_enc = encode_doc_flops(n_tiles, nv_tile)
    _, _, c_llm = llm_prefill_flops_causal(nvp, 0)
    c_tot = c_enc + c_llm
    assert math.isclose(c_enc / 1e12, 7.3624, abs_tol=1e-2)
    assert math.isclose(c_llm / 1e12, 29.2059, abs_tol=1e-2)
    assert math.isclose(c_tot / 1e12, 36.5683, abs_tol=2e-2)
    t_ms = (c_tot / 1e12) / 500.0 * 1000.0
    assert math.isclose(t_ms, 73.14, abs_tol=0.1)


def verify_ex_05() -> None:
    """cap17-ex-05 (synthesis): 16 sessoes, 4 relatorios compartilhados, H100 3.35 TB/s e g=4096."""
    n_sess, n_docs, nvp, t_txt = 16, 4, 1008, 240
    # (a) KV cache sem CoW vs com CoW
    toks_no_cow = n_sess * (nvp + t_txt)
    toks_cow = n_docs * nvp + n_sess * t_txt
    assert toks_no_cow == 19_968
    assert toks_cow == 7_872
    kv_no_cow_gib = toks_no_cow * KV_BYTES_PER_TOKEN / GIB
    kv_cow_gib = toks_cow * KV_BYTES_PER_TOKEN / GIB
    kv_save_pct = 100.0 * (1.0 - kv_cow_gib / kv_no_cow_gib)
    assert math.isclose(kv_no_cow_gib, 2.4375, abs_tol=1e-9)
    assert math.isclose(kv_cow_gib, 0.9609375, abs_tol=1e-9)
    assert math.isclose(kv_save_pct, 60.5769, abs_tol=1e-3)

    # (b) TPOT em H100 (3.35 TB/s = 3.35e12 B/s)
    bw = 3.35e12
    b128 = bytes_per_weight_affine(4, 128)
    bytes_base = N_LLM_TOTAL * 2.0 + toks_no_cow * KV_BYTES_PER_TOKEN
    bytes_opt = N_LLM_TOTAL * b128 + toks_cow * KV_BYTES_PER_TOKEN
    tpot_base_ms = bytes_base / bw * 1000.0
    tpot_opt_ms = bytes_opt / bw * 1000.0
    assert math.isclose(tpot_base_ms, 5.58, abs_tol=0.02)
    assert math.isclose(tpot_opt_ms, 1.58, abs_tol=0.02)
    assert math.isclose(tpot_base_ms / tpot_opt_ms, 3.53, abs_tol=0.02)

    # (c) Economia marginal de g=128 -> g=4096
    b4096 = bytes_per_weight_affine(4, 4096)
    diff_gib = N_LLM_TOTAL * (b128 - b4096) / GIB
    diff_mib = diff_gib * 1024.0
    assert math.isclose(diff_gib, 0.2264, abs_tol=1e-3)
    assert math.isclose(diff_mib, 231.84, abs_tol=0.2)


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

    checked = 0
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
        checked += 1

    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_theory_table_and_checkpoints()
    verify_worked_example()
    verify_codewalk_cache_and_quant()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    local_checks = [
        {
            "blockId": "cap17-ex-01",
            "expected": 75.29,
            "tol_abs": 0.05,
            "traps": [
                {"value": 76.47, "tol_abs": 0.05},
                {"value": 94.12, "tol_abs": 0.05},
                {"value": 24.71, "tol_abs": 0.05},
                {"value": 78.77, "tol_abs": 0.05},
            ],
        },
        {
            "blockId": "cap17-ex-02",
            "expected": 6.45,
            "tol_abs": 0.03,
            "traps": [
                {"value": 5.04, "tol_abs": 0.03},
                {"value": 6.04, "tol_abs": 0.03},
                {"value": 6.92, "tol_abs": 0.03},
                {"value": 5.85, "tol_abs": 0.03},
            ],
        },
    ]
    computed = {
        "cap17-ex-01": ex01_val,
        "cap17-ex-02": ex02_val,
    }
    if not os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON"):
        os.environ["ESTANTE_NUMERIC_CHECKS_JSON"] = json.dumps(local_checks)
    validate_env_numeric_checks(computed)
    print("cap17_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
