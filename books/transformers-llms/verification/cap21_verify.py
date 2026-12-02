#!/usr/bin/env python3
"""Verificação computacional completa do Capítulo 21 (SFT, LoRA e QLoRA).

Valida 100% dos cálculos numéricos de:
- Exemplo trabalhado 1 (mascaramento de perda SFT)
- Tabela de parâmetros e memória AdamW no modelo-7B (alinhada ao widget lora-rank-lab)
- Exemplo trabalhado 2 (orçamento de memória SFT completo vs. LoRA vs. QLoRA em 7B e 65B)
- Quantis exatos NormalFloat 4-bit (NF4) e dupla quantização
- Bloco codewalk executável LoRALinear em PyTorch (passo 0, passo 1, merge_weights, NF4)
- Exercícios 21.1 a 21.5
"""

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Utilitários de arquitetura modelo-7B (32 blocos lineares, igual a lora-rank-lab.tsx)
# ---------------------------------------------------------------------------

L_LAYERS = 32
D_MODEL = 4096
D_KV = 1024  # GQA 4:1 (H=32, H_kv=8, d_k=128)
D_FF = 14336  # 3.5 * d_model (SwiGLU)
GIB = 1024 ** 3
MIB = 1024 ** 2


def lora_model7b_stats(rank: int, target_scope: str) -> Dict[str, float]:
    """Calcula parâmetros e memória estática nos 32 blocos lineares do modelo-7B."""
    attn_full = 2 * D_MODEL * D_MODEL + 2 * D_MODEL * D_KV
    ffn_full = 3 * D_MODEL * D_FF
    full_per_layer = attn_full + ffn_full
    full_total = L_LAYERS * full_per_layer

    lora_q = rank * (D_MODEL + D_MODEL)
    lora_k = rank * (D_MODEL + D_KV)
    lora_v = rank * (D_MODEL + D_KV)
    lora_o = rank * (D_MODEL + D_MODEL)
    lora_swiglu = 3 * rank * (D_MODEL + D_FF)

    if target_scope == "qv":
        lora_per_layer = lora_q + lora_v
    elif target_scope == "qkv_o":
        lora_per_layer = lora_q + lora_k + lora_v + lora_o
    elif target_scope == "all_linear":
        lora_per_layer = lora_q + lora_k + lora_v + lora_o + lora_swiglu
    else:
        raise ValueError(f"Escopo desconhecido: {target_scope}")

    lora_total = L_LAYERS * lora_per_layer
    trainable_pct = 100.0 * lora_total / full_total
    reduction_factor = full_total / lora_total

    # Memória estática (Cap. 16):
    # Base congelada BF16 = 2 B/param
    # Por parâmetro treinável: 2 B peso BF16 + 2 B grad BF16 + 12 B AdamW FP32 = 16 B/param
    # (somente otimizador + grad = 14 B/param treinável)
    base_bf16_bytes = 2 * full_total
    full_adamw_bytes = 14 * full_total
    lora_adamw_bytes = 14 * lora_total
    full_static_bytes = 16 * full_total
    lora_static_bytes = base_bf16_bytes + 16 * lora_total

    return {
        "full_per_layer": full_per_layer,
        "full_total": full_total,
        "lora_per_layer": lora_per_layer,
        "lora_total": lora_total,
        "trainable_pct": trainable_pct,
        "reduction_factor": reduction_factor,
        "base_bf16_gib": base_bf16_bytes / GIB,
        "full_adamw_gib": full_adamw_bytes / GIB,
        "lora_adamw_mib": lora_adamw_bytes / MIB,
        "lora_adamw_gib": lora_adamw_bytes / GIB,
        "full_static_gib": full_static_bytes / GIB,
        "lora_static_gib": lora_static_bytes / GIB,
    }


def compute_nf4_quantiles() -> torch.Tensor:
    """Calcula os 16 níveis exatos de NormalFloat 4-bit (Dettmers et al., 2023)."""
    offset = 0.9677083  # prob acumulada nos extremos para sigma=1 (Eq. do paper QLoRA)
    # No artigo QLoRA (Sec. 2):
    # Metade negativa: 2^(k-1) = 8 quantis em [1 - offset, 0.5] -> 7 valores negativos + 0
    # Metade positiva: 2^(k-1) + 1 = 9 quantis em [0.5, offset] -> 0 + 8 valores positivos
    # Normaliza-se dividindo pelo valor extremo para mapear exatamente em [-1, +1].
    v_neg = torch.linspace(1.0 - offset, 0.5, 8, dtype=torch.float64)
    v_pos = torch.linspace(0.5, offset, 9, dtype=torch.float64)[1:]
    probs = torch.cat([v_neg, v_pos])
    q_raw = math.sqrt(2.0) * torch.erfinv(2.0 * probs - 1.0)
    q_norm = q_raw / q_raw.abs().max()
    return q_norm


# ---------------------------------------------------------------------------
# Testes dos exemplos trabalhados e tabelas
# ---------------------------------------------------------------------------

def test_worked_example_sft_masking() -> None:
    """Exemplo trabalhado 21.1: perda SFT mascarada vs. não mascarada."""
    # Sequência de 8 tokens previstos:
    # 5 tokens de prompt (m_t = 0) com NLLs: [3.20, 2.80, 2.50, 3.10, 2.40]
    # 3 tokens de resposta do assistente incl. <|eot|> (m_t = 1) com NLLs: [1.50, 0.90, 0.60]
    nll = np.array([3.20, 2.80, 2.50, 3.10, 2.40, 1.50, 0.90, 0.60], dtype=np.float64)
    mask = np.array([0, 0, 0, 0, 0, 1, 1, 1], dtype=np.float64)

    loss_unmasked = float(nll.mean())
    loss_masked = float((nll * mask).sum() / mask.sum())
    prompt_share = float(nll[:5].sum() / nll.sum())
    resp_share = float(nll[5:].sum() / nll.sum())

    assert math.isclose(nll[:5].sum(), 14.0, abs_tol=1e-12)
    assert math.isclose(nll[5:].sum(), 3.0, abs_tol=1e-12)
    assert math.isclose(loss_unmasked, 2.125, abs_tol=1e-12)
    assert math.isclose(loss_masked, 1.000, abs_tol=1e-12)
    assert math.isclose(prompt_share, 14.0 / 17.0, abs_tol=1e-12)
    assert math.isclose(resp_share, 3.0 / 17.0, abs_tol=1e-12)

    # Passo faded: se o prompt tiver 45 tokens (NLL média 2.80) e a resposta 5 tokens (NLL média 1.00)
    sum_p_long = 45 * 2.80  # 126.0
    sum_r_long = 5 * 1.00   # 5.0
    loss_unmasked_long = (sum_p_long + sum_r_long) / 50.0  # 2.62
    prompt_share_long = sum_p_long / (sum_p_long + sum_r_long)  # 126/131 = 96.1832%
    assert math.isclose(loss_unmasked_long, 2.62, abs_tol=1e-12)
    assert math.isclose(prompt_share_long, 126.0 / 131.0, abs_tol=1e-12)
    print(
        f"[OK] Ex 21.1 SFT masking: L_unmasked={loss_unmasked:.3f}, L_masked={loss_masked:.3f}, "
        f"prompt_share={prompt_share*100:.2f}%, long_prompt_share={prompt_share_long*100:.2f}%"
    )


def test_lora_table_model7b() -> None:
    """Tabela 21.1: parâmetros e memória AdamW no modelo-7B (r=16)."""
    qv = lora_model7b_stats(16, "qv")
    qkvo = lora_model7b_stats(16, "qkv_o")
    all_lin = lora_model7b_stats(16, "all_linear")

    # Conferência exata dos números inteiros
    assert qv["full_per_layer"] == 218_103_808
    assert qv["full_total"] == 6_979_321_856  # ~6.98 B parâmetros lineares nos 32 blocos

    # qv: (4096+4096)*16 + (4096+1024)*16 = 131072 + 81920 = 212992 por camada; *32 = 6_815_744
    assert qv["lora_per_layer"] == 212_992
    assert qv["lora_total"] == 6_815_744
    assert math.isclose(qv["trainable_pct"], 0.09765625, abs_tol=1e-9)

    # qkv_o: 2*(8192*16) + 2*(5120*16) = 425984 por camada; *32 = 13_631_488
    assert qkvo["lora_per_layer"] == 425_984
    assert qkvo["lora_total"] == 13_631_488
    assert math.isclose(qkvo["trainable_pct"], 0.1953125, abs_tol=1e-9)

    # all_linear: 425984 + 3*16*(4096+14336) = 425984 + 884736 = 1_310_720 por camada; *32 = 41_943_040
    assert all_lin["lora_per_layer"] == 1_310_720
    assert all_lin["lora_total"] == 41_943_040
    assert math.isclose(all_lin["trainable_pct"], 0.6009615384615384, abs_tol=1e-9)

    # Memória estática (GiB)
    assert math.isclose(qv["base_bf16_gib"], 13.0, abs_tol=1e-9)
    assert math.isclose(qv["full_static_gib"], 104.0, abs_tol=1e-9)
    assert math.isclose(qv["full_adamw_gib"], 91.0, abs_tol=1e-9)

    # LoRA AdamW + grad (14 B/param):
    # qv: 14 * 6_815_744 / 2^20 = 91.0 MiB; static = 13.0 GiB + 16*6_815_744/2^30 = 13.1015625 GiB
    assert math.isclose(qv["lora_adamw_mib"], 91.0, abs_tol=1e-9)
    assert math.isclose(qv["lora_static_gib"], 13.1015625, abs_tol=1e-9)
    # qkv_o: 182.0 MiB; static = 13.203125 GiB
    assert math.isclose(qkvo["lora_adamw_mib"], 182.0, abs_tol=1e-9)
    assert math.isclose(qkvo["lora_static_gib"], 13.203125, abs_tol=1e-9)
    # all_linear: 560.0 MiB; static = 13.625 GiB
    assert math.isclose(all_lin["lora_adamw_mib"], 560.0, abs_tol=1e-9)
    assert math.isclose(all_lin["lora_static_gib"], 13.625, abs_tol=1e-9)

    print(
        f"[OK] Tabela 21.1 modelo-7B (r=16): full={qv['full_total']:,} ({qv['full_static_gib']:.2f} GiB) | "
        f"QV={qv['lora_total']:,} ({qv['trainable_pct']:.4f}%, {qv['lora_static_gib']:.2f} GiB) | "
        f"QKVO={qkvo['lora_total']:,} ({qkvo['trainable_pct']:.4f}%, {qkvo['lora_static_gib']:.2f} GiB) | "
        f"AllLin={all_lin['lora_total']:,} ({all_lin['trainable_pct']:.4f}%, {all_lin['lora_static_gib']:.3f} GiB)"
    )


def test_worked_example_qlora_memory() -> None:
    """Exemplo trabalhado 21.2: NF4, dupla quantização e memória de um modelo 65B vs. 7B."""
    # Dupla quantização (Dettmers et al., 2023): B1 = 64 pesos, B2 = 256 constantes
    b1, b2 = 64, 256
    overhead_single = 32.0 / b1  # 0.50 bit/param
    overhead_double = (8.0 / b1) + (32.0 / (b1 * b2))  # 0.125 + 0.001953125 = 0.126953125 bit/param
    saved_bits = overhead_single - overhead_double  # 0.373046875 bit/param

    assert math.isclose(overhead_single, 0.5, abs_tol=1e-12)
    assert math.isclose(overhead_double, 0.126953125, abs_tol=1e-12)
    assert math.isclose(saved_bits, 0.373046875, abs_tol=1e-12)

    bits_per_param_qlora = 4.0 + overhead_double  # 4.126953125 bits/param

    # Modelo de 65B parâmetros (N = 65e9, adaptadores ~0.5% = 325M params)
    n65 = 65e9
    n65_lora = 0.005 * n65  # 325M

    # Em GB decimais (1e9 bytes) e GiB binários (2^30 bytes)
    full_65_gb = 16 * n65 / 1e9  # 1040.0 GB
    full_65_gib = 16 * n65 / GIB  # 968.58 GiB

    lora_65_base_gb = 2 * n65 / 1e9  # 130.0 GB
    lora_65_adapt_gb = 16 * n65_lora / 1e9  # 5.2 GB
    lora_65_total_gb = lora_65_base_gb + lora_65_adapt_gb  # 135.2 GB

    qlora_65_base_gb = (bits_per_param_qlora / 8.0) * n65 / 1e9  # 33.5315 GB
    qlora_65_base_gib = (bits_per_param_qlora / 8.0) * n65 / GIB  # 31.2286 GiB
    qlora_65_total_gb = qlora_65_base_gb + lora_65_adapt_gb  # 38.7315 GB
    qlora_65_total_gib = (qlora_65_base_gb + lora_65_adapt_gb) * 1e9 / GIB  # 36.0715 GiB
    dq_saved_65_gb = (saved_bits / 8.0) * n65 / 1e9  # 3.0310 GB

    assert math.isclose(full_65_gb, 1040.0, abs_tol=1e-9)
    assert math.isclose(lora_65_total_gb, 135.2, abs_tol=1e-9)
    assert math.isclose(qlora_65_base_gb, 33.531494140625, abs_tol=1e-9)
    assert math.isclose(qlora_65_total_gb, 38.731494140625, abs_tol=1e-9)
    assert math.isclose(dq_saved_65_gb, 3.031005859375, abs_tol=1e-9)
    assert qlora_65_total_gib < 48.0

    # Passo faded: modelo-7B linear (N = 6_979_321_856, all_linear r=16 -> 41_943_040 params)
    n7 = 6_979_321_856
    n7_lora = 41_943_040
    qlora_7_base_gib = ((bits_per_param_qlora / 8.0) * n7) / GIB
    qlora_7_adapt_gib = (16 * n7_lora) / GIB
    qlora_7_total_gib = qlora_7_base_gib + qlora_7_adapt_gib
    assert math.isclose(qlora_7_base_gib, 3.3531494140625, abs_tol=1e-6)
    assert math.isclose(qlora_7_adapt_gib, 0.625, abs_tol=1e-9)
    assert math.isclose(qlora_7_total_gib, 3.9781494140625, abs_tol=1e-6)

    print(
        f"[OK] Ex 21.2 QLoRA: bits/param={bits_per_param_qlora:.6f} (economia DQ={saved_bits:.4f} b/p) | "
        f"65B: Full={full_65_gb:.1f} GB, LoRA={lora_65_total_gb:.1f} GB, QLoRA={qlora_65_total_gb:.2f} GB "
        f"({qlora_65_total_gib:.2f} GiB < 48 GB) | "
        f"7B QLoRA={qlora_7_total_gib:.3f} GiB (base={qlora_7_base_gib:.3f} + adapt={qlora_7_adapt_gib:.3f})"
    )


def test_codewalk_lora_and_nf4() -> None:
    """Valida exatamente o codewalk executável LoRALinear + NF4 do Capítulo 21."""
    torch.manual_seed(42)

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.rank = rank
            self.alpha = alpha
            self.scale = alpha / float(rank)
            d_out, d_in = base.weight.shape
            self.A = nn.Parameter(torch.empty(rank, d_in))
            self.B = nn.Parameter(torch.zeros(d_out, rank))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5.0))
            self.merged = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.merged:
                return self.base(x)
            delta = (x @ self.A.t()) @ self.B.t()
            return self.base(x) + self.scale * delta

        @torch.no_grad()
        def merge_weights(self) -> None:
            if not self.merged:
                self.base.weight.add_(self.scale * (self.B @ self.A))
                self.merged = True

    base = nn.Linear(64, 32, bias=False)
    x = torch.randn(4, 16, 64)
    y_base = base(x).detach()

    lora = LoRALinear(base, rank=8, alpha=16.0)
    # (a) Preservação exata no passo 0
    y0 = lora(x)
    assert torch.max(torch.abs(y0 - y_base)).item() == 0.0

    # (b) Gradientes no passo 0: grad_B != 0, grad_A == 0
    loss0 = (y0 ** 2).mean()
    loss0.backward()
    assert lora.B.grad is not None and lora.A.grad is not None
    norm_b0 = lora.B.grad.norm().item()
    norm_a0 = lora.A.grad.norm().item()
    assert norm_b0 > 0.0
    assert norm_a0 == 0.0

    # Um passo de SGD em B desbloqueia grad_A no passo 1
    with torch.no_grad():
        lora.B -= 0.1 * lora.B.grad
        lora.A -= 0.1 * lora.A.grad
    lora.zero_grad()

    y1 = lora(x)
    loss1 = (y1 ** 2).mean()
    loss1.backward()
    norm_b1 = lora.B.grad.norm().item()
    norm_a1 = lora.A.grad.norm().item()
    assert norm_b1 > 0.0
    assert norm_a1 > 0.0

    # (c) Equivalência exata após merge_weights()
    with torch.no_grad():
        lora.A -= 0.1 * lora.A.grad
        lora.B -= 0.1 * lora.B.grad
        y_unmerged = lora(x).clone()
    lora.merge_weights()
    with torch.no_grad():
        y_merged = lora(x)
    merge_err = torch.max(torch.abs(y_unmerged - y_merged)).item()
    assert merge_err < 1e-6

    # (d) Quantis exatos de NF4 vs. INT4 uniforme em pesos gaussianos
    nf4 = compute_nf4_quantiles()
    assert nf4.shape == (16,)
    assert math.isclose(nf4[0].item(), -1.0, abs_tol=1e-12)
    assert math.isclose(nf4[7].item(), 0.0, abs_tol=1e-12)
    assert math.isclose(nf4[-1].item(), 1.0, abs_tol=1e-12)

    w = torch.randn(4096, dtype=torch.float64)
    w_blocks = w.view(-1, 64)
    scales = w_blocks.abs().max(dim=1, keepdim=True).values
    w_norm = w_blocks / scales

    idx_nf4 = (w_norm.unsqueeze(-1) - nf4).abs().argmin(dim=-1)
    w_nf4 = nf4[idx_nf4] * scales
    mse_nf4 = ((w_blocks - w_nf4) ** 2).mean().item()

    unif4 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float64)
    idx_u4 = (w_norm.unsqueeze(-1) - unif4).abs().argmin(dim=-1)
    w_u4 = unif4[idx_u4] * scales
    mse_u4 = ((w_blocks - w_u4) ** 2).mean().item()

    assert mse_nf4 < mse_u4
    print(
        f"[OK] Codewalk 21: ||g_B0||={norm_b0:.4f}, ||g_A0||={norm_a0:.1f}, ||g_A1||={norm_a1:.4f}, "
        f"merge_err={merge_err:.2e}, MSE_NF4={mse_nf4:.5f} < MSE_INT4={mse_u4:.5f}"
    )


# ---------------------------------------------------------------------------
# Testes dos 5 exercícios do Capítulo 21
# ---------------------------------------------------------------------------

def test_ex_21_1() -> None:
    """Ex 21.1 (warmup): parâmetros LoRA em 4096x4096 e posto limite r_max."""
    d_in, d_out = 4096, 4096
    full = d_in * d_out  # 16_777_216
    for r, expected, pct in [
        (4, 32_768, 0.1953125),
        (16, 131_072, 0.78125),
        (64, 524_288, 3.125),
    ]:
        p = r * (d_in + d_out)
        assert p == expected
        assert math.isclose(100.0 * p / full, pct, abs_tol=1e-9)

    # Limiar r_max: r(d_in + d_out) < d_in * d_out => r < (d_in*d_out)/(d_in+d_out) = d/2 = 2048
    r_crit = (d_in * d_out) / (d_in + d_out)
    assert math.isclose(r_crit, 2048.0, abs_tol=1e-12)
    # Para matriz retangular W_down in R^{4096 x 14336}: r_crit = 4096*14336/(4096+14336) = 3185.777...
    r_crit_rect = (4096 * 14336) / (4096 + 14336)
    assert math.isclose(r_crit_rect, 3185.777777777778, abs_tol=1e-9)
    print(f"[OK] Ex 21.1: r_crit(quad)={r_crit:.1f}, r_crit(SwiGLU)={r_crit_rect:.2f}")


def test_ex_21_2() -> None:
    """Ex 21.2 (fading): memória estática modelo-7B para r=16 e r=32 (all_linear)."""
    s16 = lora_model7b_stats(16, "all_linear")
    s32 = lora_model7b_stats(32, "all_linear")
    assert s16["lora_total"] == 41_943_040
    assert s32["lora_total"] == 83_886_080
    assert math.isclose(s32["trainable_pct"], 1.2019230769230769, abs_tol=1e-9)
    # 16 * 83_886_080 / 2^30 = 1.25 GiB de adaptadores+estados; total estático = 13.0 + 1.25 = 14.25 GiB
    assert math.isclose(s32["lora_static_gib"], 14.25, abs_tol=1e-9)
    # Economia frente aos 104.0 GiB do ajuste fino completo:
    savings_pct = 100.0 * (s32["full_static_gib"] - s32["lora_static_gib"]) / s32["full_static_gib"]
    assert math.isclose(savings_pct, 86.29807692307692, abs_tol=1e-9)
    print(f"[OK] Ex 21.2: r=32 all_linear -> {s32['lora_total']:,} params, static={s32['lora_static_gib']:.2f} GiB (economia {savings_pct:.2f}%)")


def test_ex_21_3() -> None:
    """Ex 21.3 (engineering): hot-swapping de múltiplos adaptadores LoRA sem cópia extra de W0."""
    torch.manual_seed(7)
    d_out, d_in, r = 128, 128, 8
    w0 = torch.randn(d_out, d_in, dtype=torch.float32)
    a1, b1 = torch.randn(r, d_in), torch.randn(d_out, r) * 0.05
    a2, b2 = torch.randn(r, d_in), torch.randn(d_out, r) * 0.05
    scale = 2.0

    # Merge adaptador 1 -> unmerge 1 -> merge 2
    w_active = w0.clone()
    w_active.add_(scale * (b1 @ a1))
    w_active.sub_(scale * (b1 @ a1))
    w_active.add_(scale * (b2 @ a2))

    w_expected = w0 + scale * (b2 @ a2)
    err_fp32 = torch.max(torch.abs(w_active - w_expected)).item()
    assert err_fp32 < 1e-6

    # FLOPs de um merge em uma matriz d_out x d_in: 2 * d_out * d_in * r (matmul B@A) + d_out*d_in (soma)
    # Para modelo-7B all_linear r=16:
    # Por camada: 2 * r * (2*d^2 + 2*d*d_kv + 3*d*d_ff) = 2 * 16 * 218_103_808 = 6_979_321_856 FLOPs
    # Em 32 camadas: 32 * 6_979_321_856 = 223.338 GFLOPs (< 0.25 ms numa GPU de 900 TFLOP/s!)
    flops_merge_7b = 2 * 16 * 6_979_321_856
    assert flops_merge_7b == 223_338_299_392
    time_ms_900t = (flops_merge_7b / 900e12) * 1e3  # 0.248 ms
    assert math.isclose(time_ms_900t, 0.2481536659911111, abs_tol=1e-9)
    print(f"[OK] Ex 21.3: hot-swap err_fp32={err_fp32:.2e}, merge_7B={flops_merge_7b/1e9:.2f} GFLOPs ({time_ms_900t:.3f} ms @ 900 TFLOP/s)")


def test_ex_21_4() -> None:
    """Ex 21.4 (proof): verificação numérica do ponto de sela A=B=0 vs. inicialização assimétrica."""
    torch.manual_seed(11)
    d_out, d_in, r = 16, 16, 4
    w0 = torch.randn(d_out, d_in)
    x = torch.randn(8, d_in)
    target = torch.randn(8, d_out)

    # Caso degenerado: A=0, B=0 permanece identicamente 0 por 5 passos de AdamW
    a_zero = nn.Parameter(torch.zeros(r, d_in))
    b_zero = nn.Parameter(torch.zeros(d_out, r))
    opt = torch.optim.AdamW([a_zero, b_zero], lr=1e-2, weight_decay=0.01)
    for _ in range(5):
        opt.zero_grad()
        y = x @ w0.t() + (x @ a_zero.t()) @ b_zero.t()
        loss = ((y - target) ** 2).mean()
        loss.backward()
        opt.step()
    assert a_zero.abs().max().item() == 0.0
    assert b_zero.abs().max().item() == 0.0

    # Caso assimétrico: A ~ N(0, 0.1^2), B = 0 escapa no passo 0 e reduz a perda
    a_asym = nn.Parameter(torch.randn(r, d_in) * 0.1)
    b_asym = nn.Parameter(torch.zeros(d_out, r))
    opt2 = torch.optim.SGD([a_asym, b_asym], lr=0.1)
    losses = []
    for step in range(5):
        opt2.zero_grad()
        y = x @ w0.t() + (x @ a_asym.t()) @ b_asym.t()
        loss = ((y - target) ** 2).mean()
        losses.append(loss.item())
        loss.backward()
        if step == 0:
            assert a_asym.grad.norm().item() == 0.0
            assert b_asym.grad.norm().item() > 0.0
        else:
            assert a_asym.grad.norm().item() > 0.0
            assert b_asym.grad.norm().item() > 0.0
        opt2.step()
    assert losses[-1] < losses[0]
    print(f"[OK] Ex 21.4: A=B=0 travado em 0.0; assimétrico caiu de {losses[0]:.4f} -> {losses[-1]:.4f}")


def test_ex_21_5() -> None:
    """Ex 21.5 (interleaved): QLoRA vs. ZeRO-3 (Cap. 16) e impacto de LoRA no Roofline (Cap. 18)."""
    # (1) Comparação VRAM estática no modelo-7B (N_lin = 6.979 B):
    # Full SFT em 1 GPU = 104.0 GiB; para caber em 24 GiB com ZeRO-3 (16N/Nd <= 24 GiB) -> Nd >= ceil(104/24) = 5 GPUs (ou 8 GPUs)
    # QLoRA all_linear r=16 = 3.978 GiB em 1 única GPU de 24 GiB!
    n_gpus_zero3 = math.ceil(104.0 / 24.0)
    assert n_gpus_zero3 == 5

    # (2) Roofline no decode (B=1) de uma matriz W0 in R^{4096 x 4096} em BF16:
    # Fundida: FLOPs = 2 * 4096^2 = 33_554_432; Bytes lidos = 2 * 4096^2 = 33_554_432 B -> I = 1.000 FLOP/byte
    # Não fundida (r=16): FLOPs extras = 2 * (4096*16 + 16*4096) = 262_144 (+0.781%);
    # Bytes extras dos adaptadores = 2 * 131_072 = 262_144 B (+0.781%), mais 2 lançamentos de kernel extras!
    flops_base = 2 * 4096 * 4096
    flops_lora = 2 * 2 * 4096 * 16
    overhead_pct = 100.0 * flops_lora / flops_base
    assert math.isclose(overhead_pct, 0.78125, abs_tol=1e-9)

    # Se QLoRA (NF4) for usado em decode sem fundir em BF16 (ou dequantizado sob demanda):
    # Leitura de pesos cai de 16 bits para 4.127 bits -> redução de 3.877x no tráfego de HBM!
    bw_reduction = 16.0 / 4.126953125
    assert math.isclose(bw_reduction, 3.8769519640321437, abs_tol=1e-6)
    print(
        f"[OK] Ex 21.5: ZeRO-3 precisa >= {n_gpus_zero3} GPUs de 24 GiB vs 1 GPU QLoRA (3.98 GiB); "
        f"overhead LoRA não fundido={overhead_pct:.4f}%, redução banda NF4={bw_reduction:.3f}x"
    )


def main() -> None:
    test_worked_example_sft_masking()
    test_lora_table_model7b()
    test_worked_example_qlora_memory()
    test_codewalk_lora_and_nf4()
    test_ex_21_1()
    test_ex_21_2()
    test_ex_21_3()
    test_ex_21_4()
    test_ex_21_5()
    print("\nTodos os testes do Capítulo 21 passaram com sucesso!")


if __name__ == "__main__":
    main()
