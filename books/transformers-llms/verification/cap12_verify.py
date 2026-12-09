from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.stats import norm
import torch
import torch.nn as nn
import torch.nn.functional as F

MIB = 1024 ** 2
GIB = 1024 ** 3

# Especificações congeladas do Lumen-LM (Wave Rollup 3)
LUMEN_NANO = dict(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512, tied=True)
LUMEN_7B = dict(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768, tied=False)
LUMEN_70B = dict(L=80, d=8192, h=64, n_kv=8, d_ff=28672, V=32768, tied=False)


def count_lumen_params(
    L: int, d: int, h: int, n_kv: int, d_ff: int, V: int, tied: bool = False
) -> dict[str, int]:
    d_k = d // h
    d_kv = n_kv * d_k
    gqa = 2 * d * d + 2 * d * d_kv
    ffn = 3 * d * d_ff
    n_lin_block = gqa + ffn
    n_lin = L * n_lin_block
    n_norm = L * 2 * d + d
    n_emb = (1 if tied else 2) * V * d
    psi = n_lin + n_norm + n_emb
    return {
        "d_k": d_k,
        "d_kv": d_kv,
        "gqa_block": gqa,
        "ffn_block": ffn,
        "n_lin_block": n_lin_block,
        "n_lin": n_lin,
        "n_norm": n_norm,
        "n_emb": n_emb,
        "n_emb_norm": n_emb + n_norm,
        "psi": psi,
    }


def count_lora_params(
    L: int, d: int, h: int, n_kv: int, d_ff: int, r: int, targets: str = "all7"
) -> int:
    d_k = d // h
    d_kv = n_kv * d_k
    if targets == "qv":
        per_block = r * ((d + d) + (d + d_kv))
    elif targets == "all7":
        per_block = r * (2 * (d + d) + 2 * (d + d_kv) + 3 * (d + d_ff))
    else:
        raise ValueError(f"targets inválido: {targets}")
    return L * per_block


def qlora_bits_per_weight(b1: int = 64, b2: int = 256, double_quant: bool = True) -> float:
    if double_quant:
        return 4.0 + (8.0 / b1) + (32.0 / (b1 * b2))
    return 4.0 + (32.0 / b1)


def static_memory_sft_gib(psi: int) -> float:
    return (16.0 * psi) / GIB


def static_memory_lora_gib(psi: int, psi_lora: int) -> float:
    return (2.0 * psi + 16.0 * psi_lora) / GIB


def static_memory_qlora_gib(
    n_lin: int,
    n_emb_norm: int,
    psi_lora: int,
    b1: int = 64,
    b2: int = 256,
    double_quant: bool = True,
) -> float:
    bytes_per_w = qlora_bits_per_weight(b1, b2, double_quant=double_quant) / 8.0
    total_bytes = n_lin * bytes_per_w + n_emb_norm * 2.0 + 16.0 * psi_lora
    return total_bytes / GIB


def verify_section_1_sft_mask_and_checkpoint() -> float:
    """Valida Eq. (12.1), comportamento de ignore_index=-100 e checkpoint cap12-chk-mascara-sft."""
    # Verificação algébrica em PyTorch de F.cross_entropy com ignore_index=-100
    torch.manual_seed(12)
    B, T, V = 2, 10, 32
    logits = torch.randn(B, T, V, dtype=torch.float64)
    targets = torch.randint(0, V, (B, T))
    mask = torch.tensor(
        [[0, 0, 0, 0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]],
        dtype=torch.float64,
    )
    labels = targets.masked_fill(mask == 0, -100)

    loss_ce = F.cross_entropy(logits.view(-1, V), labels.view(-1), ignore_index=-100)
    log_probs = F.log_softmax(logits, dim=-1)
    nll_tok = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    loss_manual = (nll_tok * mask).sum() / mask.sum()
    assert abs(loss_ce.item() - loss_manual.item()) < 1e-12

    # Caso extremo m_t = 1 para todo t recupera NLL padrão do Cap. 01
    loss_all = F.cross_entropy(logits.view(-1, V), targets.view(-1))
    assert abs(loss_all.item() - nll_tok.mean().item()) < 1e-12

    # Checkpoint cap12-chk-mascara-sft:
    # T = 10: 7 tokens de prompt (NLL média 4.0 nats), 3 tokens do assistente (NLL média 1.0 nat)
    n_prompt, n_assist = 7, 3
    nll_prompt, nll_assist = 4.0, 1.0
    l_sft = (n_assist * nll_assist) / n_assist
    l_unmasked = (n_prompt * nll_prompt + n_assist * nll_assist) / (n_prompt + n_assist)
    diff = l_unmasked - l_sft
    assert abs(l_sft - 1.0) < 1e-12
    assert abs(l_unmasked - 3.1) < 1e-12
    assert abs(diff - 2.1) < 1e-12

    # Traps:
    trap_unmasked = l_unmasked                      # 3.1
    trap_raw_diff = nll_prompt - nll_assist         # 3.0
    trap_sft_only = l_sft                           # 1.0
    trap_div_t = l_unmasked - (n_assist * nll_assist) / (n_prompt + n_assist)  # 2.8
    assert abs(trap_unmasked - 3.1) < 1e-12
    assert abs(trap_raw_diff - 3.0) < 1e-12
    assert abs(trap_sft_only - 1.0) < 1e-12
    assert abs(trap_div_t - 2.8) < 1e-12

    return diff


def verify_section_2_lora_gradients_and_merge() -> None:
    """Valida Eq. (12.2), Proposição 12.1 (init assimétrica vs A=B=0) e fusão exata."""
    torch.manual_seed(120)
    B_sz, T, d_in, d_out, r = 2, 5, 16, 12, 4
    alpha = 8.0
    scale = alpha / r

    x = torch.randn(B_sz, T, d_in, dtype=torch.float64)
    W0 = torch.randn(d_in, d_out, dtype=torch.float64)
    g_y = torch.randn(B_sz, T, d_out, dtype=torch.float64)

    # 1. Inicialização padrão: A ~ N(0, sigma^2), B = 0
    A = (torch.randn(d_in, r, dtype=torch.float64) * 0.5).requires_grad_(True)
    B_mat = torch.zeros(r, d_out, dtype=torch.float64, requires_grad=True)

    y_base = x @ W0
    y_t0 = x @ W0 + scale * ((x @ A) @ B_mat)
    assert (y_t0 - y_base).abs().max().item() == 0.0  # identidade exata em t = 0

    (y_t0 * g_y).sum().backward()
    # Fórmulas analíticas dos gradientes em vetores linha
    x_2d = x.reshape(-1, d_in)
    gy_2d = g_y.reshape(-1, d_out)
    grad_B_ana = scale * ((x_2d @ A.detach()).T @ gy_2d)
    grad_A_ana = scale * (x_2d.T @ (gy_2d @ B_mat.detach().T))
    assert (B_mat.grad - grad_B_ana).abs().max().item() < 1e-12
    assert (A.grad - grad_A_ana).abs().max().item() < 1e-12
    assert A.grad.abs().max().item() == 0.0
    assert B_mat.grad.abs().max().item() > 1e-3  # B recebe gradiente não nulo já em t = 0

    # Após 1 passo de atualização em B, A passa a receber gradiente não nulo no passo t = 1
    B_step1 = (B_mat.detach() - 0.1 * B_mat.grad).requires_grad_(True)
    A_step1 = A.detach().clone().requires_grad_(True)
    y_t1 = x @ W0 + scale * ((x @ A_step1) @ B_step1)
    (y_t1 * g_y).sum().backward()
    assert A_step1.grad.abs().max().item() > 1e-4

    # 2. Armadilha A = 0 e B = 0: ambos gradientes ficam travados em zero para sempre
    A_zero = torch.zeros(d_in, r, dtype=torch.float64, requires_grad=True)
    B_zero = torch.zeros(r, d_out, dtype=torch.float64, requires_grad=True)
    y_zero = x @ W0 + scale * ((x @ A_zero) @ B_zero)
    (y_zero * g_y).sum().backward()
    assert A_zero.grad.abs().max().item() == 0.0
    assert B_zero.grad.abs().max().item() == 0.0

    # 3. Equivalência exata pré-fusão vs. pós-fusão (W_merged = W0 + (alpha/r) A B)
    W_merged = W0 + scale * (A_step1.detach() @ B_step1.detach())
    y_unmerged = x @ W0 + scale * ((x @ A_step1.detach()) @ B_step1.detach())
    y_merged = x @ W_merged
    assert (y_unmerged - y_merged).abs().max().item() < 1e-12


def verify_section_3_qlora_and_table() -> None:
    """Valida NF4 (quantis gaussianos), Eq. (12.4) e tabela comparativa cap12-tab-sft-lora-qlora."""
    # Quantis NF4 assimétricos (7 negativos, 0 exato, 8 positivos) de Dettmers et al. (2023)
    offset = 0.9677083
    q_neg = norm.ppf(np.linspace(1.0 - offset, 0.5, 8)[:-1])
    q_pos = norm.ppf(np.linspace(0.5, offset, 9)[1:])
    nf4_raw = np.concatenate([q_neg, [0.0], q_pos])
    nf4_levels = nf4_raw / np.max(np.abs(nf4_raw))
    assert len(nf4_levels) == 16
    assert np.sum(nf4_levels < 0.0) == 7
    assert np.sum(nf4_levels == 0.0) == 1
    assert np.sum(nf4_levels > 0.0) == 8
    assert abs(nf4_levels[0] - (-1.0)) < 1e-6 and abs(nf4_levels[-1] - 1.0) < 1e-6
    # Espaçamento mais fino perto de zero do que nas caudas
    center_gap = nf4_levels[8] - nf4_levels[7]
    tail_gap = nf4_levels[-1] - nf4_levels[-2]
    assert center_gap < tail_gap

    # Dupla quantização: Eq. (12.4)
    b_sq = qlora_bits_per_weight(64, 256, double_quant=False)
    b_dq = qlora_bits_per_weight(64, 256, double_quant=True)
    assert abs(b_sq - 4.5) < 1e-12
    assert abs(b_dq - 4.126953125) < 1e-12
    assert abs((b_sq - b_dq) - 0.373046875) < 1e-12

    # Tabela cap12-tab-sft-lora-qlora (Lumen-7B e Lumen-70B, r = 16)
    s7 = count_lumen_params(**LUMEN_7B)
    s70 = count_lumen_params(**LUMEN_70B)
    assert s7["psi"] == 5_939_400_704
    assert s7["n_lin"] == 5_670_699_008
    assert s7["n_emb_norm"] == 268_701_696
    assert s70["psi"] == 68_989_231_104
    assert s70["n_lin"] == 68_451_041_280
    assert s70["n_emb_norm"] == 538_189_824

    # Lumen-7B
    p7_qv = count_lora_params(32, 4096, 32, 8, 11008, 16, "qv")
    p7_all7 = count_lora_params(32, 4096, 32, 8, 11008, 16, "all7")
    assert p7_qv == 6_815_744
    assert p7_all7 == 36_831_232
    assert abs((p7_qv / s7["psi"]) * 100.0 - 0.1147547) < 1e-5
    assert abs((p7_all7 / s7["psi"]) * 100.0 - 0.6201170) < 1e-5

    m7_sft = static_memory_sft_gib(s7["psi"])
    m7_lora_qv = static_memory_lora_gib(s7["psi"], p7_qv)
    m7_lora_all7 = static_memory_lora_gib(s7["psi"], p7_all7)
    m7_qlora_all7 = static_memory_qlora_gib(s7["n_lin"], s7["n_emb_norm"], p7_all7)
    assert abs(m7_sft - 88.5039672852) < 1e-7
    assert abs(m7_lora_qv - 11.1645584106) < 1e-7
    assert abs(m7_lora_all7 - 11.6118240356) < 1e-7
    assert abs(m7_qlora_all7 - 3.7737579346) < 1e-7

    # Otimizador AdamW (12*Psi) no Lumen-7B: 66.38 GiB vs 0.076 GiB (QV) vs 0.412 GiB (all7)
    assert abs((12.0 * s7["psi"]) / GIB - 66.3779754639) < 1e-6
    assert abs((12.0 * p7_qv) / GIB - 0.0761718750) < 1e-8
    assert abs((12.0 * p7_all7) / GIB - 0.4116210938) < 1e-8

    # Lumen-70B
    p70_qv = count_lora_params(80, 8192, 64, 8, 28672, 16, "qv")
    p70_all7 = count_lora_params(80, 8192, 64, 8, 28672, 16, "all7")
    assert p70_qv == 32_768_000
    assert p70_all7 == 207_093_760
    assert abs((p70_qv / s70["psi"]) * 100.0 - 0.0474973) < 1e-5
    assert abs((p70_all7 / s70["psi"]) * 100.0 - 0.3001827) < 1e-5

    m70_sft = static_memory_sft_gib(s70["psi"])
    m70_lora_qv = static_memory_lora_gib(s70["psi"], p70_qv)
    m70_lora_all7 = static_memory_lora_gib(s70["psi"], p70_all7)
    m70_qlora_all7 = static_memory_qlora_gib(s70["n_lin"], s70["n_emb_norm"], p70_all7)
    assert abs(m70_sft - 1028.0196533203) < 1e-7
    assert abs(m70_lora_qv - 128.9907379150) < 1e-7
    assert abs(m70_lora_all7 - 131.5883941650) < 1e-7
    assert abs(m70_qlora_all7 - 36.9750518799) < 1e-7

    # Economia de DQ no Lumen-7B (~0.25 GiB) e Lumen-70B (~2.97 GiB)
    save_7b_gib = (s7["n_lin"] * ((b_sq - b_dq) / 8.0)) / GIB
    save_70b_gib = (s70["n_lin"] * ((b_sq - b_dq) / 8.0)) / GIB
    assert abs(save_7b_gib - 0.2462692261) < 1e-7
    assert abs(save_70b_gib - 2.9727172852) < 1e-7

    # Validação ponto a ponto do gráfico cap12-chart-memoria-regimes (Lumen-7B, r = 4..128)
    rs_chart = [4, 8, 16, 32, 64, 128]
    chart_sft = [88.5, 88.5, 88.5, 88.5, 88.5, 88.5]
    chart_lora = [11.2, 11.34, 11.61, 12.16, 13.26, 15.45]
    chart_qlora = [3.36, 3.5, 3.77, 4.32, 5.42, 7.62]
    for idx, r_val in enumerate(rs_chart):
        p_r = count_lora_params(32, 4096, 32, 8, 11008, r_val, "all7")
        assert abs(round(static_memory_sft_gib(s7["psi"]), 2) - chart_sft[idx]) < 1e-9
        assert abs(round(static_memory_lora_gib(s7["psi"], p_r), 2) - chart_lora[idx]) < 1e-9
        assert abs(round(static_memory_qlora_gib(s7["n_lin"], s7["n_emb_norm"], p_r), 2) - chart_qlora[idx]) < 1e-9


def verify_worked_example() -> None:
    """Valida Exemplo 12.1: SFT completo vs. LoRA vs. QLoRA no Lumen-7B (r=16 e r=64)."""
    s7 = count_lumen_params(**LUMEN_7B)
    # Passo 1: parâmetros por bloco e totais (r = 16)
    d, d_kv, d_ff, L = 4096, 1024, 11008, 32
    attn_per_r = 2 * (d + d) + 2 * (d + d_kv)
    ffn_per_r = 3 * (d + d_ff)
    assert attn_per_r == 26_624
    assert ffn_per_r == 45_312
    assert attn_per_r + ffn_per_r == 71_936
    assert L * 71_936 == 2_301_952
    psi_lora_16 = count_lora_params(L, d, 32, 8, d_ff, 16, "all7")
    assert psi_lora_16 == 36_831_232

    # Passo 2: LoRA BF16
    base_bf16 = (2.0 * s7["psi"]) / GIB
    lora_states_16 = (16.0 * psi_lora_16) / GIB
    m_lora_16 = base_bf16 + lora_states_16
    m_sft = static_memory_sft_gib(s7["psi"])
    assert abs(base_bf16 - 11.0629959106) < 1e-7
    assert abs(lora_states_16 - 0.5488281250) < 1e-8
    assert abs(m_lora_16 - 11.6118240356) < 1e-7
    assert abs(m_sft / m_lora_16 - 7.62188) < 1e-4

    # Passo 3: QLoRA NF4 + DQ (r = 16)
    lin_nf4 = (s7["n_lin"] * (qlora_bits_per_weight(64, 256, True) / 8.0)) / GIB
    emb_norm_bf16 = (s7["n_emb_norm"] * 2.0) / GIB
    m_qlora_16 = lin_nf4 + emb_norm_bf16 + lora_states_16
    assert abs(lin_nf4 - 2.7244338989) < 1e-7
    assert abs(emb_norm_bf16 - 0.5004959106) < 1e-7
    assert abs(m_qlora_16 - 3.7737579346) < 1e-7
    assert abs(m_sft / m_qlora_16 - 23.45248) < 1e-4

    # Passo 4 (faded): elevar para r = 64
    psi_lora_64 = count_lora_params(L, d, 32, 8, d_ff, 64, "all7")
    assert psi_lora_64 == 147_324_928
    lora_states_64 = (16.0 * psi_lora_64) / GIB
    m_qlora_64 = lin_nf4 + emb_norm_bf16 + lora_states_64
    assert abs(lora_states_64 - 2.1953125000) < 1e-8
    assert abs(m_qlora_64 - 5.4202423096) < 1e-7
    assert m_qlora_64 < 6.0
    assert (16.0 - m_qlora_64) > 10.0


def verify_codewalk_lora_sft() -> None:
    """Valida o algoritmo exato do codewalk cap12-code-lora-sft (LoRALinear + merge + SFT mask)."""
    torch.manual_seed(12)

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            d_out, d_in = base.weight.shape
            self.scale = alpha / r
            self.A = nn.Parameter(torch.randn(d_in, r) * 0.02)
            self.B = nn.Parameter(torch.zeros(r, d_out))
            self.merged = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            if not self.merged:
                out = out + self.scale * ((x @ self.A) @ self.B)
            return out

        @torch.no_grad()
        def merge_weights(self) -> None:
            if not self.merged:
                delta_w = self.scale * (self.A @ self.B)
                self.base.weight.add_(delta_w.T)
                self.merged = True

    d, d_ff, V = LUMEN_NANO["d"], LUMEN_NANO["d_ff"], LUMEN_NANO["V"]
    B_sz, T = 2, 12

    proj_up = LoRALinear(nn.Linear(d, d_ff, bias=False), r=8, alpha=16.0)
    proj_down = LoRALinear(nn.Linear(d_ff, d, bias=False), r=8, alpha=16.0)
    lm_head = nn.Linear(d, V, bias=False)
    for layer in (proj_up.base, proj_down.base, lm_head):
        nn.init.normal_(layer.weight, std=0.02)
    lm_head.weight.requires_grad_(False)

    x = torch.randn(B_sz, T, d)
    # Em t = 0, saída é idêntica à do modelo base congelado
    y_base_0 = lm_head(proj_down.base(F.silu(proj_up.base(x))))
    y_lora_0 = lm_head(proj_down(F.silu(proj_up(x))))
    assert (y_base_0 - y_lora_0).abs().max().item() == 0.0

    # Sequência com 7 tokens de prompt (-100) e 5 tokens de resposta do assistente
    tokens = torch.randint(0, V, (B_sz, T))
    labels = tokens.clone()
    labels[:, :7] = -100

    trainable = [p for p in (*proj_up.parameters(), *proj_down.parameters()) if p.requires_grad]
    assert sum(p.numel() for p in trainable) == 2 * 8 * (d + d_ff)
    opt = torch.optim.AdamW(trainable, lr=1e-2, weight_decay=0.0)

    losses = []
    for step in range(4):
        opt.zero_grad()
        logits = lm_head(proj_down(F.silu(proj_up(x))))
        loss = F.cross_entropy(logits.view(-1, V), labels.view(-1), ignore_index=-100)
        loss.backward()
        if step == 0:
            assert proj_up.A.grad is not None and proj_up.A.grad.abs().max().item() == 0.0
            assert proj_up.B.grad is not None and proj_up.B.grad.abs().max().item() > 0.0
        elif step == 1:
            assert proj_up.A.grad is not None and proj_up.A.grad.abs().max().item() > 0.0
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]

    # Equivalência numérica pré-fusão vs. pós-fusão (< 1e-6)
    with torch.no_grad():
        logits_before = lm_head(proj_down(F.silu(proj_up(x))))
    proj_up.merge_weights()
    proj_down.merge_weights()
    with torch.no_grad():
        logits_after = lm_head(proj_down(F.silu(proj_up(x))))
    max_diff = (logits_before - logits_after).abs().max().item()
    assert max_diff < 1e-6, f"max_diff={max_diff}"


def verify_ex_01() -> float:
    """Ex. 1 (warmup/apply): Parâmetros LoRA (r=8) em W_Q,W_V vs. 7 lineares no Lumen-Nano."""
    sn = count_lumen_params(**LUMEN_NANO)
    assert sn["psi"] == 853_120
    assert sn["n_lin"] == 786_432

    qv = count_lora_params(4, 128, 4, 2, 384, 8, "qv")
    all7 = count_lora_params(4, 128, 4, 2, 384, 8, "all7")
    assert qv == 14_336
    assert all7 == 77_824
    pct_all7 = (all7 / sn["psi"]) * 100.0
    assert abs(pct_all7 - 9.1222805701) < 1e-8

    # Traps:
    trap_qv = (qv / sn["psi"]) * 100.0                                          # 1.6804201050
    trap_single_block = ((all7 / 4) / sn["psi"]) * 100.0                        # 2.2805701425
    trap_mha = (4 * 8 * (4 * (128 + 128) + 3 * (128 + 384)) / sn["psi"]) * 100  # 9.6024006002
    trap_div_lin = (all7 / sn["n_lin"]) * 100.0                                 # 9.8958333333
    assert abs(trap_qv - 1.6804201050) < 1e-8
    assert abs(trap_single_block - 2.2805701425) < 1e-8
    assert abs(trap_mha - 9.6024006002) < 1e-8
    assert abs(trap_div_lin - 9.8958333333) < 1e-8

    return pct_all7


def verify_ex_02() -> float:
    """Ex. 2 (fading/variation_chain): QLoRA no Lumen-70B em GPU única de 48 GiB."""
    s70 = count_lumen_params(**LUMEN_70B)
    b_dq = qlora_bits_per_weight(64, 256, double_quant=True)
    base_gib = (s70["n_lin"] * (b_dq / 8.0) + s70["n_emb_norm"] * 2.0) / GIB
    assert abs(base_gib - 33.8891143799) < 1e-8

    p70_r16 = count_lora_params(80, 8192, 64, 8, 28672, 16, "all7")
    lora_r16_gib = (16.0 * p70_r16) / GIB
    total_r16_gib = base_gib + lora_r16_gib
    assert abs(lora_r16_gib - 3.0859375000) < 1e-8
    assert abs(total_r16_gib - 36.9750518799) < 1e-8

    # Maior posto inteiro r com teto estático de 40 GiB (8 GiB livres em 48 GiB)
    p70_per_r = count_lora_params(80, 8192, 64, 8, 28672, 1, "all7")
    assert p70_per_r == 12_943_360
    gib_per_r = (16.0 * p70_per_r) / GIB
    r_max = math.floor((40.0 - base_gib) / gib_per_r)
    assert r_max == 31
    assert base_gib + 31 * gib_per_r <= 40.0
    assert base_gib + 32 * gib_per_r > 40.0

    # Traps:
    trap_no_dq = static_memory_qlora_gib(s70["n_lin"], s70["n_emb_norm"], p70_r16, double_quant=False)
    trap_all_nf4 = (s70["psi"] * (b_dq / 8.0) + 16.0 * p70_r16) / GIB
    trap_no_opt = base_gib + (2.0 * p70_r16) / GIB
    trap_raw4 = (s70["n_lin"] * 0.5 + s70["n_emb_norm"] * 2.0 + 16.0 * p70_r16) / GIB
    assert abs(trap_no_dq - 39.9477691650) < 1e-7
    assert abs(trap_all_nf4 - 36.2311634440) < 1e-7
    assert abs(trap_no_opt - 34.2748565674) < 1e-7
    assert abs(trap_raw4 - 35.9633941650) < 1e-7

    return total_r16_gib


def verify_ex_03() -> None:
    """Ex. 3 (diagnosis/claim_eval): A=0,B=0 vs. A=0,B~N(0,sigma^2) sob AdamW."""
    torch.manual_seed(123)
    x = torch.randn(4, 8, dtype=torch.float64)
    W0 = torch.randn(8, 6, dtype=torch.float64)
    target = torch.randn(4, 6, dtype=torch.float64)

    # Caso (I): A = 0, B = 0 -> travado em zero mesmo sob AdamW
    A1 = nn.Parameter(torch.zeros(8, 2, dtype=torch.float64))
    B1 = nn.Parameter(torch.zeros(2, 6, dtype=torch.float64))
    opt1 = torch.optim.AdamW([A1, B1], lr=1e-2, weight_decay=0.01)
    for _ in range(5):
        opt1.zero_grad()
        loss = F.mse_loss(x @ W0 + 2.0 * ((x @ A1) @ B1), target)
        loss.backward()
        opt1.step()
    assert A1.abs().max().item() == 0.0 and B1.abs().max().item() == 0.0

    # Caso (II): A = 0, B ~ N(0, sigma^2) -> Delta W = 0 em t=0, mas aprende normalmente
    A2 = nn.Parameter(torch.zeros(8, 2, dtype=torch.float64))
    B2 = nn.Parameter(torch.randn(2, 6, dtype=torch.float64) * 0.5)
    assert ((x @ A2) @ B2).abs().max().item() == 0.0
    opt2 = torch.optim.AdamW([A2, B2], lr=1e-2, weight_decay=0.0)
    loss0 = F.mse_loss(x @ W0 + 2.0 * ((x @ A2) @ B2), target)
    loss0.backward()
    assert A2.grad is not None and A2.grad.abs().max().item() > 1e-3
    assert B2.grad is not None and B2.grad.abs().max().item() == 0.0
    opt2.step()
    # Passo 1: agora B2 também recebe gradiente não nulo e a perda cai
    opt2.zero_grad()
    loss1 = F.mse_loss(x @ W0 + 2.0 * ((x @ A2) @ B2), target)
    loss1.backward()
    assert B2.grad is not None and B2.grad.abs().max().item() > 1e-4
    assert loss1.item() < loss0.item()


def verify_ex_04() -> float:
    """Ex. 4 (application/critique): Bug de normalização .mean() sobre T em máscara SFT."""
    T = 100
    m_A, m_B = 20, 80
    nll_resp = 2.0

    # Em L_hat = (1/T) sum m_t l_t, cada token de resposta pesa 1/T = 1/100 em ambos,
    # mas na média correta por exemplo L_SFT = (1/sum m_t) sum m_t l_t, cada token de A pesa 1/20
    # e cada token de B pesa 1/80 (razão 4x); sob L_hat, o gradiente do Exemplo A é atenuado em 5x
    # (1/100 vs 1/20), enquanto o de B é atenuado em 1.25x (1/100 vs 1/80) -> distorção relativa de 4x!
    atten_A = m_A / T   # 0.2 -> 5x menor que o correto 1/20
    atten_B = m_B / T   # 0.8 -> 1.25x menor que o correto 1/80
    assert abs((atten_B / atten_A) - 4.0) < 1e-12

    l_wrong_A = (m_A * nll_resp) / T
    l_wrong_B = (m_B * nll_resp) / T
    ppl_wrong_A = math.exp(l_wrong_A)
    ppl_wrong_B = math.exp(l_wrong_B)
    ppl_true = math.exp(nll_resp)
    assert abs(l_wrong_A - 0.4) < 1e-12
    assert abs(l_wrong_B - 1.6) < 1e-12
    assert abs(ppl_wrong_A - 1.4918246976) < 1e-8
    assert abs(ppl_wrong_B - 4.9530324244) < 1e-8
    assert abs(ppl_true - 7.3890560989) < 1e-8

    return ppl_wrong_A


def verify_ex_05() -> float:
    """Ex. 5 (interleaved/synthesis cap01+cap07+cap09+cap12): r*, economia DQ em MiB e FLOPs."""
    s7 = count_lumen_params(**LUMEN_7B)
    lora_per_r = count_lora_params(32, 4096, 32, 8, 11008, 1, "all7")
    assert lora_per_r == 2_301_952

    # (a) Posto crítico r* onde Psi_LoRA = Psi_lin
    r_star = s7["n_lin"] / lora_per_r
    assert abs(r_star - 2463.4306049822) < 1e-6
    assert r_star / 16.0 > 150.0

    # (b) Economia de memória da dupla quantização (B1=64, B2=256) sobre quantização em bloco simples
    save_bits = qlora_bits_per_weight(64, 256, False) - qlora_bits_per_weight(64, 256, True)
    save_bytes = s7["n_lin"] * (save_bits / 8.0)
    save_mib = save_bytes / MIB
    save_gib = save_bytes / GIB
    assert abs(save_bits - 0.373046875) < 1e-12
    assert abs(save_mib - 252.1796875) < 1e-10
    assert abs(save_gib - 0.2462692261) < 1e-8

    # (c) Razão de FLOPs SFT (100M tokens) vs. Chinchilla (20 * Psi_lin) e economia de ~1/3 no backward LoRA
    d_sft = 1e8
    d_pre = 20.0 * s7["n_lin"]
    c_sft_full = 6.0 * s7["n_lin"] * d_sft
    c_pre = 6.0 * s7["n_lin"] * d_pre
    ratio_pct = (c_sft_full / c_pre) * 100.0
    assert abs(ratio_pct - 0.0881725514) < 1e-6  # ~0.088% (< 0.1%!)
    # LoRA elimina gradiente de peso W0 (2ND) e retém forward (2ND) + gradiente de entrada dX (2ND) = 4ND
    psi_lora_16 = lora_per_r * 16
    c_sft_lora = (4.0 * s7["n_lin"] + 6.0 * psi_lora_16) * d_sft
    savings_flops_pct = (1.0 - c_sft_lora / c_sft_full) * 100.0
    assert abs(savings_flops_pct - 32.6838176) < 1e-4

    # Traps para (b):
    trap_all_psi = (s7["psi"] * (save_bits / 8.0)) / MIB
    trap_mb_dec = save_bytes / 1e6
    trap_no_c1 = (s7["n_lin"] * ((32.0 / 64.0 - 8.0 / 64.0) / 8.0)) / MIB
    assert abs(trap_all_psi - 264.1290273666) < 1e-7
    assert abs(trap_mb_dec - 264.429568) < 1e-6
    assert abs(trap_no_c1 - 253.5) < 1e-12

    return save_mib


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap12.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (tol <= 1e-9)."""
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
    chk1 = verify_section_1_sft_mask_and_checkpoint()
    verify_section_2_lora_gradients_and_merge()
    verify_section_3_qlora_and_table()
    verify_worked_example()
    verify_codewalk_lora_sft()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    verify_ex_03()
    ex04 = verify_ex_04()
    ex05 = verify_ex_05()

    computed = {
        "cap12-chk-mascara-sft": chk1,
        "cap12-ex-01": ex01,
        "cap12-ex-02": ex02,
        "cap12-ex-04": ex04,
        "cap12-ex-05": ex05,
    }
    validate_env_numeric_checks(computed)
    print("cap12_verify.py: todas as verificacoes passaram com sucesso.")
    for k, v in computed.items():
        print(f"  {k}: {v:.10f}")


if __name__ == "__main__":
    main()
