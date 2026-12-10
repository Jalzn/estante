from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Constantes do Prisma-8B e formulas fechadas do cap12
# ============================================================================

GIB = float(2 ** 30)
MIB = float(2 ** 20)

# Prisma-8B (consistente com cap09 e cap10)
LLM_LAYERS = 32
LLM_D = 4096
LLM_D_KV = 1024          # n_kv = 8, d_k = 128
LLM_D_FF = 14336         # SwiGLU: gate, up, down
PSI_LLM = 8_000_000_000

VIT_LAYERS = 27
VIT_D = 1152
VIT_D_FF = 4304          # FFN GELU: fc1, fc2
PSI_VIT = 400_000_000

PSI_PROJ = 4 * VIT_D * LLM_D + LLM_D * LLM_D  # PatchMerger 2x2: 35_651_584


def lora_params_linear(d_in: int, d_out: int, rank: int) -> int:
    """Numero de parametros treinaveis de um adaptador LoRA (A e B) em W0 in R^{d_out x d_in}."""
    return rank * (d_in + d_out)


def lora_llm_params(rank: int, target: str = "all", layers: int = LLM_LAYERS) -> int:
    """Contagem exata de parametros LoRA no LLM 8B (GQA + SwiGLU)."""
    q_o = 2 * lora_params_linear(LLM_D, LLM_D, rank)
    k_v = 2 * lora_params_linear(LLM_D, LLM_D_KV, rank)
    q_v = lora_params_linear(LLM_D, LLM_D, rank) + lora_params_linear(LLM_D, LLM_D_KV, rank)
    ffn = 3 * lora_params_linear(LLM_D, LLM_D_FF, rank)
    if target == "qv":
        per_layer = q_v
    elif target == "attn":
        per_layer = q_o + k_v
    elif target == "ffn":
        per_layer = ffn
    elif target == "all":
        per_layer = q_o + k_v + ffn
    else:
        raise ValueError(f"Alvo desconhecido: {target}")
    return layers * per_layer


def lora_vit_params(rank: int, layers: int = VIT_LAYERS) -> int:
    """Contagem exata de parametros LoRA em 6 lineares (Q,K,V,O + fc1,fc2) por camada do ViT."""
    attn = 4 * lora_params_linear(VIT_D, VIT_D, rank)
    ffn = 2 * lora_params_linear(VIT_D, VIT_D_FF, rank)
    return layers * (attn + ffn)


def adamw_mixed_precision_bytes(n_trainable: int, n_frozen: int) -> int:
    """Equacao (9.2): 16 * Psi_tr + 2 * Psi_cong bytes em BF16 + copia mestra FP32."""
    return 16 * n_trainable + 2 * n_frozen


def token_vs_sample_weights(lengths: list[int]) -> tuple[list[float], list[float], list[float]]:
    """Retorna pesos por amostra sob media por token, pesos por amostra uniformes,
    e peso por token individual sob media por amostra."""
    total_tok = float(sum(lengths))
    n = len(lengths)
    w_sample_under_tok = [L / total_tok for L in lengths]
    w_sample_under_samp = [1.0 / n for _ in lengths]
    w_per_tok_under_samp = [1.0 / (n * L) for L in lengths]
    return w_sample_under_tok, w_sample_under_samp, w_per_tok_under_samp


def mixture_token_shares(sample_fracs: list[float], mean_lengths: list[float]) -> list[float]:
    """Equacao (12.4): participacao efetiva de cada familia sob ponderacao por token."""
    weighted = [f * L for f, L in zip(sample_fracs, mean_lengths)]
    total = sum(weighted)
    return [w / total for w in weighted]


# ============================================================================
# 2. Implementacao executavel do codewalk (LoRALinear + mascara multi-turno)
# ============================================================================

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / float(r)
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        return out + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale

    @torch.no_grad()
    def merge_weights(self) -> None:
        if not self.merged:
            self.base.weight.add_((self.lora_b @ self.lora_a) * self.scale)
            self.merged = True
            self.lora_a.requires_grad_(False)
            self.lora_b.requires_grad_(False)


def build_multiturn_loss_mask(
    turns: list[tuple[str, list[int]]],
    img_token_id: int,
    n_vis_tokens: int,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids_out: list[int] = []
    labels_out: list[int] = []
    vis_mask: list[bool] = []
    for role, tok_ids in turns:
        for tid in tok_ids:
            if tid == img_token_id:
                ids_out.extend([img_token_id] * n_vis_tokens)
                labels_out.extend([ignore_index] * n_vis_tokens)
                vis_mask.extend([True] * n_vis_tokens)
            else:
                ids_out.append(tid)
                labels_out.append(tid if role == "assistant" else ignore_index)
                vis_mask.append(False)
    return (
        torch.tensor(ids_out, dtype=torch.long),
        torch.tensor(labels_out, dtype=torch.long),
        torch.tensor(vis_mask, dtype=torch.bool),
    )


def verify_codewalk() -> dict[str, float]:
    """Executa exatamente a logica do codewalk cap12-code-lora-mascara-sft."""
    torch.manual_seed(12)
    base = nn.Linear(128, 128, bias=True)
    w0_snapshot = base.weight.detach().clone()
    lora = LoRALinear(base, r=8, alpha=16.0)
    x = torch.randn(2, 8, 128) * 0.5

    # Passo 0: B = 0 garante identidade exata
    y_init = lora(x)
    y_base = base(x)
    err_init = float((y_init - y_base).abs().max().item())
    assert err_init < 1e-6

    # 1 passo de gradiente atualiza apenas lora_a e lora_b
    target = torch.randn_like(y_init)
    opt = torch.optim.AdamW([p for p in lora.parameters() if p.requires_grad], lr=5e-3)
    loss = F.mse_loss(lora(x), target)
    loss.backward()
    opt.step()
    assert torch.equal(lora.base.weight.detach(), w0_snapshot)
    assert lora.lora_b.detach().abs().max().item() > 0.0

    # Fusao exata: output apos merge_weights() coincide em < 1e-6
    y_before = lora(x).detach()
    lora.merge_weights()
    y_merged = lora(x).detach()
    err_merge = float((y_before - y_merged).abs().max().item())
    assert torch.allclose(y_before, y_merged, atol=1e-6, rtol=0.0)

    # Conversa multi-turno com 2 imagens (IMG_ID = 0, EOS_ID = 2, n_vis = 4)
    IMG_ID, EOS_ID = 0, 2
    turns = [
        ("system", [10, 11]),
        ("user", [IMG_ID, 20, 21, 22]),
        ("assistant", [30, 31, EOS_ID]),
        ("user", [IMG_ID, 40, 41]),
        ("assistant", [50, 51, 52, 53, EOS_ID]),
    ]
    seq_ids, labels, is_vis = build_multiturn_loss_mask(turns, img_token_id=IMG_ID, n_vis_tokens=4)
    assert len(seq_ids) == 2 + (4 + 3) + 3 + (4 + 2) + 5 == 23
    assert int(is_vis.sum().item()) == 8
    assert bool((labels[is_vis] == -100).all().item())
    assert int((labels != -100).sum().item()) == 8  # 3 + 5 tokens do assistente (incl. EOS)
    assert labels[11].item() == EOS_ID and labels[-1].item() == EOS_ID

    # Ponderacao por token vs. por amostra (curta L1=2 vs. longa L2=250)
    per_tok_short = torch.tensor([2.0, 2.0])         # media 2.0
    per_tok_long = torch.full((250,), 0.4)           # media 0.4
    loss_tok = float(torch.cat([per_tok_short, per_tok_long]).mean().item())
    loss_samp = float(0.5 * (per_tok_short.mean() + per_tok_long.mean()).item())
    assert math.isclose(loss_tok, (4.0 + 100.0) / 252.0, rel_tol=1e-6)
    assert math.isclose(loss_samp, 1.2, rel_tol=1e-6)

    return {
        "err_init": err_init,
        "err_merge": err_merge,
        "seq_len": float(len(seq_ids)),
        "active_tokens": float(int((labels != -100).sum().item())),
        "loss_tok": loss_tok,
        "loss_samp": loss_samp,
    }


# ============================================================================
# 3. Verificacoes de formulas, tabelas, checkpoints, worked example e exs
# ============================================================================

def verify_sections_and_checkpoints() -> None:
    """Valida todas as contas das secoes 1-3 e checkpoints 1-2."""
    assert PSI_PROJ == 35_651_584

    # Secao 1: par curto L1=2 vs longo L2=250
    w_tok, w_samp, w_per_tok = token_vs_sample_weights([2, 250])
    assert math.isclose(w_tok[0], 2.0 / 252.0, rel_tol=1e-12)
    assert math.isclose(w_tok[1], 250.0 / 252.0, rel_tol=1e-12)
    assert math.isclose(w_tok[0] * 100.0, 0.79365, abs_tol=1e-4)
    assert math.isclose(w_tok[1] * 100.0, 99.20635, abs_tol=1e-4)
    assert math.isclose(w_tok[1] / w_tok[0], 125.0, rel_tol=1e-12)
    assert math.isclose(w_per_tok[0], 0.25, rel_tol=1e-12)
    assert math.isclose(w_per_tok[1], 0.002, rel_tol=1e-12)
    assert math.isclose(w_per_tok[0] / w_per_tok[1], 125.0, rel_tol=1e-12)

    # Checkpoint 1: L1=4 vs L2=196
    w_tok_c1, _, w_pt_c1 = token_vs_sample_weights([4, 196])
    assert math.isclose(w_tok_c1[0] * 100.0, 2.0, rel_tol=1e-12)
    assert math.isclose(w_tok_c1[1] * 100.0, 98.0, rel_tol=1e-12)
    assert math.isclose(w_tok_c1[1] / w_tok_c1[0], 49.0, rel_tol=1e-12)
    assert math.isclose(w_pt_c1[0] / w_pt_c1[1], 49.0, rel_tol=1e-12)

    # Secao 2: tabela comparativa de regimes LoRA (r = 16) no Prisma-8B
    p_qv = lora_llm_params(16, "qv")
    p_attn = lora_llm_params(16, "attn")
    p_ffn = lora_llm_params(16, "ffn")
    p_all = lora_llm_params(16, "all")
    p_vit_top9 = lora_vit_params(16, layers=9)
    p_vit_all = lora_vit_params(16, layers=27)

    assert p_qv == 6_815_744
    assert p_attn == 13_631_488
    assert p_ffn == 28_311_552
    assert p_all == 41_943_040 == 40 * (2 ** 20)
    assert p_vit_top9 == 2_898_432
    assert p_vit_all == 8_695_296

    # Memorias na tabela de regimes (r=16)
    m_qv_only = adamw_mixed_precision_bytes(p_qv, PSI_VIT + PSI_PROJ + PSI_LLM) / GIB
    m_llm_proj = adamw_mixed_precision_bytes(p_all + PSI_PROJ, PSI_VIT + PSI_LLM) / GIB
    m_llm_proj_vit9 = adamw_mixed_precision_bytes(p_all + PSI_PROJ + p_vit_top9, PSI_VIT + PSI_LLM) / GIB
    m_llm_proj_vit_lora27 = adamw_mixed_precision_bytes(p_all + PSI_PROJ + p_vit_all, PSI_VIT + PSI_LLM) / GIB
    m_llm_proj_vit_full = adamw_mixed_precision_bytes(p_all + PSI_PROJ + PSI_VIT, PSI_LLM) / GIB
    m_full_sft = adamw_mixed_precision_bytes(PSI_VIT + PSI_PROJ + PSI_LLM, 0) / GIB

    assert math.isclose(m_qv_only, 15.814189, abs_tol=1e-4)
    assert math.isclose(m_llm_proj, 16.802469, abs_tol=1e-4)
    assert math.isclose(m_llm_proj_vit9, 16.845660, abs_tol=1e-4)
    assert math.isclose((16 * p_vit_top9) / MIB, 44.2265625, abs_tol=1e-4)
    assert math.isclose(m_llm_proj_vit_lora27, 16.932042, abs_tol=1e-4)
    assert math.isclose((16 * p_vit_all) / MIB, 132.6796875, abs_tol=1e-4)
    assert math.isclose(m_llm_proj_vit_full, 22.017876, abs_tol=1e-4)
    assert math.isclose(m_full_sft, 125.700994, abs_tol=1e-4)

    # Secao 3: exemplo ilustrativo VQA curto (40%, L=4) vs descricao densa (20%, L=200)
    assert math.isclose((0.20 * 200.0) / (0.40 * 4.0), 25.0, rel_tol=1e-12)


def verify_chart_memoria_lora() -> None:
    """Valida todos os pontos do grafico cap12-chart-memoria-lora (GiB, escala log)."""
    ranks = [4, 8, 16, 32, 64, 128]
    full_sft_gib = adamw_mixed_precision_bytes(PSI_VIT + PSI_PROJ + PSI_LLM, 0) / GIB
    expected_full = [125.70, 125.70, 125.70, 125.70, 125.70, 125.70]
    expected_vit_full = [21.55, 21.71, 22.02, 22.64, 23.89, 26.39]
    expected_vit_frozen = [16.33, 16.49, 16.80, 17.43, 18.68, 21.18]

    for r, t_full, t_vf, t_vc in zip(ranks, expected_full, expected_vit_full, expected_vit_frozen):
        p_llm = lora_llm_params(r, "all")
        m_vf = adamw_mixed_precision_bytes(p_llm + PSI_PROJ + PSI_VIT, PSI_LLM) / GIB
        m_vc = adamw_mixed_precision_bytes(p_llm + PSI_PROJ, PSI_VIT + PSI_LLM) / GIB
        assert full_sft_gib > 0.0 and m_vf > 0.0 and m_vc > 0.0
        assert math.isclose(full_sft_gib, t_full, abs_tol=0.01)
        assert math.isclose(m_vf, t_vf, abs_tol=0.01), f"r={r}: {m_vf:.4f} vs {t_vf}"
        assert math.isclose(m_vc, t_vc, abs_tol=0.01), f"r={r}: {m_vc:.4f} vs {t_vc}"


def verify_worked_example() -> None:
    """Valida Exemplo 12.1: Full SFT vs LoRA LLM+conector vs LoRA+ViT completo no Prisma-8B (r=16)."""
    r = 16
    p_llm_lora = lora_llm_params(r, "all")
    assert p_llm_lora == 41_943_040
    assert p_llm_lora == 32 * 81_920 * 16

    # Cenario 1: Full SFT
    psi_tot = PSI_VIT + PSI_PROJ + PSI_LLM
    assert psi_tot == 8_435_651_584
    bytes_full = adamw_mixed_precision_bytes(psi_tot, 0)
    gib_full = bytes_full / GIB
    assert bytes_full == 134_970_425_344
    assert math.isclose(gib_full, 125.700994, abs_tol=1e-4)

    # Cenario 2: LoRA atencao+FFN no LLM (r=16) + conector pleno (ViT congelado)
    tr_2 = p_llm_lora + PSI_PROJ
    cong_2 = PSI_VIT + PSI_LLM
    assert tr_2 == 77_594_624
    assert cong_2 == 8_400_000_000
    bytes_2 = adamw_mixed_precision_bytes(tr_2, cong_2)
    gib_2 = bytes_2 / GIB
    assert bytes_2 == 18_041_513_984
    assert math.isclose(gib_2, 16.802469, abs_tol=1e-4)
    assert math.isclose(100.0 * tr_2 / psi_tot, 0.91984, abs_tol=1e-4)
    assert math.isclose(gib_full / gib_2, 7.48110, abs_tol=1e-4)

    # Cenario 3: LoRA atencao+FFN no LLM (r=16) + conector pleno + ViT completo descongelado
    tr_3 = p_llm_lora + PSI_PROJ + PSI_VIT
    cong_3 = PSI_LLM
    assert tr_3 == 477_594_624
    assert cong_3 == 8_000_000_000
    bytes_3 = adamw_mixed_precision_bytes(tr_3, cong_3)
    gib_3 = bytes_3 / GIB
    assert bytes_3 == 23_641_513_984
    assert math.isclose(gib_3, 22.017876, abs_tol=1e-4)
    assert math.isclose(gib_3 - gib_2, (14 * PSI_VIT) / GIB, rel_tol=1e-12)
    assert math.isclose(gib_full / gib_3, 5.70904, abs_tol=1e-4)

    # Comparacao adicional no passo 3: LoRA (r=16) em todas as 27 camadas do ViT
    p_vit_lora = lora_vit_params(r, layers=27)
    assert p_vit_lora == 8_695_296
    gib_3_vit_lora = adamw_mixed_precision_bytes(p_llm_lora + PSI_PROJ + p_vit_lora, PSI_VIT + PSI_LLM) / GIB
    assert math.isclose(gib_3_vit_lora, 16.932042, abs_tol=1e-4)


def verify_ex_01() -> float:
    """Valida cap12-ex-01: parametros LoRA em Q,V (r=32) sob GQA vs todas as 7 lineares (r=8)."""
    p_qv_r32 = lora_llm_params(32, "qv")
    assert p_qv_r32 == 13_631_488
    val_m = p_qv_r32 / 1e6
    assert math.isclose(val_m, 13.631488, abs_tol=1e-6)

    # Parte (b): todas as 7 lineares com r=8
    p_all_r8 = lora_llm_params(8, "all")
    assert p_all_r8 == 20_971_520
    ratio = p_qv_r32 / float(p_all_r8)
    assert math.isclose(ratio, 0.65, rel_tol=1e-12)

    # Traps verificados
    trap_mha = (LLM_LAYERS * 2 * lora_params_linear(LLM_D, LLM_D, 32)) / 1e6
    trap_r16 = lora_llm_params(16, "qv") / 1e6
    trap_attn_all = lora_llm_params(32, "attn") / 1e6
    trap_one_layer = (lora_llm_params(32, "qv", layers=1)) / 1e6
    assert math.isclose(trap_mha, 16.777216, abs_tol=1e-5)
    assert math.isclose(trap_r16, 6.815744, abs_tol=1e-5)
    assert math.isclose(trap_attn_all, 27.262976, abs_tol=1e-5)
    assert math.isclose(trap_one_layer, 0.425984, abs_tol=1e-5)
    return val_m


def verify_ex_02() -> float:
    """Valida cap12-ex-02: memoria AdamW (LoRA LLM r=32 + conector + LoRA ViT top-12 r=32) e fracao de perda."""
    p_llm = lora_llm_params(32, "all")
    p_vit_12 = lora_vit_params(32, layers=12)
    assert p_llm == 83_886_080
    assert p_vit_12 == 7_729_152

    psi_tr = p_llm + PSI_PROJ + p_vit_12
    psi_cong = PSI_VIT + PSI_LLM
    assert psi_tr == 127_266_816
    assert psi_cong == 8_400_000_000

    total_bytes = adamw_mixed_precision_bytes(psi_tr, psi_cong)
    assert total_bytes == 18_836_269_056
    total_gib = total_bytes / GIB
    assert math.isclose(total_gib, 17.542644, abs_tol=1e-5)

    # Parte (b): 2 imagens (256 cada) + 48 usuario + 140 assistente = 700 tokens
    t_tot = 2 * 256 + 48 + 140
    assert t_tot == 700
    frac_sup = 140.0 / float(t_tot)
    assert math.isclose(frac_sup, 0.20, rel_tol=1e-12)

    # Traps verificados
    trap_decimal_gb = total_bytes / 1e9
    trap_no_frozen = (16 * psi_tr) / GIB
    trap_frozen_proj = adamw_mixed_precision_bytes(p_llm + p_vit_12, PSI_VIT + PSI_PROJ + PSI_LLM) / GIB
    trap_no_vit_lora = adamw_mixed_precision_bytes(p_llm + PSI_PROJ, PSI_VIT + PSI_LLM) / GIB
    assert math.isclose(trap_decimal_gb, 18.836269, abs_tol=1e-4)
    assert math.isclose(trap_no_frozen, 1.896423, abs_tol=1e-4)
    assert math.isclose(trap_frozen_proj, 17.077800, abs_tol=1e-4)
    assert math.isclose(trap_no_vit_lora, 17.427471, abs_tol=1e-4)
    return total_gib


def verify_ex_03() -> None:
    """Valida cap12-ex-03: avaliacao de teses (ponderacao por token e latencia de fusao LoRA)."""
    # (a) L1=2 vs L2=250 sob ponderacao por token
    w_tok, _, _ = token_vs_sample_weights([2, 250])
    assert math.isclose(w_tok[1] / w_tok[0], 125.0, rel_tol=1e-12)

    # (b) Fusao exata zera overhead computacional para adaptador unico
    torch.manual_seed(3)
    lin = nn.Linear(64, 64, bias=False)
    mod = LoRALinear(lin, r=8, alpha=16.0)
    with torch.no_grad():
        mod.lora_b.normal_(std=0.05)
    x = torch.randn(2, 5, 64)
    y_unmerged = mod(x).detach()
    mod.merge_weights()
    y_merged = mod(x).detach()
    assert torch.allclose(y_unmerged, y_merged, atol=1e-6)


def verify_ex_04() -> None:
    """Valida cap12-ex-04: cadeia de variacao da mistura SFT (4 familias)."""
    fracs = [0.40, 0.20, 0.25, 0.15]
    lengths = [4.0, 200.0, 40.0, 160.0]
    mean_total = sum(f * L for f, L in zip(fracs, lengths))
    assert math.isclose(mean_total, 75.6, rel_tol=1e-12)

    shares = mixture_token_shares(fracs, lengths)
    assert math.isclose(shares[0] * 100.0, 2.11640, abs_tol=1e-4)   # VQA curto
    assert math.isclose(shares[1] * 100.0, 52.91005, abs_tol=1e-4)  # Descricao densa
    assert math.isclose(shares[2] * 100.0, 13.22751, abs_tol=1e-4)  # OCR/docs
    assert math.isclose(shares[3] * 100.0, 31.74603, abs_tol=1e-4)  # Texto puro

    # (b) Fator de amplificacao por token sob ponderacao por amostra: 200 / 4 = 50x
    assert math.isclose(200.0 / 4.0, 50.0, rel_tol=1e-12)


def verify_ex_05() -> None:
    """Valida cap12-ex-05: dois bugs silenciosos (B != 0 na inicializacao e EOS mascarado)."""
    torch.manual_seed(5)
    base = nn.Linear(32, 32, bias=False)
    x = torch.randn(2, 6, 32)
    y_base = base(x)

    # Bug 1: inicializar A e B com normal(0, 0.02) quebra identidade no passo 0
    a_bug = torch.randn(8, 32) * 0.02
    b_bug = torch.randn(32, 8) * 0.02
    y_bug = y_base + F.linear(F.linear(x, a_bug), b_bug) * 2.0
    assert float((y_bug - y_base).abs().max().item()) > 1e-3

    # Correcao 1: B = 0 preserva identidade exata
    b_fix = torch.zeros(32, 8)
    y_fix = y_base + F.linear(F.linear(x, a_bug), b_fix) * 2.0
    assert float((y_fix - y_base).abs().max().item()) == 0.0

    # Bug 2: fatiar resp[:-1] exclui EOS (id=2) da perda
    eos_id = 2
    resp = [30, 31, 32, eos_id]
    labels_bug = [tid for tid in resp[:-1]] + [-100]
    labels_fix = list(resp)
    assert eos_id not in labels_bug
    assert labels_fix[-1] == eos_id


def _intervals_disjoint(a_val: float, a_tol: float, b_val: float, b_tol: float) -> bool:
    return abs(a_val - b_val) > (a_tol + b_tol)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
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


def main() -> None:
    verify_sections_and_checkpoints()
    verify_chart_memoria_lora()
    verify_worked_example()
    cw = verify_codewalk()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    local_checks = [
        {
            "blockId": "cap12-ex-01",
            "expected": 13.63,
            "tol_abs": 0.03,
            "traps": [
                {"value": 16.78, "tol_abs": 0.05},
                {"value": 6.82, "tol_abs": 0.03},
                {"value": 27.26, "tol_abs": 0.05},
                {"value": 0.43, "tol_abs": 0.03},
            ],
        },
        {
            "blockId": "cap12-ex-02",
            "expected": 17.54,
            "tol_abs": 0.04,
            "traps": [
                {"value": 18.84, "tol_abs": 0.04},
                {"value": 1.90, "tol_abs": 0.04},
                {"value": 17.08, "tol_abs": 0.04},
                {"value": 17.43, "tol_abs": 0.03},
            ],
        },
    ]
    computed = {
        "cap12-ex-01": ex01_val,
        "cap12-ex-02": ex02_val,
    }
    if not os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON"):
        os.environ["ESTANTE_NUMERIC_CHECKS_JSON"] = json.dumps(local_checks)
    validate_env_numeric_checks(computed)
    print(
        f"cap12_verify.py: OK | err_init={cw['err_init']:.2e} | err_merge={cw['err_merge']:.2e} | "
        f"seq_len={int(cw['seq_len'])} | active={int(cw['active_tokens'])} | "
        f"loss_tok={cw['loss_tok']:.4f} vs loss_samp={cw['loss_samp']:.4f} | "
        f"ex01={ex01_val:.2f}M | ex02={ex02_val:.2f}GiB"
    )


if __name__ == "__main__":
    main()
