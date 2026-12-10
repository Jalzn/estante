from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def vit_layer_flops(n_tokens: int, d_v: int) -> int:
    """FLOPs exatos de uma camada ViT padrão (projeções QKVO + MLP 4x + atenção)."""
    linear_flops = 24 * n_tokens * d_v * d_v
    attn_flops = 4 * n_tokens * n_tokens * d_v
    return linear_flops + attn_flops


def register_overhead_exact(n_base: int, r_reg: int, d_v: int) -> float:
    """Fórmula fechada da Proposição 3.1 para acréscimo relativo de FLOPs com register tokens."""
    num = r_reg * (6 * d_v + 2 * n_base + r_reg)
    den = n_base * (6 * d_v + n_base)
    return num / den


def assert_disjoint_intervals(
    expected: float,
    exp_tol: float,
    traps: List[Tuple[float, float]],
    label: str,
) -> None:
    """Garante disjunção estrita entre o intervalo de expected e todos os traps."""
    intervals: List[Tuple[str, float, float]] = [
        ("expected", expected - exp_tol, expected + exp_tol)
    ]
    for idx, (val, tol) in enumerate(traps, start=1):
        intervals.append((f"trap_{idx}", val - tol, val + tol))

    for i in range(len(intervals)):
        name_a, lo_a, hi_a = intervals[i]
        for j in range(i + 1, len(intervals)):
            name_b, lo_b, hi_b = intervals[j]
            assert hi_a < lo_b or hi_b < lo_a, (
                f"{label}: intervalos sobrepostos entre {name_a} [{lo_a}, {hi_a}] "
                f"e {name_b} [{lo_b}, {hi_b}]"
            )


def verify_chart_mae_flops() -> Dict[str, List[float]]:
    """Verifica as curvas do gráfico cap03-chart-mae-flops (ViT-L/14, N_v=576, d_v=1024)."""
    n_v = 576
    d_v = 1024
    mask_ratios = [0.0, 0.25, 0.50, 0.75, 0.90]
    full_flops = vit_layer_flops(n_v, d_v)

    attn_pct: List[float] = []
    total_pct: List[float] = []
    linear_pct: List[float] = []

    for m in mask_ratios:
        keep = 1.0 - m
        # Para m=0.90, usamos exatamente keep*n_v como float na curva teórica contínua
        n_vis_exact = keep * n_v
        lin_ratio = keep * 100.0
        attn_ratio = (keep ** 2) * 100.0
        tot_flops = 24.0 * n_vis_exact * d_v * d_v + 4.0 * (n_vis_exact ** 2) * d_v
        tot_ratio = (tot_flops / full_flops) * 100.0

        linear_pct.append(round(lin_ratio, 2))
        attn_pct.append(round(attn_ratio, 2))
        total_pct.append(round(tot_ratio, 2))

    assert linear_pct == [100.0, 75.0, 50.0, 25.0, 10.0], linear_pct
    assert attn_pct == [100.0, 56.25, 25.0, 6.25, 1.0], attn_pct
    assert total_pct == [100.0, 73.39, 47.86, 23.39, 9.23], total_pct

    return {
        "linear_pct": linear_pct,
        "total_pct": total_pct,
        "attn_pct": attn_pct,
    }


def verify_worked_example() -> None:
    """Verifica todos os cálculos do Exemplo 3.1 (MAE m=75% e register tokens R_reg=4)."""
    # Parte A: MAE com m=75%
    # Caso 1: ViT-B/16 (224x224 -> N_v=196, d_v=768)
    n_v_b = 196
    n_vis_b = int(round(0.25 * n_v_b))
    d_v_b = 768
    assert n_vis_b == 49

    flops_b_full = vit_layer_flops(n_v_b, d_v_b)
    flops_b_vis = vit_layer_flops(n_vis_b, d_v_b)
    speedup_b = flops_b_full / flops_b_vis
    assert flops_b_full == 2_892_546_048
    assert flops_b_vis == 701_008_896
    assert abs(speedup_b - (4.0 * 4804.0 / 4657.0)) < 1e-12
    assert abs(speedup_b - 4.126261541765085) < 1e-12

    # Caso 2: ViT-L/14 (336x336 -> N_v=576, d_v=1024)
    n_v_l = 576
    n_vis_l = int(round(0.25 * n_v_l))
    d_v_l = 1024
    assert n_vis_l == 144

    flops_l_full = vit_layer_flops(n_v_l, d_v_l)
    flops_l_vis = vit_layer_flops(n_vis_l, d_v_l)
    speedup_l = flops_l_full / flops_l_vis
    assert flops_l_full == 15_854_469_120
    assert flops_l_vis == 3_708_813_312
    assert abs(speedup_l - (4.0 * 6720.0 / 6288.0)) < 1e-12
    assert abs(speedup_l - 4.274809160305344) < 1e-12

    # Redução dos pares de atenção é exatamente 16x
    assert (n_v_b ** 2) / (n_vis_b ** 2) == 16.0
    assert (n_v_l ** 2) / (n_vis_l ** 2) == 16.0

    # Parte B: Register tokens R_reg=4 em ViT-L/14 (d_v=1024) com [CLS]
    r_reg = 4
    # 224x224 -> N_v=256, N_0=257 -> N_reg=261
    n0_256 = 256 + 1
    delta_256_direct = vit_layer_flops(n0_256 + r_reg, d_v_l) / vit_layer_flops(n0_256, d_v_l) - 1.0
    delta_256_prop = register_overhead_exact(n0_256, r_reg, d_v_l)
    assert abs(delta_256_direct - delta_256_prop) < 1e-15
    assert abs(delta_256_prop * 100.0 - 1.6198830800391718) < 1e-12
    attn_inc_256 = ((n0_256 + r_reg) / n0_256) ** 2 - 1.0
    assert abs(attn_inc_256 * 100.0 - 3.137064906357407) < 1e-12

    # 336x336 -> N_v=576, N_0=577 -> N_reg=581
    n0_576 = 576 + 1
    delta_576_direct = vit_layer_flops(n0_576 + r_reg, d_v_l) / vit_layer_flops(n0_576, d_v_l) - 1.0
    delta_576_prop = register_overhead_exact(n0_576, r_reg, d_v_l)
    assert abs(delta_576_direct - delta_576_prop) < 1e-15
    assert abs(delta_576_prop * 100.0 - 0.7531684363425947) < 1e-12
    attn_inc_576 = ((n0_576 + r_reg) / n0_576) ** 2 - 1.0
    assert abs(attn_inc_576 * 100.0 - 1.3912876318974865) < 1e-12


def verify_checkpoint_1() -> None:
    """Verifica o Checkpoint 1: speedup MAE cresce de N_v=256 para N_v=1024 (d_v=1024, m=0.75)."""
    d_v = 1024
    s_256 = vit_layer_flops(256, d_v) / vit_layer_flops(64, d_v)
    s_1024 = vit_layer_flops(1024, d_v) / vit_layer_flops(256, d_v)
    assert abs(s_256 - 4.123711340206185) < 1e-12
    assert abs(s_1024 - 4.48) < 1e-12
    assert s_1024 > s_256


def verify_codewalk_mae_registers() -> None:
    """Espelho executável e teste de invariantes do codewalk cap03-code-mae-registers."""
    torch.manual_seed(42)

    def mae_random_mask_and_loss(
        patches: torch.Tensor,
        reconstructed: torch.Tensor,
        mask_ratio: float = 0.75,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N_v, d_v = patches.shape
        n_vis = int(round(N_v * (1.0 - mask_ratio)))
        noise = torch.rand(B, N_v, device=patches.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_keep = ids_shuffle[:, :n_vis]
        ids_mask = ids_shuffle[:, n_vis:]

        visible = torch.gather(patches, 1, ids_keep.unsqueeze(-1).expand(-1, -1, d_v))
        target_mask = torch.gather(patches, 1, ids_mask.unsqueeze(-1).expand(-1, -1, d_v))
        pred_mask = torch.gather(reconstructed, 1, ids_mask.unsqueeze(-1).expand(-1, -1, d_v))
        loss = F.mse_loss(pred_mask, target_mask)
        return visible, ids_mask, loss

    class ViTBlockWithRegisters(nn.Module):
        def __init__(self, d_v: int, n_heads: int, n_reg: int = 4) -> None:
            super().__init__()
            self.n_reg = n_reg
            self.registers = nn.Parameter(torch.randn(1, n_reg, d_v) * 0.02)
            self.norm1 = nn.LayerNorm(d_v)
            self.attn = nn.MultiheadAttention(d_v, n_heads, batch_first=True)
            self.norm2 = nn.LayerNorm(d_v)
            self.mlp = nn.Sequential(
                nn.Linear(d_v, 4 * d_v),
                nn.GELU(),
                nn.Linear(4 * d_v, d_v),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, N_v, _ = x.shape
            regs = self.registers.expand(B, -1, -1)
            seq = torch.cat([x, regs], dim=1)
            h = self.norm1(seq)
            attn_out, _ = self.attn(h, h, h, need_weights=False)
            seq = seq + attn_out
            seq = seq + self.mlp(self.norm2(seq))
            return seq[:, :N_v, :]

    B, N_v, d_v, h_v = 2, 16, 96, 4
    patches = torch.randn(B, N_v, d_v)
    recon = patches.clone()
    # Perturba apenas patches visíveis vs. mascarados para confirmar perda restrita a M
    torch.manual_seed(7)
    vis, ids_mask, loss_zero = mae_random_mask_and_loss(patches, recon, mask_ratio=0.75)
    assert vis.shape == (B, 4, d_v)
    assert ids_mask.shape == (B, 12)
    assert loss_zero.item() == 0.0

    # Verifica que perturbar os patches visíveis NÃO altera a perda MSE mascarada
    recon_pert_vis = patches.clone()
    for b in range(B):
        mask_set = set(ids_mask[b].tolist())
        for i in range(N_v):
            if i not in mask_set:
                recon_pert_vis[b, i] += 100.0
    torch.manual_seed(7)
    _, _, loss_still_zero = mae_random_mask_and_loss(patches, recon_pert_vis, mask_ratio=0.75)
    assert loss_still_zero.item() == 0.0

    block = ViTBlockWithRegisters(d_v=d_v, n_heads=h_v, n_reg=4)
    out = block(patches)
    assert out.shape == (B, N_v, d_v)

    # Verifica que register tokens afetam de fato a saída espacial (gradientes não nulos)
    out.sum().backward()
    assert block.registers.grad is not None
    assert block.registers.grad.abs().sum().item() > 0.0


def verify_ex_01() -> float:
    """Ex 1: speedup MAE exato para ViT-B/14 em 448x448 (N_v=1024, m=0.75)."""
    H, W, P, d_v = 448, 448, 14, 768
    n_v = (H // P) * (W // P)
    assert n_v == 1024
    n_vis = int(round(0.25 * n_v))
    assert n_vis == 256

    flops_full = vit_layer_flops(n_v, d_v)
    flops_vis = vit_layer_flops(n_vis, d_v)
    speedup = flops_full / flops_vis
    assert abs(speedup - (88.0 / 19.0)) < 1e-12
    expected = round(speedup, 4)
    assert expected == 4.6316

    # Traps:
    trap_attn_only = 16.0  # (1 - 0.75)^(-2)
    trap_linear_only = 4.0  # (1 - 0.75)^(-1)
    trap_inverted = round(flops_vis / flops_full, 4)  # 0.2159
    assert trap_inverted == 0.2159
    # Trap 4: usar P=16 em vez de P=14 (N_v=784, N_vis=196)
    n_v_p16 = (448 // 16) ** 2
    assert n_v_p16 == 784
    trap_p16 = round(vit_layer_flops(784, d_v) / vit_layer_flops(196, d_v), 4)
    assert trap_p16 == 4.4896

    assert_disjoint_intervals(
        expected=expected,
        exp_tol=0.01,
        traps=[
            (trap_attn_only, 0.05),
            (trap_linear_only, 0.05),
            (trap_inverted, 0.01),
            (trap_p16, 0.01),
        ],
        label="cap03-ex-01",
    )
    return expected


def verify_ex_02() -> float:
    """Ex 2: variação de overhead de R_reg=8 em 560x560 (ViT-L/14) e meia-vida EMA."""
    d_v = 1024
    r_reg = 8
    # 560 / 14 = 40 -> N_v = 1600 -> N_0 = 1601
    n_v_hi = (560 // 14) ** 2
    assert n_v_hi == 1600
    n0_hi = n_v_hi + 1

    delta_hi_pct = register_overhead_exact(n0_hi, r_reg, d_v) * 100.0
    delta_hi_direct = (
        vit_layer_flops(n0_hi + r_reg, d_v) / vit_layer_flops(n0_hi, d_v) - 1.0
    ) * 100.0
    assert abs(delta_hi_pct - delta_hi_direct) < 1e-12
    expected = round(delta_hi_pct, 4)
    assert expected == 0.6035

    # Comparação com tile 224x224 (N_v=256, N_0=257)
    delta_lo_pct = register_overhead_exact(257, r_reg, d_v) * 100.0
    assert round(delta_lo_pct, 4) == 3.2417
    assert delta_hi_pct < delta_lo_pct

    # Meia-vida EMA: lambda^k = 0.5 -> k = ln(0.5) / ln(lambda)
    k_half_996 = math.log(0.5) / math.log(0.996)
    k_half_999 = math.log(0.5) / math.log(0.999)
    assert abs(k_half_996 - 172.93999) < 1e-3  # ~173 passos
    assert abs(k_half_999 - 692.80055) < 1e-3  # ~693 passos

    # Traps (todos em %):
    trap_linear = round((r_reg / n0_hi) * 100.0, 4)
    assert trap_linear == 0.4997
    trap_quad = round((((n0_hi + r_reg) / n0_hi) ** 2 - 1.0) * 100.0, 4)
    assert trap_quad == 1.0019
    trap_r4 = round(register_overhead_exact(n0_hi, 4, d_v) * 100.0, 4)
    assert trap_r4 == 0.3016
    trap_224 = round(delta_lo_pct, 4)
    assert trap_224 == 3.2417

    assert_disjoint_intervals(
        expected=expected,
        exp_tol=0.005,
        traps=[
            (trap_linear, 0.005),
            (trap_quad, 0.005),
            (trap_r4, 0.005),
            (trap_224, 0.01),
        ],
        label="cap03-ex-02",
    )
    return expected


def verify_ex_03() -> None:
    """Ex 3: verificação numérica das 3 afirmações do claim_eval."""
    # (a) Falsa: para m=0.75, speedup = 4 * (6 d_v + N_v) / (6 d_v + 0.25 N_v) está em (4, 16)
    for d_v in [768, 1024]:
        for n_v in [196, 576, 4096]:
            s = vit_layer_flops(n_v, d_v) / vit_layer_flops(n_v // 4, d_v)
            assert 4.0 < s < 16.0

    # (b) Verdadeira: temperatura menor no professor aguça a distribuição (menor entropia)
    logits = torch.tensor([1.2, 0.5, -0.3, 0.1])
    p_t = F.softmax(logits / 0.04, dim=-1)
    p_s = F.softmax(logits / 0.10, dim=-1)
    ent_t = -(p_t * p_t.log()).sum().item()
    ent_s = -(p_s * p_s.log()).sum().item()
    assert ent_t < ent_s

    # (c) Falsa: alterar register tokens altera efetivamente a saída espacial dos N_v patches
    torch.manual_seed(0)
    d_v, n_heads, n_reg = 32, 4, 4
    attn = nn.MultiheadAttention(d_v, n_heads, batch_first=True)
    x = torch.randn(1, 16, d_v)
    reg_a = torch.randn(1, n_reg, d_v)
    reg_b = reg_a + 5.0
    out_a, _ = attn(torch.cat([x, reg_a], dim=1), torch.cat([x, reg_a], dim=1), torch.cat([x, reg_a], dim=1))
    out_b, _ = attn(torch.cat([x, reg_b], dim=1), torch.cat([x, reg_b], dim=1), torch.cat([x, reg_b], dim=1))
    diff = (out_a[:, :16, :] - out_b[:, :16, :]).abs().max().item()
    assert diff > 1e-2


def verify_dinov2_centering_collapse() -> None:
    """Verifica atualização EMA, perda iBOT mascarada e colapso sem centralização (pitfall)."""
    torch.manual_seed(11)

    @torch.no_grad()
    def ema_update(teacher: nn.Module, student: nn.Module, lam: float) -> None:
        for p_t, p_s in zip(teacher.parameters(), student.parameters()):
            p_t.data.mul_(lam).add_(p_s.data, alpha=1.0 - lam)

    def ibot_patch_loss(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        center: torch.Tensor,
        mask: torch.Tensor,
        tau_s: float = 0.1,
        tau_t: float = 0.04,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            p_t = F.softmax((teacher_logits - center) / tau_t, dim=-1)
            batch_mean = teacher_logits.mean(dim=(0, 1))
        log_p_s = F.log_softmax(student_logits / tau_s, dim=-1)
        ce_per_patch = -(p_t * log_p_s).sum(dim=-1)  # (B, N_v)
        loss = (ce_per_patch * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
        return loss, batch_mean

    B, N_v, d_v, K = 4, 16, 32, 64
    student = nn.Linear(d_v, K)
    teacher = nn.Linear(d_v, K)
    teacher.load_state_dict(student.state_dict())
    center = torch.zeros(K)

    x = torch.randn(B, N_v, d_v)
    mask = torch.zeros(B, N_v, dtype=torch.bool)
    mask[:, :8] = True

    s_logits = student(x)
    with torch.no_grad():
        t_logits = teacher(x)

    loss, batch_mean = ibot_patch_loss(s_logits, t_logits, center, mask)
    loss.backward()
    assert student.weight.grad is not None and student.weight.grad.abs().sum().item() > 0.0
    assert teacher.weight.grad is None

    # Atualização EMA do centro e dos pesos
    center = 0.9 * center + 0.1 * batch_mean
    old_t = teacher.weight.detach().clone()
    with torch.no_grad():
        student.weight.add_(1.0)
    ema_update(teacher, student, lam=0.996)
    expected_delta = 0.004 * (student.weight - old_t)
    assert torch.allclose(teacher.weight - old_t, expected_delta, atol=1e-6)

    # Sem centralização, um viés constante em um protótipo faz P_t colapsar para 1-hot
    biased_logits = torch.randn(B, N_v, K) * 0.2
    biased_logits[..., 0] += 5.0
    p_no_center = F.softmax(biased_logits / 0.04, dim=-1)
    p_centered = F.softmax((biased_logits - biased_logits.mean(dim=(0, 1))) / 0.04, dim=-1)
    assert p_no_center[..., 0].mean().item() > 0.999
    assert p_centered[..., 0].mean().item() < 0.2


def verify_ex_04() -> None:
    """Ex 4: síntese Cambrian-1 (SigLIP + DINOv2 com registers) em grade AnyRes 672x672."""
    P = 14
    tile_h, tile_w = 336, 336
    n_v_tile = (tile_h // P) * (tile_w // P)
    assert n_v_tile == 576

    n_tiles = 2 * 2 + 1  # 4 ladrilhos + 1 miniatura global = 5
    total_spatial_tokens = n_tiles * n_v_tile
    assert total_spatial_tokens == 2880

    d_siglip = 1152
    d_dinov2 = 1024
    d_fused = d_siglip + d_dinov2
    assert d_fused == 2176

    # Grade nativa 672x672 sem ladrilhamento: 48x48 = 2304 patches
    n_v_native = (672 // P) * (672 // P)
    assert n_v_native == 2304

    pairs_anyres = n_tiles * (n_v_tile ** 2)
    pairs_native = n_v_native ** 2
    assert pairs_anyres == 1_658_880
    assert pairs_native == 5_308_416
    ratio = pairs_anyres / pairs_native
    assert abs(ratio - (5.0 / 16.0)) < 1e-12
    assert abs(pairs_native / pairs_anyres - 3.2) < 1e-12

    # Com registers R_reg=4 + [CLS] no DINOv2 por ladrilho: 577 -> 581 (descartados antes da concat)
    overhead_dino_tile = register_overhead_exact(577, 4, d_dinov2) * 100.0
    assert abs(overhead_dino_tile - 0.7533) < 1e-3


def validate_env_numeric_checks(computed_by_block_id: Dict[str, float]) -> None:
    """Valida numeric_check do cap03.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                assert abs(got - expected) <= 1e-4, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-4, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_chart_mae_flops()
    verify_worked_example()
    verify_checkpoint_1()
    verify_codewalk_mae_registers()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    verify_dinov2_centering_collapse()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap03-ex-01": ex01_val,
        "cap03-ex-02": ex02_val,
    })
    print("cap03_verify.py: todas as verificacoes do cap03 passaram com sucesso.")


if __name__ == "__main__":
    main()
