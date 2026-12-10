from __future__ import annotations

import copy
import json
import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Formulas fechadas do capitulo (agenda cosseno, AdamW, choque, replay)
# ============================================================================

def cosine_warmup_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    lr_max: float,
    lr_min: float,
) -> float:
    """Equacao (9.1): warmup linear seguido de decaimento cosseno."""
    if step < warmup_steps:
        return lr_max * (step / float(warmup_steps))
    progress = min(
        1.0,
        max(0.0, (step - warmup_steps) / float(total_steps - warmup_steps)),
    )
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def adamw_mixed_precision_bytes(n_trainable: int, n_frozen: int) -> int:
    """Equacao (9.2): 16 * Psi_tr + 2 * Psi_cong bytes em BF16 + copia mestra FP32."""
    return 16 * n_trainable + 2 * n_frozen


def min_text_replay_fraction(cos_sim: float, grad_ratio: float) -> float:
    """Equacao (9.4): fracao minima p_txt* para evitar aumento de 1a ordem em L_txt."""
    if cos_sim >= 0.0:
        return 0.0
    num = -cos_sim * grad_ratio
    return num / (1.0 + num)


# ============================================================================
# 2. Modelo executavel Prisma-Nano e agendador multiestagio (codewalk cap09)
# ============================================================================

class PatchMerger2x2(nn.Module):
    def __init__(self, d_v: int = 96, d: int = 128) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4 * d_v, d), nn.GELU(), nn.Linear(d, d)
        )

    def forward(self, z: torch.Tensor, g: int = 4) -> torch.Tensor:
        b, _, dv = z.shape
        x = z.view(b, g // 2, 2, g // 2, 2, dv).permute(0, 1, 3, 2, 4, 5)
        return self.mlp(x.reshape(b, (g // 2) ** 2, 4 * dv))


class PrismaNanoStaged(nn.Module):
    """Prisma-Nano modular agrupado em vit, connector e llm para treino em estagios."""

    def __init__(self, vocab: int = 512, d_v: int = 96, d: int = 128) -> None:
        super().__init__()
        self.vit = nn.ModuleDict({
            "patch": nn.Conv2d(3, d_v, kernel_size=16, stride=16),
            "enc": nn.TransformerEncoderLayer(
                d_model=d_v, nhead=4, dim_feedforward=384,
                activation="gelu", batch_first=True, norm_first=True,
            ),
            "ln": nn.LayerNorm(d_v),
        })
        self.connector = PatchMerger2x2(d_v, d)
        self.llm = nn.ModuleDict({
            "emb": nn.Embedding(vocab, d),
            "dec": nn.TransformerEncoderLayer(
                d_model=d, nhead=4, dim_feedforward=384,
                activation="gelu", batch_first=True, norm_first=True,
            ),
            "head": nn.Linear(d, vocab, bias=False),
        })
        self.llm["head"].weight = self.llm["emb"].weight
        nn.init.normal_(self.llm["emb"].weight, std=0.02)

    def forward(self, imgs: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        z = self.vit["patch"](imgs).flatten(2).transpose(1, 2)
        z_vis = self.connector(self.vit["ln"](self.vit["enc"](z)))
        h = torch.cat([z_vis, self.llm["emb"](txt)], dim=1)
        t = h.size(1)
        mask = torch.triu(torch.full((t, t), float("-inf")), diagonal=1)
        mask[:4, :4] = 0.0
        return self.llm["head"](self.llm["dec"](h, src_mask=mask))


def configure_stage(
    model: PrismaNanoStaged,
    stage: int,
    lr_llm: float = 2e-4,
    warmup: int = 5,
    total: int = 25,
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
    train_vit_llm = stage >= 2
    for mod in (model.vit, model.llm):
        for p in mod.parameters():
            p.requires_grad_(train_vit_llm)
    for p in model.connector.parameters():
        p.requires_grad_(True)

    groups = [{"name": "connector", "params": list(model.connector.parameters()),
               "lr": 2e-3 if stage == 1 else 5.0 * lr_llm}]
    if train_vit_llm:
        groups.append({"name": "vit", "params": list(model.vit.parameters()), "lr": 0.15 * lr_llm})
        groups.append({"name": "llm", "params": list(model.llm.parameters()), "lr": lr_llm})

    opt = torch.optim.AdamW(groups, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / float(warmup)
        prog = min(1.0, (step - warmup) / float(max(1, total - warmup)))
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def grad_norm(module: nn.Module) -> float:
    grads = [p.grad.detach() for p in module.parameters() if p.grad is not None]
    if not grads:
        return 0.0
    return float(torch.sqrt(sum((g * g).sum() for g in grads)).item())


def run_stage_comparison() -> dict[str, float]:
    """Executa o experimento exato do codewalk comparando passo 0 ingenuo vs receita em estagios."""
    torch.manual_seed(9)
    base = PrismaNanoStaged()

    imgs = torch.randn(4, 3, 64, 64)
    txt = torch.randint(0, 512, (4, 8))
    labels = torch.full((4, 12), -100, dtype=torch.long)
    labels[:, -4:] = txt[:, -4:]

    def compute_loss(m: PrismaNanoStaged) -> torch.Tensor:
        logits = m(imgs, txt)
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, 512),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )

    # Cenario A: descongelamento ingenuo no passo 0 (mesma LR alta = 2e-3 para tudo)
    naive = copy.deepcopy(base)
    opt_naive = torch.optim.AdamW(naive.parameters(), lr=2e-3)
    opt_naive.zero_grad()
    loss_naive = compute_loss(naive)
    loss_naive.backward()
    g_vit_naive = grad_norm(naive.vit)
    w0_vit = torch.cat([p.detach().flatten() for p in naive.vit.parameters()])
    opt_naive.step()
    w1_vit_naive = torch.cat([p.detach().flatten() for p in naive.vit.parameters()])
    drift_naive = float((w1_vit_naive - w0_vit).norm().item())

    # Cenario B: Estagio 1 (conector apenas, 30 passos) -> Estagio 2 (taxas diferenciadas)
    staged = copy.deepcopy(base)
    opt_s1, sch_s1 = configure_stage(staged, stage=1, warmup=4, total=30)
    g_vit_s1_max = 0.0
    loss_s1_end = 0.0
    for _ in range(30):
        opt_s1.zero_grad()
        loss_s1 = compute_loss(staged)
        loss_s1.backward()
        g_vit_s1_max = max(g_vit_s1_max, grad_norm(staged.vit))
        opt_s1.step()
        sch_s1.step()
        loss_s1_end = float(loss_s1.item())

    opt_s2, sch_s2 = configure_stage(staged, stage=2, lr_llm=2e-4, warmup=5, total=25)
    opt_s2.zero_grad()
    loss_s2 = compute_loss(staged)
    loss_s2.backward()
    g_vit_s2 = grad_norm(staged.vit)
    w0_vit_s2 = torch.cat([p.detach().flatten() for p in staged.vit.parameters()])
    opt_s2.step()
    sch_s2.step()
    w1_vit_s2 = torch.cat([p.detach().flatten() for p in staged.vit.parameters()])
    drift_s2 = float((w1_vit_s2 - w0_vit_s2).norm().item())

    return {
        "loss_naive": float(loss_naive.item()),
        "loss_s1_end": loss_s1_end,
        "g_vit_naive": g_vit_naive,
        "g_vit_s1_max": g_vit_s1_max,
        "g_vit_s2": g_vit_s2,
        "grad_ratio_naive_vs_s2": g_vit_naive / max(g_vit_s2, 1e-12),
        "drift_naive": drift_naive,
        "drift_s2": drift_s2,
        "drift_ratio": drift_naive / max(drift_s2, 1e-12),
    }


# ============================================================================
# 3. Verificacoes de formulas, proposicao, checkpoints, worked example e exs
# ============================================================================

def verify_proposition_and_checkpoints() -> None:
    """Valida Eq. (9.1)-(9.4), Proposicao 9.1 (Monte Carlo) e checkpoints."""
    # Proposicao 9.1: E[W^T u] = 0 e E[||W^T u||_2^2 | u] = d_in * sigma_w^2 * ||u||_2^2
    torch.manual_seed(123)
    d, d_in = 128, 96
    sigma_w = 0.25
    u = torch.randn(d)
    u_norm_sq = float((u * u).sum().item())
    n_mc = 4000
    w_samples = torch.randn(n_mc, d, d_in) * sigma_w
    g_samples = torch.einsum("ndi,d->ni", w_samples, u)  # (n_mc, d_in)
    mean_vec_norm = float(g_samples.mean(dim=0).norm().item())
    emp_sq_norm = float((g_samples * g_samples).sum(dim=1).mean().item())
    theo_sq_norm = d_in * (sigma_w ** 2) * u_norm_sq
    assert mean_vec_norm / math.sqrt(theo_sq_norm) < 0.03
    assert math.isclose(emp_sq_norm, theo_sq_norm, rel_tol=0.03)

    # Eq. (9.4): replay textual minimo
    assert math.isclose(min_text_replay_fraction(-0.25, 1.0), 0.20, rel_tol=1e-12)
    assert math.isclose(min_text_replay_fraction(-0.15, 1.0), 0.15 / 1.15, rel_tol=1e-12)
    assert min_text_replay_fraction(0.10, 2.0) == 0.0

    # Checkpoint 1: c = -0.20, r = 1.0 => p_txt* = 1/6 = 16.67%
    p_chk1 = min_text_replay_fraction(-0.20, 1.0)
    assert math.isclose(p_chk1, 1.0 / 6.0, rel_tol=1e-12)
    assert math.isclose(p_chk1 * 100.0, 16.6667, abs_tol=1e-3)


def verify_chart_agenda_cosseno() -> None:
    """Valida todos os pontos do grafico cap09-chart-agenda-cosseno (escala log, x10^-6)."""
    steps = [100, 500, 2500, 5500, 8500, 10500]
    sw, s_tot = 500, 10_500
    expected_series = {
        100e-6: [20.0, 100.0, 91.41, 55.0, 18.59, 10.0],
        20e-6: [4.0, 20.0, 18.28, 11.0, 3.72, 2.0],
        3e-6: [0.6, 3.0, 2.74, 1.65, 0.56, 0.3],
    }
    for lr_max, vals in expected_series.items():
        for step, target in zip(steps, vals):
            calc = cosine_warmup_lr(step, sw, s_tot, lr_max, 0.1 * lr_max) * 1e6
            assert calc > 0.0
            assert math.isclose(calc, target, abs_tol=0.01), (
                f"Divergencia no grafico em lr_max={lr_max}, step={step}: {calc:.4f} vs {target}"
            )


def verify_worked_example() -> None:
    """Valida Exemplo 9.1: memoria AdamW Estagio 1 vs Estagio 2 e agenda cosseno no Prisma-8B."""
    psi_vit = 400_000_000
    psi_proj = 4 * 1152 * 4096 + 4096 * 4096
    psi_llm = 8_000_000_000
    assert psi_proj == 35_651_584
    psi_tot = psi_vit + psi_proj + psi_llm
    assert psi_tot == 8_435_651_584

    gib = float(2 ** 30)
    mib = float(2 ** 20)

    # Estagio 1: somente projetor treinavel; ViT + LLM congelados
    s1_tr_bytes = 16 * psi_proj
    s1_cong_bytes = 2 * (psi_vit + psi_llm)
    s1_bytes = adamw_mixed_precision_bytes(psi_proj, psi_vit + psi_llm)
    assert s1_bytes == s1_tr_bytes + s1_cong_bytes == 17_370_425_344
    assert math.isclose(s1_tr_bytes / mib, 544.0, rel_tol=1e-12)
    assert math.isclose(s1_tr_bytes / gib, 0.53125, rel_tol=1e-12)
    assert math.isclose(s1_cong_bytes / gib, 15.646219, abs_tol=1e-4)
    assert math.isclose(s1_bytes / gib, 16.177469, abs_tol=1e-4)

    # Diferenca dos 10496 escalares de vies/LN da Tabela 6.1: < 0.2 MiB
    extra_biases_ln = 35_662_080 - psi_proj
    assert extra_biases_ln == 10_496
    assert (16 * extra_biases_ln) / mib < 0.2

    # Estagio 2: descongelamento total
    s2_bytes = adamw_mixed_precision_bytes(psi_tot, 0)
    assert s2_bytes == 134_970_425_344
    assert math.isclose(s2_bytes / gib, 125.700994, abs_tol=1e-4)
    assert math.isclose((16 * psi_vit) / gib, 5.960464, abs_tol=1e-4)
    assert math.isclose((16 * psi_llm) / gib, 119.209290, abs_tol=1e-4)
    assert math.isclose(s2_bytes / float(s1_bytes), 7.770128, abs_tol=1e-4)

    # Parte (b): agenda cosseno diferenciada (S_w=500, S=10500)
    sw, s_tot = 500, 10_500
    lr_llm_max, lr_proj_max, rho_v = 2e-5, 1e-4, 0.15
    lr_vit_max = rho_v * lr_llm_max
    assert math.isclose(lr_vit_max, 3e-6, rel_tol=1e-12)

    # Em s = 250 (metade do warmup)
    assert math.isclose(cosine_warmup_lr(250, sw, s_tot, lr_vit_max, 0.1 * lr_vit_max), 1.5e-6, rel_tol=1e-12)
    assert math.isclose(cosine_warmup_lr(250, sw, s_tot, lr_llm_max, 0.1 * lr_llm_max), 1.0e-5, rel_tol=1e-12)
    assert math.isclose(cosine_warmup_lr(250, sw, s_tot, lr_proj_max, 0.1 * lr_proj_max), 5.0e-5, rel_tol=1e-12)

    # Em s = 5500 (metade do decaimento cosseno)
    assert math.isclose(cosine_warmup_lr(5500, sw, s_tot, lr_vit_max, 0.1 * lr_vit_max), 1.65e-6, rel_tol=1e-12)
    assert math.isclose(cosine_warmup_lr(5500, sw, s_tot, lr_llm_max, 0.1 * lr_llm_max), 1.1e-5, rel_tol=1e-12)
    assert math.isclose(cosine_warmup_lr(5500, sw, s_tot, lr_proj_max, 0.1 * lr_proj_max), 5.5e-5, rel_tol=1e-12)


def verify_codewalk() -> dict[str, float]:
    """Audita o experimento executavel do codewalk."""
    res = run_stage_comparison()
    assert res["g_vit_s1_max"] == 0.0
    assert res["g_vit_naive"] > 3.0 * res["g_vit_s2"]
    assert res["drift_naive"] > 300.0 * res["drift_s2"]
    assert res["loss_s1_end"] < res["loss_naive"]
    return res


def verify_ex_01() -> float:
    """Valida cap09-ex-01: agenda cosseno diferenciada para o ViT em s = 4500."""
    sw, s_tot = 500, 12_500
    lr_llm_max, rho_v = 4.0e-5, 0.10
    lr_vit_max = rho_v * lr_llm_max
    lr_vit_min = 0.1 * lr_vit_max
    val = cosine_warmup_lr(4500, sw, s_tot, lr_vit_max, lr_vit_min)
    val_1e6 = val * 1e6
    assert math.isclose(val_1e6, 3.10, abs_tol=1e-12)

    # Traps verificados
    trap_no_rho = cosine_warmup_lr(4500, sw, s_tot, lr_llm_max, 0.1 * lr_llm_max) * 1e6
    u = (4500 - sw) / float(s_tot - sw)
    trap_linear = (lr_vit_min + (lr_vit_max - lr_vit_min) * (1.0 - u)) * 1e6
    trap_zero_min = cosine_warmup_lr(4500, sw, s_tot, lr_vit_max, 0.0) * 1e6
    trap_2pi = (lr_vit_min + 0.5 * (lr_vit_max - lr_vit_min) * (1.0 + math.cos(2.0 * math.pi * u))) * 1e6
    assert math.isclose(trap_no_rho, 31.00, abs_tol=1e-9)
    assert math.isclose(trap_linear, 2.80, abs_tol=1e-9)
    assert math.isclose(trap_zero_min, 3.00, abs_tol=1e-9)
    assert math.isclose(trap_2pi, 1.30, abs_tol=1e-9)
    return val_1e6


def verify_ex_02() -> float:
    """Valida cap09-ex-02: Estagio 1,5 seletivo (metade do LLM + PatchMerger) no Prisma-8B."""
    gib = float(2 ** 30)
    mib = float(2 ** 20)
    psi_vit = 400_000_000
    psi_proj = 35_651_584
    psi_llm_half = 4_000_000_000

    psi_tr = psi_llm_half + psi_proj
    psi_cong = psi_vit + psi_llm_half
    total_bytes = adamw_mixed_precision_bytes(psi_tr, psi_cong)
    total_gib = total_bytes / gib
    assert total_bytes == 73_370_425_344
    assert math.isclose(total_gib, 68.33154, abs_tol=1e-4)

    # Economia frente ao Estagio 2 total (125.7010 GiB)
    s2_gib = adamw_mixed_precision_bytes(psi_vit + psi_proj + 2 * psi_llm_half, 0) / gib
    diff_gib = s2_gib - total_gib
    assert math.isclose(diff_gib, 57.36945, abs_tol=1e-4)

    # Troca PatchMerger (35.651584M) -> Perceiver (36.681472M da Tabela 6.1)
    psi_perc = 36_681_472
    delta_mib = (16 * (psi_perc - psi_proj)) / mib
    assert math.isclose(delta_mib, 15.71484, abs_tol=1e-3)

    # Traps verificados
    trap_no_frozen = (16 * psi_tr) / gib
    trap_decimal_gb = total_bytes / 1e9
    trap_no_master = (12 * psi_tr + 2 * psi_cong) / gib
    trap_no_proj = adamw_mixed_precision_bytes(psi_llm_half, psi_cong) / gib
    assert math.isclose(trap_no_frozen, 60.13590, abs_tol=1e-3)
    assert math.isclose(trap_decimal_gb, 73.37043, abs_tol=1e-3)
    assert math.isclose(trap_no_master, 53.29758, abs_tol=1e-3)
    assert math.isclose(trap_no_proj, 67.80029, abs_tol=1e-3)
    return total_gib


def verify_ex_03() -> None:
    """Valida cap09-ex-03: resolucao de digitos 8 pt em A4 300 DPI reduzido a 336x336."""
    # Pagina A4 a 300 DPI: 2480 x 3508 px; fonte 8 pt ~= 33.3 px de altura (8/72 * 300)
    page_h_px = 3508.0
    char_h_px = (8.0 / 72.0) * 300.0
    scale = 336.0 / page_h_px
    char_h_resized = char_h_px * scale
    patch_side = 14.0
    assert math.isclose(char_h_px, 33.3333, abs_tol=0.05)
    assert math.isclose(char_h_resized, 3.1927, abs_tol=0.05)
    assert char_h_resized < 0.25 * patch_side  # menos de 1/4 de um patch 14x14


def verify_ex_04() -> None:
    """Valida cap09-ex-04: cadeia de variacao do replay textual p_txt*."""
    p_r1 = min_text_replay_fraction(-0.20, 1.0)
    p_r3 = min_text_replay_fraction(-0.20, 3.0)
    assert math.isclose(p_r1, 0.20 / 1.20, rel_tol=1e-12)
    assert math.isclose(p_r1 * 100.0, 16.6667, abs_tol=1e-3)
    assert math.isclose(p_r3, 0.60 / 1.60, rel_tol=1e-12)
    assert math.isclose(p_r3 * 100.0, 37.50, abs_tol=1e-6)
    # Com p_txt = 0.80, somente 20% do orcamento de tokens vai para dados multimodais
    assert math.isclose(1.0 - 0.80, 0.20, rel_tol=1e-12)


def verify_ex_05() -> None:
    """Valida cap09-ex-05: dois bugs silenciosos na transicao Estagio 1 -> Estagio 2."""
    torch.manual_seed(17)
    m = PrismaNanoStaged()
    opt_s1, _ = configure_stage(m, stage=1)
    w_vit_before = m.vit["patch"].weight.detach().clone()

    # Bug 1: descongelar ViT e LLM mas continuar usando opt_s1
    for p in m.parameters():
        p.requires_grad_(True)
    imgs, txt = torch.randn(2, 3, 64, 64), torch.randint(0, 512, (2, 8))
    labels = torch.full((2, 12), -100, dtype=torch.long)
    labels[:, -4:] = txt[:, -4:]
    logits = m(imgs, txt)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 512), labels[:, 1:].reshape(-1), ignore_index=-100)
    opt_s1.zero_grad()
    loss.backward()
    # ViT acumula gradiente real, mas opt_s1 nao contem seus parametros
    assert m.vit["patch"].weight.grad is not None and grad_norm(m.vit) > 0.0
    opt_s1.step()
    assert torch.equal(m.vit["patch"].weight.detach(), w_vit_before)

    # Bug 2: passar global_step=5000 (do Estagio 1) ao scheduler do Estagio 2 (warmup=500, total=10500)
    lr_bug = cosine_warmup_lr(5000, 500, 10_500, 3e-6, 3e-7)
    lr_fix = cosine_warmup_lr(1, 500, 10_500, 3e-6, 3e-7)
    assert lr_bug > 100.0 * lr_fix  # pula todo o warmup e arranca em ~1.86e-6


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
    verify_proposition_and_checkpoints()
    verify_chart_agenda_cosseno()
    verify_worked_example()
    cw_res = verify_codewalk()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    local_checks = [
        {
            "blockId": "cap09-ex-01",
            "expected": 3.10,
            "tol_abs": 0.03,
            "traps": [
                {"value": 31.00, "tol_abs": 0.05},
                {"value": 2.80, "tol_abs": 0.05},
                {"value": 3.00, "tol_abs": 0.03},
                {"value": 1.30, "tol_abs": 0.05},
            ],
        },
        {
            "blockId": "cap09-ex-02",
            "expected": 68.33,
            "tol_abs": 0.05,
            "traps": [
                {"value": 60.14, "tol_abs": 0.05},
                {"value": 73.37, "tol_abs": 0.05},
                {"value": 53.30, "tol_abs": 0.05},
                {"value": 67.80, "tol_abs": 0.05},
            ],
        },
    ]
    computed = {
        "cap09-ex-01": ex01_val,
        "cap09-ex-02": ex02_val,
    }
    if not os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON"):
        os.environ["ESTANTE_NUMERIC_CHECKS_JSON"] = json.dumps(local_checks)
    validate_env_numeric_checks(computed)
    print(
        f"cap09_verify.py: OK | codewalk: loss_naive={cw_res['loss_naive']:.4f}, "
        f"loss_s1={cw_res['loss_s1_end']:.4f}, g_vit_naive={cw_res['g_vit_naive']:.4f}, "
        f"g_vit_s1={cw_res['g_vit_s1_max']:.4f}, g_vit_s2={cw_res['g_vit_s2']:.4f} "
        f"(ratio={cw_res['grad_ratio_naive_vs_s2']:.1f}x), "
        f"drift_naive={cw_res['drift_naive']:.4f}, drift_s2={cw_res['drift_s2']:.5f} "
        f"(ratio={cw_res['drift_ratio']:.1f}x)"
    )


if __name__ == "__main__":
    main()
