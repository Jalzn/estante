from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


MAX_LOGIT_SCALE = math.log(100.0)


def clip_infonce_loss(
    img_emb: torch.Tensor,
    txt_emb: torch.Tensor,
    logit_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perda simétrica InfoNCE do CLIP com normalização l2 e clipping tau >= 0.01."""
    v = F.normalize(img_emb, p=2, dim=-1)
    t = F.normalize(txt_emb, p=2, dim=-1)
    scale = logit_scale.clamp(max=MAX_LOGIT_SCALE).exp()
    logits = scale * (v @ t.T)
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_i2t + loss_t2i), logits


def apply_orthogonal_gap(
    v: torch.Tensor,
    t: torch.Tensor,
    delta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Embute vetores unitários em S^{d_e} separando as modalidades por lacuna >= 2*delta."""
    v_unit = F.normalize(v, p=2, dim=-1)
    t_unit = F.normalize(t, p=2, dim=-1)
    scale_proj = math.sqrt(1.0 - delta * delta)
    pad_v = torch.full((v_unit.size(0), 1), delta, dtype=v_unit.dtype, device=v_unit.device)
    pad_t = torch.full((t_unit.size(0), 1), -delta, dtype=t_unit.dtype, device=t_unit.device)
    return torch.cat([scale_proj * v_unit, pad_v], dim=-1), torch.cat([scale_proj * t_unit, pad_t], dim=-1)


def verify_worked_example() -> None:
    """Verifica todos os cálculos do Exemplo 4.1 (matriz 3x3, tau=0.07 vs tau=0.50)."""
    M = torch.tensor(
        [
            [0.80, 0.60, 0.10],
            [0.20, 0.75, 0.15],
            [0.05, 0.25, 0.85],
        ],
        dtype=torch.float64,
    )
    labels = torch.arange(3)

    # Confirma realizabilidade geométrica exata de M = V T^T em S^5 via Cholesky
    A = torch.tensor(
        [[1.0, 0.5, 0.2], [0.5, 1.0, 0.2], [0.2, 0.2, 1.0]], dtype=torch.float64
    )
    G = torch.cat([torch.cat([A, M], dim=1), torch.cat([M.T, A], dim=1)], dim=0)
    L_chol = torch.linalg.cholesky(G)
    V_u, T_u = L_chol[:3], L_chol[3:]
    assert torch.allclose(V_u.norm(dim=-1), torch.ones(3, dtype=torch.float64), atol=1e-14)
    assert torch.allclose(T_u.norm(dim=-1), torch.ones(3, dtype=torch.float64), atol=1e-14)
    assert torch.allclose(V_u @ T_u.T, M, atol=1e-14)

    results = {}
    for tau in (0.07, 0.50):
        S = M / tau
        P = F.softmax(S, dim=-1)
        Q = F.softmax(S, dim=0)
        l_i2t = F.cross_entropy(S, labels).item()
        l_t2i = F.cross_entropy(S.T, labels).item()
        l_clip = 0.5 * (l_i2t + l_t2i)
        results[tau] = {
            "S": S,
            "P": P,
            "Q": Q,
            "l_i2t": l_i2t,
            "l_t2i": l_t2i,
            "l_clip": l_clip,
        }

    # Confere tau = 0.07
    r07 = results[0.07]
    assert math.isclose(r07["P"][0, 0].item(), 0.945646, abs_tol=1e-5)
    assert math.isclose(r07["P"][0, 1].item(), 0.054311, abs_tol=1e-5)
    assert math.isclose(r07["P"][0, 2].item(), 0.000043, abs_tol=1e-5)
    assert math.isclose(r07["Q"][0, 1].item(), 0.104926, abs_tol=1e-5)
    assert math.isclose(r07["Q"][1, 1].item(), 0.894367, abs_tol=1e-5)
    assert math.isclose(r07["l_i2t"], 0.018888, abs_tol=1e-5)
    assert math.isclose(r07["l_t2i"], 0.037306, abs_tol=1e-5)
    assert math.isclose(r07["l_clip"], 0.028097, abs_tol=1e-5)
    assert abs(r07["l_i2t"] - r07["l_t2i"]) > 0.018  # confirma assimetria real

    # Razão negativo difícil / fácil na linha 0 para tau = 0.07: exp((0.60-0.10)/0.07) = exp(50/7)
    ratio_07 = (r07["P"][0, 1] / r07["P"][0, 2]).item()
    assert math.isclose(ratio_07, math.exp(0.50 / 0.07), rel_tol=1e-12)
    assert math.isclose(ratio_07, 1265.0376, abs_tol=1e-3)

    # Confere tau = 0.50
    r50 = results[0.50]
    assert math.isclose(r50["P"][0, 0].item(), 0.521671, abs_tol=1e-5)
    assert math.isclose(r50["P"][0, 1].item(), 0.349687, abs_tol=1e-5)
    assert math.isclose(r50["P"][0, 2].item(), 0.128642, abs_tol=1e-5)
    assert math.isclose(r50["l_i2t"], 0.516438, abs_tol=1e-5)
    assert math.isclose(r50["l_t2i"], 0.517566, abs_tol=1e-5)
    assert math.isclose(r50["l_clip"], 0.517002, abs_tol=1e-5)
    assert math.isclose(r50["l_clip"] / r07["l_clip"], 18.4007, abs_tol=1e-3)

    ratio_50 = (r50["P"][0, 1] / r50["P"][0, 2]).item()
    assert math.isclose(ratio_50, math.exp(1.0), rel_tol=1e-12)
    assert math.isclose(ratio_50, 2.718282, abs_tol=1e-5)
    assert math.isclose(ratio_07 / ratio_50, 465.3813, abs_tol=1e-3)

    # Piso aleatório ln(3)
    assert math.isclose(math.log(3.0), 1.098612, abs_tol=1e-5)


def verify_gradient_proposition() -> None:
    """Verifica analiticamente o gradiente da Proposição 4.1 contra torch.autograd."""
    torch.manual_seed(17)
    B, d_e = 5, 16
    tau = 0.07
    v = F.normalize(torch.randn(B, d_e, dtype=torch.float64), p=2, dim=-1).detach().requires_grad_(True)
    t = F.normalize(torch.randn(B, d_e, dtype=torch.float64), p=2, dim=-1).detach().requires_grad_(True)

    S = (v @ t.T) / tau
    labels = torch.arange(B)
    loss_i2t = F.cross_entropy(S, labels)
    loss_t2i = F.cross_entropy(S.T, labels)
    loss_clip = 0.5 * (loss_i2t + loss_t2i)

    (grad_v_i2t,) = torch.autograd.grad(loss_i2t, v, retain_graph=True)
    (grad_v_clip,) = torch.autograd.grad(loss_clip, v, retain_graph=True)
    (grad_t_t2i,) = torch.autograd.grad(loss_t2i, t, retain_graph=True)

    P = F.softmax(S, dim=-1)
    Q = F.softmax(S, dim=0)
    eye = torch.eye(B, dtype=torch.float64)

    analytic_v_i2t = ((P - eye) @ t) / (B * tau)
    analytic_v_clip = (((P + Q) - 2.0 * eye) @ t) / (2.0 * B * tau)
    analytic_t_t2i = ((Q - eye).T @ v) / (B * tau)

    assert torch.allclose(grad_v_i2t, analytic_v_i2t, atol=1e-12, rtol=1e-12)
    assert torch.allclose(grad_v_clip, analytic_v_clip, atol=1e-12, rtol=1e-12)
    assert torch.allclose(grad_t_t2i, analytic_t_t2i, atol=1e-12, rtol=1e-12)

    # Verifica decomposição explícita atração + repulsão na linha i=0
    i = 0
    neg_sum = sum(P[i, j] * t[j] for j in range(B) if j != i)
    decomp_i0 = -((1.0 - P[i, i]) * t[i] - neg_sum) / (B * tau)
    assert torch.allclose(grad_v_i2t[i], decomp_i0, atol=1e-12, rtol=1e-12)


def verify_modality_gap_and_codewalk() -> None:
    """Espelho do codewalk cap04-code-clip-infonce e da invariância do Modality Gap."""
    torch.manual_seed(42)
    B, d_e = 8, 32
    tau = 0.07
    alpha = torch.tensor(math.log(1.0 / tau), dtype=torch.float64)

    base = F.normalize(torch.randn(B, d_e, dtype=torch.float64), p=2, dim=-1)
    img_raw = base + 0.06 * torch.randn(B, d_e, dtype=torch.float64)
    txt_raw = base + 0.06 * torch.randn(B, d_e, dtype=torch.float64)

    loss_vt, logits_vt = clip_infonce_loss(img_raw, txt_raw, alpha)
    loss_tv, logits_tv = clip_infonce_loss(txt_raw, img_raw, alpha)
    assert torch.allclose(loss_vt, loss_tv, atol=1e-12)
    assert torch.allclose(logits_vt, logits_tv.T, atol=1e-12)

    # Invariância exata sob Modality Gap ortogonal (delta = 0.60)
    delta = 0.60
    v_gap, t_gap = apply_orthogonal_gap(img_raw, txt_raw, delta=delta)
    assert torch.allclose(v_gap.norm(dim=-1), torch.ones(B, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(t_gap.norm(dim=-1), torch.ones(B, dtype=torch.float64), atol=1e-12)

    # Verifica fórmula exata do cosseno deslocado: (1 - delta^2) * c - delta^2
    v_u = F.normalize(img_raw, p=2, dim=-1)
    t_u = F.normalize(txt_raw, p=2, dim=-1)
    cos_orig = v_u @ t_u.T
    cos_gap = v_gap @ t_gap.T
    expected_cos_gap = (1.0 - delta * delta) * cos_orig - delta * delta
    assert torch.allclose(cos_gap, expected_cos_gap, atol=1e-12)

    # Temperatura compensada tau' = (1 - delta^2) * tau preserva exatamente a perda
    tau_prime = (1.0 - delta * delta) * tau
    alpha_prime = torch.tensor(math.log(1.0 / tau_prime), dtype=torch.float64)
    loss_gap, logits_gap = clip_infonce_loss(v_gap, t_gap, alpha_prime)
    assert torch.allclose(loss_gap, loss_vt, atol=1e-12)

    # Distância entre centróides das modalidades >= 2 * delta = 1.20
    centroid_dist = (v_gap.mean(dim=0) - t_gap.mean(dim=0)).norm().item()
    assert centroid_dist >= 2.0 * delta - 1e-12

    # Checa exemplo numérico citado no texto: c_orig = 0.90, delta = 0.60 -> c_gap = 0.216
    c_gap_ex = (1.0 - 0.60 ** 2) * 0.90 - 0.60 ** 2
    assert math.isclose(c_gap_ex, 0.216, abs_tol=1e-12)
    assert math.isclose((1.0 - 0.60 ** 2) * 0.07, 0.0448, abs_tol=1e-12)

    # Checa clipping alpha <= ln(100) => tau >= 0.01
    huge_alpha = torch.tensor(10.0, dtype=torch.float64)
    _, logits_clipped = clip_infonce_loss(img_raw, txt_raw, huge_alpha)
    _, logits_at_100 = clip_infonce_loss(img_raw, txt_raw, torch.tensor(math.log(100.0), dtype=torch.float64))
    assert torch.allclose(logits_clipped, logits_at_100, atol=1e-12)


def verify_checkpoints() -> None:
    """Verifica os cálculos dos 2 checkpoints do cap04."""
    # Checkpoint 1: se tau cai de 0.14 para 0.07 com c_hard - c_easy = 0.42,
    # a razão P_hard / P_easy passa de exp(3) para exp(6) (elevada ao quadrado!)
    r_14 = math.exp(0.42 / 0.14)
    r_07 = math.exp(0.42 / 0.07)
    assert math.isclose(r_14, math.exp(3.0), rel_tol=1e-12)
    assert math.isclose(r_07, math.exp(6.0), rel_tol=1e-12)
    assert math.isclose(r_07, r_14 ** 2, rel_tol=1e-12)
    assert math.isclose(r_14, 20.0855, abs_tol=1e-3)
    assert math.isclose(r_07, 403.4288, abs_tol=1e-3)

    # Checkpoint 2: delta = 0.50 -> 1 - delta^2 = 0.75, delta^2 = 0.25
    # Se c_pos = 0.80 -> c_gap = 0.75*0.80 - 0.25 = 0.35; tau' = 0.75 * 0.08 = 0.06
    c_gap = (1.0 - 0.5 ** 2) * 0.80 - 0.5 ** 2
    assert math.isclose(c_gap, 0.35, abs_tol=1e-12)
    assert math.isclose(0.75 * 0.08, 0.06, abs_tol=1e-12)


def _intervals_disjoint(a_val: float, a_tol: float, b_val: float, b_tol: float) -> bool:
    return abs(a_val - b_val) > (a_tol + b_tol)


def assert_disjoint_traps(
    expected: float,
    exp_tol: float,
    traps: list[tuple[float, float]],
    label: str,
) -> None:
    intervals: list[tuple[str, float, float]] = [("expected", expected, exp_tol)]
    for idx, (val, tol) in enumerate(traps, start=1):
        intervals.append((f"trap_{idx}", val, tol))
    for i in range(len(intervals)):
        n_a, v_a, t_a = intervals[i]
        for j in range(i + 1, len(intervals)):
            n_b, v_b, t_b = intervals[j]
            assert _intervals_disjoint(v_a, t_a, v_b, t_b), (
                f"{label}: colisão entre {n_a}=({v_a}, +-{t_a}) e {n_b}=({v_b}, +-{t_b})"
            )


def verify_ex_01() -> float:
    """Ex 1: piso aleatório da InfoNCE para B=64 (e aumento ao subir para B=4096)."""
    B1, B2 = 64, 4096
    loss_b1 = math.log(B1)
    loss_b2 = math.log(B2)
    # Verifica em PyTorch com matriz nula de logits
    S = torch.zeros((B1, B1), dtype=torch.float64)
    labels = torch.arange(B1)
    l_clip = 0.5 * (F.cross_entropy(S, labels) + F.cross_entropy(S.T, labels)).item()
    assert math.isclose(l_clip, loss_b1, abs_tol=1e-12)
    assert math.isclose(loss_b1, 4.1588830833596715, abs_tol=1e-12)
    assert math.isclose(loss_b2, 8.317766166719343, abs_tol=1e-12)
    assert math.isclose(loss_b2 - loss_b1, math.log(64.0), abs_tol=1e-12)  # dobra exatamente!

    expected = round(loss_b1, 4)
    assert expected == 4.1589

    trap_log2 = math.log2(B1)               # 6.0000
    trap_log10 = round(math.log10(B1), 4)   # 1.8062
    trap_half = round(0.5 * loss_b1, 4)     # 2.0794
    trap_double = round(2.0 * loss_b1, 4)   # 8.3178
    trap_bm1 = round(math.log(B1 - 1), 4)   # 4.1431

    assert_disjoint_traps(
        expected=expected,
        exp_tol=0.005,
        traps=[
            (trap_log2, 0.01),
            (trap_log10, 0.01),
            (trap_half, 0.01),
            (trap_double, 0.01),
            (trap_bm1, 0.005),
        ],
        label="cap04-ex-01",
    )
    return expected


def verify_ex_02() -> float:
    """Ex 2: probabilidades softmax e fator de amplificação da repulsão P_01 / P_02."""
    c = torch.tensor([0.70, 0.50, 0.10], dtype=torch.float64)
    tau = 0.10
    S = c / tau  # [7.0, 5.0, 1.0]
    P = F.softmax(S, dim=-1)
    assert math.isclose(P[0].item(), 0.878878, abs_tol=1e-5)
    assert math.isclose(P[1].item(), 0.118943, abs_tol=1e-5)
    assert math.isclose(P[2].item(), 0.002179, abs_tol=1e-5)

    ratio = (P[1] / P[2]).item()
    assert math.isclose(ratio, math.exp(4.0), rel_tol=1e-12)
    expected = round(ratio, 4)
    assert expected == 54.5982

    # Com tau = 0.20, a razão cai para exp(2) ~ 7.3891 (fator de queda exp(2) ~ 7.39x)
    P_20 = F.softmax(c / 0.20, dim=-1)
    ratio_20 = (P_20[1] / P_20[2]).item()
    assert math.isclose(ratio_20, math.exp(2.0), rel_tol=1e-12)
    assert math.isclose(ratio / ratio_20, math.exp(2.0), rel_tol=1e-12)

    trap_linear_ratio = 0.50 / 0.10                   # 5.0
    trap_no_tau = round(math.exp(0.40), 4)            # 1.4918
    trap_mul_tau = round(math.exp(0.40 * 0.10), 4)    # 1.0408
    trap_pos_hard = round(math.exp(2.0), 4)           # 7.3891
    trap_pos_easy = round(math.exp(6.0), 4)           # 403.4288

    assert_disjoint_traps(
        expected=expected,
        exp_tol=0.05,
        traps=[
            (trap_linear_ratio, 0.05),
            (trap_no_tau, 0.05),
            (trap_mul_tau, 0.05),
            (trap_pos_hard, 0.05),
            (trap_pos_easy, 0.5),
        ],
        label="cap04-ex-02",
    )
    return expected


def verify_ex_03() -> None:
    """Ex 3: cadeia de variação (shift em S, embutimento gap em S^{d_e} e quebra em MSE)."""
    torch.manual_seed(9)
    B, d_e = 6, 8
    tau = 0.07
    V = F.normalize(torch.randn(B, d_e, dtype=torch.float64), p=2, dim=-1)
    T = F.normalize(torch.randn(B, d_e, dtype=torch.float64), p=2, dim=-1)
    S = (V @ T.T) / tau
    labels = torch.arange(B)

    # (a) Deslocamento aditivo constante c = -13.7
    c = -13.7
    assert torch.allclose(F.softmax(S, dim=-1), F.softmax(S + c, dim=-1), atol=1e-12)
    l1 = 0.5 * (F.cross_entropy(S, labels) + F.cross_entropy(S.T, labels))
    l2 = 0.5 * (F.cross_entropy(S + c, labels) + F.cross_entropy((S + c).T, labels))
    assert torch.allclose(l1, l2, atol=1e-12)

    # (b) Embutimento com delta = 0.60
    delta = 0.60
    Vg, Tg = apply_orthogonal_gap(V, T, delta)
    tau_p = (1.0 - delta * delta) * tau
    Sg = (Vg @ Tg.T) / tau_p
    lg = 0.5 * (F.cross_entropy(Sg, labels) + F.cross_entropy(Sg.T, labels))
    assert torch.allclose(l1, lg, atol=1e-12)

    # (c) Quebra na MSE: para v_i = t_i, ||v - t||^2 = 0, mas ||v_gap - t_gap||^2 = (2*delta)^2 = 4*delta^2
    V_eq = V.clone()
    T_eq = V.clone()
    Vg_eq, Tg_eq = apply_orthogonal_gap(V_eq, T_eq, delta)
    mse_orig = (V_eq - T_eq).pow(2).sum(dim=-1).mean().item()
    mse_gap = (Vg_eq - Tg_eq).pow(2).sum(dim=-1).mean().item()
    assert math.isclose(mse_orig, 0.0, abs_tol=1e-12)
    assert math.isclose(mse_gap, 4.0 * delta * delta, abs_tol=1e-12)
    assert math.isclose(mse_gap, 1.44, abs_tol=1e-12)


def verify_ex_04() -> None:
    """Ex 4: verificação das 3 afirmações do claim_eval."""
    # (a) Falsa: argmax invariante sob tau > 0
    scores = torch.tensor([0.32, 0.28, 0.15, -0.04], dtype=torch.float64)
    assert torch.argmax(scores / 0.07).item() == torch.argmax(scores / 0.01).item() == 0
    p_07 = F.softmax(scores / 0.07, dim=-1)
    p_01 = F.softmax(scores / 0.01, dim=-1)
    assert p_01[0].item() > p_07[0].item()  # calibração muda, mas argmax não muda

    # (b) Falsa: contraexemplo 2x2 assimétrico com S_00 = 3.0, S_01 = 2.0, S_10 = 0.0, S_11 = 1.0
    labels = torch.arange(2)
    S_asym = torch.tensor([[3.0, 2.0], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    l_i2t = F.cross_entropy(S_asym, labels)
    l_t2i = F.cross_entropy(S_asym.T, labels)
    assert abs(l_i2t.item() - 0.3132616875) < 1e-6
    assert abs(l_t2i.item() - 0.6809244200) < 1e-6
    assert abs(l_i2t.item() - l_t2i.item()) > 0.36
    (g_i2t,) = torch.autograd.grad(l_i2t, S_asym, retain_graph=True)
    (g_sym,) = torch.autograd.grad(0.5 * (l_i2t + l_t2i), S_asym)
    assert (g_i2t - g_sym).abs().max().item() > 0.10

    # (c) Falsa: bag-of-words linear soma vetores de palavras -> comutativo!
    e_gato = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    e_mesa = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    e_sobre = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    bow_a = F.normalize(e_gato + e_sobre + e_mesa, p=2, dim=0)
    bow_b = F.normalize(e_mesa + e_sobre + e_gato, p=2, dim=0)
    assert torch.allclose(bow_a, bow_b, atol=1e-12)


def verify_ex_05() -> None:
    """Ex 5: síntese intercalada (Cap. 01 + Cap. 03 + Cap. 04) em ViT-L/14 336x336."""
    H, W, P = 336, 336, 14
    n_v = (H // P) * (W // P)
    assert n_v == 576
    d_clip_vit = 1024
    d_clip_proj = 768
    # Taxa de compressão escalar de (576 x 1024) para (1 x 768):
    scalars_grid = n_v * d_clip_vit
    scalars_cls = 1 * d_clip_proj
    assert scalars_grid == 589_824
    assert scalars_cls == 768
    assert scalars_grid // scalars_cls == 768  # exato 768x!
    # E em contagem de tokens: 576x menos tokens (576 -> 1).

    # Fusão dual-encoder CLIP ViT-L/14 (1024) + DINOv2 ViT-L/14 (1024) preservando N_v = 576:
    d_concat = 1024 + 1024
    assert d_concat == 2048
    # Com 4 register tokens no DINOv2 descartados antes da concatenação, N_v permanece 576.


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Confere expected e disjunção estrita de traps contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
            f"Divergência em {bid}: calculado={computed_by_block_id[bid]} vs expected={expected}"
        )
        traps = item.get("traps") or []
        intervals: list[tuple[str, float, float]] = [("expected", expected, tol)]
        for idx, trap in enumerate(traps):
            t_val = float(trap["value"])
            t_tol = float(trap.get("tol_abs") or 1e-9)
            for prev_name, prev_val, prev_tol in intervals:
                assert _intervals_disjoint(prev_val, prev_tol, t_val, t_tol), (
                    f"Sobreposição em {bid}: {prev_name}=({prev_val}, +-{prev_tol}) "
                    f"colide com trap[{idx}]=({t_val}, +-{t_tol})"
                )
            intervals.append((f"trap[{idx}]", t_val, t_tol))
        checked += 1

    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_worked_example()
    verify_gradient_proposition()
    verify_modality_gap_and_codewalk()
    verify_checkpoints()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    local_checks = [
        {
            "blockId": "cap04-ex-01",
            "expected": 4.1589,
            "tol_abs": 0.005,
            "traps": [
                {"value": 6.0, "tol_abs": 0.01},
                {"value": 1.8062, "tol_abs": 0.01},
                {"value": 2.0794, "tol_abs": 0.01},
                {"value": 8.3178, "tol_abs": 0.01},
                {"value": 4.1431, "tol_abs": 0.005},
            ],
        },
        {
            "blockId": "cap04-ex-02",
            "expected": 54.5982,
            "tol_abs": 0.05,
            "traps": [
                {"value": 5.0, "tol_abs": 0.05},
                {"value": 1.4918, "tol_abs": 0.05},
                {"value": 1.0408, "tol_abs": 0.05},
                {"value": 7.3891, "tol_abs": 0.05},
                {"value": 403.4288, "tol_abs": 0.5},
            ],
        },
    ]
    computed = {
        "cap04-ex-01": ex01_val,
        "cap04-ex-02": ex02_val,
    }
    if not os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON"):
        os.environ["ESTANTE_NUMERIC_CHECKS_JSON"] = json.dumps(local_checks)
    validate_env_numeric_checks(computed)
    print("cap04_verify.py: todas as verificacoes do cap04 passaram com sucesso.")


if __name__ == "__main__":
    main()
