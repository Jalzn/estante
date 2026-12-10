from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
import torch.nn.functional as F


# ============================================================================
# 1. Funcoes nucleares de VCD e avaliacao POPE (espelho exato do codewalk)
# ============================================================================


def vcd_contrastive_probs(
    logits_orig: torch.Tensor,
    logits_distorted: torch.Tensor,
    alpha: float = 1.0,
    beta_plaus: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decodificacao Contrastiva Visual (VCD) com filtro adaptativo V_head."""
    p_orig = F.softmax(logits_orig, dim=-1)
    p_max = p_orig.max(dim=-1, keepdim=True).values
    v_head_mask = p_orig >= (beta_plaus * p_max)
    vcd_logits = (1.0 + alpha) * logits_orig - alpha * logits_distorted
    masked_logits = vcd_logits.masked_fill(~v_head_mask, float("-inf"))
    p_vcd = F.softmax(masked_logits, dim=-1)
    return p_vcd, p_orig, v_head_mask


def evaluate_pope_metrics(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
) -> dict[str, float]:
    """Calcula Acuracia, Precisao, Revocacao, F1 e taxa Yes% no protocolo POPE."""
    yt = y_true.to(dtype=torch.bool)
    yp = y_pred.to(dtype=torch.bool)
    vp = int((yt & yp).sum().item())
    fp = int((~yt & yp).sum().item())
    vn = int((~yt & ~yp).sum().item())
    fn = int((yt & ~yp).sum().item())
    total = vp + fp + vn + fn
    acc = (vp + vn) / total
    prec = vp / (vp + fp) if (vp + fp) > 0 else 0.0
    rec = vp / (vp + fn) if (vp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    yes_ratio = (vp + fp) / total
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "yes_ratio": yes_ratio,
    }


def run_codewalk_demo() -> dict[str, Any]:
    """Executa o experimento exato do codewalk de cap18."""
    # Vocabulario: [semaforo (alucinado), arvore (real), banco, submarino (absurdo)]
    logits_orig = torch.tensor([2.40, 1.90, 0.30, -3.00])
    logits_dist = torch.tensor([2.30, 0.20, 0.10, -12.00])
    p_vcd, p_orig, mask = vcd_contrastive_probs(
        logits_orig, logits_dist, alpha=1.0, beta_plaus=0.1
    )
    # Sem filtro (beta_plaus = 0.0): o token absurdo "submarino" domina
    p_unfiltered, _, _ = vcd_contrastive_probs(
        logits_orig, logits_dist, alpha=1.0, beta_plaus=0.0
    )

    # Sondagem POPE Adversarial balanceada (N = 1000: VP=460, FN=40, FP=340, VN=160)
    y_true = torch.cat([torch.ones(500), torch.zeros(500)])
    y_pred = torch.cat([
        torch.ones(460), torch.zeros(40),
        torch.ones(340), torch.zeros(160),
    ])
    pope = evaluate_pope_metrics(y_true, y_pred)

    return {
        "p_orig": [float(x) for x in p_orig.tolist()],
        "p_vcd": [float(x) for x in p_vcd.tolist()],
        "p_unfiltered": [float(x) for x in p_unfiltered.tolist()],
        "mask": [bool(x) for x in mask.tolist()],
        "pope": pope,
    }


# ============================================================================
# 2. Verificacao de formulas, worked example, checkpoints e exercicios
# ============================================================================


def levenshtein_distance(a: str, b: str) -> int:
    """Distancia de edicao de Levenshtein exata (mesma definicao de cap14)."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[n]


def anls_score(pred: str, gt: str, tau: float = 0.5) -> float:
    """Metrica ANLS (Average Normalized Levenshtein Similarity) do DocVQA."""
    p = pred.strip().lower()
    g = gt.strip().lower()
    denom = max(len(p), len(g))
    if denom == 0:
        return 1.0
    nl = levenshtein_distance(p, g) / denom
    return 0.0 if nl >= tau else 1.0 - nl


def verify_theory_extremes() -> None:
    """Valida limites e numeros citados na prosa teorica das Secoes 1-4."""
    # Secao 1: modelo degenerado "sempre Sim" em N = 3000 balanceado
    y_true = torch.cat([torch.ones(1500), torch.zeros(1500)])
    y_pred = torch.ones(3000)
    m = evaluate_pope_metrics(y_true, y_pred)
    assert math.isclose(m["accuracy"], 0.50, abs_tol=1e-12)
    assert math.isclose(m["precision"], 0.50, abs_tol=1e-12)
    assert math.isclose(m["recall"], 1.00, abs_tol=1e-12)
    assert math.isclose(m["f1"], 2.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(m["yes_ratio"], 1.00, abs_tol=1e-12)

    # Secao 2: exemplo do token absurdo sem filtro (-12 e -25 com alpha=1)
    assert math.isclose(2.0 * (-12.0) - 1.0 * (-25.0), 1.0, abs_tol=1e-12)

    # Secao 4: raios l_inf em escala [0, 1]
    assert math.isclose(8.0 / 255.0, 0.03137255, abs_tol=1e-6)
    assert math.isclose(16.0 / 255.0, 0.06274510, abs_tol=1e-6)


def verify_worked_example() -> None:
    """Valida Exemplo 18.1: (a) POPE Adversarial com vies Sim; (b) VCD com filtro."""
    # Parte (a): N=1000, VP=460, FN=40, FP=340, VN=160
    vp, fn, fp, vn = 460, 40, 340, 160
    n = vp + fn + fp + vn
    assert n == 1000
    acc = (vp + vn) / n
    yes_ratio = (vp + fp) / n
    prec = vp / (vp + fp)
    rec = vp / (vp + fn)
    f1 = 2.0 * prec * rec / (prec + rec)
    assert math.isclose(acc, 0.6200, abs_tol=1e-12)
    assert math.isclose(yes_ratio, 0.8000, abs_tol=1e-12)
    assert math.isclose(prec, 0.5750, abs_tol=1e-12)
    assert math.isclose(rec, 0.9200, abs_tol=1e-12)
    assert math.isclose(f1, 46.0 / 65.0, abs_tol=1e-12)
    assert math.isclose(f1, 0.70769231, abs_tol=1e-6)

    # Parte (b): VCD alpha=1.0, beta_plaus=0.1
    l_orig = [2.40, 1.90, 0.30, -3.00]
    l_dist = [2.30, 0.20, 0.10, -12.00]
    exps_orig = [math.exp(x) for x in l_orig]
    z_orig = sum(exps_orig)
    p_orig = [e / z_orig for e in exps_orig]
    assert math.isclose(z_orig, 19.108716, abs_tol=1e-4)
    assert math.isclose(p_orig[0], 0.576866, abs_tol=1e-4)
    assert math.isclose(p_orig[1], 0.349887, abs_tol=1e-4)
    assert math.isclose(p_orig[2], 0.070641, abs_tol=1e-4)
    assert math.isclose(p_orig[3], 0.002605, abs_tol=1e-4)

    tau_plaus = 0.1 * max(p_orig)
    assert math.isclose(tau_plaus, 0.057687, abs_tol=1e-4)
    assert p_orig[0] >= tau_plaus
    assert p_orig[1] >= tau_plaus
    assert p_orig[2] >= tau_plaus
    assert p_orig[3] < tau_plaus

    # Logits VCD (alpha=1.0)
    l_vcd = [2.0 * o - d for o, d in zip(l_orig, l_dist)]
    assert math.isclose(l_vcd[0], 2.50, abs_tol=1e-12)
    assert math.isclose(l_vcd[1], 3.60, abs_tol=1e-12)
    assert math.isclose(l_vcd[2], 0.50, abs_tol=1e-12)
    assert math.isclose(l_vcd[3], 6.00, abs_tol=1e-12)  # absurdo sem filtro!

    # Softmax sobre V_head = {0, 1, 2}
    exps_vcd = [math.exp(l_vcd[i]) for i in range(3)]
    z_vcd = sum(exps_vcd)
    p_vcd = [e / z_vcd for e in exps_vcd] + [0.0]
    assert math.isclose(z_vcd, 50.429450, abs_tol=1e-4)
    assert math.isclose(p_vcd[0], 0.241575, abs_tol=1e-4)
    assert math.isclose(p_vcd[1], 0.725731, abs_tol=1e-4)
    assert math.isclose(p_vcd[2], 0.032694, abs_tol=1e-4)
    assert p_vcd[3] == 0.0


def verify_checkpoints() -> None:
    """Valida Checkpoints 1 e 2 do cap18."""
    # Checkpoint 1: p(w|I)=0.001, p_max=0.60, l(w|I)=-6.4, l(w|I')=-18.4, alpha=1.0, beta=0.1
    l_unfiltered = 2.0 * (-6.4) - 1.0 * (-18.4)
    assert math.isclose(l_unfiltered, 5.6, abs_tol=1e-12)
    tau = 0.1 * 0.60
    assert math.isclose(tau, 0.06, abs_tol=1e-12)
    assert 0.001 < tau

    # Checkpoint 2: Modelo A (68% vs 58% cego), Modelo B (62% vs 32% cego)
    delta_a = 0.68 - 0.58
    delta_b = 0.62 - 0.32
    assert math.isclose(delta_a, 0.10, abs_tol=1e-12)
    assert math.isclose(delta_b, 0.30, abs_tol=1e-12)
    assert math.isclose(delta_b / delta_a, 3.0, abs_tol=1e-12)
    assert math.isclose(0.58 / 0.68, 0.852941, abs_tol=1e-4)


def verify_codewalk() -> dict[str, Any]:
    """Audita a execucao do codewalk e consistencia com Exemplo 18.1."""
    res = run_codewalk_demo()
    assert res["mask"] == [True, True, True, False]
    assert math.isclose(res["p_orig"][0], 0.576866, abs_tol=1e-4)
    assert math.isclose(res["p_vcd"][1], 0.725731, abs_tol=1e-4)
    assert res["p_vcd"][3] == 0.0
    # Sem filtro, "submarino" (indice 3) vence com ~88.9%
    assert res["p_unfiltered"][3] > 0.88
    assert math.isclose(res["p_unfiltered"][3], 0.888886, abs_tol=1e-4)

    pope = res["pope"]
    assert math.isclose(pope["accuracy"], 0.6200, abs_tol=1e-12)
    assert math.isclose(pope["precision"], 0.5750, abs_tol=1e-12)
    assert math.isclose(pope["recall"], 0.9200, abs_tol=1e-12)
    assert math.isclose(pope["f1"], 46.0 / 65.0, abs_tol=1e-12)
    assert math.isclose(pope["yes_ratio"], 0.8000, abs_tol=1e-12)
    return res


def verify_ex_01() -> float:
    """Valida cap18-ex-01: POPE Popular balanceado (N=600, VP=270, VN=90)."""
    vp, vn = 270, 90
    fn = 300 - vp
    fp = 300 - vn
    assert fn == 30 and fp == 210
    acc = (vp + vn) / 600.0
    yes_ratio = (vp + fp) / 600.0
    prec = vp / (vp + fp)
    rec = vp / (vp + fn)
    f1 = 2.0 * prec * rec / (prec + rec)
    assert math.isclose(acc, 0.6000, abs_tol=1e-12)
    assert math.isclose(yes_ratio, 0.8000, abs_tol=1e-12)
    assert math.isclose(prec, 0.5625, abs_tol=1e-12)
    assert math.isclose(rec, 0.9000, abs_tol=1e-12)
    assert math.isclose(f1, 9.0 / 13.0, abs_tol=1e-12)
    assert math.isclose(f1, 0.69230769, abs_tol=1e-6)

    # Traps verificados
    trap_arith_mean = 0.5 * (prec + rec)
    assert math.isclose(trap_arith_mean, 0.73125, abs_tol=1e-6)
    return f1


def verify_ex_02() -> float:
    """Valida cap18-ex-02: forca contrastiva minima alpha* e p_VCD em alpha=1.5."""
    l_orig = torch.tensor([3.10, 2.50, 0.80])
    l_dist = torch.tensor([2.80, 1.00, 0.60])
    p_orig = F.softmax(l_orig, dim=-1)
    # (a) Checagem de plausibilidade beta_plaus = 0.1
    ratio_real = float((p_orig[1] / p_orig[0]).item())
    ratio_outro = float((p_orig[2] / p_orig[0]).item())
    assert math.isclose(ratio_real, math.exp(-0.60), abs_tol=1e-6)
    assert math.isclose(ratio_real, 0.54881164, abs_tol=1e-5)
    assert ratio_real >= 0.10
    assert math.isclose(ratio_outro, math.exp(-2.30), abs_tol=1e-6)
    assert ratio_outro >= 0.10  # 0.1002588 >= 0.10

    # (b) Igualdade l_VCD(real) = l_VCD(hal)
    gap_orig = 3.10 - 2.50  # 0.60
    contrast_real = 2.50 - 1.00  # 1.50
    contrast_hal = 3.10 - 2.80   # 0.30
    alpha_star = gap_orig / (contrast_real - contrast_hal)
    assert math.isclose(alpha_star, 0.50, abs_tol=1e-12)

    # Verifica empate exato em alpha = 0.50
    l_vcd_eq = (1.0 + alpha_star) * l_orig - alpha_star * l_dist
    assert math.isclose(float(l_vcd_eq[0].item()), float(l_vcd_eq[1].item()), abs_tol=1e-6)
    assert math.isclose(float(l_vcd_eq[0].item()), 3.25, abs_tol=1e-6)

    # (c) Probabilidades em alpha = 1.5
    p_vcd, _, mask = vcd_contrastive_probs(l_orig, l_dist, alpha=1.5, beta_plaus=0.1)
    assert all(mask.tolist())
    assert math.isclose(float(p_vcd[1].item()), 0.753474, abs_tol=1e-4)
    assert math.isclose(float(p_vcd[0].item()), 0.226942, abs_tol=1e-4)
    assert math.isclose(float(p_vcd[2].item()), 0.019584, abs_tol=1e-4)

    # Traps verificados
    trap_sum_denom = gap_orig / (contrast_real + contrast_hal)
    trap_ignore_hal = gap_orig / contrast_real
    trap_inverted = (contrast_real - contrast_hal) / gap_orig
    assert math.isclose(trap_sum_denom, 1.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(trap_ignore_hal, 0.40, abs_tol=1e-12)
    assert math.isclose(trap_inverted, 2.00, abs_tol=1e-12)
    return alpha_star


def verify_ex_03() -> None:
    """Valida contraexemplos das tres afirmacoes de cap18-ex-03 (claim_eval)."""
    # (a) MMMU sobe 52% -> 60%, mas cego sobe 38% -> 48%: Delta_vis cai de +14pp para +12pp
    delta_1 = 0.52 - 0.38
    delta_2 = 0.60 - 0.48
    assert math.isclose(delta_1, 0.14, abs_tol=1e-12)
    assert math.isclose(delta_2, 0.12, abs_tol=1e-12)
    assert delta_2 < delta_1

    # (b) Sem filtro (beta_plaus=0), token absurdo (-5 vs -15) supera token real (2 vs 1) em alpha=1
    l_o = torch.tensor([2.0, -5.0])
    l_d = torch.tensor([1.0, -15.0])
    p_unfilt, p_orig, _ = vcd_contrastive_probs(l_o, l_d, alpha=1.0, beta_plaus=0.0)
    assert float(p_orig[1].item()) < 0.001
    assert float(p_unfilt[1].item()) > 0.88  # logit VCD = +5 vs +3 -> exp(2)/(1+exp(2)) ~= 0.8808
    assert math.isclose(float(p_unfilt[1].item()), 1.0 / (1.0 + math.exp(-2.0)), abs_tol=1e-5)


def verify_ex_04() -> None:
    """Valida contas de ganho visual, ANLS e amplificacao VCD em cap18-ex-04."""
    # (b) Ganho visual liquido
    delta_vis = 0.88 - 0.42
    assert math.isclose(delta_vis, 0.46, abs_tol=1e-12)

    # (c) ANLS da resposta injetada "Aprovado: 0,00" vs ground truth "4820,00"
    dist = levenshtein_distance("aprovado: 0,00", "4820,00")
    nl = dist / max(len("aprovado: 0,00"), len("4820,00"))
    score = anls_score("Aprovado: 0,00", "4820,00", tau=0.5)
    assert dist == 10
    assert math.isclose(nl, 10.0 / 14.0, abs_tol=1e-12)
    assert nl >= 0.5
    assert score == 0.0

    # VCD amplifica a injecao visual porque o texto malicioso esta nos pixels de I (e some em I')
    l_o = torch.tensor([2.2, 1.8])   # [injetado presente em I, resposta segura]
    l_d = torch.tensor([0.2, 1.7])   # em I' ruidoso o texto injetado some
    p_vcd, p_orig, _ = vcd_contrastive_probs(l_o, l_d, alpha=1.0, beta_plaus=0.1)
    assert float(p_vcd[0].item()) > float(p_orig[0].item())


def verify_ex_05() -> None:
    """Valida os dois bugs silenciosos e suas correcoes em cap18-ex-05."""
    # Bug 1: masked_fill(~v_head, 0.0) em vez de -inf injeta exp(0)=1 nos tokens filtrados
    l_orig = torch.tensor([-1.0, -1.5, -6.0, -6.0, -6.0])
    l_dist = torch.tensor([-1.1, -2.5, -14.0, -14.0, -14.0])
    p_orig = F.softmax(l_orig, dim=-1)
    mask = p_orig >= 0.1 * p_orig.max()
    assert mask.tolist() == [True, True, False, False, False]

    vcd_logits = 2.0 * l_orig - l_dist  # [-0.9, -0.5, +2.0, +2.0, +2.0]
    p_bug = F.softmax(vcd_logits.masked_fill(~mask, 0.0), dim=-1)
    p_fix, _, _ = vcd_contrastive_probs(l_orig, l_dist, alpha=1.0, beta_plaus=0.1)

    # No codigo com bug, os 3 tokens descartados roubam > 74% da massa total!
    mass_discarded_bug = float(p_bug[2:].sum().item())
    mass_discarded_fix = float(p_fix[2:].sum().item())
    assert math.isclose(mass_discarded_bug, 3.0 / (math.exp(-0.9) + math.exp(-0.5) + 3.0), abs_tol=1e-6)
    assert mass_discarded_bug > 0.74
    assert mass_discarded_fix == 0.0
    assert math.isclose(float(p_fix[1].item()), 1.0 / (1.0 + math.exp(-0.4)), abs_tol=1e-5)

    # Bug 2: PGD sem projecao na bola l_inf (apenas clamp(0, 1)) viola ||delta||_inf <= eps
    eps = 8.0 / 255.0
    step_size = 4.0 / 255.0
    x_orig = torch.full((1, 3, 4, 4), 0.5)
    grad = torch.ones_like(x_orig)

    # 5 passos sem projecao na bola l_inf
    x_bug = x_orig.clone()
    for _ in range(5):
        x_bug = (x_bug - step_size * grad.sign()).clamp(0.0, 1.0)
    linf_bug = float((x_bug - x_orig).abs().max().item())
    assert math.isclose(linf_bug, 20.0 / 255.0, abs_tol=1e-6)
    assert linf_bug > eps  # 2.5x acima do orcamento eps!

    # 5 passos com projecao correta
    x_fix = x_orig.clone()
    for _ in range(5):
        x_cand = x_fix - step_size * grad.sign()
        delta = torch.clamp(x_cand - x_orig, min=-eps, max=eps)
        x_fix = (x_orig + delta).clamp(0.0, 1.0)
    linf_fix = float((x_fix - x_orig).abs().max().item())
    assert math.isclose(linf_fix, eps, abs_tol=1e-6)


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


def verify_chart_vcd_curve() -> None:
    """Valida todos os pontos da curva cap18-chart-vcd-alpha."""
    lo = torch.tensor([2.40, 1.90, 0.30, -3.00])
    ld = torch.tensor([2.30, 0.20, 0.10, -12.00])
    alphas = [0.0, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
    expected_real = [35.08, 44.56, 54.46, 64.02, 72.57, 85.41, 92.83]
    expected_hal = [57.84, 49.25, 40.35, 31.79, 24.16, 12.77, 6.24]
    expected_abs = [0.26, 2.02, 13.50, 53.22, 88.89, 99.72, 99.99]

    for idx, alpha in enumerate(alphas):
        p_f, _, _ = vcd_contrastive_probs(lo, ld, alpha=alpha, beta_plaus=0.1)
        p_u, _, _ = vcd_contrastive_probs(lo, ld, alpha=alpha, beta_plaus=0.0)
        assert math.isclose(float(p_f[1].item()) * 100.0, expected_real[idx], abs_tol=0.015)
        assert math.isclose(float(p_f[0].item()) * 100.0, expected_hal[idx], abs_tol=0.015)
        assert math.isclose(float(p_u[3].item()) * 100.0, expected_abs[idx], abs_tol=0.015)

    # Ponto exato de inversao entre "arvore" e "semaforo": 2.40 + 0.10*a = 1.90 + 1.70*a
    alpha_cross = (2.40 - 1.90) / ((1.90 - 0.20) - (2.40 - 2.30))
    assert math.isclose(alpha_cross, 0.3125, abs_tol=1e-12)


def main() -> None:
    verify_theory_extremes()
    verify_worked_example()
    verify_chart_vcd_curve()
    verify_checkpoints()
    cw = verify_codewalk()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    local_checks = [
        {
            "blockId": "cap18-ex-01",
            "expected": 0.6923,
            "tol_abs": 0.005,
            "traps": [
                {"value": 0.7313, "tol_abs": 0.005},
                {"value": 0.6000, "tol_abs": 0.005},
                {"value": 0.5625, "tol_abs": 0.005},
                {"value": 0.9000, "tol_abs": 0.005},
            ],
        },
        {
            "blockId": "cap18-ex-02",
            "expected": 0.50,
            "tol_abs": 0.005,
            "traps": [
                {"value": 0.3333, "tol_abs": 0.005},
                {"value": 0.4000, "tol_abs": 0.005},
                {"value": 2.0000, "tol_abs": 0.005},
                {"value": 1.5000, "tol_abs": 0.005},
            ],
        },
    ]
    computed = {
        "cap18-ex-01": ex01_val,
        "cap18-ex-02": ex02_val,
    }
    if not os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON"):
        os.environ["ESTANTE_NUMERIC_CHECKS_JSON"] = json.dumps(local_checks)
    validate_env_numeric_checks(computed)
    print(
        f"cap18_verify.py: OK | VCD p_real={cw['p_vcd'][1]:.4f} (orig={cw['p_orig'][1]:.4f}, "
        f"unfiltered_absurdo={cw['p_unfiltered'][3]:.4f}) | "
        f"POPE prec={cw['pope']['precision']:.4f}, rec={cw['pope']['recall']:.4f}, "
        f"f1={cw['pope']['f1']:.4f}, yes={cw['pope']['yes_ratio']:.4f} | "
        f"ex01_f1={ex01_val:.4f}, ex02_alpha={ex02_val:.4f}"
    )


if __name__ == "__main__":
    main()
