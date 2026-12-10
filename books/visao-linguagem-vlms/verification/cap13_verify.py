from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
import torch.nn.functional as F


# ============================================================================
# 1. Funcoes nucleares de DPO, mDPO e GRPO visual (espelho exato do codewalk)
# ============================================================================


def dpo_loss(
    lp_w: torch.Tensor,
    lp_l: torch.Tensor,
    ref_w: torch.Tensor,
    ref_l: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perda DPO padrao sobre respostas preferida e rejeitada com imagem fixa."""
    r_w = beta * (lp_w - ref_w)
    r_l = beta * (lp_l - ref_l)
    delta_resp = r_w - r_l
    return -F.logsigmoid(delta_resp).mean(), delta_resp


def mdpo_loss(
    lp_w: torch.Tensor,
    lp_l: torch.Tensor,
    lp_w_corrupt: torch.Tensor,
    ref_w: torch.Tensor,
    ref_l: torch.Tensor,
    ref_w_corrupt: torch.Tensor,
    beta: float = 0.1,
    delta_anc: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perda mDPO = L_DPO + L_CoPO + L_anc (Wang et al., 2024)."""
    r_w = beta * (lp_w - ref_w)
    r_l = beta * (lp_l - ref_l)
    r_w_corrupt = beta * (lp_w_corrupt - ref_w_corrupt)
    l_dpo = -F.logsigmoid(r_w - r_l).mean()
    l_copo = -F.logsigmoid(r_w - r_w_corrupt).mean()
    l_anc = -F.logsigmoid(r_w - delta_anc).mean()
    return l_dpo + l_copo + l_anc, l_dpo, l_copo, l_anc


def grpo_visual_step(
    lp_new: torch.Tensor,
    lp_old: torch.Tensor,
    lp_ref: torch.Tensor,
    rewards: torch.Tensor,
    eps_clip: float = 0.2,
    beta_kl: float = 0.04,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Passo GRPO sem rede critica: vantagem no grupo + recorte + KL nao negativa."""
    mean_r = rewards.mean()
    std_r = rewards.std(unbiased=False)
    adv = (rewards - mean_r) / (std_r + eps)
    rho = torch.exp(lp_new - lp_old)
    adv_col = adv.unsqueeze(-1)
    unclipped = rho * adv_col
    clipped = torch.clamp(rho, 1.0 - eps_clip, 1.0 + eps_clip) * adv_col
    log_ratio_ref = lp_ref - lp_new
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
    obj = torch.minimum(unclipped, clipped) - beta_kl * kl
    return -obj.mean(), adv, kl.mean()


def run_codewalk_demo() -> dict[str, Any]:
    """Executa o experimento exato do codewalk de cap13."""
    s_vis = torch.tensor(0.0, requires_grad=True)
    lp_w = -12.0 + s_vis
    lp_l = torch.tensor(-42.0)
    lp_w_corrupt = torch.tensor(-12.0)
    ref_w = torch.tensor(-10.0)
    ref_l = torch.tensor(-10.0)
    ref_w_corrupt = torch.tensor(-10.0)

    l_dpo, delta_resp = dpo_loss(lp_w, lp_l, ref_w, ref_l, beta=0.1)
    g_dpo = torch.autograd.grad(l_dpo, s_vis, retain_graph=True)[0]

    l_mdpo, l_d, l_c, l_a = mdpo_loss(
        lp_w, lp_l, lp_w_corrupt, ref_w, ref_l, ref_w_corrupt,
        beta=0.1, delta_anc=0.5,
    )
    g_mdpo = torch.autograd.grad(l_mdpo, s_vis)[0]

    torch.manual_seed(13)
    lp_old = torch.tensor([
        [-0.80, -0.60, -0.50],
        [-0.90, -0.70, -0.60],
        [-1.10, -0.80, -0.70],
        [-1.20, -0.90, -0.80],
    ])
    lp_new = lp_old + torch.tensor([
        [0.10, 0.05, 0.00],
        [0.05, 0.00, -0.05],
        [-0.10, -0.05, 0.00],
        [-0.15, -0.10, -0.05],
    ])
    lp_ref = lp_old - 0.05
    rewards = torch.tensor([1.0, 0.8, 0.2, 0.0])

    grpo_loss, adv, kl_mean = grpo_visual_step(
        lp_new, lp_old, lp_ref, rewards, eps_clip=0.2, beta_kl=0.04,
    )
    return {
        "l_dpo": float(l_dpo.item()),
        "l_copo": float(l_c.item()),
        "l_anc": float(l_a.item()),
        "l_mdpo": float(l_mdpo.item()),
        "delta_resp": float(delta_resp.item()),
        "g_dpo": float(g_dpo.item()),
        "g_mdpo": float(g_mdpo.item()),
        "grad_ratio": float(abs(g_mdpo.item()) / abs(g_dpo.item())),
        "grpo_loss": float(grpo_loss.item()),
        "adv": [float(x) for x in adv.tolist()],
        "kl_mean": float(kl_mean.item()),
    }


# ============================================================================
# 2. Verificacao de formulas, worked example, checkpoints e exercicios
# ============================================================================


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def softplus_neg(z: float) -> float:
    """-log(sigmoid(z)) = log(1 + exp(-z))."""
    return math.log1p(math.exp(-z)) if z >= 0.0 else -z + math.log1p(math.exp(z))


def verify_worked_example() -> None:
    """Valida Exemplo 13.1: (a) DPO vs mDPO e gradiente visual; (b) vantagens GRPO (G=4)."""
    beta = 0.10
    delta_anc = 0.50
    r_w = beta * (-12.0 - (-10.0))
    r_l = beta * (-42.0 - (-10.0))
    r_w_tilde = beta * (-12.0 - (-10.0))
    assert math.isclose(r_w, -0.20, abs_tol=1e-12)
    assert math.isclose(r_l, -3.20, abs_tol=1e-12)
    assert math.isclose(r_w_tilde, -0.20, abs_tol=1e-12)

    delta_resp = r_w - r_l
    delta_img = r_w - r_w_tilde
    assert math.isclose(delta_resp, 3.00, abs_tol=1e-12)
    assert math.isclose(delta_img, 0.00, abs_tol=1e-12)

    l_dpo = softplus_neg(delta_resp)
    l_copo = softplus_neg(delta_img)
    l_anc = softplus_neg(r_w - delta_anc)
    l_mdpo = l_dpo + l_copo + l_anc

    assert math.isclose(l_dpo, 0.04858735, abs_tol=1e-5)
    assert math.isclose(l_copo, math.log(2.0), abs_tol=1e-12)
    assert math.isclose(l_copo, 0.69314718, abs_tol=1e-5)
    assert math.isclose(l_anc, 1.10318605, abs_tol=1e-5)
    assert math.isclose(l_mdpo, 1.84492058, abs_tol=1e-5)
    assert math.isclose(l_mdpo / l_dpo, 37.9712, abs_tol=1e-2)

    w_dpo = sigmoid(-delta_resp)
    w_copo = sigmoid(-delta_img)
    w_anc = sigmoid(delta_anc - r_w)
    assert math.isclose(w_dpo, 0.04742587, abs_tol=1e-5)
    assert math.isclose(w_copo, 0.50000000, abs_tol=1e-12)
    assert math.isclose(w_anc, 0.66818777, abs_tol=1e-5)

    g_dpo = -beta * w_dpo
    g_mdpo = -beta * (w_dpo + w_copo + w_anc)
    assert math.isclose(g_dpo, -0.00474259, abs_tol=1e-6)
    assert math.isclose(g_mdpo, -0.12156136, abs_tol=1e-6)
    assert math.isclose(abs(g_mdpo) / abs(g_dpo), 25.6319, abs_tol=1e-2)

    # Caso de invariancia pura onde s_vis so separa I de I_tilde (dDelta_resp/ds_vis = 0)
    g_copo_only = -beta * w_copo
    assert math.isclose(g_copo_only, -0.0500, abs_tol=1e-12)

    # Parte (b): GRPO G = 4 com R_i = 0.8 * R_exat + 0.2 * R_fmt
    rewards = [1.0, 0.8, 0.2, 0.0]
    mean_r = sum(rewards) / 4.0
    var_r = sum((r - mean_r) ** 2 for r in rewards) / 4.0
    std_r = math.sqrt(var_r)
    assert math.isclose(mean_r, 0.50, abs_tol=1e-12)
    assert math.isclose(var_r, 0.17, abs_tol=1e-12)
    assert math.isclose(std_r, 0.41231056, abs_tol=1e-6)

    advs = [(r - mean_r) / (std_r + 1e-8) for r in rewards]
    assert math.isclose(advs[0], 1.212678, abs_tol=1e-4)
    assert math.isclose(advs[1], 0.727607, abs_tol=1e-4)
    assert math.isclose(advs[2], -0.727607, abs_tol=1e-4)
    assert math.isclose(advs[3], -1.212678, abs_tol=1e-4)
    assert abs(sum(advs)) < 1e-12


def verify_checkpoints() -> None:
    """Valida Checkpoints 1 e 2 do cap13."""
    # Checkpoint 1: r_w = +1.50, r_l = -1.50, r_w_tilde = +1.50, delta_anc = 0.50
    l_dpo = softplus_neg(1.50 - (-1.50))
    l_copo = softplus_neg(1.50 - 1.50)
    l_anc = softplus_neg(1.50 - 0.50)
    assert math.isclose(l_dpo, 0.048587, abs_tol=1e-4)
    assert math.isclose(l_copo, 0.693147, abs_tol=1e-4)
    assert math.isclose(l_anc, 0.313262, abs_tol=1e-4)
    assert l_copo > l_anc > l_dpo

    # Checkpoint 2: todas as recompensas iguais R = [1, 1, 1, 1] -> A_i = 0
    r_all = torch.ones(4)
    adv_all = (r_all - r_all.mean()) / (r_all.std(unbiased=False) + 1e-8)
    assert torch.allclose(adv_all, torch.zeros(4), atol=1e-12)


def verify_codewalk() -> dict[str, Any]:
    """Audita a execucao do codewalk e consistencia com Exemplo 13.1."""
    res = run_codewalk_demo()
    assert math.isclose(res["l_dpo"], 0.04858735, abs_tol=1e-5)
    assert math.isclose(res["l_copo"], 0.69314718, abs_tol=1e-5)
    assert math.isclose(res["l_anc"], 1.10318605, abs_tol=1e-5)
    assert math.isclose(res["l_mdpo"], 1.84492058, abs_tol=1e-5)
    assert math.isclose(res["g_dpo"], -0.00474259, abs_tol=1e-6)
    assert math.isclose(res["g_mdpo"], -0.12156136, abs_tol=1e-6)
    assert math.isclose(res["grad_ratio"], 25.6319, abs_tol=1e-2)
    assert abs(sum(res["adv"])) < 1e-6
    assert res["kl_mean"] >= 0.0
    return res


def verify_ex_01() -> float:
    """Valida cap13-ex-01: perda CoPO e razao de pesos de gradiente."""
    beta = 0.20
    r_w = beta * 2.0
    r_l = beta * (-8.0)
    r_w_tilde = beta * 1.5
    assert math.isclose(r_w, 0.40, abs_tol=1e-12)
    assert math.isclose(r_l, -1.60, abs_tol=1e-12)
    assert math.isclose(r_w_tilde, 0.30, abs_tol=1e-12)

    delta_resp = r_w - r_l
    delta_img = r_w - r_w_tilde
    assert math.isclose(delta_resp, 2.00, abs_tol=1e-12)
    assert math.isclose(delta_img, 0.10, abs_tol=1e-12)

    l_copo = softplus_neg(delta_img)
    l_dpo = softplus_neg(delta_resp)
    w_copo = sigmoid(-delta_img)
    w_dpo = sigmoid(-delta_resp)
    assert math.isclose(l_copo, 0.64439666, abs_tol=1e-5)
    assert math.isclose(l_dpo, 0.12692801, abs_tol=1e-5)
    assert math.isclose(w_copo, 0.47502081, abs_tol=1e-5)
    assert math.isclose(w_dpo, 0.11920292, abs_tol=1e-5)
    assert math.isclose(w_copo / w_dpo, 3.9850, abs_tol=1e-2)

    # Traps verificados
    trap_no_beta = softplus_neg(2.0 - 1.5)
    trap_sigmoid_only = sigmoid(0.10)
    trap_inverted_sign = softplus_neg(-0.10)
    trap_dpo_instead = l_dpo
    assert math.isclose(trap_no_beta, 0.47407698, abs_tol=1e-4)
    assert math.isclose(trap_sigmoid_only, 0.52497919, abs_tol=1e-4)
    assert math.isclose(trap_inverted_sign, 0.74439666, abs_tol=1e-4)
    assert math.isclose(trap_dpo_instead, 0.12692801, abs_tol=1e-4)
    return l_copo


def verify_ex_02() -> float:
    """Valida cap13-ex-02: vantagem normalizada e objetivo recortado GRPO com IoU."""
    rewards = [0.90, 0.50, 0.30, 0.30]
    mean_r = sum(rewards) / 4.0
    var_r = sum((r - mean_r) ** 2 for r in rewards) / 4.0
    std_r = math.sqrt(var_r)
    assert math.isclose(mean_r, 0.50, abs_tol=1e-12)
    assert math.isclose(var_r, 0.06, abs_tol=1e-12)
    assert math.isclose(std_r, 0.24494897, abs_tol=1e-6)

    a1 = (0.90 - mean_r) / (std_r + 1e-8)
    assert math.isclose(a1, 1.63299316, abs_tol=1e-5)

    rho = 1.35
    eps_clip = 0.20
    beta_kl = 0.05
    surr = min(rho * a1, min(max(rho, 1.0 - eps_clip), 1.0 + eps_clip) * a1)
    assert math.isclose(surr, 1.20 * a1, abs_tol=1e-9)

    q_ref = 0.80  # pi_ref / pi_theta
    kl_schulman = q_ref - math.log(q_ref) - 1.0
    assert kl_schulman > 0.0
    assert math.isclose(kl_schulman, 0.02314355, abs_tol=1e-6)

    token_obj = surr - beta_kl * kl_schulman
    assert math.isclose(token_obj, 1.95843462, abs_tol=1e-5)

    # Traps verificados
    trap_unclipped = rho * a1 - beta_kl * kl_schulman
    std_sample = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / 3.0)
    a1_sample = (0.90 - mean_r) / (std_sample + 1e-8)
    trap_sample_std = 1.20 * a1_sample - beta_kl * kl_schulman
    trap_a1_only = a1
    trap_no_std = 1.20 * (0.90 - mean_r) - beta_kl * kl_schulman
    assert math.isclose(trap_unclipped, 2.20338359, abs_tol=1e-4)
    assert math.isclose(trap_sample_std, 1.69589903, abs_tol=1e-4)
    assert math.isclose(trap_a1_only, 1.63299316, abs_tol=1e-4)
    assert math.isclose(trap_no_std, 0.47884282, abs_tol=1e-4)
    return token_obj


def verify_ex_03() -> None:
    """Valida contraexemplo numerico da afirmacao (a) no cap13-ex-03."""
    # L_DPO = 0.02 -> delta_resp = -log(exp(0.02) - 1) ~= 3.902
    # Exemplo: r_w = -0.50 (caiu abaixo de pi_ref!), r_l = -4.50, r_w_tilde = -0.50
    delta_resp = (-0.50) - (-4.50)
    l_dpo = softplus_neg(delta_resp)
    delta_img = (-0.50) - (-0.50)
    assert l_dpo < 0.02
    assert delta_img == 0.0


def verify_ex_04() -> None:
    """Valida a invariancia/cancelamento de tokens de prompt em cap13-ex-04(c)."""
    # Se incluirmos log p(x | I) em ambos l_theta(I, x, y_w) e l_theta(I_tilde, x, y_w),
    # a diferenca em L_CoPO absorve log p(x | I) - log p(x | I_tilde), poluindo o sinal de y_w.
    # Em L_DPO (imagem I fixa), log p(x | I) cancela em r_w - r_l, mas NAO cancela em L_anc nem em L_CoPO!
    lp_x_real, lp_x_corrupt = -5.0, -9.0
    lp_yw_real, lp_yw_corrupt = -10.0, -10.0  # politica ignora imagem na resposta y_w!
    beta = 0.10
    # Sem bug (mascarado apenas em y_w):
    delta_img_clean = beta * ((lp_yw_real - (-10.0)) - (lp_yw_corrupt - (-10.0)))
    # Com bug (somando prompt x):
    delta_img_bug = beta * (((lp_x_real + lp_yw_real) - (-15.0)) - ((lp_x_corrupt + lp_yw_corrupt) - (-15.0)))
    assert delta_img_clean == 0.0
    assert math.isclose(delta_img_bug, 0.40, abs_tol=1e-12)


def verify_ex_05() -> None:
    """Valida os dois bugs silenciosos no codigo do cap13-ex-05."""
    # Bug 1: l_anc = -F.logsigmoid(r_w + delta_anc) desloca o piso de +delta_anc para -delta_anc
    r_w = torch.tensor(-0.40)
    delta_anc = 0.50
    l_anc_bug = float(-F.logsigmoid(r_w + delta_anc).item())
    l_anc_fix = float(-F.logsigmoid(r_w - delta_anc).item())
    # Em r_w = -0.40, o bug ve argumento +0.10 (quase satisfeito), enquanto o correto ve -0.90 (penalidade forte)
    assert l_anc_bug < 0.65 and l_anc_fix > 1.24

    # Bug 2: kl_bug = lp_ref - lp_new fica negativo quando lp_new > lp_ref, virando bonus!
    lp_ref = torch.tensor(-2.0)
    lp_new = torch.tensor(-0.5)
    kl_bug = float((lp_ref - lp_new).item())
    log_r = lp_ref - lp_new
    kl_fix = float((torch.exp(log_r) - log_r - 1.0).item())
    assert kl_bug == -1.5 < 0.0
    assert kl_fix > 0.72  # estritamente nao negativo pela desigualdade e^u - u - 1 >= 0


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
    verify_worked_example()
    verify_checkpoints()
    cw = verify_codewalk()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    local_checks = [
        {
            "blockId": "cap13-ex-01",
            "expected": 0.6444,
            "tol_abs": 0.005,
            "traps": [
                {"value": 0.4741, "tol_abs": 0.005},
                {"value": 0.5250, "tol_abs": 0.005},
                {"value": 0.7444, "tol_abs": 0.005},
                {"value": 0.1269, "tol_abs": 0.005},
            ],
        },
        {
            "blockId": "cap13-ex-02",
            "expected": 1.9584,
            "tol_abs": 0.005,
            "traps": [
                {"value": 2.2034, "tol_abs": 0.005},
                {"value": 1.6959, "tol_abs": 0.005},
                {"value": 1.6330, "tol_abs": 0.005},
                {"value": 0.4788, "tol_abs": 0.005},
            ],
        },
    ]
    computed = {
        "cap13-ex-01": ex01_val,
        "cap13-ex-02": ex02_val,
    }
    if not os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON"):
        os.environ["ESTANTE_NUMERIC_CHECKS_JSON"] = json.dumps(local_checks)
    validate_env_numeric_checks(computed)
    print(
        f"cap13_verify.py: OK | DPO={cw['l_dpo']:.4f}, mDPO={cw['l_mdpo']:.4f} "
        f"(CoPO={cw['l_copo']:.4f}, anc={cw['l_anc']:.4f}) | "
        f"g_dpo={cw['g_dpo']:.5f}, g_mdpo={cw['g_mdpo']:.5f} (ratio={cw['grad_ratio']:.1f}x) | "
        f"GRPO loss={cw['grpo_loss']:.4f}, kl={cw['kl_mean']:.5f} | "
        f"ex01={ex01_val:.4f}, ex02={ex02_val:.4f}"
    )


if __name__ == "__main__":
    main()
