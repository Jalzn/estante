"""Verificação computacional integral do Capítulo 18 (vlms-multimodal).

Valida:
1. Exemplo 18.1 (DDPO / RLHF-V com pesos de segmento).
2. Exemplo 18.2 (Teorema 18.1: likelihood displacement visual, erosão de S_vis e âncoras).
3. Cenários do laboratório interativo vlm-alignment-lab.
4. Exercícios 18.1 a 18.4 (inversão de w_corr, regime sem displacement, resíduo de prefixo, orçamento LoRA).
5. Codewalk executável enxuto em PyTorch puro (ddpo_rlhfv_loss + demo de displacement vs. ancoragem).
"""

from __future__ import annotations

import math
from typing import Dict, Optional
import torch
import torch.nn.functional as F


def sigmoid(z: float) -> float:
    if z >= 0.0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def softplus_neg(z: float) -> float:
    """Calcula -log(sigmoid(z)) = log(1 + exp(-z)) de forma estável."""
    if z >= 0.0:
        return math.log1p(math.exp(-z))
    return -z + math.log1p(math.exp(z))


def ex_18_1() -> Dict[str, float]:
    """Exemplo 18.1: ponderação de segmentos na DDPO (RLHF-V)."""
    n_u = 10
    n_c = 4
    sum_u_w = -0.50  # média -0.05 por token inalterado em y_w
    sum_c_w = 1.80   # média +0.45 por token corrigido em y_w
    sum_u_l = -0.50  # média -0.05 por token inalterado em y_l
    sum_c_l = -2.20  # média -0.55 por token alucinado em y_l
    beta = 2.0       # beta para log-probabilidade normalizada por peso médio

    results: Dict[str, float] = {}
    for w_corr in (1.0, 3.0):
        Z = n_u * 1.0 + n_c * w_corr
        rho_corr = (n_c * w_corr) / Z
        delta_w = (sum_u_w + w_corr * sum_c_w) / Z
        delta_l = (sum_u_l + w_corr * sum_c_l) / Z
        margin = delta_w - delta_l
        loss = softplus_neg(beta * margin)
        grad_w = sigmoid(-beta * margin)

        tag = f"w{int(w_corr)}"
        results[f"{tag}_Z"] = Z
        results[f"{tag}_rho_pct"] = rho_corr * 100.0
        results[f"{tag}_delta_w"] = delta_w
        results[f"{tag}_delta_l"] = delta_l
        results[f"{tag}_margin"] = margin
        results[f"{tag}_loss"] = loss
        results[f"{tag}_grad_w"] = grad_w

    assert math.isclose(results["w1_Z"], 14.0, rel_tol=1e-9)
    assert math.isclose(results["w1_rho_pct"], 28.57142857, rel_tol=1e-6)
    assert math.isclose(results["w1_delta_w"], 1.30 / 14.0, rel_tol=1e-9)
    assert math.isclose(results["w1_delta_l"], -2.70 / 14.0, rel_tol=1e-9)
    assert math.isclose(results["w1_margin"], 4.0 / 14.0, rel_tol=1e-9)

    assert math.isclose(results["w3_Z"], 22.0, rel_tol=1e-9)
    assert math.isclose(results["w3_rho_pct"], 54.54545455, rel_tol=1e-6)
    assert math.isclose(results["w3_delta_w"], 4.90 / 22.0, rel_tol=1e-9)
    assert math.isclose(results["w3_delta_l"], -7.10 / 22.0, rel_tol=1e-9)
    assert math.isclose(results["w3_margin"], 12.0 / 22.0, rel_tol=1e-9)
    assert results["w3_margin"] > results["w1_margin"]
    assert results["w3_loss"] < results["w1_loss"]
    return results


def ex_18_2() -> Dict[str, float]:
    """Exemplo 18.2: Teorema 18.1 — likelihood displacement visual e âncoras."""
    g_w = torch.tensor([1.0, 0.6], dtype=torch.float64)
    g_l = torch.tensor([1.8, 0.2], dtype=torch.float64)
    g_w_crop = torch.tensor([0.4, 0.4], dtype=torch.float64)

    g_diff = g_w - g_l            # (-0.8, 0.4)
    g_vis = g_w - g_w_crop        # (0.6, 0.2)

    norm_gw2 = float(torch.dot(g_w, g_w))
    norm_gl2 = float(torch.dot(g_l, g_l))
    dot_wl = float(torch.dot(g_w, g_l))
    cos_wl = dot_wl / math.sqrt(norm_gw2 * norm_gl2)
    norm_ratio = math.sqrt(norm_gw2 / norm_gl2)

    # Sem âncoras (por unidade de alpha = eta * beta * sigma(-beta * Delta))
    d_ell_w_per_alpha = float(torch.dot(g_w, g_diff))
    d_ell_l_per_alpha = float(torch.dot(g_l, g_diff))
    d_margin_per_alpha = float(torch.dot(g_diff, g_diff))
    d_svis_per_alpha = float(torch.dot(g_vis, g_diff))

    assert math.isclose(norm_gw2, 1.36, rel_tol=1e-9)
    assert math.isclose(norm_gl2, 3.28, rel_tol=1e-9)
    assert math.isclose(dot_wl, 1.92, rel_tol=1e-9)
    assert cos_wl > norm_ratio
    assert math.isclose(d_ell_w_per_alpha, -0.56, rel_tol=1e-9)
    assert math.isclose(d_ell_l_per_alpha, -1.36, rel_tol=1e-9)
    assert math.isclose(d_margin_per_alpha, 0.80, rel_tol=1e-9)
    assert math.isclose(d_svis_per_alpha, -0.40, rel_tol=1e-9)

    # Condições numéricas com beta = 0.2, Delta_vis = 0.0 => c_dpo = beta * 0.5 = 0.1
    # e Delta_img = 0.0 => c_img = beta * 0.5 = 0.1
    beta = 0.2
    c_dpo = beta * sigmoid(0.0)   # 0.10
    c_img = beta * sigmoid(0.0)   # 0.10

    # Limiar mínimo de lambda_NLL (sem lambda_img) para delta ell_w > 0:
    # c_dpo * (-0.56) + lambda_nll * 1.36 > 0 => lambda_nll > 0.056 / 1.36
    lam_nll_min = c_dpo * (-d_ell_w_per_alpha) / norm_gw2

    # Com lambda_nll = 0.06, verificar delta ell_w e delta S_vis (ainda sem lambda_img)
    lam_nll = 0.06
    # Atualização / eta = c_dpo * g_diff + lam_nll * g_w
    upd_nll = c_dpo * g_diff + lam_nll * g_w
    d_ell_w_nll = float(torch.dot(g_w, upd_nll))
    d_svis_nll = float(torch.dot(g_vis, upd_nll))
    assert d_ell_w_nll > 0.0
    # g_vis . g_w = 0.6*1.0 + 0.2*0.6 = 0.72
    assert math.isclose(float(torch.dot(g_vis, g_w)), 0.72, rel_tol=1e-9)
    # Com lam_nll = 0.06: d_svis_nll = 0.1*(-0.40) + 0.06*(0.72) = -0.04 + 0.0432 = +0.0032
    # Mas e se apenas lambda_img for usado (lambda_nll = 0) para restaurar d_svis > 0?
    norm_gvis2 = float(torch.dot(g_vis, g_vis))  # 0.36 + 0.04 = 0.40
    assert math.isclose(norm_gvis2, 0.40, rel_tol=1e-9)
    lam_img_min_alone = c_dpo * (-d_svis_per_alpha) / (c_img * norm_gvis2)
    assert math.isclose(lam_img_min_alone, 1.0, rel_tol=1e-9)

    # Combinação robusta: lam_nll = 0.06 e lam_img = 0.50
    lam_img = 0.50
    upd_both = c_dpo * g_diff + lam_nll * g_w + (lam_img * c_img) * g_vis
    d_ell_w_both = float(torch.dot(g_w, upd_both))
    d_svis_both = float(torch.dot(g_vis, upd_both))
    d_margin_both = float(torch.dot(g_diff, upd_both))
    assert d_ell_w_both > 0.0
    assert d_svis_both > 0.0
    assert d_margin_both > 0.0

    return {
        "norm_gw2": norm_gw2,
        "norm_gl2": norm_gl2,
        "dot_wl": dot_wl,
        "cos_wl": cos_wl,
        "norm_ratio": norm_ratio,
        "d_ell_w": d_ell_w_per_alpha,
        "d_ell_l": d_ell_l_per_alpha,
        "d_margin": d_margin_per_alpha,
        "d_svis": d_svis_per_alpha,
        "lam_nll_min": lam_nll_min,
        "lam_img_min_alone": lam_img_min_alone,
        "d_ell_w_nll": d_ell_w_nll,
        "d_svis_nll": d_svis_nll,
        "d_ell_w_both": d_ell_w_both,
        "d_svis_both": d_svis_both,
        "d_margin_both": d_margin_both,
    }


def verify_lab_scenarios() -> Dict[str, Dict[str, float]]:
    """Valida os 3 cenários do widget vlm-alignment-lab.tsx."""
    unchanged = 10
    corrected = 4
    ref_yw_img = -4.2
    ref_yw_crop = -5.4
    scenarios = {
        "aligned": (0.25, 3.0, 1.8),
        "hard_neg": (0.15, 3.0, -1.6),
        "displacement": (0.06, 1.0, 2.6),
    }
    out: Dict[str, Dict[str, float]] = {}
    for name, (beta, w_corr, delta) in scenarios.items():
        corr_share = (corrected * w_corr) / (unchanged + corrected * w_corr)
        if delta >= 0:
            drag = (1.0 - corr_share) / (0.35 + 4.5 * beta)
            delta_w = (0.62 - 0.85 * drag) * delta
        else:
            delta_w = 0.45 * delta
        delta_l = delta_w - delta
        logp_yw_img = ref_yw_img + delta_w
        disp_pen = max(0.0, -delta_w) if delta > 0 else 0.0
        logp_yw_crop = ref_yw_crop + 0.25 * delta_w + 0.95 * disp_pen
        s_vis = logp_yw_img - logp_yw_crop
        out[name] = {
            "corr_share_pct": corr_share * 100.0,
            "delta_w": delta_w,
            "delta_l": delta_l,
            "s_vis": s_vis,
            "loss": softplus_neg(beta * delta),
            "grad_w": sigmoid(-beta * delta),
        }
    assert out["aligned"]["delta_w"] > 0.0 and out["aligned"]["s_vis"] > 1.0
    assert out["displacement"]["delta_w"] < -0.5 and out["displacement"]["s_vis"] < 0.0
    return out


def ex_18_exercise_1() -> Dict[str, float]:
    """Exercício 18.1 (warmup): inversão de rho_corr para achar w_corr exato."""
    n_u, n_c = 18, 3

    def w_for_target(rho: float) -> float:
        # (n_c * w) / (n_u + n_c * w) = rho  =>  w = (rho / (1 - rho)) * (n_u / n_c)
        return (rho / (1.0 - rho)) * (n_u / n_c)

    w_50 = w_for_target(0.50)
    w_75 = w_for_target(0.75)

    rho_50 = (n_c * w_50) / (n_u + n_c * w_50)
    rho_75 = (n_c * w_75) / (n_u + n_c * w_75)
    z_50 = n_u + n_c * w_50
    z_75 = n_u + n_c * w_75

    assert math.isclose(w_50, 6.0, rel_tol=1e-9)
    assert math.isclose(w_75, 18.0, rel_tol=1e-9)
    assert math.isclose(rho_50, 0.50, rel_tol=1e-9)
    assert math.isclose(rho_75, 0.75, rel_tol=1e-9)
    assert math.isclose(z_50, 36.0, rel_tol=1e-9)
    assert math.isclose(z_75, 72.0, rel_tol=1e-9)
    return {
        "w_50": w_50,
        "z_50": z_50,
        "w_75": w_75,
        "z_75": z_75,
    }


def ex_18_exercise_2() -> Dict[str, float]:
    """Exercício 18.2 (diagnosis): caso limite ortogonal sem likelihood displacement."""
    g_w = torch.tensor([1.0, 0.8], dtype=torch.float64)
    g_l = torch.tensor([0.4, -0.5], dtype=torch.float64)
    g_w_crop = torch.tensor([0.2, 0.1], dtype=torch.float64)

    g_diff = g_w - g_l      # (0.6, 1.3)
    g_vis = g_w - g_w_crop  # (0.8, 0.7)

    norm_gw2 = float(torch.dot(g_w, g_w))        # 1.64
    norm_gl2 = float(torch.dot(g_l, g_l))        # 0.41
    dot_wl = float(torch.dot(g_w, g_l))          # 0.0
    cos_wl = dot_wl / math.sqrt(norm_gw2 * norm_gl2)
    norm_ratio = math.sqrt(norm_gw2 / norm_gl2)  # 2.0

    d_ell_w = float(torch.dot(g_w, g_diff))      # +1.64 > 0
    d_margin = float(torch.dot(g_diff, g_diff))  # +2.05 > 0
    d_svis = float(torch.dot(g_vis, g_diff))     # +1.39 > 0

    assert math.isclose(norm_gw2, 1.64, rel_tol=1e-9)
    assert math.isclose(norm_gl2, 0.41, rel_tol=1e-9)
    assert math.isclose(dot_wl, 0.0, abs_tol=1e-12)
    assert math.isclose(cos_wl, 0.0, abs_tol=1e-12)
    assert math.isclose(norm_ratio, 2.0, rel_tol=1e-9)
    assert cos_wl < norm_ratio
    assert math.isclose(d_ell_w, 1.64, rel_tol=1e-9)
    assert math.isclose(d_margin, 2.05, rel_tol=1e-9)
    assert math.isclose(d_svis, 1.39, rel_tol=1e-9)
    return {
        "norm_gw2": norm_gw2,
        "norm_gl2": norm_gl2,
        "dot_wl": dot_wl,
        "cos_wl": cos_wl,
        "norm_ratio": norm_ratio,
        "d_ell_w": d_ell_w,
        "d_margin": d_margin,
        "d_svis": d_svis,
    }


def ex_18_exercise_3() -> Dict[str, float]:
    """Exercício 18.3 (proof): cancelamento imperfeito de prefixo quando |C_w| != |C_l|."""
    U = 20
    C_w = 2
    C_l = 6
    g_u = 1.0
    res_w1 = U * abs(1.0 / (U + 1.0 * C_w) - 1.0 / (U + 1.0 * C_l)) * g_u
    res_w5 = U * abs(1.0 / (U + 5.0 * C_w) - 1.0 / (U + 5.0 * C_l)) * g_u
    res_w100 = U * abs(1.0 / (U + 100.0 * C_w) - 1.0 / (U + 100.0 * C_l)) * g_u

    corr_coeff_w1 = 1.0 / (U + C_w)
    corr_coeff_w100 = 100.0 / (U + 100.0 * C_w)
    w_star = U / math.sqrt(C_w * C_l)
    res_wstar = U * abs(1.0 / (U + w_star * C_w) - 1.0 / (U + w_star * C_l)) * g_u
    assert res_wstar >= res_w5 >= res_w1
    assert res_w100 < res_w1
    assert res_w100 < 0.06
    assert abs(corr_coeff_w100 - 1.0 / C_w) < 0.05
    return {
        "w_star": w_star,
        "res_w1": res_w1,
        "res_w5": res_w5,
        "res_wstar": res_wstar,
        "res_w100": res_w100,
        "corr_coeff_w1": corr_coeff_w1,
        "corr_coeff_w100": corr_coeff_w100,
    }


def ex_18_exercise_4() -> Dict[str, float]:
    """Exercício 18.4 (interleaved): orçamento LoRA + projetor no perfil-vlm-7b durante RLHF-V."""
    L = 32
    d = 4096
    d_kv = 8 * 128  # 1024
    r = 16
    lora_per_layer = 2 * (r * (d + d)) + 2 * (r * (d + d_kv))
    lora_llm_total = L * lora_per_layer
    d_v = 1152
    proj_params = (4 * d_v) * d + d * d
    total_trainable = lora_llm_total + proj_params
    adamw_bytes = total_trainable * 16
    adamw_mib = adamw_bytes / (1024.0 ** 2)

    assert lora_per_layer == 425984
    assert lora_llm_total == 13631488
    assert proj_params == 35651584
    assert total_trainable == 49283072
    assert math.isclose(adamw_mib, 752.0, rel_tol=1e-9)
    return {
        "lora_per_layer": float(lora_per_layer),
        "lora_llm_total": float(lora_llm_total),
        "proj_params": float(proj_params),
        "total_trainable": float(total_trainable),
        "adamw_mib": adamw_mib,
    }


def verify_codewalk_cap18() -> Dict[str, float]:
    """Executa exatamente a lógica do codewalk executável enxuto do Capítulo 18."""
    torch.manual_seed(42)

    def ddpo_rlhfv_loss(
        logp_w: torch.Tensor,
        logp_l: torch.Tensor,
        ref_w: torch.Tensor,
        ref_l: torch.Tensor,
        mask_u_w: torch.Tensor,
        mask_c_w: torch.Tensor,
        mask_u_l: torch.Tensor,
        mask_c_l: torch.Tensor,
        beta: float = 0.8,
        w_corr: float = 3.0,
        lambda_nll: float = 0.0,
        logp_crop: Optional[torch.Tensor] = None,
        ref_crop: Optional[torch.Tensor] = None,
        lambda_img: float = 0.0,
    ) -> torch.Tensor:
        w_w = mask_u_w + w_corr * mask_c_w
        w_l = mask_u_l + w_corr * mask_c_l
        z_w = w_w.sum(dim=-1).clamp_min(1e-8)
        z_l = w_l.sum(dim=-1).clamp_min(1e-8)
        delta_w = ((logp_w - ref_w) * w_w).sum(dim=-1) / z_w
        delta_l = ((logp_l - ref_l) * w_l).sum(dim=-1) / z_l
        loss = F.softplus(-beta * (delta_w - delta_l)).mean()
        if lambda_nll > 0.0:
            loss = loss - lambda_nll * ((logp_w * w_w).sum(dim=-1) / z_w).mean()
        if lambda_img > 0.0 and logp_crop is not None and ref_crop is not None:
            delta_crop = ((logp_crop - ref_crop) * w_w).sum(dim=-1) / z_w
            loss = loss + lambda_img * F.softplus(-beta * (delta_w - delta_crop)).mean()
        return loss

    w_u = torch.tensor([
        [1.2, 0.0, 0.0], [0.0, 1.2, 0.0],
        [1.0, 0.0, 0.55], [1.9, 0.0, 0.15], [-1.0, -0.5, 0.2],
    ])
    x_txt = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.9, 0.1]])
    x_vis = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.8]])
    feat_full = torch.cat([x_txt, x_vis], dim=-1)
    feat_crop = torch.cat([x_txt, torch.zeros_like(x_vis)], dim=-1)
    y_w, y_l = torch.tensor([0, 1, 0, 2]), torch.tensor([0, 1, 0, 3])
    mask_u, mask_c = torch.tensor([1.0, 1.0, 1.0, 0.0]), torch.tensor([0.0, 0.0, 0.0, 1.0])
    w_init = torch.tensor([[0.9, 0.0, 0.35, 0.0], [0.0, 0.9, 0.0, 0.1], [0.1, 0.0, 0.45, 0.35]])
    b_init = torch.tensor([0.1, 0.0, 0.0])

    def tok_lp(W: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits = F.linear(x, W, b) @ w_u.t()
        return F.log_softmax(logits, dim=-1).gather(-1, y[:, None]).squeeze(-1)

    def run_demo(w_corr: float, lam_nll: float, lam_img: float) -> Dict[str, float]:
        W = w_init.clone().requires_grad_(True)
        b = b_init.clone().requires_grad_(True)
        opt = torch.optim.SGD([W, b], lr=0.25)
        with torch.no_grad():
            ref_w, ref_l = tok_lp(w_init, b_init, feat_full, y_w), tok_lp(w_init, b_init, feat_full, y_l)
            ref_crop = tok_lp(w_init, b_init, feat_crop, y_w)
        for _ in range(25):
            opt.zero_grad()
            loss = ddpo_rlhfv_loss(
                tok_lp(W, b, feat_full, y_w), tok_lp(W, b, feat_full, y_l),
                ref_w, ref_l, mask_u, mask_c, mask_u, mask_c, beta=0.8, w_corr=w_corr,
                lambda_nll=lam_nll, logp_crop=tok_lp(W, b, feat_crop, y_w),
                ref_crop=ref_crop, lambda_img=lam_img,
            )
            loss.backward()
            opt.step()
        with torch.no_grad():
            fin_w, fin_l = tok_lp(W, b, feat_full, y_w), tok_lp(W, b, feat_full, y_l)
            fin_crop = tok_lp(W, b, feat_crop, y_w)
            return {
                "delta_w": float((fin_w - ref_w).sum()),
                "delta_l": float((fin_l - ref_l).sum()),
                "margin": float(((fin_w - ref_w) - (fin_l - ref_l)).sum()),
                "init_s_vis": float((ref_w - ref_crop).sum()),
                "fin_s_vis": float((fin_w - fin_crop).sum()),
            }

    res_plain = run_demo(1.0, 0.0, 0.0)
    res_anchored = run_demo(3.0, 0.45, 0.60)

    assert res_plain["margin"] > 1.0, f"Esperava margem positiva, obteve {res_plain}"
    assert res_plain["delta_w"] < -0.10, f"Esperava likelihood displacement, obteve {res_plain}"
    assert res_plain["fin_s_vis"] < res_plain["init_s_vis"], f"Esperava queda de S_vis, obteve {res_plain}"

    assert res_anchored["margin"] > 1.0, f"Esperava margem positiva ancorada, obteve {res_anchored}"
    assert res_anchored["delta_w"] > 0.50, f"Esperava delta_w positivo, obteve {res_anchored}"
    assert res_anchored["fin_s_vis"] > 3.0 * res_plain["init_s_vis"], f"Esperava ganho em S_vis, obteve {res_anchored}"

    return {
        "plain_delta_w": res_plain["delta_w"],
        "plain_delta_l": res_plain["delta_l"],
        "plain_margin": res_plain["margin"],
        "plain_init_svis": res_plain["init_s_vis"],
        "plain_fin_svis": res_plain["fin_s_vis"],
        "anc_delta_w": res_anchored["delta_w"],
        "anc_delta_l": res_anchored["delta_l"],
        "anc_margin": res_anchored["margin"],
        "anc_fin_svis": res_anchored["fin_s_vis"],
    }


if __name__ == "__main__":
    print("=== EX 18.1 (DDPO) ===")
    for k, v in ex_18_1().items():
        print(f"  {k}: {v:.6f}")

    print("\n=== EX 18.2 (Teorema 18.1 — Likelihood Displacement) ===")
    for k, v in ex_18_2().items():
        print(f"  {k}: {v:.6f}")

    print("\n=== Lab vlm-alignment-lab scenarios ===")
    for name, vals in verify_lab_scenarios().items():
        print(f"  [{name}]", {k: round(v, 4) for k, v in vals.items()})

    print("\n=== Exercise 18.1 ===")
    print(" ", {k: round(v, 6) for k, v in ex_18_exercise_1().items()})

    print("\n=== Exercise 18.2 ===")
    print(" ", {k: round(v, 6) for k, v in ex_18_exercise_2().items()})

    print("\n=== Exercise 18.3 ===")
    print(" ", {k: round(v, 6) for k, v in ex_18_exercise_3().items()})

    print("\n=== Exercise 18.4 ===")
    print(" ", {k: round(v, 6) for k, v in ex_18_exercise_4().items()})

    print("\n=== Codewalk cap18 ===")
    cw = verify_codewalk_cap18()
    for k, v in cw.items():
        print(f"  {k}: {v:.6f}")
    print("\nALL CAP18 CHECKS PASSED!")
