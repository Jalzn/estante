"""Verificação computacional integral do Capítulo 18 (vlms-multimodal).

Valida:
1. Exemplo 18.1 (DDPO / RLHF-V com pesos de segmento).
2. Exemplo 18.2 (Teorema 18.1: likelihood displacement visual, erosão de S_vis e âncoras).
3. Cenários do laboratório interativo vlm-alignment-lab.
4. Exercícios 18.1 a 18.5 (todos os cálculos numéricos e provas simbólicas/numéricas).
5. Codewalk executável em PyTorch puro (ddpo_rlhfv_loss + experimento sintético).
"""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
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
    """Exercício 18.1 (warmup): cálculo direto de DDPO com 12 inalterados e 3 corrigidos."""
    n_u, n_c = 12, 3
    w_corr = 4.0
    beta = 1.5
    sum_u_w, sum_c_w = -0.36, 1.20
    sum_u_l, sum_c_l = -0.36, -1.50

    Z = n_u + w_corr * n_c  # 24
    rho_corr = (w_corr * n_c) / Z  # 12/24 = 0.50
    delta_w = (sum_u_w + w_corr * sum_c_w) / Z  # 4.44 / 24 = 0.185
    delta_l = (sum_u_l + w_corr * sum_c_l) / Z  # -6.36 / 24 = -0.265
    margin = delta_w - delta_l  # 0.45
    loss = softplus_neg(beta * margin)
    grad_w = sigmoid(-beta * margin)

    assert math.isclose(Z, 24.0, rel_tol=1e-9)
    assert math.isclose(rho_corr, 0.50, rel_tol=1e-9)
    assert math.isclose(delta_w, 0.185, rel_tol=1e-9)
    assert math.isclose(delta_l, -0.265, rel_tol=1e-9)
    assert math.isclose(margin, 0.45, rel_tol=1e-9)
    return {
        "Z": Z,
        "rho_pct": rho_corr * 100.0,
        "delta_w": delta_w,
        "delta_l": delta_l,
        "margin": margin,
        "loss": loss,
        "grad_w": grad_w,
    }


def ex_18_exercise_2() -> Dict[str, float]:
    """Exercício 18.2 (fading): diagnóstico numérico de displacement e âncora."""
    g_w = torch.tensor([1.2, 0.5], dtype=torch.float64)
    g_l = torch.tensor([2.0, 0.1], dtype=torch.float64)
    g_w_crop = torch.tensor([0.5, 0.3], dtype=torch.float64)

    g_diff = g_w - g_l      # (-0.8, 0.4)
    g_vis = g_w - g_w_crop  # (0.7, 0.2)

    norm_gw2 = float(torch.dot(g_w, g_w))     # 1.69
    dot_wl = float(torch.dot(g_w, g_l))       # 2.45
    d_ell_w = float(torch.dot(g_w, g_diff))   # -0.76
    d_margin = float(torch.dot(g_diff, g_diff))  # 0.80
    d_svis = float(torch.dot(g_vis, g_diff))  # -0.48
    beta = 0.25
    c_dpo = beta * sigmoid(-beta * 0.8)
    lam_nll_star = c_dpo * (-d_ell_w) / norm_gw2

    assert math.isclose(norm_gw2, 1.69, rel_tol=1e-9)
    assert math.isclose(dot_wl, 2.45, rel_tol=1e-9)
    assert math.isclose(d_ell_w, -0.76, rel_tol=1e-9)
    assert math.isclose(d_margin, 0.80, rel_tol=1e-9)
    assert math.isclose(d_svis, -0.48, rel_tol=1e-9)
    return {
        "norm_gw2": norm_gw2,
        "dot_wl": dot_wl,
        "d_ell_w": d_ell_w,
        "d_margin": d_margin,
        "d_svis": d_svis,
        "c_dpo": c_dpo,
        "lam_nll_star": lam_nll_star,
    }


def ex_18_exercise_4() -> Dict[str, float]:
    """Exercício 18.4 (proof): cancelamento imperfeito de prefixo quando |C_w| != |C_l|."""
    # Verifica numericamente a fórmula analítica do resíduo de prefixo
    U = 20
    C_w = 2
    C_l = 6
    g_u = 1.0  # gradiente médio por token no prefixo comum
    res_w1 = U * abs(1.0 / (U + 1.0 * C_w) - 1.0 / (U + 1.0 * C_l)) * g_u
    res_w5 = U * abs(1.0 / (U + 5.0 * C_w) - 1.0 / (U + 5.0 * C_l)) * g_u
    res_w100 = U * abs(1.0 / (U + 100.0 * C_w) - 1.0 / (U + 100.0 * C_l)) * g_u

    # Peso relativo do segmento corrigido em y_w quando w -> inf tende a 1/C_w
    corr_coeff_w1 = 1.0 / (U + C_w)
    corr_coeff_w100 = 100.0 / (U + 100.0 * C_w)
    # Máximo analítico do resíduo de prefixo ocorre em w* = U / sqrt(C_w * C_l)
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


def ex_18_exercise_5() -> Dict[str, float]:
    """Exercício 18.5 (interleaved): orçamento LoRA + projetor no perfil-vlm-7b durante RLHF-V."""
    # perfil-vlm-7b: LLM L=32, d=4096, H=32, H_kv=8, d_k=128 (d_kv = 1024), d_ff=14336
    # LoRA rank r=16 em Q, K, V, O das 32 camadas do LLM
    L = 32
    d = 4096
    d_kv = 8 * 128  # 1024
    r = 16
    # Por camada: Q (d->d): 2*r*d; O (d->d): 2*r*d; K (d->d_kv): r*(d+d_kv); V (d->d_kv): r*(d+d_kv)
    lora_per_layer = 2 * (r * (d + d)) + 2 * (r * (d + d_kv))
    lora_llm_total = L * lora_per_layer
    # Projetor MLP 2 camadas com spatial merge 2x2: 4*d_v = 4608 -> d = 4096 -> d = 4096 (sem bias)
    d_v = 1152
    proj_params = (4 * d_v) * d + d * d
    total_trainable = lora_llm_total + proj_params
    # Memória de estados do otimizador AdamW (m, v em FP32 = 8 bytes/param) + grad FP32 (4 bytes) + mestre FP32 (4 bytes) = 16 bytes/param
    adamw_bytes = total_trainable * 16
    adamw_mib = adamw_bytes / (1024.0 ** 2)

    assert lora_per_layer == 425984
    assert lora_llm_total == 13631488
    assert proj_params == 35651584
    assert total_trainable == 49283072
    return {
        "lora_per_layer": float(lora_per_layer),
        "lora_llm_total": float(lora_llm_total),
        "proj_params": float(proj_params),
        "total_trainable": float(total_trainable),
        "adamw_mib": adamw_mib,
    }


def verify_codewalk_cap18() -> Dict[str, float]:
    """Executa exatamente a lógica do codewalk executável do Capítulo 18."""
    torch.manual_seed(42)

    def ddpo_rlhfv_loss(
        logp_w: torch.Tensor,
        logp_l: torch.Tensor,
        ref_logp_w: torch.Tensor,
        ref_logp_l: torch.Tensor,
        mask_unchanged_w: torch.Tensor,
        mask_corrected_w: torch.Tensor,
        mask_unchanged_l: torch.Tensor,
        mask_corrected_l: torch.Tensor,
        beta: float = 0.5,
        w_corr: float = 3.0,
        lambda_nll: float = 0.0,
        logp_w_crop: Optional[torch.Tensor] = None,
        ref_logp_w_crop: Optional[torch.Tensor] = None,
        lambda_img: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        weights_w = mask_unchanged_w + w_corr * mask_corrected_w
        weights_l = mask_unchanged_l + w_corr * mask_corrected_l

        z_w = weights_w.sum(dim=-1).clamp_min(1e-8)
        z_l = weights_l.sum(dim=-1).clamp_min(1e-8)

        delta_w = ((logp_w - ref_logp_w) * weights_w).sum(dim=-1) / z_w
        delta_l = ((logp_l - ref_logp_l) * weights_l).sum(dim=-1) / z_l
        margin = delta_w - delta_l

        loss_ddpo = F.softplus(-beta * margin).mean()
        total_loss = loss_ddpo

        if lambda_nll > 0.0:
            nll_w = -(logp_w * weights_w).sum(dim=-1) / z_w
            total_loss = total_loss + lambda_nll * nll_w.mean()

        if lambda_img > 0.0 and logp_w_crop is not None and ref_logp_w_crop is not None:
            delta_w_crop = ((logp_w_crop - ref_logp_w_crop) * weights_w).sum(dim=-1) / z_w
            margin_img = delta_w - delta_w_crop
            loss_img = F.softplus(-beta * margin_img).mean()
            total_loss = total_loss + lambda_img * loss_img

        metrics = {
            "loss_total": float(total_loss.detach()),
            "loss_ddpo": float(loss_ddpo.detach()),
            "margin": float(margin.mean().detach()),
            "delta_w": float(delta_w.mean().detach()),
            "delta_l": float(delta_l.mean().detach()),
        }
        return total_loss, metrics

    # Experimento sintético: adaptador multimodal treinável acoplado a um unembedding congelado W_U
    # Os tokens 2 (objeto real, y_w) e 3 (alucinação, y_l) compartilham alta similaridade em W_U,
    # reproduzindo exatamente o mecanismo do Teorema 18.1 (likelihood displacement visual).
    class FrozenHeadMultimodalPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Adaptador multimodal treinável: recebe [texto (2D), visão (2D)] -> estado oculto (3D)
            self.adapter = nn.Linear(4, 3, bias=True)
            # Matriz de unembedding W_U congelada (V=5, d=3)
            w_u = torch.tensor(
                [
                    [1.2, 0.0, 0.0],   # tok 0: prefixo compartilhado
                    [0.0, 1.2, 0.0],   # tok 1: prefixo compartilhado
                    [1.0, 0.0, 0.55],  # tok 2: resposta visual fiel (y_w)
                    [1.9, 0.0, 0.15],  # tok 3: alucinação semanticamente próxima (y_l)
                    [-1.0, -0.5, 0.2], # tok 4: outro token do vocabulário
                ],
                dtype=torch.float32,
            )
            self.register_buffer("w_u", w_u)

        def forward(self, feat: torch.Tensor) -> torch.Tensor:
            h = self.adapter(feat)
            return torch.matmul(h, self.w_u.t())

    def run_displacement_experiment(
        w_corr: float,
        lambda_nll: float,
        lambda_img: float,
    ) -> Dict[str, float]:
        # Sequência T=4: 3 tokens de prefixo inalterados + 1 token visual corrigido
        x_txt = torch.tensor(
            [[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.9, 0.1]]],
            dtype=torch.float32,
        )
        x_vis_full = torch.tensor(
            [[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.8]]],
            dtype=torch.float32,
        )
        x_vis_crop = torch.zeros_like(x_vis_full)

        feat_full = torch.cat([x_txt, x_vis_full], dim=-1)  # (1, 4, 4)
        feat_crop = torch.cat([x_txt, x_vis_crop], dim=-1)  # (1, 4, 4)

        y_w = torch.tensor([[0, 1, 0, 2]], dtype=torch.long)
        y_l = torch.tensor([[0, 1, 0, 3]], dtype=torch.long)
        mask_u = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
        mask_c = torch.tensor([[0.0, 0.0, 0.0, 1.0]])

        ref_model = FrozenHeadMultimodalPolicy()
        with torch.no_grad():
            ref_model.adapter.weight.copy_(
                torch.tensor(
                    [
                        [0.9, 0.0, 0.35, 0.0],
                        [0.0, 0.9, 0.0, 0.1],
                        [0.1, 0.0, 0.45, 0.35],
                    ]
                )
            )
            ref_model.adapter.bias.copy_(torch.tensor([0.1, 0.0, 0.0]))

        policy = FrozenHeadMultimodalPolicy()
        policy.load_state_dict(ref_model.state_dict())
        opt = torch.optim.SGD(policy.adapter.parameters(), lr=0.25)

        def token_logprobs(
            model: nn.Module, feat: torch.Tensor, targets: torch.Tensor
        ) -> torch.Tensor:
            logp = F.log_softmax(model(feat), dim=-1)
            return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        with torch.no_grad():
            ref_w = token_logprobs(ref_model, feat_full, y_w)
            ref_l = token_logprobs(ref_model, feat_full, y_l)
            ref_w_crop = token_logprobs(ref_model, feat_crop, y_w)

        for _ in range(25):
            opt.zero_grad()
            lp_w = token_logprobs(policy, feat_full, y_w)
            lp_l = token_logprobs(policy, feat_full, y_l)
            lp_w_crop = token_logprobs(policy, feat_crop, y_w)
            loss, _ = ddpo_rlhfv_loss(
                lp_w, lp_l, ref_w, ref_l,
                mask_u, mask_c, mask_u, mask_c,
                beta=0.8, w_corr=w_corr,
                lambda_nll=lambda_nll,
                logp_w_crop=lp_w_crop,
                ref_logp_w_crop=ref_w_crop,
                lambda_img=lambda_img,
            )
            loss.backward()
            opt.step()

        with torch.no_grad():
            fin_w = token_logprobs(policy, feat_full, y_w)
            fin_l = token_logprobs(policy, feat_full, y_l)
            fin_w_crop = token_logprobs(policy, feat_crop, y_w)
            return {
                "delta_logp_w": float((fin_w - ref_w).sum()),
                "delta_logp_l": float((fin_l - ref_l).sum()),
                "fin_margin": float(((fin_w - ref_w) - (fin_l - ref_l)).sum()),
                "init_s_vis": float((ref_w - ref_w_crop).sum()),
                "fin_s_vis": float((fin_w - fin_w_crop).sum()),
            }

    res_plain = run_displacement_experiment(w_corr=1.0, lambda_nll=0.0, lambda_img=0.0)
    res_anchored = run_displacement_experiment(w_corr=3.0, lambda_nll=0.45, lambda_img=0.60)

    assert res_plain["fin_margin"] > 0.5, f"Esperava margem positiva, obteve {res_plain}"
    assert res_plain["delta_logp_w"] < -0.05, f"Esperava likelihood displacement, obteve {res_plain}"
    assert res_plain["fin_s_vis"] < res_plain["init_s_vis"], f"Esperava queda de S_vis, obteve {res_plain}"

    assert res_anchored["fin_margin"] > 0.5, f"Esperava margem positiva ancorada, obteve {res_anchored}"
    assert res_anchored["delta_logp_w"] > 0.1, f"Esperava delta_logp_w positivo, obteve {res_anchored}"
    assert res_anchored["fin_s_vis"] > res_plain["init_s_vis"], f"Esperava ganho em S_vis, obteve {res_anchored}"

    return {
        "plain_delta_w": res_plain["delta_logp_w"],
        "plain_delta_l": res_plain["delta_logp_l"],
        "plain_margin": res_plain["fin_margin"],
        "plain_init_svis": res_plain["init_s_vis"],
        "plain_fin_svis": res_plain["fin_s_vis"],
        "anc_delta_w": res_anchored["delta_logp_w"],
        "anc_delta_l": res_anchored["delta_logp_l"],
        "anc_margin": res_anchored["fin_margin"],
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

    print("\n=== Exercise 18.4 ===")
    print(" ", {k: round(v, 6) for k, v in ex_18_exercise_4().items()})

    print("\n=== Exercise 18.5 ===")
    print(" ", {k: round(v, 6) for k, v in ex_18_exercise_5().items()})

    print("\n=== Codewalk cap18 ===")
    cw = verify_codewalk_cap18()
    for k, v in cw.items():
        print(f"  {k}: {v:.6f}")
    print("\nALL CAP18 CHECKS PASSED!")
