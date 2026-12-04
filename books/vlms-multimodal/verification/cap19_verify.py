"""Verificação computacional integral do Capítulo 19 (vlms-multimodal).

Valida:
1. Exemplo 19.1 (decomposição perceptual vs. simbólica em benchmark de gráficos).
2. Proposição 19.1 (reward hacking perceptual sob GRPO e posterior P(not E_p | E_r)).
3. Exemplo 19.2 (grupo GRPO G=4 com verificador composto formato + tolerância relativa).
4. Fórmula de ganho de densidade efetiva de patches M_patch em crop_and_zoom.
5. Exercícios 19.1 a 19.5 (todos os cálculos numéricos e verificações das provas).
6. Codewalk executável em PyTorch puro (verificador multimodal, GRPO loss e crop_and_zoom_tensor).
"""

import math
import re
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F


def ex_19_1() -> Dict[str, float]:
    """Exemplo 19.1: ablação com transcrição oráculo em benchmark sintético de 200 gráficos."""
    # Dados sintéticos ilustrativos (200 questões de leitura + aritmética sobre gráficos):
    # - Com transcrição oráculo (E_p garantido, p_perc = 1.0): 168/200 acertos => p_simb = 0.84
    # - Na imagem bruta: 110/200 acertos totais => P(E_r) = 0.55
    # - Auditoria perceptual (ou sonda de leitura direta): 120/200 extrações corretas => p_perc = 0.60
    # - Entre as 80 questões com erro perceptual, 9 acertaram por atalho/arredondamento => p_atalho = 9/80 = 0.1125
    # Conferência: 120 * 0.84 + 80 * 0.1125 = 100.8 + 9.0 = 109.8 -> vamos usar inteiros exatos!
    # Usando p_perc = 0.60 (120/200), p_simb = 0.85 (102/120), p_atalho = 0.10 (8/80):
    # Acertos totais = 102 + 8 = 110/200 = 0.55! Números exatos e limpos!
    n_total = 200
    n_perc_ok = 120
    n_perc_fail = 80
    p_perc = n_perc_ok / n_total          # 0.60
    e_perc = n_perc_fail / n_total        # 0.40
    p_simb = 102 / 120                    # 0.85
    p_atalho = 8 / 80                     # 0.10

    p_er = p_perc * p_simb + e_perc * p_atalho  # 0.51 + 0.04 = 0.55
    err_total = 1.0 - p_er                      # 0.45
    err_perc_share = e_perc * (1.0 - p_atalho)  # 0.36 (80% do erro total!)
    err_simb_share = p_perc * (1.0 - p_simb)    # 0.09 (20% do erro total!)

    # Teto se p_simb -> 1.0 mantendo p_perc = 0.60:
    ceiling_simb = p_perc * 1.0 + e_perc * p_atalho  # 0.64 (+9 pp)
    # Ganho se p_perc subir de 0.60 -> 0.90 mantendo p_simb = 0.85:
    improved_perc = 0.90 * p_simb + 0.10 * p_atalho  # 0.765 + 0.010 = 0.775 (+22.5 pp)
    post_shortcut = (e_perc * p_atalho) / p_er       # 0.04 / 0.55 = 4/55 ≈ 7.2727%

    assert math.isclose(p_er, 0.55, rel_tol=1e-9)
    assert math.isclose(err_perc_share + err_simb_share, err_total, rel_tol=1e-9)
    assert math.isclose(err_perc_share / err_total, 0.80, rel_tol=1e-9)
    assert math.isclose(ceiling_simb, 0.64, rel_tol=1e-9)
    assert math.isclose(improved_perc, 0.775, rel_tol=1e-9)
    assert math.isclose(post_shortcut, 4.0 / 55.0, rel_tol=1e-9)
    return {
        "p_perc": p_perc,
        "p_simb": p_simb,
        "p_atalho": p_atalho,
        "p_er": p_er,
        "err_perc_share": err_perc_share,
        "err_simb_share": err_simb_share,
        "ceiling_simb": ceiling_simb,
        "improved_perc": improved_perc,
        "post_shortcut_pct": post_shortcut * 100.0,
    }


def prop_19_1_check() -> Dict[str, float]:
    """Proposição 19.1: reward hacking perceptual em múltipla escolha (4 opções)."""
    p_perc = 0.20
    p_simb = 0.80
    p_atalho = 0.25
    p_er = p_perc * p_simb + (1.0 - p_perc) * p_atalho  # 0.16 + 0.20 = 0.36
    post_hack = ((1.0 - p_perc) * p_atalho) / p_er      # 0.20 / 0.36 = 5/9 = 0.555556

    # Grupo G=8 com k=1 e k=2 acertos (recompensa binária {0, 1})
    G = 8
    a_k1 = math.sqrt((G - 1) / 1.0)  # sqrt(7) ≈ 2.645751
    a_k2 = math.sqrt((G - 2) / 2.0)  # sqrt(3) ≈ 1.732051
    a_k4 = math.sqrt((G - 4) / 4.0)  # 1.0

    # Com resposta aberta reduzindo p_atalho para 0.01:
    p_atalho_open = 0.01
    p_er_open = p_perc * p_simb + (1.0 - p_perc) * p_atalho_open  # 0.16 + 0.008 = 0.168
    post_hack_open = ((1.0 - p_perc) * p_atalho_open) / p_er_open  # 0.008 / 0.168 = 1/21 ≈ 4.7619%

    assert math.isclose(p_er, 0.36, rel_tol=1e-9)
    assert math.isclose(post_hack, 5.0 / 9.0, rel_tol=1e-9)
    assert math.isclose(post_hack_open, 1.0 / 21.0, rel_tol=1e-9)
    return {
        "p_er": p_er,
        "post_hack_pct": post_hack * 100.0,
        "a_k1": a_k1,
        "a_k2": a_k2,
        "a_k4": a_k4,
        "post_hack_open_pct": post_hack_open * 100.0,
    }


def ex_19_2() -> Dict[str, float]:
    """Exemplo 19.2: cálculo completo de vantagens GRPO e clipping em grupo G=4."""
    # Valor alvo v* = 42.0, tolerância relativa tau_rel = 0.05 (intervalo [39.9, 44.1])
    # Recompensa composta: r_i = 0.9 * r_acc + 0.1 * r_fmt
    # o_1: pred = 42.0 (err 0%), formato ok => r_1 = 1.0
    # o_2: pred = 40.0 (err 2/42 = 4.7619% <= 5%), formato ok => r_2 = 1.0
    # o_3: pred = 41.5 (err 1.19%), mas formato quebrado (sem tags) => r_acc = 0.0 ou 1.0?
    # Se o extrator exige <answer>...</answer>, formato quebrado falha extração (r_acc=0, r_fmt=0), OU
    # se formato apenas penaliza a ausência de <think> enquanto <answer> existe:
    # Vamos definir claramente: r_fmt = 1.0 exige <think>...</think> e <answer>...</answer>;
    # o_3 tem <answer>41.5</answer> (correto em tolerância, r_acc=1.0), mas sem bloco <think> (r_fmt=0.0) => r_3 = 0.9!
    # o_4: formato ok (<think> e <answer>48.0</answer>), erro 14.29% > 5% => r_acc=0.0, r_fmt=1.0 => r_4 = 0.1!
    rewards = torch.tensor([1.0, 1.0, 0.9, 0.1], dtype=torch.float64)
    mu = float(rewards.mean())
    sigma = float(rewards.std(unbiased=False))
    eps = 1e-8
    advs = (rewards - mu) / (sigma + eps)

    # Verificar clipping para o_1 (A_1 > 0) com rho = 1.30 e eps_clip = 0.20:
    rho = 1.30
    clip_eps = 0.20
    a1 = float(advs[0])
    unclipped = rho * a1
    clipped = min(max(rho, 1.0 - clip_eps), 1.0 + clip_eps) * a1
    surrogate = min(unclipped, clipped)

    assert math.isclose(mu, 0.75, rel_tol=1e-9)
    # Var = ((0.25)^2 + (0.25)^2 + (0.15)^2 + (-0.65)^2)/4 = (0.0625 + 0.0625 + 0.0225 + 0.4225)/4 = 0.57/4 = 0.1425
    assert math.isclose(sigma, math.sqrt(0.1425), rel_tol=1e-9)
    assert math.isclose(surrogate, 1.20 * a1, rel_tol=1e-9)
    return {
        "mu": mu,
        "sigma": sigma,
        "A1": float(advs[0]),
        "A2": float(advs[1]),
        "A3": float(advs[2]),
        "A4": float(advs[3]),
        "unclipped": unclipped,
        "clipped": clipped,
        "surrogate": surrogate,
    }


def ex_19_zoom_budget() -> Dict[str, float]:
    """Verifica ganho M_patch e orçamento de tokens de crop_zoom no perfil-vlm-7b."""
    # perfil-vlm-7b: 384x384, P=14 -> 27x27 = 729 patches (ou 392x392 -> 28x28=784 -> 196 após 2x2 merge)
    # Para contas exatas com 2x2 merge: grade 28x28 (392x392, P=14) => 784 patches => 196 tokens após merge 2x2.
    # ROI ocupando 1/4 x 1/4 (f_h = f_w = 0.25) de imagem original 1568x1568:
    # Na imagem inteira reduzida para 392x392: ROI ocupa 7x7 = 49 patches (ou 98x98 px -> 12.25 tokens após merge).
    # Após crop_zoom da ROI (392x392 nativo!) re-codificada em 392x392: 28x28 = 784 patches (196 tokens após merge).
    f_h = 0.25
    f_w = 0.25
    m_patch = 1.0 / (f_h * f_w)  # 16.0x
    tokens_global_merged = 196
    tokens_with_one_zoom = tokens_global_merged + 196  # 392 tokens (2x o global)
    tokens_uniform_4x = tokens_global_merged * 16      # 3136 tokens (16x o global)
    savings_factor = tokens_uniform_4x / tokens_with_one_zoom  # 8.0x menos tokens!

    assert math.isclose(m_patch, 16.0, rel_tol=1e-9)
    assert tokens_with_one_zoom == 392
    assert tokens_uniform_4x == 3136
    assert math.isclose(savings_factor, 8.0, rel_tol=1e-9)
    return {
        "m_patch": m_patch,
        "tokens_with_one_zoom": float(tokens_with_one_zoom),
        "tokens_uniform_4x": float(tokens_uniform_4x),
        "savings_factor": savings_factor,
    }


def ex_19_exercise_1() -> Dict[str, float]:
    """Exercício 19.1 (warmup): decomposição perceptual-simbólica."""
    p_perc = 0.70
    p_simb = 0.80
    p_atalho = 0.25
    p_er = p_perc * p_simb + (1.0 - p_perc) * p_atalho  # 0.56 + 0.075 = 0.635
    post_hack = ((1.0 - p_perc) * p_atalho) / p_er      # 0.075 / 0.635 = 15/127 ≈ 11.8110%
    err_perc = (1.0 - p_perc) * (1.0 - p_atalho)        # 0.225
    err_simb = p_perc * (1.0 - p_simb)                  # 0.140
    assert math.isclose(p_er, 0.635, rel_tol=1e-9)
    assert math.isclose(err_perc + err_simb, 1.0 - p_er, rel_tol=1e-9)
    return {
        "p_er": p_er,
        "post_hack_pct": post_hack * 100.0,
        "err_perc": err_perc,
        "err_simb": err_simb,
    }


def ex_19_exercise_2() -> Dict[str, float]:
    """Exercício 19.2 (fading): vantagens GRPO e clipping para vantagem negativa."""
    rewards = torch.tensor([1.0, 0.1, 0.1, 0.0], dtype=torch.float64)
    mu = float(rewards.mean())  # 0.30
    sigma = float(rewards.std(unbiased=False))
    advs = (rewards - mu) / sigma
    # Para o_4 (A_4 < 0) com rho = 0.65 e clip_eps = 0.20 (limite inferior 0.80):
    rho = 0.65
    a4 = float(advs[3])
    unclipped = rho * a4        # 0.65 * (-0.738549) = -0.480057
    clipped = 0.80 * a4         # 0.80 * (-0.738549) = -0.590839
    surrogate = min(unclipped, clipped)  # -0.590839 (clipped vence no min pois A_4 < 0!)
    assert math.isclose(mu, 0.30, rel_tol=1e-9)
    # Var = (0.49 + 0.04 + 0.04 + 0.09) / 4 = 0.66 / 4 = 0.165
    assert math.isclose(sigma, math.sqrt(0.165), rel_tol=1e-9)
    assert math.isclose(surrogate, clipped, rel_tol=1e-9)
    return {
        "mu": mu,
        "sigma": sigma,
        "A1": float(advs[0]),
        "A2": float(advs[1]),
        "A4": a4,
        "unclipped": unclipped,
        "clipped": clipped,
        "surrogate": surrogate,
    }


def ex_19_exercise_3() -> Dict[str, float]:
    """Exercício 19.3 (engineering): orçamento de 2 zooms vs. upscaling uniforme."""
    # Imagem 2240 x 1120, encoder 448 x 448 com P=14 -> 32x32 = 1024 patches -> 256 tokens após 2x2 merge.
    # Duas ROIs: legenda (0.20 x 0.25) e eixo Y (0.125 x 0.80).
    m_legenda = 1.0 / (0.20 * 0.25)  # 20.0x
    m_eixo = 1.0 / (0.125 * 0.80)    # 10.0x
    tokens_base = 256
    tokens_2_zooms = tokens_base * 3  # global + 2 crops = 768 tokens
    # Upscaling uniforme para atingir 20x de densidade em toda a imagem: 256 * 20 = 5120 tokens
    tokens_uniform_20x = tokens_base * 20  # 5120 tokens
    ratio = tokens_uniform_20x / tokens_2_zooms  # 5120 / 768 = 20/3 ≈ 6.6667x
    assert math.isclose(m_legenda, 20.0, rel_tol=1e-9)
    assert math.isclose(m_eixo, 10.0, rel_tol=1e-9)
    assert tokens_2_zooms == 768
    assert tokens_uniform_20x == 5120
    return {
        "m_legenda": m_legenda,
        "m_eixo": m_eixo,
        "tokens_2_zooms": float(tokens_2_zooms),
        "tokens_uniform_20x": float(tokens_uniform_20x),
        "savings_ratio": ratio,
    }


def ex_19_exercise_4() -> Dict[str, float]:
    """Exercício 19.4 (proof): propriedades exatas das vantagens GRPO binárias e format hacking."""
    G = 8
    max_pos_sum = 0.0
    argmax_k = -1
    for k in range(1, G):
        r = torch.tensor([1.0] * k + [0.0] * (G - k), dtype=torch.float64)
        mu = r.mean()
        sigma = r.std(unbiased=False)
        adv = (r - mu) / sigma
        assert abs(float(adv.sum())) < 1e-12
        assert abs(float((adv ** 2).mean()) - 1.0) < 1e-12
        pos_sum = float(adv[:k].sum())
        expected = math.sqrt(k * (G - k))
        assert math.isclose(pos_sum, expected, rel_tol=1e-12)
        if pos_sum > max_pos_sum:
            max_pos_sum = pos_sum
            argmax_k = k
    assert argmax_k == G // 2

    # Format hacking quando todos erram r_acc = 0, mas k_fmt = 2 seguem formato (w_fmt = 0.1):
    w_fmt = 0.1
    r_fmt_only = torch.tensor([w_fmt, w_fmt, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    adv_fmt = (r_fmt_only - r_fmt_only.mean()) / r_fmt_only.std(unbiased=False)
    # Note que w_fmt cancela completamente na padronização! A vantagem de formato puro é sqrt((8-2)/2) = sqrt(3)!
    assert math.isclose(float(adv_fmt[0]), math.sqrt(3.0), rel_tol=1e-12)
    return {
        "max_pos_sum_G8": max_pos_sum,
        "argmax_k": float(argmax_k),
        "adv_fmt_hack": float(adv_fmt[0]),
    }


def ex_19_exercise_5() -> Dict[str, float]:
    """Exercício 19.5 (interleaved): MathVista MC vs. crop aberto + ganho visual S_vis."""
    # Modelo A: p_perc = 0.30, p_simb = 0.90, p_atalho_mc = 0.25 (4 opções), p_atalho_open = 0.01
    p_er_mc = 0.30 * 0.90 + 0.70 * 0.25      # 0.27 + 0.175 = 0.445
    p_er_open = 0.30 * 0.90 + 0.70 * 0.01    # 0.27 + 0.007 = 0.277
    post_hack_mc = (0.70 * 0.25) / p_er_mc   # 0.175 / 0.445 ≈ 39.3258%
    # Após adicionar crop_zoom + âncora visual (cap18): p_perc sobe para 0.75
    p_er_open_after = 0.75 * 0.90 + 0.25 * 0.01  # 0.675 + 0.0025 = 0.6775
    assert math.isclose(p_er_mc, 0.445, rel_tol=1e-9)
    assert math.isclose(p_er_open, 0.277, rel_tol=1e-9)
    assert math.isclose(p_er_open_after, 0.6775, rel_tol=1e-9)
    return {
        "p_er_mc": p_er_mc,
        "p_er_open": p_er_open,
        "post_hack_mc_pct": post_hack_mc * 100.0,
        "p_er_open_after": p_er_open_after,
    }


def verify_codewalk_cap19() -> Dict[str, float]:
    """Executa exatamente a lógica do codewalk executável do Capítulo 19."""
    torch.manual_seed(0)

    def multimodal_verifiable_reward(
        response: str,
        target_value: float,
        rel_tol: float = 0.05,
        w_fmt: float = 0.1,
    ) -> Tuple[float, Dict[str, float]]:
        think_ok = bool(re.search(r"<think>.+?</think>", response, flags=re.DOTALL))
        ans_match = re.search(r"<answer>\s*([^<]+?)\s*</answer>", response, flags=re.DOTALL)
        r_fmt = 1.0 if (think_ok and ans_match is not None) else 0.0

        r_acc = 0.0
        if ans_match is not None:
            raw = ans_match.group(1).strip().replace(",", ".")
            try:
                pred = float(raw)
                denom = max(abs(target_value), 1e-8)
                if abs(pred - target_value) / denom <= rel_tol:
                    r_acc = 1.0
            except ValueError:
                r_acc = 0.0

        total = (1.0 - w_fmt) * r_acc + w_fmt * r_fmt
        return total, {"r_acc": r_acc, "r_fmt": r_fmt, "total": total}

    def grpo_advantages_and_loss(
        logp_new: torch.Tensor,
        logp_old: torch.Tensor,
        logp_ref: torch.Tensor,
        rewards: torch.Tensor,
        token_mask: torch.Tensor,
        clip_eps: float = 0.2,
        beta_kl: float = 0.04,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        # rewards: (G,) -> vantagens normalizadas no grupo: (G,)
        mean_r = rewards.mean()
        std_r = rewards.std(unbiased=False)
        adv = (rewards - mean_r) / (std_r + 1e-8)

        # Razão de importância token a token: (G, T)
        ratio = torch.exp(logp_new - logp_old)
        clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        adv_tok = adv.unsqueeze(-1)  # (G, 1)

        surr1 = ratio * adv_tok
        surr2 = clipped_ratio * adv_tok
        pg_obj = torch.minimum(surr1, surr2)

        # Estimador não negativo de KL (Schulman): exp(ref - new) - (ref - new) - 1 >= 0
        log_r_ref = logp_ref - logp_new
        kl_tok = torch.exp(log_r_ref) - log_r_ref - 1.0

        # Média por sequência mascarada e depois sobre o grupo G
        tok_counts = token_mask.sum(dim=-1).clamp_min(1.0)
        seq_obj = ((pg_obj - beta_kl * kl_tok) * token_mask).sum(dim=-1) / tok_counts
        loss = -seq_obj.mean()

        info = {
            "loss": float(loss.detach()),
            "mean_kl": float(((kl_tok * token_mask).sum(dim=-1) / tok_counts).mean().detach()),
            "mean_reward": float(mean_r.detach()),
        }
        return loss, adv, info

    def crop_and_zoom_tensor(
        image: torch.Tensor,
        bbox_norm: Tuple[float, float, float, float],
        out_size: Tuple[int, int],
        patch_size: int = 8,
    ) -> Tuple[torch.Tensor, float]:
        # image: (1, C, H_orig, W_orig), bbox_norm = (x1, y1, x2, y2) em [0, 1]
        _, _, h_orig, w_orig = image.shape
        x1, y1, x2, y2 = bbox_norm
        assert 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0

        r1 = int(round(y1 * h_orig))
        r2 = max(r1 + 1, int(round(y2 * h_orig)))
        c1 = int(round(x1 * w_orig))
        c2 = max(c1 + 1, int(round(x2 * w_orig)))

        roi = image[:, :, r1:r2, c1:c2]
        zoomed = F.interpolate(roi, size=out_size, mode="bilinear", align_corners=False)

        # Ganho de densidade efetiva de patches sobre a ROI quando a imagem inteira
        # seria comprimida para o mesmo grid out_size
        f_h = (r2 - r1) / float(h_orig)
        f_w = (c2 - c1) / float(w_orig)
        patches_zoom = (out_size[0] / float(patch_size)) * (out_size[1] / float(patch_size))
        patches_global_roi = patches_zoom * f_h * f_w
        m_patch = patches_zoom / patches_global_roi
        return zoomed, m_patch

    # 1) Teste do verificador multimodal
    rollouts = [
        "<think>Leio o eixo Y: 42,0.</think><answer>42.0</answer>",
        "<think>A barra está próxima de 40.</think><answer>40,0</answer>",
        "<answer>41.5</answer>",
        "<think>Parece 48.</think><answer>48.0</answer>",
    ]
    r_list: List[float] = []
    for txt in rollouts:
        val, _ = multimodal_verifiable_reward(txt, target_value=42.0, rel_tol=0.05, w_fmt=0.1)
        r_list.append(val)
    rewards = torch.tensor(r_list, dtype=torch.float32)
    assert torch.allclose(rewards, torch.tensor([1.0, 1.0, 0.9, 0.1]), atol=1e-6)

    # 2) Teste de vantagens e perda GRPO
    G, T = 4, 6
    logp_old = torch.full((G, T), -1.2)
    logp_ref = torch.full((G, T), -1.25)
    logp_new = logp_old.clone().detach().requires_grad_(True)
    token_mask = torch.ones((G, T))
    loss, adv, info = grpo_advantages_and_loss(
        logp_new, logp_old, logp_ref, rewards, token_mask, clip_eps=0.2, beta_kl=0.04
    )
    loss.backward()
    assert abs(float(adv.mean())) < 1e-6
    assert info["mean_kl"] >= 0.0
    assert logp_new.grad is not None
    # Gradiente da perda em relação a logp_new deve ser negativo para vantagens positivas (aumenta logp)
    assert float(logp_new.grad[0].mean()) < 0.0
    assert float(logp_new.grad[3].mean()) > 0.0

    # 3) Teste de crop_and_zoom_tensor preservando detalhe de alta frequência em ROI pequena
    # Imagem 128x128 com listras alternadas de 2 px (simulando texto/OCR fino) na ROI [0.25, 0.25, 0.50, 0.50]
    img = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
    for col in range(32, 64):
        if ((col - 32) // 2) % 2 == 0:
            img[:, :, 36:60, col] = 1.0

    global_down = F.interpolate(img, size=(32, 32), mode="bilinear", align_corners=False)
    roi_in_global = global_down[:, :, 8:16, 8:16]
    zoomed_roi, m_patch = crop_and_zoom_tensor(
        img, bbox_norm=(0.25, 0.25, 0.50, 0.50), out_size=(32, 32), patch_size=8
    )

    # Contraste (desvio-padrão interno) preserva as barras no zoom, mas borra no global_down
    std_global = float(roi_in_global.std())
    std_zoom = float(zoomed_roi.std())
    assert math.isclose(m_patch, 16.0, rel_tol=1e-6)
    assert std_zoom > 2.0 * std_global

    return {
        "grpo_loss": info["loss"],
        "grpo_kl": info["mean_kl"],
        "m_patch": m_patch,
        "std_global": std_global,
        "std_zoom": std_zoom,
    }


if __name__ == "__main__":
    print("=== EX 19.1 (Decomposição perceptual vs. simbólica) ===")
    for k, v in ex_19_1().items():
        print(f"  {k}: {v:.6f}")

    print("\n=== Proposição 19.1 (Reward hacking perceptual) ===")
    for k, v in prop_19_1_check().items():
        print(f"  {k}: {v:.6f}")

    print("\n=== EX 19.2 (Grupo GRPO G=4) ===")
    for k, v in ex_19_2().items():
        print(f"  {k}: {v:.6f}")

    print("\n=== Orçamento crop_zoom ===")
    for k, v in ex_19_zoom_budget().items():
        print(f"  {k}: {v:.6f}")

    print("\n=== Exercise 19.1 ===")
    print(" ", {k: round(v, 6) for k, v in ex_19_exercise_1().items()})

    print("\n=== Exercise 19.2 ===")
    print(" ", {k: round(v, 6) for k, v in ex_19_exercise_2().items()})

    print("\n=== Exercise 19.3 ===")
    print(" ", {k: round(v, 6) for k, v in ex_19_exercise_3().items()})

    print("\n=== Exercise 19.4 ===")
    print(" ", {k: round(v, 6) for k, v in ex_19_exercise_4().items()})

    print("\n=== Exercise 19.5 ===")
    print(" ", {k: round(v, 6) for k, v in ex_19_exercise_5().items()})

    print("\n=== Codewalk cap19 ===")
    for k, v in verify_codewalk_cap19().items():
        print(f"  {k}: {v:.6f}")

    print("\nALL CAP19 CHECKS PASSED!")
