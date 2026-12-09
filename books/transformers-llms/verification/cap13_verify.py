from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

GIB = 1024 ** 3

# Especificação congelada do Lumen-7B (cap07 / cap09 / cap11)
LUMEN_7B = dict(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768)


def count_lumen_params(L: int, d: int, h: int, n_kv: int, d_ff: int, V: int) -> dict[str, int]:
    d_k = d // h
    gqa = 2 * d * d + 2 * d * (n_kv * d_k)
    ffn = 3 * d * d_ff
    norm_block = 2 * d
    block = gqa + ffn + norm_block
    non_emb = L * block + d
    emb = V * d
    lm_untied = 2 * emb + non_emb
    # RM e crítico substituem W_U (V * d) por cabeça escalar (d)
    rm_scalar_head = emb + non_emb + d
    return {
        "non_emb": non_emb,
        "emb": emb,
        "untied": lm_untied,
        "rm_head": rm_scalar_head,
    }


PARAMS_7B = count_lumen_params(**LUMEN_7B)
PSI_LM_7B = PARAMS_7B["untied"]
PSI_RM_7B = PARAMS_7B["rm_head"]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def bradley_terry_loss_scalar(r_w: float, r_l: float) -> tuple[float, float, float]:
    """Retorna (prob_preferencia, perda_nll, peso_gradiente_sigma_menos_delta)."""
    delta = r_w - r_l
    prob = sigmoid(delta)
    loss = math.log1p(math.exp(-delta))  # -log(sigmoid(delta)) numericamente estável
    grad_weight = sigmoid(-delta)
    return prob, loss, grad_weight


def compute_gae_list(
    rewards: list[float],
    values: list[float],
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[list[float], list[float]]:
    """Calcula resíduos TD delta_t e vantagens GAE A_t para episódio finito (V_{T+1}=0)."""
    T = len(rewards)
    assert len(values) == T
    deltas = [0.0] * T
    advs = [0.0] * T
    next_val = 0.0
    next_adv = 0.0
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * next_val - values[t]
        adv = delta + gamma * lam * next_adv
        deltas[t] = delta
        advs[t] = adv
        next_val = values[t]
        next_adv = adv
    return deltas, advs


def ppo_surrogate_scalar(rho: float, adv: float, eps: float = 0.2) -> tuple[float, float, float, bool]:
    """Retorna (termo_cru, termo_recortado, objetivo_min, recorte_ativo)."""
    unclipped = rho * adv
    rho_clipped = min(max(rho, 1.0 - eps), 1.0 + eps)
    clipped = rho_clipped * adv
    obj = min(unclipped, clipped)
    # Recorte ativo quando o termo recortado é estritamente menor que o termo cru
    clip_active = clipped < unclipped
    return unclipped, clipped, obj, clip_active


def verify_section_1_bradley_terry() -> None:
    """Valida limites da Eq. (13.1) e Proposição 13.1 (invariância a translação e gradiente)."""
    # Extremo: empate delta = 0
    p0, l0, w0 = bradley_terry_loss_scalar(1.5, 1.5)
    assert abs(p0 - 0.5) < 1e-12
    assert abs(l0 - math.log(2.0)) < 1e-12
    assert abs(w0 - 0.5) < 1e-12

    # Invariância a translação c(x) e gradiente exato via PyTorch autograd
    rw = torch.tensor(2.4, dtype=torch.float64, requires_grad=True)
    rl = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
    loss = -F.logsigmoid(rw - rl)
    loss.backward()
    expected_w = float(torch.sigmoid(-(rw.detach() - rl.detach())))
    assert abs(float(rw.grad) - (-expected_w)) < 1e-12
    assert abs(float(rl.grad) - (+expected_w)) < 1e-12

    # Translação aditiva arbitrária c(x) = +10.0 e -7.3
    for shift in (10.0, -7.3):
        p_s, l_s, w_s = bradley_terry_loss_scalar(2.4 + shift, 1.2 + shift)
        p_b, l_b, w_b = bradley_terry_loss_scalar(2.4, 1.2)
        assert abs(p_s - p_b) < 1e-12
        assert abs(l_s - l_b) < 1e-12
        assert abs(w_s - w_b) < 1e-12


def verify_checkpoint_kl_token() -> float:
    """Valida cap13-chk-kl-sinal: R_t = -beta * ln(pi_theta / pi_ref)."""
    beta = 0.10
    pi_theta = 0.10
    pi_ref = 0.40
    r_t = -beta * math.log(pi_theta / pi_ref)
    assert abs(r_t - 0.13862943611198905) < 1e-12

    # Traps
    trap_sign = beta * math.log(pi_theta / pi_ref)
    trap_no_beta = -math.log(pi_theta / pi_ref)
    trap_log10 = -beta * math.log10(pi_theta / pi_ref)
    trap_log2 = -beta * math.log2(pi_theta / pi_ref)
    assert abs(trap_sign - (-0.13862943611198905)) < 1e-12
    assert abs(trap_no_beta - 1.3862943611198905) < 1e-12
    assert abs(trap_log10 - 0.06020599913279624) < 1e-12
    assert abs(trap_log2 - 0.2) < 1e-12

    # Verificação de que E_{a ~ pi_theta}[R_t] = -beta * D_KL <= 0
    # Exemplo binário: pi_theta = (0.10, 0.90), pi_ref = (0.40, 0.60)
    kl = 0.10 * math.log(0.10 / 0.40) + 0.90 * math.log(0.90 / 0.60)
    assert kl > 0.0
    expected_r = -beta * kl
    assert expected_r < 0.0
    return r_t


def verify_checkpoint_ppo_asymmetry() -> float:
    """Valida cap13-chk-ppo-min: A_t = -2.0, eps = 0.2, rho_t = 1.5."""
    unclipped, clipped, obj, active = ppo_surrogate_scalar(rho=1.5, adv=-2.0, eps=0.2)
    assert abs(unclipped - (-3.0)) < 1e-12
    assert abs(clipped - (-2.4)) < 1e-12
    assert abs(obj - (-3.0)) < 1e-12
    assert active is False  # Gradiente NÃO é zerado!

    # Traps
    trap_clipped = 1.2 * (-2.0)
    trap_sign = 1.5 * 2.0
    trap_lower_bound = 0.8 * (-2.0)
    assert abs(trap_clipped - (-2.4)) < 1e-12
    assert abs(trap_sign - 3.0) < 1e-12
    assert abs(trap_lower_bound - (-1.6)) < 1e-12
    return obj


def verify_worked_example() -> None:
    """Valida todos os passos do Exemplo 13.1 (cap13-we-rlhf-completo)."""
    # Passo 1: Bradley-Terry com r_w = 2.4, r_l = 1.2
    prob, loss, grad_w = bradley_terry_loss_scalar(2.4, 1.2)
    assert abs(prob - 0.7685247834990175) < 1e-12
    assert abs(loss - 0.2632824673380312) < 1e-12
    assert abs(grad_w - 0.23147521650098238) < 1e-12

    # Passo 2: Recompensas KL e GAE em T = 3 tokens
    beta = 0.10
    log_ratios = [0.5, -0.2, 0.4]
    r_phi = 2.4
    rewards = [-beta * lr for lr in log_ratios]
    rewards[-1] += r_phi
    assert [round(r, 6) for r in rewards] == [-0.05, 0.02, 2.36]
    assert abs(sum(rewards) - (r_phi - beta * sum(log_ratios))) < 1e-12
    assert abs(sum(rewards) - 2.33) < 1e-12

    values = [1.80, 2.00, 2.10]
    deltas, advs = compute_gae_list(rewards, values, gamma=1.0, lam=0.95)
    assert abs(deltas[0] - 0.15) < 1e-12
    assert abs(deltas[1] - 0.12) < 1e-12
    assert abs(deltas[2] - 0.26) < 1e-12
    assert abs(advs[2] - 0.26) < 1e-12
    assert abs(advs[1] - 0.367) < 1e-12
    assert abs(advs[0] - 0.49865) < 1e-12

    # Passo 3: PPO recortado (Caso A: A_1 > 0, rho = 1.35; Caso B: A < 0, rho = 0.70)
    u_a, c_a, o_a, act_a = ppo_surrogate_scalar(rho=1.35, adv=advs[0], eps=0.2)
    assert abs(u_a - 0.6731775) < 1e-12
    assert abs(c_a - 0.59838) < 1e-12
    assert abs(o_a - 0.59838) < 1e-12
    assert act_a is True

    u_b, c_b, o_b, act_b = ppo_surrogate_scalar(rho=0.70, adv=-0.40, eps=0.2)
    assert abs(u_b - (-0.28)) < 1e-12
    assert abs(c_b - (-0.32)) < 1e-12
    assert abs(o_b - (-0.32)) < 1e-12
    assert act_b is True

    # Passo 4 (faded): A = -0.40, rho = 1.35 -> recorte inativo
    u_f, c_f, o_f, act_f = ppo_surrogate_scalar(rho=1.35, adv=-0.40, eps=0.2)
    assert abs(u_f - (-0.54)) < 1e-12
    assert abs(c_f - (-0.48)) < 1e-12
    assert abs(o_f - (-0.54)) < 1e-12
    assert act_f is False


def verify_codewalk_rlhf_ppo() -> None:
    """Espelho exato do codewalk cap13-code-rlhf-ppo (Bradley-Terry + GAE + PPO KL)."""
    torch.manual_seed(13)

    def bradley_terry_loss(r_w: torch.Tensor, r_l: torch.Tensor) -> torch.Tensor:
        return -F.logsigmoid(r_w - r_l).mean()

    def compute_gae(
        rewards: torch.Tensor,
        values: torch.Tensor,
        gamma: float = 1.0,
        lam: float = 0.95,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = rewards.shape
        adv = torch.zeros_like(rewards)
        gae = torch.zeros(B, dtype=rewards.dtype)
        next_v = torch.zeros(B, dtype=rewards.dtype)
        for t in range(T - 1, -1, -1):
            delta = rewards[:, t] + gamma * next_v - values[:, t]
            gae = delta + gamma * lam * gae
            adv[:, t] = gae
            next_v = values[:, t]
        return adv, adv + values

    # Mini-política categórica (T=4 passos, |V|=6 tokens) ancorada em pi_ref
    T, V = 4, 6
    ref_logits = torch.zeros(T, V)
    policy_logits = ref_logits.clone().detach().requires_grad_(True)
    critic_values = torch.zeros(T, requires_grad=True)
    # Recompensa proxy favorece tokens de índice alto (0..5)
    token_scores = torch.tensor([-1.0, -0.4, 0.0, 0.4, 0.8, 1.4])

    # Checagem rápida de Bradley-Terry (invariância a translação)
    bt_base = bradley_terry_loss(torch.tensor([2.4]), torch.tensor([1.2]))
    bt_shift = bradley_terry_loss(torch.tensor([12.4]), torch.tensor([11.2]))
    assert torch.allclose(bt_base, bt_shift, atol=1e-7)

    opt = torch.optim.Adam([policy_logits, critic_values], lr=0.08)
    beta, eps, B = 0.50, 0.20, 256

    def expected_metrics(logits: torch.Tensor) -> tuple[float, float]:
        log_p = F.log_softmax(logits, dim=-1)
        log_ref = F.log_softmax(ref_logits, dim=-1)
        p = log_p.exp()
        exp_r = (p * token_scores).sum().item()
        kl = (p * (log_p - log_ref)).sum().item()
        return exp_r, kl

    r0, kl0 = expected_metrics(policy_logits.detach())
    for _ in range(30):
        with torch.no_grad():
            log_old_all = F.log_softmax(policy_logits, dim=-1)
            log_ref_all = F.log_softmax(ref_logits, dim=-1)
            actions = torch.distributions.Categorical(logits=policy_logits).sample((B,))
            log_old = log_old_all.unsqueeze(0).expand(B, -1, -1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            log_ref = log_ref_all.unsqueeze(0).expand(B, -1, -1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            rewards = -beta * (log_old - log_ref)
            rewards[:, -1] += token_scores[actions].sum(dim=-1)
            vals_old = critic_values.detach().unsqueeze(0).expand(B, -1)
            adv, ret = compute_gae(rewards, vals_old, gamma=1.0, lam=0.95)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for _ in range(4):
            log_new_all = F.log_softmax(policy_logits, dim=-1)
            log_new = log_new_all.unsqueeze(0).expand(B, -1, -1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            rho = (log_new - log_old).exp()
            surr1 = rho * adv
            surr2 = torch.clamp(rho, 1.0 - eps, 1.0 + eps) * adv
            loss_pi = -torch.minimum(surr1, surr2).mean()
            loss_v = 0.5 * F.mse_loss(critic_values.unsqueeze(0).expand(B, -1), ret)
            opt.zero_grad()
            (loss_pi + 0.5 * loss_v).backward()
            opt.step()

    r1, kl1 = expected_metrics(policy_logits.detach())
    j0, j1 = r0 - beta * kl0, r1 - beta * kl1
    assert r1 > r0 + 2.5, f"Recompensa deveria crescer substancialmente: {r0:.3f} -> {r1:.3f}"
    assert j1 > j0 + 1.5, f"Objetivo KL-regularizado deveria crescer: {j0:.3f} -> {j1:.3f}"
    assert 0.5 < kl1 < 3.5, f"KL fora da faixa controlada esperada: {kl1:.3f}"


def verify_section_4_memory_and_goodhart() -> None:
    """Valida tabela de memória 4 modelos no Lumen-7B e curva estilizada de Goodhart."""
    assert PSI_LM_7B == 5_939_400_704
    assert PSI_RM_7B == 5_805_187_072
    assert PSI_LM_7B - PSI_RM_7B == 32768 * 4096 - 4096  # W_U - w_r = 134,213,632

    mem_sft_gib = (16 * PSI_LM_7B) / GIB
    mem_ref_gib = (2 * PSI_LM_7B) / GIB
    mem_critic_exact_gib = (16 * PSI_RM_7B) / GIB
    mem_rm_exact_gib = (2 * PSI_RM_7B) / GIB

    total_rule_36_gib = (36 * PSI_LM_7B) / GIB
    total_exact_gib = mem_sft_gib + mem_ref_gib + mem_critic_exact_gib + mem_rm_exact_gib
    diff_gib = total_rule_36_gib - total_exact_gib
    diff_pct = (diff_gib / total_rule_36_gib) * 100.0

    assert abs(mem_sft_gib - 88.5039672852) < 1e-8
    assert abs(mem_ref_gib - 11.0629959106) < 1e-8
    assert abs(mem_critic_exact_gib - 86.5040283203) < 1e-8
    assert abs(mem_rm_exact_gib - 10.8130035400) < 1e-8
    assert abs(total_rule_36_gib - 199.1339263916) < 1e-8
    assert abs(total_exact_gib - 196.8839950562) < 1e-8
    assert abs(diff_gib - 2.2499313354) < 1e-8
    assert abs(diff_pct - 1.1298583703) < 1e-6
    assert abs(36 / 16 - 2.25) < 1e-12

    # Curva estilizada de Goodhart (cap13-chart-goodhart):
    # d = sqrt(D_KL) em [0, 0.5, 1.0, ..., 6.0]
    ds = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    proxy_vals = [round(1.20 * d, 3) for d in ds]
    gold_vals = [round(d * (1.20 - 0.65 * math.log(1.0 + d)), 3) for d in ds]
    expected_proxy = [0.0, 0.6, 1.2, 1.8, 2.4, 3.0, 3.6, 4.2, 4.8, 5.4, 6.0, 6.6, 7.2]
    expected_gold = [0.0, 0.468, 0.749, 0.907, 0.972, 0.964, 0.897, 0.778, 0.615, 0.414, 0.177, -0.092, -0.389]
    assert proxy_vals == expected_proxy, f"proxy mismatch: {proxy_vals}"
    assert gold_vals == expected_gold, f"gold mismatch: {gold_vals}"

    # Pico exato de R*(d) = d(1.20 - 0.65 ln(1+d)): d* ~ 2.1879
    # Encontrar raiz de f'(d) = 1.20 - 0.65*ln(1+d) - 0.65*d/(1+d) = 0 por bisseção
    lo, hi = 1.0, 4.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        deriv = 1.20 - 0.65 * math.log(1.0 + mid) - 0.65 * mid / (1.0 + mid)
        if deriv > 0:
            lo = mid
        else:
            hi = mid
    d_star = 0.5 * (lo + hi)
    r_star = d_star * (1.20 - 0.65 * math.log(1.0 + d_star))
    assert abs(d_star - 2.1890591939) < 1e-8
    assert abs(r_star - 0.9767103434) < 1e-8
    d_zero = math.exp(1.20 / 0.65) - 1.0
    assert abs(d_zero - 5.3354056581) < 1e-8


def verify_ex_01() -> float:
    """Valida cap13-ex-01: Bradley-Terry com ranqueamento invertido (r_w=-0.5, r_l=0.9)."""
    prob, loss, grad_w = bradley_terry_loss_scalar(-0.5, 0.9)
    assert abs(prob - 0.19781611144141825) < 1e-12
    assert abs(loss - 1.6204174099184568) < 1e-12
    assert abs(grad_w - 0.8021838885585818) < 1e-12

    # Comparação com par bem ranqueado (delta = +1.4)
    p_ok, l_ok, w_ok = bradley_terry_loss_scalar(0.9, -0.5)
    assert abs(w_ok - 0.19781611144141825) < 1e-12
    assert abs(grad_w / w_ok - math.exp(1.4)) < 1e-12  # ~4.0552x maior!
    assert abs(l_ok - 0.22041740991845692) < 1e-12

    # Invariância sob c(x) = +5.0
    _, l_shift, _ = bradley_terry_loss_scalar(4.5, 5.9)
    assert abs(l_shift - loss) < 1e-12

    # Traps
    trap_reversed = l_ok
    trap_prob = prob
    trap_log2 = loss / math.log(2.0)
    assert abs(trap_reversed - 0.22041740991845692) < 1e-12
    assert abs(trap_prob - 0.19781611144141825) < 1e-12
    assert abs(trap_log2 - 2.3377681615) < 1e-8
    return loss


def verify_ex_02() -> float:
    """Valida cap13-ex-02: GAE em T=4 tokens para lambda = 0, 0.8 e 1."""
    rewards = [-0.04, -0.06, 0.02, 1.68]
    values = [1.50, 1.40, 1.55, 1.60]

    deltas, adv_0 = compute_gae_list(rewards, values, gamma=1.0, lam=0.0)
    _, adv_08 = compute_gae_list(rewards, values, gamma=1.0, lam=0.8)
    _, adv_1 = compute_gae_list(rewards, values, gamma=1.0, lam=1.0)

    assert [round(d, 6) for d in deltas] == [-0.14, 0.09, 0.07, 0.08]
    assert abs(adv_0[0] - (-0.14)) < 1e-12
    assert abs(adv_08[3] - 0.08) < 1e-12
    assert abs(adv_08[2] - 0.134) < 1e-12
    assert abs(adv_08[1] - 0.1972) < 1e-12
    assert abs(adv_08[0] - 0.01776) < 1e-12

    g1 = sum(rewards)
    assert abs(g1 - 1.60) < 1e-12
    assert abs(adv_1[0] - (g1 - values[0])) < 1e-12
    assert abs(adv_1[0] - 0.10) < 1e-12

    # Traps
    assert abs(adv_0[0] - (-0.14)) < 1e-12
    assert abs(adv_1[0] - 0.10) < 1e-12
    assert abs(g1 - 1.60) < 1e-12
    # Trap: multiplicar o termo delta_1 também por lambda = 0.8 -> 0.8 * (0.01776 - (-0.14)) + 0.8*(-0.14)? Não: sum_{k=0}^3 lam^{k+1} delta_{1+k} = 0.8 * 0.01776 = 0.014208
    trap_extra_lam = 0.8 * adv_08[0]
    assert abs(trap_extra_lam - 0.014208) < 1e-12
    return adv_08[0]


def verify_ex_03() -> None:
    """Valida cap13-ex-03: derivada por partes do PPO e cota inferior pessimista."""
    eps = 0.2
    # (b) Avaliações em rho = 1.4 com A = +1.5 e A = -1.5
    u_pos, c_pos, o_pos, act_pos = ppo_surrogate_scalar(1.4, 1.5, eps)
    assert abs(u_pos - 2.1) < 1e-12
    assert abs(c_pos - 1.8) < 1e-12
    assert abs(o_pos - 1.8) < 1e-12
    assert act_pos is True

    u_neg, c_neg, o_neg, act_neg = ppo_surrogate_scalar(1.4, -1.5, eps)
    assert abs(u_neg - (-2.1)) < 1e-12
    assert abs(c_neg - (-1.8)) < 1e-12
    assert abs(o_neg - (-2.1)) < 1e-12
    assert act_neg is False

    # (a) e (d) Verificação numérica em grade fina de rho e A
    rhos = np.linspace(0.05, 3.0, 200)
    for adv in (-2.5, -0.5, 0.5, 2.5):
        for rho in rhos:
            _, _, obj, _ = ppo_surrogate_scalar(float(rho), adv, eps)
            assert obj <= rho * adv + 1e-12
        _, _, obj_one, _ = ppo_surrogate_scalar(1.0, adv, eps)
        assert abs(obj_one - adv) < 1e-12


def verify_ex_04() -> None:
    """Valida cap13-ex-04: claim_eval sobre deslocamento c(x) e assimetria KL reversa vs. direta."""
    pi_ref = np.array([0.99, 0.01])
    rewards = np.array([0.0, 10.0])
    beta = 1.0

    def kl_div(p: np.ndarray, q: np.ndarray) -> float:
        return float(np.sum(p * np.log(p / q)))

    pi_conc = np.array([0.01, 0.99])  # concentra na ação b
    pi_cover = np.array([0.50, 0.50])  # cobre ambas as ações

    # KL reversa D_KL(pi || pi_ref) vs KL direta D_KL(pi_ref || pi)
    kl_rev_conc = kl_div(pi_conc, pi_ref)
    kl_fwd_conc = kl_div(pi_ref, pi_conc)
    kl_rev_cover = kl_div(pi_cover, pi_ref)
    kl_fwd_cover = kl_div(pi_ref, pi_cover)

    assert abs(kl_rev_conc - 4.5032174531) < 1e-8
    assert abs(kl_fwd_conc - 4.5032174531) < 1e-8
    assert abs(kl_rev_cover - 1.6144630804) < 1e-8
    assert abs(kl_fwd_cover - 0.6371456462) < 1e-8

    # Caso extremo decisivo: pi_mode = (0.001, 0.999) vs pi_cover = (0.50, 0.50)
    pi_mode = np.array([0.001, 0.999])
    kl_rev_mode = kl_div(pi_mode, pi_ref)   # 4.5927 nats (finito e moderado)
    kl_fwd_mode = kl_div(pi_ref, pi_mode)   # 6.7827 nats (explode como -0.99 * ln(pi(a))!)
    assert abs(kl_rev_mode - 4.5926678110) < 1e-8
    assert abs(kl_fwd_mode - 6.7826861968) < 1e-8

    # Objetivo J sob reversa vs direta em pi_mode vs pi_cover
    j_rev_mode = float(np.dot(pi_mode, rewards)) - beta * kl_rev_mode
    j_fwd_mode = float(np.dot(pi_mode, rewards)) - beta * kl_fwd_mode
    j_rev_cover = float(np.dot(pi_cover, rewards)) - beta * kl_rev_cover
    j_fwd_cover = float(np.dot(pi_cover, rewards)) - beta * kl_fwd_cover
    assert abs(j_rev_mode - 5.3973321890) < 1e-8
    assert abs(j_fwd_mode - 3.2073138032) < 1e-8
    assert abs(j_rev_cover - 3.3855369196) < 1e-8
    assert abs(j_fwd_cover - 4.3628543538) < 1e-8
    # Sob KL reversa, pi_mode vence pi_cover (5.40 > 3.38); sob KL direta, pi_cover vence pi_mode (4.36 > 3.21)!
    assert j_rev_mode > j_rev_cover
    assert j_fwd_cover > j_fwd_mode

    # (i) Solução ótima exata sob KL reversa (invariante a c(x))
    for shift in (0.0, 100.0, -50.0):
        unnorm = pi_ref * np.exp((rewards + shift) / beta)
        pi_opt = unnorm / np.sum(unnorm)
        if shift == 0.0:
            pi_opt_ref = pi_opt
        else:
            assert np.allclose(pi_opt, pi_opt_ref, atol=1e-12)


def verify_ex_05() -> float:
    """Valida cap13-ex-05: memória estática RLHF-PPO no Lumen-7B (full vs. LoRA no ator)."""
    # (a) Full-parameter exato (W_U substituída por cabeça escalar em V_psi e r_phi)
    mem_full_gib = (18 * PSI_LM_7B + 18 * PSI_RM_7B) / GIB
    assert abs(mem_full_gib - 196.8839950562) < 1e-8

    # (b) LoRA no ator (1% de Psi_LM treinável) compartilhando pesos base BF16 com pi_ref
    psi_lora = 0.01 * PSI_LM_7B
    mem_base_shared_gib = (2 * PSI_LM_7B) / GIB
    mem_lora_gib = (16 * psi_lora) / GIB
    mem_critic_gib = (16 * PSI_RM_7B) / GIB
    mem_rm_gib = (2 * PSI_RM_7B) / GIB
    mem_total_lora_gib = mem_base_shared_gib + mem_lora_gib + mem_critic_gib + mem_rm_gib

    assert abs(mem_base_shared_gib - 11.0629959106) < 1e-8
    assert abs(mem_lora_gib - 0.8850396729) < 1e-8
    assert abs(mem_critic_gib - 86.5040283203) < 1e-8
    assert abs(mem_rm_gib - 10.8130035400) < 1e-8
    assert abs(mem_total_lora_gib - 109.2650674438) < 1e-8

    reduction_pct = ((mem_full_gib - mem_total_lora_gib) / mem_full_gib) * 100.0
    critic_share_pct = (mem_critic_gib / mem_total_lora_gib) * 100.0
    assert abs(reduction_pct - 44.5028188235) < 1e-6
    assert abs(critic_share_pct - 79.1689698675) < 1e-6

    # (c) Mínimo de GPUs com 60 GiB úteis para estados estáticos
    gpus_full = math.ceil(mem_full_gib / 60.0)
    gpus_lora = math.ceil(mem_total_lora_gib / 60.0)
    assert gpus_full == 4
    assert gpus_lora == 2

    # Traps para numeric_check (mem_total_lora_gib)
    trap_no_share = mem_total_lora_gib + mem_base_shared_gib  # 120.3281
    trap_all_lm = (2 * PSI_LM_7B + 16 * psi_lora + 18 * PSI_LM_7B) / GIB  # 111.5150
    trap_no_lora_states = mem_base_shared_gib + mem_critic_gib + mem_rm_gib  # 108.3800
    assert abs(trap_no_share - 120.3280633545) < 1e-8
    assert abs(trap_all_lm - 111.5149987793) < 1e-8
    assert abs(trap_no_lora_states - 108.3800277710) < 1e-8
    return mem_total_lora_gib


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap13.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (tol <= 1e-9)."""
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
    verify_section_1_bradley_terry()
    chk_kl = verify_checkpoint_kl_token()
    chk_ppo = verify_checkpoint_ppo_asymmetry()
    verify_worked_example()
    verify_codewalk_rlhf_ppo()
    verify_section_4_memory_and_goodhart()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    computed = {
        "cap13-chk-kl-sinal": chk_kl,
        "cap13-chk-ppo-min": chk_ppo,
        "cap13-ex-01": ex01,
        "cap13-ex-02": ex02,
        "cap13-ex-05": ex05,
    }
    validate_env_numeric_checks(computed)
    print("cap13_verify.py: todas as verificacoes passaram com sucesso.")
    for k, v in computed.items():
        print(f"  {k}: {v:.10f}")


if __name__ == "__main__":
    main()
