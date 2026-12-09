from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

GIB = 1024 ** 3
LUMEN_7B_PSI = 5_939_400_704  # Especificacao congelada em cap07 / cap09 (untied)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def log_sigmoid(x: float) -> float:
    return -math.log1p(math.exp(-x))


def analytic_optimal_policy(
    pi_ref: np.ndarray, rewards: np.ndarray, beta: float
) -> tuple[np.ndarray, float, float]:
    """Calcula pi*(y|x), Z(x) e o valor otimo do objetivo KL-regularizado."""
    unnorm = pi_ref * np.exp(rewards / beta)
    z_x = float(np.sum(unnorm))
    pi_star = unnorm / z_x
    kl = float(np.sum(pi_star * np.log(pi_star / pi_ref)))
    obj = float(np.sum(pi_star * rewards)) - beta * kl
    assert abs(obj - beta * math.log(z_x)) < 1e-12
    return pi_star, z_x, obj


def verify_lab_presets() -> None:
    """Valida todos os valores citados no fallback_summary de cap14-lab-dpo."""
    # Preset 1: margem-correta (beta=0.1, logRatioW=+1.2, logRatioL=-0.4)
    beta = 0.1
    rw = beta * 1.2
    rl = beta * (-0.4)
    margin = rw - rl
    w_grad = sigmoid(rl - rw)
    loss = -log_sigmoid(margin)
    assert abs(margin - 0.16) < 1e-12
    assert abs(w_grad - 0.46008511544443426) < 1e-12
    assert abs(loss - 0.6163437730407396) < 1e-12

    # Inversao de sinais: (-1.2, +0.4)
    rw_inv = beta * (-1.2)
    rl_inv = beta * 0.4
    margin_inv = rw_inv - rl_inv
    w_grad_inv = sigmoid(rl_inv - rw_inv)
    loss_inv = -log_sigmoid(margin_inv)
    assert abs(margin_inv - (-0.16)) < 1e-12
    assert abs(w_grad_inv - 0.5399148845555657) < 1e-12
    assert abs(loss_inv - 0.7763437730407396) < 1e-12
    assert abs((w_grad + w_grad_inv) - 1.0) < 1e-12

    # Beta alto: beta=0.5, (+1.2, -0.4)
    beta_hi = 0.5
    margin_hi = beta_hi * (1.2 - (-0.4))
    w_grad_hi = sigmoid(-margin_hi)
    loss_hi = -log_sigmoid(margin_hi)
    assert abs(margin_hi - 0.80) < 1e-12
    assert abs(w_grad_hi - 0.31002551887238755) < 1e-12
    assert abs(loss_hi - 0.3711006659477777) < 1e-12


def verify_checkpoint_implicit_margin() -> float:
    """Valida cap14-chk-invariancia-zx e suas armadilhas."""
    beta = 0.2
    log_ratio_w = 1.5
    log_ratio_l = -1.0
    expected = beta * (log_ratio_w - log_ratio_l)
    assert abs(expected - 0.5) < 1e-12

    # Traps
    trap_no_beta = log_ratio_w - log_ratio_l  # 2.5
    trap_sum = beta * (log_ratio_w + log_ratio_l)  # 0.1
    trap_inverted = -expected  # -0.5
    assert abs(trap_no_beta - 2.5) < 1e-12
    assert abs(trap_sum - 0.1) < 1e-12
    assert abs(trap_inverted - (-0.5)) < 1e-12
    return float(expected)


def verify_checkpoint_ipo_margin() -> float:
    """Valida cap14-chk-ipo-margem-finita e suas armadilhas."""
    beta = 0.25
    expected = 1.0 / (2.0 * beta)
    assert abs(expected - 2.0) < 1e-12

    # Traps
    trap_2beta = 2.0 * beta  # 0.5
    trap_inv_beta = 1.0 / beta  # 4.0
    trap_half_beta = beta / 2.0  # 0.125
    assert abs(trap_2beta - 0.5) < 1e-12
    assert abs(trap_inv_beta - 4.0) < 1e-12
    assert abs(trap_half_beta - 0.125) < 1e-12
    return float(expected)


def verify_worked_example_dpo() -> None:
    """Valida cap14-we-dpo-discreto: pi* fechada, inversao exata e peso w_theta."""
    pi_ref = np.array([0.50, 0.30, 0.20], dtype=np.float64)
    rewards = np.array([1.0, 2.0, 0.0], dtype=np.float64)
    beta = 0.5

    pi_star, z_x, obj_star = analytic_optimal_policy(pi_ref, rewards, beta)
    assert abs(z_x - 20.273973059408597) < 1e-9
    assert abs(pi_star[0] - 0.18223009563242937) < 1e-9
    assert abs(pi_star[1] - 0.8079050397249107) < 1e-9
    assert abs(pi_star[2] - 0.009864864642659938) < 1e-9
    assert abs(obj_star - 1.5046689740673265) < 1e-9

    # Conferir que qualquer perturbacao em pi* reduz estritamente o objetivo J(pi)
    rng = np.random.default_rng(42)
    for _ in range(200):
        cand = rng.dirichlet(np.ones(3))
        kl = float(np.sum(cand * np.log(cand / pi_ref)))
        obj_cand = float(np.sum(cand * rewards)) - beta * kl
        assert obj_cand <= obj_star + 1e-12

    # Passo 2: inversao da recompensa implicita
    r_hat = beta * np.log(pi_star / pi_ref)
    shift = beta * math.log(z_x)
    assert np.allclose(r_hat, rewards - shift, atol=1e-12)
    assert abs((r_hat[1] - r_hat[0]) - (rewards[1] - rewards[0])) < 1e-12
    p_bt = sigmoid(r_hat[1] - r_hat[0])
    assert abs(p_bt - sigmoid(1.0)) < 1e-12
    assert abs(p_bt - 0.7310585786300049) < 1e-9

    # Passo 3 (faded): peso de gradiente em regime de acerto vs. inversao
    # Estado (i) acerto: log_ratio_w = +3.0, log_ratio_l = +0.5
    margin_ok = beta * (3.0 - 0.5)
    w_ok = sigmoid(-margin_ok)
    loss_ok = -log_sigmoid(margin_ok)
    assert abs(margin_ok - 1.25) < 1e-12
    assert abs(w_ok - 0.22270013882530884) < 1e-9
    assert abs(loss_ok - 0.2519290813453729) < 1e-9

    # Estado (ii) inversao: log_ratio_w = -1.0, log_ratio_l = +2.0
    margin_inv = beta * (-1.0 - 2.0)
    w_inv = sigmoid(-margin_inv)
    loss_inv = -log_sigmoid(margin_inv)
    assert abs(margin_inv - (-1.50)) < 1e-12
    assert abs(w_inv - 0.8175744761936437) < 1e-9
    assert abs(loss_inv - 1.7014132779827524) < 1e-9
    assert abs((w_inv / w_ok) - 3.671189791376682) < 1e-9


def verify_codewalk() -> None:
    """Valida a implementacao de cap14-code-dpo-simpo e a convergencia para pi*."""
    torch.manual_seed(0)

    def sequence_logprobs(
        logits: torch.Tensor, labels: torch.Tensor, response_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        shift_mask = response_mask[:, 1:].float()
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_lp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        masked_lp = token_lp * shift_mask
        sum_lp = masked_lp.sum(dim=-1)
        mean_lp = sum_lp / shift_mask.sum(dim=-1).clamp_min(1.0)
        return sum_lp, mean_lp

    def dpo_loss(
        pi_w: torch.Tensor,
        pi_l: torch.Tensor,
        ref_w: torch.Tensor,
        ref_l: torch.Tensor,
        beta: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_w = beta * (pi_w - ref_w)
        r_l = beta * (pi_l - ref_l)
        margin = r_w - r_l
        loss = -F.logsigmoid(margin).mean()
        grad_weight = torch.sigmoid(-margin).mean()
        return loss, margin.mean(), grad_weight

    def simpo_loss(
        mean_pi_w: torch.Tensor,
        mean_pi_l: torch.Tensor,
        beta: float = 2.0,
        gamma: float = 0.5,
    ) -> torch.Tensor:
        margin = beta * (mean_pi_w - mean_pi_l) - gamma
        return -F.logsigmoid(margin).mean()

    # 1. Validacao tabular exata: DPO converge exatamente para pi* analitica
    pi_ref_t = torch.tensor([0.50, 0.30, 0.20], dtype=torch.float64)
    rewards_t = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64)
    beta = 0.5
    log_pi_ref = torch.log(pi_ref_t)

    # Probabilidades exatas de Bradley-Terry P*(i > j) para todos os pares (i, j)
    p_bt = torch.sigmoid(rewards_t[:, None] - rewards_t[None, :])
    theta = log_pi_ref.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=0.1)

    for _ in range(500):
        opt.zero_grad()
        log_pi = F.log_softmax(theta, dim=0)
        r_hat = beta * (log_pi - log_pi_ref)
        margins = r_hat[:, None] - r_hat[None, :]
        # Perda esperada sob todos os pares (i, j) com peso P*(i > j)
        loss = -(p_bt * F.logsigmoid(margins)).mean()
        loss.backward()
        opt.step()

    pi_dpo = F.softmax(theta.detach(), dim=0).numpy()
    pi_star, _, _ = analytic_optimal_policy(pi_ref_t.numpy(), rewards_t.numpy(), beta)
    max_err = float(np.max(np.abs(pi_dpo - pi_star)))
    assert max_err < 1e-10, f"DPO nao convergiu para pi*: max_err={max_err}"

    # 2. Teste de gradiente exato da Eq. (14.4) via autograd
    theta_g = torch.tensor([0.2, -0.3, 0.1], dtype=torch.float64, requires_grad=True)
    log_pi_g = F.log_softmax(theta_g, dim=0)
    loss_pair, _, _ = dpo_loss(
        log_pi_g[1:2], log_pi_g[0:1], log_pi_ref[1:2], log_pi_ref[0:1], beta=beta
    )
    (grad_auto,) = torch.autograd.grad(loss_pair, theta_g)

    with torch.no_grad():
        lp = F.log_softmax(theta_g, dim=0)
        p = torch.softmax(theta_g, dim=0)
        r_w = beta * (lp[1] - log_pi_ref[1])
        r_l = beta * (lp[0] - log_pi_ref[0])
        w_err = torch.sigmoid(r_l - r_w)
        # Gradiente de log_softmax(theta)_k wrt theta e e_k - p
        e_w = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
        e_l = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        grad_closed = -beta * w_err * ((e_w - p) - (e_l - p))
    assert torch.allclose(grad_auto, grad_closed, atol=1e-12)

    # 3. Teste sequencial com mascara de prompt (B=2, T=6, |V|=16)
    logits_w = torch.randn(2, 6, 16)
    logits_l = torch.randn(2, 6, 16)
    labels_w = torch.randint(0, 16, (2, 6))
    labels_l = torch.randint(0, 16, (2, 6))
    mask_w = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]])
    mask_l = torch.tensor([[0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 1, 0]])

    sum_w, mean_w = sequence_logprobs(logits_w, labels_w, mask_w)
    sum_l, mean_l = sequence_logprobs(logits_l, labels_l, mask_l)
    # Na inicializacao pi_theta == pi_ref, perda DPO deve ser exatamente log(2)
    l_init, m_init, w_init = dpo_loss(sum_w, sum_l, sum_w, sum_l, beta=0.1)
    assert abs(float(l_init) - math.log(2.0)) < 1e-6
    assert abs(float(m_init)) < 1e-6
    assert abs(float(w_init) - 0.5) < 1e-6

    l_simpo = simpo_loss(mean_w, mean_l, beta=2.0, gamma=0.5)
    assert torch.isfinite(l_simpo) and float(l_simpo) > 0.0


def verify_memory_table() -> None:
    """Valida a tabela comparativa de memoria estatica no Lumen-7B."""
    w_bf16 = (2 * LUMEN_7B_PSI) / GIB
    train_1 = (16 * LUMEN_7B_PSI) / GIB
    ppo_4 = (36 * LUMEN_7B_PSI) / GIB
    dpo_2 = (18 * LUMEN_7B_PSI) / GIB
    simpo_1 = (16 * LUMEN_7B_PSI) / GIB

    assert abs(w_bf16 - 11.062995910644531) < 1e-9
    assert abs(train_1 - 88.50396728515625) < 1e-9
    assert abs(ppo_4 - 199.13392639160156) < 1e-9
    assert abs(dpo_2 - 99.56696319580078) < 1e-9
    assert abs(simpo_1 - 88.50396728515625) < 1e-9
    assert abs((1.0 - dpo_2 / ppo_4) - 0.5) < 1e-12
    assert abs((1.0 - simpo_1 / ppo_4) - (20.0 / 36.0)) < 1e-12
    assert abs((1.0 - simpo_1 / dpo_2) - (2.0 / 18.0)) < 1e-12


def verify_ex_01() -> float:
    """Exercicio 1 (warmup): perda DPO em nats."""
    beta = 0.2
    lp_w, ref_w = -12.0, -15.0
    lp_l, ref_l = -10.5, -12.5

    r_w = beta * (lp_w - ref_w)  # 0.6
    r_l = beta * (lp_l - ref_l)  # 0.4
    margin = r_w - r_l  # 0.2
    p_bt = sigmoid(margin)
    w_grad = sigmoid(-margin)
    loss = -log_sigmoid(margin)

    assert abs(r_w - 0.6) < 1e-12
    assert abs(r_l - 0.4) < 1e-12
    assert abs(margin - 0.2) < 1e-12
    assert abs(p_bt - 0.549833997312478) < 1e-12
    assert abs(w_grad - 0.45016600268752216) < 1e-12
    assert abs(loss - 0.598138869381592) < 1e-12

    # Traps
    trap_sign = -log_sigmoid(-margin)
    trap_no_beta = -log_sigmoid((lp_w - ref_w) - (lp_l - ref_l))
    trap_no_ref = -log_sigmoid(beta * (lp_w - lp_l))
    assert abs(trap_sign - 0.798138869381592) < 1e-12
    assert abs(trap_no_beta - 0.3132616875182228) < 1e-12
    assert abs(trap_no_ref - 0.8543552444685272) < 1e-12
    return float(loss)


def verify_ex_02() -> float:
    """Exercicio 2 (fading / variation_chain): Z(x), pi*, KL e limites de entropia."""
    pi_ref = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    rewards = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    beta = 1.0

    pi_star, z_x, obj_star = analytic_optimal_policy(pi_ref, rewards, beta)
    expected_z = 0.25 + 0.50 * math.e + 0.25 * (math.e ** 2)
    assert abs(z_x - expected_z) < 1e-12
    assert abs(z_x - 3.4564049389621854) < 1e-12

    assert abs(pi_star[0] - 0.07232948812851327) < 1e-12
    assert abs(pi_star[1] - 0.39322386648296365) < 1e-12
    assert abs(pi_star[2] - 0.534446645388523) < 1e-12

    e_r = float(np.sum(pi_star * rewards))
    kl = float(np.sum(pi_star * np.log(pi_star / pi_ref)))
    h_star = float(-np.sum(pi_star * np.log(pi_star)))
    h_ref = float(-np.sum(pi_ref * np.log(pi_ref)))
    assert abs(e_r - 1.4621171572600098) < 1e-12
    assert abs(kl - 0.2218881433434547) < 1e-12
    assert abs((e_r - beta * kl) - math.log(z_x)) < 1e-12
    assert abs(obj_star - 1.240229013916555) < 1e-12
    assert abs(h_star - 0.8918442033948892) < 1e-12
    assert abs(h_ref - (1.5 * math.log(2.0))) < 1e-12

    # Traps para Z(x):
    # Esquecer pi_ref (somar apenas exp(r/beta))
    trap_no_ref = 1.0 + math.e + math.e ** 2
    # Usar r em vez de exp(r)
    trap_linear = float(np.sum(pi_ref * rewards))
    assert abs(trap_no_ref - 11.107337927389695) < 1e-12
    assert abs(trap_linear - 1.0) < 1e-12
    return float(z_x)


def verify_ex_03() -> None:
    """Exercicio 3 (diagnosis / claim_eval): contraexemplo de likelihood displacement e invariancia."""
    # (I) Contraexemplo vetorial minimo para queda simultanea de log pi(y_w)
    g_w = np.array([1.0, 0.0], dtype=np.float64)
    g_l = np.array([2.0, 1.0], dtype=np.float64)
    direction = g_w - g_l  # [-1, -1]
    dot_margin = float(np.dot(direction, direction))  # +2 > 0
    dot_w = float(np.dot(g_w, direction))  # -1 < 0
    dot_l = float(np.dot(g_l, direction))  # -3 < 0
    assert dot_margin == 2.0
    assert dot_w == -1.0
    assert dot_l == -3.0
    assert dot_l < dot_w < 0.0

    # (II) Invariancia a deslocamento g(x)
    pi_ref = np.array([0.4, 0.4, 0.2], dtype=np.float64)
    r = np.array([0.5, 1.5, -0.5], dtype=np.float64)
    g_x = 7.3
    pi1, _, _ = analytic_optimal_policy(pi_ref, r, beta=0.4)
    pi2, _, _ = analytic_optimal_policy(pi_ref, r + g_x, beta=0.4)
    assert np.allclose(pi1, pi2, atol=1e-12)

    # (III) Sem o peso sigma(r_l - r_w), o gradiente nao se anula em pi*!
    # Mesmo em pi*, a esperanca P*(y_w > y_l) - P*(y_l > y_w) != 0 para r_w != r_l.
    r_w, r_l = 2.0, 1.0
    p_wl = sigmoid(r_w - r_l)
    p_lw = sigmoid(r_l - r_w)
    # Com peso DPO: p_wl * sigma(r_l - r_w) - p_lw * sigma(r_w - r_l) == 0 identicamente
    net_dpo = p_wl * sigmoid(r_l - r_w) - p_lw * sigmoid(r_w - r_l)
    # Sem peso: p_wl - p_lw = 2*p_wl - 1 != 0
    net_unweighted = p_wl - p_lw
    assert abs(net_dpo) < 1e-12
    assert abs(net_unweighted - (2.0 * p_wl - 1.0)) < 1e-12
    assert abs(net_unweighted - 0.46211715726000974) < 1e-12


def verify_ex_04() -> float:
    """Exercicio 4 (proof / construct): gradiente do IPO e margem normalizada do SimPO."""
    # (a) Gradiente do IPO muda de sinal quando u > 1/(2*beta)
    beta_ipo = 0.5
    target = 1.0 / (2.0 * beta_ipo)  # 1.0
    # L_IPO(u) = (u - target)^2 => dL/du = 2 * (u - target)
    assert 2.0 * (0.6 - target) < 0.0  # empurra u para cima
    assert 2.0 * (1.4 - target) > 0.0  # empurra u para baixo (freia sobreajuste)

    # (b) SimPO vs soma bruta de log-probabilidades
    len_w, mean_w = 20, -0.8
    len_l, mean_l = 60, -0.6
    beta_simpo = 2.0
    gamma = 0.5

    raw_w = len_w * mean_w  # -16.0
    raw_l = len_l * mean_l  # -36.0
    raw_diff = raw_w - raw_l  # +20.0
    simpo_margin = beta_simpo * (mean_w - mean_l) - gamma  # -0.9
    loss_simpo = -log_sigmoid(simpo_margin)

    assert abs(raw_diff - 20.0) < 1e-12
    assert abs(simpo_margin - (-0.9)) < 1e-12
    assert abs(loss_simpo - 1.2411538747320878) < 1e-12

    # Traps
    trap_no_gamma = beta_simpo * (mean_w - mean_l)  # -0.4
    trap_plus_gamma = beta_simpo * (mean_w - mean_l) + gamma  # +0.1
    trap_raw = raw_diff  # +20.0
    trap_raw_scaled = beta_simpo * raw_diff - gamma  # +39.5
    assert abs(trap_no_gamma - (-0.4)) < 1e-12
    assert abs(trap_plus_gamma - 0.1) < 1e-12
    assert abs(trap_raw - 20.0) < 1e-12
    assert abs(trap_raw_scaled - 39.5) < 1e-12
    return float(simpo_margin)


def verify_ex_05() -> float:
    """Exercicio 5 (interleaved / synthesis): memoria estatica PPO vs DPO vs SimPO vs DPO+LoRA no Lumen-7B."""
    ppo_gib = (36 * LUMEN_7B_PSI) / GIB
    dpo_gib = (18 * LUMEN_7B_PSI) / GIB
    simpo_gib = (16 * LUMEN_7B_PSI) / GIB
    save_ppo_dpo = ppo_gib - dpo_gib
    save_ppo_simpo = ppo_gib - simpo_gib
    assert abs(save_ppo_dpo - 99.56696319580078) < 1e-9
    assert abs(save_ppo_simpo - 110.62995910644531) < 1e-9

    # (b) DPO + LoRA com 20_000_000 parametros treinaveis sobre espinha dorsal BF16 unica
    psi_lora = 20_000_000
    backbone_gib = (2 * LUMEN_7B_PSI) / GIB
    lora_gib = (16 * psi_lora) / GIB
    total_dpo_lora = backbone_gib + lora_gib
    assert abs(backbone_gib - 11.062995910644531) < 1e-9
    assert abs(lora_gib - 0.2980232238769531) < 1e-9
    assert abs(total_dpo_lora - 11.361019134521484) < 1e-9

    # Traps
    trap_two_backbones = 2.0 * backbone_gib + lora_gib  # 22.424015045166016
    trap_lora_only_weights = backbone_gib + (2 * psi_lora) / GIB  # 11.10024881362915
    trap_full_dpo = dpo_gib  # 99.56696319580078
    assert abs(trap_two_backbones - 22.424015045166016) < 1e-9
    assert abs(trap_lora_only_weights - 11.10024881362915) < 1e-9
    assert abs(trap_full_dpo - 99.56696319580078) < 1e-9
    return float(total_dpo_lora)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap14.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_lab_presets()
    chk_margin = verify_checkpoint_implicit_margin()
    chk_ipo = verify_checkpoint_ipo_margin()
    verify_worked_example_dpo()
    verify_codewalk()
    verify_memory_table()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    verify_ex_03()
    ex04 = verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap14-chk-invariancia-zx": chk_margin,
        "cap14-chk-ipo-margem-finita": chk_ipo,
        "cap14-ex-01": ex01,
        "cap14-ex-02": ex02,
        "cap14-ex-04": ex04,
        "cap14-ex-05": ex05,
    })
    print("cap14_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
