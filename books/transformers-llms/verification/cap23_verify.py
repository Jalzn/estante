#!/usr/bin/env python3
"""Verificação computacional completa do Capítulo 23 (Policy Gradient, GAE, PPO e GRPO).

Valida 100% dos cálculos numéricos de:
- Exemplo trabalhado 23.1 (GAE em T=3 tokens, comparação TD(0) vs. GAE vs. Monte Carlo)
- Tabela 23.1 (memória dos 4 modelos no PPO vs. GRPO)
- Exemplo trabalhado 23.2 (vantagens intragrupo GRPO, recorte PPO e estimador k3 de Schulman)
- Bloco codewalk executável em PyTorch (GAE, PPO clip, GRPO e Monte Carlo k3 vs. k1)
- Exercícios 23.1 a 23.5
"""

import math
from typing import List, Tuple

import numpy as np
import torch


GIB = 1024 ** 3


def compute_gae_torch(
    rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calcula resíduos TD delta_t e vantagens GAE via recorrência regressiva.

    rewards: (T,), values: (T + 1,) com values[T] = V(s_{T+1}) = 0 no fim do episódio.
    """
    t_len = rewards.shape[0]
    deltas = rewards + gamma * values[1:] - values[:-1]
    adv = torch.zeros_like(rewards)
    running = 0.0
    for t in range(t_len - 1, -1, -1):
        running = float(deltas[t].item()) + gamma * lam * running
        adv[t] = running
    return deltas, adv


def ppo_clipped_objective(
    ratios: torch.Tensor, advantages: torch.Tensor, eps: float = 0.2
) -> torch.Tensor:
    """Objetivo substituto recortado L^{CLIP} por token (a ser maximizado)."""
    unclipped = ratios * advantages
    clipped = torch.clamp(ratios, 1.0 - eps, 1.0 + eps) * advantages
    return torch.minimum(unclipped, clipped)


def grpo_advantages_torch(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Vantagem relativa intragrupo (normalização populacional com unbiased=False)."""
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    return (rewards - mean) / (std + eps)


# ---------------------------------------------------------------------------
# Exemplos trabalhados e tabelas
# ---------------------------------------------------------------------------

def test_worked_example_gae() -> None:
    """Exemplo trabalhado 23.1: GAE para T=3, gamma=1.0, lambda=0.95."""
    rewards = torch.tensor([-0.05, -0.05, 1.90], dtype=torch.float64)
    values = torch.tensor([0.80, 1.00, 1.30, 0.00], dtype=torch.float64)
    gamma, lam = 1.0, 0.95

    deltas, adv = compute_gae_torch(rewards, values, gamma, lam)
    # delta_1 = -0.05 + 1.00 - 0.80 = 0.15
    # delta_2 = -0.05 + 1.30 - 1.00 = 0.25
    # delta_3 =  1.90 + 0.00 - 1.30 = 0.60
    assert torch.allclose(deltas, torch.tensor([0.15, 0.25, 0.60], dtype=torch.float64), atol=1e-12)

    # Recorrência regressiva:
    # A_3 = 0.60
    # A_2 = 0.25 + 0.95 * 0.60 = 0.25 + 0.57 = 0.82
    # A_1 = 0.15 + 0.95 * 0.82 = 0.15 + 0.779 = 0.929
    assert torch.allclose(adv, torch.tensor([0.929, 0.820, 0.600], dtype=torch.float64), atol=1e-12)

    # Comparação com lambda=0 (TD(0)) e lambda=1 (Monte Carlo = G_t - V(s_t))
    _, adv_td0 = compute_gae_torch(rewards, values, gamma=1.0, lam=0.0)
    _, adv_mc = compute_gae_torch(rewards, values, gamma=1.0, lam=1.0)
    # G_1 = 1.80 -> G_1 - V_1 = 1.00; G_2 = 1.85 -> 0.85; G_3 = 1.90 -> 0.60
    assert torch.allclose(adv_td0, deltas, atol=1e-12)
    assert torch.allclose(adv_mc, torch.tensor([1.00, 0.85, 0.60], dtype=torch.float64), atol=1e-12)

    print(
        f"[OK] Ex 23.1 GAE: deltas={deltas.tolist()}, GAE={adv.tolist()}, "
        f"MC={adv_mc.tolist()}"
    )


def test_table_ppo_vs_grpo_memory() -> None:
    """Tabela 23.1: orçamento estático dos 4 modelos no PPO vs. GRPO (N = 7.0B nominal)."""
    n7 = 7.0e9
    actor_gb = 16 * n7 / 1e9   # 112 GB
    critic_gb = 16 * n7 / 1e9  # 112 GB
    ref_gb = 2 * n7 / 1e9      # 14 GB
    rm_gb = 2 * n7 / 1e9       # 14 GB

    ppo_gb = actor_gb + critic_gb + ref_gb + rm_gb  # 252 GB (36N)
    grpo_rm_gb = actor_gb + ref_gb + rm_gb          # 140 GB (20N)
    grpo_vr_gb = actor_gb + ref_gb                  # 126 GB (18N)

    assert math.isclose(ppo_gb, 252.0, abs_tol=1e-12)
    assert math.isclose(grpo_rm_gb, 140.0, abs_tol=1e-12)
    assert math.isclose(grpo_vr_gb, 126.0, abs_tol=1e-12)
    assert math.isclose((ppo_gb - grpo_rm_gb) / ppo_gb, 4.0 / 9.0, abs_tol=1e-12)  # 44.44%
    assert math.isclose((ppo_gb - grpo_vr_gb) / ppo_gb, 0.5, abs_tol=1e-12)        # 50.00%

    ppo_gib = ppo_gb * 1e9 / GIB
    grpo_rm_gib = grpo_rm_gb * 1e9 / GIB
    grpo_vr_gib = grpo_vr_gb * 1e9 / GIB
    print(
        f"[OK] Tabela 23.1 Memória (7B): PPO={ppo_gb:.0f} GB ({ppo_gib:.2f} GiB) | "
        f"GRPO+RM={grpo_rm_gb:.0f} GB ({grpo_rm_gib:.2f} GiB, -44.4%) | "
        f"GRPO-VR={grpo_vr_gb:.0f} GB ({grpo_vr_gib:.2f} GiB, -50.0%)"
    )


def test_worked_example_grpo_and_k3() -> None:
    """Exemplo trabalhado 23.2: vantagens GRPO, recorte PPO e estimador k3."""
    # Parte 1: grupo binário r = [1, 0, 1, 0]
    r_bin = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    a_bin = grpo_advantages_torch(r_bin, eps=0.0)
    assert torch.allclose(a_bin, torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64), atol=1e-12)

    # Parte 2 (faded): grupo contínuo r = [2.0, 0.5, -0.5, 0.0]
    # mean = 0.5; diffs = [1.5, 0.0, -1.0, -0.5]; sum sq = 2.25 + 0 + 1.0 + 0.25 = 3.50
    # var = 3.50 / 4 = 0.875; std = sqrt(0.875) = 0.9354143467
    r_cont = torch.tensor([2.0, 0.5, -0.5, 0.0], dtype=torch.float64)
    a_cont = grpo_advantages_torch(r_cont, eps=0.0)
    std_exact = math.sqrt(0.875)
    expected_a = torch.tensor([1.5 / std_exact, 0.0, -1.0 / std_exact, -0.5 / std_exact], dtype=torch.float64)
    assert torch.allclose(a_cont, expected_a, atol=1e-12)
    assert math.isclose(float(a_cont.mean().item()), 0.0, abs_tol=1e-12)

    # Recorte para resposta 1 (A_1 = +1.603567) com rho = 1.30, eps = 0.20
    rho = torch.tensor([1.30], dtype=torch.float64)
    obj_1 = float(ppo_clipped_objective(rho, a_cont[0:1], eps=0.20).item())
    assert math.isclose(obj_1, 1.20 * expected_a[0].item(), abs_tol=1e-12)

    # Estimador KL k3 vs k1 para q = pi_ref / pi_theta = 0.80 e q = 1.25
    q1 = 0.80
    k1_q1 = -math.log(q1)          # +0.22314355
    k3_q1 = q1 - math.log(q1) - 1  # +0.02314355 >= 0
    q2 = 1.25
    k1_q2 = -math.log(q2)          # -0.22314355 (NEGATIVO!)
    k3_q2 = q2 - math.log(q2) - 1  # +0.02685645 >= 0
    assert k3_q1 > 0.0 and k3_q2 > 0.0 and k1_q2 < 0.0

    print(
        f"[OK] Ex 23.2 GRPO: std={std_exact:.4f}, A_cont={np.round(a_cont.numpy(), 4)}, "
        f"L_clip(rho=1.30)={obj_1:.4f} | "
        f"q=0.80: k1={k1_q1:.4f}, k3={k3_q1:.4f} | q=1.25: k1={k1_q2:.4f}, k3={k3_q2:.4f}"
    )


def test_codewalk_ppo_grpo_kl() -> None:
    """Valida exatamente o codewalk executável em PyTorch do Capítulo 23."""
    torch.manual_seed(42)

    # (1) GAE: igualdade exata entre recorrência regressiva e soma explícita
    rewards = torch.tensor([-0.05, -0.05, 1.90], dtype=torch.float64)
    values = torch.tensor([0.80, 1.00, 1.30, 0.00], dtype=torch.float64)
    gamma, lam = 1.0, 0.95
    deltas, adv_rec = compute_gae_torch(rewards, values, gamma, lam)
    adv_sum = torch.tensor([
        sum(((gamma * lam) ** l) * float(deltas[t + l].item()) for l in range(len(rewards) - t))
        for t in range(len(rewards))
    ], dtype=torch.float64)
    assert torch.allclose(adv_rec, adv_sum, atol=1e-12)

    # (2) PPO clipped loss: saturação exata do gradiente
    ratios = torch.tensor([1.30, 0.70, 0.70, 1.30], dtype=torch.float64, requires_grad=True)
    advs = torch.tensor([2.0, 2.0, -2.0, -2.0], dtype=torch.float64)
    obj = ppo_clipped_objective(ratios, advs, eps=0.20)
    obj.sum().backward()
    # Casos:
    # (0) rho=1.30, A=+2.0 -> recortado em 1.20*2.0 -> grad = 0
    # (1) rho=0.70, A=+2.0 -> NÃO recortado (0.70*2 < 0.80*2) -> grad = +2.0
    # (2) rho=0.70, A=-2.0 -> recortado em 0.80*(-2.0) -> grad = 0
    # (3) rho=1.30, A=-2.0 -> NÃO recortado (1.30*(-2) < 1.20*(-2)) -> grad = -2.0
    expected_grads = torch.tensor([0.0, 2.0, 0.0, -2.0], dtype=torch.float64)
    assert torch.allclose(ratios.grad, expected_grads, atol=1e-12)

    # (3) GRPO advantages: média zero e norma consistente
    r_group = torch.tensor([2.0, 0.5, -0.5, 0.0], dtype=torch.float64)
    a_group = grpo_advantages_torch(r_group)
    assert abs(float(a_group.mean().item())) < 1e-7
    assert math.isclose(float(a_group.std(unbiased=False).item()), 1.0, abs_tol=1e-6)

    # (4) Estimador KL k3 de Schulman vs. k1 (Monte Carlo com 200_000 amostras)
    logits_ref = torch.tensor([1.5, 0.8, 0.2, -0.4, -1.0, -1.5], dtype=torch.float64)
    logits_pol = logits_ref + torch.tensor([0.25, -0.15, 0.10, -0.20, 0.30, -0.10], dtype=torch.float64)
    p_ref = torch.softmax(logits_ref, dim=0)
    p_pol = torch.softmax(logits_pol, dim=0)
    kl_exact = float(torch.sum(p_pol * torch.log(p_pol / p_ref)).item())

    samples = torch.multinomial(p_pol, num_samples=200_000, replacement=True)
    log_q = torch.log(p_ref[samples]) - torch.log(p_pol[samples])  # log(pi_ref / pi_theta)
    q = torch.exp(log_q)
    k1 = -log_q               # log(pi_theta / pi_ref)
    k3 = q - log_q - 1.0      # Schulman k3

    assert float(k3.min().item()) >= -1e-15
    assert float(k1.min().item()) < 0.0  # k1 assume valores negativos!
    mean_k1, var_k1 = float(k1.mean().item()), float(k1.var(unbiased=False).item())
    mean_k3, var_k3 = float(k3.mean().item()), float(k3.var(unbiased=False).item())
    assert abs(mean_k1 - kl_exact) < 0.004
    assert abs(mean_k3 - kl_exact) < 0.001
    assert var_k3 < var_k1 / 10.0

    print(
        f"[OK] Codewalk 23: KL exato={kl_exact:.5f} | "
        f"k1: mean={mean_k1:.5f}, var={var_k1:.6f} (min={k1.min().item():.3f}) | "
        f"k3: mean={mean_k3:.5f}, var={var_k3:.6f} (min={k3.min().item():.6f}, {var_k1/var_k3:.1f}x menor variância!)"
    )


def test_k3_gradient_identity() -> None:
    """Comprova que E_pi[(1 - q) grad log pi] = grad D_KL(pi_ref || pi_theta) (forward KL),
    enquanto E_pi[stop_grad(log(pi/pi_ref)) grad log pi] = grad D_KL(pi_theta || pi_ref) (reverse KL)."""
    logits_ref = torch.tensor([1.5, 0.8, 0.2, -0.4, -1.0, -1.5], dtype=torch.float64)
    logits_base = logits_ref + torch.tensor([0.60, -0.45, 0.30, -0.50, 0.70, -0.25], dtype=torch.float64)
    p_ref = torch.softmax(logits_ref, dim=0)

    # Gradiente exato da forward KL: D_KL(p_ref || p_theta)
    theta_fwd = logits_base.clone().detach().requires_grad_(True)
    log_p_fwd = torch.log_softmax(theta_fwd, dim=0)
    kl_fwd = torch.sum(p_ref * (torch.log(p_ref) - log_p_fwd))
    kl_fwd.backward()
    grad_kl_fwd = theta_fwd.grad.clone()

    # Gradiente exato da reverse KL: D_KL(p_theta || p_ref)
    theta_rev = logits_base.clone().detach().requires_grad_(True)
    log_p_rev = torch.log_softmax(theta_rev, dim=0)
    p_rev = torch.exp(log_p_rev)
    kl_rev = torch.sum(p_rev * (log_p_rev - torch.log(p_ref)))
    kl_rev.backward()
    grad_kl_rev = theta_rev.grad.clone()

    # Esperança sob p_theta do gradiente direto de k3(y) tratando y ~ p_theta como fixo (stop-grad na amostragem)
    theta_k3 = logits_base.clone().detach().requires_grad_(True)
    log_p_k3 = torch.log_softmax(theta_k3, dim=0)
    p_fixed = torch.exp(log_p_k3).detach()
    log_q = torch.log(p_ref) - log_p_k3
    k3_vals = torch.exp(log_q) - log_q - 1.0
    expected_k3_stop_sample = torch.sum(p_fixed * k3_vals)
    expected_k3_stop_sample.backward()
    grad_k3_direct = theta_k3.grad.clone()

    # Gradiente exato da reverse KL via score function: E[stop_grad(log(p/p_ref)) grad log p]
    theta_sf = logits_base.clone().detach().requires_grad_(True)
    log_p_sf = torch.log_softmax(theta_sf, dim=0)
    weight_sf = (log_p_sf - torch.log(p_ref)).detach()
    expected_sf = torch.sum(p_fixed * weight_sf * log_p_sf)
    expected_sf.backward()
    grad_rev_sf = theta_sf.grad.clone()

    assert torch.allclose(grad_k3_direct, grad_kl_fwd, atol=1e-12)
    assert not torch.allclose(grad_k3_direct, grad_kl_rev, atol=1e-4)
    assert torch.allclose(grad_rev_sf, grad_kl_rev, atol=1e-12)
    print(
        "[OK] Gradiente de k3: E[(1-q) grad log pi] == grad D_KL(pi_ref || pi_theta) "
        "(forward KL, erro max=%.2e); score-function == grad D_KL(pi_theta || pi_ref) (erro max=%.2e)"
        % (
            float((grad_k3_direct - grad_kl_fwd).abs().max().item()),
            float((grad_rev_sf - grad_kl_rev).abs().max().item()),
        )
    )


# ---------------------------------------------------------------------------
# Exercícios 23.1 a 23.5
# ---------------------------------------------------------------------------

def test_ex_23_1() -> None:
    """Ex 23.1 (warmup): 4 casos do objetivo PPO recortado com eps=0.20."""
    ratios = torch.tensor([1.30, 0.70, 0.70, 1.30], dtype=torch.float64, requires_grad=True)
    advs = torch.tensor([2.0, 2.0, -2.0, -2.0], dtype=torch.float64)
    obj = ppo_clipped_objective(ratios, advs, eps=0.20)
    expected_obj = torch.tensor([2.40, 1.40, -1.60, -2.60], dtype=torch.float64)
    assert torch.allclose(obj, expected_obj, atol=1e-12)
    obj.sum().backward()
    assert torch.allclose(ratios.grad, torch.tensor([0.0, 2.0, 0.0, -2.0], dtype=torch.float64), atol=1e-12)
    print(f"[OK] Ex 23.1 PPO clip: obj={obj.detach().tolist()}, grads={ratios.grad.tolist()}")


def test_ex_23_2() -> None:
    """Ex 23.2 (fading): GAE com gamma=0.99, lambda=0.95 em T=4 tokens."""
    rewards = torch.tensor([-0.02, -0.02, -0.02, 2.00], dtype=torch.float64)
    values = torch.tensor([0.50, 0.80, 1.10, 1.50, 0.00], dtype=torch.float64)
    gamma, lam = 0.99, 0.95

    deltas, adv_gae = compute_gae_torch(rewards, values, gamma, lam)
    _, adv_td0 = compute_gae_torch(rewards, values, gamma, 0.0)
    _, adv_mc = compute_gae_torch(rewards, values, gamma, 1.0)

    # delta_1 = -0.02 + 0.99*0.80 - 0.50 = 0.272
    # delta_2 = -0.02 + 0.99*1.10 - 0.80 = 0.269
    # delta_3 = -0.02 + 0.99*1.50 - 1.10 = 0.365
    # delta_4 =  2.00 + 0.99*0.00 - 1.50 = 0.500
    assert torch.allclose(deltas, torch.tensor([0.272, 0.269, 0.365, 0.500], dtype=torch.float64), atol=1e-12)

    # gl = 0.99 * 0.95 = 0.9405
    # A_4 = 0.5000
    # A_3 = 0.365 + 0.9405 * 0.5000 = 0.83525
    # A_2 = 0.269 + 0.9405 * 0.83525 = 1.054552625
    # A_1 = 0.272 + 0.9405 * 1.054552625 = 1.2638067438125
    assert math.isclose(float(adv_gae[3].item()), 0.5000, abs_tol=1e-10)
    assert math.isclose(float(adv_gae[2].item()), 0.83525, abs_tol=1e-10)
    assert math.isclose(float(adv_gae[1].item()), 1.054552625, abs_tol=1e-10)
    assert math.isclose(float(adv_gae[0].item()), 1.2638067438125, abs_tol=1e-10)

    # Monte Carlo (lambda=1): G_1 - V_1
    # G_4 = 2.00 -> A_4 = 0.50
    # G_3 = -0.02 + 0.99*2.00 = 1.96 -> A_3 = 0.86
    # G_2 = -0.02 + 0.99*1.96 = 1.9204 -> A_2 = 1.1204
    # G_1 = -0.02 + 0.99*1.9204 = 1.881196 -> A_1 = 1.381196
    assert torch.allclose(adv_mc, torch.tensor([1.381196, 1.1204, 0.86, 0.50], dtype=torch.float64), atol=1e-10)
    print(
        f"[OK] Ex 23.2 GAE (T=4): deltas={np.round(deltas.numpy(), 4)}, "
        f"GAE={np.round(adv_gae.numpy(), 4)}, MC={np.round(adv_mc.numpy(), 4)}"
    )


def test_ex_23_3() -> None:
    """Ex 23.3 (engineering): VRAM estática + KV cache de grupo G=8 no GRPO vs. PPO."""
    # modelo-7B nominal N = 7.0B, KV cache = 128 KiB/token (Cap. 18/20)
    # Prompt T_p = 1024 tokens, resposta T_r = 512 tokens, lote de B_p = 16 prompts
    # No GRPO com G = 8 respostas por prompt:
    # Sem compartilhamento de prefixo: 16 * 8 * (1024 + 512) * 128 KiB = 128 * 1536 * 128 KiB = 24.00 GiB
    # Com prefix caching / CoW (Cap. 20):
    #   prefixos: 16 * 1024 * 128 KiB = 2.00 GiB
    #   respostas: 16 * 8 * 512 * 128 KiB = 8.00 GiB -> total = 10.00 GiB (economia de 14.00 GiB = 58.33%!)
    kv_per_tok_bytes = 128 * 1024  # 128 KiB
    b_p, g, t_p, t_r = 16, 8, 1024, 512
    kv_naive_gib = (b_p * g * (t_p + t_r) * kv_per_tok_bytes) / GIB
    kv_cow_gib = ((b_p * t_p + b_p * g * t_r) * kv_per_tok_bytes) / GIB
    savings_gib = kv_naive_gib - kv_cow_gib
    savings_pct = 100.0 * savings_gib / kv_naive_gib

    assert math.isclose(kv_naive_gib, 24.0, abs_tol=1e-12)
    assert math.isclose(kv_cow_gib, 10.0, abs_tol=1e-12)
    assert math.isclose(savings_pct, 100.0 * 14.0 / 24.0, abs_tol=1e-12)  # 58.3333%

    # Comparação estática PPO (234.69 GiB) vs GRPO com verificador (117.35 GiB) + 10 GiB KV = 127.35 GiB
    ppo_static_gib = (36 * 7.0e9) / GIB
    grpo_vr_static_gib = (18 * 7.0e9) / GIB
    assert math.isclose(ppo_static_gib, 234.6932888031006, abs_tol=1e-6)
    assert math.isclose(grpo_vr_static_gib, 117.3466444015503, abs_tol=1e-6)
    print(
        f"[OK] Ex 23.3: KV ingênuo={kv_naive_gib:.2f} GiB vs CoW={kv_cow_gib:.2f} GiB "
        f"(economia {savings_pct:.2f}%); GRPO-VR+KV={grpo_vr_static_gib + kv_cow_gib:.2f} GiB vs PPO={ppo_static_gib:.2f} GiB"
    )


def test_ex_23_4() -> None:
    """Ex 23.4 (proof): soma telescópica GAE (lambda=1) e Taylor de Var(k3) vs Var(k1)."""
    # (1) Telescópica em trajetória aleatória longa (T=50)
    rng = np.random.default_rng(123)
    t_len = 50
    gamma = 0.97
    r = rng.normal(0.0, 1.0, size=t_len)
    v = np.append(rng.normal(0.0, 1.0, size=t_len), 0.0)
    deltas = r + gamma * v[1:] - v[:-1]
    for t in range(t_len):
        lhs = sum((gamma ** l) * deltas[t + l] for l in range(t_len - t))
        g_t = sum((gamma ** l) * r[t + l] for l in range(t_len - t))
        rhs = g_t - v[t]
        assert math.isclose(lhs, rhs, abs_tol=1e-12)

    # (2) Ordem de variância perto de q = 1 (delta pequeno ~ sigma = 0.05)
    # Perturbação pequena entre p_pol e p_ref
    p_ref = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    p_pol = np.array([0.26, 0.24, 0.255, 0.245], dtype=np.float64)
    q = p_ref / p_pol  # 1 + delta com |delta| <= 0.042
    k1 = -np.log(q)
    k3 = q - np.log(q) - 1.0
    kl_ex = float(np.sum(p_pol * k1))
    assert math.isclose(float(np.sum(p_pol * k3)), kl_ex, abs_tol=1e-15)
    var_k1 = float(np.sum(p_pol * (k1 - kl_ex) ** 2))
    var_k3 = float(np.sum(p_pol * (k3 - kl_ex) ** 2))
    ratio_var = var_k1 / var_k3
    assert ratio_var > 500.0
    print(
        f"[OK] Ex 23.4: telescópica exata (T=50) | "
        f"perto de q=1: KL={kl_ex:.6f}, Var(k1)={var_k1:.2e}, Var(k3)={var_k3:.2e} (razão={ratio_var:.1f}x!)"
    )


def test_ex_23_5() -> None:
    """Ex 23.5 (interleaved): PPO com base compartilhada + adaptadores LoRA (Cap. 21) vs. PPO pleno."""
    # Nos 32 blocos lineares do modelo-7B (N_lin = 6_979_321_856, base BF16 = 13.00 GiB):
    # PPO pleno (4 modelos completos): 36 * N_lin / 2^30 = 234.00 GiB exatos!
    # PPO compartilhando UMA base congelada W_0 em BF16 (13.00 GiB) para Ator (LoRA), Crítico (LoRA),
    # Referência (adaptadores desligados -> 0 bytes extras!) e RM (LoRA congelado em BF16 -> 80 MiB):
    # - Base congelada BF16: 13.00 GiB
    # - Adaptador LoRA Ator (r=16 all_linear, 41_943_040 params, 16 B/param): 0.625 GiB
    # - Adaptador LoRA Crítico (41_943_040 + 4096 cabeça, 16 B/param): 0.625061 GiB
    # - Adaptador LoRA RM congelado em BF16 (41_943_040 + 4096, 2 B/param): 0.078133 GiB (~80.0 MiB)
    # Total estático PPO-LoRA = 14.328 GiB -> redução de 16.33x (93.88% de economia)!
    n_lin = 6_979_321_856
    n_lora = 41_943_040
    n_head = 4096

    ppo_full_gib = (36 * n_lin) / GIB  # exatamente 234.00 GiB!
    base_gib = (2 * n_lin) / GIB       # 13.00 GiB
    actor_lora_gib = (16 * n_lora) / GIB
    critic_lora_gib = (16 * (n_lora + n_head)) / GIB
    rm_lora_gib = (2 * (n_lora + n_head)) / GIB
    ppo_lora_total_gib = base_gib + actor_lora_gib + critic_lora_gib + rm_lora_gib

    factor = ppo_full_gib / ppo_lora_total_gib
    savings_pct = 100.0 * (ppo_full_gib - ppo_lora_total_gib) / ppo_full_gib

    assert math.isclose(ppo_full_gib, 234.0, abs_tol=1e-9)
    assert math.isclose(base_gib, 13.0, abs_tol=1e-9)
    assert math.isclose(actor_lora_gib, 0.625, abs_tol=1e-9)
    assert math.isclose(ppo_lora_total_gib, 14.328193664550781, abs_tol=1e-6)
    assert math.isclose(factor, 16.331437574108627, abs_tol=1e-4)
    assert math.isclose(savings_pct, 93.8768399724142, abs_tol=1e-4)
    print(
        f"[OK] Ex 23.5 PPO-LoRA: PPO pleno={ppo_full_gib:.2f} GiB vs PPO-LoRA={ppo_lora_total_gib:.3f} GiB "
        f"(redução {factor:.2f}x, economia {savings_pct:.2f}%)"
    )


def main() -> None:
    test_worked_example_gae()
    test_table_ppo_vs_grpo_memory()
    test_worked_example_grpo_and_k3()
    test_codewalk_ppo_grpo_kl()
    test_k3_gradient_identity()
    test_ex_23_1()
    test_ex_23_2()
    test_ex_23_3()
    test_ex_23_4()
    test_ex_23_5()
    print("\nTodos os testes do Capítulo 23 passaram com sucesso!")


if __name__ == "__main__":
    main()
