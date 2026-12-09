from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_lr(
    step: int, total_steps: int, warmup_steps: int, lr_max: float, lr_min: float
) -> float:
    if step <= warmup_steps:
        return lr_max * (step / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def wsd_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    stable_end: int,
    lr_max: float,
    lr_min: float,
) -> float:
    if step <= warmup_steps:
        return lr_max * (step / warmup_steps)
    if step <= stable_end:
        return lr_max
    frac_rem = (total_steps - step) / (total_steps - stable_end)
    return lr_min + (lr_max - lr_min) * frac_rem


def verify_section_1_residual_init() -> None:
    """Valida Eq. (8.1): crescimento de variância sem escala vs. estabilização com 1/sqrt(2L)."""
    # Variância analítica: sem escala = 1 + 2L; com escala 1/sqrt(2L) = 1 + 2L*(1/(2L)) = 2
    for L, expected_rms in [(4, 3.0), (32, math.sqrt(65.0)), (80, math.sqrt(161.0))]:
        assert abs(math.sqrt(1 + 2 * L) - expected_rms) < 1e-12
        var_scaled = 1.0 + 2 * L * (1.0 / (2 * L))
        assert abs(var_scaled - 2.0) < 1e-12
        assert abs(math.sqrt(var_scaled) - math.sqrt(2.0)) < 1e-12

    # Simulação Monte Carlo confirmando estabilidade da variância com escala 1/sqrt(2L)
    rng = np.random.default_rng(2026)
    L, d, trials = 32, 256, 2000
    x_unscaled = rng.standard_normal((trials, d))
    x_scaled = x_unscaled.copy()
    scale = 1.0 / math.sqrt(2 * L)
    for _ in range(2 * L):
        inc = rng.standard_normal((trials, d))
        x_unscaled = x_unscaled + inc
        x_scaled = x_scaled + scale * inc

    rms_unscaled = float(np.mean(np.sqrt(np.mean(x_unscaled ** 2, axis=1))))
    rms_scaled = float(np.mean(np.sqrt(np.mean(x_scaled ** 2, axis=1))))
    assert abs(rms_unscaled - math.sqrt(65.0)) < 0.1
    assert abs(rms_scaled - math.sqrt(2.0)) < 0.05

    # Escala inicial de logits no Lumen-Nano com weight tying (sigma_e = 0.02, d = 128)
    var_logit = 128 * (0.02 ** 2)
    assert abs(var_logit - 0.0512) < 1e-12
    assert abs(math.sqrt(var_logit) - 0.22627417) < 1e-6

    # Entropia inicial ln|V| para Lumen-Nano (512) e Lumen-7B (32768)
    assert abs(math.log(512) - 6.2383246) < 1e-5
    assert abs(math.log(32768) - 10.3972077) < 1e-5


def verify_section_2_adamw_vs_adam_l2() -> None:
    """Valida Eq. (8.2), correção de viés em t=1 e Proposição 8.1 (não equivalência Adam+L2 vs AdamW)."""
    beta1, beta2 = 0.9, 0.95
    g1 = np.array([0.4, -2.5], dtype=np.float64)
    m1 = (1.0 - beta1) * g1
    v1 = (1.0 - beta2) * (g1 ** 2)
    m1_hat = m1 / (1.0 - beta1)
    v1_hat = v1 / (1.0 - beta2)
    assert np.allclose(m1_hat, g1, atol=1e-12)
    assert np.allclose(v1_hat, g1 ** 2, atol=1e-12)

    # Verifica que SGD + L2 == SGD + decoupled weight decay, mas Adam + L2 != AdamW
    lr, wd, eps = 1e-2, 0.1, 1e-8
    theta0 = torch.tensor([2.0, 2.0], dtype=torch.float64)
    g_seq = [
        torch.tensor([0.05, 5.0], dtype=torch.float64),
        torch.tensor([0.04, 4.5], dtype=torch.float64),
        torch.tensor([0.06, 5.2], dtype=torch.float64),
    ]

    # SGD: equivalência exata
    t_sgd_l2 = theta0.clone()
    t_sgd_wd = theta0.clone()
    for g in g_seq:
        t_sgd_l2 = t_sgd_l2 - lr * (g + wd * t_sgd_l2)
        t_sgd_wd = (1.0 - lr * wd) * t_sgd_wd - lr * g
    assert torch.allclose(t_sgd_l2, t_sgd_wd, atol=1e-12)

    # Adam+L2 vs AdamW: divergência marcante quando curvaturas diferem
    t_adam_l2 = theta0.clone()
    m_l2, v_l2 = torch.zeros_like(theta0), torch.zeros_like(theta0)
    t_adamw = theta0.clone()
    m_w, v_w = torch.zeros_like(theta0), torch.zeros_like(theta0)

    for step, g in enumerate(g_seq, start=1):
        # Adam + L2 acoplado
        g_reg = g + wd * t_adam_l2
        m_l2 = beta1 * m_l2 + (1.0 - beta1) * g_reg
        v_l2 = beta2 * v_l2 + (1.0 - beta2) * (g_reg ** 2)
        mh_l2 = m_l2 / (1.0 - beta1 ** step)
        vh_l2 = v_l2 / (1.0 - beta2 ** step)
        t_adam_l2 = t_adam_l2 - lr * mh_l2 / (torch.sqrt(vh_l2) + eps)

        # AdamW desacoplado
        m_w = beta1 * m_w + (1.0 - beta1) * g
        v_w = beta2 * v_w + (1.0 - beta2) * (g ** 2)
        mh_w = m_w / (1.0 - beta1 ** step)
        vh_w = v_w / (1.0 - beta2 ** step)
        t_adamw = (1.0 - lr * wd) * t_adamw - lr * mh_w / (torch.sqrt(vh_w) + eps)

    # No AdamW, o decaimento encolheu ambas igualmente; no Adam+L2, a coord. de gradiente alto sofreu quase zero decaimento extra
    assert not torch.allclose(t_adam_l2, t_adamw, atol=1e-4)
    # Na coord. 1 (gradiente ~5.0), Adam+L2 fica muito mais próximo de Adam sem decay do que AdamW
    assert abs((t_adam_l2[1] - t_adamw[1]).item()) > 5e-3


def verify_checkpoint_adamw_ratio() -> float:
    """Valida cap08-chk-adamw-ratio e suas armadilhas."""
    eta, lam, theta = 0.01, 0.1, 2.0
    s_a, s_b = 0.5, 5.0

    # AdamW: decaimento idêntico em A e B
    decay_adamw = eta * lam * theta
    assert abs(decay_adamw - 0.002) < 1e-12
    ratio_adamw = decay_adamw / decay_adamw
    assert abs(ratio_adamw - 1.0) < 1e-12

    # Adam + L2 acoplado (com pré-condicionadores s_A = 0.5 e s_B = 5.0, eps = 0)
    decay_l2_a = eta * lam * theta / s_a
    decay_l2_b = eta * lam * theta / s_b
    assert abs(decay_l2_a - 0.004) < 1e-12
    assert abs(decay_l2_b - 0.0004) < 1e-12
    ratio_l2 = decay_l2_a / decay_l2_b
    assert abs(ratio_l2 - 10.0) < 1e-12

    # Traps
    assert abs(1.0 - ratio_adamw) < 1e-12
    assert abs(0.1 - (decay_l2_b / decay_l2_a)) < 1e-12
    assert abs(100.0 - ((s_b / s_a) ** 2)) < 1e-12
    assert abs(math.sqrt(10.0) - 3.16227766) < 1e-5
    return ratio_l2


def verify_section_3_schedules_chart_and_stability() -> None:
    """Valida Eq. (8.4), gráfico cap08-chart-agendas, Eq. (8.5), z-loss e QK-Norm."""
    T_tot, T_w, T_s = 10_000, 1_000, 8_000
    lr_max, lr_min = 1.0, 0.1
    steps = [0, 500, 1000, 2000, 3500, 5500, 7000, 8000, 9000, 10000]
    cos_vals = [round(cosine_lr(t, T_tot, T_w, lr_max, lr_min), 4) for t in steps]
    wsd_vals = [round(wsd_lr(t, T_tot, T_w, T_s, lr_max, lr_min), 4) for t in steps]

    expected_cos = [0.0, 0.5, 1.0, 0.9729, 0.8393, 0.55, 0.325, 0.2053, 0.1271, 0.1]
    expected_wsd = [0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.55, 0.1]
    assert cos_vals == expected_cos, f"cos_vals={cos_vals}"
    assert wsd_vals == expected_wsd, f"wsd_vals={wsd_vals}"

    # Teste de sanidade: ponto médio do cosseno (t = 5500) = 0.55 vs WSD = 1.0
    assert abs(cosine_lr(5500, T_tot, T_w, lr_max, lr_min) - 0.55) < 1e-12
    assert abs(wsd_lr(5500, T_tot, T_w, T_s, lr_max, lr_min) - 1.0) < 1e-12

    # Invariância da softmax sob deslocamento e redução de z-loss
    z = np.array([10.0, 12.0, 8.0], dtype=np.float64)
    logZ = float(np.log(np.sum(np.exp(z))))
    z_shifted = z - logZ
    logZ_shifted = float(np.log(np.sum(np.exp(z_shifted))))
    assert abs(logZ_shifted) < 1e-12
    p1 = np.exp(z - logZ)
    p2 = np.exp(z_shifted - logZ_shifted)
    assert np.allclose(p1, p2, atol=1e-12)

    # Cota QK-Norm via Cauchy-Schwarz
    rng = np.random.default_rng(7)
    d_k = 64
    for _ in range(100):
        q = rng.standard_normal(d_k) * 50.0
        k = rng.standard_normal(d_k) * 50.0
        qn = q / math.sqrt(float(np.mean(q ** 2)))
        kn = k / math.sqrt(float(np.mean(k ** 2)))
        score = abs(float(np.dot(qn, kn)) / math.sqrt(d_k))
        assert score <= math.sqrt(d_k) + 1e-9


def verify_section_4_mup() -> None:
    """Valida Eq. (8.6) e transferência zero-shot do Lumen-Nano (d=128) ao Lumen-7B (d=4096)."""
    d_base, d_7b = 128, 4096
    m = d_7b / d_base
    assert m == 32.0
    lr_base = 9.6e-3
    lr_hidden_7b = lr_base / m
    assert abs(lr_hidden_7b - 3.0e-4) < 1e-12

    # Verificação numérica da soma coerente Delta h = x @ Delta W = Theta(eta * d) em SP vs Theta(1) em muP
    gen = torch.Generator().manual_seed(123)
    deltas_sp = []
    deltas_mup = []
    eta0 = 1e-2
    for d in [128, 512, 2048]:
        sp_runs, mup_runs = [], []
        for _ in range(16):
            x = torch.randn(d, generator=gen, dtype=torch.float64)
            g_h = torch.randn(d, generator=gen, dtype=torch.float64)
            step_dir = torch.sign(torch.outer(x, g_h))
            dh_sp = x @ (-eta0 * step_dir)
            dh_mup = x @ (-(eta0 * (128.0 / d)) * step_dir)
            sp_runs.append(float(torch.sqrt(dh_sp.pow(2).mean()).item()))
            mup_runs.append(float(torch.sqrt(dh_mup.pow(2).mean()).item()))
        deltas_sp.append(sum(sp_runs) / len(sp_runs))
        deltas_mup.append(sum(mup_runs) / len(mup_runs))

    # Em SP, RMS(dh) cresce proporcionalmente a d (4x por passo de largura)
    assert abs((deltas_sp[1] / deltas_sp[0]) - 4.0) < 0.35
    assert abs((deltas_sp[2] / deltas_sp[1]) - 4.0) < 0.35
    # Em muP, RMS(dh) permanece aproximadamente constante Theta(1)
    assert abs((deltas_mup[1] / deltas_mup[0]) - 1.0) < 0.15
    assert abs((deltas_mup[2] / deltas_mup[1]) - 1.0) < 0.15


def verify_checkpoint_mup_transfer() -> float:
    """Valida cap08-chk-mup-transfer e suas armadilhas."""
    d_base, d_target = 128, 2048
    m = d_target / d_base
    assert m == 16.0
    lr_base = 6.4e-3
    lr_hidden = lr_base / m
    assert abs(lr_hidden - 0.0004) < 1e-12

    # Traps
    assert abs(lr_base - 0.0064) < 1e-12
    assert abs(lr_base / math.sqrt(m) - 0.0016) < 1e-12
    assert abs(lr_base * m - 0.1024) < 1e-12
    assert abs(lr_base / (m ** 2) - 0.000025) < 1e-12
    return lr_hidden


def verify_worked_example() -> None:
    """Valida Exemplo 8.1 (escalonamento residual, agenda cosseno, recorte, Adam vs AdamW, z-loss)."""
    # Passo 1: escalonamento 1/sqrt(2L) no Lumen-Nano (L = 4)
    assert abs(1.0 / math.sqrt(2 * 4) - 0.35355339) < 1e-6

    # Passo 2: agenda cosseno em t = 600 (Tw = 100, Ttot = 1100, lrmax = 1e-3, lrmin = 1e-4)
    eta = cosine_lr(600, 1100, 100, 1e-3, 1e-4)
    assert abs(eta - 5.5e-4) < 1e-12

    # Recorte de norma global c = 1.0 para g = [3.0, 4.0]
    g = np.array([3.0, 4.0], dtype=np.float64)
    g_norm = float(np.linalg.norm(g))
    assert abs(g_norm - 5.0) < 1e-12
    g_clip = g * min(1.0, 1.0 / g_norm)
    assert np.allclose(g_clip, np.array([0.6, 0.8]), atol=1e-12)
    assert abs(float(np.linalg.norm(g_clip)) - 1.0) < 1e-12

    # Passo 3: AdamW vs Adam+L2 sob s1 = 0.6, s2 = 8.0 (theta = 2.0, lam = 0.1)
    theta, lam = 2.0, 0.1
    m1, s1 = 0.6, 0.6
    m2, s2 = 0.8, 8.0
    dec_adamw = eta * lam * theta
    assert abs(dec_adamw - 1.1e-4) < 1e-12

    theta1_adamw = (1.0 - eta * lam) * theta - eta * (m1 / s1)
    theta2_adamw = (1.0 - eta * lam) * theta - eta * (m2 / s2)
    assert abs(theta1_adamw - 1.99934) < 1e-12
    assert abs(theta2_adamw - 1.999835) < 1e-12

    dec_l2_1 = eta * (lam * theta / s1)
    dec_l2_2 = eta * (lam * theta / s2)
    assert abs(dec_l2_1 - 1.8333333333e-4) < 1e-12
    assert abs(dec_l2_2 - 1.375e-5) < 1e-12
    assert abs(dec_l2_1 / dec_adamw - (1.0 / 0.6)) < 1e-12
    assert abs(dec_adamw / dec_l2_2 - 8.0) < 1e-12
    assert abs(dec_l2_1 / dec_l2_2 - (8.0 / 0.6)) < 1e-12

    # Passo 4 (faded): z-loss em z = [10, 10] vs [0, 0] com lam_z = 1e-4
    lam_z = 1e-4
    logz_shift = 10.0 + math.log(2.0)
    lz_shift = lam_z * (logz_shift ** 2)
    logz_zero = math.log(2.0)
    lz_zero = lam_z * (logz_zero ** 2)
    assert abs(logz_shift - 10.69314718) < 1e-6
    assert abs(lz_shift - 0.01143434) < 1e-6
    assert abs(logz_zero - 0.69314718) < 1e-6
    assert abs(lz_zero - 4.80453e-5) < 1e-8
    assert abs(lz_shift / lz_zero - 237.9908) < 1e-2


def verify_codewalk_lumen_training() -> None:
    """Executa exatamente o codewalk cap08-code-treino-lumen-nano e valida queda monotônica e recorte."""
    torch.manual_seed(42)

    class RMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps, self.gamma = eps, nn.Parameter(torch.ones(d))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.gamma

    class LumenBlock(nn.Module):
        def __init__(self, d: int, h: int, n_kv: int, d_ff: int) -> None:
            super().__init__()
            self.h, self.n_kv, self.dk = h, n_kv, d // h
            self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
            self.wq, self.wo = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, n_kv * self.dk, bias=False)
            self.wv = nn.Linear(d, n_kv * self.dk, bias=False)
            self.wg, self.wu = nn.Linear(d, d_ff, bias=False), nn.Linear(d, d_ff, bias=False)
            self.wd = nn.Linear(d_ff, d, bias=False)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, d = x.shape
            u = self.n1(x)
            q = self.wq(u).view(B, T, self.h, self.dk).transpose(1, 2)
            k = self.wk(u).view(B, T, self.n_kv, self.dk).transpose(1, 2).repeat_interleave(self.h // self.n_kv, 1)
            v = self.wv(u).view(B, T, self.n_kv, self.dk).transpose(1, 2).repeat_interleave(self.h // self.n_kv, 1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d)
            x = x + self.wo(a)
            u2 = self.n2(x)
            return x + self.wd(F.silu(self.wg(u2)) * self.wu(u2))

    class LumenNano(nn.Module):
        def __init__(self, V: int = 512, L: int = 4, d: int = 128, h: int = 4, n_kv: int = 2, d_ff: int = 384) -> None:
            super().__init__()
            self.w_e = nn.Embedding(V, d)
            self.blocks = nn.ModuleList([LumenBlock(d, h, n_kv, d_ff) for _ in range(L)])
            self.norm_f = RMSNorm(d)
            res_std = 0.02 / math.sqrt(2 * L)
            for name, p in self.named_parameters():
                if p.ndim >= 2:
                    std = res_std if name.endswith((".wo.weight", ".wd.weight")) else 0.02
                    nn.init.normal_(p, 0.0, std)
        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            x = self.w_e(ids)
            for blk in self.blocks:
                x = blk(x)
            return F.linear(self.norm_f(x), self.w_e.weight)

    model = LumenNano()
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and not n.startswith("w_e")]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2 or n.startswith("w_e")]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=3e-3, betas=(0.9, 0.95), eps=1e-8,
    )

    def lr_at(t: int, T_w: int = 4, T_tot: int = 16, lr_max: float = 3e-3) -> float:
        if t <= T_w:
            return lr_max * t / T_w
        return 0.1 * lr_max + 0.45 * lr_max * (1.0 + math.cos(math.pi * (t - T_w) / (T_tot - T_w)))

    ids = (torch.arange(17)[None, :] + torch.arange(4)[:, None] * 7) % 512
    losses: list[float] = []
    post_clip_norms: list[float] = []
    for step in range(1, 17):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        logits = model(ids[:, :-1])
        ce = F.cross_entropy(logits.reshape(-1, 512), ids[:, 1:].reshape(-1))
        z_loss = 1e-4 * torch.logsumexp(logits, dim=-1).pow(2).mean()
        loss = ce + z_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        raw_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
        post_norm = math.sqrt(sum(p.grad.pow(2).sum().item() for p in model.parameters() if p.grad is not None))
        opt.step()
        losses.append(loss.item())
        post_clip_norms.append(post_norm)

    # Audita grupos de parâmetros no Lumen-Nano:
    n_decay = sum(p.numel() for p in decay)
    n_no_decay = sum(p.numel() for p in no_decay)
    assert n_decay == 786_432  # 4 * (49152 + 147456)
    assert n_no_decay == 66_688  # 65536 (w_e) + 4*256 + 128 (RMSNorms)
    assert n_decay + n_no_decay == 853_120

    # Verifica perda inicial próxima de ln(512), queda monotônica e recorte <= 1.0
    assert abs(losses[0] - math.log(512)) < 0.2
    for i in range(1, len(losses)):
        assert losses[i] < losses[i - 1], f"Perda não caiu no passo {i+1}: {losses[i-1]} -> {losses[i]}"
    assert losses[-1] < 2.0, f"Perda final alta demais: {losses[-1]}"
    assert all(n <= 1.0 + 1e-5 for n in post_clip_norms), f"Norma pós-recorte excedeu 1.0: {max(post_clip_norms)}"
    print(f"[codewalk] step1={losses[0]:.4f} step16={losses[-1]:.4f} max_post_norm={max(post_clip_norms):.4f} n_decay={n_decay} n_no_decay={n_no_decay}")


def verify_ex_01() -> float:
    """Ex. 1 (warmup): Escalonamento residual 1/sqrt(2L) no Lumen-7B (L=32) e Lumen-70B (L=80)."""
    sigma_base = 0.02
    res_7b = sigma_base / math.sqrt(2 * 32)
    res_70b = sigma_base / math.sqrt(2 * 80)
    assert abs(res_7b - 0.0025) < 1e-12
    assert abs(res_70b - 0.0015811388) < 1e-7

    # Traps
    assert abs(sigma_base / math.sqrt(32) - 0.00353553) < 1e-6
    assert abs(sigma_base / (2 * 32) - 0.0003125) < 1e-12
    assert abs(sigma_base / 32 - 0.000625) < 1e-12
    return res_7b


def verify_ex_02() -> float:
    """Ex. 2 (fading/variation_chain): Cosseno vs WSD e recorte global."""
    T_tot, T_w, T_s = 20_000, 2_000, 16_000
    lr_max, lr_min = 6e-4, 6e-5

    # (a) Cosseno
    lr_1000 = cosine_lr(1000, T_tot, T_w, lr_max, lr_min)
    lr_8000 = cosine_lr(8000, T_tot, T_w, lr_max, lr_min)
    assert abs(lr_1000 - 3e-4) < 1e-12
    assert abs(lr_8000 - 4.65e-4) < 1e-12

    # (b) WSD
    wsd_8000 = wsd_lr(8000, T_tot, T_w, T_s, lr_max, lr_min)
    wsd_18000 = wsd_lr(18000, T_tot, T_w, T_s, lr_max, lr_min)
    assert abs(wsd_8000 - 6e-4) < 1e-12
    assert abs(wsd_18000 - 3.3e-4) < 1e-12

    # (c) Recorte global
    g_attn, g_ffn, c = 1.5, 2.0, 1.0
    g_tot = math.hypot(g_attn, g_ffn)
    assert abs(g_tot - 2.5) < 1e-12
    scale = c / g_tot
    assert abs(scale - 0.4) < 1e-12
    g_attn_clipped = scale * g_attn
    g_ffn_clipped = scale * g_ffn
    assert abs(g_attn_clipped - 0.6) < 1e-12
    assert abs(g_ffn_clipped - 0.8) < 1e-12
    assert abs(math.hypot(g_attn_clipped, g_ffn_clipped) - 1.0) < 1e-12

    # Traps
    assert abs(1.5 / (1.5 + 2.0) - 0.4285714) < 1e-5
    return g_attn_clipped


def verify_ex_03() -> None:
    """Ex. 3 (diagnosis/claim_eval): Invariância da softmax sob deslocamento e z-loss nulo no ótimo."""
    z = np.array([3.0, 1.0], dtype=np.float64)
    logZ = float(np.log(np.sum(np.exp(z))))
    assert abs(logZ - (3.0 + math.log(1.0 + math.exp(-2.0)))) < 1e-12
    assert abs(logZ - 3.12692801) < 1e-6

    z_star = z - logZ
    logZ_star = float(np.log(np.sum(np.exp(z_star))))
    assert abs(logZ_star) < 1e-12

    p_orig = np.exp(z - logZ)
    p_star = np.exp(z_star - logZ_star)
    assert np.allclose(p_orig, p_star, atol=1e-12)

    # Gradiente do z-loss em relação a z_v: 2 * lam_z * (log Z) * p_v
    z_t = torch.tensor([3.0, 1.0], dtype=torch.float64, requires_grad=True)
    lam_z = 1e-4
    lz = lam_z * torch.logsumexp(z_t, dim=0).pow(2)
    lz.backward()
    assert z_t.grad is not None
    expected_grad = 2.0 * lam_z * logZ * torch.softmax(z_t.detach(), dim=0)
    assert torch.allclose(z_t.grad, expected_grad, atol=1e-12)


def verify_ex_04() -> None:
    """Ex. 4 (proof/construct): Escala muP eta_hidden = Theta(1/d) e cota QK-Norm em d_k = 128."""
    d_k = 128
    bound = math.sqrt(d_k)
    assert abs(bound - 8.0 * math.sqrt(2.0)) < 1e-12
    assert abs(bound - 11.3137085) < 1e-6

    # Caso extremo de igualdade em Cauchy-Schwarz: q proporcional a k
    q = np.ones(d_k, dtype=np.float64) * 3.7
    qn = q / math.sqrt(float(np.mean(q ** 2)))
    assert abs(float(np.dot(qn, qn)) / math.sqrt(d_k) - bound) < 1e-12

    # Com escala muP 1/d_k, a cota torna-se 1.0 independente de d_k
    assert abs(float(np.dot(qn, qn)) / d_k - 1.0) < 1e-12


def verify_ex_05() -> float:
    """Ex. 5 (interleaved cap01+cap03+cap07+cap08): Auditoria de otimização do Lumen-7B."""
    L, d, h, n_kv, d_ff, V = 32, 4096, 32, 8, 11008, 32768
    d_k = d // h

    # (a) Perda inicial uniforme ln|V|
    ln_v = math.log(V)
    assert abs(ln_v - 15.0 * math.log(2.0)) < 1e-12
    assert abs(ln_v - 10.3972077) < 1e-5

    # (b) Grupos AdamW no Lumen-7B untied
    emb = V * d
    gqa = 2 * d * d + 2 * d * (n_kv * d_k)
    ffn = 3 * d * d_ff
    norm_blocks = L * (2 * d)
    norm_final = d
    norm_total = norm_blocks + norm_final
    assert emb == 134_217_728
    assert norm_blocks == 262_144
    assert norm_total == 266_240

    n_decay = L * (gqa + ffn)
    n_no_decay = 2 * emb + norm_total
    n_total = n_decay + n_no_decay
    assert n_decay == 5_670_699_008
    assert n_no_decay == 268_701_696
    assert n_total == 5_939_400_704

    frac_no_decay = n_no_decay / n_total * 100.0
    frac_decay = n_decay / n_total * 100.0
    frac_norm = norm_total / n_total * 100.0
    assert abs(frac_no_decay - 4.52405) < 1e-3
    assert abs(frac_decay - 95.47595) < 1e-3
    assert abs(frac_norm - 0.0044826) < 1e-5

    # (c) Transferência muP a partir do Lumen-Nano (d_base = 128)
    m = d / 128
    assert m == 32.0
    lr_hidden = 9.6e-3 / m
    assert abs(lr_hidden - 3.0e-4) < 1e-12

    # Traps
    assert norm_total == 266_240
    assert emb + norm_total == 134_483_968
    assert 2 * emb == 268_435_456
    assert 2 * emb + norm_blocks == 268_697_600
    return float(n_no_decay)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap08.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_section_1_residual_init()
    verify_section_2_adamw_vs_adam_l2()
    chk_adamw = verify_checkpoint_adamw_ratio()
    verify_section_3_schedules_chart_and_stability()
    verify_section_4_mup()
    chk_mup = verify_checkpoint_mup_transfer()
    verify_worked_example()
    verify_codewalk_lumen_training()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap08-chk-adamw-ratio": chk_adamw,
        "cap08-chk-mup-transfer": chk_mup,
        "cap08-ex-01": ex01,
        "cap08-ex-02": ex02,
        "cap08-ex-05": ex05,
    })
    print("cap08_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
