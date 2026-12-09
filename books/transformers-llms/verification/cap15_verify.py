from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GIB = 1024 ** 3
GB_DEC = 10 ** 9

# Especificações congeladas do Lumen-LM (Wave Rollup 2 + cap07/cap09/cap11)
LUMEN_NANO = dict(L=4, d=128, h=4, n_kv=2, d_ff=384, V=512)
LUMEN_7B = dict(L=32, d=4096, h=32, n_kv=8, d_ff=11008, V=32768)


def count_lumen_params(L: int, d: int, h: int, n_kv: int, d_ff: int, V: int) -> dict[str, int]:
    d_k = d // h
    gqa = 2 * d * d + 2 * d * (n_kv * d_k)
    ffn = 3 * d * d_ff
    norm_block = 2 * d
    block = gqa + ffn + norm_block
    non_emb = L * block + d
    emb = V * d
    return {
        "block": block,
        "non_emb": non_emb,
        "emb": emb,
        "tied": emb + non_emb,
        "untied": 2 * emb + non_emb,
    }


PSI_7B = count_lumen_params(**LUMEN_7B)["untied"]


def group_advantages(rewards: list[float], eps: float = 0.0) -> list[float]:
    arr = np.asarray(rewards, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    if std == 0.0 and eps == 0.0:
        return [0.0 for _ in rewards]
    return [float((r - mean) / (std + eps)) for r in arr]


def kl_k3(u: float) -> float:
    """Estimador de divergência KL de Schulman (k3): u - ln(u) - 1 >= 0."""
    return u - math.log(u) - 1.0


def pass_at_k(n: int, c: int, k: int) -> float:
    """Estimador não viesado de pass@k: 1 - C(n - c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def verify_section_1_cot_rlvr() -> None:
    """Valida profundidade serial efetiva no Lumen-7B e limites da Eq. (15.1)."""
    L = LUMEN_7B["L"]
    assert L == 32
    assert L * (0 + 1) == 32
    assert L * (255 + 1) == 8192
    assert 8192 / 32 == 256.0
    assert PSI_7B == 5_939_400_704


def verify_section_2_grpo_kl_and_memory() -> float:
    """Valida vantagens em grupo, não negatividade/não-viés do k3, tabela de memória e checkpoint 1."""
    # 1. Propriedades do estimador KL k3 em grade densa u > 0
    grid = np.logspace(-4, 4, 2001)
    vals = grid - np.log(grid) - 1.0
    assert float(vals.min()) >= -1e-15
    assert abs(kl_k3(1.0)) <= 1e-15
    assert kl_k3(0.5) > 0.0 and kl_k3(2.0) > 0.0

    # Não-viés em distribuição discreta arbitrária
    p_theta = np.array([0.45, 0.30, 0.15, 0.10], dtype=np.float64)
    p_ref = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    kl_exact = float(np.sum(p_theta * np.log(p_theta / p_ref)))
    u_vec = p_ref / p_theta
    ek3 = float(np.sum(p_theta * (u_vec - np.log(u_vec) - 1.0)))
    assert abs(ek3 - kl_exact) <= 1e-14

    # 2. Grupos homogêneos zeram vantagens
    assert all(a == 0.0 for a in group_advantages([1.0, 1.0, 1.0, 1.0], eps=1e-8))
    assert all(a == 0.0 for a in group_advantages([0.0, 0.0, 0.0, 0.0], eps=1e-8))

    # 3. Tabela de memória estática no Lumen-7B (cap15-tab-memoria-ppo-grpo)
    bf16_weights_gib = (2.0 * PSI_7B) / GIB
    train_states_gib = (16.0 * PSI_7B) / GIB
    ppo_gib = (36.0 * PSI_7B) / GIB       # pi_theta (16) + V_psi (16) + pi_ref (2) + r_phi (2)
    dpo_gib = (18.0 * PSI_7B) / GIB       # pi_theta (16) + pi_ref (2)
    grpo_gib = (18.0 * PSI_7B) / GIB      # pi_theta (16) + pi_ref (2) + verificador CPU
    grpo_no_ref_gib = (16.0 * PSI_7B) / GIB

    assert abs(bf16_weights_gib - 11.0629959106) < 1e-8
    assert abs(train_states_gib - 88.5039672852) < 1e-8
    assert abs(ppo_gib - 199.1339263916) < 1e-8
    assert abs(dpo_gib - 99.5669631958) < 1e-8
    assert abs(grpo_gib - 99.5669631958) < 1e-8
    assert abs(grpo_no_ref_gib - 88.5039672852) < 1e-8
    assert abs((ppo_gib - grpo_gib) / ppo_gib - 0.5) < 1e-12

    # 4. Checkpoint 1 (cap15-chk-grpo-vantagem): G=4, r = [1, 0, 0, 0], eps = 0
    adv_chk = group_advantages([1.0, 0.0, 0.0, 0.0], eps=0.0)
    expected_chk = math.sqrt(3.0)
    assert abs(adv_chk[0] - expected_chk) <= 1e-12
    assert abs(adv_chk[1] + 1.0 / math.sqrt(3.0)) <= 1e-12
    assert abs(sum(adv_chk)) <= 1e-12

    # Traps do checkpoint 1
    arr_chk = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    trap_sample_std = float((1.0 - arr_chk.mean()) / arr_chk.std(ddof=1))  # 1.5
    trap_no_std = float(1.0 - arr_chk.mean())                               # 0.75
    trap_var = float((1.0 - arr_chk.mean()) / arr_chk.var(ddof=0))          # 4.0
    trap_wrong_resp = adv_chk[1]                                            # -0.5773502692
    assert abs(trap_sample_std - 1.5) <= 1e-12
    assert abs(trap_no_std - 0.75) <= 1e-12
    assert abs(trap_var - 4.0) <= 1e-12
    assert abs(trap_wrong_resp - (-0.5773502692)) <= 1e-9

    return expected_chk


def verify_worked_example() -> None:
    """Valida cap15-we-grpo-ttc: vantagens G=4, recorte PPO, KL k3 e orçamento best-of-N."""
    # Passo 1: r = [1, 1, 0, 0], eps = 0
    adv = group_advantages([1.0, 1.0, 0.0, 0.0], eps=0.0)
    assert adv == [1.0, 1.0, -1.0, -1.0]

    # Passo 2: recorte PPO (epsilon = 0.2)
    eps_clip = 0.2
    rho_1 = 0.28 / 0.20  # 1.40
    rho_3 = 0.20 / 0.25  # 0.80
    assert abs(rho_1 - 1.40) <= 1e-12
    assert abs(rho_3 - 0.80) <= 1e-12
    surr_1 = min(rho_1 * adv[0], min(max(rho_1, 1.0 - eps_clip), 1.0 + eps_clip) * adv[0])
    surr_3 = min(rho_3 * adv[2], min(max(rho_3, 1.0 - eps_clip), 1.0 + eps_clip) * adv[2])
    assert abs(surr_1 - 1.20) <= 1e-12
    assert abs(surr_3 - (-0.80)) <= 1e-12

    # Passo 3: estimador KL k3 em u1 = 0.21 / 0.28 = 0.75, beta = 0.04
    beta = 0.04
    u_1 = 0.21 / 0.28
    assert abs(u_1 - 0.75) <= 1e-12
    k3_1 = kl_k3(u_1)
    assert abs(k3_1 - 0.03768207245178085) <= 1e-12
    pen_1 = beta * k3_1
    assert abs(pen_1 - 0.001507282898071234) <= 1e-12
    net_1 = surr_1 - pen_1
    assert abs(net_1 - 1.1984927171019288) <= 1e-12

    # Passo 4 (faded): best-of-N com p = 0.25 para atingir >= 90%
    p = 0.25
    succ_8 = 1.0 - (1.0 - p) ** 8
    succ_9 = 1.0 - (1.0 - p) ** 9
    assert abs(succ_8 - 0.8998870849609375) <= 1e-12
    assert succ_8 < 0.90
    assert abs(succ_9 - 0.9249153137207031) <= 1e-12
    assert succ_9 >= 0.90
    n_cont = math.log(0.10) / math.log(0.75)
    assert abs(n_cont - 8.003922779651093) <= 1e-12


def verify_codewalk_grpo() -> None:
    """Espelho exato do codewalk executável cap15-code-grpo-step em PyTorch."""
    torch.manual_seed(15)
    G, T, V = 4, 5, 12

    def grpo_loss(
        logits_theta: torch.Tensor,
        logp_old: torch.Tensor,
        logp_ref: torch.Tensor,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        rewards: torch.Tensor,
        eps_clip: float = 0.2,
        beta: float = 0.04,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Normalizar recompensas no grupo
        adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)

        # 2. Calcular razão e recorte PPO
        log_probs = F.log_softmax(logits_theta, dim=-1)
        logp_theta = log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        ratio = torch.exp(logp_theta - logp_old)
        clipped = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip)
        surr = torch.minimum(ratio * adv.unsqueeze(1), clipped * adv.unsqueeze(1))

        # 3. Avaliar penalidade KL k3
        log_u = logp_ref - logp_theta
        kl_k3_tok = torch.exp(log_u) - log_u - 1.0

        # 4. Consolidar objetivo por resposta e média no grupo
        lengths = mask.sum(dim=1).clamp(min=1.0)
        per_seq = ((surr - beta * kl_k3_tok) * mask).sum(dim=1) / lengths
        return -per_seq.mean(), kl_k3_tok, adv

    logits_ref = torch.randn(G, T, V)
    tokens = torch.randint(0, V, (G, T))
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0],
        ],
        dtype=torch.float32,
    )
    rewards = torch.tensor([1.0, 1.0, 0.0, 0.0])

    with torch.no_grad():
        logp_ref = F.log_softmax(logits_ref, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        logp_old = logp_ref.clone()

    logits_theta = nn.Parameter(logits_ref.clone())
    opt = torch.optim.SGD([logits_theta], lr=0.4)

    def mean_seq_logp(logits: torch.Tensor) -> torch.Tensor:
        lp = F.log_softmax(logits, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        return (lp * mask).sum(dim=1) / mask.sum(dim=1)

    lp_before = mean_seq_logp(logits_theta).detach()
    for _ in range(5):
        opt.zero_grad()
        loss, kl_tok, adv = grpo_loss(logits_theta, logp_old, logp_ref, tokens, mask, rewards)
        assert float(kl_tok.min().item()) >= -1e-6
        loss.backward()
        opt.step()

    lp_after = mean_seq_logp(logits_theta).detach()
    # Respostas corretas (0, 1) ganham probabilidade; erradas (2, 3) perdem
    assert float(lp_after[:2].mean()) > float(lp_before[:2].mean())
    assert float(lp_after[2:].mean()) < float(lp_before[2:].mean())

    # Teste de grupo homogêneo: vantagem zero -> gradiente nulo quando beta = 0
    logits_hom = nn.Parameter(logits_ref.clone())
    loss_hom, kl_hom, adv_hom = grpo_loss(
        logits_hom, logp_old, logp_ref, tokens, mask, torch.ones(G), beta=0.0
    )
    loss_hom.backward()
    assert float(adv_hom.abs().max().item()) == 0.0
    assert float(logits_hom.grad.abs().max().item()) == 0.0
    assert float(kl_hom.abs().max().item()) <= 1e-6


def verify_section_4_chart_and_checkpoint() -> float:
    """Valida gráfico cap15-chart-ttc-scaling e checkpoint cap15-chk-pass-at-k."""
    ns = [1, 2, 4, 8, 16, 32, 64]
    ps = {"facil": 0.50, "medio": 0.20, "dificil": 0.05}
    expected_series = {
        "facil": [50.0, 75.0, 93.75, 99.61, 100.0, 100.0, 100.0],
        "medio": [20.0, 36.0, 59.04, 83.22, 97.19, 99.92, 100.0],
        "dificil": [5.0, 9.75, 18.55, 33.66, 55.99, 80.63, 96.25],
    }
    for name, p in ps.items():
        computed = [round(100.0 * (1.0 - (1.0 - p) ** n), 2) for n in ns]
        assert computed == expected_series[name], f"{name}: {computed} != {expected_series[name]}"

    # Checkpoint 2 (cap15-chk-pass-at-k): n = 10, c = 2, k = 2
    val_chk = pass_at_k(10, 2, 2)
    assert abs(val_chk - 17.0 / 45.0) <= 1e-12
    assert abs(val_chk - 0.37777777777777777) <= 1e-12

    # Traps do checkpoint 2
    trap_with_repl = 1.0 - (1.0 - 2.0 / 10.0) ** 2   # 0.36
    trap_linear = 2.0 * (2.0 / 10.0)                 # 0.40
    trap_fail_prob = math.comb(8, 2) / math.comb(10, 2)  # 28/45 = 0.6222222222
    assert abs(trap_with_repl - 0.36) <= 1e-12
    assert abs(trap_linear - 0.40) <= 1e-12
    assert abs(trap_fail_prob - 0.6222222222222222) <= 1e-12

    return val_chk


def verify_ex_01() -> float:
    """Ex. 1 (warmup): G=5, r=[1,1,0,0,0], eps=0."""
    adv = group_advantages([1.0, 1.0, 0.0, 0.0, 0.0], eps=0.0)
    expected = math.sqrt(1.5)  # sqrt(3/2) = 1.224744871391589
    adv_neg = -math.sqrt(2.0 / 3.0)
    assert abs(adv[0] - expected) <= 1e-12
    assert abs(adv[2] - adv_neg) <= 1e-12
    assert abs(sum(adv)) <= 1e-12
    assert abs(sum(a * a for a in adv) / len(adv) - 1.0) <= 1e-12

    arr = np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    trap_no_std = float(1.0 - arr.mean())                       # 0.6
    trap_sample = float((1.0 - arr.mean()) / arr.std(ddof=1))   # sqrt(1.2) = 1.0954451150
    trap_var = float((1.0 - arr.mean()) / arr.var(ddof=0))      # 2.5
    assert abs(trap_no_std - 0.6) <= 1e-12
    assert abs(trap_sample - math.sqrt(1.2)) <= 1e-12
    assert abs(trap_var - 2.5) <= 1e-12

    return expected


def verify_ex_02() -> float:
    """Ex. 2 (fading): assimetria k3(0.5) vs k3(2.0), Taylor e recorte PPO."""
    k3_half = kl_k3(0.5)   # ln(2) - 0.5 = 0.1931471805599453
    k3_two = kl_k3(2.0)    # 1 - ln(2)   = 0.3068528194400547
    assert abs(k3_half - (math.log(2.0) - 0.5)) <= 1e-12
    assert abs(k3_two - (1.0 - math.log(2.0))) <= 1e-12
    assert k3_two > k3_half

    # Expansão de Taylor de 2.ª ordem: k3(1 + delta) ~ 0.5 * delta^2
    for delta in (1e-2, -1e-2, 1e-3):
        approx = 0.5 * delta * delta
        exact = kl_k3(1.0 + delta)
        assert abs(exact - approx) <= abs(delta) ** 3

    # Recorte PPO em rho = 1.35, eps = 0.2
    rho = 1.35
    eps_clip = 0.2
    # A = +1.5: min(1.35 * 1.5, 1.2 * 1.5) = 1.80 -> ramo recortado ativo (grad = 0)
    a_pos = 1.5
    assert min(rho * a_pos, (1.0 + eps_clip) * a_pos) == (1.0 + eps_clip) * a_pos
    # A = -1.5: min(1.35 * -1.5, 1.2 * -1.5) = -2.025 -> ramo não recortado ativo (grad != 0)
    a_neg = -1.5
    assert min(rho * a_neg, (1.0 + eps_clip) * a_neg) == rho * a_neg

    # Traps
    assert abs(k3_half - 0.1931471806) <= 1e-9
    assert abs(-math.log(2.0) - (-0.6931471806)) <= 1e-9
    assert abs(math.log(2.0) - 0.6931471806) <= 1e-9

    return k3_two


def verify_ex_03() -> float:
    """Ex. 3 (application): ORM best-of-N vs PRM passo a passo em tarefa de 4 etapas (q=0.8)."""
    q = 0.8
    steps = 4
    p_full = q ** steps  # 0.4096
    assert abs(p_full - 0.4096) <= 1e-12

    n_exact = math.log(0.01) / math.log(1.0 - p_full)
    assert abs(n_exact - 8.739209488875998) <= 1e-12
    n_orm = math.ceil(n_exact)
    assert n_orm == 9
    assert 1.0 - (1.0 - p_full) ** 8 < 0.99
    assert 1.0 - (1.0 - p_full) ** 9 >= 0.99
    assert abs((1.0 - (1.0 - p_full) ** 8) - 0.9852371301668169) <= 1e-12
    assert abs((1.0 - (1.0 - p_full) ** 9) - 0.9912840016504887) <= 1e-12

    # PRM com B = 2, 3, 4 ramos por etapa
    p_prm_b2 = (1.0 - (1.0 - q) ** 2) ** steps
    p_prm_b3 = (1.0 - (1.0 - q) ** 3) ** steps
    p_prm_b4 = (1.0 - (1.0 - q) ** 4) ** steps
    assert abs(p_prm_b2 - 0.84934656) <= 1e-12
    assert abs(p_prm_b3 - 0.968381956096) <= 1e-12
    assert abs(p_prm_b4 - 0.9936153436225534) <= 1e-12
    assert p_prm_b4 >= 0.99
    # Custo de etapas avaliadas: ORM = 9 * 4 = 36; PRM (B=4) = 4 * 4 = 16
    assert 9 * 4 == 36
    assert 4 * 4 == 16

    # Trap p = 0.8 (1 etapa): ceil(ln(0.01)/ln(0.2)) = 3
    assert math.ceil(math.log(0.01) / math.log(1.0 - q)) == 3

    return float(n_orm)


def verify_ex_04() -> None:
    """Ex. 4 (proof / claim_eval): viés de k2 vs k3 e forma fechada A_+ = sqrt((1-p)/p)."""
    # (a) Contraexemplo para k2(u) = 0.5 * (ln u)^2
    p_theta = np.array([0.8, 0.2], dtype=np.float64)
    p_ref = np.array([0.5, 0.5], dtype=np.float64)
    u = p_ref / p_theta
    kl_true = float(np.sum(p_theta * np.log(p_theta / p_ref)))
    e_k3 = float(np.sum(p_theta * (u - np.log(u) - 1.0)))
    e_k2 = float(np.sum(p_theta * 0.5 * (np.log(u) ** 2)))

    assert abs(kl_true - 0.19274475702175753) <= 1e-12
    assert abs(e_k3 - kl_true) <= 1e-14
    assert abs(e_k2 - 0.17232023513351263) <= 1e-12
    assert abs(e_k2 - kl_true) > 0.02  # claramente enviesado

    # (b) Forma fechada binária A_+ = sqrt((1-p)/p), A_- = -sqrt(p/(1-p))
    for G in (2, 4, 8, 16):
        prev_a_pos = float("inf")
        for m in range(1, G):
            p_hat = m / G
            rewards = [1.0] * m + [0.0] * (G - m)
            adv = group_advantages(rewards, eps=0.0)
            a_pos_closed = math.sqrt((1.0 - p_hat) / p_hat)
            a_neg_closed = -math.sqrt(p_hat / (1.0 - p_hat))
            assert abs(adv[0] - a_pos_closed) <= 1e-12
            assert abs(adv[-1] - a_neg_closed) <= 1e-12
            assert a_pos_closed < prev_a_pos
            prev_a_pos = a_pos_closed


def verify_ex_05() -> float:
    """Ex. 5 (interleaved): PPO vs GRPO no Lumen-7B, KL e volume de tokens de rollout."""
    ppo_gib = (36.0 * PSI_7B) / GIB
    grpo_gib = (18.0 * PSI_7B) / GIB
    savings_gib = ppo_gib - grpo_gib
    assert abs(savings_gib - 99.56696319580078) <= 1e-9

    # Parte (c): G = 16 rollouts * 2048 tokens = 32768 tokens por prompt
    tokens_per_prompt = 16 * 2048
    assert tokens_per_prompt == 32768

    # Traps
    trap_only_critic = (16.0 * PSI_7B) / GIB       # 88.5039672852 GiB
    trap_decimal_gb = (18.0 * PSI_7B) / GB_DEC     # 106.909212672 GB
    trap_7b_round = (18.0 * 7e9) / GIB             # 117.3466444016 GiB
    assert abs(trap_only_critic - 88.5039672852) <= 1e-8
    assert abs(trap_decimal_gb - 106.909212672) <= 1e-8
    assert abs(trap_7b_round - 117.3466444016) <= 1e-8

    return savings_gib


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap15.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (tol <= 1e-9)."""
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
    verify_section_1_cot_rlvr()
    chk_grpo = verify_section_2_grpo_kl_and_memory()
    verify_worked_example()
    verify_codewalk_grpo()
    chk_pass = verify_section_4_chart_and_checkpoint()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    computed = {
        "cap15-chk-grpo-vantagem": chk_grpo,
        "cap15-chk-pass-at-k": chk_pass,
        "cap15-ex-01": ex01,
        "cap15-ex-02": ex02,
        "cap15-ex-03": ex03,
        "cap15-ex-05": ex05,
    }
    validate_env_numeric_checks(computed)
    print("cap15_verify.py: todas as verificacoes passaram com sucesso.")
    for k, v in computed.items():
        print(f"  {k}: {v:.12f}")


if __name__ == "__main__":
    main()
