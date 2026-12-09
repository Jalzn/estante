from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F


def verify_section_1_sdpa_extremes() -> None:
    """Valida casos extremos da Eq. (4.1) e Eq. (4.2): T=1 e escores iguais."""
    torch.manual_seed(7)
    # T = 1 -> P = [[1]] -> O = V
    q1 = torch.randn(1, 1, 8, dtype=torch.float64)
    k1 = torch.randn(1, 1, 8, dtype=torch.float64)
    v1 = torch.randn(1, 1, 6, dtype=torch.float64)
    out1 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True)
    assert torch.allclose(out1, v1, atol=1e-12)

    # Escores iguais (Q = 0) -> média aritmética causal do prefixo
    T, d_k, d_v = 5, 4, 3
    q_zero = torch.zeros(1, T, d_k, dtype=torch.float64)
    k_rand = torch.randn(1, T, d_k, dtype=torch.float64)
    v_rand = torch.randn(1, T, d_v, dtype=torch.float64)
    out_unif = F.scaled_dot_product_attention(q_zero, k_rand, v_rand, is_causal=True)
    for i in range(T):
        expected_row = v_rand[0, : i + 1, :].mean(dim=0)
        assert torch.allclose(out_unif[0, i], expected_row, atol=1e-12)


def verify_section_2_variance_jacobian_and_chart() -> None:
    """Valida Proposição 4.1, Jacobiano da softmax (Eq. 4.4) e Gráfico 4.1."""
    # Verificação empírica de Var(q^T k) = d_k e Var(q^T k / sqrt(d_k)) = 1
    rng_var = np.random.default_rng(1234)
    n_samples = 100_000
    for dk in (32, 128):
        q = rng_var.standard_normal((n_samples, dk))
        k = rng_var.standard_normal((n_samples, dk))
        dots = np.sum(q * k, axis=1)
        assert abs(float(np.mean(dots))) < 0.1
        assert abs(float(np.var(dots)) / dk - 1.0) < 0.02
        assert abs(float(np.var(dots / math.sqrt(dk))) - 1.0) < 0.02

    # Verificação exata do Jacobiano J = diag(p) - p p^T via autograd
    s = torch.tensor([1.2, -0.4, 0.7, -1.1], dtype=torch.float64, requires_grad=True)
    J_auto = torch.autograd.functional.jacobian(lambda x: F.softmax(x, dim=-1), s)
    p = F.softmax(s.detach(), dim=-1)
    J_formula = torch.diag(p) - torch.outer(p, p)
    assert torch.allclose(J_auto, J_formula, atol=1e-12)
    assert abs(float(torch.trace(J_formula)) - float(1.0 - torch.sum(p**2))) < 1e-12

    # Números citados na Seção 2 para m = 2: Delta = 1 vs Delta = sqrt(128)
    p_scaled = 1.0 / (1.0 + math.exp(-1.0))
    j_scaled = p_scaled * (1.0 - p_scaled)
    assert abs(p_scaled - 0.7311) < 1e-4
    assert abs(j_scaled - 0.1966) < 1e-4

    delta_7b = math.sqrt(128.0)
    p_7b = 1.0 / (1.0 + math.exp(-delta_7b))
    j_7b = p_7b * (1.0 - p_7b)
    assert abs(p_7b - 0.9999878) < 1e-7
    assert abs(j_7b - 1.2204e-5) < 1e-8
    assert j_scaled / j_7b > 16_000.0

    # Gráfico 4.1 (cap04-chart-variancia-dk): seed=2026, N=4000, m=16
    rng = np.random.default_rng(2026)
    m = 16
    n_trials = 4000
    dks = [8, 16, 32, 64, 128, 256, 512]
    max_ent = math.log(m)

    expected_ent_scaled = [0.855, 0.854, 0.851, 0.850, 0.849, 0.849, 0.850]
    expected_tr_scaled = [0.868, 0.869, 0.867, 0.867, 0.867, 0.867, 0.868]
    expected_ent_unscaled = [0.473, 0.328, 0.221, 0.145, 0.098, 0.073, 0.051]
    expected_tr_unscaled = [0.574, 0.432, 0.312, 0.215, 0.152, 0.115, 0.081]

    def row_metrics(scores: np.ndarray) -> tuple[float, float]:
        shifted = scores - scores.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / exps.sum(axis=1, keepdims=True)
        ent = -np.sum(probs * np.log(np.clip(probs, 1e-300, 1.0)), axis=1)
        tr_j = 1.0 - np.sum(probs**2, axis=1)
        return float(np.mean(ent) / max_ent), float(np.mean(tr_j))

    for idx, dk in enumerate(dks):
        q = rng.standard_normal((n_trials, dk))
        k = rng.standard_normal((n_trials, m, dk))
        s_unscaled = np.einsum("nd,nmd->nm", q, k)
        s_scaled = s_unscaled / math.sqrt(dk)
        ent_s, tr_s = row_metrics(s_scaled)
        ent_u, tr_u = row_metrics(s_unscaled)
        assert abs(round(ent_s, 3) - expected_ent_scaled[idx]) < 1e-9
        assert abs(round(tr_s, 3) - expected_tr_scaled[idx]) < 1e-9
        assert abs(round(ent_u, 3) - expected_ent_unscaled[idx]) < 1e-9
        assert abs(round(tr_u, 3) - expected_tr_unscaled[idx]) < 1e-9


def verify_checkpoint_scale() -> float:
    """Valida cap04-chk-escala-var (d_k = 64, sigma = 2 -> c = 32) e traps."""
    d_k = 64
    sigma = 2.0
    var_single = (sigma**2) * (sigma**2)
    var_dot = d_k * var_single
    c = math.sqrt(var_dot)
    assert var_dot == 1024.0
    assert c == 32.0

    # Validação empírica do divisor c = 32
    rng = np.random.default_rng(99)
    q = rng.normal(0.0, sigma, size=(80_000, d_k))
    k = rng.normal(0.0, sigma, size=(80_000, d_k))
    scaled = np.sum(q * k, axis=1) / c
    assert abs(float(np.var(scaled)) - 1.0) < 0.02

    # Traps verificados:
    assert math.sqrt(d_k) == 8.0
    assert math.sqrt(d_k) * sigma == 16.0
    assert var_dot == 1024.0
    assert d_k * (sigma**2) == 256.0
    return c


def verify_section_3_causal_mask_and_pitfall() -> None:
    """Valida pitfall de zerar logits, mascarar pós-softmax e cap04-chk-vazamento-grad."""
    # Pitfall 1: S_{1,1} = -1, S_{1,2} = 0 (zerar em vez de -inf) -> P_{1,2} ~ 0.731
    s_bug = torch.tensor([-1.0, 0.0], dtype=torch.float64)
    p_bug = F.softmax(s_bug, dim=-1)
    assert abs(float(p_bug[1]) - 0.7310585786) < 1e-6

    # Pitfall 2 e cap04-chk-vazamento-grad: P = softmax(S) * tril(1) sem renormalizar
    torch.manual_seed(17)
    T, d_k = 4, 8
    q = torch.randn(T, d_k, dtype=torch.float64, requires_grad=True)
    k = torch.randn(T, d_k, dtype=torch.float64, requires_grad=True)
    v = torch.randn(T, d_k, dtype=torch.float64, requires_grad=True)
    u = torch.randn(d_k, dtype=torch.float64)

    s = (q @ k.T) / math.sqrt(d_k)
    tril = torch.tril(torch.ones(T, T, dtype=torch.float64))
    p_post = F.softmax(s, dim=-1) * tril
    assert float(p_post[0, 0].detach()) < 1.0  # P_{1,1} < 1
    o_post = p_post @ v
    loss = torch.dot(o_post[0], u)
    loss.backward()
    assert k.grad is not None
    # Gradiente em relação à chave futura k_3 (índice 2) é NÃO NULO!
    assert float(k.grad[2].abs().max()) > 1e-6


def verify_section_4_complexity_table() -> None:
    """Valida Tabela 4.1 (Lumen-Nano e Lumen-7B) e ponto de cruzamento T*."""
    # Lumen-Nano: T = 256, d_k = 32, BF16 (b = 2)
    t_nano, dk_nano = 256, 32
    assert t_nano**2 == 65_536
    assert (2 * (t_nano**2) * 2) / 1024 == 256.0  # 256 KiB para (S, P)
    flops_nano = 4 * (t_nano**2) * dk_nano
    assert flops_nano == 8_388_608
    assert abs(flops_nano / 1e6 - 8.39) < 0.01

    # Lumen-7B: T = 8192, d_k = 128, BF16 (b = 2)
    t_7b, dk_7b = 8_192, 128
    assert t_7b**2 == 67_108_864
    assert (2 * (t_7b**2) * 2) / (1024**2) == 256.0  # 256 MiB para (S, P)
    flops_7b = 4 * (t_7b**2) * dk_7b
    assert flops_7b == 34_359_738_368
    assert abs(flops_7b / 1e10 - 3.44) < 0.01

    # Razão 32^2 = 1024
    assert (t_7b // t_nano) ** 2 == 1024


def verify_worked_example() -> None:
    """Valida integralmente o Exemplo 4.1 (matriz 3x2 passo a passo)."""
    Q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    K = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    V = torch.tensor([[2.0, 0.0], [0.0, 4.0], [6.0, 2.0]], dtype=torch.float64)

    S_raw = Q @ K.T
    expected_S_raw = torch.tensor(
        [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 2.0, 1.0]], dtype=torch.float64
    )
    assert torch.allclose(S_raw, expected_S_raw, atol=1e-12)

    S = S_raw / math.sqrt(2.0)
    mask = torch.triu(torch.full((3, 3), float("-inf"), dtype=torch.float64), diagonal=1)
    P = F.softmax(S + mask, dim=-1)
    O = P @ V

    # Comparar com PyTorch SDPA causal
    O_ref = F.scaled_dot_product_attention(
        Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0), is_causal=True
    ).squeeze(0)
    assert torch.allclose(O, O_ref, atol=1e-12)

    # Checar valores arredondados exibidos no texto
    assert abs(math.exp(1.0 / math.sqrt(2.0)) - 2.0281) < 1e-4
    expected_P = torch.tensor(
        [[1.0, 0.0, 0.0], [0.3302, 0.6698, 0.0], [0.2483, 0.5035, 0.2483]],
        dtype=torch.float64,
    )
    expected_O = torch.tensor(
        [[2.0000, 0.0000], [0.6605, 2.6790], [1.9860, 2.5105]],
        dtype=torch.float64,
    )
    assert torch.allclose(P, expected_P, atol=1e-4)
    assert torch.allclose(O, expected_O, atol=1e-4)


def verify_codewalk_logic() -> None:
    """Espelha exatamente o codewalk cap04-code-sdpa-causal."""
    def causal_sdpa(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, t_len, d_k = q.shape
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
        future = torch.triu(
            torch.ones(t_len, t_len, device=q.device, dtype=torch.bool),
            diagonal=1,
        )
        masked = scores.masked_fill(future, float("-inf"))
        row_max = masked.max(dim=-1, keepdim=True).values
        exp_scores = torch.exp(masked - row_max)
        probs = exp_scores / exp_scores.sum(dim=-1, keepdim=True)
        out = probs @ v
        return out, probs

    torch.manual_seed(42)
    B, T, d_k = 2, 6, 32
    q = torch.randn(B, T, d_k, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, T, d_k, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, T, d_k, dtype=torch.float64, requires_grad=True)

    out, probs = causal_sdpa(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert (out - ref).abs().max().item() < 1e-12
    assert torch.allclose(probs.sum(dim=-1), torch.ones(B, T, dtype=torch.float64), atol=1e-12)

    t_probe = 2
    loss = out[:, t_probe, :].sum()
    loss.backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert q.grad[:, t_probe + 1 :, :].abs().max().item() == 0.0
    assert k.grad[:, t_probe + 1 :, :].abs().max().item() == 0.0
    assert v.grad[:, t_probe + 1 :, :].abs().max().item() == 0.0
    assert k.grad[:, : t_probe + 1, :].abs().max().item() > 0.0


def verify_ex_01() -> float:
    """Valida cap04-ex-01 (T=2, d_k=4) e traps."""
    Q = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 2.0]], dtype=torch.float64)
    K = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]], dtype=torch.float64)
    V = torch.tensor([[1.0, 3.0], [5.0, 1.0]], dtype=torch.float64)

    O = F.scaled_dot_product_attention(
        Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0), is_causal=True
    ).squeeze(0)
    o21 = float(O[1, 0])
    o22 = float(O[1, 1])
    assert abs(o21 - 4.5232) < 1e-4
    assert abs(o22 - 1.2384) < 1e-4

    # Traps:
    p2_unscaled = F.softmax(torch.tensor([0.0, 4.0], dtype=torch.float64), dim=-1)
    trap_unscaled = float((p2_unscaled @ V)[0])
    assert abs(trap_unscaled - 4.9281) < 1e-4
    trap_avg = 0.5 * (1.0 + 5.0)
    assert trap_avg == 3.0
    p2_scaled = F.softmax(torch.tensor([0.0, 2.0], dtype=torch.float64), dim=-1)
    trap_swapped = float(p2_scaled[1] * 1.0 + p2_scaled[0] * 5.0)
    assert abs(trap_swapped - 1.4768) < 1e-4

    return round(o21, 4)


def verify_ex_02() -> float:
    """Valida cap04-ex-02 (variação de d_k e colapso do Jacobiano) e traps."""
    def jac_2(delta: float) -> tuple[float, float]:
        p1 = 1.0 / (1.0 + math.exp(-delta))
        return p1, p1 * (1.0 - p1)

    p_s, j_s = jac_2(1.0)
    p_n, j_n = jac_2(math.sqrt(32.0))
    p_7, j_7 = jac_2(math.sqrt(128.0))
    assert abs(p_s - 0.7311) < 1e-4
    assert abs(j_s - 0.1966) < 1e-4
    assert abs(p_n - 0.99652) < 1e-5
    assert abs(j_n - 3.4692e-3) < 1e-6
    assert abs(p_7 - 0.9999878) < 1e-7
    assert abs(j_7 - 1.2204e-5) < 1e-8

    ratio_7b = j_s / j_7
    ratio_nano = j_s / j_n
    assert abs(round(ratio_7b) - 16110) == 0
    assert abs(round(ratio_nano) - 57) == 0
    assert abs(1.0 / j_7 - 81939.2) < 10.0

    # Aproximação assintótica e^{-\Delta}
    assert abs(math.exp(-math.sqrt(128.0)) - j_7) / j_7 < 1e-4

    # Item (d): sobre-escalonamento 1/d_k -> Var = 1/d_k -> 0
    for dk in (100, 10_000):
        p_over, j_over = jac_2(1.0 / math.sqrt(dk))
        assert abs(p_over - 0.5) < 0.05
        assert abs(j_over - 0.25) < 0.01

    return float(round(ratio_7b))


def verify_ex_03() -> float:
    """Valida cap04-ex-03 (T* = 6144 e memória de (S, P) em T = 16384) e traps."""
    d = 4_096
    dk = 128
    t_star = 1.5 * d
    assert t_star == 6_144.0
    assert 4 * (t_star**2) * dk == 6 * t_star * d * dk

    t_long = 16_384
    mem_sp_bytes = 2 * (t_long**2) * 2
    mem_sp_mib = mem_sp_bytes / (1024**2)
    assert mem_sp_mib == 1024.0

    # Traps:
    assert (t_long**2 * 2) / (1024**2) == 512.0
    assert (2 * (8_192**2) * 2) / (1024**2) == 256.0
    assert (2 * (t_long**2) * 4) / (1024**2) == 2048.0
    assert abs(mem_sp_bytes / 1e6 - 1073.74) < 0.01

    return mem_sp_mib


def verify_ex_04() -> None:
    """Valida cap04-ex-04: equivalência exata em float64 vs NaN em FP16/BF16."""
    # Em float64 (aritmética precisa): cancelamento exato de Z_i e gradiente futuro nulo
    S64 = torch.tensor([[0.0, 100.0], [1.0, 2.0]], dtype=torch.float64, requires_grad=True)
    tril64 = torch.tril(torch.ones(2, 2, dtype=torch.float64))
    P_post64 = F.softmax(S64, dim=-1) * tril64
    P_post64 = P_post64 / P_post64.sum(dim=-1, keepdim=True)

    mask64 = torch.triu(torch.full((2, 2), float("-inf"), dtype=torch.float64), diagonal=1)
    P_std64 = F.softmax(S64.detach() + mask64, dim=-1)
    assert torch.allclose(P_post64, P_std64, atol=1e-12)

    P_post64[0, 0].backward()
    assert S64.grad is not None
    assert float(S64.grad[0, 1]) == 0.0

    # Em FP16 e BF16: underflow de exp(-100) gera 0/0 = NaN na linha 1
    for dtype in (torch.float16, torch.bfloat16):
        S_low = torch.tensor([[0.0, 100.0], [1.0, 2.0]], dtype=dtype)
        tril_low = torch.tril(torch.ones(2, 2, dtype=dtype))
        P_low = F.softmax(S_low, dim=-1) * tril_low
        P_low = P_low / P_low.sum(dim=-1, keepdim=True)
        assert torch.isnan(P_low[0, 0]).item()

        mask_low = torch.triu(torch.full((2, 2), float("-inf"), dtype=dtype), diagonal=1)
        P_add_low = F.softmax(S_low + mask_low, dim=-1)
        assert not torch.isnan(P_add_low).any().item()
        assert float(P_add_low[0, 0]) == 1.0


def verify_ex_05() -> float:
    """Valida cap04-ex-05 (intercalação cap01 + cap03 + cap04) e traps."""
    T, d, V_size = 8, 16, 32
    torch.manual_seed(55)
    W_E = torch.randn(V_size, d, dtype=torch.float64)
    tokens = torch.tensor([3, 7, 1, 9, 4, 2, 11, 5])
    X0 = W_E[tokens]  # (T, d)

    # (a)-(b) W_Q = W_K = 0 -> P_{ij} = 1/i (j <= i) e H(P_{8,:}) = ln(8)
    Q0 = torch.zeros(T, d, dtype=torch.float64)
    K0 = torch.zeros(T, d, dtype=torch.float64)
    W_V = torch.randn(d, d, dtype=torch.float64)
    V0 = X0 @ W_V
    mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), diagonal=1)
    P0 = F.softmax((Q0 @ K0.T) / math.sqrt(d) + mask, dim=-1)
    O0 = P0 @ V0

    for i in range(T):
        expected_p = torch.zeros(T, dtype=torch.float64)
        expected_p[: i + 1] = 1.0 / (i + 1)
        assert torch.allclose(P0[i], expected_p, atol=1e-12)
        assert torch.allclose(O0[i], V0[: i + 1].mean(dim=0), atol=1e-12)

    ent_8 = float(-torch.sum(P0[7, :8] * torch.log(P0[7, :8])))
    assert abs(ent_8 - math.log(8.0)) < 1e-12
    assert abs(round(ent_8, 3) - 2.079) < 1e-9

    # Traps:
    assert abs(math.log2(8.0) - 3.0) < 1e-9
    assert abs(1.0 / 8.0 - 0.125) < 1e-9
    assert abs(round(math.log(9.0), 3) - 2.197) < 1e-9

    # (c) W_V = 0 -> X1 = X0, Jacobiano = I_d, logits = X0 @ W_E.T não uniformes
    X0_req = X0.clone().requires_grad_(True)
    W_V_zero = torch.zeros(d, d, dtype=torch.float64)
    O_zero = P0 @ (X0_req @ W_V_zero)
    X1 = X0_req + O_zero
    assert torch.allclose(X1, X0_req, atol=1e-12)
    def residual_block_row0(x_row0: torch.Tensor) -> torch.Tensor:
        X_full = X0.clone()
        X_full[0] = x_row0
        return (X_full + (P0 @ (X_full @ W_V_zero)))[0]

    J_x = torch.autograd.functional.jacobian(residual_block_row0, X0[0])
    assert torch.allclose(J_x, torch.eye(d, dtype=torch.float64), atol=1e-12)
    logits = X1 @ W_E.T
    probs_out = F.softmax(logits, dim=-1)
    uniform = torch.full_like(probs_out, 1.0 / V_size)
    assert not torch.allclose(probs_out, uniform, atol=1e-2)
    # O próprio token recebe maior logit na média (norma ao quadrado positiva)
    logits_det = logits.detach()
    assert float(logits_det[0, tokens[0]]) > float(logits_det[0].mean())

    return round(ent_8, 3)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap04.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                tol = max(1e-9, float(entry.get("tol_abs") or 0.0) * 0.1)
                assert abs(got - expected) <= tol, f"{bid}: expected {expected}, got {got}"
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
    verify_section_1_sdpa_extremes()
    verify_section_2_variance_jacobian_and_chart()
    chk_scale = verify_checkpoint_scale()
    verify_section_3_causal_mask_and_pitfall()
    verify_section_4_complexity_table()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_o21 = verify_ex_01()
    ex02_ratio = verify_ex_02()
    ex03_mib = verify_ex_03()
    verify_ex_04()
    ex05_ent = verify_ex_05()

    validate_env_numeric_checks({
        "cap04-chk-escala-var": chk_scale,
        "cap04-ex-01": ex01_o21,
        "cap04-ex-02": ex02_ratio,
        "cap04-ex-03": ex03_mib,
        "cap04-ex-05": ex05_ent,
    })
    print("cap04_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
