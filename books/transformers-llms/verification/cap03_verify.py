from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def verify_section_1_embeddings_and_tying() -> None:
    """Valida lookup one-hot, similaridade de cosseno e contabilidade de W_E / W_U."""
    torch.manual_seed(42)

    # Equivalência exata entre multiplicação one-hot e indexação de linha
    V, d = 8, 4
    W_E = torch.randn(V, d, dtype=torch.float64)
    idx = 3
    one_hot = F.one_hot(torch.tensor(idx), num_classes=V).to(torch.float64)
    e_matmul = one_hot @ W_E
    e_lookup = W_E[idx]
    assert torch.allclose(e_matmul, e_lookup, atol=1e-12)

    # Caso limite W_E = I_|V|: vetores one-hot mutuamente ortogonais
    I_V = np.eye(V)
    assert np.isclose(np.dot(I_V[0], I_V[1]), 0.0)
    assert np.isclose(np.dot(I_V[0], I_V[0]), 1.0)

    # Exemplo de produto interno e similaridade de cosseno citado na Seção 1
    u = np.array([3.0, 4.0])
    v_aligned = np.array([6.0, 8.0])
    v_ortho = np.array([-4.0, 3.0])
    cos_aligned = float(np.dot(u, v_aligned) / (np.linalg.norm(u) * np.linalg.norm(v_aligned)))
    cos_ortho = float(np.dot(u, v_ortho) / (np.linalg.norm(u) * np.linalg.norm(v_ortho)))
    assert np.isclose(cos_aligned, 1.0)
    assert np.isclose(cos_ortho, 0.0)

    # Caso extremo h_t = 0 -> logits zerados -> softmax uniforme 1/|V|
    h_zero = torch.zeros(1, d, dtype=torch.float64)
    logits_zero = h_zero @ W_E.T
    probs_zero = F.softmax(logits_zero, dim=-1)
    assert torch.allclose(probs_zero, torch.full((1, V), 1.0 / V, dtype=torch.float64))

    # Tabela 3.1: Lumen-Nano e Lumen-7B
    # Lumen-Nano: |V| = 512, d = 128
    v_nano, d_nano = 512, 128
    params_nano_we = v_nano * d_nano
    assert params_nano_we == 65_536
    assert 2 * params_nano_we == 131_072
    assert params_nano_we * 4 == 256 * 1024  # 256 KiB em FP32
    assert params_nano_we * 2 == 128 * 1024  # 128 KiB em BF16
    assert 2 * params_nano_we * 2 == 256 * 1024  # 256 KiB sem tying em BF16

    # Lumen-7B: |V| = 32_768, d = 4_096
    v_7b, d_7b = 32_768, 4_096
    params_7b_we = v_7b * d_7b
    assert params_7b_we == 134_217_728
    assert 2 * params_7b_we == 268_435_456
    assert params_7b_we * 4 == 512 * 1024**2  # 512 MiB em FP32
    assert params_7b_we * 2 == 256 * 1024**2  # 256 MiB em BF16
    assert 2 * params_7b_we * 2 == 512 * 1024**2  # 512 MiB sem tying em BF16
    assert abs(params_7b_we / 7e9 * 100.0 - 1.9174) < 1e-3


def verify_checkpoint_tying() -> float:
    """Valida cap03-chk-weight-tying-grad e suas armadilhas."""
    d = 128
    v_old, v_new = 512, 2048
    # Sem weight tying: 2 * |V| * d
    delta_untied = 2 * (v_new - v_old) * d
    assert delta_untied == 393_216

    # Traps:
    trap_tied = (v_new - v_old) * d  # esqueceu W_U
    trap_total_untied = 2 * v_new * d  # total em vez de acréscimo
    trap_total_tied = v_new * d  # apenas W_E total
    assert trap_tied == 196_608
    assert trap_total_untied == 524_288
    assert trap_total_tied == 262_144

    return float(delta_untied)


def verify_section_2_rnn_jacobians() -> None:
    """Valida a fórmula do Jacobiano de RNN (Eq. 3.4) via autograd e cotas espectrais."""
    torch.manual_seed(7)
    d = 5
    h_prev = torch.randn(d, dtype=torch.float64, requires_grad=True)
    e_curr = torch.randn(d, dtype=torch.float64)
    W_h = torch.randn(d, d, dtype=torch.float64) * 0.4
    W_x = torch.randn(d, d, dtype=torch.float64) * 0.4
    b = torch.randn(d, dtype=torch.float64) * 0.1

    def rnn_step(h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(h @ W_h + e_curr @ W_x + b)

    # Jacobiano exato J_k[j, i] = d(h_k)_j / d(h_{k-1})_i
    J_auto = torch.autograd.functional.jacobian(rnn_step, h_prev)
    a_curr = h_prev @ W_h + e_curr @ W_x + b
    phi_prime = 1.0 - torch.tanh(a_curr) ** 2
    J_formula = torch.diag(phi_prime) @ W_h.T
    assert torch.allclose(J_auto, J_formula, atol=1e-12)

    # Verificação de regra da cadeia multi-passo (t - s = 3)
    steps = 3
    es = [torch.randn(d, dtype=torch.float64) for _ in range(steps)]

    def rnn_multi(h0: torch.Tensor) -> torch.Tensor:
        h = h0
        for e in es:
            h = torch.tanh(h @ W_h + e @ W_x + b)
        return h

    J_multi_auto = torch.autograd.functional.jacobian(rnn_multi, h_prev)
    J_prod = torch.eye(d, dtype=torch.float64)
    h_run = h_prev.detach()
    for e in es:
        a = h_run @ W_h + e @ W_x + b
        J_k = torch.diag(1.0 - torch.tanh(a) ** 2) @ W_h.T
        J_prod = J_k @ J_prod
        h_run = torch.tanh(a)
    assert torch.allclose(J_multi_auto, J_prod, atol=1e-12)

    # Cotas numéricas citadas na Seção 2 (Delta = 50)
    assert abs(0.85**50 - 2.9576e-4) < 1e-7
    assert abs(1.15**50 - 1083.6574) < 1e-3


def verify_section_3_residual_gradient() -> None:
    """Valida a Eq. (3.6) da Proposição 3.1 (via direta de gradiente) e checkpoint 2."""
    torch.manual_seed(11)
    d = 6
    L = 4
    As = [torch.randn(d, d, dtype=torch.float64) * 0.15 for _ in range(L)]

    x0 = torch.randn(d, dtype=torch.float64, requires_grad=True)
    x = x0
    xs = [x0]
    for A in As:
        x = x + torch.tanh(x @ A)
        xs.append(x)

    # Perda escalar linear arbitrária L = g_L^T x_L (assim dL/dx_L = g_L)
    g_L = torch.randn(d, dtype=torch.float64)
    loss = torch.dot(g_L, x)
    loss.backward()
    assert x0.grad is not None

    # Produto analítico na ordem correta para vetor linha:
    # dL/dx^{(0)} = (dL/dx^{(L)}) (I + J_{L-1}) ... (I + J_0)
    # onde J_l[i, j] = d(F_l)_i / d(x^{(l)})_j
    I_d = torch.eye(d, dtype=torch.float64)
    prod = I_d.clone()
    for l in range(L - 1, -1, -1):
        A = As[l]
        x_l = xs[l].detach()
        phi_p = 1.0 - torch.tanh(x_l @ A) ** 2
        J_l = torch.diag(phi_p) @ A.T
        prod = prod @ (I_d + J_l)

    g0_formula = g_L @ prod
    assert torch.allclose(x0.grad, g0_formula, atol=1e-12)

    # Checkpoint 2: L = 32, ||J_l||_2 <= 0.01
    assert abs(0.01**32 - 1e-64) < 1e-70
    assert abs(0.99**32 - 0.72498) < 1e-4
    assert abs(1.01**32 - 1.37494) < 1e-4


def verify_worked_example() -> None:
    """Valida todos os números do Exemplo 3.1 (parâmetros + normas em L = 20)."""
    # Submeta 1: parâmetros e BF16
    assert 512 * 128 == 65_536
    assert 2 * 512 * 128 == 131_072
    assert 32_768 * 4_096 == 134_217_728
    assert 2 * 32_768 * 4_096 == 268_435_456
    assert (134_217_728 * 2) / (1024**2) == 256.0
    assert (268_435_456 * 2) / (1024**2) == 512.0

    # Submeta 2: cadeia multiplicativa sem atalho (L = 20, sigma_max = 0.8)
    L = 20
    decay_mult = 0.8**L
    assert abs(decay_mult - 0.011529215) < 1e-7
    drop_pct = (1.0 - decay_mult) * 100.0
    assert abs(drop_pct - 98.847) < 1e-2
    factor_drop = 1.0 / decay_mult
    assert abs(factor_drop - 86.736) < 1e-2

    # Submeta 3 (faded): fluxo residual com ||A_l||_2 = 0.05 em L = 20
    lower_res = (1.0 - 0.05) ** L
    upper_res = (1.0 + 0.05) ** L
    assert abs(lower_res - 0.3584859) < 1e-6
    assert abs(upper_res - 2.6532977) < 1e-6


def verify_codewalk_logic() -> None:
    """Espelha o codewalk cap03-code-emb-residual e valida os resultados numéricos."""
    torch.manual_seed(0)

    class TiedEmbeddingHead(nn.Module):
        def __init__(self, vocab_size: int, d_model: int) -> None:
            super().__init__()
            self.w_e = nn.Embedding(vocab_size, d_model)

        def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x = self.w_e(token_ids)
            logits = F.linear(x, self.w_e.weight)
            return x, logits

    head = TiedEmbeddingHead(vocab_size=512, d_model=128)
    ids = torch.tensor([[4, 17, 99, 511]])
    emb, logits = head(ids)
    assert emb.shape == (1, 4, 128)
    assert logits.shape == (1, 4, 512)
    assert sum(p.numel() for p in head.parameters()) == 65_536
    assert torch.allclose(logits, emb @ head.w_e.weight.T, atol=1e-5)

    def grad_norm_through_depth(depth: int, d_model: int, residual: bool) -> float:
        g = torch.Generator().manual_seed(7)
        x0 = torch.randn(1, d_model, generator=g, requires_grad=True)
        h = x0
        for _ in range(depth):
            q, _ = torch.linalg.qr(torch.randn(d_model, d_model, generator=g))
            if residual:
                h = h + 0.05 * torch.tanh(h @ q)
            else:
                h = torch.tanh(h @ (0.8 * q))
        target_dir = torch.ones_like(h) / math.sqrt(d_model)
        loss = (h * target_dir).sum()
        loss.backward()
        assert x0.grad is not None
        return float(x0.grad.norm().item())

    norm_plain = grad_norm_through_depth(depth=20, d_model=128, residual=False)
    norm_resid = grad_norm_through_depth(depth=20, d_model=128, residual=True)
    # Sem atalho: ~0.0059 (abaixo de 0.8^20 ~ 0.0115 pela saturação de tanh);
    # com atalho residual: ~0.9596 (~162.6x maior)
    assert abs(norm_plain - 0.005900) < 1e-4
    assert abs(norm_resid - 0.959571) < 1e-4
    assert abs(norm_resid / norm_plain - 162.63) < 0.5


def verify_ex_01() -> float:
    """Ex. 1: Memória economizada (MiB) em BF16 com weight tying para |V|=65536, d=2048."""
    V, d = 65_536, 2_048
    saved_params = V * d
    assert saved_params == 134_217_728
    saved_bytes = saved_params * 2  # BF16 = 2 bytes
    saved_mib = saved_bytes / (1024**2)
    assert abs(saved_mib - 256.0) < 1e-12

    # Traps:
    assert abs((2 * saved_bytes) / (1024**2) - 512.0) < 1e-12  # total sem tying ou FP32
    assert abs(saved_params / (1024**2) - 128.0) < 1e-12  # esqueceu * 2 bytes
    assert abs(saved_bytes / 1e6 - 268.435456) < 1e-5  # MB decimal em vez de MiB
    return float(saved_mib)


def verify_ex_02() -> float:
    """Ex. 2: Logits, cosseno e softmax em W_E 3x2 amarrada."""
    W_E = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    h = np.array([2.0, 0.0])

    logits = h @ W_E.T
    assert np.allclose(logits, [2.0, 0.0, 2.0])

    # Similaridades de cosseno
    cos_sims = np.array([
        np.dot(h, W_E[i]) / (np.linalg.norm(h) * np.linalg.norm(W_E[i]))
        for i in range(3)
    ])
    assert np.allclose(cos_sims, [1.0, 0.0, math.sqrt(2.0) / 2.0])

    # Softmax
    exps = np.exp(logits - np.max(logits))
    probs = exps / np.sum(exps)
    p2 = float(probs[2])
    assert abs(p2 - math.exp(2.0) / (2.0 * math.exp(2.0) + 1.0)) < 1e-12
    assert abs(p2 - 0.46831053) < 1e-6

    # Traps:
    # Trap 1: ignorou e^0 = 1 -> e^2 / (2 e^2) = 0.5
    assert abs(0.5 - 0.5) < 1e-12
    # Trap 2: softmax sobre cossenos [1, 0, sqrt(2)/2]
    exp_cos = np.exp(cos_sims)
    p2_cos = float(exp_cos[2] / np.sum(exp_cos))
    assert abs(p2_cos - 0.352937) < 1e-5
    # Trap 3: normalização linear 2 / (2 + 0 + 2) = 0.5 ou uniforme 1/3
    assert abs(1.0 / 3.0 - 0.333333) < 1e-5

    return round(p2, 4)


def verify_ex_03() -> float:
    """Ex. 3: Cadeia de variação de decaimento e explosão de gradientes em RNN."""
    # (a) 0.9^Delta < 0.01
    delta_real = math.log(0.01) / math.log(0.9)
    assert abs(delta_real - 43.70869) < 1e-4
    delta_a = math.ceil(delta_real)
    assert delta_a == 44
    assert 0.9**43 > 0.01
    assert 0.9**44 < 0.01
    assert abs(0.9**43 - 0.010775) < 1e-5
    assert abs(0.9**44 - 0.009698) < 1e-5

    # (b) 0.5^Delta < 0.01
    delta_b = math.ceil(math.log(0.01) / math.log(0.5))
    assert delta_b == 7
    assert 0.5**6 > 0.01 and 0.5**7 < 0.01
    assert abs(0.5**7 - 0.0078125) < 1e-9

    # (c) 1.1^44
    amp_c = 1.1**delta_a
    assert abs(amp_c - 66.264076) < 1e-4

    # (d) saturação de tanh'(a) = 1 - tanh(a)^2
    a_sat = 3.0
    tanh_prime_sat = 1.0 - math.tanh(a_sat) ** 2
    assert tanh_prime_sat < 0.01  # ~0.009866

    # Traps para (a):
    assert math.floor(delta_real) == 43  # truncou em vez de teto
    delta_10pct = math.ceil(math.log(0.1) / math.log(0.9))
    assert delta_10pct == 22  # confundiu 1% (0.01) com 10% (0.1)

    return float(delta_a)


def verify_ex_04() -> None:
    """Ex. 4: Contraexemplo F_0(x) = -x e condição suficiente ||J_l||_2 < 1."""
    d = 4
    I_d = np.eye(d)
    # Contraexemplo: J_0 = -I_d -> I_d + J_0 = 0
    J_0 = -I_d
    g_1 = np.array([1.0, -2.0, 0.5, 3.0])
    g_0 = g_1 @ (I_d + J_0)
    assert np.allclose(g_0, np.zeros(d))
    assert np.linalg.norm(g_1) > 0

    # Contraexemplo em PyTorch
    x0 = torch.tensor([1.0, 2.0, -1.0, 0.5], requires_grad=True)
    x1 = x0 + (-x0)
    loss = torch.dot(torch.tensor([1.0, -2.0, 0.5, 3.0]), x1)
    loss.backward()
    assert x0.grad is not None and torch.allclose(x0.grad, torch.zeros(d))

    # Condição suficiente ||J_l||_2 <= rho < 1 -> menor valor singular de I + J_l >= 1 - rho > 0
    rng = np.random.default_rng(123)
    rho = 0.3
    for _ in range(20):
        M = rng.standard_normal((d, d))
        M = (rho * 0.99 / np.linalg.norm(M, 2)) * M
        svals = np.linalg.svd(I_d + M, compute_uv=False)
        assert svals[-1] >= 1.0 - rho


def verify_ex_05() -> float:
    """Ex. 5 (interleaved cap01+cap02+cap03): Vocabulário BPE, memória W_E e perda por palavra."""
    d = 128
    V_A, fert_A = 512, 2.0
    V_B, fert_B = 4_096, 1.25

    # (a) Memória em KiB (BF16, weight tying -> apenas W_E)
    mem_A_kib = (V_A * d * 2) / 1024
    mem_B_kib = (V_B * d * 2) / 1024
    assert abs(mem_A_kib - 128.0) < 1e-12
    assert abs(mem_B_kib - 1024.0) < 1e-12

    # (b) Perda inicial uniforme por token (nats) e perplexidade
    loss_tok_A = math.log(V_A)
    loss_tok_B = math.log(V_B)
    assert abs(loss_tok_A - 6.2383246) < 1e-5
    assert abs(loss_tok_B - 8.3177662) < 1e-5
    assert abs(math.exp(loss_tok_A) - 512.0) < 1e-9
    assert abs(math.exp(loss_tok_B) - 4096.0) < 1e-9

    # (c) Perda inicial normalizada em nats por palavra
    loss_word_A = fert_A * loss_tok_A
    loss_word_B = fert_B * loss_tok_B
    assert abs(loss_word_A - 12.476649) < 1e-5
    assert abs(loss_word_B - 10.397208) < 1e-5
    assert loss_word_B < loss_word_A

    # Traps:
    assert abs(round(loss_word_A, 3) - 12.477) < 1e-9  # Variante A
    assert abs(round(loss_tok_B, 3) - 8.318) < 1e-9  # esqueceu fertilidade B
    assert abs(round(loss_tok_A, 3) - 6.238) < 1e-9  # esqueceu fertilidade A
    bits_word_B = fert_B * math.log2(V_B)
    assert abs(bits_word_B - 15.0) < 1e-9  # usou log2 (bits) em vez de ln (nats)

    return round(loss_word_B, 3)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap03.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_section_1_embeddings_and_tying()
    chk_tying = verify_checkpoint_tying()
    verify_section_2_rnn_jacobians()
    verify_section_3_residual_gradient()
    verify_worked_example()
    verify_codewalk_logic()
    ex01_mib = verify_ex_01()
    ex02_p2 = verify_ex_02()
    ex03_delta = verify_ex_03()
    verify_ex_04()
    ex05_nats = verify_ex_05()

    validate_env_numeric_checks({
        "cap03-chk-weight-tying-grad": chk_tying,
        "cap03-ex-01": ex01_mib,
        "cap03-ex-02": ex02_p2,
        "cap03-ex-03": ex03_delta,
        "cap03-ex-05": ex05_nats,
    })
    print("cap03_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
