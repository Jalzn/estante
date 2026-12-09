from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def log_softmax_stable(logits: np.ndarray) -> np.ndarray:
    """Log-softmax numericamente estavel via deslocamento pelo maximo."""
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def kl_divergence(p: np.ndarray, q: np.ndarray, base: float = math.e) -> float:
    """Calcula D_KL(P || Q) na base especificada (nats por padrao)."""
    mask = p > 0.0
    if np.any(q[mask] <= 0.0):
        return math.inf
    ratio = p[mask] / q[mask]
    return float(np.sum(p[mask] * (np.log(ratio) / math.log(base))))


def verify_opening_and_scales() -> None:
    """Valida a fratura da abertura, underflow e escalas do Lumen-Nano/7B."""
    # Fratura da abertura: 1000 bytes, Equipe A (T=400, PPL=14) vs Equipe B (T=280, PPL=28)
    n_bytes = 1000
    t_a, ppl_a = 400, 14.0
    t_b, ppl_b = 280, 28.0
    s_a = t_a * math.log(ppl_a)
    s_b = t_b * math.log(ppl_b)
    bpb_a = s_a / (n_bytes * math.log(2.0))
    bpb_b = s_b / (n_bytes * math.log(2.0))

    assert math.isclose(s_a, 1055.622932, abs_tol=1e-4)
    assert math.isclose(s_b, 933.017265, abs_tol=1e-4)
    assert math.isclose(bpb_a, 1.522942, abs_tol=1e-4)
    assert math.isclose(bpb_b, 1.346059, abs_tol=1e-4)
    assert bpb_b < bpb_a

    # Razao de probabilidades conjuntas: exp(S_A - S_B) ~ 1.77e53
    log10_ratio = (s_a - s_b) / math.log(10.0)
    assert math.isclose(s_a - s_b, 122.605667, abs_tol=1e-4)
    assert math.isclose(10.0**log10_ratio, 1.77e53, rel_tol=0.05)

    # Combinacoes de 20 tokens no Lumen-Nano (|V| = 512)
    combos_20 = 512**20
    assert combos_20 == 2**180
    assert math.isclose(float(combos_20), 1.532495540865889e54, rel_tol=1e-6)

    # Underflow em float64 para 0.1^400
    assert 0.1**400 == 0.0
    assert math.isclose(np.finfo(np.float64).tiny, 2.2250738585072014e-308, rel_tol=1e-6)

    # Perdas uniformes para Lumen-Nano e Lumen-7B
    assert math.isclose(math.log(512), 6.238324625, abs_tol=1e-6)
    assert math.isclose(math.log2(512), 9.0, abs_tol=1e-12)
    assert math.isclose(math.log(32768), 10.397207708, abs_tol=1e-6)
    assert math.isclose(math.log2(32768), 15.0, abs_tol=1e-12)

    # Invariancia de log_softmax_stable em z = [1000, 1000, 1000, 1000]
    z_huge = np.full((1, 4), 1000.0, dtype=np.float64)
    lp_huge = log_softmax_stable(z_huge)
    assert np.allclose(lp_huge, -math.log(4.0), atol=1e-12)


def verify_chk_kl() -> float:
    """Valida cap01-chk-kl-assimetria: P=(0.5, 0.5, 0), Q=(0.25, 0.5, 0.25)."""
    p = np.array([0.5, 0.5, 0.0], dtype=np.float64)
    q = np.array([0.25, 0.5, 0.25], dtype=np.float64)

    h2_p = float(-np.sum(p[p > 0] * np.log2(p[p > 0])))
    h2_pq = float(-np.sum(p[p > 0] * np.log2(q[p > 0])))
    d_kl_bits = kl_divergence(p, q, base=2.0)
    d_kl_nats = kl_divergence(p, q, base=math.e)
    d_kl_rev = kl_divergence(q, p, base=2.0)

    assert math.isclose(h2_p, 1.0, abs_tol=1e-12)
    assert math.isclose(h2_pq, 1.5, abs_tol=1e-12)
    assert math.isclose(d_kl_bits, 0.5, abs_tol=1e-12)
    assert math.isclose(h2_pq - h2_p, d_kl_bits, abs_tol=1e-12)
    assert math.isclose(d_kl_nats, 0.5 * math.log(2.0), abs_tol=1e-12)
    assert math.isinf(d_kl_rev)

    # Traps: 1.5 (entropia cruzada), 1.0 (entropia de P), 0.346574 (nats)
    assert math.isclose(h2_pq, 1.5, abs_tol=1e-12)
    assert math.isclose(h2_p, 1.0, abs_tol=1e-12)
    assert math.isclose(d_kl_nats, 0.34657359, abs_tol=1e-6)
    return d_kl_bits


def verify_worked_example() -> None:
    """Valida cap01-we-logsumexp-bpb e o codewalk cap01-code-nll-ppl-bpb."""
    logits_a = np.array(
        [
            [1002.0, 1000.0, 1000.0, 1000.0],
            [1.0, 2.5, 0.5, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.2, 1.0, 3.0, 0.2],
        ],
        dtype=np.float64,
    )
    targets_a = np.array([0, 1, 2, 2], dtype=np.int64)
    n_bytes = 12

    log_probs = log_softmax_stable(logits_a)
    nll_steps = -log_probs[np.arange(4), targets_a]
    assert math.isclose(float(nll_steps[0]), math.log(1.0 + 3.0 * math.exp(-2.0)), rel_tol=1e-12)
    assert math.isclose(float(nll_steps[0]), 0.340753, abs_tol=1e-4)
    assert math.isclose(float(nll_steps[1]), 0.365025, abs_tol=1e-4)
    assert math.isclose(float(nll_steps[2]), math.log(4.0), rel_tol=1e-12)
    assert math.isclose(float(nll_steps[3]), 0.228692, abs_tol=1e-4)

    total_nll_a = float(np.sum(nll_steps))
    mean_nll_a = total_nll_a / 4.0
    ppl_a = math.exp(mean_nll_a)
    bpb_a = total_nll_a / (n_bytes * math.log(2.0))

    assert math.isclose(total_nll_a, 2.320765, abs_tol=1e-4)
    assert math.isclose(mean_nll_a, 0.580191, abs_tol=1e-4)
    assert math.isclose(ppl_a, 1.786380, abs_tol=1e-4)
    assert math.isclose(bpb_a, 0.279012, abs_tol=1e-4)

    # Paridade com PyTorch
    ref_nll = float(F.cross_entropy(torch.tensor(logits_a), torch.tensor(targets_a)))
    assert math.isclose(mean_nll_a, ref_nll, rel_tol=1e-12, abs_tol=1e-12)

    # Modelo B no passo faded (T_B = 3, L_B = 0.72 nats/token)
    mean_nll_b = 0.72
    total_nll_b = 3.0 * mean_nll_b
    ppl_b = math.exp(mean_nll_b)
    bpb_b = total_nll_b / (n_bytes * math.log(2.0))
    prob_ratio_b_over_a = math.exp(total_nll_a - total_nll_b)

    assert math.isclose(total_nll_b, 2.16, abs_tol=1e-12)
    assert math.isclose(ppl_b, 2.054433, abs_tol=1e-4)
    assert math.isclose(bpb_b, 0.259685, abs_tol=1e-4)
    assert math.isclose(prob_ratio_b_over_a, 1.174409, abs_tol=1e-4)
    assert ppl_b > ppl_a and bpb_b < bpb_a

    # Pitfall: H_2 = 3 bits => 2^3 = 8 vs e^3 ~ 20.0855
    assert math.isclose(2.0**3.0, 8.0, abs_tol=1e-12)
    assert math.isclose(math.exp(3.0), 20.085537, abs_tol=1e-4)


def verify_chart_ngram_explosion() -> None:
    """Valida todos os pontos de cap01-chart-explosao-ngram."""
    nano_expected = [512, 262144, 134217728, 68719476736, 35184372088832]
    b7_expected = [
        32768,
        1073741824,
        35184372088832,
        1152921504606846976,
        37778931862957161709568,
    ]
    for n in range(1, 6):
        assert 512**n == nano_expected[n - 1]
        assert 32768**n == b7_expected[n - 1]

    # Cobertura de um corpus de 10^13 tokens em 4-gramas do Lumen-7B (< 0.001%)
    coverage_4gram = 1e13 / float(32768**4)
    assert coverage_4gram < 1e-5
    assert (1.0 - coverage_4gram) > 0.99999


def verify_chk_ngram() -> float:
    """Valida cap01-chk-ngram-esparsidade: contexto inedito em |V|=512."""
    vocab_size = 512
    for alpha in (0.1, 1.0, 5.0):
        prob = alpha / (0.0 + alpha * vocab_size)
        assert math.isclose(prob, 1.0 / vocab_size, rel_tol=1e-12)
        ppl_local = math.exp(-math.log(prob))
        assert math.isclose(ppl_local, float(vocab_size), rel_tol=1e-12)
    return float(vocab_size)


def verify_ex_01() -> float:
    """Valida cap01-ex-01: probs = (0.5, 0.25, 0.125)."""
    probs = np.array([0.5, 0.25, 0.125], dtype=np.float64)
    joint = float(np.prod(probs))
    h2 = float(-np.mean(np.log2(probs)))
    nll = float(-np.mean(np.log(probs)))
    ppl = math.exp(nll)

    assert math.isclose(joint, 1.0 / 64.0, abs_tol=1e-12)
    assert math.isclose(h2, 2.0, abs_tol=1e-12)
    assert math.isclose(nll, 2.0 * math.log(2.0), abs_tol=1e-12)
    assert math.isclose(ppl, 4.0, abs_tol=1e-12)
    assert math.isclose(2.0**h2, ppl, abs_tol=1e-12)
    assert math.isclose(joint ** (-1.0 / 3.0), ppl, abs_tol=1e-12)

    # Traps: soma de bits (6), 1/joint (64), exp(H_2) (~7.389)
    assert math.isclose(float(-np.sum(np.log2(probs))), 6.0, abs_tol=1e-12)
    assert math.isclose(1.0 / joint, 64.0, abs_tol=1e-12)
    assert math.isclose(math.exp(h2), 7.389056, abs_tol=1e-4)
    return ppl


def verify_ex_02() -> float:
    """Valida cap01-ex-02: auditoria BPB entre modelo X e modelo Y."""
    n_bytes = 1200.0
    t_x, ppl_x = 480.0, 16.0
    t_y, ppl_y = 300.0, 32.0

    h2_x = math.log2(ppl_x)
    h2_y = math.log2(ppl_y)
    total_bits_x = t_x * h2_x
    total_bits_y = t_y * h2_y
    bpb_x = total_bits_x / n_bytes
    bpb_y = total_bits_y / n_bytes

    assert math.isclose(h2_x, 4.0, abs_tol=1e-12)
    assert math.isclose(h2_y, 5.0, abs_tol=1e-12)
    assert math.isclose(total_bits_x, 1920.0, abs_tol=1e-12)
    assert math.isclose(total_bits_y, 1500.0, abs_tol=1e-12)
    assert math.isclose(bpb_x, 1.6, abs_tol=1e-12)
    assert math.isclose(bpb_y, 1.25, abs_tol=1e-12)
    assert math.isclose(bpb_x - bpb_y, 0.35, abs_tol=1e-12)
    assert math.isclose(total_bits_x - total_bits_y, 420.0, abs_tol=1e-12)

    # Traps: bpb_x (1.6), nats/byte (1.25 * ln 2 ~ 0.866434), bits/token (5.0)
    assert math.isclose(bpb_y * math.log(2.0), 0.8664339757, abs_tol=1e-6)
    return bpb_y


def verify_ex_03() -> None:
    """Valida cap01-ex-03: gradiente da entropia cruzada via autograd PyTorch."""
    z = torch.tensor([100.0, 100.0, 100.0, 100.0], dtype=torch.float64, requires_grad=True)
    target = torch.tensor(1, dtype=torch.long)  # y=2 em indexacao 1-based -> indice 1
    loss = F.cross_entropy(z.unsqueeze(0), target.unsqueeze(0))
    loss.backward()

    assert z.grad is not None
    expected_grad = np.array([0.25, -0.75, 0.25, 0.25], dtype=np.float64)
    assert np.allclose(z.grad.detach().numpy(), expected_grad, atol=1e-12)
    assert math.isclose(float(z.grad.sum().item()), 0.0, abs_tol=1e-12)

    # Teste adicional com vetor arbitrario nao uniforme
    z2 = torch.tensor([1.3, -0.7, 2.4, 0.1, -1.2], dtype=torch.float64, requires_grad=True)
    target2 = torch.tensor(2, dtype=torch.long)
    loss2 = F.cross_entropy(z2.unsqueeze(0), target2.unsqueeze(0))
    loss2.backward()
    q2 = torch.softmax(z2.detach(), dim=0)
    e_y = torch.zeros_like(q2)
    e_y[target2] = 1.0
    assert z2.grad is not None
    assert torch.allclose(z2.grad, q2 - e_y, atol=1e-12)
    assert math.isclose(float(z2.grad.sum().item()), 0.0, abs_tol=1e-12)


def verify_ex_04() -> None:
    """Valida cap01-ex-04: contraexemplo para simetria e desigualdade triangular da KL."""
    p = np.array([0.9, 0.1], dtype=np.float64)
    q = np.array([0.5, 0.5], dtype=np.float64)
    r = np.array([0.1, 0.9], dtype=np.float64)

    kl_pq = kl_divergence(p, q)
    kl_qp = kl_divergence(q, p)
    kl_qr = kl_divergence(q, r)
    kl_pr = kl_divergence(p, r)

    assert math.isclose(kl_pq, 0.368064, abs_tol=1e-4)
    assert math.isclose(kl_qp, 0.510826, abs_tol=1e-4)
    assert math.isclose(kl_qr, kl_qp, abs_tol=1e-12)
    assert math.isclose(kl_pr, 0.8 * math.log(9.0), rel_tol=1e-12)
    assert math.isclose(kl_pr, 1.757780, abs_tol=1e-4)

    # Violacoes explicitas
    assert not math.isclose(kl_pq, kl_qp, abs_tol=1e-3)
    assert kl_pr > kl_pq + kl_qr
    assert math.isclose(kl_pq + kl_qr, 0.878890, abs_tol=1e-4)

    # Sanity check em bits
    assert math.isclose(kl_pr / math.log(2.0), 2.535940, abs_tol=1e-3)
    assert math.isclose((kl_pq + kl_qr) / math.log(2.0), 1.267970, abs_tol=1e-3)


def verify_ex_05() -> float:
    """Valida cap01-ex-05: teto de entropia e memoria de tabelas de n-gramas."""
    # (a) Teste numerico do teto H(P) <= ln(|V|)
    rng = np.random.default_rng(42)
    for v_size in (4, 16, 512):
        raw = rng.random(v_size)
        p = raw / np.sum(raw)
        h_p = float(-np.sum(p * np.log(p)))
        u = np.full(v_size, 1.0 / v_size)
        assert math.isclose(h_p + kl_divergence(p, u), math.log(v_size), rel_tol=1e-12)
        assert 0.0 <= h_p <= math.log(v_size) + 1e-12

    # (b) Lumen-Nano 4-gram em float32 (GiB)
    nano_4gram_bytes = (512**4) * 4
    nano_4gram_gib = nano_4gram_bytes / float(2**30)
    assert nano_4gram_bytes == 2**38
    assert math.isclose(nano_4gram_gib, 256.0, abs_tol=1e-12)

    # (c) Lumen-7B 3-gram em float32 (TiB)
    b7_3gram_bytes = (32768**3) * 4
    b7_3gram_tib = b7_3gram_bytes / float(2**40)
    assert b7_3gram_bytes == 2**47
    assert math.isclose(b7_3gram_tib, 128.0, abs_tol=1e-12)

    # Traps de (b): sem *4 (64), float64 (512), GB decimal (~274.88)
    assert math.isclose((512**4) / float(2**30), 64.0, abs_tol=1e-12)
    assert math.isclose((512**4) * 8 / float(2**30), 512.0, abs_tol=1e-12)
    assert math.isclose(nano_4gram_bytes / 1e9, 274.877906944, abs_tol=1e-4)

    # Sanity check: |V| - 1 parametros livres por contexto
    nano_free_gib = ((512**3) * 511 * 4) / float(2**30)
    assert math.isclose(nano_free_gib, 255.5, abs_tol=1e-12)
    return nano_4gram_gib


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Confere todos os numeric_check injetados via ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed: Any = json.loads(raw)
    if isinstance(parsed, dict):
        items = [{"blockId": k, **v} for k, v in parsed.items() if isinstance(v, dict)]
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("Formato inesperado em ESTANTE_NUMERIC_CHECKS_JSON")

    for item in items:
        bid = item.get("blockId") or item.get("id")
        if bid in computed_by_block_id:
            expected = float(item["expected"])
            tol = float(item.get("tol_abs") or 1e-9)
            assert abs(computed_by_block_id[bid] - expected) <= max(tol, 1e-9), (
                f"Divergencia em {bid}: calculado={computed_by_block_id[bid]} vs expected={expected}"
            )


def main() -> None:
    verify_opening_and_scales()
    chk_kl = verify_chk_kl()
    verify_worked_example()
    verify_chart_ngram_explosion()
    chk_ngram = verify_chk_ngram()
    ex01_ppl = verify_ex_01()
    ex02_bpb = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    ex05_gib = verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap01-chk-kl-assimetria": chk_kl,
            "cap01-chk-ngram-esparsidade": chk_ngram,
            "cap01-ex-01": ex01_ppl,
            "cap01-ex-02": ex02_bpb,
            "cap01-ex-05": ex05_gib,
        }
    )
    print("cap01_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
