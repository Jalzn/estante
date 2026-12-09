from __future__ import annotations

import json
import math
import os
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F


def log_softmax_stable(logits: np.ndarray) -> np.ndarray:
    """Log-softmax numericamente estável via deslocamento pelo máximo."""
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def verify_ex_01() -> float:
    """Ex 1: log-sum-exp, bytes UTF-8 de 'coração', NLL, PPL e BPB."""
    word = "coração"
    n_bytes = len(word.encode("utf-8"))
    assert n_bytes == 9  # c(1)+o(1)+r(1)+a(1)+ç(2)+ã(2)+o(1)

    logits = np.array(
        [
            [800.0, 800.0, 800.0, 800.0],
            [100.0, 100.0 + math.log(3.0), 100.0, 100.0],
            [-800.0, -800.0 + math.log(2.0), -800.0 + math.log(4.0), -800.0],
        ],
        dtype=np.float64,
    )
    targets = np.array([0, 1, 0], dtype=np.int64)

    log_probs = log_softmax_stable(logits)
    token_nll = -log_probs[np.arange(3), targets]
    expected_nlls = np.array([2.0 * math.log(2.0), math.log(2.0), 3.0 * math.log(2.0)])
    assert np.allclose(token_nll, expected_nlls, atol=1e-12)

    # Confirma paridade com PyTorch
    torch_nll = float(F.cross_entropy(torch.tensor(logits), torch.tensor(targets)))
    mean_nll = float(np.mean(token_nll))
    assert math.isclose(mean_nll, 2.0 * math.log(2.0), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(mean_nll, torch_nll, rel_tol=1e-12, abs_tol=1e-12)

    ppl = math.exp(mean_nll)
    assert math.isclose(ppl, 4.0, rel_tol=1e-12, abs_tol=1e-12)

    total_bits = float(np.sum(token_nll)) / math.log(2.0)
    assert math.isclose(total_bits, 6.0, rel_tol=1e-12, abs_tol=1e-12)

    bpb = total_bits / n_bytes
    assert math.isclose(bpb, 2.0 / 3.0, rel_tol=1e-12, abs_tol=1e-12)
    bpb_rounded = round(bpb, 4)
    assert math.isclose(bpb_rounded, 0.6667, abs_tol=1e-12)

    # Traps para BPB = 0.6667:
    # Trap 1: contar 7 caracteres em vez de 9 bytes UTF-8
    assert math.isclose(total_bits / len(word), 6.0 / 7.0, rel_tol=1e-12)
    assert math.isclose(round(total_bits / len(word), 4), 0.8571, abs_tol=1e-12)
    # Trap 2: informar nats/byte em vez de bits/byte
    nats_per_byte = float(np.sum(token_nll)) / n_bytes
    assert math.isclose(round(nats_per_byte, 4), 0.4621, abs_tol=1e-12)
    # Trap 3: informar H2 = 2.0 bits/token sem dividir por R = 3 bytes/token
    assert math.isclose(total_bits / 3.0, 2.0, abs_tol=1e-12)
    # Trap 4: informar PPL = 4.0
    assert math.isclose(ppl, 4.0, abs_tol=1e-12)

    return bpb_rounded


def verify_ex_02() -> float:
    """Ex 2: variação de |V|, fusões K, memória BF16 com/sem weight tying e ganho de janela."""
    d = 128
    base_bytes = 256
    specials = 4
    bytes_per_param = 2  # BF16
    kib = 1024

    # (a) |V| = 512
    v_a = 512
    k_a = v_a - base_bytes - specials
    mem_a_untied_kib = (2 * v_a * d * bytes_per_param) / kib
    assert k_a == 252
    assert math.isclose(mem_a_untied_kib, 256.0, abs_tol=1e-12)

    # (b) |V| = 1024
    v_b = 1024
    k_b = v_b - base_bytes - specials
    delta_k_ab = k_b - k_a
    mem_b_untied_kib = (2 * v_b * d * bytes_per_param) / kib
    assert k_b == 764
    assert delta_k_ab == 512
    assert math.isclose(mem_b_untied_kib, 512.0, abs_tol=1e-12)

    # (c) |V| = 2048, economia com weight tying
    v_c = 2048
    k_c = v_c - base_bytes - specials
    mem_c_untied_kib = (2 * v_c * d * bytes_per_param) / kib
    mem_c_tied_kib = (v_c * d * bytes_per_param) / kib
    saved_c_kib = mem_c_untied_kib - mem_c_tied_kib
    assert k_c == 1788
    assert math.isclose(mem_c_untied_kib, 1024.0, abs_tol=1e-12)
    assert math.isclose(saved_c_kib, 512.0, abs_tol=1e-12)

    # (d) Janela T_max = 512, fertilidade 2.0 -> 1.6
    t_max = 512
    words_before = t_max / 2.0
    words_after = t_max / 1.6
    gain_pct = ((words_after - words_before) / words_before) * 100.0
    assert math.isclose(words_before, 256.0, abs_tol=1e-12)
    assert math.isclose(words_after, 320.0, abs_tol=1e-12)
    assert math.isclose(gain_pct, 25.0, abs_tol=1e-12)

    # Traps para economia = 512 KiB:
    assert math.isclose(mem_c_untied_kib, 1024.0, abs_tol=1e-12)  # total sem tying
    assert math.isclose((v_c * d) / kib, 256.0, abs_tol=1e-12)  # esqueceu 2 bytes BF16
    assert math.isclose((v_c * d * bytes_per_param) / 1000.0, 524.288, abs_tol=1e-9)  # KB decimal
    assert math.isclose(((v_c - v_a) * d * bytes_per_param) / kib, 384.0, abs_tol=1e-12)  # delta 2048-512

    return saved_c_kib


def verify_ex_03() -> float:
    """Ex 3: unembedding amarrado W_U = W_E^T, softmax em T=2 passos e PPL exata = 1.875."""
    W_E = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
        ],
        dtype=np.float64,
    )
    W_U = W_E.T
    h1 = np.array([math.log(2.0), 0.0])
    h2 = np.array([0.0, math.log(4.0)])

    z1 = h1 @ W_U
    z2 = h2 @ W_U
    assert np.allclose(z1, [math.log(2.0), 0.0, -math.log(2.0), 0.0])
    assert np.allclose(z2, [0.0, math.log(4.0), 0.0, -math.log(4.0)])

    # Cossenos de h1 com as linhas de W_E
    cos_h1 = (W_E @ h1) / (np.linalg.norm(W_E, axis=1) * np.linalg.norm(h1))
    assert np.allclose(cos_h1, [1.0, 0.0, -1.0, 0.0])

    # Softmax e probabilidades
    logits = np.vstack([z1, z2])
    targets = np.array([0, 1], dtype=np.int64)
    log_probs = log_softmax_stable(logits)
    probs = np.exp(log_probs)

    assert math.isclose(probs[0, 0], 4.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(probs[1, 1], 16.0 / 25.0, rel_tol=1e-12)

    nll1 = -log_probs[0, 0]
    nll2 = -log_probs[1, 1]
    assert math.isclose(nll1, math.log(9.0 / 4.0), rel_tol=1e-12)
    assert math.isclose(nll2, math.log(25.0 / 16.0), rel_tol=1e-12)

    mean_nll = 0.5 * (nll1 + nll2)
    assert math.isclose(mean_nll, math.log(15.0 / 8.0), rel_tol=1e-12)
    torch_nll = float(F.cross_entropy(torch.tensor(logits), torch.tensor(targets)))
    assert math.isclose(mean_nll, torch_nll, rel_tol=1e-12)

    ppl = math.exp(mean_nll)
    assert math.isclose(ppl, 1.875, rel_tol=1e-12)

    # Traps para PPL = 1.875:
    # Trap 1: média aritmética das perplexidades locais (9/4 + 25/16)/2 = 61/32 = 1.90625
    assert math.isclose(0.5 * (9.0 / 4.0 + 25.0 / 16.0), 1.90625, rel_tol=1e-12)
    # Trap 2: esquecer divisão por T=2 (exp(nll1 + nll2) = 225/64 = 3.515625)
    assert math.isclose(math.exp(nll1 + nll2), 3.515625, rel_tol=1e-12)
    # Trap 3: informar NLL em nats (0.6286) sem exponenciar
    assert math.isclose(round(mean_nll, 4), 0.6286, abs_tol=1e-12)
    # Trap 4: usar base 2 sobre nats (2 ** mean_nll = 1.5461)
    assert math.isclose(round(2.0 ** mean_nll, 4), 1.5461, abs_tol=1e-12)

    return ppl


def verify_ex_04() -> None:
    """Ex 4: rastreamento manual de 3 fusões BPE, codificação de 'mapas' e confronto WordPiece."""
    corpus: list[tuple[list[str], int]] = [
        (list("mapa"), 4),
        (list("papa"), 3),
        (list("capa"), 2),
        (list("chapa"), 2),
    ]

    def pair_counts(items: list[tuple[list[str], int]]) -> Counter[tuple[str, str]]:
        c: Counter[tuple[str, str]] = Counter()
        for seq, freq in items:
            for a, b in zip(seq, seq[1:]):
                c[(a, b)] += freq
        return c

    def apply_merge(seq: list[str], pair: tuple[str, str], merged: str) -> list[str]:
        out: list[str] = []
        i = 0
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                out.append(merged)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return out

    sym_counts: Counter[str] = Counter()
    for seq, freq in corpus:
        for ch in seq:
            sym_counts[ch] += freq
    assert dict(sym_counts) == {"a": 22, "p": 14, "m": 4, "c": 4, "h": 2}

    c0 = pair_counts(corpus)
    assert c0[("p", "a")] == 14
    assert c0[("a", "p")] == 11
    assert c0[("m", "a")] == 4
    assert c0[("c", "a")] == 2
    assert c0[("c", "h")] == 2
    assert c0[("h", "a")] == 2

    # WordPiece passo 1
    wp = {p: cnt / (sym_counts[p[0]] * sym_counts[p[1]]) for p, cnt in c0.items()}
    best_wp = max(wp, key=lambda p: wp[p])
    assert best_wp == ("c", "h")
    assert math.isclose(wp[("c", "h")], 0.25, abs_tol=1e-12)
    assert math.isclose(wp[("p", "a")], 1.0 / 22.0, abs_tol=1e-12)
    # Confirma vencedor estritamente único
    second_wp = sorted(wp.values(), reverse=True)[1]
    assert wp[best_wp] > 5.0 * second_wp

    # 3 fusões BPE (vencedor único em cada passo!)
    items = [(list(seq), freq) for seq, freq in corpus]
    merges: list[tuple[tuple[str, str], str]] = []
    expected_steps = [
        (("p", "a"), "pa", 14),
        (("a", "pa"), "apa", 8),
        (("m", "apa"), "mapa", 4),
    ]
    for exp_pair, exp_tok, exp_cnt in expected_steps:
        counts = pair_counts(items)
        top_two = counts.most_common(2)
        assert top_two[0] == (exp_pair, exp_cnt)
        assert top_two[0][1] > top_two[1][1]  # sem empate!
        merges.append((exp_pair, exp_tok))
        items = [(apply_merge(seq, exp_pair, exp_tok), freq) for seq, freq in items]

    # Codificar 'mapas' e 'chapas' por ordem de merge rank
    def encode(word: str) -> list[str]:
        seq = list(word)
        rank_map = {pair: (idx, tok) for idx, (pair, tok) in enumerate(merges)}
        while len(seq) >= 2:
            pairs = list(zip(seq, seq[1:]))
            candidates = [(rank_map[p][0], p, rank_map[p][1]) for p in pairs if p in rank_map]
            if not candidates:
                break
            _, best_pair, tok = min(candidates, key=lambda t: t[0])
            seq = apply_merge(seq, best_pair, tok)
        return seq

    assert encode("mapas") == ["mapa", "s"]
    assert encode("chapas") == ["c", "h", "apa", "s"]


def verify_ex_05() -> None:
    """Ex 5: contraexemplo para claim_eval sobre expansão de |V|, L_token, PPL e BPB."""
    b_bytes = 24_000
    t1, t2 = 8_000, 5_000
    r1, r2 = b_bytes / t1, b_bytes / t2
    assert math.isclose(r1, 3.0, abs_tol=1e-12)
    assert math.isclose(r2, 4.8, abs_tol=1e-12)

    l1 = 3.0 * math.log(2.0)
    l2 = 4.32 * math.log(2.0)
    ppl1 = math.exp(l1)
    ppl2 = math.exp(l2)
    bpb1 = l1 / (r1 * math.log(2.0))
    bpb2 = l2 / (r2 * math.log(2.0))

    assert math.isclose(ppl1, 8.0, rel_tol=1e-12)
    assert math.isclose(round(ppl2, 2), 19.97, abs_tol=1e-12)
    assert math.isclose(bpb1, 1.0, rel_tol=1e-12)
    assert math.isclose(bpb2, 0.9, rel_tol=1e-12)

    # Modelo 2 tem L2 > L1 e PPL2 > PPL1, mas BPB2 < BPB1 (2400 bits a menos!)
    assert l2 > l1 and ppl2 > ppl1 and bpb2 < bpb1
    bits1 = b_bytes * bpb1
    bits2 = b_bytes * bpb2
    assert math.isclose(bits1 - bits2, 2400.0, abs_tol=1e-9)
    # Condição exata: L2 < L1 <=> BPB2/BPB1 < R1/R2
    assert (bpb2 / bpb1) > (r1 / r2)  # 0.9 > 0.625 => L2 > L1


def verify_ex_06() -> float:
    """Ex 6: Viterbi no Unigram LM para 'solar', BPB ótimo e delta_L após poda de 'sol'."""
    vocab = {
        "sol": 0.28,
        "ar": 0.25,
        "so": 0.14,
        "lar": 0.20,
        "s": 0.03,
        "o": 0.03,
        "l": 0.03,
        "a": 0.02,
        "r": 0.02,
    }
    assert math.isclose(sum(vocab.values()), 1.0, abs_tol=1e-12)

    def viterbi(word: str, probs: dict[str, float]) -> tuple[float, list[str]]:
        n = len(word)
        dp = [0.0] * (n + 1)
        back: list[tuple[int, str] | None] = [None] * (n + 1)
        dp[0] = 1.0
        for j in range(1, n + 1):
            for i in range(j):
                sub = word[i:j]
                if sub in probs and dp[i] * probs[sub] > dp[j]:
                    dp[j] = dp[i] * probs[sub]
                    back[j] = (i, sub)
        tokens: list[str] = []
        idx = n
        while idx > 0:
            prev = back[idx]
            assert prev is not None
            tokens.append(prev[1])
            idx = prev[0]
        tokens.reverse()
        return dp[n], tokens

    word = "solar"
    p_before, seg_before = viterbi(word, vocab)
    assert seg_before == ["sol", "ar"]
    assert math.isclose(p_before, 0.07, rel_tol=1e-12)

    bpb_before = (-math.log2(p_before)) / len(word.encode("utf-8"))
    assert math.isclose(round(bpb_before, 4), 0.7673, abs_tol=1e-12)

    pruned_vocab = {k: v for k, v in vocab.items() if k != "sol"}
    p_after, seg_after = viterbi(word, pruned_vocab)
    assert seg_after == ["so", "lar"]
    assert math.isclose(p_after, 0.028, rel_tol=1e-12)

    delta_l = (-math.log(p_after)) - (-math.log(p_before))
    assert math.isclose(delta_l, math.log(2.5), rel_tol=1e-12)
    delta_l_rounded = round(delta_l, 4)
    assert math.isclose(delta_l_rounded, 0.9163, abs_tol=1e-12)

    # Traps para delta_L = 0.9163 nats:
    assert math.isclose(round(math.log2(2.5), 4), 1.3219, abs_tol=1e-12)  # em bits
    assert math.isclose(round(p_before - p_after, 4), 0.042, abs_tol=1e-12)  # diff prob
    assert math.isclose(-delta_l_rounded, -0.9163, abs_tol=1e-12)  # sinal invertido
    assert math.isclose(round(bpb_before, 4), 0.7673, abs_tol=1e-12)  # BPB em vez de delta_L

    return delta_l_rounded


def verify_ex_07() -> None:
    """Ex 7: verificação dos 3 contraexemplos de auditoria (critique)."""
    # (I) Base logarítmica trocada em H2 = 4.0 bits -> 2^4 = 16 vs e^4 = 54.598
    h2 = 4.0
    ppl_correct = 2.0 ** h2
    ppl_wrong = math.exp(h2)
    assert math.isclose(ppl_correct, 16.0, abs_tol=1e-12)
    assert math.isclose(round(ppl_wrong, 2), 54.60, abs_tol=1e-12)
    assert math.isclose(ppl_wrong / ppl_correct, 3.412384, rel_tol=1e-5)

    # (II) Codificador BPE left-to-right vs merge rank em 'sol'
    merges = {("o", "l"): (0, "ol"), ("s", "o"): (1, "so")}
    # BPE por menor rank em ['s', 'o', 'l']: ('o','l') rank 0 vence -> ['s', 'ol']
    seq_bpe = ["s", "o", "l"]
    pairs = list(zip(seq_bpe, seq_bpe[1:]))
    best = min((p for p in pairs if p in merges), key=lambda p: merges[p][0])
    assert best == ("o", "l")
    # Left-to-right pega ('s', 'o') primeiro -> ['so', 'l']
    first_ltr = next(p for p in pairs if p in merges)
    assert first_ltr == ("s", "o")
    assert "".join(["s", "ol"]) == "".join(["so", "l"]) == "sol"

    # (III) RNN ortogonal com tanh saturado em |a_k| = 2 por Delta = 10 passos
    a_val = 2.0
    tanh_prime = 1.0 - math.tanh(a_val) ** 2
    assert math.isclose(round(tanh_prime, 4), 0.0707, abs_tol=1e-12)
    factor_10 = tanh_prime ** 10
    assert factor_10 < 1e-11
    assert math.isclose(factor_10, 3.099e-12, rel_tol=1e-3)


def verify_ex_08() -> float:
    """Ex 8: parâmetros livres de trigrama vs RNN simples no Lumen-Nano."""
    v = 512
    d = 128

    # (a) Trigrama: |V|^2 (|V| - 1) vs |V|^3
    ngram_free = (v ** 2) * (v - 1)
    ngram_total = v ** 3
    assert ngram_free == 133_955_584
    assert ngram_total == 134_217_728

    # (b) RNN simples 1 camada com weight tying (W_E, W_h, W_x, b)
    rnn_we = v * d
    rnn_wh = d * d
    rnn_wx = d * d
    rnn_b = d
    rnn_total = rnn_we + rnn_wh + rnn_wx + rnn_b
    assert rnn_we == 65_536
    assert rnn_wh == 16_384
    assert rnn_wx == 16_384
    assert rnn_b == 128
    assert rnn_total == 98_432

    # (c) Razão de compressão e salto para n=4
    ratio = ngram_free / rnn_total
    assert math.isclose(round(ratio, 2), 1360.89, abs_tol=1e-12)
    fourgram_free = (v ** 3) * (v - 1)
    assert fourgram_free == ngram_free * v

    # Traps para rnn_total = 98432:
    assert rnn_total + rnn_we == 163_968  # sem weight tying
    assert rnn_total - rnn_b == 98_304  # sem viés b
    assert rnn_total - rnn_wx == 82_048  # omitiu W_x
    assert rnn_we == 65_536  # apenas W_E

    return float(rnn_total)


def verify_ex_09() -> None:
    """Ex 9: retropropagação exata na cabeça amarrada com camada residual via autograd."""
    torch.manual_seed(42)
    v_size, d_model = 5, 4
    u, y = 1, 3  # u != y

    W_E = torch.randn(v_size, d_model, dtype=torch.float64, requires_grad=True)
    A = torch.randn(d_model, d_model, dtype=torch.float64)
    bias = torch.randn(d_model, dtype=torch.float64)

    x0 = W_E[u : u + 1, :]  # (1, d)
    # F(x) = tanh(x @ A + bias)
    h = x0 + torch.tanh(x0 @ A + bias)
    h.retain_grad()
    logits = h @ W_E.T  # (1, |V|)
    loss = F.cross_entropy(logits, torch.tensor([y], dtype=torch.long))
    loss.backward()

    assert h.grad is not None and W_E.grad is not None

    # Cálculo analítico
    with torch.no_grad():
        q = torch.softmax(logits, dim=-1)  # (1, |V|)
        e_y = torch.zeros_like(q)
        e_y[0, y] = 1.0
        g_z = q - e_y  # (1, |V|)

        # (a) dL/dh = (q - e_y) W_E
        g_h_analytic = g_z @ W_E
        assert torch.allclose(h.grad, g_h_analytic, atol=1e-12)

        # Jacobiano J_{ij} = dF_i / dx_j de F(x) = tanh(x @ A + bias)
        # (x @ A)_i = sum_j x_j A_{ji} => dF_i / dx_j = tanh'(pre_i) * A_{ji}
        pre = (x0 @ A + bias).squeeze(0)
        tanh_p = 1.0 - torch.tanh(pre) ** 2
        J = torch.diag(tanh_p) @ A.T  # (d, d)

        # (b) Gradientes por linha de W_E
        for v_idx in range(v_size):
            if v_idx == y:
                expected_row = (q[0, y] - 1.0) * h.squeeze(0)
            elif v_idx == u:
                expected_row = q[0, u] * h.squeeze(0) + (
                    g_h_analytic @ (torch.eye(d_model, dtype=torch.float64) + J)
                ).squeeze(0)
            else:
                expected_row = q[0, v_idx] * h.squeeze(0)
            assert torch.allclose(W_E.grad[v_idx], expected_row, atol=1e-12)


def verify_ex_10() -> None:
    """Ex 10: invariância translacional (I) vs escalonamento multiplicativo (II) de W_U."""
    W_U = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    h = np.array([1.0, 0.0], dtype=np.float64)

    # (I) Translação de todas as colunas por c = [3, -2]^T
    c = np.array([[3.0], [-2.0]])
    W_U_shift = W_U + c @ np.ones((1, 2))
    q_orig = np.exp(log_softmax_stable(h @ W_U))
    q_shift = np.exp(log_softmax_stable(h @ W_U_shift))
    assert np.allclose(q_orig, q_shift, atol=1e-12)

    # (II) Escalonamento por alpha = 1 vs alpha = 3
    q_a1 = np.exp(log_softmax_stable(h @ W_U))
    q_a3 = np.exp(log_softmax_stable(h @ (3.0 * W_U)))
    h_a1 = float(-np.sum(q_a1 * np.log(q_a1)))
    h_a3 = float(-np.sum(q_a3 * np.log(q_a3)))

    assert math.isclose(round(float(q_a1[0]), 4), 0.7311, abs_tol=1e-12)
    assert math.isclose(round(float(q_a3[0]), 4), 0.9526, abs_tol=1e-12)
    assert math.isclose(round(h_a1, 4), 0.5822, abs_tol=1e-12)
    assert math.isclose(round(h_a3, 4), 0.1909, abs_tol=1e-12)
    assert not np.allclose(q_a1, q_a3)

    # Limites alpha -> 0+ e alpha -> +inf
    q_small = np.exp(log_softmax_stable(h @ (1e-6 * W_U)))
    h_small = float(-np.sum(q_small * np.log(q_small)))
    assert abs(h_small - math.log(2.0)) < 1e-10

    q_large = np.exp(log_softmax_stable(h @ (100.0 * W_U)))
    assert abs(float(q_large[0]) - 1.0) < 1e-12


def verify_ex_11() -> float:
    """Ex 11: cotas de gradiente residual com gamma constante vs gamma = 1/L em L = 32."""
    L = 32
    gamma_const = 0.10

    low_const = (1.0 - gamma_const) ** L
    high_const = (1.0 + gamma_const) ** L
    assert math.isclose(round(low_const, 4), 0.0343, abs_tol=1e-12)
    assert math.isclose(round(high_const, 4), 21.1138, abs_tol=1e-12)

    # L = 96 com gamma = 0.10 constante
    assert math.isclose((1.0 - gamma_const) ** 96, 4.048e-5, rel_tol=1e-2)
    assert math.isclose(round((1.0 + gamma_const) ** 96, 2), 9412.34, abs_tol=1e-2)

    # (c) gamma = 1/L em L = 32
    gamma_scaled = 1.0 / L
    low_scaled = (1.0 - gamma_scaled) ** L
    high_scaled = (1.0 + gamma_scaled) ** L
    assert math.isclose(round(low_scaled, 4), 0.3621, abs_tol=1e-12)
    high_scaled_rounded = round(high_scaled, 4)
    assert math.isclose(high_scaled_rounded, 2.6770, abs_tol=1e-12)
    assert high_scaled < math.e and low_scaled < math.exp(-1.0)

    # (d) Sem atalho com ||J_l||_2 = 1/32 por 32 camadas
    no_skip = (1.0 / 32.0) ** 32
    assert math.isclose(no_skip, 2.0 ** (-160), rel_tol=1e-12)

    # Traps para (1 + 1/32)^32 = 2.6770:
    assert math.isclose(round(math.e, 4), 2.7183, abs_tol=1e-12)
    assert math.isclose(round(high_const, 4), 21.1138, abs_tol=1e-12)
    assert math.isclose(round(low_scaled, 4), 0.3621, abs_tol=1e-12)
    assert math.isclose(1.0 + L * gamma_scaled, 2.0, abs_tol=1e-12)

    return high_scaled_rounded


def verify_ex_12() -> float:
    """Ex 12: orçamento integrado multilíngue no Lumen-7B (32k vs 131k, BF16, weight tying)."""
    d = 4096
    w_words = 40_000
    b_bytes = 250_000
    t_max = 4096

    v1, t1, l1 = 32_768, 80_000, 2.50
    v2, t2, l2 = 131_072, 62_500, 2.88

    # (a) Fertilidade, compressão e ganho de janela
    f1, r1 = t1 / w_words, b_bytes / t1
    f2, r2 = t2 / w_words, b_bytes / t2
    assert math.isclose(f1, 2.0, abs_tol=1e-12)
    assert math.isclose(r1, 3.125, abs_tol=1e-12)
    assert math.isclose(f2, 1.5625, abs_tol=1e-12)
    assert math.isclose(r2, 4.0, abs_tol=1e-12)

    words_win1 = t_max / f1
    words_win2 = t_max / f2
    gain_pct = ((words_win2 - words_win1) / words_win1) * 100.0
    assert math.isclose(words_win1, 2048.0, abs_tol=1e-12)
    assert math.isclose(words_win2, 2621.44, abs_tol=1e-9)
    assert math.isclose(gain_pct, 28.0, abs_tol=1e-12)

    # (b) PPL e BPB
    ppl1, ppl2 = math.exp(l1), math.exp(l2)
    bpb1 = l1 / (r1 * math.log(2.0))
    bpb2 = l2 / (r2 * math.log(2.0))
    assert math.isclose(round(ppl1, 4), 12.1825, abs_tol=1e-12)
    assert math.isclose(round(ppl2, 4), 17.8143, abs_tol=1e-12)
    assert math.isclose(round(bpb1, 4), 1.1542, abs_tol=1e-12)
    bpb2_rounded = round(bpb2, 4)
    assert math.isclose(bpb2_rounded, 1.0387, abs_tol=1e-12)

    saved_nats = b_bytes * (l1 / r1 - l2 / r2)
    saved_bits = saved_nats / math.log(2.0)
    assert math.isclose(saved_nats, 20_000.0, abs_tol=1e-9)
    assert math.isclose(round(saved_bits, 1), 28_853.9, abs_tol=0.1)

    # (c) Memória adicional em MiB (weight tying, BF16)
    delta_mem_mib = ((v2 - v1) * d * 2) / (1024 ** 2)
    assert math.isclose(delta_mem_mib, 768.0, abs_tol=1e-12)

    # (d) BPB inicial uniforme
    bpb_unif1 = math.log2(v1) / r1
    bpb_unif2 = math.log2(v2) / r2
    assert math.isclose(bpb_unif1, 4.80, abs_tol=1e-12)
    assert math.isclose(bpb_unif2, 4.25, abs_tol=1e-12)

    # Traps para BPB2 = 1.0387:
    assert math.isclose(round(bpb1, 4), 1.1542, abs_tol=1e-12)  # BPB1
    assert math.isclose(l2 / r2, 0.72, abs_tol=1e-12)  # nats/byte
    assert math.isclose(round(l2 / math.log(2.0), 4), 4.1550, abs_tol=1e-12)  # bits/token
    assert math.isclose(round((l2 / math.log(2.0)) / f2, 4), 2.6592, abs_tol=1e-12)  # /F2

    return bpb2_rounded


def verify_ex_13() -> None:
    """Ex 13: gargalo de posto da cabeça de saída (softmax bottleneck) em d=1, M=|V|=3."""
    P = np.array(
        [
            [0.5, 0.25, 0.25],
            [0.25, 0.5, 0.25],
            [0.25, 0.25, 0.5],
        ],
        dtype=np.float64,
    )
    assert np.allclose(P.sum(axis=1), np.ones(3))
    assert np.all(P > 0.0)

    A = np.log(P)
    expected_A = math.log(2.0) * np.eye(3) - 2.0 * math.log(2.0) * np.ones((3, 3))
    assert np.allclose(A, expected_A, atol=1e-12)
    assert np.linalg.matrix_rank(A) == 3

    # Para qualquer b em R^3, posto(A + b 1^T) >= 2 > d = 1
    for b_vec in [
        np.zeros((3, 1)),
        np.array([[2.0 * math.log(2.0)]] * 3),
        np.array([[1.0], [-3.0], [5.0]]),
    ]:
        Z_target = A + b_vec @ np.ones((1, 3))
        assert np.linalg.matrix_rank(Z_target) >= 2

    # Matriz de centralização C = I - (1/3) 1 1^T: AC = (ln 2) C tem posto 2 > d = 1
    C = np.eye(3) - np.ones((3, 3)) / 3.0
    AC = A @ C
    assert np.allclose(AC, math.log(2.0) * C, atol=1e-12)
    assert np.linalg.matrix_rank(AC) == 2

    # Checagem numérica: otimizando H (3x1) e W_U (1x3), KL nunca chega a zero
    torch.manual_seed(0)
    H_t = torch.randn(3, 1, dtype=torch.float64, requires_grad=True)
    W_t = torch.randn(1, 3, dtype=torch.float64, requires_grad=True)
    P_t = torch.tensor(P, dtype=torch.float64)
    opt = torch.optim.Adam([H_t, W_t], lr=0.1)
    for _ in range(400):
        opt.zero_grad()
        log_q = F.log_softmax(H_t @ W_t, dim=-1)
        kl = torch.sum(P_t * (torch.log(P_t) - log_q)) / 3.0
        kl.backward()
        opt.step()
    assert float(kl.item()) > 0.01  # estritamente positivo


def verify_ex_14() -> float:
    """Ex 14: síntese ponta a ponta da Parte I (UTF-8 -> BPE -> RNN vs residual -> PPL)."""
    w_words = 40
    b_bytes = 240
    fertility = 1.60

    # (a) T, R e distância máxima na RNN
    t_tokens = int(round(w_words * fertility))
    assert t_tokens == 64
    r_comp = b_bytes / t_tokens
    assert math.isclose(r_comp, 3.75, abs_tol=1e-12)
    delta_max = t_tokens - 1
    assert delta_max == 63

    # (b) Cota espectral da RNN com ||W_h||_2 = 0.90 e tanh (gamma = 1)
    rnn_bound = 0.90 ** delta_max
    assert math.isclose(rnn_bound, 0.00131002, rel_tol=1e-4)

    # (c) Pilha residual L = 6 com F_l(x) = 0.10 x
    res_gain = 1.10 ** 6
    assert math.isclose(res_gain, 1.771561, rel_tol=1e-12)

    # (d) BPB = 1.20 -> bits totais, NLL e PPL
    bpb = 1.20
    total_bits = b_bytes * bpb
    assert math.isclose(total_bits, 288.0, abs_tol=1e-12)

    h2_tok = r_comp * bpb
    assert math.isclose(h2_tok, 4.50, abs_tol=1e-12)

    nll_tok = h2_tok * math.log(2.0)
    assert math.isclose(round(nll_tok, 4), 3.1192, abs_tol=1e-12)

    ppl = 2.0 ** h2_tok
    assert math.isclose(ppl, 16.0 * math.sqrt(2.0), rel_tol=1e-12)
    ppl_rounded = round(ppl, 4)
    assert math.isclose(ppl_rounded, 22.6274, abs_tol=1e-12)

    # Traps para PPL = 22.6274:
    assert math.isclose(round(math.exp(h2_tok), 4), 90.0171, abs_tol=1e-12)  # exp(bits)
    assert math.isclose(round(math.exp(bpb), 4), 3.3201, abs_tol=1e-12)  # exp(BPB)
    assert math.isclose(round(2.0 ** bpb, 4), 2.2974, abs_tol=1e-12)  # 2^BPB
    assert math.isclose(round(nll_tok, 4), 3.1192, abs_tol=1e-12)  # NLL sem exp

    return ppl_rounded


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-01.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                assert abs(got - expected) <= 1e-9, (
                    f"{bid}: expected {expected}, got {got}"
                )
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, (
                    f"{bid}: expected {expected}, got {got}"
                )
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    ex01_bpb = verify_ex_01()
    ex02_saved_kib = verify_ex_02()
    ex03_ppl = verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    ex06_delta_l = verify_ex_06()
    verify_ex_07()
    ex08_rnn_params = verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    ex11_upper = verify_ex_11()
    ex12_bpb2 = verify_ex_12()
    verify_ex_13()
    ex14_ppl = verify_ex_14()

    validate_env_numeric_checks(
        {
            "pratica-parte-01-ex-01": ex01_bpb,
            "pratica-parte-01-ex-02": ex02_saved_kib,
            "pratica-parte-01-ex-03": ex03_ppl,
            "pratica-parte-01-ex-06": ex06_delta_l,
            "pratica-parte-01-ex-08": ex08_rnn_params,
            "pratica-parte-01-ex-11": ex11_upper,
            "pratica-parte-01-ex-12": ex12_bpb2,
            "pratica-parte-01-ex-14": ex14_ppl,
        }
    )
    print("pratica_parte_01_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
