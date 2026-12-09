from __future__ import annotations

import json
import math
import os
import re
from collections import Counter


# ============================================================================
# Implementação canônica do byte-level BPE (espelha cap02-code-byte-bpe)
# ============================================================================

PRETOKEN_RE = re.compile(r"\s?[^\W\d_]+|\s?\d|\s?[^\s\w]+|\s+", re.UNICODE)


def get_pair_counts(chunks: list[list[int]]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for seq in chunks:
        for a, b in zip(seq, seq[1:]):
            counts[(a, b)] += 1
    return counts


def merge_pair(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out: list[int] = []
    i, n = 0, len(seq)
    while i < n:
        if i + 1 < n and seq[i] == pair[0] and seq[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def train_byte_bpe(
    text: str, num_merges: int
) -> tuple[dict[tuple[int, int], int], dict[int, bytes]]:
    chunks = [list(m.group(0).encode("utf-8")) for m in PRETOKEN_RE.finditer(text)]
    merges: dict[tuple[int, int], int] = {}
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for step in range(num_merges):
        counts = get_pair_counts(chunks)
        if not counts:
            break
        best_pair = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
        new_id = 256 + step
        merges[best_pair] = new_id
        vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
        chunks = [merge_pair(seq, best_pair, new_id) for seq in chunks]
    return merges, vocab


def encode_byte_bpe(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    ids: list[int] = []
    for match in PRETOKEN_RE.finditer(text):
        seq = list(match.group(0).encode("utf-8"))
        while len(seq) >= 2:
            pairs = list(zip(seq, seq[1:]))
            best = min(pairs, key=lambda p: merges.get(p, float("inf")))
            if best not in merges:
                break
            seq = merge_pair(seq, best, merges[best])
        ids.extend(seq)
    return ids


def decode_byte_bpe(ids: list[int], vocab: dict[int, bytes]) -> str:
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


# ============================================================================
# Verificações do texto, worked_example, codewalk, chart e checkpoints
# ============================================================================


def verify_we_bpe_manual() -> None:
    """Verifica o Exemplo 2.1: rastreamento manual de 4 fusões BPE sem empates."""
    corpus: dict[tuple[str, ...], int] = {
        tuple("dado"): 4,
        tuple("dados"): 2,
        tuple("lado"): 3,
        tuple("fada"): 2,
    }

    def count_word_pairs(word_freqs: dict[tuple[str, ...], int]) -> Counter[tuple[str, str]]:
        c: Counter[tuple[str, str]] = Counter()
        for syms, freq in word_freqs.items():
            for a, b in zip(syms, syms[1:]):
                c[(a, b)] += freq
        return c

    def apply_merge_word(
        word_freqs: dict[tuple[str, ...], int], pair: tuple[str, str]
    ) -> dict[tuple[str, ...], int]:
        merged_tok = pair[0] + pair[1]
        out: dict[tuple[str, ...], int] = {}
        for syms, freq in word_freqs.items():
            new_syms: list[str] = []
            i = 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == pair[0] and syms[i + 1] == pair[1]:
                    new_syms.append(merged_tok)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            out[tuple(new_syms)] = freq
        return out

    expected_steps = [
        (("a", "d"), 11),
        (("ad", "o"), 9),
        (("d", "ado"), 6),
        (("l", "ado"), 3),
    ]

    wf = dict(corpus)
    merges_order: list[tuple[str, str]] = []
    for exp_pair, exp_count in expected_steps:
        counts = count_word_pairs(wf)
        top_two = counts.most_common(2)
        assert top_two[0] == (exp_pair, exp_count), f"Esperado {(exp_pair, exp_count)}, obteve {top_two[0]}"
        assert top_two[0][1] > top_two[1][1], f"Empate inesperado: {top_two}"
        merges_order.append(exp_pair)
        wf = apply_merge_word(wf, exp_pair)

    # Confirma estado final das 4 palavras
    assert wf == {
        ("dado",): 4,
        ("dado", "s"): 2,
        ("lado",): 3,
        ("f", "ad", "a"): 2,
    }

    # Confirma codificação composicional da palavra inédita "lados"
    seq = list("lados")
    ranks = {pair: idx for idx, pair in enumerate(merges_order)}
    while len(seq) >= 2:
        pairs = list(zip(seq, seq[1:]))
        best = min(pairs, key=lambda p: ranks.get(p, float("inf")))
        if best not in ranks:
            break
        merged_tok = best[0] + best[1]
        nxt: list[str] = []
        i = 0
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == best[0] and seq[i + 1] == best[1]:
                nxt.append(merged_tok)
                i += 2
            else:
                nxt.append(seq[i])
                i += 1
        seq = nxt
    assert seq == ["lado", "s"], f"Esperado ['lado', 's'], obteve {seq}"


def verify_codewalk_byte_bpe() -> None:
    """Verifica o codewalk cap02-code-byte-bpe: treino, round-trip UTF-8 e compressão."""
    corpus = (
        "tokenização de dados e modelos de linguagem em português. "
        "modelos de linguagem usam tokenização subpalavra sobre bytes UTF-8. "
        "dados em português têm acentuação: ação, coração, exceção."
    ) * 4
    merges, vocab = train_byte_bpe(corpus, num_merges=40)
    assert len(merges) == 40
    assert len(vocab) == 256 + 40

    # Round-trip exato (inclusive com acentos, pontuação e emoji nunca vistos no corpus)
    sample = "Ação rápida: 2026 + modelos de linguagem 🚀!"
    ids = encode_byte_bpe(sample, merges)
    decoded = decode_byte_bpe(ids, vocab)
    assert decoded == sample
    assert b"".join(vocab[i] for i in ids).decode("utf-8", errors="strict") == sample
    assert len(ids) < len(sample.encode("utf-8"))

    # Confirma fusão de sequências UTF-8 multibyte do português ("ê" e sufixo "ção")
    vocab_bytes = set(vocab.values())
    assert "ê".encode("utf-8") in vocab_bytes
    assert "ção".encode("utf-8") in vocab_bytes


def verify_pitfall_and_chk_rank() -> None:
    """Verifica o contraexemplo do pitfall ('abcd') e do Checkpoint 1 ('mar')."""
    # Pitfall: 'abcd' com ranks ('b','c'):0, ('a','b'):1, ('c','d'):2
    merges_pitfall = {("b", "c"): 0, ("a", "b"): 1, ("c", "d"): 2}
    seq = list("abcd")
    while len(seq) >= 2:
        pairs = list(zip(seq, seq[1:]))
        best = min(pairs, key=lambda p: merges_pitfall.get(p, float("inf")))
        if best not in merges_pitfall:
            break
        nxt: list[str] = []
        i = 0
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == best[0] and seq[i + 1] == best[1]:
                nxt.append(best[0] + best[1])
                i += 2
            else:
                nxt.append(seq[i])
                i += 1
        seq = nxt
    assert seq == ["a", "bc", "d"]

    # Longest-match guloso sobre vocabulário {'a','b','c','d','bc','ab','cd'}
    vocab_pitfall = {"a", "b", "c", "d", "bc", "ab", "cd"}
    word = "abcd"
    greedy: list[str] = []
    pos = 0
    while pos < len(word):
        for end in range(len(word), pos, -1):
            if word[pos:end] in vocab_pitfall:
                greedy.append(word[pos:end])
                pos = end
                break
    assert greedy == ["ab", "cd"]
    assert seq != greedy

    # Checkpoint 1: 'mar' com ranks ('a','r'):0, ('m','a'):1 -> ['m', 'ar']
    merges_chk = {("a", "r"): 0, ("m", "a"): 1}
    seq_chk = list("mar")
    while len(seq_chk) >= 2:
        pairs = list(zip(seq_chk, seq_chk[1:]))
        best = min(pairs, key=lambda p: merges_chk.get(p, float("inf")))
        if best not in merges_chk:
            break
        nxt = []
        i = 0
        while i < len(seq_chk):
            if i + 1 < len(seq_chk) and seq_chk[i] == best[0] and seq_chk[i + 1] == best[1]:
                nxt.append(best[0] + best[1])
                i += 2
            else:
                nxt.append(seq_chk[i])
                i += 1
        seq_chk = nxt
    assert seq_chk == ["m", "ar"]


def verify_wordpiece_sanity() -> None:
    """Verifica o teste de sanidade da Eq. (2.2) (WordPiece score)."""
    score_coupled = 20 / (20 * 20)
    score_common = 40 / (400 * 400)
    assert abs(score_coupled - 0.05) < 1e-12
    assert abs(score_common - 0.00025) < 1e-12
    assert abs(score_coupled / score_common - 200.0) < 1e-12


def verify_vocab_budget_and_chart() -> None:
    """Verifica a contabilidade de 2|V|d para Lumen-Nano, Lumen-7B e o gráfico cap02-chart-vocab-budget."""
    # Lumen-Nano: |V|=512, d=128
    nano_untied = 2 * 512 * 128
    nano_tied = 512 * 128
    assert nano_untied == 131_072
    assert nano_tied == 65_536

    # Lumen-7B: d=4096
    lumen7b_32k = 2 * 32_768 * 4096
    lumen7b_128k = 2 * 128_000 * 4096
    diff_untied = lumen7b_128k - lumen7b_32k
    assert lumen7b_32k == 268_435_456
    assert lumen7b_128k == 1_048_576_000
    assert diff_untied == 780_140_544

    # Série do gráfico cap02-chart-vocab-budget (em milhões de parâmetros, 2|V|d / 1e6)
    vocabs = [8_192, 16_384, 32_768, 65_536, 128_000, 256_000]
    series_d2048 = [round(2 * v * 2048 / 1e6, 2) for v in vocabs]
    series_d4096 = [round(2 * v * 4096 / 1e6, 2) for v in vocabs]
    assert series_d2048 == [33.55, 67.11, 134.22, 268.44, 524.29, 1048.58]
    assert series_d4096 == [67.11, 134.22, 268.44, 536.87, 1048.58, 2097.15]


def verify_chk_vocab_params() -> float:
    """Verifica Checkpoint 2 (cap02-chk-vocab-params): delta em MiB (BF16) com weight tying."""
    delta_v = 128_000 - 32_768
    d = 4096
    bytes_per_param = 2  # BF16
    delta_params_tied = delta_v * d
    delta_bytes_tied = delta_params_tied * bytes_per_param
    delta_mib_tied = delta_bytes_tied / (1024 * 1024)
    assert delta_params_tied == 390_070_272
    assert delta_bytes_tied == 780_140_544
    assert abs(delta_mib_tied - 744.0) < 1e-12

    # Traps:
    # Trap 1: sem amarração de pesos (2|V|d) -> 1488 MiB
    assert abs((2 * delta_mib_tied) - 1488.0) < 1e-12
    # Trap 2: esquecer 2 bytes do BF16 (1 byte/param) -> 372 MiB
    assert abs((delta_mib_tied / 2) - 372.0) < 1e-12
    # Trap 3: usar MB decimal (10^6) em vez de MiB binário (2^20) -> 780.14 MB
    assert abs((delta_bytes_tied / 1e6) - 780.140544) < 1e-9

    return delta_mib_tied


# ============================================================================
# Verificação dos 5 Exercícios Paper-First
# ============================================================================


def verify_ex_01() -> float:
    """Ex 1 (warmup): número de fusões K no Lumen-Nano (|V|=512, 3 tokens especiais) e bytes UTF-8 de 'ação'."""
    v_target = 512
    base_bytes = 256
    special_tokens = 3  # <bos>, <eos>, <pad>
    k_merges = v_target - base_bytes - special_tokens
    assert k_merges == 253

    acao_bytes = "ação".encode("utf-8")
    assert len(acao_bytes) == 6  # a(1) + ç(2) + ã(2) + o(1)
    assert list(acao_bytes) == [0x61, 0xC3, 0xA7, 0xC3, 0xA3, 0x6F]

    # Traps para K = 253:
    assert (v_target - base_bytes) == 256  # esqueceu os 3 especiais
    assert (v_target - base_bytes + special_tokens) == 259  # somou especiais
    assert v_target == 512  # não descontou base UTF-8

    return float(k_merges)


def verify_ex_02() -> float:
    """Ex 2 (fading): confronto BPE vs. WordPiece no microcorpus {'asa':5, 'sala':4, 'quase':2, 'seu':2}."""
    corpus = {
        "asa": 5,
        "sala": 4,
        "quase": 2,
        "seu": 2,
    }
    char_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    for word, freq in corpus.items():
        for ch in word:
            char_counts[ch] += freq
        for a, b in zip(word, word[1:]):
            pair_counts[(a, b)] += freq

    assert dict(char_counts) == {"a": 20, "s": 13, "l": 4, "e": 4, "u": 4, "q": 2}
    # BPE vencedor único: ('s', 'a') com 9 ocorrências
    top_bpe = pair_counts.most_common(2)
    assert top_bpe[0] == (("s", "a"), 9)
    assert top_bpe[1] == (("a", "s"), 7)

    # WordPiece scores
    wp_scores = {
        pair: cnt / (char_counts[pair[0]] * char_counts[pair[1]])
        for pair, cnt in pair_counts.items()
    }
    ranked_wp = sorted(wp_scores.items(), key=lambda kv: kv[1], reverse=True)
    assert ranked_wp[0][0] == ("q", "u")
    assert abs(ranked_wp[0][1] - 0.25) < 1e-12
    assert ranked_wp[1][0] == ("e", "u")
    assert abs(ranked_wp[1][1] - 0.125) < 1e-12
    assert abs(wp_scores[("s", "a")] - (9.0 / 260.0)) < 1e-12

    # Traps para score_WP('q','u') = 0.25:
    # Trap 1: score de ('s','a') vencedor do BPE (~0.0346)
    assert abs(wp_scores[("s", "a")] - 0.03461538461538462) < 1e-12
    # Trap 2: score de ('e','u') segundo colocado (0.125)
    assert abs(wp_scores[("e", "u")] - 0.125) < 1e-12
    # Trap 3: calcular c(q,u)/c(q) = 2/2 = 1.0 (esquecer c(u) no denominador)
    assert abs((pair_counts[("q", "u")] / char_counts["q"]) - 1.0) < 1e-12
    # Trap 4: calcular c(q,u)/c(u) = 2/4 = 0.5 (esquecer c(q) no denominador)
    assert abs((pair_counts[("q", "u")] / char_counts["u"]) - 0.5) < 1e-12

    return wp_scores[("q", "u")]


def verify_ex_03() -> float:
    """Ex 3 (application): Viterbi em Unigram LM para 'reler' e aumento de log-perda após poda de 'ler'."""
    word = "reler"
    probs = {
        "re": 0.20,
        "ler": 0.25,
        "rel": 0.10,
        "er": 0.30,
        "r": 0.05,
        "e": 0.05,
        "l": 0.05,
    }
    assert abs(sum(probs.values()) - 1.0) < 1e-12

    def viterbi_segment(s: str, token_probs: dict[str, float]) -> tuple[list[str], float]:
        n = len(s)
        best_logp = [-math.inf] * (n + 1)
        backptr: list[tuple[int, str] | None] = [None] * (n + 1)
        best_logp[0] = 0.0
        for end in range(1, n + 1):
            for start in range(end):
                piece = s[start:end]
                if piece in token_probs and best_logp[start] > -math.inf:
                    cand = best_logp[start] + math.log(token_probs[piece])
                    if cand > best_logp[end]:
                        best_logp[end] = cand
                        backptr[end] = (start, piece)
        seg: list[str] = []
        cur = n
        while cur > 0:
            prev_info = backptr[cur]
            assert prev_info is not None
            prev, tok = prev_info
            seg.append(tok)
            cur = prev
        seg.reverse()
        return seg, best_logp[n]

    # Antes da poda
    seg_before, logp_before = viterbi_segment(word, probs)
    assert seg_before == ["re", "ler"]
    p_before = math.exp(logp_before)
    assert abs(p_before - 0.05) < 1e-12

    # Verifica tabela de Viterbi passo a passo (em probabilidade)
    # pos 0: 1.0; pos 1 ('r'): 0.05; pos 2 ('re'): 0.20; pos 3 ('rel'): 0.10;
    # pos 4 ('re'+'l'+'e' = 0.0005 vs 'rel'+'e' = 0.005); pos 5 ('re'+'ler' = 0.05 vs 'rel'+'er' = 0.03)
    assert abs(0.10 * 0.30 - 0.03) < 1e-12

    # Após podar 'ler' (sem renormalizar, avaliando impacto local de perda na palavra)
    probs_pruned = {k: v for k, v in probs.items() if k != "ler"}
    seg_after, logp_after = viterbi_segment(word, probs_pruned)
    assert seg_after == ["rel", "er"]
    p_after = math.exp(logp_after)
    assert abs(p_after - 0.03) < 1e-12

    delta_loss_nats = (-logp_after) - (-logp_before)
    assert abs(delta_loss_nats - math.log(5.0 / 3.0)) < 1e-12
    assert abs(delta_loss_nats - 0.5108256237659907) < 1e-12

    # Traps para delta_loss_nats (~0.5108):
    # Trap 1: subtrair probabilidades brutas 0.05 - 0.03 = 0.02
    assert abs((p_before - p_after) - 0.02) < 1e-12
    # Trap 2: usar log base 2 (bits) em vez de log natural (nats): log2(5/3) ~ 0.7370
    assert abs(math.log2(5.0 / 3.0) - 0.7369655941662062) < 1e-12
    # Trap 3: sinal invertido (-0.5108)
    assert abs((-delta_loss_nats) - (-0.5108256237659907)) < 1e-12
    # Trap 4: informar P_antes = 0.05
    assert abs(p_before - 0.05) < 1e-12

    return round(delta_loss_nats, 4)


def verify_ex_04() -> None:
    """Ex 4 (diagnosis/critique): divergência entre BPE por merge rank e longest-match em 'repor'."""
    merges = {
        ("p", "o"): 0,
        ("e", "p"): 1,
        ("r", "ep"): 2,
        ("o", "r"): 3,
    }
    vocab = {"r", "e", "p", "o", "po", "ep", "rep", "or"}
    word = "repor"

    # Codificação BPE correta (menor rank)
    seq = list(word)
    while len(seq) >= 2:
        pairs = list(zip(seq, seq[1:]))
        best = min(pairs, key=lambda p: merges.get(p, float("inf")))
        if best not in merges:
            break
        nxt: list[str] = []
        i = 0
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == best[0] and seq[i + 1] == best[1]:
                nxt.append(best[0] + best[1])
                i += 2
            else:
                nxt.append(seq[i])
                i += 1
        seq = nxt
    assert seq == ["r", "e", "po", "r"]

    # Codificação bugada (longest-match guloso esquerda -> direita)
    greedy: list[str] = []
    pos = 0
    while pos < len(word):
        for end in range(len(word), pos, -1):
            if word[pos:end] in vocab:
                greedy.append(word[pos:end])
                pos = end
                break
    assert greedy == ["rep", "or"]
    assert seq != greedy
    assert "".join(seq) == "".join(greedy) == word


def verify_ex_05() -> float:
    """Ex 5 (interleaved cap01+cap02): fertilidade, inversão PPL vs. BPB e orçamento de |V|."""
    words = 10_000
    total_bytes = 60_000

    # Modelo A: |V|=32768, T_A=20000, PPL_A=12.0
    t_a, ppl_a, v_a = 20_000, 12.0, 32_768
    f_a = t_a / words
    r_a = total_bytes / t_a
    loss_a_nats = math.log(ppl_a)
    bpb_a = (loss_a_nats / math.log(2.0)) * (t_a / total_bytes)
    assert abs(f_a - 2.0) < 1e-12
    assert abs(r_a - 3.0) < 1e-12
    assert abs(bpb_a - (math.log2(12.0) / 3.0)) < 1e-12
    assert abs(bpb_a - 1.1949875002403855) < 1e-12

    # Modelo B: |V|=128000, T_B=15000, PPL_B=18.0
    t_b, ppl_b, v_b = 15_000, 18.0, 128_000
    f_b = t_b / words
    r_b = total_bytes / t_b
    loss_b_nats = math.log(ppl_b)
    bpb_b = (loss_b_nats / math.log(2.0)) * (t_b / total_bytes)
    assert abs(f_b - 1.5) < 1e-12
    assert abs(r_b - 4.0) < 1e-12
    assert abs(bpb_b - (math.log2(18.0) / 4.0)) < 1e-12
    assert abs(bpb_b - 1.042481250360578) < 1e-12

    # Inversão: PPL_B > PPL_A, mas BPB_B < BPB_A (Modelo B é estritamente melhor!)
    assert ppl_b > ppl_a and bpb_b < bpb_a

    # Janela fixa T_max = 4096 tokens
    t_max = 4096
    words_a = t_max / f_a
    words_b = t_max / f_b
    gain_pct = (words_b - words_a) / words_a * 100.0
    assert abs(words_a - 2048.0) < 1e-12
    assert abs(words_b - (8192.0 / 3.0)) < 1e-12
    assert abs(gain_pct - (100.0 / 3.0)) < 1e-12

    # Custo de parâmetros extras sem amarração (2|V|d, d=4096)
    d = 4096
    extra_params = 2 * (v_b - v_a) * d
    assert extra_params == 780_140_544

    # Traps para BPB_B (~1.0425):
    # Trap 1: informar BPB_A (~1.1950)
    assert abs(round(bpb_a, 4) - 1.1950) < 1e-12
    # Trap 2: usar nats/byte (ln(18)/4 ~ 0.7226) sem dividir por ln(2)
    assert abs((loss_b_nats / r_b) - 0.722592940072009) < 1e-9
    # Trap 3: esquecer de dividir por R_B (informar bits/token = log2(18) ~ 4.1699)
    assert abs(math.log2(ppl_b) - 4.169925001442312) < 1e-9
    # Trap 4: dividir por F_B=1.5 em vez de R_B=4.0 -> log2(18)/1.5 ~ 2.7800
    assert abs((math.log2(ppl_b) / f_b) - 2.7799500009615416) < 1e-9

    return round(bpb_b, 4)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap02.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                assert abs(got - expected) <= 1e-4, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-4, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_we_bpe_manual()
    verify_codewalk_byte_bpe()
    verify_pitfall_and_chk_rank()
    verify_wordpiece_sanity()
    verify_vocab_budget_and_chart()
    chk_mib = verify_chk_vocab_params()
    ex01_k = verify_ex_01()
    ex02_wp = verify_ex_02()
    ex03_dloss = verify_ex_03()
    verify_ex_04()
    ex05_bpb = verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap02-chk-vocab-params": chk_mib,
            "cap02-ex-01": ex01_k,
            "cap02-ex-02": ex02_wp,
            "cap02-ex-03": ex03_dloss,
            "cap02-ex-05": ex05_bpb,
        }
    )
    print("cap02_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
