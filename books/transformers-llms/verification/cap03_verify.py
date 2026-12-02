"""Verificação computacional do Capítulo 03: WordPiece e Unigram LM (EM e Viterbi).

Valida 100% dos exemplos trabalhados, checkpoints, código executável e soluções
dos exercícios do arquivo chapters/cap03.yaml.
"""

import math
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Tuple
import yaml


def logsumexp(values: List[float]) -> float:
    """Calcula log(sum(exp(v))) de forma numericamente estável."""
    if not values:
        return -math.inf
    m = max(values)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(v - m) for v in values))


def wordpiece_score(freq_ab: int, freq_a: int, freq_b: int) -> float:
    """Calcula o escore WordPiece freq(ab) / (freq(a) * freq(b))."""
    return freq_ab / (freq_a * freq_b)


def empirical_pmi(freq_ab: int, freq_a: int, freq_b: int, n_total: int) -> float:
    """Calcula PMI empírica em nats: ln((freq_ab / N) / ((freq_a / N) * (freq_b / N)))."""
    return math.log(n_total * wordpiece_score(freq_ab, freq_a, freq_b))


def exact_unigram_delta_ll(
    freq_ab: int, freq_a: int, freq_b: int, n_total: int, same_symbol: bool = False
) -> float:
    """Variação exata da log-verossimilhança unigrama ao fundir (a, b) -> ab.

    Sob o modelo unigrama empírico L = sum_w c(w) log c(w) - N log N:
    - Para a != b: c'(a) = c(a) - c_ab, c'(b) = c(b) - c_ab, c'(ab) = c_ab, N' = N - c_ab.
    - Para a == b: c'(a) = c(a) - 2 c_ab, c'(ab) = c_ab, N' = N - c_ab.
    """
    def xlogx(x: int) -> float:
        return 0.0 if x == 0 else x * math.log(x)

    n_new = n_total - freq_ab
    if same_symbol:
        before = xlogx(freq_a) - xlogx(n_total)
        after = xlogx(freq_a - 2 * freq_ab) + xlogx(freq_ab) - xlogx(n_new)
    else:
        before = xlogx(freq_a) + xlogx(freq_b) - xlogx(n_total)
        after = (
            xlogx(freq_a - freq_ab)
            + xlogx(freq_b - freq_ab)
            + xlogx(freq_ab)
            - xlogx(n_new)
        )
    return after - before


def viterbi_segment(word: str, probs: Dict[str, float]) -> Tuple[List[str], float]:
    """Encontra a segmentação ótima de Viterbi para uma palavra no Unigram LM."""
    n = len(word)
    dp: List[float] = [-math.inf] * (n + 1)
    back: List[int] = [-1] * (n + 1)
    dp[0] = 0.0

    for j in range(1, n + 1):
        for i in range(0, j):
            piece = word[i:j]
            if piece in probs and probs[piece] > 0.0 and dp[i] > -math.inf:
                cand = dp[i] + math.log(probs[piece])
                if cand > dp[j]:
                    dp[j] = cand
                    back[j] = i

    if dp[n] == -math.inf:
        raise ValueError(f"Sem segmentação válida para '{word}'.")

    tokens: List[str] = []
    pos = n
    while pos > 0:
        prev = back[pos]
        tokens.append(word[prev:pos])
        pos = prev
    tokens.reverse()
    return tokens, dp[n]


def forward_backward_counts(
    word: str, probs: Dict[str, float]
) -> Tuple[float, Dict[str, float], List[float], List[float]]:
    """Executa Forward-Backward em log-espaço para o Unigram LM."""
    n = len(word)
    log_alpha: List[float] = [-math.inf] * (n + 1)
    log_alpha[0] = 0.0
    for j in range(1, n + 1):
        terms: List[float] = []
        for i in range(0, j):
            piece = word[i:j]
            if piece in probs and probs[piece] > 0.0 and log_alpha[i] > -math.inf:
                terms.append(log_alpha[i] + math.log(probs[piece]))
        log_alpha[j] = logsumexp(terms)

    log_beta: List[float] = [-math.inf] * (n + 1)
    log_beta[n] = 0.0
    for i in range(n - 1, -1, -1):
        terms = []
        for j in range(i + 1, n + 1):
            piece = word[i:j]
            if piece in probs and probs[piece] > 0.0 and log_beta[j] > -math.inf:
                terms.append(math.log(probs[piece]) + log_beta[j])
        log_beta[i] = logsumexp(terms)

    log_z = log_alpha[n]
    assert math.isclose(log_z, log_beta[0], rel_tol=1e-12, abs_tol=1e-12)

    counts: Dict[str, float] = {tok: 0.0 for tok in probs}
    for i in range(n):
        for j in range(i + 1, n + 1):
            piece = word[i:j]
            if (
                piece in probs
                and probs[piece] > 0.0
                and log_alpha[i] > -math.inf
                and log_beta[j] > -math.inf
            ):
                gamma = math.exp(
                    log_alpha[i] + math.log(probs[piece]) + log_beta[j] - log_z
                )
                counts[piece] += gamma

    return log_z, counts, log_alpha, log_beta


def em_step(
    corpus: List[Tuple[str, int]], probs: Dict[str, float]
) -> Tuple[Dict[str, float], float, Dict[str, float]]:
    """Executa uma iteração completa do algoritmo EM (passo E + passo M)."""
    total_counts: Dict[str, float] = {tok: 0.0 for tok in probs}
    total_ll = 0.0
    for word, freq in corpus:
        log_z, counts, _, _ = forward_backward_counts(word, probs)
        total_ll += freq * log_z
        for tok, val in counts.items():
            total_counts[tok] += freq * val

    denom = sum(total_counts.values())
    new_probs = {tok: val / denom for tok, val in total_counts.items()}
    return new_probs, total_ll, total_counts


def corpus_log_likelihood(
    corpus: List[Tuple[str, int]], probs: Dict[str, float]
) -> float:
    """Calcula a log-verossimilhança marginal total do corpus."""
    ll = 0.0
    for word, freq in corpus:
        log_z, _, _, _ = forward_backward_counts(word, probs)
        ll += freq * log_z
    return ll


def test_ex_wordpiece_vs_bpe() -> None:
    """Valida o Exemplo 3.1: WordPiece vs. BPE em minicorpus (N = 100)."""
    n_total = 100
    # Par 1: (d, e)
    s_de = wordpiece_score(6, 15, 20)
    pmi_de = empirical_pmi(6, 15, 20, n_total)
    dll_de = exact_unigram_delta_ll(6, 15, 20, n_total)

    # Par 2: (q, u)
    s_qu = wordpiece_score(4, 5, 8)
    pmi_qu = empirical_pmi(4, 5, 8, n_total)
    dll_qu = exact_unigram_delta_ll(4, 5, 8, n_total)

    assert math.isclose(s_de, 0.02, rel_tol=1e-12)
    assert math.isclose(pmi_de, math.log(2.0), rel_tol=1e-12)
    assert math.isclose(s_qu, 0.10, rel_tol=1e-12)
    assert math.isclose(pmi_qu, math.log(10.0), rel_tol=1e-12)
    assert s_qu == 5.0 * s_de
    assert dll_qu > dll_de

    print(
        f"[Ex 3.1] (d,e): score={s_de:.4f}, PMI={pmi_de:.4f}, dLL={dll_de:.4f} | "
        f"(q,u): score={s_qu:.4f}, PMI={pmi_qu:.4f}, dLL={dll_qu:.4f}"
    )


def test_ex_viterbi_manual() -> None:
    """Valida o Exemplo 3.2: tabela de programação dinâmica de Viterbi em 'reler'."""
    probs = {
        "r": 0.05,
        "e": 0.05,
        "l": 0.05,
        "re": 0.25,
        "ler": 0.25,
        "rel": 0.10,
        "er": 0.15,
        "reler": 0.04,
        "<outros>": 0.06,
    }
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-12)

    word = "reler"
    n = len(word)
    dp = [-math.inf] * (n + 1)
    back = [-1] * (n + 1)
    dp[0] = 0.0
    for j in range(1, n + 1):
        for i in range(j):
            piece = word[i:j]
            if piece in probs and dp[i] > -math.inf:
                cand = dp[i] + math.log(probs[piece])
                if cand > dp[j]:
                    dp[j] = cand
                    back[j] = i

    tokens, best_ll = viterbi_segment(word, probs)
    assert tokens == ["re", "ler"]
    assert back == [-1, 0, 0, 0, 3, 2]
    assert math.isclose(math.exp(best_ll), 0.0625, rel_tol=1e-12)
    assert math.isclose(dp[1], math.log(0.05), rel_tol=1e-12)
    assert math.isclose(dp[2], math.log(0.25), rel_tol=1e-12)
    assert math.isclose(dp[3], math.log(0.10), rel_tol=1e-12)
    assert math.isclose(dp[4], math.log(0.10 * 0.05), rel_tol=1e-12)
    assert math.isclose(dp[5], math.log(0.0625), rel_tol=1e-12)

    # Verifica probabilidade marginal e posterior das segmentações concorrentes
    log_z, counts, _, _ = forward_backward_counts(word, probs)
    z = math.exp(log_z)
    # Enumeração exaustiva de todas as segmentações válidas de 'reler'
    all_segs = [
        (["reler"], 0.04),
        (["re", "ler"], 0.25 * 0.25),
        (["rel", "er"], 0.10 * 0.15),
        (["re", "l", "er"], 0.25 * 0.05 * 0.15),
        (["r", "e", "ler"], 0.05 * 0.05 * 0.25),
        (["rel", "e", "r"], 0.10 * 0.05 * 0.05),
        (["re", "l", "e", "r"], 0.25 * 0.05 * 0.05 * 0.05),
        (["r", "e", "l", "er"], 0.05 * 0.05 * 0.05 * 0.15),
        (["r", "e", "l", "e", "r"], 0.05 ** 5),
    ]
    z_exact = sum(p for _, p in all_segs)
    assert math.isclose(z, z_exact, rel_tol=1e-12)

    print(
        f"[Ex 3.2] dp={[round(v, 4) for v in dp]}, back={back}, "
        f"tokens={tokens}, Z={z:.6f}, ln(Z)={log_z:.4f}"
    )


def test_ex_3_1() -> None:
    """Valida Exercício 1 (warmup): WordPiece vs. BPE em N = 200."""
    n_total = 200
    pairs = {
        "(a, o)": (10, 40, 25),
        "(c, h)": (6, 10, 8),
        "(t, e)": (9, 30, 30),
    }
    results = {}
    for name, (fab, fa, fb) in pairs.items():
        sc = wordpiece_score(fab, fa, fb)
        pmi = empirical_pmi(fab, fa, fb, n_total)
        results[name] = (fab, sc, pmi)

    # BPE escolhe (a, o) com freq 10; WordPiece escolhe (c, h) com score 0.075
    assert max(results.items(), key=lambda kv: kv[1][0])[0] == "(a, o)"
    assert max(results.items(), key=lambda kv: kv[1][1])[0] == "(c, h)"
    assert math.isclose(results["(a, o)"][1], 0.01, rel_tol=1e-12)
    assert math.isclose(results["(c, h)"][1], 0.075, rel_tol=1e-12)
    assert math.isclose(results["(t, e)"][1], 0.01, rel_tol=1e-12)
    assert math.isclose(results["(a, o)"][2], math.log(2.0), rel_tol=1e-12)
    assert math.isclose(results["(c, h)"][2], math.log(15.0), rel_tol=1e-12)
    assert math.isclose(results["(t, e)"][2], math.log(2.0), rel_tol=1e-12)

    print("[Exercício 1]")
    for k, (fab, sc, pmi) in results.items():
        print(f"  {k}: freq={fab}, score={sc:.4f}, PMI={pmi:.4f}")


def test_ex_3_2() -> None:
    """Valida Exercício 2 (fading): Viterbi e Forward-Backward em 'casa'."""
    probs = {
        "c": 0.10,
        "a": 0.10,
        "s": 0.10,
        "ca": 0.30,
        "sa": 0.25,
        "casa": 0.05,
        "<outros>": 0.10,
    }
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-12)

    word = "casa"
    tokens, best_ll = viterbi_segment(word, probs)
    assert tokens == ["ca", "sa"]
    assert math.isclose(math.exp(best_ll), 0.075, rel_tol=1e-12)

    # Tabela DP passo a passo
    n = len(word)
    dp = [-math.inf] * (n + 1)
    dp[0] = 0.0
    for j in range(1, n + 1):
        for i in range(j):
            piece = word[i:j]
            if piece in probs and dp[i] > -math.inf:
                dp[j] = max(dp[j], dp[i] + math.log(probs[piece]))

    log_z, counts, log_alpha, log_beta = forward_backward_counts(word, probs)
    z = math.exp(log_z)
    # Segmentações válidas de 'casa':
    # ["casa"]: 0.05
    # ["ca", "sa"]: 0.30 * 0.25 = 0.075
    # ["ca", "s", "a"]: 0.30 * 0.10 * 0.10 = 0.003
    # ["c", "a", "sa"]: 0.10 * 0.10 * 0.25 = 0.0025
    # ["c", "a", "s", "a"]: 0.10^4 = 0.0001
    z_exact = 0.05 + 0.075 + 0.003 + 0.0025 + 0.0001
    assert math.isclose(z, z_exact, rel_tol=1e-12)
    assert math.isclose(z, 0.1306, rel_tol=1e-12)

    gamma_casa = 0.05 / 0.1306
    gamma_ca = (0.075 + 0.003) / 0.1306
    gamma_sa = (0.075 + 0.0025) / 0.1306
    expected_m = (
        1 * 0.05 + 2 * 0.075 + 3 * (0.003 + 0.0025) + 4 * 0.0001
    ) / 0.1306

    assert math.isclose(counts["casa"], gamma_casa, rel_tol=1e-12)
    assert math.isclose(counts["ca"], gamma_ca, rel_tol=1e-12)
    assert math.isclose(counts["sa"], gamma_sa, rel_tol=1e-12)
    assert math.isclose(sum(counts.values()), expected_m, rel_tol=1e-12)

    print(
        f"[Exercício 2] dp={[round(v, 4) for v in dp]}, tokens={tokens}, "
        f"Z={z:.4f}, gamma(casa)={gamma_casa:.4f}, gamma(ca)={gamma_ca:.4f}, "
        f"gamma(sa)={gamma_sa:.4f}, E[M]={expected_m:.4f}"
    )


def test_ex_3_3() -> None:
    """Valida Exercício 3 (engineering): critério de poda Delta L_k."""
    corpus = [("aba", 10), ("bab", 10)]
    probs = {
        "a": 0.15,
        "b": 0.15,
        "ab": 0.30,
        "ba": 0.25,
        "aba": 0.15,
    }
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-12)

    # Usando log-verossimilhança de Viterbi (como no algoritmo prático de poda de Kudo 2018)
    # e também log-verossimilhança marginal exata para transparência.
    def viterbi_corpus_ll(vocab_probs: Dict[str, float]) -> float:
        total = 0.0
        for w, f in corpus:
            _, ll = viterbi_segment(w, vocab_probs)
            total += f * ll
        return total

    base_viterbi_ll = viterbi_corpus_ll(probs)
    base_marg_ll = corpus_log_likelihood(corpus, probs)

    deltas_vit: Dict[str, float] = {}
    deltas_marg: Dict[str, float] = {}
    for cand in ["ab", "ba", "aba"]:
        # Remoção sem renormalização (perda de substituição direta)
        reduced = {k: v for k, v in probs.items() if k != cand}
        deltas_vit[cand] = base_viterbi_ll - viterbi_corpus_ll(reduced)
        deltas_marg[cand] = base_marg_ll - corpus_log_likelihood(corpus, reduced)

    # Em ambos os critérios (Viterbi sem renormalizar e marginal), 'ab' tem menor impacto?
    # Vamos checar exatamente qual é o menor!
    print(
        f"[Exercício 3] base_viterbi={base_viterbi_ll:.4f}, base_marg={base_marg_ll:.4f}"
    )
    for cand in ["ab", "ba", "aba"]:
        print(
            f"  remove '{cand}': dLL_viterbi={deltas_vit[cand]:.4f}, "
            f"dLL_marginal={deltas_marg[cand]:.4f}"
        )

    # Para 'aba': Viterbi escolhe ['aba'] (p=0.15) vs ['ab','a'] (0.045) -> dLL = 10 * ln(0.15/0.045) = 10*ln(10/3)
    # Para 'ba': 'bab' usa ['b','ab'] (0.045) vs ['ba','b'] (0.0375) -> Viterbi em 'bab' ja usa ['b','ab']!
    # Logo remover 'ba' tem dLL_viterbi = 0.0 (não usado na segmentação ótima de Viterbi!).
    assert math.isclose(deltas_vit["ba"], 0.0, abs_tol=1e-12)
    assert math.isclose(
        deltas_vit["aba"], 10.0 * math.log(0.15 / (0.30 * 0.15)), rel_tol=1e-12
    )
    assert math.isclose(
        deltas_vit["ab"], 10.0 * math.log((0.15 * 0.30) / (0.25 * 0.15)), rel_tol=1e-12
    )
    assert deltas_vit["ba"] < deltas_vit["ab"] < deltas_vit["aba"]
    assert deltas_marg["ba"] < deltas_marg["ab"] < deltas_marg["aba"]


def test_ex_3_4() -> None:
    """Valida Exercício 4 (proof): monotonicidade da log-verossimilhança no EM."""
    corpus = [("reler", 6), ("ler", 4), ("rel", 2)]
    probs = {
        "r": 0.10,
        "e": 0.10,
        "l": 0.10,
        "re": 0.20,
        "ler": 0.20,
        "rel": 0.10,
        "er": 0.10,
        "reler": 0.10,
    }
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-12)

    prev_ll = corpus_log_likelihood(corpus, probs)
    cur_probs = dict(probs)
    history = [prev_ll]
    for _ in range(5):
        new_probs, ll_before, _ = em_step(corpus, cur_probs)
        assert math.isclose(ll_before, prev_ll, rel_tol=1e-12)
        assert math.isclose(sum(new_probs.values()), 1.0, abs_tol=1e-12)
        new_ll = corpus_log_likelihood(corpus, new_probs)
        assert new_ll >= prev_ll - 1e-12
        prev_ll = new_ll
        cur_probs = new_probs
        history.append(new_ll)

    assert history[-1] > history[0]
    print(f"[Exercício 4] EM log-likelihood monotonicidade: {[round(x, 4) for x in history]}")


def test_ex_3_5() -> None:
    """Valida Exercício 5 (interleaved): BPE vs. Unigram LM vs. BPB (Cap. 01 e 02)."""
    n_bytes = 4000
    # Modelo A (BPE): 1050 tokens, 2.80 nats/token
    t_a, h_a = 1050, 2.80
    ppl_a = math.exp(h_a)
    bpb_a = (t_a * h_a) / (n_bytes * math.log(2.0))

    # Modelo B (Unigram LM): 980 tokens, 2.95 nats/token
    t_b, h_b = 980, 2.95
    ppl_b = math.exp(h_b)
    bpb_b = (t_b * h_b) / (n_bytes * math.log(2.0))

    # Perplexidade por token favorece A (menor), mas BPB favorece B (menor)!
    assert ppl_a < ppl_b
    assert bpb_b < bpb_a
    assert math.isclose(ppl_a, 16.44464677109705, rel_tol=1e-9)
    assert math.isclose(ppl_b, 19.105953728231557, rel_tol=1e-9)
    assert math.isclose(bpb_a, 1.0603808550533882, rel_tol=1e-9)
    assert math.isclose(bpb_b, 1.0427078408024983, rel_tol=1e-9)

    print(
        f"[Exercício 5] A (BPE): PPL={ppl_a:.4f}, BPB={bpb_a:.4f} | "
        f"B (Unigram): PPL={ppl_b:.4f}, BPB={bpb_b:.4f}"
    )


def test_subword_regularization() -> None:
    """Valida a amostragem com temperatura alpha na subword regularization."""
    # Usando as 9 segmentações de 'reler' do Ex 3.2
    seg_probs = [
        ("re+ler", 0.0625),
        ("reler", 0.04),
        ("rel+er", 0.015),
        ("re+l+er", 0.001875),
        ("r+e+ler", 0.000625),
        ("rel+e+r", 0.00025),
        ("re+l+e+r", 0.00003125),
        ("r+e+l+er", 0.00001875),
        ("r+e+l+e+r", 0.0000003125),
    ]
    for alpha in [0.0, 0.5, 1.0, 2.0, 10.0]:
        weights = [p ** alpha for _, p in seg_probs]
        z = sum(weights)
        dist = [w / z for w in weights]
        assert math.isclose(sum(dist), 1.0, abs_tol=1e-12)
        if alpha == 0.0:
            assert all(math.isclose(d, 1.0 / len(seg_probs), rel_tol=1e-12) for d in dist)
        if alpha == 10.0:
            assert dist[0] > 0.98
    print("[Subword Reg] Distribuições P_alpha validadas para alpha em {0, 0.5, 1, 2, 10}.")


def test_checkpoint_hapax() -> None:
    """Valida o Checkpoint 3.1: par hapax xz com freq(x)=freq(z)=freq(xz)=1 em N=100."""
    sc = wordpiece_score(1, 1, 1)
    pmi = empirical_pmi(1, 1, 1, 100)
    assert math.isclose(sc, 1.0, rel_tol=1e-12)
    assert math.isclose(pmi, math.log(100.0), rel_tol=1e-12)
    print(f"[Chk 3.1] hapax (x, z): score={sc:.4f}, PMI={pmi:.4f}")


def test_codewalks_executable() -> None:
    """Extrai e executa todos os codewalks executable: true de chapters/cap03.yaml."""
    cap_path = Path(__file__).resolve().parent.parent / "chapters" / "cap03.yaml"
    data = yaml.safe_load(cap_path.read_text(encoding="utf-8"))
    count = 0
    for block in data["blocks"]:
        if block.get("type") == "codewalk" and block.get("executable") is True:
            res = subprocess.run(
                [sys.executable, "-c", block["code"]],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Codewalk {block.get('id')} falhou: {res.stderr}"
            count += 1
    assert count >= 1
    print(f"[Codewalks] {count} bloco(s) executável(is) de cap03.yaml validado(s) com sucesso.")


if __name__ == "__main__":
    test_ex_wordpiece_vs_bpe()
    test_checkpoint_hapax()
    test_ex_viterbi_manual()
    test_ex_3_1()
    test_ex_3_2()
    test_ex_3_3()
    test_ex_3_4()
    test_ex_3_5()
    test_subword_regularization()
    test_codewalks_executable()
    print("OK: todas as verificações do Capítulo 03 passaram.")
