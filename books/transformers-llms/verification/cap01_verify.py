"""Script de verificacao computacional do Capitulo 01 (cap01.yaml).

Valida 100% dos calculos numericos de:
- grafico cap01-chart-ppl-entropia (entropia cruzada em nats vs. perplexidade);
- Exemplo 1.1 (cap01-ex-trab-nll-ppl-bpb);
- Checkpoint 1 (cap01-chk-ppl-bpb-invariancia);
- explosao combinatorial de n-gramas (V=50000, n=5);
- todos os 5 exercicios regulares (cap01-ex-01 a cap01-ex-05).
"""

import math
from typing import Dict, List, Tuple
import numpy as np


def nll_from_probs(probs: List[float]) -> float:
    """Calcula a NLL media por token em nats: -(1/T) sum ln p_t."""
    arr = np.asarray(probs, dtype=float)
    assert np.all(arr > 0.0) and np.all(arr <= 1.0)
    return float(-np.mean(np.log(arr)))


def perplexity_from_nll(nll_nats: float) -> float:
    """Calcula perplexidade exp(L) a partir da NLL em nats."""
    return float(math.exp(nll_nats))


def bpb_from_total_nll(total_nll_nats: float, num_bytes: int) -> float:
    """Calcula bits-per-byte: total_nll_nats / (num_bytes * ln 2)."""
    return float(total_nll_nats / (num_bytes * math.log(2.0)))


def bpb_from_ppl_and_bytes_per_token(ppl: float, bytes_per_token: float) -> float:
    """Calcula BPB = ln(PPL) / (bytes_per_token * ln 2) = log2(PPL) / bytes_per_token."""
    return float(math.log2(ppl) / bytes_per_token)


def verify_chart_ppl_entropia() -> None:
    """Valida a serie exata do grafico cap01-chart-ppl-entropia."""
    nats_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
    expected_rounded = [1.00, 1.65, 2.72, 4.48, 7.39, 12.18, 20.09, 33.12, 54.60, 90.02]
    computed = [round(math.exp(x), 2) for x in nats_grid]
    assert computed == expected_rounded, f"Divergencia no grafico: {computed} != {expected_rounded}"


def verify_worked_example_1() -> None:
    """Valida Exemplo 1.1 (cap01-ex-trab-nll-ppl-bpb): paradoxo da troca de tokenizador."""
    # Frase UTF-8 em portugues: "o cafe esfriou na mesa" -> vamos usar acento real "o café esfriou na mesa"
    text = "o café esfriou na mesa"
    utf8_bytes = text.encode("utf-8")
    n_bytes = len(utf8_bytes)
    assert len(text) == 22
    assert n_bytes == 23  # 'é' ocupa 2 bytes em UTF-8 (0xC3 0xA9)

    # Tokenizador A: T_A = 5 tokens (ex.: ["o", " café", " esfriou", " na", " mesa"])
    probs_a = [0.10, 0.01, 0.005, 0.20, 0.05]
    # Produto: 0.1 * 0.01 * 0.005 * 0.2 * 0.05 = 5e-8
    joint_a = float(np.prod(probs_a))
    assert math.isclose(joint_a, 5e-8, rel_tol=1e-12)

    total_nll_a = float(-math.log(joint_a))
    nll_a = nll_from_probs(probs_a)
    ppl_a = perplexity_from_nll(nll_a)
    bpb_a = bpb_from_total_nll(total_nll_a, n_bytes)

    assert math.isclose(total_nll_a, 16.811242831518264, rel_tol=1e-9)
    assert math.isclose(nll_a, 3.362248566303653, rel_tol=1e-9)
    assert math.isclose(ppl_a, 28.853998118144276, rel_tol=1e-9)
    assert math.isclose(bpb_a, 1.054499854965719, rel_tol=1e-9)

    # Tokenizador B: T_B = 10 tokens atribuindo a MESMA probabilidade conjunta P(s) = 5e-8
    # (cada probabilidade de A fatorada em 2 passos cuja multiplicacao preserva o produto exato)
    probs_b = [0.25, 0.40, 0.10, 0.10, 0.05, 0.10, 0.50, 0.40, 0.25, 0.20]
    joint_b = float(np.prod(probs_b))
    assert math.isclose(joint_b, joint_a, rel_tol=1e-12)

    total_nll_b = float(-math.log(joint_b))
    nll_b = nll_from_probs(probs_b)
    ppl_b = perplexity_from_nll(nll_b)
    bpb_b = bpb_from_total_nll(total_nll_b, n_bytes)

    assert math.isclose(nll_b, nll_a / 2.0, rel_tol=1e-12)
    assert math.isclose(nll_b, 1.6811242831518264, rel_tol=1e-9)
    assert math.isclose(ppl_b, math.sqrt(ppl_a), rel_tol=1e-12)
    assert math.isclose(ppl_b, 5.371591767636877, rel_tol=1e-9)
    assert math.isclose(bpb_b, bpb_a, rel_tol=1e-12)
    # Verifica identidade BPB = (T / (N_bytes * ln 2)) * L_NLL
    assert math.isclose(
        bpb_a,
        (len(probs_a) / (n_bytes * math.log(2.0))) * nll_a,
        rel_tol=1e-12,
    )


def verify_checkpoint_1() -> None:
    """Valida Checkpoint 1 (cap01-chk-ppl-bpb-invariancia)."""
    ppl_a, bpt_a = 14.8, 4.0
    ppl_b, bpt_b = 18.2, 4.8

    bpb_a = bpb_from_ppl_and_bytes_per_token(ppl_a, bpt_a)
    bpb_b = bpb_from_ppl_and_bytes_per_token(ppl_b, bpt_b)

    assert math.isclose(bpb_a, 0.9718813177, rel_tol=1e-6)
    assert math.isclose(bpb_b, 0.8720555303, rel_tol=1e-6)
    # Apesar de PPL_B > PPL_A, o Modelo B comprime melhor o texto (menor BPB)!
    assert ppl_b > ppl_a and bpb_b < bpb_a


def verify_ngram_combinatorics() -> None:
    """Valida contagens combinatorias de modelos n-gramas na Secao 3."""
    v = 50_000
    n = 5
    free_params = (v - 1) * (v ** (n - 1))
    approx = v ** n
    assert approx == 312_500_000_000_000_000_000_000  # 3.125e23
    assert math.isclose(free_params / approx, 1.0 - 1.0 / v, rel_tol=1e-12)
    # Para 100 tokens com V=50_000: log10(50000^100) = 100 * log10(50000) ~= 469.897
    log10_seqs = 100.0 * math.log10(v)
    assert math.isclose(log10_seqs, 469.8970004336, rel_tol=1e-6)


def verify_ex_1() -> None:
    """Valida Exercicio 1 (cap01-ex-01, warmup)."""
    probs = [0.20, 0.50, 0.10, 0.25, 0.40]
    n_bytes = 20
    joint = float(np.prod(probs))
    # 0.2 * 0.5 * 0.1 * 0.25 * 0.4 = 0.001 = 1e-3
    assert math.isclose(joint, 1e-3, rel_tol=1e-12)

    total_nll_nats = float(-math.log(joint))
    nll_nats = nll_from_probs(probs)
    ce_bits = nll_nats / math.log(2.0)
    ppl = perplexity_from_nll(nll_nats)
    bpb = bpb_from_total_nll(total_nll_nats, n_bytes)

    assert math.isclose(total_nll_nats, 6.907755278982137, rel_tol=1e-9)
    assert math.isclose(nll_nats, 1.3815510557964274, rel_tol=1e-9)
    assert math.isclose(ce_bits, 1.9931568569324172, rel_tol=1e-9)
    # PPL = (1000)^(1/5) = 10^(3/5) ~= 3.9810717
    assert math.isclose(ppl, 10.0 ** 0.6, rel_tol=1e-12)
    assert math.isclose(ppl, 3.9810717055349722, rel_tol=1e-9)
    assert math.isclose(bpb, 0.4982892142331043, rel_tol=1e-9)


def verify_ex_2() -> None:
    """Valida Exercicio 2 (cap01-ex-02, fading): unigrama vs. bigrama com suavizacao de Laplace."""
    # Minicorpus de treino (4 frases com <bos> e <eos>):
    train_sents = [
        ["<bos>", "o", "gato", "dorme", "<eos>"],
        ["<bos>", "o", "gato", "corre", "<eos>"],
        ["<bos>", "o", "cão", "dorme", "<eos>"],
        ["<bos>", "o", "cão", "late", "<eos>"],
    ]
    # Vocabulario de predicao (excluindo <bos>, incluindo <eos>):
    vocab = ["o", "gato", "cão", "dorme", "corre", "late", "<eos>"]
    v_size = len(vocab)
    assert v_size == 7

    # Contagens unigramas (tokens preditos, sem <bos>)
    uni_counts: Dict[str, int] = {w: 0 for w in vocab}
    for sent in train_sents:
        for tok in sent[1:]:
            uni_counts[tok] += 1
    total_pred_tokens = sum(uni_counts.values())
    assert total_pred_tokens == 16
    assert uni_counts == {
        "o": 4,
        "gato": 2,
        "cão": 2,
        "dorme": 2,
        "corre": 1,
        "late": 1,
        "<eos>": 4,
    }

    # Contagens bigramas e contextos
    bi_counts: Dict[Tuple[str, str], int] = {}
    ctx_counts: Dict[str, int] = {}
    for sent in train_sents:
        for a, b in zip(sent[:-1], sent[1:]):
            bi_counts[(a, b)] = bi_counts.get((a, b), 0) + 1
            ctx_counts[a] = ctx_counts.get(a, 0) + 1

    # Frase de teste: "<bos> o gato late <eos>" (4 tokens preditos: o, gato, late, <eos>)
    test_sent = ["<bos>", "o", "gato", "late", "<eos>"]
    t_test = len(test_sent) - 1
    assert t_test == 4

    # Modelo Unigrama (suavizado Laplace alpha=1): p(w) = (c(w) + 1) / (N + V)
    uni_probs = [(uni_counts[w] + 1) / (total_pred_tokens + v_size) for w in test_sent[1:]]
    # Numeradores: o=5, gato=3, late=2, <eos>=5; denominador = 16 + 7 = 23
    assert [round(p * 23) for p in uni_probs] == [5, 3, 2, 5]
    nll_uni = nll_from_probs(uni_probs)
    ppl_uni = perplexity_from_nll(nll_uni)

    # Modelo Bigrama (suavizado Laplace alpha=1): p(b|a) = (c(a,b) + 1) / (c(a) + V)
    bi_probs = []
    bi_fracs = []
    for a, b in zip(test_sent[:-1], test_sent[1:]):
        num = bi_counts.get((a, b), 0) + 1
        den = ctx_counts.get(a, 0) + v_size
        bi_probs.append(num / den)
        bi_fracs.append((num, den))
    # (<bos>, o): (4+1)/(4+7) = 5/11
    # (o, gato): (2+1)/(4+7) = 3/11
    # (gato, late): (0+1)/(2+7) = 1/9   <-- bigrama inedito no treino!
    # (late, <eos>): (1+1)/(1+7) = 2/8 = 1/4
    assert bi_fracs == [(5, 11), (3, 11), (1, 9), (2, 8)]

    nll_bi = nll_from_probs(bi_probs)
    ppl_bi = perplexity_from_nll(nll_bi)

    assert math.isclose(nll_uni, 1.8828353924050858, rel_tol=1e-9)
    assert math.isclose(ppl_uni, 6.572112988307239, rel_tol=1e-9)
    assert math.isclose(nll_bi, 1.4178148207376604, rel_tol=1e-9)
    assert math.isclose(ppl_bi, 4.1280899606613035, rel_tol=1e-9)
    assert ppl_bi < ppl_uni


def verify_ex_3() -> None:
    """Valida Exercicio 3 (cap01-ex-03, application): comparacao justa e PPL critica."""
    ppl_1, bpt_1 = 11.5, 3.6
    ppl_2, bpt_2 = 16.0, 4.7

    bpb_1 = bpb_from_ppl_and_bytes_per_token(ppl_1, bpt_1)
    bpb_2 = bpb_from_ppl_and_bytes_per_token(ppl_2, bpt_2)

    assert math.isclose(bpb_1, 0.9787672100, rel_tol=1e-6)
    assert math.isclose(bpb_2, 0.8510638298, rel_tol=1e-6)
    assert bpb_2 < bpb_1

    # PPL critica do Modelo 2 para empatar em BPB com Modelo 1:
    # log2(PPL_2*) / bpt_2 = log2(PPL_1) / bpt_1  =>  PPL_2* = PPL_1^(bpt_2 / bpt_1)
    ppl_2_crit = ppl_1 ** (bpt_2 / bpt_1)
    assert math.isclose(ppl_2_crit, 24.2549262388, rel_tol=1e-6)
    assert math.isclose(bpb_from_ppl_and_bytes_per_token(ppl_2_crit, bpt_2), bpb_1, rel_tol=1e-12)


def verify_ex_4() -> None:
    """Valida Exercicio 4 (cap01-ex-04, diagnosis): vies de media aritmetica de PPLs."""
    # Frase 1: T_1 = 2 tokens, NLL media = ln(4) => PPL_1 = 4.0
    # Frase 2: T_2 = 6 tokens, NLL media = ln(16) => PPL_2 = 16.0
    t1, ppl_1 = 2, 4.0
    t2, ppl_2 = 6, 16.0

    # Erro 1: media aritmetica simples das perplexidades por frase
    ppl_arith_simple = 0.5 * (ppl_1 + ppl_2)
    assert math.isclose(ppl_arith_simple, 10.0, rel_tol=1e-12)

    # Erro 2: media aritmetica ponderada por comprimento das perplexidades
    ppl_arith_weighted = (t1 * ppl_1 + t2 * ppl_2) / (t1 + t2)
    assert math.isclose(ppl_arith_weighted, 13.0, rel_tol=1e-12)

    # Correto: exponencial da NLL media global sobre todos os T_1 + T_2 = 8 tokens
    nll_global = (t1 * math.log(ppl_1) + t2 * math.log(ppl_2)) / (t1 + t2)
    ppl_corpus_correct = math.exp(nll_global)
    # 4^(2/8) * 16^(6/8) = 4^(1/4) * 16^(3/4) = sqrt(2) * 8 = 8 * sqrt(2) ~= 11.3137085
    assert math.isclose(ppl_corpus_correct, 8.0 * math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(ppl_corpus_correct, 11.313708498984761, rel_tol=1e-9)

    # Pela desigualdade de Jensen estrita (exp e estritamente convexa), a media ponderada das PPLs
    # sempre superestima a perplexidade real do corpus quando as NLLs diferem:
    assert ppl_arith_weighted > ppl_corpus_correct


def verify_ex_5() -> None:
    """Valida Exercicio 5 (cap01-ex-05, proof): PPL sob erro unico e gradiente da NLL."""
    # Parte (a): T = 10, p = 1 em 9 posicoes e p = eps = 1e-4 em 1 posicao
    t_len = 10
    eps = 1e-4
    probs = [1.0] * (t_len - 1) + [eps]
    ppl = perplexity_from_nll(nll_from_probs(probs))
    expected_ppl = eps ** (-1.0 / t_len)  # 10^(4/10) = 10^0.4 ~= 2.5118864
    assert math.isclose(ppl, expected_ppl, rel_tol=1e-12)
    assert math.isclose(ppl, 2.51188643150958, rel_tol=1e-9)

    # Parte (b): verificacao por diferencas finitas de grad_z (-log softmax(z)_y) = p - e_y
    z = np.array([1.2, -0.5, 2.3, 0.1, -1.4], dtype=float)
    target = 2  # 0-based

    def loss_fn(logits: np.ndarray) -> float:
        shifted = logits - np.max(logits)
        log_sum_exp = np.log(np.sum(np.exp(shifted)))
        return float(-(shifted[target] - log_sum_exp))

    shifted = z - np.max(z)
    p = np.exp(shifted) / np.sum(np.exp(shifted))
    one_hot = np.zeros_like(z)
    one_hot[target] = 1.0
    grad_analytic = p - one_hot

    h = 1e-6
    grad_numeric = np.zeros_like(z)
    for i in range(len(z)):
        z_plus = z.copy()
        z_minus = z.copy()
        z_plus[i] += h
        z_minus[i] -= h
        grad_numeric[i] = (loss_fn(z_plus) - loss_fn(z_minus)) / (2.0 * h)

    assert np.allclose(grad_analytic, grad_numeric, atol=1e-8)
    assert math.isclose(float(np.sum(grad_analytic)), 0.0, abs_tol=1e-12)


def main() -> None:
    verify_chart_ppl_entropia()
    verify_worked_example_1()
    verify_checkpoint_1()
    verify_ngram_combinatorics()
    verify_ex_1()
    verify_ex_2()
    verify_ex_3()
    verify_ex_4()
    verify_ex_5()
    print("OK: todas as verificacoes computacionais do Capitulo 01 passaram.")


if __name__ == "__main__":
    main()
