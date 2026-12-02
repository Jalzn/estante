"""Script de verificacao computacional do Capitulo 02 (cap02.yaml).

Valida 100% dos calculos e algoritmos do capitulo:
- Exemplo 2.1 (cap02-ex-trab-bpe-manual): 4 fusoes BPE em minicorpus em portugues;
- Armadilha da ordem de merges na inferencia (rank vs. frequencia local);
- Codewalk executavel ByteLevelBPE (cap02-code-bpe-utf8) com round-trip UTF-8 acentuado;
- Contagens UTF-8 e fertilidade em portugues vs. ingles (Secao 4 e Checkpoint 1);
- Todos os 5 exercicios regulares (cap02-ex-01 a cap02-ex-05).
"""

from collections import Counter
import math
import re
from typing import Dict, List, Tuple


class ByteLevelBPE:
    """Implementacao didatica autocontida de BPE em nivel de bytes UTF-8 (Python 3.9+)."""

    # Padrao de pre-tokenizacao simplificado (espaco opcional + letras, blocos de 1-3 digitos ou pontuacao)
    PRETOKEN_PATTERN = re.compile(
        r" ?[A-Za-zÀ-ÖØ-öø-ÿ]+| ?\d{1,3}| ?[^\sA-Za-zÀ-ÖØ-öø-ÿ\d]+|\s+"
    )

    def __init__(self) -> None:
        self.merges: Dict[Tuple[int, int], int] = {}
        self.ranks: Dict[Tuple[int, int], int] = {}
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @staticmethod
    def _merge_pair(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        out: List[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text: str, num_merges: int) -> None:
        chunks = self.PRETOKEN_PATTERN.findall(text)
        seqs: List[List[int]] = [list(chunk.encode("utf-8")) for chunk in chunks]

        self.merges = {}
        self.ranks = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        for step in range(num_merges):
            counts: Dict[Tuple[int, int], int] = {}
            for seq in seqs:
                for pair in zip(seq, seq[1:]):
                    counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            # Maior frequencia; desempate deterministico pelo menor par lexicografico
            best_pair = min(counts.keys(), key=lambda p: (-counts[p], p))
            if counts[best_pair] < 2:
                break
            new_id = 256 + step
            self.merges[best_pair] = new_id
            self.ranks[best_pair] = step
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            seqs = [self._merge_pair(seq, best_pair, new_id) for seq in seqs]

    def _encode_chunk(self, chunk_bytes: bytes) -> List[int]:
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            # Aplica SEMPRE o par presente com menor rank (ordem de criacao no treino)
            best_pair = None
            best_rank = None
            for pair in zip(ids, ids[1:]):
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = self._merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for chunk in self.PRETOKEN_PATTERN.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def decode(self, ids: List[int]) -> str:
        raw = b"".join(self.vocab[idx] for idx in ids)
        return raw.decode("utf-8", errors="replace")


def apply_merge_seq(seq: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """Substitui ocorrencias nao sobrepostas de pair por new_id da esquerda para a direita."""
    out: List[int] = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == pair[0] and seq[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def verify_worked_example_1() -> None:
    """Valida Exemplo 2.1 (cap02-ex-trab-bpe-manual): 4 fusoes BPE em minicorpus PT."""
    corpus: List[Tuple[str, int]] = [("cada", 3), ("casa", 2), ("caso", 2), ("camada", 2)]
    seqs: List[Tuple[List[int], int]] = [(list(w.encode("utf-8")), c) for w, c in corpus]
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    t0 = sum(len(s) * c for s, c in seqs)
    assert t0 == 40

    expected_steps = [
        ((ord("c"), ord("a")), 9, 256, b"ca", 31),
        ((ord("d"), ord("a")), 5, 257, b"da", 26),
        ((256, ord("s")), 4, 258, b"cas", 22),
        ((256, 257), 3, 259, b"cada", 19),
    ]

    for exp_pair, exp_cnt, exp_id, exp_bytes, exp_t in expected_steps:
        counts: Counter = Counter()
        for s, mult in seqs:
            for pair in zip(s, s[1:]):
                counts[pair] += mult
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        best_pair, best_cnt = ordered[0]
        # Garante vencedor unico estrito (sem empate no topo)
        assert ordered[0][1] > ordered[1][1]
        assert best_pair == exp_pair
        assert best_cnt == exp_cnt

        vocab[exp_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
        assert vocab[exp_id] == exp_bytes
        seqs = [(apply_merge_seq(s, best_pair, exp_id), mult) for s, mult in seqs]
        t_now = sum(len(s) * c for s, c in seqs)
        assert t_now == exp_t

    # Segmentacao final apos 4 fusoes
    final_tokens = [[vocab[x].decode("utf-8") for x in s] for s, _ in seqs]
    assert final_tokens == [
        ["cada"],
        ["cas", "a"],
        ["cas", "o"],
        ["ca", "m", "a", "da"],
    ]
    compression_ratio = t0 / 19.0
    reduction_pct = (t0 - 19) / t0 * 100.0
    assert math.isclose(compression_ratio, 2.1052631579, rel_tol=1e-6)
    assert math.isclose(reduction_pct, 52.5, rel_tol=1e-12)


def verify_codewalk_bpe() -> None:
    """Valida o codewalk executavel cap02-code-bpe-utf8 (treino, encode, decode UTF-8)."""
    corpus = (
        "atenção ação coração programação atenção ação coração "
        "programação em São Paulo atenção à programação e à ação "
        "coração da atenção na programação em São Paulo"
    )
    tok = ByteLevelBPE()
    tok.train(corpus, num_merges=25)

    sample = "Atenção: coração, ação e programação em São Paulo!"
    ids = tok.encode(sample)
    decoded = tok.decode(ids)
    assert decoded == sample
    assert len(ids) < len(sample.encode("utf-8"))

    # Round-trip tambem com texto inedito (emojis e acentos ausentes do corpus de treino)
    unseen = "Ônibus à noite em Florianópolis — 100% UTF-8 🚀"
    assert tok.decode(tok.encode(unseen)) == unseen


def verify_utf8_and_checkpoint_1() -> None:
    """Valida exemplos UTF-8 da Secao 4 e Checkpoint 1 (cap02-chk-utf8-fertilidade)."""
    acao = "ação"
    coracao = "coração"
    programacao = "programação"
    heart = "heart"

    assert len(acao) == 4 and len(acao.encode("utf-8")) == 6
    assert len(coracao) == 7 and len(coracao.encode("utf-8")) == 9
    assert len(programacao) == 11 and len(programacao.encode("utf-8")) == 13
    assert len(heart) == 5 and len(heart.encode("utf-8")) == 5

    # Codigos hexadecimais UTF-8 dos caracteres acentuados
    assert "ç".encode("utf-8") == bytes([0xC3, 0xA7])
    assert "ã".encode("utf-8") == bytes([0xC3, 0xA3])
    assert "á".encode("utf-8") == bytes([0xC3, 0xA1])
    assert "é".encode("utf-8") == bytes([0xC3, 0xA9])

    # Comparacao de fertilidade: 1.80 vs 1.25 -> +44% tokens, (1.44)^2 = 2.0736x em O(T^2)
    ratio = 1.80 / 1.25
    assert math.isclose(ratio, 1.44, rel_tol=1e-12)
    assert math.isclose(ratio ** 2, 2.0736, rel_tol=1e-12)


def verify_ex_1() -> None:
    """Valida Exercicio 1 (cap02-ex-01, warmup): UTF-8 e fertilidade PT vs EN."""
    pt = "A programação de atenção é rápida."
    en = "Attention programming is fast."

    assert len(pt) == 34
    assert len(pt.encode("utf-8")) == 40  # 6 caracteres de 2 bytes: ç, ã, ç, ã, é, á
    assert len(en) == 30
    assert len(en.encode("utf-8")) == 30  # 100% ASCII

    pt_words = 6  # A, programação, de, atenção, é, rápida
    en_words = 4  # Attention, programming, is, fast
    # Supondo segmentacoes dadas no enunciado: 11 tokens em PT (excluindo ponto: 10) vs 5 tokens em EN (com ponto)
    # Vamos definir de forma explicita com pontuacao incluida: 12 tokens para PT e 6 tokens para EN
    # Ou fertilidade por palavra: 12/6 = 2.00 tok/palavra em PT vs 5/4 = 1.25 tok/palavra em EN
    t_pt = 12
    t_en = 5
    fert_pt = t_pt / pt_words
    fert_en = t_en / en_words
    assert math.isclose(fert_pt, 2.0, rel_tol=1e-12)
    assert math.isclose(fert_en, 1.25, rel_tol=1e-12)
    assert math.isclose(t_pt / t_en, 2.4, rel_tol=1e-12)
    assert math.isclose((t_pt / t_en) ** 2, 5.76, rel_tol=1e-12)


def verify_ex_2() -> None:
    """Valida Exercicio 2 (cap02-ex-02, fading): codificacao BPE por rank em 'bananada'."""
    merges = {
        (ord("a"), ord("n")): (256, 0),
        (ord("n"), ord("a")): (257, 1),
        (256, 256): (258, 2),
        (ord("d"), ord("a")): (259, 3),
    }
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    vocab[256] = b"an"
    vocab[257] = b"na"
    vocab[258] = b"anan"
    vocab[259] = b"da"

    seq = list(b"bananada")
    assert len(seq) == 8
    trace: List[List[str]] = [[vocab[x].decode("utf-8") for x in seq]]

    while True:
        cands = [(merges[p][1], p) for p in zip(seq, seq[1:]) if p in merges]
        if not cands:
            break
        _, best_p = min(cands)
        seq = apply_merge_seq(seq, best_p, merges[best_p][0])
        trace.append([vocab[x].decode("utf-8") for x in seq])

    assert trace == [
        ["b", "a", "n", "a", "n", "a", "d", "a"],
        ["b", "an", "an", "a", "d", "a"],
        ["b", "anan", "a", "d", "a"],
        ["b", "anan", "a", "da"],
    ]
    assert seq == [ord("b"), 258, ord("a"), 259]
    assert b"".join(vocab[x] for x in seq) == b"bananada"


def verify_ex_3() -> None:
    """Valida Exercicio 3 (cap02-ex-03, engineering): V final e memoria da matriz de embeddings."""
    # Vocabulario: 256 bytes + 127_744 merges + 256 tokens especiais = 128_256
    base_bytes = 256
    num_merges = 127_744
    num_special = 256
    v_large = base_bytes + num_merges + num_special
    assert v_large == 128_256

    v_small = 32_000
    d = 4096
    bytes_per_bf16 = 2

    params_small = v_small * d
    params_large = v_large * d
    mem_small_bytes = params_small * bytes_per_bf16
    mem_large_bytes = params_large * bytes_per_bf16

    assert params_small == 131_072_000
    assert params_large == 525_336_576
    assert mem_small_bytes == 262_144_000
    assert mem_large_bytes == 1_050_673_152

    mem_small_mib = mem_small_bytes / (1024 ** 2)
    mem_large_mib = mem_large_bytes / (1024 ** 2)
    delta_mib = mem_large_mib - mem_small_mib

    assert math.isclose(mem_small_mib, 250.0, rel_tol=1e-12)
    assert math.isclose(mem_large_mib, 1002.0, rel_tol=1e-12)
    assert math.isclose(delta_mib, 752.0, rel_tol=1e-12)
    assert math.isclose(mem_large_bytes / (1024 ** 3), 0.978515625, rel_tol=1e-9)

    # Verifica regex de digitos (1 a 3 digitos)
    digit_re = re.compile(r"\d{1,3}")
    assert digit_re.findall("1234567") == ["123", "456", "7"]


def verify_ex_4() -> None:
    """Valida Exercicio 4 (cap02-ex-04, diagnosis): contraexemplo rank vs. frequencia local."""
    merges = {
        (ord("a"), ord("b")): (256, 0),
        (ord("b"), ord("c")): (257, 1),
        (256, ord("c")): (258, 2),
    }
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    vocab[256] = b"ab"
    vocab[257] = b"bc"
    vocab[258] = b"abc"

    text = "abcbc"

    # Algoritmo correto: menor rank
    seq_rank = list(text.encode("utf-8"))
    while True:
        cands = [(merges[p][1], p) for p in zip(seq_rank, seq_rank[1:]) if p in merges]
        if not cands:
            break
        _, best_p = min(cands)
        seq_rank = apply_merge_seq(seq_rank, best_p, merges[best_p][0])

    # Algoritmo bugado: maior frequencia na entrada
    seq_freq = list(text.encode("utf-8"))
    while True:
        counts = Counter(p for p in zip(seq_freq, seq_freq[1:]) if p in merges)
        if not counts:
            break
        best_p = max(counts.items(), key=lambda kv: (kv[1], -merges[kv[0]][1]))[0]
        seq_freq = apply_merge_seq(seq_freq, best_p, merges[best_p][0])

    tokens_rank = [vocab[x].decode("utf-8") for x in seq_rank]
    tokens_freq = [vocab[x].decode("utf-8") for x in seq_freq]

    assert tokens_rank == ["abc", "bc"]
    assert seq_rank == [258, 257]
    assert tokens_freq == ["a", "bc", "bc"]
    assert seq_freq == [ord("a"), 257, 257]
    assert seq_rank != seq_freq


def verify_ex_5() -> None:
    """Valida Exercicio 5 (cap02-ex-05, interleaved): fertilidade BPE vs. PPL e BPB (cap01)."""
    n_bytes = 12_000
    n_words = 2_000

    f_a, l_a = 1.80, 1.65
    f_b, l_b = 1.35, 2.05

    t_a = int(round(n_words * f_a))
    t_b = int(round(n_words * f_b))
    assert t_a == 3_600
    assert t_b == 2_700

    ppl_a = math.exp(l_a)
    ppl_b = math.exp(l_b)
    assert math.isclose(ppl_a, 5.206979827179849, rel_tol=1e-9)
    assert math.isclose(ppl_b, 7.767901106208922, rel_tol=1e-9)

    total_nll_a = t_a * l_a
    total_nll_b = t_b * l_b
    assert math.isclose(total_nll_a, 5940.0, rel_tol=1e-12)
    assert math.isclose(total_nll_b, 5535.0, rel_tol=1e-12)

    bpb_a = total_nll_a / (n_bytes * math.log(2.0))
    bpb_b = total_nll_b / (n_bytes * math.log(2.0))
    assert math.isclose(bpb_a, 0.7141340452400369, rel_tol=1e-9)
    assert math.isclose(bpb_b, 0.6654430876100343, rel_tol=1e-9)

    # Paradoxo: Modelo B tem PPL maior (7.77 > 5.21), mas BPB menor (0.6654 < 0.7141) e 25% menos tokens!
    assert ppl_b > ppl_a
    assert bpb_b < bpb_a
    assert math.isclose((t_a - t_b) / t_a, 0.25, rel_tol=1e-12)


def main() -> None:
    verify_worked_example_1()
    verify_codewalk_bpe()
    verify_utf8_and_checkpoint_1()
    verify_ex_1()
    verify_ex_2()
    verify_ex_3()
    verify_ex_4()
    verify_ex_5()
    print("OK: todas as verificacoes computacionais do Capitulo 02 passaram.")


if __name__ == "__main__":
    main()
