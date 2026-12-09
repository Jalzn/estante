from __future__ import annotations

import itertools
import json
import math
import os
from fractions import Fraction
from typing import Dict, List


def poly_mul(a: List[int], b: List[int], deg: int) -> List[int]:
    """Produto de Cauchy truncado ate grau deg em R[[x]]."""
    out = [0] * (deg + 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            if i + j <= deg:
                out[i + j] += ai * bj
    return out


def catalan_closed(n: int) -> int:
    """n-esimo numero de Catalan pela formula fechada C_n = C(2n, n) / (n + 1)."""
    return math.comb(2 * n, n) // (n + 1)


def catalan_convolution(n_max: int) -> List[int]:
    """Calcula C_0..C_{n_max} pela recorrencia de convolucao."""
    c: List[int] = [1]
    for n in range(n_max):
        c.append(sum(c[k] * c[n - k] for k in range(n + 1)))
    return c


def birthday_collision(m: int, k: int) -> Fraction:
    """Probabilidade exata de ao menos uma colisao para k itens em m gavetas."""
    no_hit = Fraction(1, 1)
    for j in range(k):
        no_hit *= Fraction(m - j, m)
    return 1 - no_hit


def verify_prose_and_pitfalls() -> None:
    """Confirma contas da prosa, tabela de FGOs, Catalan, aniversario e pitfalls."""
    # Serie geometrica e inversa formal (1 - x) * sum x^n = 1
    deg = 12
    one_minus_x = [1, -1]
    geom = [1] * (deg + 1)
    assert poly_mul(one_minus_x, geom, deg) == [1] + [0] * deg

    # Teorema Binomial Generalizado para k = 1, 2, 3, 4
    for k in range(1, 5):
        f = [1] * (deg + 1)
        prod = [1]
        for _ in range(k):
            prod = poly_mul(prod, f, deg)
        expected = [math.comb(n + k - 1, k - 1) for n in range(deg + 1)]
        assert prod == expected

    # Fibonacci via FGO: F(x) = x / (1 - x - x^2)
    fib = [0, 1]
    for _ in range(10):
        fib.append(fib[-1] + fib[-2])
    denom_fib = [1, -1, -1]
    assert poly_mul(denom_fib, fib, 10) == [0, 1] + [0] * 9
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    psi = (1.0 - math.sqrt(5.0)) / 2.0
    for n in range(11):
        binet = (phi**n - psi**n) / math.sqrt(5.0)
        assert abs(binet - fib[n]) < 1e-10

    # Catalan: caminhos de Dyck por enumeracao direta em n = 0..5
    for n in range(6):
        dyck = 0
        for steps in itertools.combinations(range(2 * n), n):
            east = set(steps)
            bal = 0
            ok = True
            for idx in range(2 * n):
                bal += 1 if idx in east else -1
                if bal < 0:
                    ok = False
                    break
            if ok:
                dyck += 1
        assert dyck == catalan_closed(n) == math.comb(2 * n, n) - math.comb(2 * n, n + 1)

    # Identidade binomial usada na prova de Catalan: C(1/2, m) * (-4)^m = -2/m * C(2m-2, m-1)
    for m in range(1, 10):
        binom_half = Fraction(1, 1)
        for j in range(m):
            binom_half *= Fraction(1, 2) - j
        binom_half /= math.factorial(m)
        lhs = binom_half * ((-4) ** m)
        rhs = Fraction(-2 * math.comb(2 * m - 2, m - 1), m)
        assert lhs == rhs

    # Dois dados honestos: independencia de soma=7 vs 1o dado=4; dependencia de soma=8 vs 1o dado=4
    dice = [(a, b) for a in range(1, 7) for b in range(1, 7)]
    p_s7 = Fraction(sum(1 for a, b in dice if a + b == 7), 36)
    p_s8 = Fraction(sum(1 for a, b in dice if a + b == 8), 36)
    p_a4 = Fraction(sum(1 for a, b in dice if a == 4), 36)
    p_s7_a4 = Fraction(sum(1 for a, b in dice if a + b == 7 and a == 4), 36)
    p_s8_a4 = Fraction(sum(1 for a, b in dice if a + b == 8 and a == 4), 36)
    assert p_s7_a4 == p_s7 * p_a4 == Fraction(1, 36)
    assert p_s8_a4 == Fraction(1, 36) != p_s8 * p_a4 == Fraction(5, 216)

    # Paradoxo do aniversario: m = 365, k = 22 e k = 23, e hash 32-bit
    p22 = float(birthday_collision(365, 22))
    p23 = float(birthday_collision(365, 23))
    assert abs(p22 - 0.4756953) < 1e-6
    assert abs(p23 - 0.5072972) < 1e-6
    assert math.comb(23, 2) == 253
    thresh_32 = math.sqrt(2.0 * (2**32) * math.log(2.0))
    assert round(thresh_32) == 77163

    # Pitfall E[X+Y] vs E[XY] na moeda justa
    e_x = Fraction(1, 2)
    e_y = Fraction(1, 2)
    e_sum = Fraction(1, 1)
    e_prod = Fraction(0, 1)
    assert e_sum == e_x + e_y
    assert e_prod != e_x * e_y


def verify_we_troco_fgo() -> None:
    """Exemplo 15.1: G(x) = (1 + x + x^2) / (1 - x^2)^2 -> [x^10]=11, [x^11]=6."""
    deg = 14
    f_a = [1 if i % 2 == 0 else 0 for i in range(deg + 1)]
    f_b = [1, 1, 1] + [0] * (deg - 2)
    f_c = [1 if i % 2 == 0 else 0 for i in range(deg + 1)]
    g = poly_mul(poly_mul(f_a, f_b, deg), f_c, deg)

    assert g[10] == 11
    assert g[11] == 6

    # Conferencia por contagem exaustiva de triplas (a, b, c)
    for n in range(deg + 1):
        brute = sum(
            1
            for a in range(0, n + 1, 2)
            for b in range(0, 3)
            for c in range(0, n // 2 + 1)
            if a + b + 2 * c == n
        )
        assert brute == g[n]


def verify_chk_fgo_extracao() -> float:
    """Checkpoint 1: [x^6] x^2 / (1 - x)^3 = C(6, 2) = 15."""
    ans = math.comb(4 + 3 - 1, 3 - 1)
    assert ans == 15
    # Contagem direta de y1 + y2 + y3 = 6 com y1 >= 2
    brute = sum(
        1
        for y1 in range(2, 7)
        for y2 in range(0, 7)
        for y3 in range(0, 7)
        if y1 + y2 + y3 == 6
    )
    assert brute == ans
    # Traps: 28 = C(8,2), 10 = C(5,2), 21 = C(7,2)
    assert math.comb(8, 2) == 28
    assert math.comb(5, 2) == 10
    assert math.comb(7, 2) == 21
    return float(ans)


def verify_codewalk() -> None:
    """Espelho do codewalk cap15-code-fgo-catalan-aniversario."""
    deg = 8
    c_rec = catalan_convolution(deg)
    c_closed = [math.comb(2 * n, n) // (n + 1) for n in range(deg + 1)]
    assert c_rec == c_closed == [1, 1, 2, 5, 14, 42, 132, 429, 1430]

    c_sq = poly_mul(c_rec, c_rec, deg)
    x_c_sq = [0] + c_sq[:deg]
    residual = [x_c_sq[n] - c_rec[n] + (1 if n == 0 else 0) for n in range(deg + 1)]
    assert residual == [0] * (deg + 1)

    p22 = birthday_collision(365, 22)
    p23 = birthday_collision(365, 23)
    assert float(p22) < 0.5 < float(p23)


def verify_we_linearidade_rede() -> None:
    """Exemplo 15.2: pontos fixos E[X] = 1 e pares adjacentes falhos E[Y] = 9/16."""
    # (a) Enumeracao exata em S_n para n = 1..6
    for n in range(1, 7):
        total_fixed = 0
        count = 0
        for perm in itertools.permutations(range(n)):
            total_fixed += sum(1 for i, v in enumerate(perm) if v == i)
            count += 1
        assert Fraction(total_fixed, count) == Fraction(1, 1)

    # (b) Enumeracao exata das 2^10 configuracoes de falha com p = 1/4
    p = Fraction(1, 4)
    q = 1 - p
    expected_adj = Fraction(0, 1)
    for bits in itertools.product((0, 1), repeat=10):
        k = sum(bits)
        prob = (p**k) * (q ** (10 - k))
        adj = sum(1 for i in range(9) if bits[i] == 1 and bits[i + 1] == 1)
        expected_adj += adj * prob
    assert expected_adj == Fraction(9, 16)
    assert float(expected_adj) == 0.5625


def verify_chk_esperanca_inversoes() -> float:
    """Checkpoint 2: numero esperado de inversoes em S_10 = C(10, 2) / 2 = 22.5."""
    # Conferencia por enumeracao em S_n para n = 2..6
    for n in range(2, 7):
        total_inv = 0
        count = 0
        for perm in itertools.permutations(range(n)):
            total_inv += sum(
                1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j]
            )
            count += 1
        assert Fraction(total_inv, count) == Fraction(math.comb(n, 2), 2)

    ans = Fraction(math.comb(10, 2), 2)
    assert ans == Fraction(45, 2)
    assert float(ans) == 22.5
    # Traps: 45, 4.5, 25
    assert math.comb(10, 2) == 45
    assert 9 / 2 == 4.5
    assert (10**2) / 4 == 25.0
    return float(ans)


def verify_ex_01() -> float:
    """Ex 1: A(x) = (2 - x)/((1 - 2x)(1 - x)); [x^7] x^3 / (1 - x)^4 = 35."""
    deg = 10
    # (a) Conferir (1 - 3x + 2x^2) * A(x) = 2 - x
    a_seq = [3 * (2**n) - 1 for n in range(deg + 1)]
    denom = [1, -3, 2]
    assert poly_mul(denom, a_seq, deg) == [2, -1] + [0] * (deg - 1)

    # (b) [x^7] x^3 / (1 - x)^4 = C(7, 3) = 35
    ans = math.comb(4 + 4 - 1, 4 - 1)
    assert ans == 35
    brute = sum(
        1
        for y1 in range(3, 8)
        for y2 in range(0, 8)
        for y3 in range(0, 8)
        for y4 in range(0, 8)
        if y1 + y2 + y3 + y4 == 7
    )
    assert brute == ans
    # Traps: 120 = C(10,3), 20 = C(6,3), 56 = C(8,3)
    assert math.comb(10, 3) == 120
    assert math.comb(6, 3) == 20
    assert math.comb(8, 3) == 56
    return float(ans)


def verify_ex_02() -> float:
    """Ex 2: a_0=1, a_1=4, a_n = 5a_{n-1} - 6a_{n-2} -> a_n = 2*3^n - 2^n, a_5 = 454."""
    seq = [1, 4]
    for _ in range(2, 10):
        seq.append(5 * seq[-1] - 6 * seq[-2])
    closed = [2 * (3**n) - (2**n) for n in range(10)]
    assert seq == closed
    assert seq[:6] == [1, 4, 14, 46, 146, 454]

    # Conferir (1 - 5x + 6x^2) * A(x) = 1 - x
    assert poly_mul([1, -5, 6], seq, 9) == [1, -1] + [0] * 8

    # Traps: 275 = 3^5 + 2^5, 518 = 2*3^5 + 2^5, 146 = a_4
    assert 3**5 + 2**5 == 275
    assert 2 * (3**5) + 2**5 == 518
    assert seq[4] == 146
    return float(seq[5])


def verify_ex_03() -> float:
    """Ex 3: m=20, k=6 -> P(colisao) = 11279/20000 = 0.56395; E[Z] = 15/20 = 0.75."""
    p_hit = birthday_collision(20, 6)
    assert p_hit == Fraction(11279, 20000)
    assert abs(float(p_hit) - 0.56395) < 1e-12

    e_z = Fraction(math.comb(6, 2), 20)
    assert e_z == Fraction(3, 4)
    assert float(e_z) == 0.75
    assert e_z > p_hit

    # Aproximacao exponencial do sanity_check
    approx = 1.0 - math.exp(-15.0 / 20.0)
    assert abs(approx - 0.527633) < 1e-5

    # Traps: 0.56395, 0.3, 1.5
    assert abs(6 / 20 - 0.3) < 1e-12
    assert abs((6 * 5) / 20 - 1.5) < 1e-12
    return float(e_z)


def verify_ex_04() -> None:
    """Ex 4: claim_eval sobre invertibilidade em R[[x]], Catalan e E[XY]=E[X]E[Y]."""
    # (a) Inverso formal recursivo de 1 + 2x
    a = [1, 2] + [0] * 8
    b = [Fraction(1, a[0])]
    for n in range(1, 10):
        s = sum(a[k] * b[n - k] for k in range(1, n + 1))
        b.append(-s / a[0])
    assert b == [Fraction((-2) ** n, 1) for n in range(10)]

    # (b) Todo caminho de Dyck de tamanho n >= 1 comeca por E e termina por N
    for n in range(1, 6):
        dyck_words: List[str] = []
        for east_pos in itertools.combinations(range(2 * n), n):
            east_set = set(east_pos)
            word = "".join("E" if i in east_set else "N" for i in range(2 * n))
            bal = 0
            ok = True
            for ch in word:
                bal += 1 if ch == "E" else -1
                if bal < 0:
                    ok = False
                    break
            if ok:
                assert word[0] == "E" and word[-1] == "N"
                dyck_words.append(word)
        assert len(dyck_words) == catalan_closed(n)

    # (c) Contraexemplo Omega = {-1, 0, 1}, X = w, Y = w^2
    omega = [-1, 0, 1]
    e_x = Fraction(sum(w for w in omega), 3)
    e_y = Fraction(sum(w * w for w in omega), 3)
    e_xy = Fraction(sum(w * (w * w) for w in omega), 3)
    assert e_x == 0 and e_y == Fraction(2, 3) and e_xy == e_x * e_y
    p_x0_y1 = Fraction(sum(1 for w in omega if w == 0 and w * w == 1), 3)
    p_x0 = Fraction(sum(1 for w in omega if w == 0), 3)
    p_y1 = Fraction(sum(1 for w in omega if w * w == 1), 3)
    assert p_x0_y1 == 0 != p_x0 * p_y1 == Fraction(2, 9)


def verify_ex_05() -> float:
    """Ex 5: auditoria S_4 (D_4=9, pares fixos E[W]=1/2, recorrencia a_4=15 > C_4=14)."""
    # (1) D_4 = 9
    d4 = sum(
        1
        for perm in itertools.permutations(range(4))
        if all(perm[i] != i for i in range(4))
    )
    assert d4 == 9 and Fraction(d4, 24) == Fraction(3, 8)

    # (2) E[W] em S_n para n = 2..6 (sempre 1/2)
    for n in range(2, 7):
        total_pairs = 0
        count = 0
        for perm in itertools.permutations(range(n)):
            fixed = sum(1 for i, v in enumerate(perm) if v == i)
            total_pairs += math.comb(fixed, 2)
            count += 1
        assert Fraction(total_pairs, count) == Fraction(1, 2)

    # Distribuicao exata em S_4: 1 (4 fixos), 0 (3), 6 (2), 8 (1), 9 (0)
    hist: Dict[int, int] = {k: 0 for k in range(5)}
    for perm in itertools.permutations(range(4)):
        fixed = sum(1 for i, v in enumerate(perm) if v == i)
        hist[fixed] += 1
    assert hist == {0: 9, 1: 8, 2: 6, 3: 0, 4: 1}
    assert (1 * math.comb(4, 2) + 6 * math.comb(2, 2)) == 12

    # (3) a_n = 2*a_{n-1} + 1, a_0 = 0 -> a_n = 2^n - 1, a_4 = 15 > C_4 = 14
    a = [0]
    for _ in range(6):
        a.append(2 * a[-1] + 1)
    assert a == [2**n - 1 for n in range(7)]
    assert poly_mul([1, -3, 2], a, 6) == [0, 1] + [0] * 5
    assert a[4] == 15 and catalan_closed(4) == 14 and a[4] > catalan_closed(4)

    # Traps: 0.375, 1, 1/12
    assert Fraction(6, 16) == Fraction(3, 8)
    assert abs(float(Fraction(1, 12)) - 0.083333) < 1e-5
    return 0.5


def validate_env_numeric_checks(computed_by_block_id: Dict[str, float]) -> None:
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
    verify_prose_and_pitfalls()
    verify_we_troco_fgo()
    chk_fgo = verify_chk_fgo_extracao()
    verify_codewalk()
    verify_we_linearidade_rede()
    chk_inv = verify_chk_esperanca_inversoes()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap15-chk-fgo-extracao": chk_fgo,
        "cap15-chk-esperanca-inversoes": chk_inv,
        "cap15-ex-01": ex01,
        "cap15-ex-02": ex02,
        "cap15-ex-03": ex03,
        "cap15-ex-05": ex05,
    })
    print("cap15_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
