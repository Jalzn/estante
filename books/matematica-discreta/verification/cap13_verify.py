from __future__ import annotations

import itertools
import json
import math
import os
from typing import Dict, List, Sequence, Tuple


def derangement_pie(n: int) -> int:
    """Calcula D_n pela formula de Inclusao-Exclusao: n! * sum_{k=0}^n (-1)^k / k!."""
    total = 0
    n_fact = math.factorial(n)
    for k in range(n + 1):
        term = n_fact // math.factorial(k)
        total += term if k % 2 == 0 else -term
    return total


def derangement_bruteforce(n: int) -> int:
    """Conta permutacoes de {0, ..., n-1} sem pontos fixos por forca bruta."""
    return sum(
        1
        for perm in itertools.permutations(range(n))
        if all(perm[i] != i for i in range(n))
    )


def distinct_prime_factors(n: int) -> List[int]:
    """Retorna os fatores primos distintos de n >= 2 em ordem crescente."""
    factors: List[int] = []
    d = 2
    rem = n
    while d * d <= rem:
        if rem % d == 0:
            factors.append(d)
            while rem % d == 0:
                rem //= d
        d += 1
    if rem > 1:
        factors.append(rem)
    return factors


def euler_phi_pie(n: int) -> int:
    """Calcula phi(n) via Inclusao-Exclusao sobre os fatores primos distintos de n."""
    if n == 1:
        return 1
    primes = distinct_prime_factors(n)
    total = 0
    for r in range(len(primes) + 1):
        sign = 1 if r % 2 == 0 else -1
        for comb in itertools.combinations(primes, r):
            prod = 1
            for p in comb:
                prod *= p
            total += sign * (n // prod)
    return total


def euler_phi_product(n: int) -> int:
    """Calcula phi(n) = n * prod_{p | n} (1 - 1/p) em aritmetica inteira exata."""
    res = n
    for p in distinct_prime_factors(n):
        res = (res // p) * (p - 1)
    return res


def euler_phi_naive(n: int) -> int:
    """Calcula phi(n) diretamente pela definicao."""
    return sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)


def surjections_pie(m: int, n: int) -> int:
    """Calcula S(m, n) = sum_{j=0}^n (-1)^j C(n, j) (n - j)^m."""
    total = 0
    for j in range(n + 1):
        term = math.comb(n, j) * ((n - j) ** m)
        total += term if j % 2 == 0 else -term
    return total


def find_monochromatic_triangle(
    nodes: Sequence[int], edges: Dict[Tuple[int, int], str]
) -> Tuple[Tuple[int, int, int], str] | None:
    """Procura um triangulo monocromatico em uma 2-coloracao dos pares de nodes."""
    for u, v, w in itertools.combinations(nodes, 3):
        c1 = edges[(min(u, v), max(u, v))]
        c2 = edges[(min(u, w), max(u, w))]
        c3 = edges[(min(v, w), max(v, w))]
        if c1 == c2 == c3:
            return (u, v, w), c1
    return None


def longest_monotone_lengths(seq: Sequence[int]) -> Tuple[int, int]:
    """Retorna (maior subsequencia crescente, maior subsequencia decrescente)."""
    n = len(seq)
    inc = [1] * n
    dec = [1] * n
    for j in range(n):
        for i in range(j):
            if seq[i] < seq[j]:
                inc[j] = max(inc[j], inc[i] + 1)
            elif seq[i] > seq[j]:
                dec[j] = max(dec[j], dec[i] + 1)
    return max(inc), max(dec)


def verify_prose_and_pitfalls() -> None:
    """Confirma numeros da prosa, Erdős-Szekeres, Ramsey R(3,3)=6 e pitfalls."""
    # Fratura produtiva e teste de sanidade de Pombos
    assert math.ceil(257 / 256) == 2
    assert math.ceil(25 / 12) == 3

    # Exemplo pequeno de Erdos-Szekeres: a=2, b=2 -> ab+1=5
    assert longest_monotone_lengths([3, 1, 4, 2, 5]) == (3, 2)
    assert longest_monotone_lengths([2, 1, 4, 3]) == (2, 2)

    # Ramsey R(3,3) = 6: contraexemplo C5 em 5 nos (0 triangulos monocromaticos)
    nodes5 = list(range(5))
    c5_edges: Dict[Tuple[int, int], str] = {}
    for u, v in itertools.combinations(nodes5, 2):
        dist = min((v - u) % 5, (u - v) % 5)
        c5_edges[(u, v)] = "seguro" if dist == 1 else "quarentena"
    assert find_monochromatic_triangle(nodes5, c5_edges) is None

    # Exaustivo em 6 nos: toda 2-coloracao das 15 arestas tem triangulo monocromatico
    nodes6 = list(range(6))
    pairs6 = list(itertools.combinations(nodes6, 2))
    assert len(pairs6) == 15
    for mask in range(1 << len(pairs6)):
        edges6 = {
            pair: ("seguro" if (mask >> idx) & 1 else "quarentena")
            for idx, pair in enumerate(pairs6)
        }
        assert find_monochromatic_triangle(nodes6, edges6) is not None

    # Somas prefixas em exemplo concreto n=5
    arr = [4, 7, 2, 9, 1]
    prefixes = [sum(arr[: k + 1]) for k in range(len(arr))]
    rems = [s % 5 for s in prefixes]
    assert prefixes == [4, 11, 13, 22, 23]
    assert rems == [4, 1, 3, 2, 3]
    assert (prefixes[4] - prefixes[2]) == 10 and 10 % 5 == 0

    # Pitfall PIE incompleto para phi(30): parar nos pares da 9 != 8
    assert euler_phi_naive(30) == 8
    assert 30 - (15 + 10 + 6) + (5 + 3 + 2) == 9
    assert 30 - (15 + 10 + 6) + (5 + 3 + 2) - 1 == 8

    # Desarranjos basicos e convencao D_0 = 1
    assert derangement_pie(0) == 1
    assert [derangement_pie(n) for n in range(1, 11)] == [
        0,
        1,
        2,
        9,
        44,
        265,
        1854,
        14833,
        133496,
        1334961,
    ]
    for n in range(1, 8):
        assert derangement_pie(n) == derangement_bruteforce(n)

    # Sobrejecoes: testes de sanidade S(3,2)=6 e S(n,n)=n!
    assert surjections_pie(3, 2) == 6
    for n in range(1, 7):
        assert surjections_pie(n, n) == math.factorial(n)


def verify_table_and_chart_desarranjos() -> None:
    """Confirma 100% dos valores da tabela (n=1..8) e do grafico (n=1..10)."""
    inv_e = math.exp(-1.0)
    assert round(inv_e, 6) == 0.367879

    expected_ratios_10 = [
        0.0,
        0.5,
        0.333333,
        0.375,
        0.366667,
        0.368056,
        0.367857,
        0.367882,
        0.367879,
        0.367879,
    ]
    expected_errors_8 = [
        0.367879,
        0.132121,
        0.034546,
        0.007121,
        0.001213,
        0.000176,
        0.000022,
        0.000003,
    ]
    for n in range(1, 11):
        dn = derangement_pie(n)
        nf = math.factorial(n)
        ratio = dn / nf
        err = abs(ratio - inv_e)
        assert round(ratio, 6) == expected_ratios_10[n - 1], (n, round(ratio, 6))
        assert err < 1.0 / math.factorial(n + 1)
        if n <= 8:
            assert round(err, 6) == expected_errors_8[n - 1], (n, round(err, 6))
    # Erro em n=6 e estritamente menor que 2e-4
    assert abs(derangement_pie(6) / math.factorial(6) - inv_e) < 2e-4


def verify_chk_pombos() -> float:
    """Checkpoint 1: 12 faixas, minimo para garantir >= 4 pacotes em uma faixa = 37."""
    m, k = 12, 4
    ans = (k - 1) * m + 1
    assert ans == 37
    assert math.ceil((ans - 1) / m) == 3
    assert math.ceil(ans / m) == 4
    return float(ans)


def verify_we_chaves_proibidas() -> None:
    """Exemplo 13.1: codigos de 5 bits evitando A1 (00***), A2 (***00) e A3 (*000*)."""
    universe = [format(x, "05b") for x in range(32)]
    a1 = {s for s in universe if s.startswith("00")}
    a2 = {s for s in universe if s.endswith("00")}
    a3 = {s for s in universe if s[1:4] == "000"}

    assert len(universe) == 32
    assert (len(a1), len(a2), len(a3)) == (8, 8, 4)
    assert (len(a1 & a2), len(a1 & a3), len(a2 & a3)) == (2, 2, 2)
    assert len(a1 & a2 & a3) == 1

    valid_pie = (
        len(universe)
        - (len(a1) + len(a2) + len(a3))
        + (len(a1 & a2) + len(a1 & a3) + len(a2 & a3))
        - len(a1 & a2 & a3)
    )
    valid_direct = len(set(universe) - (a1 | a2 | a3))
    assert valid_pie == valid_direct == 17


def verify_we_desarranjos_totiente() -> None:
    """Exemplo 13.2: calculo exato de D_5 = 44 e phi(360) = 96."""
    # D_5 = 44
    d5 = derangement_pie(5)
    assert d5 == 120 - 120 + 60 - 20 + 5 - 1 == 44
    assert d5 == derangement_bruteforce(5)
    assert int(math.floor(math.factorial(5) / math.e + 0.5)) == 44

    # phi(360) = 96
    n = 360
    assert distinct_prime_factors(n) == [2, 3, 5]
    assert (n // 2, n // 3, n // 5) == (180, 120, 72)
    assert (n // 6, n // 10, n // 15) == (60, 36, 24)
    assert n // 30 == 12
    phi_pie = 360 - (180 + 120 + 72) + (60 + 36 + 24) - 12
    assert phi_pie == euler_phi_pie(360) == euler_phi_product(360) == euler_phi_naive(360) == 96


def verify_chk_sobrejecoes() -> float:
    """Checkpoint 2: S(4, 3) = 36."""
    s43 = surjections_pie(4, 3)
    assert s43 == 3 ** 4 - 3 * (2 ** 4) + 3 * (1 ** 4) == 81 - 48 + 3 == 36
    # Forca bruta sobre todas as 3^4 funcoes
    brute = sum(1 for tup in itertools.product(range(3), repeat=4) if len(set(tup)) == 3)
    assert brute == 36
    # Contagem por particao (2, 1, 1): C(4, 2) * 3! = 6 * 6 = 36
    assert math.comb(4, 2) * math.factorial(3) == 36
    return float(s43)


def verify_codewalk_cap13() -> None:
    """Espelho do codewalk cap13-code-pie-ramsey."""
    for n in range(1, 8):
        assert derangement_pie(n) == derangement_bruteforce(n)
    for n in range(1, 501):
        assert euler_phi_pie(n) == euler_phi_product(n) == euler_phi_naive(n)
    assert euler_phi_pie(360) == 96

    # Exemplo de 6 nos com enlaces alternados (triangulo garantido)
    nodes6 = list(range(6))
    edges6 = {
        (u, v): ("seguro" if (u + v) % 2 == 0 else "quarentena")
        for u, v in itertools.combinations(nodes6, 2)
    }
    tri = find_monochromatic_triangle(nodes6, edges6)
    assert tri is not None
    assert tri == ((0, 2, 4), "seguro")


def verify_ex_01() -> float:
    """Ex 1: 256 compartimentos, minimo para garantir >= 4 pacotes = 769."""
    ans = 3 * 256 + 1
    assert ans == 769
    assert math.ceil(768 / 256) == 3
    assert math.ceil(769 / 256) == 4
    return float(ans)


def verify_ex_02() -> float:
    """Ex 2: phi(630) = 144 e S(5, 3) = 150."""
    assert distinct_prime_factors(630) == [2, 3, 5, 7]
    phi_630 = euler_phi_pie(630)
    assert phi_630 == euler_phi_product(630) == euler_phi_naive(630) == 144

    s53 = surjections_pie(5, 3)
    assert s53 == 243 - 96 + 3 == 150
    brute = sum(1 for tup in itertools.product(range(3), repeat=5) if len(set(tup)) == 3)
    assert brute == 150
    # Conferencia por particoes (3,1,1) e (2,2,1):
    # (3,1,1): C(5,3)*3! = 10*6 = 60; (2,2,1): (C(5,2)*C(3,2)/2)*3! = 15*6 = 90; 60+90=150
    assert math.comb(5, 3) * 6 + (math.comb(5, 2) * math.comb(3, 2) // 2) * 6 == 150
    return float(s53)


def verify_ex_03() -> float:
    """Ex 3: n=6 -> D_6=265, exatamente 2 pontos fixos = 135, >=1 ponto fixo = 455."""
    d6 = derangement_pie(6)
    assert d6 == 265
    exact_2 = math.comb(6, 2) * derangement_pie(4)
    assert exact_2 == 15 * 9 == 135
    at_least_1 = math.factorial(6) - d6
    assert at_least_1 == 455

    # Conferencia por forca bruta em S_6
    counts = [0] * 7
    for perm in itertools.permutations(range(6)):
        fixed = sum(1 for i, v in enumerate(perm) if v == i)
        counts[fixed] += 1
    assert counts == [265, 264, 135, 40, 15, 0, 1]
    assert sum(counts) == 720
    assert [math.comb(6, r) * derangement_pie(6 - r) for r in range(7)] == counts
    return float(exact_2)


def verify_ex_04() -> None:
    """Ex 4: claim_eval sobre somas prefixas, Erdos-Szekeres (n=9) e Bonferroni."""
    # (b) Contraexemplo para n=9 sem crescente nem decrescente de comprimento 4
    ce = [3, 2, 1, 6, 5, 4, 9, 8, 7]
    assert len(ce) == 9 and len(set(ce)) == 9
    assert longest_monotone_lengths(ce) == (3, 3)

    # (c) Bonferroni de 2a ordem em exemplo concreto
    a1, a2, a3 = {1, 2, 3, 4}, {3, 4, 5, 6}, {1, 4, 6, 7}
    lhs = len(a1 | a2 | a3)
    rhs = len(a1) + len(a2) + len(a3) - len(a1 & a2) - len(a1 & a3) - len(a2 & a3)
    assert lhs == 7 and rhs == 6 and lhs - rhs == len(a1 & a2 & a3) == 1


def verify_ex_05() -> float:
    """Ex 5: critique sobre phi(450)=120 vs. calculo errado com potencias (2,9,25) -> 192."""
    n = 450
    assert n == 2 * (3 ** 2) * (5 ** 2)
    # Calculo errado do colega com 2, 9, 25
    wrong_pie = (
        450
        - (450 // 2 + 450 // 9 + 450 // 25)
        + (450 // 18 + 450 // 50 + 450 // 225)
        - (450 // 450)
    )
    assert (450 // 2, 450 // 9, 450 // 25) == (225, 50, 18)
    assert (450 // 18, 450 // 50, 450 // 225) == (25, 9, 2)
    assert wrong_pie == 450 - 293 + 36 - 1 == 192

    # Calculo correto com primos 2, 3, 5
    assert (450 // 2, 450 // 3, 450 // 5) == (225, 150, 90)
    assert (450 // 6, 450 // 10, 450 // 15) == (75, 45, 30)
    assert 450 // 30 == 15
    correct_pie = 450 - (225 + 150 + 90) + (75 + 45 + 30) - 15
    assert correct_pie == euler_phi_pie(450) == euler_phi_product(450) == euler_phi_naive(450) == 120

    # Teste do Teorema de Euler com base 13 (coprima com 450)
    assert math.gcd(13, 450) == 1
    assert pow(13, 120, 450) == 1
    assert pow(13, 192, 450) == 181 != 1
    assert pow(13, 192, 25) == 6 != 1
    assert (13 ** 2) % 25 == 19 and (19 ** 2) % 25 == 11
    assert (11 ** 2) % 25 == 21 and (21 * 11) % 25 == 6
    return float(correct_pie)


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
    verify_table_and_chart_desarranjos()
    chk_pombos = verify_chk_pombos()
    verify_we_chaves_proibidas()
    verify_we_desarranjos_totiente()
    chk_sobrej = verify_chk_sobrejecoes()
    verify_codewalk_cap13()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap13-chk-pombos": chk_pombos,
        "cap13-chk-sobrejecoes": chk_sobrej,
        "cap13-ex-01": ex01,
        "cap13-ex-02": ex02,
        "cap13-ex-03": ex03,
        "cap13-ex-05": ex05,
    })
    print("cap13_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
