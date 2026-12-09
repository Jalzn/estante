from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple


def euclidean_div(a: int, b: int) -> Tuple[int, int]:
    """Retorna (q, r) unicos tais que a = b*q + r e 0 <= r < b (b > 0)."""
    assert b > 0, "Divisor deve ser positivo."
    q, r = divmod(a, b)
    assert a == b * q + r and 0 <= r < b
    return q, r


def extended_gcd_trace(
    a: int, b: int
) -> Tuple[int, int, int, int, List[Tuple[int, Optional[int], int, int, int]]]:
    """Executa Euclides Estendido mantendo invariante s_k*a + t_k*b == r_k."""
    assert a > 0 and b > 0
    r0, r1 = a, b
    s0, s1 = 1, 0
    t0, t1 = 0, 1
    rows: List[Tuple[int, Optional[int], int, int, int]] = [
        (0, None, r0, s0, t0),
        (1, None, r1, s1, t1),
    ]
    k = 2
    steps = 0
    while r1 != 0:
        assert s0 * a + t0 * b == r0
        assert s1 * a + t1 * b == r1
        q, r2 = euclidean_div(r0, r1)
        s2 = s0 - q * s1
        t2 = t0 - q * t1
        assert s2 * a + t2 * b == r2
        rows.append((k, q, r2, s2, t2))
        r0, r1 = r1, r2
        s0, s1 = s1, s2
        t0, t1 = t1, t2
        k += 1
        steps += 1
    assert s0 * a + t0 * b == r0
    assert r0 == math.gcd(a, b)
    return r0, s0, t0, steps, rows


def prime_factorization(n: int) -> Dict[int, int]:
    """Decomposicao prima canonica por divisao de tentativa ate floor(sqrt(n))."""
    assert n >= 2
    factors: Dict[int, int] = {}
    rem = n
    d = 2
    while d * d <= rem:
        while rem % d == 0:
            factors[d] = factors.get(d, 0) + 1
            rem //= d
        d += 1 if d == 2 else 2
    if rem > 1:
        factors[rem] = factors.get(rem, 0) + 1
    prod = 1
    for p, e in factors.items():
        assert is_prime(p) and e >= 1
        prod *= p ** e
    assert prod == n
    return factors


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1 if d == 2 else 2
    return True


def fibonacci(n: int) -> int:
    """Retorna F_n com F_1 = 1, F_2 = 1."""
    assert n >= 1
    a, b = 1, 1
    for _ in range(n - 1):
        a, b = b, a + b
    return a


def verify_prose_and_pitfalls() -> None:
    """Verifica exemplos numericos da prosa, Lame, TFA e pitfall de Euclides."""
    # Divisao euclidiana com dividendo negativo: -17 = 5*(-4) + 3
    assert euclidean_div(-17, 5) == (-4, 3)

    # Identidade de Bezout para (15, 6): 1*15 + (-2)*6 = 3 e (-1)*15 + 3*6 = 3
    assert math.gcd(15, 6) == 3
    assert 1 * 15 + (-2) * 6 == 3
    assert (-1) * 15 + 3 * 6 == 3

    # Fatoracao canonica de 252 e 105 e identidade mdc * mmc = ab
    assert prime_factorization(252) == {2: 2, 3: 2, 7: 1}
    assert prime_factorization(105) == {3: 1, 5: 1, 7: 1}
    assert math.gcd(252, 105) == 21
    mmc_252_105 = (252 // 21) * 105
    assert mmc_252_105 == 1260
    assert 21 * mmc_252_105 == 26460 == 252 * 105

    # Pitfall: p_1*...*p_k + 1 para k = 1..6
    first_primes = [2, 3, 5, 7, 11, 13]
    expected_n = [3, 7, 31, 211, 2311, 30031]
    prod = 1
    for idx, p in enumerate(first_primes):
        prod *= p
        n_val = prod + 1
        assert n_val == expected_n[idx]
        if idx < 5:
            assert is_prime(n_val)
        else:
            assert not is_prime(n_val)
            assert prime_factorization(n_val) == {59: 1, 509: 1}

    # Teorema de Lame em amostra de pares (a, b) com 1 <= b < a <= 150
    for a in range(2, 151):
        for b in range(1, a):
            _, _, _, steps, _ = extended_gcd_trace(a, b)
            assert b >= fibonacci(steps + 1)
            assert a >= fibonacci(steps + 2)
            digits_b = len(str(b))
            assert steps <= 5 * digits_b


def verify_chk_divisao_negativo() -> float:
    """Checkpoint 1: divisao euclidiana de -47 por 9."""
    q, r = euclidean_div(-47, 9)
    assert (q, r) == (-6, 7)
    # Traps conferidos: -2 (resto negativo), 2 (resto de +47), -6 (quociente)
    assert -47 == 9 * (-5) + (-2)
    assert euclidean_div(47, 9) == (5, 2)
    assert q == -6
    return float(r)


def verify_we_10_1() -> None:
    """Exemplo 10.1: Euclides Estendido para (252, 105) e 252x + 105y = 63."""
    d, s, t, steps, rows = extended_gcd_trace(252, 105)
    assert (d, s, t, steps) == (21, -2, 5, 3)
    assert rows == [
        (0, None, 252, 1, 0),
        (1, None, 105, 0, 1),
        (2, 2, 42, 1, -2),
        (3, 2, 21, -2, 5),
        (4, 2, 0, 5, -12),
    ]
    # Equacao diofantina 252x + 105y = 63
    assert 63 % d == 0
    scale = 63 // d
    assert scale == 3
    x0, y0 = s * scale, t * scale
    assert (x0, y0) == (-6, 15)
    step_x, step_y = 105 // d, -(252 // d)
    assert (step_x, step_y) == (5, -12)
    for k in range(-5, 6):
        xk, yk = x0 + step_x * k, y0 + step_y * k
        assert 252 * xk + 105 * yk == 63
    # Menor x > 0 ocorre em k = 2 -> (4, -9)
    assert (x0 + 5 * 2, y0 - 12 * 2) == (4, -9)
    assert x0 + 5 * 1 == -1 < 0
    assert 252 * 4 + 105 * (-9) == 1008 - 945 == 63


def verify_chk_diofantina() -> float:
    """Checkpoint 2: menor x > 0 em 18x + 25y = 1."""
    d, s, t, steps, _ = extended_gcd_trace(25, 18)
    assert (d, s, t, steps) == (1, -5, 7, 5)
    assert 18 * 7 + 25 * (-5) == 126 - 125 == 1
    # Menor x > 0 em x = 7 + 25k
    min_pos_x = min(7 + 25 * k for k in range(-5, 6) if 7 + 25 * k > 0)
    assert min_pos_x == 7
    return float(min_pos_x)


def verify_codewalk_euclides_fatoracao() -> None:
    """Replica e valida o bloco codewalk executavel do capitulo."""
    d, s, t, steps, _ = extended_gcd_trace(252, 105)
    assert (d, s, t, steps) == (21, -2, 5, 3)
    mmc_val = (252 // d) * 105
    assert d * mmc_val == 252 * 105
    assert prime_factorization(30031) == {59: 1, 509: 1}


def verify_ex_01() -> float:
    """Exercicio 1: divisao euclidiana de -123 por 11 e mdc/mmc(168, 126)."""
    q, r = euclidean_div(-123, 11)
    assert (q, r) == (-12, 9)
    d, _, _, steps, _ = extended_gcd_trace(168, 126)
    assert d == 42 and steps == 2
    mmc_val = (168 // d) * 126
    assert mmc_val == 504
    assert math.gcd(mmc_val // 168, mmc_val // 126) == 1
    # Traps: 42 (mdc), 21168 (ab), 252 (nao divisivel por 168)
    assert 168 * 126 == 21168
    assert 252 % 168 != 0
    return float(mmc_val)


def verify_ex_02() -> float:
    """Exercicio 2: Euclides Estendido para (161, 112) e 161x + 112y = 21."""
    d, s, t, steps, rows = extended_gcd_trace(161, 112)
    assert (d, s, t, steps) == (7, 7, -10, 4)
    assert rows[2][2:] == (49, 1, -1)
    assert rows[3][2:] == (14, -2, 3)
    assert rows[4][2:] == (7, 7, -10)
    assert 7 * 161 - 10 * 112 == 1127 - 1120 == 7

    assert 21 % d == 0
    scale = 21 // d
    assert scale == 3
    x0, y0 = s * scale, t * scale
    assert (x0, y0) == (21, -30)
    step_x, step_y = 112 // d, -(161 // d)
    assert (step_x, step_y) == (16, -23)

    sols_pos = [
        (x0 + step_x * k, y0 + step_y * k)
        for k in range(-5, 6)
        if x0 + step_x * k > 0
    ]
    min_x, min_y = min(sols_pos, key=lambda pair: pair[0])
    assert (min_x, min_y) == (5, -7)
    assert 161 * 5 + 112 * (-7) == 805 - 784 == 21
    assert 5 - 16 == -11 < 0
    return float(min_x)


def verify_ex_03() -> float:
    """Exercicio 3: Fibonacci (34, 21), coprimalidade geral e (89, 55)."""
    assert (fibonacci(9), fibonacci(8)) == (34, 21)
    d9, s9, t9, steps9, _ = extended_gcd_trace(34, 21)
    assert (d9, s9, t9, steps9) == (1, -8, 13, 7)
    assert (-8) * 34 + 13 * 21 == -272 + 273 == 1

    # Coprimalidade e contagem de divisoes para n = 1..20
    for n in range(1, 21):
        fn, fn1 = fibonacci(n), fibonacci(n + 1)
        assert math.gcd(fn1, fn) == 1
        if n >= 2:
            _, _, _, k_steps, _ = extended_gcd_trace(fibonacci(n + 1), fibonacci(n))
            assert k_steps == n - 1

    assert (fibonacci(11), fibonacci(10)) == (89, 55)
    d11, s11, t11, steps11, _ = extended_gcd_trace(89, 55)
    assert (d11, s11, t11, steps11) == (1, -21, 34, 9)
    return float(steps11)


def verify_ex_04() -> None:
    """Exercicio 4: avaliacao de afirmacoes (divisibilidade, Gauss, 2^p - 1)."""
    # (a) Falso: a=4, b=2, c=2 e a=6, b=2, c=3
    assert (2 * 2) % 4 == 0 and 2 % 4 != 0
    assert (2 * 3) % 6 == 0 and 2 % 6 != 0 and 3 % 6 != 0

    # (b) Verdadeiro (Lema de Gauss) verificado em grade ampla
    for a in range(1, 30):
        for b in range(1, 30):
            if math.gcd(a, b) == 1:
                for c in range(-30, 31):
                    if (b * c) % a == 0:
                        assert c % a == 0
    assert math.gcd(9, 4) == 1 and (4 * 18) % 9 == 0 and 18 % 9 == 0

    # (c) Falso: 2^p - 1 primo para p=2,3,5,7, mas composto para p=11
    for p in (2, 3, 5, 7):
        assert is_prime((1 << p) - 1)
    m11 = (1 << 11) - 1
    assert m11 == 2047 == 23 * 89
    assert not is_prime(m11)
    assert prime_factorization(m11) == {23: 1, 89: 1}


def verify_ex_05() -> float:
    """Exercicio 5: H = {3k + 1} sem fatoracao unica e Euclides por subtracoes."""
    h_elems = [3 * k + 1 for k in range(1, 150)]
    h_set = set(h_elems)
    # Fechamento sob multiplicacao
    for x in h_elems[:25]:
        for y in h_elems[:25]:
            assert (x * y) % 3 == 1

    h_primes = [
        x
        for x in h_elems
        if not any(x % d == 0 and (x // d) in h_set for d in h_elems if d < x)
    ]
    assert h_primes[:7] == [4, 7, 10, 13, 19, 22, 25]

    def h_factorizations(n: int, start_idx: int = 0) -> List[Tuple[int, ...]]:
        res: List[Tuple[int, ...]] = []
        if n in h_primes:
            res.append((n,))
        for idx in range(start_idx, len(h_primes)):
            p = h_primes[idx]
            if p * p > n:
                break
            if n % p == 0 and (n // p) in h_set:
                for tail in h_factorizations(n // p, idx):
                    res.append((p,) + tail)
        return res

    # Todo elemento de H menor que 100 tem fatoracao unica em H-primos
    for x in h_elems:
        facs = h_factorizations(x)
        assert len(facs) >= 1
        if x < 100:
            assert len(facs) == 1, f"Elemento {x} < 100 teve {facs}"
        elif x == 100:
            assert facs == [(4, 25), (10, 10)]
            break

    # Confirma traps 16, 28, 40, 64 com fatoracao unica
    for trap in (16, 28, 40, 64):
        assert len(h_factorizations(trap)) == 1

    # (b)-(c) Maquina de subtracoes corrigida em (252, 105) e (1000, 3)
    def euclid_sub(a: int, b: int) -> Tuple[int, int, List[Tuple[int, int]]]:
        x, y = a, b
        trace = [(x, y)]
        steps = 0
        while x != y:
            assert math.gcd(x, y) == math.gcd(a, b)
            prev_v = x + y
            if x > y:
                x -= y
            else:
                y -= x
            assert x >= 1 and y >= 1 and (x + y) < prev_v
            steps += 1
            trace.append((x, y))
        return x, steps, trace

    g_sub, steps_sub, trace_sub = euclid_sub(252, 105)
    assert g_sub == 21 and steps_sub == 5
    assert trace_sub == [
        (252, 105),
        (147, 105),
        (42, 105),
        (42, 63),
        (42, 21),
        (21, 21),
    ]
    assert [x + y for x, y in trace_sub] == [357, 252, 147, 105, 63, 42]

    g_asym, steps_asym, _ = euclid_sub(1000, 3)
    assert g_asym == 1 and steps_asym == 335
    _, _, _, divs_asym, _ = extended_gcd_trace(1000, 3)
    assert divs_asym == 2

    return 100.0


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
    chk_div = verify_chk_divisao_negativo()
    verify_we_10_1()
    chk_dio = verify_chk_diofantina()
    verify_codewalk_euclides_fatoracao()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks(
        {
            "cap10-chk-divisao-negativo": chk_div,
            "cap10-chk-diofantina": chk_dio,
            "cap10-ex-01": ex01,
            "cap10-ex-02": ex02,
            "cap10-ex-03": ex03,
            "cap10-ex-05": ex05,
        }
    )
    print("cap10_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
