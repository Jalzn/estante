from __future__ import annotations

import json
import math
import os


def is_prime(m: int) -> bool:
    """Teste exato de primalidade por divisão de tentativa até floor(sqrt(m))."""
    if m < 2:
        return False
    limit = math.isqrt(m)
    for d in range(2, limit + 1):
        if m % d == 0:
            return False
    return True


def euler_poly(n: int) -> int:
    return n * n + n + 41


def verify_codewalk_euler() -> None:
    """Verifica o codewalk: polinômio de Euler em n=0..45 e sondagem de paridade/divisibilidade."""
    composites = [(n, euler_poly(n)) for n in range(46) if not is_prime(euler_poly(n))]
    # n = 0..39 são todos primos (40 valores consecutivos)
    assert all(is_prime(euler_poly(n)) for n in range(40))
    assert euler_poly(0) == 41
    assert euler_poly(1) == 43
    assert euler_poly(2) == 47
    assert euler_poly(39) == 1601

    # Menor contraexemplo é n = 40, E(40) = 1681 = 41^2
    assert composites[0] == (40, 1681)
    assert 41 * 41 == 1681
    # Compostos em n=0..45: n=40 (1681=41^2), n=41 (1763=41*43), n=44 (2021=43*47), n=45 (2111 é primo!)
    # Conferir exatamente a lista de compostos em 0..45:
    expected_composites = [(40, 1681), (41, 1763), (44, 2021)]
    assert composites == expected_composites, f"Composites mismatch: {composites}"
    assert 41 * 43 == 1763
    assert 43 * 47 == 2021
    assert is_prime(euler_poly(42))  # 1847
    assert is_prime(euler_poly(43))  # 1933
    assert is_prime(euler_poly(45))  # 2111

    # Sondagem empírica em [-50, 50]
    sample = range(-50, 51)
    assert all(((n * n) % 2 == 0) == (n % 2 == 0) for n in sample)
    assert all((n * (n + 1)) % 2 == 0 for n in sample)
    assert all(
        (c % a == 0)
        for a in range(1, 10)
        for k in range(-5, 6)
        for m in range(-5, 6)
        for b in (a * k,)
        for c in (b * m,)
    )


def verify_worked_example() -> None:
    """Exemplo 3.1: (n ímpar <=> 3n+5 par) e contraexemplo mínimo n=2 para (4|n^2 => 4|n)."""
    for n in range(-100, 101):
        lhs = (n % 2 != 0)
        rhs = ((3 * n + 5) % 2 == 0)
        assert lhs == rhs

    # Menor inteiro positivo com 4 | n^2 e 4 não divide n
    counterexamples = [n for n in range(1, 50) if (n * n) % 4 == 0 and n % 4 != 0]
    assert counterexamples[0] == 2
    assert (2 * 2) % 4 == 0 and 2 % 4 != 0


def verify_chk_polinomio_17() -> float:
    """Checkpoint 2: menor contraexemplo n >= 1 para n^2 + n + 17 ser primo (esperado: 16)."""
    def poly17(n: int) -> int:
        return n * n + n + 17

    assert all(is_prime(poly17(n)) for n in range(1, 16))
    assert poly17(1) == 19
    assert poly17(2) == 23
    assert poly17(3) == 29
    assert poly17(15) == 257 and is_prime(257)
    assert poly17(16) == 289 == 17 * 17 and not is_prime(289)
    # Traps
    assert poly17(17) == 323 == 17 * 19 and not is_prime(323)
    return 16.0


def verify_ex_01() -> float:
    """Ex. 1: se a|b e a|c então a|(3b - 5c); testemunha k para a=7, b=28, c=-14."""
    for a in range(1, 12):
        for r in range(-5, 6):
            for s in range(-5, 6):
                b, c = a * r, a * s
                val = 3 * b - 5 * c
                assert val % a == 0
                assert val // a == 3 * r - 5 * s

    a, b, c = 7, 28, -14
    val = 3 * b - 5 * c
    assert val == 154
    k = val // a
    assert k == 22
    # Traps: 154 (valor 3b-5c), 2 (erro de sinal 84-70=14 -> 14/7=2), -2 (sinal invertido)
    assert 3 * 28 - 5 * 14 == 14 and 14 // 7 == 2
    return float(k)


def verify_ex_02() -> None:
    """Ex. 2: n^2 - 6n + 5 par <=> n ímpar; fatoração (n-1)(n-5) e sanity check."""
    for n in range(-100, 101):
        val = n * n - 6 * n + 5
        assert val == (n - 1) * (n - 5)
        assert (val % 2 == 0) == (n % 2 != 0)
    assert (1 * 1 - 6 * 1 + 5) == 0
    assert (3 * 3 - 6 * 3 + 5) == -4
    assert (2 * 2 - 6 * 2 + 5) == -3


def verify_ex_03() -> None:
    """Ex. 3: (a) falso a=4,b=2,c=2; (b) 6|(n^3-n); (c) falso (raízes 2 e 3)."""
    # (a) Contraexemplo mínimo com a > 1
    assert (2 * 2) % 4 == 0 and (2 % 4 != 0)
    # Checa que nenhum a primo em {2, 3} viola a|bc => a|b ou a|c
    for a in (2, 3):
        for b in range(-20, 21):
            for c in range(-20, 21):
                if (b * c) % a == 0:
                    assert (b % a == 0) or (c % a == 0)

    # (b) 6 | (n^3 - n)
    for n in range(-200, 201):
        val = n**3 - n
        assert val == (n - 1) * n * (n + 1)
        assert val % 6 == 0
    assert ((-2) ** 3 - (-2)) == -6
    assert (5**3 - 5) == 120 == 6 * 20

    # (c) n^2 - 5n + 6 = 0 tem duas raízes inteiras
    roots = [n for n in range(-50, 51) if n * n - 5 * n + 6 == 0]
    assert roots == [2, 3]


def verify_ex_04() -> None:
    """Ex. 4: (a) 3|n^2 => 3|n; (c) 4|p^2 não implica 4|p; (d) sqrt(2)+sqrt(3)."""
    # (a)
    for n in range(-100, 101):
        assert ((n * n) % 3 == 0) == (n % 3 == 0)
        if n % 3 != 0:
            assert (n * n) % 3 == 1

    # (c) falha em 4 | p^2 => 4 | p
    assert (2 * 2) % 4 == 0 and (2 % 4 != 0)

    # (d) identidade algébrica para r = sqrt(2) + sqrt(3)
    r = math.sqrt(2.0) + math.sqrt(3.0)
    assert abs(r - 3.1462643699419726) < 1e-12
    assert abs((r * r - 1.0) / (2.0 * r) - math.sqrt(2.0)) < 1e-12
    assert abs(r**4 - 10.0 * r**2 + 1.0) < 1e-11


def verify_ex_05() -> float:
    """Ex. 5: auditoria de G: 6|(n^2+3n) => 6|n; contraexemplo mínimo n=3 e bicondicional <=> 3|n."""
    # (b) Contraexemplo mínimo n >= 1
    counterexamples = [n for n in range(1, 100) if (n * n + 3 * n) % 6 == 0 and n % 6 != 0]
    assert counterexamples[0] == 3
    assert (1 * 1 + 3 * 1) == 4 and 4 % 6 != 0
    assert (2 * 2 + 3 * 2) == 10 and 10 % 6 != 0
    assert (3 * 3 + 3 * 3) == 18 and 18 % 6 == 0 and 3 % 6 != 0
    # Traps
    assert (9 * 9 + 3 * 9) == 108 and 108 % 6 == 0 and 9 % 6 != 0

    # (c) Caracterização: 6 | (n^2 + 3n) <=> 3 | n
    for n in range(-100, 101):
        assert ((n * n + 3 * n) % 6 == 0) == (n % 3 == 0)

    valid_1_12 = [n for n in range(1, 13) if (n * n + 3 * n) % 6 == 0]
    assert valid_1_12 == [3, 6, 9, 12]

    return 3.0


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap03.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_codewalk_euler()
    verify_worked_example()
    chk_17 = verify_chk_polinomio_17()
    ex01_k = verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    ex05_n = verify_ex_05()

    validate_env_numeric_checks({
        "cap03-chk-menor-contraexemplo": chk_17,
        "cap03-ex-01": ex01_k,
        "cap03-ex-05": ex05_n,
    })
    print("cap03_verify.py: todas as verificacoes de cap03 passaram com sucesso.")


if __name__ == "__main__":
    main()
