from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple


def extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
    """Retorna (g, x, y) satisfazendo a*x + b*y = g = mdc(a, b)."""
    old_r, r = a, b
    old_x, x = 1, 0
    old_y, y = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_x, x = x, old_x - q * x
        old_y, y = y, old_y - q * y
    return old_r, old_x, old_y


def mod_inv(a: int, n: int) -> int:
    """Calcula a^(-1) mod n ou levanta ValueError se mdc(a, n) != 1."""
    g, x, _ = extended_gcd(a % n, n)
    if g != 1:
        raise ValueError(f"{a} nao e invertivel modulo {n} (mdc={g}).")
    return x % n


def crt_solve(remainders: Sequence[int], moduli: Sequence[int]) -> Tuple[int, int]:
    """Resolve x = a_i (mod n_i) para modulos coprimos dois a dois."""
    for i in range(len(moduli)):
        for j in range(i + 1, len(moduli)):
            if math.gcd(moduli[i], moduli[j]) != 1:
                raise ValueError(f"Modulos nao coprimos: {moduli[i]} e {moduli[j]}.")
    n_total = 1
    for ni in moduli:
        n_total *= ni
    total = 0
    for ai, ni in zip(remainders, moduli):
        n_i = n_total // ni
        y_i = mod_inv(n_i, ni)
        total += ai * n_i * y_i
    return total % n_total, n_total


def euler_phi_naive(n: int) -> int:
    """Calcula phi(n) diretamente pela definicao |{1 <= k <= n : mdc(k, n) = 1}|."""
    return sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)


def verify_prose_and_pitfalls() -> None:
    """Confirma todas as contas da prosa, pitfalls e formulas do cap11."""
    # Eq. (11.2) teste de sanidade
    assert 17 % 5 == 2 and 13 % 5 == 3
    assert (17 * 13) == 221 and 221 % 5 == 1 and (2 * 3) % 5 == 1
    assert (17 ** 3) % 5 == (2 ** 3) % 5 == 3

    # Pitfall 1: 2x = 2 (mod 6) tem solucoes 1 e 4
    sols_p1 = [x for x in range(6) if (2 * x - 2) % 6 == 0]
    assert sols_p1 == [1, 4]

    # Exemplo introdutorio TCR (mod 3 e mod 5)
    pairs = {(x % 3, x % 5) for x in range(15)}
    assert len(pairs) == 15
    assert 8 % 3 == 2 and 8 % 5 == 3

    # Totiente em casos pequenos e formulas fechadas
    coprimes_15 = [k for k in range(1, 16) if math.gcd(k, 15) == 1]
    assert coprimes_15 == [1, 2, 4, 7, 8, 11, 13, 14]
    assert len(coprimes_15) == (3 - 1) * (5 - 1) == 8

    for p in (2, 3, 5, 7, 11):
        for k in range(1, 4):
            assert euler_phi_naive(p ** k) == (p ** k) - (p ** (k - 1))

    for p, q in ((3, 5), (5, 7), (11, 13), (17, 19)):
        assert euler_phi_naive(p * q) == (p - 1) * (q - 1)

    # Pitfall 2: 3^14 mod 10 = 9 (nao 3^4 mod 10 = 1)
    assert euler_phi_naive(10) == 4
    assert 14 % 4 == 2
    assert pow(3, 14, 10) == 9
    assert pow(3, 4, 10) == 1


def verify_chk_inverso_cancelamento() -> float:
    """Checkpoint 1: 6x = 12 (mod 18) em {0..17}, soma das solucoes = 57."""
    sols = [x for x in range(18) if (6 * x - 12) % 18 == 0]
    assert sols == [2, 5, 8, 11, 14, 17]
    total = sum(sols)
    assert total == 57
    # Traps conferidos: 2 (so a menor), 27 (erro de modulo/passo), 30 (faltou 17 ou soma parcial)
    assert sols[0] == 2
    assert sum(sols[:3]) + 12 == 27
    return float(total)


def verify_we_tcr() -> None:
    """Exemplo 11.1: x = 3 (mod 5), x = 5 (mod 7), x = 7 (mod 11)."""
    rems = [3, 5, 7]
    mods = [5, 7, 11]
    n_total = 5 * 7 * 11
    assert n_total == 385
    n1, n2, n3 = 77, 55, 35
    assert (n_total // 5, n_total // 7, n_total // 11) == (n1, n2, n3)

    y1 = mod_inv(n1, 5)
    y2 = mod_inv(n2, 7)
    y3 = mod_inv(n3, 11)
    assert (y1, y2, y3) == (3, 6, 6)

    raw = 3 * n1 * y1 + 5 * n2 * y2 + 7 * n3 * y3
    assert (3 * n1 * y1, 5 * n2 * y2, 7 * n3 * y3) == (693, 1650, 1470)
    assert raw == 3813
    assert raw == 9 * 385 + 348

    x, n_out = crt_solve(rems, mods)
    assert (x, n_out) == (348, 385)
    assert (348 % 5, 348 % 7, 348 % 11) == (3, 5, 7)
    assert (348 // 5, 348 // 7, 348 // 11) == (69, 49, 31)


def verify_chk_euler_expoente() -> float:
    """Checkpoint 2: 7^50 mod 15 = 4."""
    assert math.gcd(7, 15) == 1
    phi_15 = euler_phi_naive(15)
    assert phi_15 == 8
    assert 50 == 6 * 8 + 2
    ans = pow(7, 50, 15)
    assert ans == 4
    # Traps: 7 (7^1 ou 7^5 mod 15), 1 (achar 50 multiplo de 8), 13 (7^3 mod 15)
    assert pow(7, 5, 15) == 7
    assert pow(7, 3, 15) == 13
    return float(ans)


def verify_we_rsa() -> None:
    """Exemplo 11.2: RSA com p=17, q=19, n=323, e=5, d=173."""
    p, q, e = 17, 19, 5
    n = p * q
    phi = (p - 1) * (q - 1)
    assert (n, phi) == (323, 288)
    g, x, y = extended_gcd(e, phi)
    assert g == 1 and e * x + phi * y == 1
    d = mod_inv(e, phi)
    assert d == 173
    assert 5 * 173 == 865 == 3 * 288 + 1

    # Cifragem de m = 65
    assert (65 ** 2) == 4225 == 13 * 323 + 26
    assert (26 ** 2) == 676 == 2 * 323 + 30
    assert (30 * 65) == 1950 == 6 * 323 + 12
    c = pow(65, e, n)
    assert c == 12

    # Quadraturas sucessivas de 12 mod 323
    squares: List[int] = [12]
    for _ in range(7):
        squares.append((squares[-1] * squares[-1]) % n)
    assert squares == [12, 144, 64, 220, 273, 239, 273, 239]
    dec = (squares[7] * squares[5] * squares[3] * squares[2] * squares[0]) % n
    assert dec == 65
    assert pow(12, d, n) == 65

    # Conferencia via TCR
    assert d % 16 == 13 and pow(12, 13, 17) == 14 == 65 % 17
    assert d % 18 == 11 and pow(12, 11, 19) == 8 == 65 % 19

    # Caso critico m = 34 = 2 * 17 (mdc(34, 323) = 17 > 1)
    assert math.gcd(34, n) == 17
    c2 = pow(34, e, n)
    assert c2 == 306 == 18 * 17
    assert c2 % 17 == 0 and c2 % 19 == 2
    assert pow(306, d, n) == 34
    assert pow(2, 11, 19) == 15 == 34 % 19

    # Auditoria universal para todo m in {0..322}
    non_coprime = 0
    for m in range(n):
        assert pow(pow(m, e, n), d, n) == m
        if math.gcd(m, n) > 1:
            non_coprime += 1
    assert non_coprime == p + q - 1 == 35


def verify_codewalk_rsa_tcr() -> None:
    """Espelho do codewalk cap11-code-rsa-tcr."""
    x_tcr, n_tcr = crt_solve([3, 5, 7], [5, 7, 11])
    assert (x_tcr, n_tcr) == (348, 385)

    p, q, e = 17, 19, 5
    n = p * q
    phi = (p - 1) * (q - 1)
    d = mod_inv(e, phi)
    assert (n, d) == (323, 173)
    assert pow(65, e, n) == 12 and pow(12, d, n) == 65
    assert pow(34, e, n) == 306 and pow(306, d, n) == 34

    non_coprime_checked = 0
    for m in range(n):
        c = pow(m, e, n)
        assert pow(c, d, n) == m
        if extended_gcd(m, n)[0] > 1:
            non_coprime_checked += 1
    assert non_coprime_checked == 35


def verify_ex_01() -> float:
    """Ex 1: 17^-1 mod 45 = 8, 17x = 11 mod 45 -> x0 = 43, 6x = 12 mod 45 -> {2,17,32}."""
    inv17 = mod_inv(17, 45)
    assert inv17 == 8
    assert 8 * 17 - 3 * 45 == 1

    x0 = (inv17 * 11) % 45
    assert x0 == 43
    assert 17 * 43 == 731 == 16 * 45 + 11

    sols_c = [x for x in range(45) if (6 * x - 12) % 45 == 0]
    assert sols_c == [2, 17, 32]
    assert 6 * 32 == 192 == 4 * 45 + 12

    # Traps: 8 (inverso), 2 (menor solucao de c), 37 ((-8)*11 mod 45? nao, -8 mod 45 = 37)
    assert (-8) % 45 == 37
    return float(x0)


def verify_ex_02() -> float:
    """Ex 2: TCR x=4 mod 5, x=2 mod 7, x=3 mod 9 -> 219; e z=1 mod 6, z=5 mod 9 sem solucao."""
    rems = [4, 2, 3]
    mods = [5, 7, 9]
    n_total = 5 * 7 * 9
    assert n_total == 315
    assert (63 % 5, 45 % 7, 35 % 9) == (3, 3, 8)
    assert (mod_inv(63, 5), mod_inv(45, 7), mod_inv(35, 9)) == (2, 5, 8)

    raw = 4 * 63 * 2 + 2 * 45 * 5 + 3 * 35 * 8
    assert (4 * 63 * 2, 2 * 45 * 5, 3 * 35 * 8) == (504, 450, 840)
    assert raw == 1794 == 5 * 315 + 219

    x, n_out = crt_solve(rems, mods)
    assert (x, n_out) == (219, 315)
    assert (219 % 5, 219 % 7, 219 % 9) == (4, 2, 3)

    # Item (c): z = 1 (mod 6) e z = 5 (mod 9) nao tem solucao
    assert not any(z % 6 == 1 and z % 9 == 5 for z in range(100))

    # Traps: 214, 114, 315
    assert 214 % 7 == 4
    assert 114 % 5 == 4 and 114 % 7 == 2 and 114 % 9 == 6
    return float(x)


def verify_ex_03() -> float:
    """Ex 3: RSA p=11, q=13, n=143, e=7 -> phi=120, d=103, c=48, 29^362 mod 143=126."""
    n = 11 * 13
    phi = 10 * 12
    assert (n, phi) == (143, 120)
    d = mod_inv(7, phi)
    assert d == 103
    assert 7 * 103 == 721 == 6 * 120 + 1

    # Item (b): 9^7 mod 143
    assert (9 ** 2) == 81
    assert (81 ** 2) == 6561 == 45 * 143 + 126
    assert (81 * 9) == 729 == 5 * 143 + 14
    assert (126 * 14) == 1764 == 12 * 143 + 48
    c = pow(9, 7, 143)
    assert c == 48
    assert pow(c, d, 143) == 9

    # Item (c): 29^362 mod 143
    assert math.gcd(29, 143) == 1
    assert 362 == 3 * 120 + 2
    assert (29 ** 2) == 841 == 5 * 143 + 126
    assert pow(29, 362, 143) == 126

    # Traps: 41 (7^-1 mod 143), 17 (-d mod 120), 48 (texto cifrado c)
    assert mod_inv(7, 143) == 41
    assert (7 * 17) % 120 == 119
    return float(d)


def verify_ex_04() -> None:
    """Ex 4: claim_eval sobre quadrados mod n, phi(p^k) e pseudoprimo 341."""
    # (a) Falso: 3^2 = 1^2 (mod 8) mas 3 != +-1 (mod 8)
    assert (3 ** 2) % 8 == (1 ** 2) % 8 == 1
    assert 3 % 8 not in (1, 7)

    # (b) Verdadeiro: phi(p^k) = p^k - p^(k-1)
    assert euler_phi_naive(27) == 27 - 9 == 18
    for p in (2, 3, 5, 7):
        for k in range(1, 4):
            assert euler_phi_naive(p ** k) == (p ** k) - (p ** (k - 1))

    # (c) Falso: n = 341 = 11 * 31 e pseudoprimo de Fermat na base 2
    assert 341 == 11 * 31
    assert 2 ** 10 == 1024 == 3 * 341 + 1
    assert pow(2, 340, 341) == 1
    assert pow(2, 10, 11) == 1 and pow(2, 5, 31) == 1


def verify_ex_05() -> float:
    """Ex 5: critique RSA em n=187 (p=11, q=17, phi=160); e=5 colide, e=3 -> d=107."""
    p, q = 11, 17
    n = p * q
    phi = (p - 1) * (q - 1)
    assert (n, phi) == (187, 160)
    assert math.gcd(5, n) == 1
    assert math.gcd(5, phi) == 5

    # (b) Colisoes de m^5 mod 187
    assert pow(2, 5, n) == pow(19, 5, n) == 32
    assert pow(1, 5, n) == pow(69, 5, n) == 1
    buckets: Dict[int, List[int]] = defaultdict(list)
    for m in range(n):
        buckets[pow(m, 5, n)].append(m)
    assert len(buckets) == 51

    # (c) Menor e > 1 valido e chave privada d
    valid_es = [e_cand for e_cand in range(2, phi) if math.gcd(e_cand, phi) == 1]
    assert valid_es[0] == 3
    d = mod_inv(3, phi)
    assert d == 107
    assert 3 * 107 == 321 == 2 * 160 + 1
    assert all(pow(pow(m, 3, n), d, n) == m for m in range(n))

    # Traps: 125 (3^-1 mod 187), 75 (5^-1 mod 187), 53 (-d mod 160)
    assert mod_inv(3, 187) == 125
    assert mod_inv(5, 187) == 75
    assert (3 * 53) % 160 == 159
    return float(d)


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
    chk_inv = verify_chk_inverso_cancelamento()
    verify_we_tcr()
    chk_euler = verify_chk_euler_expoente()
    verify_we_rsa()
    verify_codewalk_rsa_tcr()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap11-chk-inverso-cancelamento": chk_inv,
        "cap11-chk-euler-expoente": chk_euler,
        "cap11-ex-01": ex01,
        "cap11-ex-02": ex02,
        "cap11-ex-03": ex03,
        "cap11-ex-05": ex05,
    })
    print("cap11_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
