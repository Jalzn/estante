from __future__ import annotations

import json
import math
import os


def is_prime(n: int) -> bool:
    """Teste determinístico de primalidade por divisão até sqrt(n)."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def extended_gcd(a: int, b: int) -> tuple[int, int, int, list[tuple[int | None, int, int, int]]]:
    """Euclides Estendido com registro completo de linhas (q, r, s, t) mantendo s*a + t*b == r."""
    rows: list[tuple[int | None, int, int, int]] = [
        (None, a, 1, 0),
        (None, b, 0, 1),
    ]
    r0, r1 = a, b
    s0, s1 = 1, 0
    t0, t1 = 0, 1
    while r1 != 0:
        assert s0 * a + t0 * b == r0
        assert s1 * a + t1 * b == r1
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        s0, s1 = s1, s0 - q * s1
        t0, t1 = t1, t0 - q * t1
        rows.append((q, r1, s1, t1))
    assert s0 * a + t0 * b == r0
    return r0, s0, t0, rows


def mod_inv(a: int, n: int) -> int:
    """Inverso multiplicativo de a módulo n via Euclides Estendido."""
    g, x, _, _ = extended_gcd(a % n, n)
    if g != 1:
        raise ValueError(f"sem inverso: mdc({a}, {n}) = {g}")
    return x % n


def euler_phi(n: int) -> int:
    """Função totiente de Euler pela definição direta |Z_n^*|."""
    return sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)


def verify_p01() -> float:
    """P01: 7 | (2^(3n) - 1), divisão 200 = 3*66 + 2, resto de 3 - 2^200 por 7 e traps."""
    # (a) 7 | (2^(3n) - 1) para n = 0..40
    for n in range(41):
        assert (2 ** (3 * n) - 1) % 7 == 0

    # (b) 200 = 3 * 66 + 2 e 2^200 mod 7 == 4
    q_exp, r_exp = divmod(200, 3)
    assert (q_exp, r_exp) == (66, 2)
    r_pow = pow(2, 200, 7)
    assert r_pow == 4
    assert (2 ** 200) % 7 == 4

    # (c) Resto euclidiano de 3 - 2^200 por 7 (0 <= r < 7)
    val = 3 - (2 ** 200)
    q_c, r_c = divmod(val, 7)
    assert 7 * q_c + r_c == val
    assert 0 <= r_c < 7
    assert r_c == 6

    # Sanity check: 3 - 2^8 = -253 = 7*(-37) + 6
    assert 3 - (2 ** 8) == -253 == 7 * (-37) + 6

    # Traps para expected = 6:
    # 4 (resto de 2^200), -1 (resto negativo 3 - 4), 1 (|3 - 4|), 2 (resto do expoente 200 mod 3)
    assert r_pow == 4
    assert 3 - r_pow == -1
    assert abs(3 - r_pow) == 1
    assert r_exp == 2

    return float(r_c)


def verify_p02() -> None:
    """P02: cadeia de variação em exponenciação rápida modular, Fermat, Euler e TCR."""
    # (a) Rastreamento de 2^10 mod 13
    r, b, e = 1, 2, 10
    target = pow(2, 10, 13)
    assert target == 10 and 2 ** 10 == 1024 == 78 * 13 + 10
    trace: list[tuple[int, int, int]] = [(r, b, e)]
    while e > 0:
        assert (r * pow(b, e, 13)) % 13 == target
        if e % 2 == 1:
            r = (r * b) % 13
        b = (b * b) % 13
        e //= 2
        trace.append((r, b, e))
    assert trace == [
        (1, 2, 10),
        (1, 4, 5),
        (4, 3, 2),
        (4, 9, 1),
        (10, 3, 0),
    ]
    assert r == 10

    # (b) 2^122 mod 13
    assert euler_phi(13) == 12
    assert divmod(122, 12) == (10, 2)
    assert pow(2, 122, 13) == pow(2, 2, 13) == 4

    # (c) 2^122 mod 21
    assert math.gcd(2, 21) == 1
    assert euler_phi(21) == 12
    assert pow(2, 122, 21) == pow(2, 2, 21) == 4

    # (d) 6^122 mod 21 via TCR (Euler não se aplica: gcd(6, 21) = 3 > 1)
    assert math.gcd(6, 21) == 3
    assert pow(6, 12, 21) == 15 != 1  # confirma falha direta de a^{phi(n)} == 1
    assert pow(6, 122, 3) == 0
    assert pow(6, 122, 7) == 1
    # TCR: x == 0 (mod 3), x == 1 (mod 7)
    assert mod_inv(7, 3) == 1 and mod_inv(3, 7) == 5
    x_tcr = (0 * 7 * 1 + 1 * 3 * 5) % 21
    assert x_tcr == 15
    assert pow(6, 122, 21) == 15
    # Sanity check: potências pares de 6 mod 21
    assert [pow(6, k, 21) for k in range(1, 7)] == [6, 15, 6, 15, 6, 15]


def verify_p03() -> float:
    """P03: máquina linear +/-91, +/-35, tabela de Euclides Estendido e min(|u|+|v|) para 28."""
    # (a) Tabela de Euclides Estendido para (91, 35)
    d, s, t, rows = extended_gcd(91, 35)
    assert (d, s, t) == (7, 2, -5)
    assert 91 * s + 35 * t == 7
    assert rows == [
        (None, 91, 1, 0),
        (None, 35, 0, 1),
        (2, 21, 1, -2),
        (1, 14, -1, 3),
        (1, 7, 2, -5),
        (2, 0, -5, 13),
    ]

    # (b) 18 não é divisível por 7; todo 7m é alcançável
    assert 18 % d != 0
    for m in range(-10, 11):
        assert 91 * (2 * m) + 35 * (-5 * m) == 7 * m

    # (c) 91u + 35v = 28 -> u = 8 + 5k, v = -20 - 13k
    sols = [(8 + 5 * k, -20 - 13 * k) for k in range(-20, 21)]
    for u, v in sols:
        assert 91 * u + 35 * v == 28

    costs = [(abs(u) + abs(v), u, v) for (u, v) in sols]
    min_cost, best_u, best_v = min(costs)
    assert (min_cost, best_u, best_v) == (8, -2, 6)
    # Confirma unicidade do mínimo
    assert sum(1 for c, _, _ in costs if c == min_cost) == 1

    # Traps para expected = 8:
    # 10 (par (3, -7) com menor u > 0), 28 (par (8, -20) escalado), 7 (mdc / |s|+|t|), 4 (u + v)
    assert abs(3) + abs(-7) == 10 and 91 * 3 + 35 * (-7) == 28
    assert abs(8) + abs(-20) == 28
    assert d == 7 and abs(s) + abs(t) == 7
    assert best_u + best_v == 4

    return float(min_cost)


def verify_p04() -> None:
    """P04: fechamento 1 mod 4, infinitude de primos 4k + 3 e blocos de compostos consecutivos."""
    # (a) Produto de inteiros == 1 (mod 4)
    vals = [1, 5, 9, 13, 17, 29]
    prod = 1
    for x in vals:
        assert x % 4 == 1
        prod *= x
        assert prod % 4 == 1

    # (b) Construção M = 4 * prod(p_i) - 1 em listas crescentes de primos 4k + 3
    lists_4k3 = [[3], [3, 7], [3, 7, 11], [3, 7, 11, 19]]
    for plist in lists_4k3:
        pprod = 1
        for p in plist:
            assert is_prime(p) and p % 4 == 3
            pprod *= p
        M = 4 * pprod - 1
        assert M > 1 and M % 4 == 3
        for p in plist:
            assert M % p != 0
        # Extrai fatores primos de M e confirma que há ao menos um == 3 (mod 4) fora de plist
        rem = M
        factors: list[int] = []
        d = 2
        while d * d <= rem:
            while rem % d == 0:
                factors.append(d)
                rem //= d
            d += 1
        if rem > 1:
            factors.append(rem)
        new_3mod4 = [q for q in factors if q % 4 == 3 and q not in plist]
        assert len(new_3mod4) >= 1

    # Sanity checks citados: M({3}) = 11, M({3,7}) = 83, M({3,7,11}) = 923 = 13 * 71
    assert 4 * 3 - 1 == 11 and is_prime(11)
    assert 4 * 3 * 7 - 1 == 83 and is_prime(83)
    assert 4 * 3 * 7 * 11 - 1 == 923 == 13 * 71 and is_prime(13) and is_prime(71)

    # (c) Sequência de L compostos consecutivos (L+1)! + j (2 <= j <= L+1)
    for L in (1, 3, 5, 8):
        base = math.factorial(L + 1)
        block = [base + j for j in range(2, L + 2)]
        assert len(block) == L
        for j, num in enumerate(block, start=2):
            assert num % j == 0 and 1 < j < num and not is_prime(num)
    assert [math.factorial(6) + j for j in range(2, 7)] == [722, 723, 724, 725, 726]


def verify_p05() -> None:
    """P05: quatro vereditos sobre n^3 - n, mdc(a, bc), divisibilidade do módulo e idempotentes."""
    # (a) 3 | (n^3 - n) para n = 0..100
    for n in range(101):
        assert (n ** 3 - n) % 3 == 0

    # (b) mdc(a, bc) == mdc(a, b) * mdc(a, c) falha; mínimo global (2, 2, 2)
    min_triple = None
    for s_sum in range(3, 15):
        for a in range(1, s_sum):
            for b in range(1, s_sum - a):
                c = s_sum - a - b
                if c >= 1 and math.gcd(a, b * c) != math.gcd(a, b) * math.gcd(a, c):
                    min_triple = (a, b, c)
                    break
            if min_triple is not None:
                break
        if min_triple is not None:
            break
    assert min_triple == (2, 2, 2)
    assert math.gcd(2, 4) == 2 != 4 == math.gcd(2, 2) * math.gcd(2, 2)
    # Com mdc(b, c) == 1, vale (sanity check)
    assert math.gcd(12, 4 * 3) == math.gcd(12, 4) * math.gcd(12, 3) == 12

    # (c) a == b (mod n) e d | n => a == b (mod d)
    for n in range(2, 30):
        divs = [d for d in range(1, n + 1) if n % d == 0]
        for a in range(-10, 11):
            for b in range(-10, 11):
                if (a - b) % n == 0:
                    for d in divs:
                        assert (a - b) % d == 0

    # (d) a^2 == a (mod n) => a == 0 ou 1 (mod n): busca exaustiva do mínimo n >= 2
    min_n = None
    witnesses: list[int] = []
    for n in range(2, 25):
        bad = [a for a in range(2, n) if (a * a - a) % n == 0]
        if bad:
            min_n = n
            witnesses = bad
            break
    assert min_n == 6 and witnesses == [3, 4]


def verify_p06() -> None:
    """P06: caça às falhas em árvores binárias cheias (L = 2^h) e máquina com limiar 2y."""
    # Argumento I: enumeração de árvores binárias cheias por altura
    # Representação recursiva: None = folha; (T1, T2) = nó interno
    def leaves(tree: object) -> int:
        if tree is None:
            return 1
        t1, t2 = tree  # type: ignore[misc]
        return leaves(t1) + leaves(t2)

    def height(tree: object) -> int:
        if tree is None:
            return 0
        t1, t2 = tree  # type: ignore[misc]
        return 1 + max(height(t1), height(t2))

    trees_by_h: dict[int, list[object]] = {0: [None]}
    trees_by_h[1] = [(None, None)]
    # Confirma que em h <= 1 toda árvore binária cheia satisfaz L == 2^h
    for h in (0, 1):
        for tr in trees_by_h[h]:
            assert height(tr) == h and leaves(tr) == 2 ** h

    # Em h == 2, geramos todas as árvores cheias de altura 2
    smaller = trees_by_h[0] + trees_by_h[1]
    trees_h2 = [
        (t1, t2)
        for t1 in smaller
        for t2 in smaller
        if 1 + max(height(t1), height(t2)) == 2
    ]
    counterexamples = [tr for tr in trees_h2 if leaves(tr) != 2 ** height(tr)]
    assert len(counterexamples) == 2  # (None, (None, None)) e ((None, None), None)
    ce_tree = (None, (None, None))
    assert height(ce_tree) == 2 and leaves(ce_tree) == 3 != 4
    # E a correção L(T) <= 2^h(T) vale em todas as árvores de altura <= 2
    for tr in trees_by_h[0] + trees_by_h[1] + trees_h2:
        assert leaves(tr) <= 2 ** height(tr)

    # Argumento II: máquina (x, y) -> (x - 2y, y) se x >= 2y > 0; (y, x) se 0 <= x < 2y e y > 0
    def run_buggy_gcd(a: int, b: int, max_steps: int = 50) -> tuple[bool, list[tuple[int, int]]]:
        x, y = a, b
        seen: set[tuple[int, int]] = set()
        path = [(x, y)]
        for _ in range(max_steps):
            if y == 0:
                return True, path
            if (x, y) in seen:
                return False, path
            seen.add((x, y))
            if x >= 2 * y:
                x, y = x - 2 * y, y
            else:
                x, y = y, x
            path.append((x, y))
        return False, path

    # Preservação do MDC testada em pares pequenos
    for a in range(1, 12):
        for b in range(1, 12):
            _, path = run_buggy_gcd(a, b, max_steps=20)
            for x, y in path:
                assert math.gcd(x, y) == math.gcd(a, b)

    # Contraexemplo mínimo global (1, 1)
    ok_11, _ = run_buggy_gcd(1, 1)
    assert not ok_11
    # (1, 2) e (2, 1) terminam!
    ok_12, path_12 = run_buggy_gcd(1, 2)
    assert ok_12 and path_12 == [(1, 2), (2, 1), (0, 1), (1, 0)]
    ok_21, _ = run_buggy_gcd(2, 1)
    assert ok_21
    # Mínimo entre pares distintos a != b é (1, 3) / (3, 1) (soma 4)
    min_distinct = None
    for s_sum in range(3, 15):
        for a in range(1, s_sum):
            b = s_sum - a
            if a != b:
                ok, _ = run_buggy_gcd(a, b)
                if not ok:
                    min_distinct = (a, b)
                    break
        if min_distinct is not None:
            break
    assert min_distinct == (1, 3)
    ok_31, path_31 = run_buggy_gcd(3, 1)
    assert not ok_31 and path_31 == [(3, 1), (1, 1), (1, 1)]
    # E (2, 3) gera ciclo puro de período 2 sem nunca subtrair
    ok_23, path_23 = run_buggy_gcd(2, 3)
    assert not ok_23 and path_23 == [(2, 3), (3, 2), (2, 3)]


def verify_p07() -> float:
    """P07: cadeia de variação TCR coprimo, sistema não coprimo compatível/incompatível e x = 113."""
    # (a) x == 2 (mod 4), 4 (mod 7), 6 (mod 9) -> x == 186 (mod 252)
    N = 4 * 7 * 9
    assert N == 252
    N1, N2, N3 = 63, 36, 28
    y1, y2, y3 = mod_inv(N1, 4), mod_inv(N2, 7), mod_inv(N3, 9)
    assert (y1, y2, y3) == (3, 1, 1)
    x0_a = 2 * N1 * y1 + 4 * N2 * y2 + 6 * N3 * y3
    assert x0_a == 690
    x_a = x0_a % N
    assert x_a == 186
    assert x_a % 4 == 2 and x_a % 7 == 4 and x_a % 9 == 6

    # (b) x == 5 (mod 12), x == 13 (mod 20)
    d = math.gcd(12, 20)
    mmc = (12 // d) * 20
    assert (d, mmc) == (4, 60)
    assert 5 % d == 13 % d == 1
    sols_b = [x for x in range(1, mmc + 1) if x % 12 == 5 and x % 20 == 13]
    assert sols_b == [53]

    # (c) x == 5 (mod 12), x == 15 (mod 20): impossível
    assert 5 % d != 15 % d
    assert [x for x in range(240) if x % 12 == 5 and x % 20 == 15] == []

    # (d) Combinar com x == 3 (mod 11): solução única mod 660
    assert math.gcd(60, 11) == 1
    N_d = 60 * 11
    assert N_d == 660
    sols_d = [
        x for x in range(1, N_d + 1)
        if x % 12 == 5 and x % 20 == 13 and x % 11 == 3
    ]
    assert sols_d == [113]
    x_d = sols_d[0]

    # Traps para expected = 113:
    # 53 (só item (b)), 186 (item (a)), 773 (113 + 660), 653 (erro de sinal k = 10 -> 53 + 60*10)
    assert sols_b[0] == 53
    assert x_a == 186
    assert x_d + N_d == 773
    trap_sign = 53 + 60 * 10
    assert trap_sign == 653 and trap_sign % 12 == 5 and trap_sign % 20 == 13 and trap_sign % 11 != 3

    return float(x_d)


def verify_p08() -> float:
    """P08: divisão euclidiana por subtração simples e acelerada por potências de 2 em (1000, 11)."""
    def div_simple(a: int, b: int) -> tuple[int, int, int]:
        q, r, steps = 0, a, 0
        assert a == b * q + r and r >= 0
        while r >= b:
            prev_r = r
            q += 1
            r -= b
            steps += 1
            assert a == b * q + r and 0 <= r < prev_r
        assert 0 <= r < b
        return q, r, steps

    def div_fast(a: int, b: int) -> tuple[int, int, list[tuple[int, int, int, int]]]:
        q, r = 0, a
        trace: list[tuple[int, int, int, int]] = []
        t = 0
        assert a == b * q + r and r >= 0 and r <= a / (1 << t)
        while r >= b:
            k = 0
            while (1 << (k + 1)) * b <= r:
                k += 1
            chunk = (1 << k) * b
            assert chunk <= r < 2 * chunk
            prev_r = r
            q += 1 << k
            r -= chunk
            t += 1
            assert a == b * q + r and 0 <= r < prev_r / 2 and r <= a / (1 << t)
            trace.append((k, chunk, q, r))
        assert 0 <= r < b
        return q, r, trace

    # Testes gerais em diversas entradas
    for a in (0, 5, 11, 12, 100, 1000):
        for b in (1, 3, 7, 11, 13):
            q1, r1, _ = div_simple(a, b)
            q2, r2, tr = div_fast(a, b)
            assert (q1, r1) == (q2, r2) == divmod(a, b)
            if a >= b:
                bound = int(math.floor(math.log2(a / b))) + 1
                assert len(tr) <= bound
                assert len(tr) == bin(q2).count("1")

    # (c) Instância concreta a = 1000, b = 11
    q_s, r_s, steps_s = div_simple(1000, 11)
    assert (q_s, r_s, steps_s) == (90, 10, 90)
    q_f, r_f, trace_f = div_fast(1000, 11)
    assert (q_f, r_f) == (90, 10)
    assert trace_f == [
        (6, 704, 64, 296),
        (4, 176, 80, 120),
        (3, 88, 88, 32),
        (1, 22, 90, 10),
    ]
    iters = len(trace_f)
    assert iters == 4

    # Traps para expected = 4:
    # 7 (cota superior floor(log2(1000/11)) + 1), 90 (q / versão base), 10 (r), 6 (maior k)
    upper_bound = int(math.floor(math.log2(1000 / 11))) + 1
    assert upper_bound == 7
    assert q_f == 90
    assert r_f == 10
    assert trace_f[0][0] == 6

    return float(iters)


def verify_p09() -> None:
    """P09: multiplicatividade de phi, contraexemplo (2, 2), ordem multiplicativa e n = 15."""
    # (a) phi(mn) == phi(m)*phi(n) para coprimos m, n em [2, 20]
    for m in range(2, 21):
        for n in range(2, 21):
            if math.gcd(m, n) == 1:
                assert euler_phi(m * n) == euler_phi(m) * euler_phi(n)

    # (b) Contraexemplo mínimo (m, n >= 2): (2, 2)
    assert euler_phi(2 * 2) == 2 != 1 == euler_phi(2) * euler_phi(2)

    # (c) Ordem multiplicativa divide phi(n) para n em [2, 25]
    for n in range(2, 26):
        phi_n = euler_phi(n)
        for a in range(1, n):
            if math.gcd(a, n) == 1:
                order = 1
                while pow(a, order, n) != 1:
                    order += 1
                assert phi_n % order == 0

    # Sanity checks citados: phi(36) = 12, ord_15(2) = 4 | 8
    assert euler_phi(36) == euler_phi(4) * euler_phi(9) == 12
    assert pow(2, 4, 15) == 1 and 8 % 4 == 0

    # (d) Busca exaustiva do menor composto n >= 4 com 2 <= a <= n-2, gcd(a,n)=1, a^(n-1) == 1 mod n
    min_comp = None
    witnesses: list[int] = []
    for n in range(4, 50):
        if not is_prime(n):
            bad = [
                a for a in range(2, n - 1)
                if math.gcd(a, n) == 1 and pow(a, n - 1, n) == 1
            ]
            if bad:
                min_comp = n
                witnesses = bad
                break
    assert min_comp == 15 and witnesses == [4, 11]
    assert pow(4, 14, 15) == 1


def verify_p10() -> None:
    """P10: autópsia de três tentativas (24 | p^2 - 1 válida, Euler sem coprimalidade, expoente mod n)."""
    # Tentativa I: 24 | (p^2 - 1) para todos os primos 5 <= p <= 500
    for p in range(5, 501):
        if is_prime(p):
            assert (p * p - 1) % 24 == 0

    # Tentativa II: Passo 3 falha para m não coprimo em n = 6 (mínimo semiprimo pq)
    n2 = 6
    phi2 = euler_phi(n2)
    assert phi2 == 2
    assert pow(0, phi2, n2) == 0 != 1
    assert pow(2, phi2, n2) == 4 != 1
    # Mas RSA ainda funciona em Z_6 para e = 1, d = 1
    for m in range(n2):
        assert pow(pow(m, 1, n2), 1, n2) == m

    # Tentativa III: busca exaustiva do contraexemplo mínimo (n >= 2, gcd(k, n) == 1)
    min_ce = None
    for n in range(2, 20):
        for k in range(1, 20):
            if math.gcd(k, n) == 1:
                for a in range(n):
                    for b in range(a + 1, n):
                        if pow(a, k, n) == pow(b, k, n):
                            min_ce = (n, k, a, b)
                            break
                    if min_ce is not None:
                        break
            if min_ce is not None:
                break
        if min_ce is not None:
            break
    assert min_ce == (3, 2, 1, 2)
    assert math.gcd(2, 3) == 1 and pow(1, 2, 3) == pow(2, 2, 3) == 1
    # Passo 1 e 3 no contraexemplo: u = 2, ku = 4 == 1 (mod 3), mas 2^4 == 1 != 2 (mod 3)
    assert (2 * 2) % 3 == 1 and pow(2, 4, 3) == 1 != 2

    # Sanity check corrigido: n = 15 (phi = 8), k = 3, u = 3 -> a^3 == b^3 (mod 15) => a == b (mod 15)
    vals_15 = [pow(a, 3, 15) for a in range(15)]
    assert len(set(vals_15)) == 15


def verify_p11() -> float:
    """P11: fatoração de Fermat para RSA n = 6161, d = 353 e comparação com n' = 6159."""
    def fermat_factor(n: int) -> tuple[int, int, int, int]:
        assert n >= 3 and n % 2 == 1
        x0 = math.isqrt(n)
        if x0 * x0 < n:
            x0 += 1
        x = x0
        max_x = (n + 1) // 2
        steps = 0
        while True:
            assert x <= max_x
            diff = x * x - n
            y = math.isqrt(diff)
            if y * y == diff:
                return x - y, x + y, x, steps
            x += 1
            steps += 1

    # (c) n = 6161
    p, q, x_hit, steps = fermat_factor(6161)
    assert (p, q, x_hit, steps) == (61, 101, 81, 2)
    assert is_prime(p) and is_prime(q) and p * q == 6161
    assert 79 * 79 - 6161 == 80
    assert 80 * 80 - 6161 == 239
    assert 81 * 81 - 6161 == 400 == 20 * 20

    phi_n = (p - 1) * (q - 1)
    assert phi_n == 6000
    d_priv = mod_inv(17, phi_n)
    assert d_priv == 353
    assert (17 * d_priv) % phi_n == 1

    # (d) n' = 3 * 2053 = 6159
    assert is_prime(2053) and 3 * 2053 == 6159
    p2, q2, x2_hit, steps2 = fermat_factor(6159)
    assert (p2, q2, x2_hit, steps2) == (3, 2053, 1028, 949)
    assert 1028 ** 2 - 1025 ** 2 == 6159

    # Traps para expected = 353:
    # 4349 (17^-1 mod 6161), 5647 (-353 mod 6000), 352 (quociente 6000 // 17), 6000 (phi(n))
    assert mod_inv(17, 6161) == 4349
    assert (-353) % 6000 == 5647
    assert 6000 // 17 == 352
    assert phi_n == 6000

    return float(d_priv)


def verify_p12() -> None:
    """P12: números de Fermat, autoinversos em Z_p vs compostos (min n = 4) e Mersenne."""
    # (a) Números de Fermat F_n = 2^(2^n) + 1
    fermat = [2 ** (2 ** n) + 1 for n in range(7)]
    assert fermat[:4] == [3, 5, 17, 257]
    for n in range(1, len(fermat)):
        prod = 1
        for k in range(n):
            prod *= fermat[k]
        assert fermat[n] == prod + 2
    for i in range(len(fermat)):
        for j in range(i + 1, len(fermat)):
            assert math.gcd(fermat[i], fermat[j]) == 1

    # (b) Para primo p >= 3, x^2 == 1 (mod p) tem exatamente {1, p - 1}
    for p in range(3, 60):
        if is_prime(p):
            roots = [x for x in range(1, p) if (x * x) % p == 1]
            assert roots == [1, p - 1]

    # (c) Contraexemplo mínimo composto n >= 4 com <= 2 raízes de x^2 == 1 em Z_n^*: n = 4
    min_comp_c = None
    for n in range(4, 30):
        if not is_prime(n):
            roots = [x for x in range(1, n) if math.gcd(x, n) == 1 and (x * x) % n == 1]
            if len(roots) <= 2:
                min_comp_c = n
                break
    assert min_comp_c == 4
    assert [x for x in range(1, 4) if math.gcd(x, 4) == 1 and (x * x) % 4 == 1] == [1, 3]

    # (d) Se 2^n - 1 é primo, então n é primo (testado para n = 1..30)
    for n in range(1, 31):
        mersenne = (1 << n) - 1
        if is_prime(mersenne):
            assert is_prime(n)
    # Sanity check: n = 6 = 2 * 3 -> 63 = 3 * 21
    assert (2 ** 6 - 1) == 63 == (2 ** 2 - 1) * (2 ** 4 + 2 ** 2 + 1)


def verify_p13() -> float:
    """P13: ataque de módulo comum no RSA em (n=221, e1=5, e2=7, c1=29, c2=74) -> m = 48."""
    n, p, q = 221, 13, 17
    assert p * q == n and is_prime(p) and is_prime(q)
    phi_n = (p - 1) * (q - 1)
    assert phi_n == 192
    e1, e2 = 5, 7
    assert math.gcd(e1, phi_n) == 1 and math.gcd(e2, phi_n) == 1 and math.gcd(e1, e2) == 1

    # (b) Caso de fronteira: se 0 < m < n e gcd(m, n) > 1, então gcd(m^e2 mod n, n) in {p, q}
    for m_bad in range(1, n):
        if math.gcd(m_bad, n) > 1:
            c2_bad = pow(m_bad, e2, n)
            g_bad = math.gcd(c2_bad, n)
            assert g_bad in (p, q)
            d1 = mod_inv(e1, phi_n)
            c1_bad = pow(m_bad, e1, n)
            assert pow(c1_bad, d1, n) == m_bad

    # (c) Execução do ataque em c1 = 29, c2 = 74
    d_e, s, t, _ = extended_gcd(e1, e2)
    assert (d_e, s, t) == (1, 3, -2)
    assert 5 * s + 7 * t == 1

    c1, c2 = 29, 74
    c2_inv = mod_inv(c2, n)
    assert c2_inv == 3 and (74 * 3) % n == 1

    c1_pow = pow(c1, s, n)
    c2_inv_pow = pow(c2_inv, -t, n)
    assert c1_pow == 79 and c2_inv_pow == 9
    m_rec = (c1_pow * c2_inv_pow) % n
    assert m_rec == 48

    # Conferência direta: 48^5 mod 221 == 29 e 48^7 mod 221 == 74
    assert pow(m_rec, e1, n) == c1
    assert pow(m_rec, e2, n) == c2

    # Traps para expected = 48:
    # 107 (c1^3 * c2^2 sem inverter), 16 (c1^3 * c2^-1 expoente 1),
    # 79 (só c1^3), 146 (trocar s e t: (c1^-1)^2 * c2^3)
    c1_inv = mod_inv(c1, n)
    assert (pow(c1, 3, n) * pow(c2, 2, n)) % n == 107
    assert (pow(c1, 3, n) * c2_inv) % n == 16
    assert pow(c1, 3, n) == 79
    assert (pow(c1_inv, 2, n) * pow(c2, 3, n)) % n == 146

    return float(m_rec)


def verify_p14() -> None:
    """P14: Teorema de Wilson, máquina de pareamento em Z_p e raízes quadradas de -1."""
    # (a) e (b) Critério exato de Wilson para n = 2..40
    for n in range(2, 41):
        wilson = math.factorial(n - 1) % n == n - 1
        assert wilson == is_prime(n)
        if not is_prime(n):
            if n == 4:
                assert math.factorial(3) % 4 == 2
            else:
                assert math.factorial(n - 1) % n == 0

    # (b) Simulação explícita da máquina de pareamento de inversos para primos 5 <= p <= 37
    for p in range(5, 38):
        if is_prime(p):
            target = math.factorial(p - 2) % p
            S0 = set(range(2, p - 1))
            S = set(S0)
            P = 1
            steps = 0
            while S:
                # Verifica invariante: S <= S0, fechamento sob inverso, P == 1 mod p, produto preservado
                assert S.issubset(S0) and P == 1
                prod_S = 1
                for x in S:
                    prod_S = (prod_S * x) % p
                    assert mod_inv(x, p) in S
                assert (P * prod_S) % p == target

                a = min(S)
                a_inv = mod_inv(a, p)
                assert a_inv in S and a_inv != a
                prev_v = len(S)
                S.remove(a)
                S.remove(a_inv)
                P = (P * a * a_inv) % p
                steps += 1
                assert len(S) == prev_v - 2
            assert steps == (p - 3) // 2
            assert P == 1 and target == 1
            assert (target * (p - 1)) % p == p - 1

    # (c) Critério de x^2 == -1 (mod p) para primos ímpares p <= 60
    for p in range(3, 60):
        if is_prime(p):
            sols = [x for x in range(p) if (x * x) % p == p - 1]
            if p % 4 == 1:
                r = math.factorial((p - 1) // 2) % p
                assert (r * r) % p == p - 1
                assert set(sols) == {r, p - r}
            else:
                assert sols == []

    # (d) Instância concreta p = 13 e sanity checks p = 5, 17, 7
    r_13 = math.factorial(6) % 13
    assert math.factorial(6) == 720 and r_13 == 5
    assert (5 * 5) % 13 == 12 and (8 * 8) % 13 == 12
    assert math.factorial(2) % 5 == 2 and (2 * 2) % 5 == 4
    assert math.factorial(8) == 40320 and math.factorial(8) % 17 == 13 and (13 * 13) % 17 == 16
    assert sorted({(x * x) % 7 for x in range(7)}) == [0, 1, 2, 4]


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-03.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    p01_rem = verify_p01()
    verify_p02()
    p03_cost = verify_p03()
    verify_p04()
    verify_p05()
    verify_p06()
    p07_val = verify_p07()
    p08_iters = verify_p08()
    verify_p09()
    verify_p10()
    p11_d = verify_p11()
    verify_p12()
    p13_msg = verify_p13()
    verify_p14()

    validate_env_numeric_checks({
        "pratica-parte-03-p01": p01_rem,
        "pratica-parte-03-p03": p03_cost,
        "pratica-parte-03-p07": p07_val,
        "pratica-parte-03-p08": p08_iters,
        "pratica-parte-03-p11": p11_d,
        "pratica-parte-03-p13": p13_msg,
    })
    print("pratica_parte_03_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
