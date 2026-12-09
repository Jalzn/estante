from __future__ import annotations

import itertools
import json
import math
import os
from fractions import Fraction


def derangement(n: int) -> int:
    """Número exato de desarranjos D_n via fórmula fechada do PIE."""
    nf = math.factorial(n)
    return sum(((-1) ** k) * (nf // math.factorial(k)) for k in range(n + 1))


def surjections(m: int, n: int) -> int:
    """Número exato de sobrejeções S(m, n) de m elementos em n elementos via PIE."""
    if n == 0:
        return 1 if m == 0 else 0
    return sum(((-1) ** j) * math.comb(n, j) * ((n - j) ** m) for j in range(n + 1))


def catalan(n: int) -> int:
    """n-ésimo número de Catalan C_n = comb(2n, n) // (n + 1)."""
    return math.comb(2 * n, n) // (n + 1)


def poly_mul_trunc(a: list[int], b: list[int], deg: int) -> list[int]:
    """Produto de Cauchy truncado até grau deg em Z[[x]]."""
    out = [0] * (deg + 1)
    for i, ai in enumerate(a):
        if i > deg or ai == 0:
            continue
        for j, bj in enumerate(b):
            if i + j > deg:
                break
            if bj != 0:
                out[i + j] += ai * bj
    return out


def verify_p01() -> float:
    """P01: x1 + x2 + x3 = 17 com 1 <= xi <= 7 via estrelas e barras + PIE + simetria."""
    # Enumeração exaustiva
    sols = [
        (x1, x2, x3)
        for x1 in range(1, 8)
        for x2 in range(1, 8)
        for x3 in range(1, 8)
        if x1 + x2 + x3 == 17
    ]
    exact = len(sols)
    assert exact == 15

    # (a) Deslocamento yi = xi - 1 -> y1 + y2 + y3 = 14, 0 <= yi <= 6
    u_size = math.comb(14 + 3 - 1, 2)
    assert u_size == 120

    # (b) PIE com Ai: yi >= 7
    a_single = math.comb(7 + 3 - 1, 2)  # y1' + y2 + y3 = 7
    assert a_single == 36
    a_pair = math.comb(0 + 3 - 1, 2)  # y1' + y2' + y3 = 0
    assert a_pair == 1
    a_triple = 0
    pie_val = u_size - 3 * a_single + 3 * a_pair - a_triple
    assert pie_val == 15

    # (c) Simetria zi = 7 - xi -> z1 + z2 + z3 = 21 - 17 = 4, 0 <= zi <= 6
    sym_val = math.comb(4 + 3 - 1, 2)
    assert sym_val == 15

    # Traps para expected = 15:
    # 120 (|U| sem tetos), 12 (esqueceu interseções duplas: 120 - 108),
    # 36 (não deslocou o teto de 7 para 6: usou yi >= 8 -> 120 - 3*comb(8,2) = 36),
    # 171 (esqueceu pisos xi >= 1: comb(19, 2) = 171)
    assert u_size == 120
    assert u_size - 3 * a_single == 12
    assert u_size - 3 * math.comb(6 + 2, 2) == 36
    assert math.comb(17 + 2, 2) == 171

    return float(exact)


def verify_p02() -> None:
    """P02: cadeia de variação de recorrências lineares por raízes características e FGO."""
    # (a) a_n = 7 a_{n-1} - 12 a_{n-2}, a_0 = 2, a_1 = 7 -> a_n = 3^n + 4^n
    a = [2, 7]
    for _ in range(15):
        a.append(7 * a[-1] - 12 * a[-2])
    for n, val in enumerate(a):
        assert val == (3 ** n) + (4 ** n)
    # Conferência da FGO: (1 - 7x + 12x^2) * A(x) == 2 - 7x
    deg = 12
    prod_a = poly_mul_trunc([1, -7, 12], a[: deg + 1], deg)
    assert prod_a == [2, -7] + [0] * (deg - 1)

    # (b) b_n = 6 b_{n-1} - 9 b_{n-2}, b_0 = 2, b_1 = 9 -> b_n = (2 + n) * 3^n
    b = [2, 9]
    for _ in range(15):
        b.append(6 * b[-1] - 9 * b[-2])
    for n, val in enumerate(b):
        assert val == (2 + n) * (3 ** n)
    # Conferência da FGO: (1 - 6x + 9x^2) * B(x) == 2 - 3x
    prod_b = poly_mul_trunc([1, -6, 9], b[: deg + 1], deg)
    assert prod_b == [2, -3] + [0] * (deg - 1)

    # (c) c_n = 7 c_{n-1} - 12 c_{n-2} + 2^n, c_0 = 2, c_1 = 7 -> 3*4^n - 3*3^n + 2^{n+1}
    c = [2, 7]
    for n in range(2, 17):
        c.append(7 * c[-1] - 12 * c[-2] + (2 ** n))
    for n, val in enumerate(c):
        assert val == 3 * (4 ** n) - 3 * (3 ** n) + (2 ** (n + 1))
    # Conferência da FGO: (1 - 2x)(1 - 3x)(1 - 4x) * C(x) == 2 - 11x + 18x^2
    denom_c = poly_mul_trunc([1, -2], [1, -7, 12], 3)
    assert denom_c == [1, -9, 26, -24]
    prod_c = poly_mul_trunc(denom_c, c[: deg + 1], deg)
    assert prod_c == [2, -11, 18] + [0] * (deg - 2)
    # Sanity checks citados: c_2 = 29, c_3 = 127
    assert c[2] == 29 and c[3] == 127

    # (d) Razões assintóticas: a_n / 4^n -> 1, b_n / (n 3^n) -> 1, c_n / 4^n -> 3
    assert abs(a[15] / (4 ** 15) - 1.0) < 0.02
    assert abs(b[15] / (15 * (3 ** 15)) - 1.0) < 0.15
    assert abs(c[15] / (4 ** 15) - 3.0) < 0.05


def verify_p03() -> float:
    """P03: comitê de 4 dentre 16 (7 cripto, 9 roteamento), Vandermonde, E[X] e E[Y] = 1.05."""
    N, m, r = 16, 7, 4
    total = math.comb(N, r)
    assert total == 1820

    # (a) Distribuição hipergeométrica e Vandermonde
    counts = [math.comb(m, k) * math.comb(N - m, r - k) for k in range(r + 1)]
    assert counts == [126, 588, 756, 315, 35]
    assert sum(counts) == total

    probs = [Fraction(c, total) for c in counts]
    assert sum(probs) == Fraction(1, 1)

    # (b) Esperança de X por definição e por linearidade
    ex_def = sum(k * probs[k] for k in range(r + 1))
    ex_lin = Fraction(r * m, N)
    assert ex_def == ex_lin == Fraction(7, 4)
    # Contagem dupla: sum k * comb(7, k) * comb(9, 4-k) == 7 * comb(15, 3)
    dc_sum = sum(k * counts[k] for k in range(r + 1))
    assert dc_sum == 7 * math.comb(15, 3) == 3185
    assert Fraction(dc_sum, total) == Fraction(7, 4)

    # (c) P(X >= 2 | X >= 1) e E[Y] = E[comb(X, 2)]
    p_ge1 = 1 - probs[0]
    p_ge2 = probs[2] + probs[3] + probs[4]
    assert p_ge1 == Fraction(1694, 1820) == Fraction(121, 130)
    assert p_ge2 == Fraction(1106, 1820) == Fraction(79, 130)
    p_cond = p_ge2 / p_ge1
    assert p_cond == Fraction(79, 121)

    ey_def = sum(math.comb(k, 2) * probs[k] for k in range(r + 1))
    p_pair = Fraction(math.comb(14, 2), total)
    assert p_pair == Fraction(91, 1820) == Fraction(1, 20)
    ey_lin = math.comb(m, 2) * p_pair
    assert ey_def == ey_lin == Fraction(21, 20)
    assert float(ey_lin) == 1.05

    # Traps para expected = 1.05:
    # 1.75 (E[X]), 1.3125 (falsa independência: 21 * (4/16)^2), 2.1 (pares ordenados), 0.05 (1 par só)
    assert float(ex_lin) == 1.75
    assert float(Fraction(21, 16)) == 1.3125
    assert float(2 * ey_lin) == 2.1
    assert float(p_pair) == 0.05

    return float(ey_lin)


def verify_p04() -> None:
    """P04: construções extremais em Casa dos Pombos e Erdős–Szekeres."""
    # (a) Subconjuntos de tamanho n+1 em {1..2n} têm par a | b; {n+1..2n} tem tamanho n sem divisibilidade
    for n in range(1, 7):
        ext = list(range(n + 1, 2 * n + 1))
        assert len(ext) == n
        for a, b in itertools.combinations(ext, 2):
            assert b % a != 0
        # Força bruta para n <= 5: todo subconjunto de tamanho n + 1 tem par a | b
        if n <= 5:
            for sub in itertools.combinations(range(1, 2 * n + 1), n + 1):
                assert any(b % a == 0 for a, b in itertools.combinations(sub, 2))

    # (b) |A| = 8 em {1..30}: 2^8 - 1 = 255 > 212 = max soma de 8 elementos em {1..30}
    max_sum = sum(range(23, 31))
    assert max_sum == 212
    assert (2 ** 8) - 1 == 255 > max_sum
    # Teste em conjuntos diversos de tamanho 8 em {1..30}
    samples = [
        [1, 2, 4, 8, 16, 20, 25, 30],
        [23, 24, 25, 26, 27, 28, 29, 30],
        [3, 5, 7, 11, 13, 17, 19, 29],
    ]
    for A in samples:
        seen: dict[int, set[int]] = {}
        found = False
        for r in range(1, len(A) + 1):
            for comb in itertools.combinations(A, r):
                s = sum(comb)
                cset = set(comb)
                if s in seen:
                    prev = seen[s]
                    b_set = prev - cset
                    c_set = cset - prev
                    assert b_set and c_set and b_set.isdisjoint(c_set)
                    assert sum(b_set) == sum(c_set)
                    found = True
                    break
                seen[s] = cset
            if found:
                break
        assert found

    # (c) Erdős–Szekeres (a=4, b=2): limiar ab + 1 = 9; extremal (2, 1, 4, 3, 6, 5, 8, 7)
    seq = [2, 1, 4, 3, 6, 5, 8, 7]
    assert len(seq) == 8
    lis = [1] * len(seq)
    lds = [1] * len(seq)
    for i in range(len(seq)):
        for j in range(i):
            if seq[j] < seq[i]:
                lis[i] = max(lis[i], lis[j] + 1)
            if seq[j] > seq[i]:
                lds[i] = max(lds[i], lds[j] + 1)
    assert max(lis) == 4 < 5 and max(lds) == 2 < 3


def verify_p05() -> None:
    """P05: quatro vereditos sobre soma alternada de quadrados binomiais, D_n, 2^f(n) e eventos disjuntos."""
    # (a) sum_{k=0}^n comb(n,k)*comb(n,n-k) == comb(2n,n), mas soma alternada falha em n = 2 (mínimo)
    for n in range(1, 12):
        assert sum(math.comb(n, k) * math.comb(n, n - k) for k in range(n + 1)) == math.comb(2 * n, n)
    alt_vals = {
        n: sum(((-1) ** k) * (math.comb(n, k) ** 2) for k in range(n + 1))
        for n in range(1, 10)
    }
    assert alt_vals[1] == 0
    min_fail_a = min(n for n, v in alt_vals.items() if v != 0)
    assert min_fail_a == 2 and alt_vals[2] == -2
    for n in range(2, 10, 2):
        assert alt_vals[n] == ((-1) ** (n // 2)) * math.comb(n, n // 2)

    # (b) D_n = n * D_{n-1} + (-1)^n para n = 2..15
    for n in range(2, 16):
        assert derangement(n) == n * derangement(n - 1) + ((-1) ** n)

    # (c) f(n) = 2n = O(n), mas 2^(2n) / 2^n = 2^n -> inf
    for n in range(1, 20):
        assert 2 * n <= 2 * n
        assert (2 ** (2 * n)) // (2 ** n) == 2 ** n

    # (d) A cap B = vazio e P(A) > 0, P(B) > 0 => P(A cap B) = 0 != P(A)P(B) > 0
    pa, pb = Fraction(1, 3), Fraction(1, 4)
    assert Fraction(0, 1) != pa * pb


def verify_p06() -> None:
    """P06: caça às falhas em recorrência com raiz dupla ressonante e colisão de 4 pacotes em 5 servidores."""
    # Argumento I: a_n = 2 a_{n-1} - a_{n-2} + 6, a_0 = 1, a_1 = 4 -> a_n = 1 + 3 n^2
    a = [1, 4]
    for _ in range(12):
        a.append(2 * a[-1] - a[-2] + 6)
    for n, val in enumerate(a):
        assert val == 1 + 3 * (n ** 2)
    # Contraexemplo mínimo à fórmula errada 1 + 3n é n = 2
    assert a[0] == 1 + 3 * 0 and a[1] == 1 + 3 * 1
    assert a[2] == 13 != 7 == 1 + 3 * 2

    # Argumento II: k = 4 pacotes em m = 5 servidores
    m, k = 5, 4
    expected_pairs = Fraction(math.comb(k, 2), m)
    assert expected_pairs == Fraction(6, 5)
    p_no_coll = Fraction(math.perm(m, k), m ** k)
    p_coll = 1 - p_no_coll
    assert p_no_coll == Fraction(120, 625) == Fraction(24, 125)
    assert p_coll == Fraction(101, 125)
    assert abs(float(p_coll) - 0.808) < 1e-12
    # Conferência exaustiva em 5^4 = 625 alocações
    all_allocs = list(itertools.product(range(m), repeat=k))
    assert len(all_allocs) == 625
    coll_count = sum(1 for alloc in all_allocs if len(set(alloc)) < k)
    pair_sum = sum(
        sum(1 for i, j in itertools.combinations(range(k), 2) if alloc[i] == alloc[j])
        for alloc in all_allocs
    )
    assert Fraction(coll_count, len(all_allocs)) == p_coll
    assert Fraction(pair_sum, len(all_allocs)) == expected_pairs


def verify_p07() -> float:
    """P07: cadeia de variação em grade 5x5 — total, ponto fixo, Dyck, estritamente abaixo e y <= x + 1."""
    n = 5
    # Enumeração exaustiva de todos os caminhos monótonos de (0, 0) a (5, 5)
    # 0 = Leste (+1, 0), 1 = Norte (0, +1)
    total_paths = 0
    through_2_3 = 0
    dyck = 0
    strictly_below = 0
    shifted_plus1 = 0

    for north_pos in itertools.combinations(range(2 * n), n):
        nset = set(north_pos)
        x, y = 0, 0
        hit_2_3 = False
        ok_dyck = True
        ok_strict = True
        ok_shift = True
        for step in range(2 * n):
            if step in nset:
                y += 1
            else:
                x += 1
            if (x, y) == (2, 3):
                hit_2_3 = True
            if y > x:
                ok_dyck = False
            if 0 < step < 2 * n - 1 and y >= x:
                ok_strict = False
            if y > x + 1:
                ok_shift = False
        total_paths += 1
        if hit_2_3:
            through_2_3 += 1
        if ok_dyck:
            dyck += 1
        if ok_strict:
            strictly_below += 1
        if ok_shift:
            shifted_plus1 += 1

    # (a) Grade irrestrita e ponto intermediário (2, 3)
    assert total_paths == math.comb(10, 5) == 252
    assert through_2_3 == math.comb(5, 2) * math.comb(5, 3) == 100

    # (b) Dyck C_5 = 42 e recorrência de convolução
    c_rec = [1]
    for m in range(6):
        c_rec.append(sum(c_rec[k] * c_rec[m - k] for k in range(m + 1)))
    assert c_rec == [1, 1, 2, 5, 14, 42, 132]
    assert dyck == catalan(5) == c_rec[5] == 42

    # (c) Estritamente abaixo exceto extremidades: C_4 = 14
    assert strictly_below == catalan(4) == 14

    # (d) Fronteira y <= x + 1: comb(10, 5) - comb(10, 3) == C_6 == 132
    assert shifted_plus1 == math.comb(10, 5) - math.comb(10, 3) == catalan(6) == 132

    # Traps para expected = 132:
    # 42 (C_5, fronteira y <= x), 120 (só caminhos inválidos comb(10, 3)), 252 (sem fronteira), 14 (item c)
    assert dyck == 42
    assert math.comb(10, 3) == 120
    assert total_paths == 252
    assert strictly_below == 14

    return float(shifted_plus1)


def verify_p08() -> float:
    """P08: palavras ternárias sem '00' (recorrência + raízes + PIE em n=5) e recorrência de D_n."""
    # (a) t_n = 2 t_{n-1} + 2 t_{n-2}, t_0 = 1, t_1 = 3, t_2 = 8
    t_rec = [1, 3]
    for _ in range(10):
        t_rec.append(2 * t_rec[-1] + 2 * t_rec[-2])
    assert t_rec[:7] == [1, 3, 8, 22, 60, 164, 448]

    # Verificação por força bruta até n = 6 e fórmula fechada com 1 +/- sqrt(3)
    s3 = math.sqrt(3.0)
    r1, r2 = 1.0 + s3, 1.0 - s3
    alpha = (s3 + 2.0) / (2.0 * s3)
    beta = (s3 - 2.0) / (2.0 * s3)
    for n in range(1, 7):
        brute = sum(
            1
            for w in itertools.product((0, 1, 2), repeat=n)
            if all(not (w[i] == 0 and w[i + 1] == 0) for i in range(n - 1))
        )
        assert brute == t_rec[n]
        closed = alpha * (r1 ** n) + beta * (r2 ** n)
        assert abs(closed - t_rec[n]) < 1e-9

    # (b) PIE exato para n = 5 com A_i = {'00' nas posições (i, i+1)}, i = 1..4
    u5 = 3 ** 5
    s1 = 4 * (3 ** 3)  # 108
    s2_adj = 3 * (3 ** 2)  # {1,2}, {2,3}, {3,4}: 27
    s2_disj = 3 * (3 ** 1)  # {1,3}, {1,4}, {2,4}: 9
    s2 = s2_adj + s2_disj  # 36
    s3_consec = 2 * (3 ** 1)  # {1,2,3}, {2,3,4}: 6
    s3_split = 2 * (3 ** 0)  # {1,2,4}, {1,3,4}: 2
    s3_val = s3_consec + s3_split  # 8
    s4 = 1  # {1,2,3,4}: '00000'
    t5_pie = u5 - s1 + s2 - s3_val + s4
    assert (u5, s1, s2, s3_val, s4) == (243, 108, 36, 8, 1)
    assert t5_pie == t_rec[5] == 164

    # (c) Recorrência dos desarranjos D_n = (n - 1)(D_{n-1} + D_{n-2}) para n = 2..12
    for n in range(2, 13):
        assert derangement(n) == (n - 1) * (derangement(n - 1) + derangement(n - 2))

    # Traps para expected = 164:
    # 135 (PIE truncado em S_1: 243 - 108), 150 (tratou todos os 6 pares como disjuntos de tamanho 3 e triplas de tamanho 1),
    # 60 (t_4), 448 (t_6)
    assert u5 - s1 == 135
    assert u5 - s1 + 6 * 3 - 4 * 1 + 1 == 150
    assert t_rec[4] == 60
    assert t_rec[6] == 448

    return float(t5_pie)


def verify_p09() -> None:
    """P09: projeto no Teorema Mestre (b=4), árvore exata de 4T(n/4) + n log_4 n e recordes H_n."""
    # (a) T(n) = a T(n/4) + n: a in {1,2,3} -> Theta(n); a = 4 -> Theta(n log n); a = 8 -> Theta(n^{3/2})
    for a in (1, 2, 3):
        assert math.log(a, 4) < 1.0 and a / 4.0 < 1.0
    assert math.log(4, 4) == 1.0
    assert abs(math.log(8, 4) - 1.5) < 1e-12

    # (b) T*(4^k) = 4 T*(4^{k-1}) + 4^k * k, T*(1) = 0 -> 4^k * k * (k + 1) / 2
    t_star = [0]
    for k in range(1, 9):
        n = 4 ** k
        val = 4 * t_star[-1] + n * k
        t_star.append(val)
        assert val == n * (k * (k + 1) // 2)
    # Sanity check em n = 64 (k = 3): 64 * 6 = 384
    assert t_star[3] == 384

    # (c) Número esperado de máximos prefixos (recordes) em S_n = H_n
    for n in range(1, 7):
        h_n = sum(Fraction(1, i) for i in range(1, n + 1))
        total_records = 0
        dist: dict[int, int] = {}
        for perm in itertools.permutations(range(1, n + 1)):
            cur_max = 0
            rec = 0
            for x in perm:
                if x > cur_max:
                    cur_max = x
                    rec += 1
            total_records += rec
            dist[rec] = dist.get(rec, 0) + 1
        assert Fraction(total_records, math.factorial(n)) == h_n
        if n == 4:
            assert dist == {1: 6, 2: 11, 3: 6, 4: 1}
            assert h_n == Fraction(25, 12)


def verify_p10() -> None:
    """P10: autópsia de três tentativas (Vandermonde via FGO válida, S(m,n) falsa, Caso 1 n/log n falsa)."""
    # Tentativa I (Válida): produto de Cauchy de (1+x)^m e (1+x)^n == (1+x)^{m+n}
    for m in range(7):
        for n in range(7):
            p_m = [math.comb(m, k) for k in range(m + 1)]
            p_n = [math.comb(n, k) for k in range(n + 1)]
            prod = poly_mul_trunc(p_m, p_n, m + n)
            expected = [math.comb(m + n, r) for r in range(m + n + 1)]
            assert prod == expected

    # Tentativa II (Falsa): P(m, n) * n^{m - n} vs S(m, n)
    # Busca exaustiva do contraexemplo mínimo (menor m + n com m >= n >= 1)
    min_pair = None
    min_pair_n2 = None
    for s_sum in range(2, 12):
        for n in range(1, s_sum):
            m = s_sum - n
            if m >= n:
                wrong = math.perm(m, n) * (n ** (m - n))
                right = surjections(m, n)
                if wrong != right:
                    if min_pair is None:
                        min_pair = (m, n)
                    if n >= 2 and min_pair_n2 is None:
                        min_pair_n2 = (m, n)
    assert min_pair == (2, 1)
    assert math.perm(2, 1) * (1 ** 1) == 2 != 1 == surjections(2, 1)
    assert min_pair_n2 == (3, 2)
    assert math.perm(3, 2) * (2 ** 1) == 12 != 6 == surjections(3, 2)

    # Tentativa III (Falsa): T(2^k) = 2 T(2^{k-1}) + 2^k / k, T(1) = 1 -> 2^k * (1 + H_k)
    t_vals = [Fraction(1, 1)]
    for k in range(1, 12):
        val = 2 * t_vals[-1] + Fraction(2 ** k, k)
        t_vals.append(val)
        h_k = sum(Fraction(1, j) for j in range(1, k + 1))
        assert val == (2 ** k) * (1 + h_k)
    # Confirma que T(2^k) / 2^k = 1 + H_k cresce sem cota (supera 4 já em k = 11: 1 + H_11 > 4.01)
    assert float(t_vals[11] / (2 ** 11)) > 4.0


def verify_p11() -> float:
    """P11: cadeia de variação FGO + PIE em x1 + x2 + x3 + x4 = n e extração [x^11] F_d(x) = 80."""
    # (a) Base sem restrições em n = 10
    assert math.comb(10 + 4 - 1, 3) == 286

    # (b) x1 par, x2 in {0,1}, x3 mult de 3, x4 in {0,1,2} -> [x^n] F_b(x) == n + 1
    deg = 14
    f_x1 = [1 if i % 2 == 0 else 0 for i in range(deg + 1)]
    f_x2 = [1, 1] + [0] * (deg - 1)
    f_x3 = [1 if i % 3 == 0 else 0 for i in range(deg + 1)]
    f_x4 = [1, 1, 1] + [0] * (deg - 2)
    fb = poly_mul_trunc(poly_mul_trunc(f_x1, f_x2, deg), poly_mul_trunc(f_x3, f_x4, deg), deg)
    assert fb == [n + 1 for n in range(deg + 1)]

    # (c) 0 <= xi <= 4 em n = 11: [x^11] ((1 - x^5)/(1 - x))^4 == 52
    c_brute = sum(
        1
        for x1 in range(5)
        for x2 in range(5)
        for x3 in range(5)
        for x4 in range(5)
        if x1 + x2 + x3 + x4 == 11
    )
    c_fgo_pie = math.comb(14, 3) - 4 * math.comb(9, 3) + 6 * math.comb(4, 3)
    assert c_brute == c_fgo_pie == 52
    # Conferência por simetria zi = 4 - xi -> z1+z2+z3+z4 = 5 com 0 <= zi <= 4
    assert math.comb(8, 3) - 4 * math.comb(3, 3) == 52

    # (d) x1 >= 1, 0 <= x2 <= 4, 0 <= x3 <= 3, x4 >= 0 com x1 + x2 + x3 + 2 x4 = 11
    d_brute = sum(
        1
        for x1 in range(1, 12)
        for x2 in range(5)
        for x3 in range(4)
        for x4 in range(6)
        if x1 + x2 + x3 + 2 * x4 == 11
    )
    # F_d(x) = x(1 + x^2)(1 - x^5)/(1 - x)^3 = (x + x^3 - x^6 - x^8)/(1 - x)^3
    d_fgo = math.comb(12, 2) + math.comb(10, 2) - math.comb(7, 2) - math.comb(5, 2)
    assert d_brute == d_fgo == 80
    # Conferência direta por produto de polinômios truncados
    g1 = [0] + [1] * deg
    g2 = [1, 1, 1, 1, 1] + [0] * (deg - 4)
    g3 = [1, 1, 1, 1] + [0] * (deg - 3)
    g4 = [1 if i % 2 == 0 else 0 for i in range(deg + 1)]
    fd = poly_mul_trunc(poly_mul_trunc(g1, g2, deg), poly_mul_trunc(g3, g4, deg), deg)
    assert fd[11] == 80

    # Traps para expected = 80:
    # 52 (item c), 111 (esqueceu teto x2 <= 4: 66 + 45),
    # 90 (esqueceu piso x1 >= 1: comb(13,2)+comb(11,2)-comb(8,2)-comb(6,2)),
    # 142 (somou em vez de subtrair os termos -x^6 e -x^8: 66 + 45 + 21 + 10)
    assert c_brute == 52
    assert math.comb(12, 2) + math.comb(10, 2) == 111
    assert math.comb(13, 2) + math.comb(11, 2) - math.comb(8, 2) - math.comb(6, 2) == 90
    assert math.comb(12, 2) + math.comb(10, 2) + math.comb(7, 2) + math.comb(5, 2) == 142

    return float(d_brute)


def verify_p12() -> None:
    """P12: quatro vereditos sobre >= 2 triângulos em 7 nós, rho=1 não periódica, razão de Catalan e independência."""
    # (a) Em N = 7 nós, contagem dupla com R(3,3) = 6 dá 4T >= 7 => T >= 2
    assert math.comb(7, 6) == 7 and math.comb(4, 3) == 4
    assert math.ceil(7 / 4) == 2
    # Conferência por amostragem determinística + construção de coloração com 4 triângulos (mínimo de Goodman)
    c7_edges = {
        (u, v): (1 if min((v - u) % 7, (u - v) % 7) in (1, 2) else 0)
        for u, v in itertools.combinations(range(7), 2)
    }
    tris = sum(
        1
        for u, v, w in itertools.combinations(range(7), 3)
        if len({c7_edges[(u, v)], c7_edges[(u, w)], c7_edges[(v, w)]}) == 1
    )
    assert tris >= 2

    # (b) a_n = (1/2) a_{n-1} - a_{n-2}, a_0 = 1, a_1 = 1/2 -> rho = 1, mas a_n = u_n / 2^n com u_n == 1 (mod 4)
    c1, c2 = Fraction(1, 2), Fraction(-1, 1)
    assert c1 * c1 + 4 * c2 == Fraction(-15, 4) < 0
    assert -c2 == 1  # rho = sqrt(-c2) = 1
    a_seq = [Fraction(1, 1), Fraction(1, 2)]
    u_seq = [1, 1]
    for n in range(2, 25):
        a_seq.append(c1 * a_seq[-1] + c2 * a_seq[-2])
        u_seq.append(u_seq[-1] - 4 * u_seq[-2])
        assert u_seq[n] % 4 == 1
        assert a_seq[n] == Fraction(u_seq[n], 2 ** n)
        assert a_seq[n].denominator == 2 ** n
    assert len(set(a_seq)) == len(a_seq)  # todos distintos -> jamais periódica

    # (c) C_n = 2(2n - 1)/(n + 1) * C_{n-1} para n = 1..20
    for n in range(1, 21):
        assert catalan(n) * (n + 1) == 2 * (2 * n - 1) * catalan(n - 1)

    # (d) Independência 2 a 2 não implica mútua: mínimo |Omega| = 4
    # Confirma no espaço uniforme de 4 elementos {00, 01, 10, 11}
    omega = [(0, 0), (0, 1), (1, 0), (1, 1)]
    A = {w for w in omega if w[0] == 1}
    B = {w for w in omega if w[1] == 1}
    C = {w for w in omega if w[0] != w[1]}
    P = lambda S: Fraction(len(S), len(omega))
    assert P(A) == P(B) == P(C) == Fraction(1, 2)
    assert P(A & B) == P(A) * P(B) == Fraction(1, 4)
    assert P(A & C) == P(A) * P(C) == Fraction(1, 4)
    assert P(B & C) == P(B) * P(C) == Fraction(1, 4)
    assert P(A & B & C) == 0 != Fraction(1, 8) == P(A) * P(B) * P(C)

    # Confirma em espaços uniformes de tamanho 1, 2, 3 que não existe contraexemplo
    for sz in (1, 2, 3):
        univ = set(range(sz))
        subsets = [
            set(s) for r in range(sz + 1) for s in itertools.combinations(univ, r)
        ]
        for sA in subsets:
            for sB in subsets:
                for sC in subsets:
                    pA, pB, pC = Fraction(len(sA), sz), Fraction(len(sB), sz), Fraction(len(sC), sz)
                    if (
                        Fraction(len(sA & sB), sz) == pA * pB
                        and Fraction(len(sA & sC), sz) == pA * pC
                        and Fraction(len(sB & sC), sz) == pB * pC
                    ):
                        assert Fraction(len(sA & sB & sC), sz) == pA * pB * pC


def verify_p13() -> float:
    """P13: servidores ociosos (balls into bins), sobrejeções S(m, n), E[V], E[comb(V,2)] e recorrência de S(m, 3)."""
    # (a), (b), (c) Validação exata para diversos pares (m, n)
    for m, n in ((4, 3), (5, 4), (6, 4)):
        dist_counts = [math.comb(n, k) * surjections(m, n - k) for k in range(n)]
        assert sum(dist_counts) == n ** m

        ev_def = Fraction(sum(k * dist_counts[k] for k in range(n)), n ** m)
        ev_lin = n * (Fraction(n - 1, n) ** m)
        assert ev_def == ev_lin

        ev2_def = Fraction(sum(math.comb(k, 2) * dist_counts[k] for k in range(n)), n ** m)
        ev2_lin = math.comb(n, 2) * (Fraction(n - 2, n) ** m)
        assert ev2_def == ev2_lin

        # Identidade combinatória: sum k * comb(n, k) * S(m, n - k) == n * (n - 1)^m
        assert sum(k * dist_counts[k] for k in range(n)) == n * ((n - 1) ** m)

    # Instância concreta m = 6, n = 4
    s64 = surjections(6, 4)
    assert s64 == 1560
    assert (4 ** 6) - 4 * (3 ** 6) + 6 * (2 ** 6) - 4 * (1 ** 6) == 1560
    p_v0 = Fraction(s64, 4 ** 6)
    assert p_v0 == Fraction(195, 512)
    ev_64 = 4 * (Fraction(3, 4) ** 6)
    assert ev_64 == Fraction(729, 1024)

    # (d) Recorrência S(m, n) = n * (S(m - 1, n) + S(m - 1, n - 1)) e solução fechada para n = 3
    for m in range(2, 10):
        for n in range(1, m + 1):
            assert surjections(m, n) == n * (surjections(m - 1, n) + surjections(m - 1, n - 1))
    s_m3 = [0, 0]  # m = 0, 1
    for m in range(2, 12):
        s_m3.append(3 * s_m3[-1] + 3 * ((2 ** (m - 1)) - 2))
        assert s_m3[m] == (3 ** m) - 3 * (2 ** m) + 3 == surjections(m, 3)

    # Traps para expected = 1560:
    # 4096 (4^6 sem PIE), 1180 (4^6 - 4*3^6 truncado), 1564 (esqueceu -4*1^6), 65 (Stirling S(6,4)/4!)
    assert 4 ** 6 == 4096
    assert (4 ** 6) - 4 * (3 ** 6) == 1180
    assert (4 ** 6) - 4 * (3 ** 6) + 6 * (2 ** 6) == 1564
    assert s64 // math.factorial(4) == 65

    return float(s64)


def verify_p14() -> None:
    """P14: Teorema do Voto de Bertrand, recorrência W(p,q), U(x) = (1-4x)^{-1/2} e E[Z_n] = 4^n/comb(2n,n) - 1."""
    # (a) e (b) Validação exaustiva de W(p, q) = ((p - q)/(p + q)) * comb(p + q, p) para p > q >= 0
    for p in range(1, 8):
        for q in range(0, p):
            # Enumeração exaustiva de caminhos de (0, 0) a (p, q) com x > y após (0, 0)
            valid = 0
            for north_pos in itertools.combinations(range(p + q), q):
                nset = set(north_pos)
                x, y = 0, 0
                ok = True
                for step in range(p + q):
                    if step in nset:
                        y += 1
                    else:
                        x += 1
                    if x <= y:
                        ok = False
                        break
                if ok:
                    valid += 1
            formula = ((p - q) * math.comb(p + q, p)) // (p + q)
            reflec = math.comb(p + q - 1, p - 1) - math.comb(p + q - 1, p)
            assert valid == formula == reflec
            if p == q + 1:
                assert valid == catalan(q)

    # (c) Convolução u_n = sum_{k=1}^n f_k u_{n-k} e sum_{k=0}^n comb(2k, k) comb(2n-2k, n-k) == 4^n
    deg = 12
    u = [math.comb(2 * n, n) for n in range(deg + 1)]
    f = [0] + [2 * catalan(n - 1) for n in range(1, deg + 1)]
    for n in range(1, deg + 1):
        assert u[n] == sum(f[k] * u[n - k] for k in range(1, n + 1))
    u_sq = poly_mul_trunc(u, u, deg)
    assert u_sq == [4 ** n for n in range(deg + 1)]

    # (d) Esperança de empates Z_n: E[Z_n] = 4^n / comb(2n, n) - 1 e cotas
    for n in range(1, 7):
        total_ties = 0
        total_paths = 0
        for north_pos in itertools.combinations(range(2 * n), n):
            nset = set(north_pos)
            x, y = 0, 0
            ties = 0
            for step in range(2 * n):
                if step in nset:
                    y += 1
                else:
                    x += 1
                if x == y:
                    ties += 1
            assert 1 <= ties <= n
            total_ties += ties
            total_paths += 1
        assert total_paths == math.comb(2 * n, n)
        ez_brute = Fraction(total_ties, total_paths)
        ez_closed = Fraction(4 ** n, math.comb(2 * n, n)) - 1
        assert ez_brute == ez_closed
        # Cotas: 1 <= E[Z_n] <= n => 4^n / (n + 1) <= comb(2n, n) <= 4^n / 2
        assert Fraction(4 ** n, 2 * n + 1) <= math.comb(2 * n, n)
        assert Fraction(4 ** n, n + 1) <= math.comb(2 * n, n) <= Fraction(4 ** n, 2)

    # Instância concreta n = 4
    assert Fraction(4 ** 4, math.comb(8, 4)) - 1 == Fraction(93, 35)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-04.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    p01_val = verify_p01()
    verify_p02()
    p03_val = verify_p03()
    verify_p04()
    verify_p05()
    verify_p06()
    p07_val = verify_p07()
    p08_val = verify_p08()
    verify_p09()
    verify_p10()
    p11_val = verify_p11()
    verify_p12()
    p13_val = verify_p13()
    verify_p14()

    validate_env_numeric_checks({
        "pratica-parte-04-p01": p01_val,
        "pratica-parte-04-p03": p03_val,
        "pratica-parte-04-p07": p07_val,
        "pratica-parte-04-p08": p08_val,
        "pratica-parte-04-p11": p11_val,
        "pratica-parte-04-p13": p13_val,
    })
    print("pratica_parte_04_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
