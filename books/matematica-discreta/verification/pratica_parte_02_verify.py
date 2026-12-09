from __future__ import annotations

import itertools
import json
import math
import os


def cantor_pair(m: int, n: int) -> int:
    """Função de pareamento de Cantor pi(m, n) = (m+n)(m+n+1)/2 + n."""
    s = m + n
    return s * (s + 1) // 2 + n


def cantor_unpair(k: int) -> tuple[int, int]:
    """Inversa exata de pi(m, n) via raiz inteira."""
    s = (math.isqrt(8 * k + 1) - 1) // 2
    t_s = s * (s + 1) // 2
    n = k - t_s
    return (s - n, n)


def warshall(mat: list[list[int]]) -> list[list[int]]:
    """Fecho transitivo via algoritmo de Warshall."""
    n = len(mat)
    w = [row[:] for row in mat]
    for k in range(n):
        for i in range(n):
            if w[i][k]:
                for j in range(n):
                    w[i][j] = w[i][j] | w[k][j]
    return w


def verify_p01() -> float:
    """P01: coleção filtrada C em P({r, w, x}), inclusão estrita R e traps."""
    perms = ("r", "w", "x")
    powerset = [
        frozenset(comb)
        for k in range(len(perms) + 1)
        for comb in itertools.combinations(perms, k)
    ]
    assert len(powerset) == 8

    C = [S for S in powerset if ("r" in S) or (len(S) == 0)]
    comp_C = [S for S in powerset if S not in C]
    assert len(C) == 5
    assert len(comp_C) == 3
    assert len(C) * len(comp_C) == 15

    # Relação R = {(X, Y) in C x C | X cneq Y}
    R = {(X, Y) for X in C for Y in C if X < Y}
    assert len(R) == 9

    # Auditoria das 6 propriedades em C
    reflexive = all((X, X) in R for X in C)
    irreflexive = all((X, X) not in R for X in C)
    symmetric = all((Y, X) in R for (X, Y) in R)
    antisymmetric = all(X == Y for (X, Y) in R if (Y, X) in R)
    asymmetric = all((Y, X) not in R for (X, Y) in R)
    transitive = all(
        (X, Z) in R
        for (X, Y) in R
        for (Y2, Z) in R
        if Y == Y2
    )
    assert (reflexive, irreflexive, symmetric, antisymmetric, asymmetric, transitive) == (
        False, True, False, True, True, True
    )

    # Coberturas de R (sem atalhos transitivos)
    covers = {
        (X, Y)
        for (X, Y) in R
        if not any((X, Z) in R and (Z, Y) in R for Z in C)
    }
    assert len(covers) == 5

    # Inclusão não estrita (com laços)
    R_leq = {(X, Y) for X in C for Y in C if X <= Y}
    assert len(R_leq) == 14

    # Traps para expected = 9:
    # 14 (usou <=), 5 (contou apenas coberturas), 15 (|C x (P(P)\C)|), 25 (|C x C|)
    assert len(R_leq) == 14
    assert len(covers) == 5
    assert len(C) * len(comp_C) == 15
    assert len(C) * len(C) == 25

    return float(len(R))


def verify_p02() -> None:
    """P02: cadeia de variação em funções (f1, f2, f3 e mu em P({a, b, c}))."""
    # (a) f1(n) = 2n - 1 em Z -> Z: injetora, não sobrejetora (0 fora da imagem)
    vals_f1 = [2 * n - 1 for n in range(-50, 51)]
    assert len(set(vals_f1)) == len(vals_f1)
    assert 0 not in vals_f1

    # (b) f2: Z -> impares e inversa (m + 1) // 2
    for n in range(-50, 51):
        m = 2 * n - 1
        assert m % 2 != 0
        assert (m + 1) // 2 == n
    for k in range(-50, 51):
        m = 2 * k + 1
        n = (m + 1) // 2
        assert 2 * n - 1 == m

    # (c) f3: N -> N, f3(n) = |2n - 3|
    def f3(n: int) -> int:
        return abs(2 * n - 3)

    assert f3(0) == 3 and f3(1) == 1 and f3(2) == 1 and f3(3) == 3 and f3(4) == 5
    assert f3(1) == f3(2)  # falha injetividade
    im_prefix = {f3(n) for n in range(100)}
    assert all(v % 2 == 1 for v in im_prefix)
    assert 0 not in im_prefix
    preimage_134 = {n for n in range(100) if f3(n) in {1, 3, 4}}
    assert preimage_134 == {0, 1, 2, 3}

    # (d) mu: P({a, b, c}) -> {0, 1, 2, 3}, mu(S) = |S|
    A = ("a", "b", "c")
    powerset = [
        frozenset(comb)
        for k in range(len(A) + 1)
        for comb in itertools.combinations(A, k)
    ]
    fibers = {k: [S for S in powerset if len(S) == k] for k in range(4)}
    assert {k: len(v) for k, v in fibers.items()} == {0: 1, 1: 3, 2: 3, 3: 1}
    assert sum(len(v) for v in fibers.values()) == 8


def verify_p03() -> float:
    """P03: núcleos de equivalência de f(x) = x^2 mod 5 e g(y) = |y - 2|, diferença |R_{g o f} \\ R_f|."""
    A = list(range(8))
    B = list(range(5))
    C = [0, 1, 2]

    def f(x: int) -> int:
        return (x * x) % 5

    def g(y: int) -> int:
        return abs(y - 2)

    assert all(f(x) in B for x in A)
    assert all(g(y) in C for y in B)

    im_f = {f(x) for x in A}
    assert im_f == {0, 1, 4}

    R_f = {(x1, x2) for x1 in A for x2 in A if f(x1) == f(x2)}
    R_gf = {(x1, x2) for x1 in A for x2 in A if g(f(x1)) == g(f(x2))}
    assert R_f.issubset(R_gf)

    # Partições
    part_f = {frozenset(x for x in A if f(x) == b) for b in im_f}
    part_gf = {frozenset(x for x in A if g(f(x)) == c) for c in {g(f(x)) for x in A}}
    assert part_f == {frozenset({0, 5}), frozenset({1, 4, 6}), frozenset({2, 3, 7})}
    assert part_gf == {frozenset({0, 2, 3, 5, 7}), frozenset({1, 4, 6})}

    diff = R_gf - R_f
    assert len(R_f) == 22
    assert len(R_gf) == 34
    assert len(diff) == 12

    # Traps para expected = 12:
    # 6 (pares não ordenados), 34 (|R_{g o f}|), 22 (|R_f|), 1 (diferença de número de classes)
    unordered_diff = {frozenset((x, y)) for (x, y) in diff}
    assert len(unordered_diff) == 6
    assert len(part_f) - len(part_gf) == 1

    return float(len(diff))


def verify_p04() -> None:
    """P04: bijeções infinitas N -> Z \\ {-1, 0, 1}, R -> R \\ {0, 1} e Z x {0, 1} -> Z."""
    # (a) f: N -> Z \ {-1, 0, 1}
    def f(n: int) -> int:
        return (n // 2 + 2) if n % 2 == 0 else -((n + 1) // 2 + 1)

    def f_inv(z: int) -> int:
        assert z not in (-1, 0, 1)
        return 2 * (z - 2) if z >= 2 else -2 * z - 3

    for n in range(200):
        z = f(n)
        assert z not in (-1, 0, 1)
        assert f_inv(z) == n
    for z in range(-100, 101):
        if z not in (-1, 0, 1):
            n = f_inv(z)
            assert n >= 0 and f(n) == z

    # (b) g: R -> R \ {0, 1} via deslocamento em N: g(n) = n + 2 (n in N), g(x) = x fora de N
    from fractions import Fraction

    def is_nat(x: Fraction) -> bool:
        return x.denominator == 1 and x.numerator >= 0

    def g(x: Fraction) -> Fraction:
        return x + 2 if is_nat(x) else x

    def g_inv(y: Fraction) -> Fraction:
        assert y not in (Fraction(0), Fraction(1))
        return y - 2 if is_nat(y) else y

    sample = [
        Fraction(-3),
        Fraction(-1),
        Fraction(-1, 2),
        Fraction(0),
        Fraction(1, 2),
        Fraction(1),
        Fraction(3, 2),
        Fraction(2),
        Fraction(5),
        Fraction(7, 3),
    ]
    imgs = [g(x) for x in sample]
    assert len(imgs) == len(set(imgs))
    assert all(y not in (Fraction(0), Fraction(1)) for y in imgs)
    for x in sample:
        assert g_inv(g(x)) == x
    for y in [Fraction(-2), Fraction(-1, 3), Fraction(1, 2), Fraction(2), Fraction(3), Fraction(10)]:
        assert g(g_inv(y)) == y
    assert g(Fraction(0)) == Fraction(2)
    assert g(Fraction(1)) == Fraction(3)
    assert g(Fraction(-1)) == Fraction(-1)

    # (c) h: Z x {0, 1} -> Z, h(z, b) = 2z + b
    def h(z: int, b: int) -> int:
        return 2 * z + b

    def h_inv(m: int) -> tuple[int, int]:
        return (m // 2, 0) if m % 2 == 0 else ((m - 1) // 2, 1)

    for z in range(-50, 51):
        for b in (0, 1):
            assert h_inv(h(z, b)) == (z, b)
    for m in range(-100, 101):
        z, b = h_inv(m)
        assert b in (0, 1) and h(z, b) == m


def verify_p05() -> None:
    """P05: quatro vereditos sobre álgebra de conjuntos e relações."""
    # (a) A \ (B cap C) = (A \ B) cup (A \ C): Verdadeira em todo U = {0, 1, 2}
    U = [0, 1, 2]
    all_subs = [
        frozenset(comb)
        for k in range(len(U) + 1)
        for comb in itertools.combinations(U, k)
    ]
    for A in all_subs:
        for B in all_subs:
            for C in all_subs:
                assert (A - (B & C)) == ((A - B) | (A - C))

    # (b) (A x B) cup (C x D) = (A cup C) x (B cup D): Falsa
    # Contraexemplo mínimo (universo unitário): A = {1}, B = empty, C = empty, D = {1}
    A_min, B_min, C_min, D_min = {1}, set(), set(), {1}
    lhs_min = set(itertools.product(A_min, B_min)) | set(itertools.product(C_min, D_min))
    rhs_min = set(itertools.product(A_min | C_min, B_min | D_min))
    assert lhs_min == set() and rhs_min == {(1, 1)} and lhs_min != rhs_min

    # Contraexemplo mínimo entre conjuntos não vazios: A=B={1}, C=D={2}
    A_ce, B_ce, C_ce, D_ce = {1}, {1}, {2}, {2}
    lhs_b = set(itertools.product(A_ce, B_ce)) | set(itertools.product(C_ce, D_ce))
    rhs_b = set(itertools.product(A_ce | C_ce, B_ce | D_ce))
    assert (1, 2) in rhs_b and (1, 2) not in lhs_b and lhs_b != rhs_b

    # (c) (S o R)^(-1) = S^(-1) o R^(-1): Falsa; contraexemplo mínimo em |E| = 2
    R_ce = {(1, 1)}
    S_ce = {(1, 2)}

    def comp(S: set[tuple[int, int]], R: set[tuple[int, int]]) -> set[tuple[int, int]]:
        return {(a, c) for (a, b) in R for (b2, c) in S if b == b2}

    def inv(R: set[tuple[int, int]]) -> set[tuple[int, int]]:
        return {(b, a) for (a, b) in R}

    assert comp(S_ce, R_ce) == {(1, 2)}
    assert inv(comp(S_ce, R_ce)) == {(2, 1)}
    assert comp(inv(S_ce), inv(R_ce)) == set()
    assert inv(comp(S_ce, R_ce)) == comp(inv(R_ce), inv(S_ce))

    # (d) R, S antissimétricas => R cap S antissimétrica: Verdadeira (checado em {1, 2})
    pairs2 = [(i, j) for i in (1, 2) for j in (1, 2)]
    all_rels2 = [
        set(comb)
        for k in range(len(pairs2) + 1)
        for comb in itertools.combinations(pairs2, k)
    ]

    def is_antisym(rel: set[tuple[int, int]]) -> bool:
        return all(a == b for (a, b) in rel if (b, a) in rel)

    antisym_rels2 = [rel for rel in all_rels2 if is_antisym(rel)]
    for R in antisym_rels2:
        for S in antisym_rels2:
            assert is_antisym(R & S)


def verify_p06() -> None:
    """P06: caça às falhas em pré-imagem f^(-1)(f(X)) = X e fecho transitivo R^+."""
    # Argumento I: contraexemplo mínimo A={1, 2}, B={y}, f constante, X={1}
    A1 = {1, 2}
    f1 = {1: "y", 2: "y"}
    X = {1}
    fX = {f1[a] for a in X}
    pre_fX = {a for a in A1 if f1[a] in fX}
    assert pre_fX == {1, 2} != X

    # Argumento II: contraexemplo mínimo A={1, 2, 3}, R = Delta cup ciclo de comprimento 3
    A2 = [1, 2, 3]
    R2 = {(1, 1), (2, 2), (3, 3), (1, 2), (2, 3), (3, 1)}
    assert all((a, a) in R2 for a in A2)  # reflexiva
    assert all(a == b for (a, b) in R2 if (b, a) in R2)  # antissimétrica!

    mat = [[1 if (i + 1, j + 1) in R2 else 0 for j in range(3)] for i in range(3)]
    w = warshall(mat)
    R2_plus = {(i + 1, j + 1) for i in range(3) for j in range(3) if w[i][j] == 1}
    assert R2_plus == {(a, b) for a in A2 for b in A2}
    assert (1, 2) in R2_plus and (2, 1) in R2_plus  # perde antissimetria

    # Confirma que em |A| = 2 toda reflexiva + antissimétrica já é transitiva (logo |A|=3 é mínimo)
    pairs2 = [(1, 1), (1, 2), (2, 1), (2, 2)]
    for mask in range(16):
        rel = {pairs2[i] for i in range(4) if (mask >> i) & 1}
        refl = (1, 1) in rel and (2, 2) in rel
        anti = all(a == b for (a, b) in rel if (b, a) in rel)
        if refl and anti:
            m2 = [[1 if (i + 1, j + 1) in rel else 0 for j in range(2)] for i in range(2)]
            w2 = warshall(m2)
            assert not (w2[0][1] and w2[1][0])


def verify_p07() -> float:
    """P07: cadeia de variação sobre divisores de 30, Hasse e 16 ordenações topológicas de V."""
    U = [1, 2, 3, 5, 6, 10, 15, 30]
    primes = (2, 3, 5)

    # (a) Isomorfismo entre (U, |) e (P({2, 3, 5}), subseteq)
    def prime_factors(d: int) -> frozenset[int]:
        return frozenset(p for p in primes if d % p == 0)

    for a in U:
        for b in U:
            assert (b % a == 0) == (prime_factors(a) <= prime_factors(b))
    covers_U = [
        (a, b)
        for a in U
        for b in U
        if a < b and b % a == 0 and not any(a < c < b and c % a == 0 and b % c == 0 for c in U)
    ]
    assert len(covers_U) == 12

    # (b) Sub-poset W = U \ {1, 30}
    W = [2, 3, 5, 6, 10, 15]
    minimals_W = [x for x in W if not any(y != x and x % y == 0 for y in W)]
    maximals_W = [x for x in W if not any(y != x and y % x == 0 for y in W)]
    assert minimals_W == [2, 3, 5]
    assert maximals_W == [6, 10, 15]

    # (c) Sub-poset V = {2, 3, 6, 10, 15}
    V = [2, 3, 6, 10, 15]
    rel_V = [(a, b) for a in V for b in V if b % a == 0]
    strict_V = [(a, b) for a, b in rel_V if a != b]
    covers_V = [
        (a, b)
        for a, b in strict_V
        if not any(c != a and c != b and c % a == 0 and b % c == 0 for c in V)
    ]
    assert len(rel_V) == 9
    assert sorted(strict_V) == [(2, 6), (2, 10), (3, 6), (3, 15)]
    assert sorted(covers_V) == sorted(strict_V)

    # (d) Contagem exaustiva das ordenações topológicas de (V, |)
    topo_orders = [
        perm
        for perm in itertools.permutations(V)
        if all(perm.index(a) < perm.index(b) for a, b in strict_V)
    ]
    assert len(topo_orders) == 16

    # Traps para expected = 16:
    # 8 (só começar com 2), 12 (restringir 2 e 3 às duas primeiras posições),
    # 25 (ignorar uma das coberturas 2|10 ou 3|15), 9 (informar |rel_V| do item (c))
    start_with_2 = [p for p in topo_orders if p[0] == 2]
    both_first = [p for p in topo_orders if set(p[:2]) == {2, 3}]
    only_three_covers = [
        p for p in itertools.permutations(V)
        if p.index(2) < p.index(6) and p.index(3) < p.index(6) and p.index(3) < p.index(15)
    ]
    assert len(start_with_2) == 8
    assert len(both_first) == 12
    assert len(only_three_covers) == 25
    assert len(rel_V) == 9

    return float(len(topo_orders))


def verify_p08() -> float:
    """P08: tripla de Cantor tau(a, b, c) = pi(pi(a, b), c), inversão de k = 58 e traps."""
    def tau(a: int, b: int, c: int) -> int:
        return cantor_pair(cantor_pair(a, b), c)

    def tau_inv(k: int) -> tuple[int, int, int]:
        u, c = cantor_unpair(k)
        a, b = cantor_unpair(u)
        return (a, b, c)

    # Verifica bijeção em [0, 300]
    for k in range(300):
        a, b, c = tau_inv(k)
        assert tau(a, b, c) == k

    # (b) tau(1, 2, 1)
    assert cantor_pair(1, 2) == 8
    assert tau(1, 2, 1) == 46

    # (c) Decodificação de k = 58
    u, c = cantor_unpair(58)
    assert (u, c) == (7, 3)
    a, b = cantor_unpair(u)
    assert (a, b, c) == (2, 1, 3)
    assert tau(2, 1, 3) == 58
    sum_abc = a + b + c
    assert sum_abc == 6

    # Traps para expected = 6:
    # 9 (associar pi(a, pi(b, c)) ou trocar u com c: (7, 2, 0) ou (2, 0, 7) -> soma 9)
    a_alt, v_alt = cantor_unpair(58)
    b_alt, c_alt = cantor_unpair(v_alt)
    assert (a_alt, b_alt, c_alt) == (7, 2, 0) and (a_alt + b_alt + c_alt) == 9
    # 10 (esquecer a segunda inversão e somar u + c = 7 + 3 = 10)
    assert u + c == 10
    # 46 (informar tau(1, 2, 1) do item (b))
    assert tau(1, 2, 1) == 46
    # 7 (informar apenas u = pi(a, b))
    assert u == 7

    return float(sum_abc)


def verify_p09() -> None:
    """P09: quatro vereditos sobre inversas à esquerda, posets infinitos, subconjunto próprio e sobrejeção."""
    # (a) Verifica em conjuntos finitos: se f: {1, 2} -> {a, b, c} é injetora não sobrejetora, tem >= 2 inversas à esquerda
    # Se f: {1, 2} -> {a, b} é bijetora, tem exatamente 1 inversa à esquerda
    f_bij = {1: "a", 2: "b"}
    left_invs_bij = [
        r
        for vals in itertools.product((1, 2), repeat=2)
        for r in [dict(zip(("a", "b"), vals))]
        if all(r[f_bij[x]] == x for x in (1, 2))
    ]
    assert len(left_invs_bij) == 1

    f_non_surj = {1: "a", 2: "b"}
    left_invs_non_surj = [
        r
        for vals in itertools.product((1, 2), repeat=3)
        for r in [dict(zip(("a", "b", "c"), vals))]
        if all(r[f_non_surj[x]] == x for x in (1, 2))
    ]
    assert len(left_invs_non_surj) == 2

    # (b) (Z, <=) não tem minimal: para todo n em [-50, 50], n - 1 < n
    for n in range(-50, 51):
        assert n - 1 < n

    # (c) Z^+ cneq N, mas n -> n + 1 é bijeção
    assert all(n + 1 >= 1 for n in range(100))

    # (d) Filtragem de primeira ocorrência em sequência sobrejetora h: N -> B
    # Exemplo: h(n) = n % 5 sobre B = {0, 1, 2, 3, 4}
    h = [n % 5 for n in range(30)]
    M = [n for n in range(len(h)) if all(h[j] != h[n] for j in range(n))]
    assert M == [0, 1, 2, 3, 4]
    assert [h[n] for n in M] == [0, 1, 2, 3, 4]


def verify_p10() -> None:
    """P10: autópsia de três tentativas (euclidiana válida, P(A cup B) falsa, diagonal +1 mod 10 defeituosa)."""
    # Tentativa I: reflexiva + euclidiana <=> equivalência (checagem exaustiva em |A| = 3)
    A = [0, 1, 2]
    pairs = [(i, j) for i in A for j in A]
    for mask in range(1 << len(pairs)):
        rel = {pairs[k] for k in range(len(pairs)) if (mask >> k) & 1}
        refl = all((a, a) in rel for a in A)
        eucl = all(
            (b, c) in rel
            for (a, b) in rel
            for (a2, c) in rel
            if a == a2
        )
        sym = all((b, a) in rel for (a, b) in rel)
        trans = all(
            (a, c) in rel
            for (a, b) in rel
            for (b2, c) in rel
            if b == b2
        )
        if refl and eucl:
            assert sym and trans
        if refl and sym and trans:
            assert eucl

    # Tentativa II: contraexemplo A = B = {1}
    A2, B2 = {1}, {1}
    p_union = [frozenset(), frozenset({1})]
    p_A = [frozenset(), frozenset({1})]
    p_B = [frozenset(), frozenset({1})]
    img_phi = {(X & A2, X & B2) for X in p_union}
    assert len(p_union) == 2 and len(p_A) * len(p_B) == 4
    assert (frozenset({1}), frozenset()) not in img_phi

    # Tentativa III: regra (a_{k,k} + 1) mod 10 gera 0,000... (fora de (0,1)) e 0,9000... = 0,8999...
    diag_nines = [9, 9, 9, 9, 9]
    assert [(d + 1) % 10 for d in diag_nines] == [0, 0, 0, 0, 0]
    diag_ambig = [8, 9, 9, 9, 9]
    assert [(d + 1) % 10 for d in diag_ambig] == [9, 0, 0, 0, 0]


def verify_p11() -> float:
    """P11: funções monótonas entre posets, isomorfismo de ordem e 6 monótonas P({1,2}) -> {0,1}."""
    # (b) Contraexemplo mínimo: A = B = {1, 2}, preceq_A = Delta, preceq_B = <=, h = id
    rel_A = {(1, 1), (2, 2)}
    rel_B = {(1, 1), (1, 2), (2, 2)}
    h = {1: 1, 2: 2}
    assert all((h[x], h[y]) in rel_B for (x, y) in rel_A)  # h monótona
    assert not all((x, y) in rel_A for (x, y) in rel_B)  # h^(-1) não monótona ((1, 2) quebra)

    # (d) Contagem de funções monótonas P({1, 2}) -> {0, 1}
    dom = [frozenset(), frozenset({1}), frozenset({2}), frozenset({1, 2})]
    all_funcs = list(itertools.product((0, 1), repeat=4))
    assert len(all_funcs) == 16

    def is_monotone(vals: tuple[int, ...]) -> bool:
        mp = dict(zip(dom, vals))
        return all(mp[X] <= mp[Y] for X in dom for Y in dom if X <= Y)

    mono_funcs = [v for v in all_funcs if is_monotone(v)]
    assert len(mono_funcs) == 6
    assert set(mono_funcs) == {
        (0, 0, 0, 0),
        (0, 0, 0, 1),
        (0, 1, 0, 1),
        (0, 0, 1, 1),
        (0, 1, 1, 1),
        (1, 1, 1, 1),
    }

    # Traps para expected = 6:
    # 16 (todas as funções), 4 (forçar f({1}) == f({2})), 12 (checar só f(empty) <= f({1, 2}))
    same_level = [v for v in mono_funcs if v[1] == v[2]]
    only_extremes = [v for v in all_funcs if v[0] <= v[3]]
    assert len(same_level) == 4
    assert len(only_extremes) == 12

    return float(len(mono_funcs))


def verify_p12() -> None:
    """P12: quatro vereditos sobre P_inf(N), R x R, N^N e N^{0, 1}."""
    # (a) Injeção phi(S) = {2n : n in S} cup {2n + 1 : n in N} testada em prefixo finito
    odds = {2 * n + 1 for n in range(10)}
    samples = [frozenset(), frozenset({0}), frozenset({1, 3}), frozenset({0, 1, 2, 3})]
    imgs = [frozenset({2 * n for n in S} | odds) for S in samples]
    assert len(set(imgs)) == len(samples)
    for S, img in zip(samples, imgs):
        recovered = frozenset(x // 2 for x in img if x % 2 == 0)
        assert recovered == S

    # (b) Bijeção Psi(A, B) = {2n : n in A} cup {2n + 1 : n in B} em prefixo {0, 1, 2}
    subs = [
        frozenset(comb)
        for k in range(4)
        for comb in itertools.combinations((0, 1, 2), k)
    ]
    seen: set[frozenset[int]] = set()
    for A in subs:
        for B in subs:
            C = frozenset({2 * n for n in A} | {2 * n + 1 for n in B})
            rec_A = frozenset(x // 2 for x in C if x % 2 == 0)
            rec_B = frozenset((x - 1) // 2 for x in C if x % 2 == 1)
            assert (rec_A, rec_B) == (A, B)
            seen.add(C)
    assert len(seen) == len(subs) * len(subs) == 64

    # (c) Diagonalização em N^N: g(n) = f_n(n) + 1 difere de cada linha na entrada n
    rows = [[0, 1, 2, 3], [5, 5, 5, 5], [1, 0, 1, 0], [9, 8, 7, 6]]
    g = [rows[k][k] + 1 for k in range(len(rows))]
    assert all(g[k] != rows[k][k] for k in range(len(rows)))

    # (d) Bijeção N^{0, 1} <-> N x N <-> N via pi(f(0), f(1))
    codes = {cantor_pair(a, b) for a in range(10) for b in range(10)}
    assert len(codes) == 100


def verify_p13() -> float:
    """P13: condensação de pré-ordem L^* em poset (A/E, <=) e contagem |R| = 21."""
    A = [1, 2, 3, 4, 5, 6]
    L = [(1, 2), (2, 1), (2, 3), (3, 4), (4, 3), (2, 5), (3, 6), (5, 6)]
    n = len(A)
    mat_L = [[1 if (i + 1, j + 1) in L else 0 for j in range(n)] for i in range(n)]
    w_plus = warshall(mat_L)
    w_star = [[1 if (i == j or w_plus[i][j]) else 0 for j in range(n)] for i in range(n)]

    R_plus = {(i + 1, j + 1) for i in range(n) for j in range(n) if w_plus[i][j] == 1}
    R_star = {(i + 1, j + 1) for i in range(n) for j in range(n) if w_star[i][j] == 1}
    assert len(R_plus) == 19
    assert len(R_star) == 21

    # Equivalência E: (a, b) in R* e (b, a) in R*
    E = {(a, b) for (a, b) in R_star if (b, a) in R_star}
    classes = {frozenset(b for b in A if (a, b) in E) for a in A}
    expected_classes = {
        frozenset({1, 2}),
        frozenset({3, 4}),
        frozenset({5}),
        frozenset({6}),
    }
    assert classes == expected_classes

    # Ordem parcial induzida no quociente A/E
    class_list = sorted(classes, key=lambda s: min(s))
    q_order = {
        (C1, C2)
        for C1 in class_list
        for C2 in class_list
        if (min(C1), min(C2)) in R_star
    }
    # Verifica independência de representantes
    for C1 in class_list:
        for C2 in class_list:
            vals = {(a, b) in R_star for a in C1 for b in C2}
            assert len(vals) == 1
    # Verifica antissimetria no quociente
    assert all(C1 == C2 for (C1, C2) in q_order if (C2, C1) in q_order)
    assert len(q_order) == 9

    # Coberturas no quociente: C1 < C2 < C4 e C1 < C3 < C4 (4 arestas)
    q_strict = {(C1, C2) for (C1, C2) in q_order if C1 != C2}
    q_covers = {
        (C1, C2)
        for (C1, C2) in q_strict
        if not any((C1, C3) in q_strict and (C3, C2) in q_strict for C3 in class_list)
    }
    assert len(q_covers) == 4

    # Traps para expected = 21:
    # 19 (|L^+|), 15 (pares com a != b), 25 (|L^+| + 6 sem descontar laços), 9 (pares no quociente A/E)
    assert len(R_plus) == 19
    assert len({(a, b) for (a, b) in R_star if a != b}) == 15
    assert len(R_plus) + len(A) == 25
    assert len(q_order) == 9

    return float(len(R_star))


def verify_p14() -> None:
    """P14: Teorema do Ponto Fixo de Lawvere, corolários de Cantor e instância finita."""
    # (b) t(b) = 1 - b em {0, 1} não tem ponto fixo
    assert all((1 - b) != b for b in (0, 1))

    # (c) Para |A| >= 2, t(u) = v e t(x) = u (x != u) não tem ponto fixo
    for size in (2, 3, 5):
        A = list(range(size))
        u, v = A[0], A[1]
        t = {x: (v if x == u else u) for x in A}
        assert all(t[x] != x for x in A)

    # Casos extremos |A| = 0 e |A| = 1
    funcs_empty = list(itertools.product((), repeat=0))  # {()} -> 1 função vazia
    assert len(funcs_empty) == 1 and 0 < len(funcs_empty)
    A1 = (0,)
    funcs_singleton = [dict(zip(A1, vals)) for vals in itertools.product(A1, repeat=1)]
    assert len(funcs_singleton) == len(A1) == 1
    assert all(any(fn[x] == x for x in A1) for fn in funcs_singleton)

    # (d) A = {1, 2}, Y = {0, 1}: |A| = 2 < 4 = |Y^A|, mas id_Y tem ponto fixo
    assert 2 < 2**2
    assert all(y == y for y in (0, 1))

    # Instância concreta em A = {1, 2, 3}
    f = {
        1: (1, 0, 1),
        2: (0, 0, 1),
        3: (1, 1, 0),
    }
    g = tuple(1 - f[a][a - 1] for a in (1, 2, 3))
    assert g == (0, 1, 1)
    assert g not in f.values()
    D = {a for a in (1, 2, 3) if g[a - 1] == 1}
    assert D == {2, 3}


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-02.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    p01_count = verify_p01()
    verify_p02()
    p03_count = verify_p03()
    verify_p04()
    verify_p05()
    verify_p06()
    p07_count = verify_p07()
    p08_sum = verify_p08()
    verify_p09()
    verify_p10()
    p11_count = verify_p11()
    verify_p12()
    p13_count = verify_p13()
    verify_p14()

    validate_env_numeric_checks({
        "pratica-parte-02-p01": p01_count,
        "pratica-parte-02-p03": p03_count,
        "pratica-parte-02-p07": p07_count,
        "pratica-parte-02-p08": p08_sum,
        "pratica-parte-02-p11": p11_count,
        "pratica-parte-02-p13": p13_count,
    })
    print("pratica_parte_02_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
