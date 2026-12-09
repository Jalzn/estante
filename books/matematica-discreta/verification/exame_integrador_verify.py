from __future__ import annotations

import itertools
import json
import math
import os
from collections import deque
from fractions import Fraction


def kuhn_matching_and_konig_cover(
    n_left: int,
    n_right: int,
    adj: dict[int, list[int]],
) -> tuple[dict[int, int], set[int], set[int]]:
    """Emparelhamento máximo bipartido (Kuhn) e cobertura mínima de König."""
    match_r: dict[int, int] = {}
    match_l: dict[int, int] = {}

    def dfs(u: int, visited: set[int]) -> bool:
        for v in adj.get(u, []):
            if v in visited:
                continue
            visited.add(v)
            if v not in match_r or dfs(match_r[v], visited):
                match_r[v] = u
                match_l[u] = v
                return True
        return False

    for u in range(n_left):
        dfs(u, set())

    vis_l: set[int] = set()
    vis_r: set[int] = set()
    stack = [u for u in range(n_left) if u not in match_l]
    while stack:
        u = stack.pop()
        if u in vis_l:
            continue
        vis_l.add(u)
        for v in adj.get(u, []):
            if v not in vis_r:
                vis_r.add(v)
                if v in match_r and match_r[v] not in vis_l:
                    stack.append(match_r[v])

    cov_l = {u for u in range(n_left) if u not in vis_l}
    cov_r = vis_r
    assert len(cov_l) + len(cov_r) == len(match_l)
    # Verifica que cov_l U cov_r realmente cobre todas as arestas
    for u, nbrs in adj.items():
        for v in nbrs:
            assert (u in cov_l) or (v in cov_r)
    return match_l, cov_l, cov_r


def verify_p01() -> float:
    """P01: Grafos circulantes G(n; S) em Z_n e G(30; {5, 10})."""
    # (a) Verifica G(n; {s}) para vários (n, s): número de componentes == mdc(n, s)
    for n in range(4, 19):
        for s in range(1, n // 2 + 1):
            if 2 * s == n:
                continue
            adj_s: dict[int, set[int]] = {v: set() for v in range(n)}
            for v in range(n):
                adj_s[v].add((v + s) % n)
                adj_s[v].add((v - s) % n)
            seen: set[int] = set()
            comp_count = 0
            for v in range(n):
                if v not in seen:
                    comp_count += 1
                    q = deque([v])
                    seen.add(v)
                    comp: list[int] = []
                    while q:
                        u = q.popleft()
                        comp.append(u)
                        for w in adj_s[u]:
                            if w not in seen:
                                seen.add(w)
                                q.append(w)
                    d = math.gcd(n, s)
                    assert len(comp) == n // d
                    assert all((u - comp[0]) % d == 0 for u in comp)
            assert comp_count == math.gcd(n, s)

    # (b)-(d) G(30; {5, 10})
    n = 30
    steps = [5, 10]
    adj: dict[int, set[int]] = {v: set() for v in range(n)}
    for v in range(n):
        for s in steps:
            adj[v].add((v + s) % n)
            adj[v].add((v - s) % n)

    assert all(len(adj[v]) == 4 for v in range(n))
    edges = sum(len(adj[v]) for v in range(n)) // 2
    assert edges == 60

    seen_30: set[int] = set()
    comps: list[list[int]] = []
    for v in range(n):
        if v not in seen_30:
            q = deque([v])
            seen_30.add(v)
            comp = []
            while q:
                u = q.popleft()
                comp.append(u)
                for w in adj[u]:
                    if w not in seen_30:
                        seen_30.add(w)
                        q.append(w)
            comps.append(sorted(comp))
    assert len(comps) == 5
    assert all(len(c) == 6 for c in comps)

    # Coloração ótima chi = 3: c(5q + r) = q mod 3
    color = {v: (v // 5) % 3 for v in range(n)}
    for u in range(n):
        for w in adj[u]:
            assert color[u] != color[w]
    # Triângulo {0, 5, 10} impede 2-coloração
    assert 5 in adj[0] and 10 in adj[0] and 10 in adj[5]

    # Contagem exaustiva de triângulos e via tr(A^3)/6
    triangles = [
        (u, v, w)
        for u, v, w in itertools.combinations(range(n), 3)
        if v in adj[u] and w in adj[u] and w in adj[v]
    ]
    assert len(triangles) == 40

    # tr(A^3)
    tr_a3 = 0
    for u in range(n):
        for v in adj[u]:
            for w in adj[v]:
                if u in adj[w]:
                    tr_a3 += 1
    assert tr_a3 == 240
    assert tr_a3 // 6 == 40

    # Tipos de triângulos e traps: 30, 10, 8, 240
    type1 = sum(1 for u, v, w in triangles if not ((v - u) == 10 and (w - v) == 10))
    type2 = sum(1 for u, v, w in triangles if (v - u) == 10 and (w - v) == 10)
    assert type1 == 30 and type2 == 10
    assert 40 // 5 == 8

    return 40.0


def verify_p02() -> float:
    """P02: Máquina de fichas em S_9, invariante mod 3, alcançabilidade e contagem."""
    s9 = [(a, b, 9 - a - b) for a in range(10) for b in range(10 - a)]
    assert len(s9) == math.comb(9 + 3 - 1, 2) == 55

    def reachable(start: tuple[int, int, int]) -> set[tuple[int, int, int]]:
        vis = {start}
        q = deque([start])
        while q:
            a, b, c = q.popleft()
            nxt = []
            if a >= 1 and b >= 1:
                nxt.append((a - 1, b - 1, c + 2))
            if a >= 1 and c >= 1:
                nxt.append((a - 1, b + 2, c - 1))
            if b >= 1 and c >= 1:
                nxt.append((a + 2, b - 1, c - 1))
            for st in nxt:
                assert (st[0] - st[1]) % 3 == (a - b) % 3
                assert sum(st) == sum((a, b, c))
                if st not in vis:
                    vis.add(st)
                    q.append(st)
        return vis

    c0 = [st for st in s9 if (st[0] - st[1]) % 3 == 0]
    c1 = [st for st in s9 if (st[0] - st[1]) % 3 == 1]
    c2 = [st for st in s9 if (st[0] - st[1]) % 3 == 2]
    assert len(c0) == 19 and len(c1) == 18 and len(c2) == 18
    assert len(c0) + len(c1) + len(c2) == 55

    r_531 = reachable((5, 3, 1))
    assert r_531 == set(c2)
    for mono in [(9, 0, 0), (0, 9, 0), (0, 0, 9)]:
        assert mono not in r_531
        assert mono in set(c0)

    # Sequência explícita de (4, 4, 1) até (0, 0, 9)
    path = [(4, 4, 1), (3, 3, 3), (2, 2, 5), (1, 1, 7), (0, 0, 9)]
    for (a1, b1, c1_), (a2, b2, c2_) in zip(path, path[1:]):
        assert (a2, b2, c2_) == (a1 - 1, b1 - 1, c1_ + 2)
        assert a1 >= 1 and b1 >= 1
    assert (0, 0, 9) in reachable((4, 4, 1))

    # Traps: 19 (|C0|), 55 (|S9|), 9 (coordenadas estritamente positivas em C2)
    pos_c2 = [st for st in c2 if st[0] >= 1 and st[1] >= 1 and st[2] >= 1]
    assert len(pos_c2) == 9
    # Sanity check N = 3
    s3 = [(a, b, 3 - a - b) for a in range(4) for b in range(4 - a)]
    assert len(s3) == 10
    assert [sum(1 for st in s3 if (st[0] - st[1]) % 3 == r) for r in range(3)] == [4, 3, 3]

    return 18.0


def verify_p03() -> None:
    """P03: Quatro vereditos transversais (F, V, F, V)."""
    # (a) Contraexemplo f(n) = n // 2 em N
    for y in range(200):
        x = 4 * y
        assert (x // 2) // 2 == y
    assert (0 // 2) == (1 // 2) == 0

    # (b) Todos os grafos simples em n = 2..5: dois vértices mesmo grau e soma de cubos par
    for n in range(2, 6):
        pairs = list(itertools.combinations(range(n), 2))
        for mask in range(1 << len(pairs)):
            deg = [0] * n
            for idx, (u, v) in enumerate(pairs):
                if (mask >> idx) & 1:
                    deg[u] += 1
                    deg[v] += 1
            assert len(set(deg)) < n
            assert sum(d ** 3 for d in deg) % 2 == 0

    # (c) Contraexemplo C_3: conexo, todos os graus pares (2), não bipartido
    # (d) Escala de capacidades k > 0 em rede exemplo s->u(3), s->v(2), u->v(1), u->t(2), v->t(4)
    # Corte mínimo {s, u} tem cap 2 + 2 = 4? Não: s->v(2) + u->v(1) + u->t(2) = 5; {s} tem 5; {s, u, v} tem 6; {s, v} tem 3 + 4 = 7.
    # Multiplicar por k = 3 multiplica todas as capacidades de corte por 3 mantendo o mesmo mínimo.
    cuts_base = [5, 5, 6, 7]
    for k in (Fraction(1, 2), Fraction(3, 1), Fraction(7, 5)):
        scaled = [c * k for c in cuts_base]
        min_base = min(cuts_base)
        min_scaled = min(scaled)
        assert min_scaled == k * min_base
        assert [i for i, c in enumerate(cuts_base) if c == min_base] == [
            i for i, c in enumerate(scaled) if c == min_scaled
        ]


def verify_p04() -> float:
    """P04: Conjuntos independentes em P_n e C_n, matriz M^k, FGO e i(C_10) = 123."""
    def mat_mul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
        return [
            [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
            [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
        ]

    def mat_pow(m: list[list[int]], e: int) -> list[list[int]]:
        res = [[1, 0], [0, 1]]
        base = m
        while e > 0:
            if e & 1:
                res = mat_mul(res, base)
            base = mat_mul(base, base)
            e >>= 1
        return res

    m = [[1, 1], [1, 0]]
    ip = [1, 2, 3]
    for _ in range(10):
        ip.append(ip[-1] + ip[-2])

    # Verifica força bruta, matriz M^{n-1} e soma binomial para n = 1..10
    for n in range(1, 11):
        brute_p = sum(
            1 for bits in itertools.product((0, 1), repeat=n)
            if all(not (bits[j] == 1 and bits[j + 1] == 1) for j in range(n - 1))
        )
        assert brute_p == ip[n]
        mn1 = mat_pow(m, n - 1)
        assert mn1[0][0] + mn1[0][1] + mn1[1][0] + mn1[1][1] == ip[n]
        binom_sum = sum(math.comb(n - k + 1, k) for k in range((n + 1) // 2 + 1))
        assert binom_sum == ip[n]

    # Verifica FGO: (1 - x - x^2) * I(x) == 1 + x
    deg = 10
    coeffs = ip[: deg + 1]
    denom = [1, -1, -1]
    prod = [0] * (deg + 1)
    for i, a in enumerate(denom):
        for j, b in enumerate(coeffs):
            if i + j <= deg:
                prod[i + j] += a * b
    assert prod == [1, 1] + [0] * (deg - 1)

    # Verifica i(C_n) por força bruta, recorrência e tr(M^n) para n = 4..10
    for n in range(4, 11):
        brute_c = sum(
            1 for bits in itertools.product((0, 1), repeat=n)
            if all(not (bits[j] == 1 and bits[(j + 1) % n] == 1) for j in range(n))
        )
        assert brute_c == ip[n - 1] + ip[n - 3]
        mn = mat_pow(m, n)
        assert mn[0][0] + mn[1][1] == brute_c

    # Caso pedido n = 10 e traps: 144 (i(P_10)), 110 (ip[9]+ip[6]), 122 (sem vazio), 76 (i(C_9))
    assert ip[9] + ip[7] == 123
    assert ip[10] == 144
    assert ip[9] + ip[6] == 110
    assert 123 - 1 == 122
    assert ip[8] + ip[6] == 76

    return 123.0


def verify_p05() -> float:
    """P05: Código de Prüfer, decodificação de (4,2,4,5,2) e árvores de n=6 com 3 folhas."""
    def prufer_decode(code: list[int]) -> list[tuple[int, int]]:
        n = len(code) + 2
        deg = [1] * (n + 1)
        for x in code:
            deg[x] += 1
        edges: list[tuple[int, int]] = []
        for x in code:
            u = next(v for v in range(1, n + 1) if deg[v] == 1)
            edges.append((min(u, x), max(u, x)))
            deg[u] -= 1
            deg[x] -= 1
        rem = [v for v in range(1, n + 1) if deg[v] == 1]
        assert len(rem) == 2
        edges.append((rem[0], rem[1]))
        return edges

    def prufer_encode(n: int, edges: list[tuple[int, int]]) -> list[int]:
        adj: dict[int, set[int]] = {v: set() for v in range(1, n + 1)}
        for u, v in edges:
            adj[u].add(v)
            adj[v].add(u)
        code: list[int] = []
        active = set(range(1, n + 1))
        while len(active) > 2:
            leaf = min(v for v in active if len(adj[v]) == 1)
            nbr = next(iter(adj[leaf]))
            code.append(nbr)
            adj[nbr].remove(leaf)
            adj[leaf].clear()
            active.remove(leaf)
        return code

    # (c) Decodificação e recodificação de (4, 2, 4, 5, 2)
    code7 = [4, 2, 4, 5, 2]
    edges7 = prufer_decode(code7)
    assert edges7 == [(1, 4), (2, 3), (4, 6), (4, 5), (2, 5), (2, 7)]
    assert prufer_encode(7, edges7) == code7

    # (b) Verifica bijeção completa para n = 4 e n = 5
    for n in (4, 5):
        seen_trees: set[tuple[tuple[int, int], ...]] = set()
        for tup in itertools.product(range(1, n + 1), repeat=n - 2):
            ed = prufer_decode(list(tup))
            assert prufer_encode(n, ed) == list(tup)
            seen_trees.add(tuple(sorted(ed)))
        assert len(seen_trees) == n ** (n - 2)

    # (d) Árvores rotuladas sobre n = 6 por número de folhas
    by_leaves = {2: 0, 3: 0, 4: 0, 5: 0}
    for tup in itertools.product(range(1, 7), repeat=4):
        leaves = 6 - len(set(tup))
        by_leaves[leaves] += 1
    assert by_leaves == {2: 360, 3: 720, 4: 210, 5: 6}
    assert sum(by_leaves.values()) == 6 ** 4 == 1296

    # Fórmula multinomial e via S(4, 3)
    assert math.comb(6, 1) * math.comb(5, 2) * (math.factorial(4) // 2) == 720
    s43 = 3 ** 4 - 3 * (2 ** 4) + 3 * (1 ** 4)
    assert s43 == 36
    assert math.comb(6, 3) * s43 == 720

    # Traps: 1296, 360, 1440, 240
    assert 6 * 5 * 4 * 12 == 1440
    assert 6 * 10 * 4 == 240

    return 720.0


def verify_p06() -> None:
    """P06: Auditoria de duas provas (octaedro e K_6)."""
    # Tentativa A: octaedro K_{2,2,2} (v=6, e=12, f=8, 4-regular, planar)
    # Arestas: todas de K_6 exceto emparelhamento {0,3}, {1,4}, {2,5}
    antipodes = {(0, 3), (1, 4), (2, 5)}
    oct_edges = [
        (u, v) for u, v in itertools.combinations(range(6), 2)
        if (u, v) not in antipodes
    ]
    assert len(oct_edges) == 12
    deg = [0] * 6
    for u, v in oct_edges:
        deg[u] += 1
        deg[v] += 1
    assert deg == [4] * 6
    assert 6 - 12 + 8 == 2
    assert 12 == 3 * 6 - 6
    assert 12 > 2 * 6 - 4

    # Tentativa B: K_6 (p=5 primo, n=6 par, 5-regular, conexo, sem circuito euleriano)
    assert 5 * 6 == 2 * 15
    assert 6 % 2 == 0
    assert all(d % 2 == 1 for d in [5] * 6)


def verify_p07() -> float:
    """P07: Polinômio cromático de árvores e ciclos via PIE; P(C_6, 4) = 732."""
    # Verifica P(C_n, k) = (k-1)^n + (-1)^n (k-1) por força bruta para vários (n, k)
    for n in range(3, 7):
        for k in range(1, 5):
            if k ** n > 5000:
                continue
            brute = sum(
                1 for col in itertools.product(range(k), repeat=n)
                if all(col[i] != col[(i + 1) % n] for i in range(n))
            )
            formula = (k - 1) ** n + ((-1) ** n) * (k - 1)
            assert brute == formula
            # Recorrência exclusão-contração para n >= 4
            if n >= 4:
                prev = (k - 1) ** (n - 1) + ((-1) ** (n - 1)) * (k - 1)
                assert formula + prev == k * ((k - 1) ** (n - 1))

    # Caso pedido n = 6, k = 4 e sanity check n = 4, k = 3
    val = (4 - 1) ** 6 + ((-1) ** 6) * (4 - 1)
    assert val == 732
    assert (3 - 1) ** 4 + ((-1) ** 4) * (3 - 1) == 18

    # Traps: 729 (3^6), 726 (3^6 - 3), 972 (4 * 3^5), 4096 (4^6)
    assert 3 ** 6 == 729
    assert 3 ** 6 - 3 == 726
    assert 4 * (3 ** 5) == 972
    assert 4 ** 6 == 4096

    return 732.0


def verify_p08() -> None:
    """P08: Cardinalidade de estruturas discretas (V, F, F, V)."""
    # Verifica injeção Phi: {0,1}^N -> F_inc em prefixos de comprimento 8
    def phi(seq: tuple[int, ...]) -> list[int]:
        out = [seq[0]]
        for bit in seq[1:]:
            out.append(out[-1] + 1 + bit)
        return out

    seen: set[tuple[int, ...]] = set()
    for seq in itertools.product((0, 1), repeat=8):
        f = phi(seq)
        # Estritamente crescente
        assert all(f[i] < f[i + 1] for i in range(len(f) - 1))
        # Inversa recupera seq
        rec = (f[0],) + tuple(f[i + 1] - f[i] - 1 for i in range(len(f) - 1))
        assert rec == seq
        seen.add(tuple(f))
    assert len(seen) == 2 ** 8

    # Sanity check do texto: (0, 1, 0, 1, 0) -> [0, 2, 3, 5, 6]
    assert phi((0, 1, 0, 1, 0)) == [0, 2, 3, 5, 6]


def verify_p09() -> float:
    """P09: Método probabilístico: corte >= |E|/2, desrandomização e E[T] em G(10, 1/2) = 15."""
    # Verifica desrandomização gulosa em todos os grafos simples sobre n = 5 vértices
    pairs5 = list(itertools.combinations(range(5), 2))
    for mask in range(1 << len(pairs5)):
        edges = [pairs5[i] for i in range(len(pairs5)) if (mask >> i) & 1]
        adj: dict[int, set[int]] = {v: set() for v in range(5)}
        for u, v in edges:
            adj[u].add(v)
            adj[v].add(u)
        side_a: set[int] = set()
        side_b: set[int] = set()
        for v in range(5):
            da = sum(1 for u in adj[v] if u in side_a)
            db = sum(1 for u in adj[v] if u in side_b)
            if da >= db:
                side_b.add(v)
            else:
                side_a.add(v)
        cut = sum(1 for u, v in edges if (u in side_a) != (v in side_a))
        assert cut * 2 >= len(edges)

    # Verifica E[T] = comb(n, 3) p^3 por enumeração exaustiva em G(4, 1/2)
    pairs4 = list(itertools.combinations(range(4), 2))
    total_tri = 0
    for mask in range(1 << len(pairs4)):
        edge_set = {pairs4[i] for i in range(len(pairs4)) if (mask >> i) & 1}
        for u, v, w in itertools.combinations(range(4), 3):
            if (u, v) in edge_set and (u, w) in edge_set and (v, w) in edge_set:
                total_tri += 1
    assert Fraction(total_tri, 2 ** len(pairs4)) == Fraction(math.comb(4, 3), 8)

    # Caso pedido n = 10, p = 1/2
    et = Fraction(math.comb(10, 3), 8)
    assert et == 15

    # Traps: 60, 30, 90, 120
    assert math.comb(10, 3) // 2 == 60
    assert math.comb(10, 3) // 4 == 30
    assert (10 * 9 * 8) // 8 == 90
    assert math.comb(10, 3) == 120

    return 15.0


def verify_p10() -> None:
    """P10: Autópsia de 3 propostas (pontos fixos RSA, Hall, corte mínimo)."""
    # Proposta 1: pontos fixos de m^e === m (mod pq)
    fps15 = [m for m in range(15) if pow(m, 3, 15) == m]
    assert fps15 == [0, 1, 4, 5, 6, 9, 10, 11, 14]
    assert len(fps15) == 9
    # Fórmula geral em vários (p, q, e)
    for p, q in [(3, 5), (3, 7), (5, 7), (5, 11)]:
        n = p * q
        phi = (p - 1) * (q - 1)
        for e in range(3, phi):
            if math.gcd(e, phi) == 1:
                cnt = sum(1 for m in range(n) if pow(m, e, n) == m)
                expected = (1 + math.gcd(e - 1, p - 1)) * (1 + math.gcd(e - 1, q - 1))
                assert cnt == expected >= 9

    # Proposta 2: contraexemplo mínimo |X| = |Y| = 3
    adj2 = {0: [0], 1: [0], 2: [0, 1, 2]}
    # Todos os vértices em X e Y têm grau >= 1
    assert all(len(adj2[x]) >= 1 for x in range(3))
    deg_y = [sum(1 for x in range(3) if y in adj2[x]) for y in range(3)]
    assert all(d >= 1 for d in deg_y)
    m2, _, _ = kuhn_matching_and_konig_cover(3, 3, adj2)
    assert len(m2) == 2 < 3

    # Verifica que para |X| = |Y| = 2 grau >= 1 em ambos os lados força emparelhamento perfeito
    for mask in range(1 << 4):
        adj_2x2: dict[int, list[int]] = {0: [], 1: []}
        for i in range(4):
            if (mask >> i) & 1:
                adj_2x2[i // 2].append(i % 2)
        deg_x2 = [len(adj_2x2[0]), len(adj_2x2[1])]
        deg_y2 = [sum(1 for x in (0, 1) if y in adj_2x2[x]) for y in (0, 1)]
        if min(deg_x2) >= 1 and min(deg_y2) >= 1:
            m2x2, _, _ = kuhn_matching_and_konig_cover(2, 2, adj_2x2)
            assert len(m2x2) == 2

    # Proposta 3: rede de 5 vértices {s, a, b, w, t} com c vs c+1
    # Arcos: (s,a):1, (s,b):1, (s,w):1, (a,w):10, (b,w):10, (w,t):4
    nodes = ["s", "a", "b", "w", "t"]
    arcs_p3 = [
        ("s", "a", 1),
        ("s", "b", 1),
        ("s", "w", 1),
        ("a", "w", 10),
        ("b", "w", 10),
        ("w", "t", 4),
    ]

    def all_cuts(arcs: list[tuple[str, str, int]]) -> list[tuple[frozenset[str], int]]:
        mid = ["a", "b", "w"]
        out: list[tuple[frozenset[str], int]] = []
        for mask in range(1 << len(mid)):
            s_set = frozenset(["s"] + [mid[i] for i in range(len(mid)) if (mask >> i) & 1])
            cap = sum(w for u, v, w in arcs if u in s_set and v not in s_set)
            out.append((s_set, cap))
        return out

    cuts_orig = all_cuts(arcs_p3)
    min_orig = min(c for _, c in cuts_orig)
    min_sets_orig = [s for s, c in cuts_orig if c == min_orig]
    assert min_orig == 3
    assert min_sets_orig == [frozenset(["s"])]

    arcs_p3_plus = [(u, v, w + 1) for u, v, w in arcs_p3]
    cuts_plus = all_cuts(arcs_p3_plus)
    min_plus = min(c for _, c in cuts_plus)
    min_sets_plus = [s for s, c in cuts_plus if c == min_plus]
    assert min_plus == 5  # aumentou +2 != +1
    assert min_sets_plus == [frozenset(["s", "a", "b", "w"])]
    assert frozenset(["s"]) not in min_sets_plus
    # Confere cap({s}) em c+1 == 6
    assert dict(cuts_plus)[frozenset(["s"])] == 6


def verify_p11() -> float:
    """P11: 2-SAT como grafo de implicações, DAG condensado e contagem de modelos."""
    clauses = [(-1, 2), (-2, 1), (-3, 1), (-2, -3), (-1, 4), (-1, 5)]

    def eval_formula(cl: list[tuple[int, int]], vals: tuple[bool, ...]) -> bool:
        for a, b in cl:
            va = vals[abs(a) - 1] if a > 0 else not vals[abs(a) - 1]
            vb = vals[abs(b) - 1] if b > 0 else not vals[abs(b) - 1]
            if not (va or vb):
                return False
        return True

    sols = [v for v in itertools.product((False, True), repeat=5) if eval_formula(clauses, v)]
    assert len(sols) == 5

    # Construção do grafo de implicações e validação da ordenação topológica exibida na solução
    arcs: set[tuple[int, int]] = set()
    for a, b in clauses:
        arcs.add((-a, b))
        arcs.add((-b, a))
    assert len(arcs) == 12

    sccs = [{3}, {-4}, {-5}, {1, 2}, {-1, -2}, {4}, {5}, {-3}]
    lit_to_idx: dict[int, int] = {}
    for idx, comp in enumerate(sccs):
        for lit in comp:
            lit_to_idx[lit] = idx
    assert len(lit_to_idx) == 10
    # Todos os arcos respeitam a ordenação topológica (idx(u) <= idx(w))
    for u, w in arcs:
        assert lit_to_idx[u] <= lit_to_idx[w]
    # Atribuição v(x_i) = (idx(x_i) > idx(-x_i)) satisfaz Phi
    v_topo = tuple(lit_to_idx[i] > lit_to_idx[-i] for i in range(1, 6))
    assert v_topo == (False, False, False, True, True)
    assert eval_formula(clauses, v_topo)

    # (d) Acrescentar C7=(-5, 3) e C8=(1, 5) gera ciclo contendo x1 e -x1 e torna UNSAT
    clauses_ext = clauses + [(-5, 3), (1, 5)]
    arcs_ext = set(arcs)
    for a, b in [(-5, 3), (1, 5)]:
        arcs_ext.add((-a, b))
        arcs_ext.add((-b, a))
    cycle = [1, 2, -3, -5, -1, 5, 3, 1]
    for u, w in zip(cycle, cycle[1:]):
        assert (u, w) in arcs_ext
    sols_ext = [v for v in itertools.product((False, True), repeat=5) if eval_formula(clauses_ext, v)]
    assert len(sols_ext) == 0

    return 5.0


def verify_p12() -> None:
    """P12: Quatro fronteiras (Ramsey >=2, Fibonacci mdc, planar não bipartido, Teorema Mestre)."""
    # (a) Verifica em amostra e exaustivamente em 2-colorações regulares que M >= 2 em K_6
    # A prova exata dá 2(20 - M) <= 36 => M >= 2; checamos também que existe coloração com M == 2!
    edges_k6 = list(itertools.combinations(range(6), 2))
    # Coloração com 2 triângulos monocromáticos: C_5 vermelho em {0..4}, 5 ligado vermelho a {0,2} ou similar
    # Busca direta em 2^15 = 32768 colorações de K_6!
    min_mono = 20
    for mask in range(1 << 15):
        # color[u][v] = 1 (vermelho) ou 0 (azul)
        mono = 0
        for a, b, c in itertools.combinations(range(6), 3):
            e1 = (mask >> edges_k6.index((a, b))) & 1
            e2 = (mask >> edges_k6.index((a, c))) & 1
            e3 = (mask >> edges_k6.index((b, c))) & 1
            if e1 == e2 == e3:
                mono += 1
                if mono >= min_mono:
                    break
        if mono < min_mono:
            min_mono = mono
    assert min_mono == 2

    # (b) mdc(F_m, F_n) == F_{mdc(m, n)} para 1 <= m, n <= 40
    fib = [0, 1]
    for _ in range(45):
        fib.append(fib[-1] + fib[-2])
    for m in range(1, 41):
        for n in range(1, 41):
            assert math.gcd(fib[m], fib[n]) == fib[math.gcd(m, n)]
    assert math.gcd(fib[12], fib[8]) == fib[4] == 3

    # (c) K_3 com folha: v = 4, e = 4 <= 2*4 - 4 = 4, mas contém K_3 (não bipartido)
    v_c, e_c = 4, 4
    assert e_c <= 2 * v_c - 4

    # (d) T(2) = 1, T(n) = 2 T(sqrt(n)) + log2(n) para n = 2^{2^k}
    # Substituindo m = 2^k = log2(n), S(m) = 2 S(m/2) + m => S(2^k) = 2^k * (k + 1)
    s_val = 1  # k = 0 -> n = 2, m = 1
    assert s_val == (1 << 0) * (0 + 1)
    for k in range(1, 12):
        m = 1 << k
        s_val = 2 * s_val + m
        assert s_val == m * (k + 1)
    # Sanity checks: T(2)=1, T(4)=4, T(16)=12, T(256)=32
    vals = [1]
    for k in range(1, 4):
        vals.append(2 * vals[-1] + (1 << k))
    assert vals == [1, 4, 12, 32]


def verify_p13() -> float:
    """P13: Palavras aperiódicas, Fermat combinatório e colares primitivos (n=6, k=3 -> 116)."""
    def count_aperiodic(n: int, k: int) -> int:
        divs = [d for d in range(1, n) if n % d == 0]
        cnt = 0
        for w in itertools.product(range(k), repeat=n):
            if all(w != w[d:] + w[:d] for d in divs):
                cnt += 1
        return cnt

    # Verifica soma_{d|n} P_k(d) == k^n e n | P_k(n) para n=1..6, k=2,3
    for k in (2, 3):
        p_vals = {d: count_aperiodic(d, k) for d in (1, 2, 3, 6)}
        assert sum(p_vals.values()) == k ** 6
        for d, val in p_vals.items():
            assert val % d == 0
        assert p_vals[6] == k ** 6 - k ** 3 - k ** 2 + k

    # Casos explícitos do item (d)
    assert (2 ** 6 - 2 ** 3 - 2 ** 2 + 2) == 54
    assert 54 // 6 == 9
    assert (3 ** 6 - 3 ** 3 - 3 ** 2 + 3) == 696
    assert 696 // 6 == 116

    # Traps: 696 (sem dividir por 6), 121 (729//6), 117, 115 (693//6)
    assert 3 ** 6 // 6 == 121
    assert (3 ** 6 - 3 ** 3 - 3 ** 2) == 693
    assert 693 % 6 != 0 and 693 // 6 == 115

    return 116.0


def verify_p14() -> float:
    """P14: Teorema das Sequências de De Bruijn D(k, n), Euler dirigido e L_min(3, 3) = 29."""
    def check_de_bruijn(k: int, n: int) -> str:
        alpha = [str(i) for i in range(k)]
        verts = ["".join(t) for t in itertools.product(alpha, repeat=n - 1)]
        assert len(verts) == k ** (n - 1)
        out_adj: dict[str, list[tuple[str, str]]] = {v: [] for v in verts}
        in_deg: dict[str, int] = {v: 0 for v in verts}
        for v in verts:
            for c in alpha:
                nxt = v[1:] + c
                out_adj[v].append((nxt, c))
                in_deg[nxt] += 1
        assert sum(len(out_adj[v]) for v in verts) == k ** n
        assert all(len(out_adj[v]) == k and in_deg[v] == k for v in verts)

        # Forte conectividade com diâmetro <= n - 1
        for src in verts:
            dist = {src: 0}
            q = deque([src])
            while q:
                u = q.popleft()
                for nxt, _ in out_adj[u]:
                    if nxt not in dist:
                        dist[nxt] = dist[u] + 1
                        q.append(nxt)
            assert len(dist) == len(verts)
            assert max(dist.values()) <= n - 1

        # Algoritmo de Hierholzer dirigido
        rem = {v: list(out_adj[v]) for v in verts}
        stack: list[tuple[str, str]] = [(verts[0], "")]
        circuit_chars: list[str] = []
        while stack:
            u = stack[-1][0]
            if rem[u]:
                nxt, ch = rem[u].pop()
                stack.append((nxt, ch))
            else:
                _, ch = stack.pop()
                if ch:
                    circuit_chars.append(ch)
        circuit_chars.reverse()
        cyc = "".join(circuit_chars)
        assert len(cyc) == k ** n
        # Verifica cobertura exata de todas as k^n palavras de comprimento n
        linear = cyc + cyc[: n - 1]
        assert len(linear) == k ** n + n - 1
        windows = [linear[i : i + n] for i in range(k ** n)]
        assert len(set(windows)) == k ** n
        return linear

    # (a)-(b) Verifica D(2,2), D(2,3), D(2,4) e D(3,3)
    lin22 = check_de_bruijn(2, 2)
    assert len(lin22) == 5
    lin23 = check_de_bruijn(2, 3)
    assert len(lin23) == 10
    lin24 = check_de_bruijn(2, 4)
    assert len(lin24) == 19
    lin33 = check_de_bruijn(3, 3)
    assert len(lin33) == 29

    # (c) Audita explicitamente o circuito euleriano a partir de 11 e a leitura literal dos últimos bits
    circuit_verts = ["11", "10", "00", "00", "01", "10", "01", "11", "11"]
    circuit_labels: list[str] = []
    last_bits: list[str] = []
    for u, v in zip(circuit_verts, circuit_verts[1:]):
        assert u[1:] == v[:-1], f"Transição inválida em D(2, 3): {u} -> {v}"
        label = u + v[-1]
        circuit_labels.append(label)
        last_bits.append(label[-1])
    assert circuit_labels == ["110", "100", "000", "001", "010", "101", "011", "111"]
    assert len(set(circuit_labels)) == 8
    b23 = "".join(last_bits)
    assert b23 == "00010111"
    lin_b23 = b23 + b23[:2]
    assert lin_b23 == "0001011100" and len(lin_b23) == 10
    win_b23 = [lin_b23[i : i + 3] for i in range(8)]
    assert win_b23 == ["000", "001", "010", "101", "011", "111", "110", "100"]
    assert set(win_b23) == {"".join(t) for t in itertools.product("01", repeat=3)}

    # (d) k = 3, n = 3 -> expected = 29; traps: 27 (k^n), 30 (k^n + n), 81 (n*k^n), 28 (k^n + n - 2)
    assert 3 ** 3 + 3 - 1 == 29
    assert 3 ** 3 == 27
    assert 3 ** 3 + 3 == 30
    assert 3 * (3 ** 3) == 81
    assert 3 ** 3 + 3 - 2 == 28

    return 29.0


def verify_p15() -> float:
    """P15: Teorema de Dilworth no poset (D_60, |): |D_60|=12, w=4, |M*|=8."""
    divs = [d for d in range(1, 61) if 60 % d == 0]
    assert len(divs) == 12
    adj: dict[int, list[int]] = {
        i: [j for j, y in enumerate(divs) if divs[i] < y and y % divs[i] == 0]
        for i in range(len(divs))
    }
    match_l, cov_l, cov_r = kuhn_matching_and_konig_cover(len(divs), len(divs), adj)
    assert len(match_l) == 8
    assert len(cov_l) + len(cov_r) == 8

    # Anticadeia extraída de C* tem tamanho >= 12 - 8 = 4
    ac_from_cov = [divs[i] for i in range(len(divs)) if i not in cov_l and i not in cov_r]
    assert len(ac_from_cov) == 4
    assert all(b % a != 0 for a, b in itertools.combinations(ac_from_cov, 2))

    # Verifica certificados explícitos do gabarito
    a_star = [4, 6, 10, 15]
    assert all(b % a != 0 for a, b in itertools.combinations(a_star, 2))
    chains = [[1, 2, 4, 12, 60], [3, 6, 30], [5, 10, 20], [15]]
    flat = [x for ch in chains for x in ch]
    assert sorted(flat) == divs
    for ch in chains:
        assert all(ch[i + 1] % ch[i] == 0 and ch[i] < ch[i + 1] for i in range(len(ch) - 1))
    # Emparelhamento correspondente tem 8 arestas
    m_edges = [(ch[i], ch[i + 1]) for ch in chains for i in range(len(ch) - 1)]
    assert len(m_edges) == 8

    return 8.0


def verify_p16() -> float:
    """P16: Mantel, Caro-Wei, Turán e T(10, 3) com 33 arestas."""
    # (a)-(b) Verifica Caro-Wei por média exata sobre todas as n! permutações em grafos n = 5
    for edges in [
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)],  # C_5
        [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)],  # triângulo + cauda
    ]:
        n = 5
        adj: dict[int, set[int]] = {v: set() for v in range(n)}
        for u, v in edges:
            adj[u].add(v)
            adj[v].add(u)
        total_i = 0
        for perm in itertools.permutations(range(n)):
            pos = {v: idx for idx, v in enumerate(perm)}
            ind = [v for v in range(n) if all(pos[v] < pos[u] for u in adj[v])]
            # Sempre conjunto independente
            for u, w in itertools.combinations(ind, 2):
                assert w not in adj[u]
            total_i += len(ind)
        expected_cw = sum(Fraction(1, len(adj[v]) + 1) for v in range(n))
        assert Fraction(total_i, math.factorial(n)) == expected_cw

    # (c)-(d) Turán para n = 10, r = 3
    bound = Fraction(2, 3) * Fraction(100, 2)
    assert bound == Fraction(100, 3)
    assert math.floor(bound) == 33

    # Verifica todas as partições de 10 em 3 partes: (4, 3, 3) maximiza com 33
    best_e = 0
    for a in range(1, 9):
        for b in range(a, 10 - a):
            c = 10 - a - b
            if c >= b:
                e_part = a * b + a * c + b * c
                if e_part > best_e:
                    best_e = e_part
    assert best_e == 33
    assert math.comb(10, 2) - math.comb(4, 2) - math.comb(3, 2) - math.comb(3, 2) == 33

    # Traps: 31 (partição desequilibrada 5,3,2 -> 15+10+6=31), 25 (Mantel), 36, 45 (K_10)
    assert 5 * 3 + 5 * 2 + 3 * 2 == 31
    assert (10 ** 2) // 4 == 25
    assert math.comb(10, 2) == 45

    return 33.0


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de exame-integrador.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    p02_val = verify_p02()
    verify_p03()
    p04_val = verify_p04()
    p05_val = verify_p05()
    verify_p06()
    p07_val = verify_p07()
    verify_p08()
    p09_val = verify_p09()
    verify_p10()
    p11_val = verify_p11()
    verify_p12()
    p13_val = verify_p13()
    p14_val = verify_p14()
    p15_val = verify_p15()
    p16_val = verify_p16()

    validate_env_numeric_checks({
        "exame-integrador-p01": p01_val,
        "exame-integrador-p02": p02_val,
        "exame-integrador-p04": p04_val,
        "exame-integrador-p05": p05_val,
        "exame-integrador-p07": p07_val,
        "exame-integrador-p09": p09_val,
        "exame-integrador-p11": p11_val,
        "exame-integrador-p13": p13_val,
        "exame-integrador-p14": p14_val,
        "exame-integrador-p15": p15_val,
        "exame-integrador-p16": p16_val,
    })
    print("exame_integrador_verify.py: todas as 16 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
