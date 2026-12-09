from __future__ import annotations

import itertools
import json
import math
import os
from collections import deque


def mat_mul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    """Produto matricial inteiro exato."""
    n = len(a)
    return [
        [sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)]
        for i in range(n)
    ]


def adjacency_matrix(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Matriz de adjacência simétrica 0-1 de grafo simples em {0, ..., n-1}."""
    mat = [[0] * n for _ in range(n)]
    for u, v in edges:
        mat[u][v] = 1
        mat[v][u] = 1
    return mat


def trace(mat: list[list[int]]) -> int:
    return sum(mat[i][i] for i in range(len(mat)))


def is_connected(n: int, edges: list[tuple[int, int]]) -> bool:
    if n == 0:
        return True
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    seen = {0}
    q: deque[int] = deque([0])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                q.append(w)
    return len(seen) == n


def is_bipartite(n: int, edges: list[tuple[int, int]]) -> tuple[bool, dict[int, int]]:
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    col: dict[int, int] = {}
    for s in range(n):
        if s in col:
            continue
        col[s] = 0
        q: deque[int] = deque([s])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in col:
                    col[w] = 1 - col[u]
                    q.append(w)
                elif col[w] == col[u]:
                    return False, col
    return True, col


def has_triangle(n: int, edges: list[tuple[int, int]]) -> bool:
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    for u, v, w in itertools.combinations(range(n), 3):
        if v in adj[u] and w in adj[u] and w in adj[v]:
            return True
    return False


def is_hamiltonian(n: int, edges: list[tuple[int, int]]) -> bool:
    if n < 3:
        return False
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    for perm in itertools.permutations(range(1, n)):
        cyc = (0,) + perm
        if all(cyc[(i + 1) % n] in adj[cyc[i]] for i in range(n)):
            return True
    return False


def kruskal_mst(
    vertices: list[int], weighted_edges: list[tuple[int, int, int]]
) -> tuple[int, list[tuple[int, int, int]]]:
    """Kruskal retornando (peso_total, arestas_escolhidas) para (u, v, w)."""
    parent = {v: v for v in vertices}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    chosen: list[tuple[int, int, int]] = []
    total = 0
    for u, v, w in sorted(weighted_edges, key=lambda item: (item[2], item[0], item[1])):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru
            chosen.append((u, v, w))
            total += w
    return total, chosen


def edmonds_karp(
    cap: dict[str, dict[str, int]], s: str, t: str
) -> tuple[int, set[str], set[str], list[tuple[list[tuple[str, str]], int, list[tuple[str, str]]]]]:
    """Edmonds-Karp com BFS em ordem lexicográfica; retorna (valor, S, T, caminhos)."""
    nodes = {s, t} | set(cap) | {v for nbrs in cap.values() for v in nbrs}
    res: dict[str, dict[str, int]] = {u: {} for u in nodes}
    for u, nbrs in cap.items():
        for v, c in nbrs.items():
            res[u][v] = res[u].get(v, 0) + c
            res[v].setdefault(u, 0)

    flow = 0
    paths: list[tuple[list[tuple[str, str]], int, list[tuple[str, str]]]] = []
    while True:
        parent: dict[str, str | None] = {s: None}
        q: deque[str] = deque([s])
        while q and t not in parent:
            u = q.popleft()
            for v in sorted(res[u]):
                if v not in parent and res[u][v] > 0:
                    parent[v] = u
                    q.append(v)
        if t not in parent:
            break

        path: list[tuple[str, str]] = []
        v = t
        bn = 10**18
        while v != s:
            u = parent[v]
            assert u is not None
            path.append((u, v))
            bn = min(bn, res[u][v])
            v = u
        path.reverse()
        used_rev = [(u, v) for u, v in path if v not in cap.get(u, {})]
        paths.append((path, bn, used_rev))
        for u, v in path:
            res[u][v] -= bn
            res[v][u] += bn
        flow += bn

    cut_s = set(parent)
    cut_t = nodes - cut_s
    cut_cap = sum(c for u in cut_s for v, c in cap.get(u, {}).items() if v in cut_t)
    assert flow == cut_cap
    return flow, cut_s, cut_t, paths


def gale_shapley(
    lp: dict[str, list[str]], rp: dict[str, list[str]]
) -> dict[str, str]:
    rank = {r: {a: i for i, a in enumerate(lst)} for r, lst in rp.items()}
    free: deque[str] = deque(lp)
    idx = {a: 0 for a in lp}
    held: dict[str, str] = {}
    while free:
        a = free.popleft()
        b = lp[a][idx[a]]
        idx[a] += 1
        if b not in held:
            held[b] = a
        elif rank[b][a] < rank[b][held[b]]:
            free.append(held[b])
            held[b] = a
        else:
            free.append(a)
    return {a: b for b, a in held.items()}


def blocking_pairs(
    m: dict[str, str], lp: dict[str, list[str]], rp: dict[str, list[str]]
) -> list[tuple[str, str]]:
    inv = {b: a for a, b in m.items()}
    return [
        (a, b)
        for a in lp
        for b in rp
        if lp[a].index(b) < lp[a].index(m[a]) and rp[b].index(a) < rp[b].index(inv[b])
    ]


def verify_p01() -> float:
    """P01: grade P_3 x P_4 — graus, Euler, 2-coloração, ciclo hamiltoniano e 6 arestas removidas."""
    rows, cols = 3, 4
    n = rows * cols
    assert n == 12

    def idx(r: int, c: int) -> int:
        return r * cols + c

    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if r + 1 < rows:
                edges.append((idx(r, c), idx(r + 1, c)))
            if c + 1 < cols:
                edges.append((idx(r, c), idx(r, c + 1)))

    assert len(edges) == 17
    deg = [0] * n
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    assert sorted(deg) == [2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4]
    assert sum(deg) == 34 == 2 * len(edges)

    # Euler: 6 vértices ímpares -> nem circuito nem trilha aberta
    odd_count = sum(1 for d in deg if d % 2 == 1)
    assert odd_count == 6

    # Árvore geradora: 11 arestas; removidas: 17 - 11 = 6; Euler planar: f = 2 - 12 + 17 = 7
    tree_edges = n - 1
    removed = len(edges) - tree_edges
    faces = 2 - n + len(edges)
    assert tree_edges == 11 and removed == 6 and faces == 7

    # Bipartido por (r + c) mod 2
    bip, col = is_bipartite(n, edges)
    assert bip
    for r in range(rows):
        for c in range(cols):
            assert col[idx(r, c)] == (r + c) % 2

    # Ciclo hamiltoniano explícito em P_3 x P_4 (1-indexado (r, c))
    ham_coords = [
        (1, 1), (1, 2), (1, 3), (1, 4),
        (2, 4), (3, 4), (3, 3), (2, 3),
        (2, 2), (3, 2), (3, 1), (2, 1),
    ]
    assert len(set(ham_coords)) == 12
    edge_set = {frozenset((u, v)) for u, v in edges}
    for i in range(12):
        r1, c1 = ham_coords[i]
        r2, c2 = ham_coords[(i + 1) % 12]
        assert frozenset((idx(r1 - 1, c1 - 1), idx(r2 - 1, c2 - 1))) in edge_set

    # Traps para expected = 6:
    # 11 (arestas da árvore geradora), 17 (total de arestas), 7 (faces), 5 (erro v - 2 ou f - 2)
    assert tree_edges == 11
    assert len(edges) == 17
    assert faces == 7
    assert faces - 2 == 5

    return float(removed)


def verify_p02() -> None:
    """P02: cadeia de variação C_6 -> C_6 + corda -> K_{3,3} -> W_6."""
    # (a) G_0 = C_6
    c6 = [(i, (i + 1) % 6) for i in range(6)]
    a0 = adjacency_matrix(6, c6)
    a0_3 = mat_mul(mat_mul(a0, a0), a0)
    assert len(c6) == 6 and trace(a0_3) == 0
    assert 2 - 6 + 6 == 2
    assert is_bipartite(6, c6)[0]

    # (b) G_1 = C_6 + {v1, v4} (0-index: (0, 3))
    g1 = c6 + [(0, 3)]
    a1 = adjacency_matrix(6, g1)
    a1_3 = mat_mul(mat_mul(a1, a1), a1)
    assert len(g1) == 7 and trace(a1_3) == 0
    deg1 = [sum(row) for row in a1]
    assert sorted(deg1) == [2, 2, 2, 2, 3, 3]
    assert 2 - 6 + 7 == 3
    assert is_bipartite(6, g1)[0]

    # (c) G_2 = C_6 + {0,3}, {1,4}, {2,5} =~ K_{3,3}
    g2 = g1 + [(1, 4), (2, 5)]
    assert len(g2) == 9
    bip2, col2 = is_bipartite(6, g2)
    assert bip2
    part_even = {0, 2, 4}
    part_odd = {1, 3, 5}
    g2_set = {frozenset(e) for e in g2}
    k33_set = {frozenset((u, v)) for u in part_even for v in part_odd}
    assert g2_set == k33_set
    # Cota geral 3v - 6 = 12 >= 9, mas sem triângulos 2v - 4 = 8 < 9
    assert 9 <= 3 * 6 - 6 and 9 > 2 * 6 - 4

    # (d) Roda W_6: centro 6 ligado a 0..5
    w6 = c6 + [(6, i) for i in range(6)]
    assert len(w6) == 12
    aw = adjacency_matrix(7, w6)
    aw_3 = mat_mul(mat_mul(aw, aw), aw)
    assert trace(aw_3) == 36 and trace(aw_3) // 6 == 6
    assert 2 - 7 + 12 == 7
    # Coloração própria de W_6 com 3 cores: centro cor 3, anel alternando 1 e 2
    col_w6 = {6: 3, **{i: (1 if i % 2 == 0 else 2) for i in range(6)}}
    assert all(col_w6[u] != col_w6[v] for u, v in w6)


def verify_p03() -> float:
    """P03: sub-rede de 6 roteadores — triângulos, AGM (15), corte da AGM (18) e fluxo máximo (11)."""
    weighted_edges = [
        (1, 2, 8), (1, 3, 4), (2, 3, 3), (2, 4, 5),
        (3, 4, 7), (3, 5, 6), (4, 5, 1), (4, 6, 9), (5, 6, 2),
    ]
    plain_edges = [(u - 1, v - 1) for u, v, _ in weighted_edges]
    a = adjacency_matrix(6, plain_edges)
    deg = [sum(row) for row in a]
    assert deg == [2, 3, 4, 4, 3, 2]
    assert sum(deg) == 18 == 2 * 9
    a3 = mat_mul(mat_mul(a, a), a)
    assert trace(a3) == 24 and trace(a3) // 6 == 4

    # (b) AGM via Kruskal
    mst_w, mst_edges = kruskal_mst([1, 2, 3, 4, 5, 6], weighted_edges)
    assert mst_w == 15
    assert set(mst_edges) == {(4, 5, 1), (5, 6, 2), (2, 3, 3), (1, 3, 4), (2, 4, 5)}

    # Aresta mais cara da AGM: (2, 4, 5) -> corte ({1, 2, 3}, {4, 5, 6})
    cap: dict[str, dict[str, int]] = {}
    for u, v, w in weighted_edges:
        cap.setdefault(str(u), {})[str(v)] = w

    cut_agm_s = {"1", "2", "3"}
    cut_agm_t = {"4", "5", "6"}
    cut_agm_cap = sum(
        c for u in cut_agm_s for v, c in cap.get(u, {}).items() if v in cut_agm_t
    )
    assert cut_agm_cap == 5 + 7 + 6 == 18

    # (c) Edmonds-Karp de "1" a "6"
    f_max, cut_s, cut_t, paths = edmonds_karp(cap, "1", "6")
    assert f_max == 11
    assert cut_s == {"1", "2", "3", "4", "5"} and cut_t == {"6"}
    assert [bn for _, bn, _ in paths] == [5, 4, 2]  # estritamente decrescentes

    # Traps para expected = 11:
    # 15 (peso da AGM), 18 (capacidade do corte da aresta máxima da AGM),
    # 12 (capacidade do corte ({1}, {2..6}) = 8 + 4), 9 (omitir o caminho 1->2->3->5->6 de 4 arestas)
    assert mst_w == 15
    assert cut_agm_cap == 18
    assert cap["1"]["2"] + cap["1"]["3"] == 12
    assert 5 + 4 == 9

    return float(f_max)


def verify_p04() -> None:
    """P04: três construções — gravata-borboleta (mínima v=5), bipartido planar 4x4 sem Hall e rede 4 nós."""
    # (a) Busca exaustiva: menor grafo simples conexo euleriano e não hamiltoniano tem v = 5
    min_v = None
    for n in range(1, 6):
        all_e = list(itertools.combinations(range(n), 2))
        for k in range(n, len(all_e) + 1):
            for edges in itertools.combinations(all_e, k):
                deg = [0] * n
                for u, v in edges:
                    deg[u] += 1
                    deg[v] += 1
                if all(d > 0 and d % 2 == 0 for d in deg) and is_connected(n, list(edges)):
                    if not is_hamiltonian(n, list(edges)):
                        min_v = (n, len(edges))
                        break
            if min_v is not None:
                break
        if min_v is not None:
            break
    assert min_v == (5, 6)
    bowtie = [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)]
    assert is_connected(5, bowtie) and not is_hamiltonian(5, bowtie)
    assert 2 - 5 + 6 == 3  # f = 3 faces

    # (b) Bipartido conexo planar 4x4, deg(l) >= 2 em L, violando Hall em S = {a1, a2, a3}
    # L = {0,1,2,3}, R = {4,5,6,7}; N(a4) = {b1, b2, b3, b4} -> e = 10, f = 4 (K_{4,2} + 2 folhas)
    edges_b = [
        (0, 4), (0, 5),
        (1, 4), (1, 5),
        (2, 4), (2, 5),
        (3, 4), (3, 5), (3, 6), (3, 7),
    ]
    assert len(edges_b) == 10
    assert is_connected(8, edges_b) and is_bipartite(8, edges_b)[0]
    deg_l = [sum(1 for u, _ in edges_b if u == i) for i in range(4)]
    assert deg_l == [2, 2, 2, 4] and all(d >= 2 for d in deg_l)
    # Testemunha S = {0, 1, 2} -> N(S) = {4, 5}, |N(S)| = 2 < 3
    n_s = {v for u, v in edges_b if u in {0, 1, 2}}
    assert n_s == {4, 5} and len(n_s) < 3
    # Euler planar: v=8, e=10, f=4
    assert 2 - 8 + 10 == 4

    # (c) Rede 4 nós {s, u, v, t} com >= 2 cortes mínimos distintos e fluxo guloso travando < |f*|
    cap_c = {
        "s": {"u": 2, "v": 2},
        "u": {"v": 2, "t": 2},
        "v": {"t": 2},
    }
    f_c, _, _, _ = edmonds_karp(cap_c, "s", "t")
    assert f_c == 4
    # Contar cortes mínimos
    min_cuts = []
    for sub in itertools.chain.from_iterable(
        itertools.combinations(["u", "v"], r) for r in range(3)
    ):
        cut_s = {"s"} | set(sub)
        cut_t = {"s", "u", "v", "t"} - cut_s
        c_val = sum(c for x in cut_s for y, c in cap_c.get(x, {}).items() if y in cut_t)
        if c_val == f_c:
            min_cuts.append(cut_s)
    assert len(min_cuts) >= 2
    assert {"s"} in min_cuts and {"s", "u", "v"} in min_cuts
    # Fluxo guloso de valor 2 em s->u->v->t bloqueia todos os caminhos diretos
    direct_rem = {
        "s": {"u": 0, "v": 2},
        "u": {"v": 0, "t": 2},
        "v": {"t": 0},
    }
    # Sem reversas, s alcança apenas {s, v} e não alcança t
    seen = {"s"}
    q: deque[str] = deque(["s"])
    while q:
        x = q.popleft()
        for y, rcap in direct_rem.get(x, {}).items():
            if rcap > 0 and y not in seen:
                seen.add(y)
                q.append(y)
    assert "t" not in seen


def verify_p05() -> None:
    """P05: quatro vereditos — pontes/ciclos (V), AGM vs caminho mínimo (F, v=3), A^2>=1 (F, v=4), fluxo/corte (V)."""
    # (a) Verificação em todos os grafos conexos até v = 5: ponte <=> fora de qualquer ciclo
    for n in range(2, 6):
        all_e = list(itertools.combinations(range(n), 2))
        for k in range(n - 1, len(all_e) + 1):
            for edges in itertools.combinations(all_e, k):
                elist = list(edges)
                if not is_connected(n, elist):
                    continue
                for idx_e, (u, v) in enumerate(elist):
                    rem = elist[:idx_e] + elist[idx_e + 1 :]
                    is_bridge = not is_connected(n, rem)
                    # u e v ainda conectados em G - e <=> existe ciclo contendo e
                    adj: dict[int, list[int]] = {i: [] for i in range(n)}
                    for a, b in rem:
                        adj[a].append(b)
                        adj[b].append(a)
                    seen = {u}
                    q: deque[int] = deque([u])
                    while q:
                        cur = q.popleft()
                        for w in adj[cur]:
                            if w not in seen:
                                seen.add(w)
                                q.append(w)
                    in_cycle = v in seen
                    assert is_bridge == (not in_cycle)

    # (b) Contraexemplo mínimo v = 3: K_3 com pesos (2, 3, 4)
    w_k3 = [(0, 1, 2), (1, 2, 3), (0, 2, 4)]
    tot, mst = kruskal_mst([0, 1, 2], w_k3)
    assert tot == 5 and set(mst) == {(0, 1, 2), (1, 2, 3)}
    # Caminho na AGM de 0 a 2 custa 2 + 3 = 5 > 4 = w(0, 2)
    assert 2 + 3 > 4

    # (c) Busca exaustiva: menor grafo simples não completo com (A^2)_{ij} >= 1 (i != j) tem v = 4, e = 5 (K_4 - e)
    min_c = None
    for n in range(2, 6):
        all_e = list(itertools.combinations(range(n), 2))
        for k in range(1, len(all_e)):
            for edges in itertools.combinations(all_e, k):
                a = adjacency_matrix(n, list(edges))
                a2 = mat_mul(a, a)
                if all(a2[i][j] >= 1 for i in range(n) for j in range(n) if i != j):
                    min_c = (n, k)
                    break
            if min_c is not None:
                break
        if min_c is not None:
            break
    assert min_c == (4, 5)
    # Conferir K_4 - {1, 3}
    k4_minus_e = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)]
    a_d = adjacency_matrix(4, k4_minus_e)
    a2_d = mat_mul(a_d, a_d)
    assert all(a2_d[i][j] >= 1 for i in range(4) for j in range(4) if i != j)

    # (d) Em fluxo máximo e corte mínimo: todas as arestas S->T saturam e T->S têm fluxo 0
    # Testado diretamente na rede do Exemplo 19.1 (arestas de retorno existem)
    cap_d = {
        "s": {"a": 6, "c": 5},
        "a": {"b": 4, "c": 5, "d": 5},
        "c": {"b": 3},
        "b": {"t": 6},
        "d": {"t": 3},
    }
    f_d, s_d, t_d, _ = edmonds_karp(cap_d, "s", "t")
    assert f_d == 9 and s_d == {"s", "c"} and t_d == {"a", "b", "d", "t"}


def verify_p06() -> None:
    """P06: caça às falhas — |E|=n-1 sem conexidade (mínimo n=4: K_3 U K_1) e tr(A^3)=0 sem bipartição (mínimo n=5: C_5)."""
    # Argumento I: para n = 3, todo grafo com 2 arestas é árvore; para n = 4, K_3 U K_1 falha
    for edges in itertools.combinations(itertools.combinations(range(3), 2), 2):
        assert is_connected(3, list(edges))
    k3_u_k1 = [(0, 1), (1, 2), (2, 0)]
    assert len(k3_u_k1) == 3 and not is_connected(4, k3_u_k1)

    # Argumento II: busca exaustiva para n <= 5 de grafo sem K_3 e não bipartido
    min_ii = None
    for n in range(1, 6):
        all_e = list(itertools.combinations(range(n), 2))
        for k in range(len(all_e) + 1):
            for edges in itertools.combinations(all_e, k):
                elist = list(edges)
                a = adjacency_matrix(n, elist)
                a3 = mat_mul(mat_mul(a, a), a)
                if trace(a3) == 0 and not is_bipartite(n, elist)[0]:
                    min_ii = (n, k)
                    break
            if min_ii is not None:
                break
        if min_ii is not None:
            break
    assert min_ii == (5, 5)
    c5 = [(i, (i + 1) % 5) for i in range(5)]
    a_c5 = adjacency_matrix(5, c5)
    a3_c5 = mat_mul(mat_mul(a_c5, a_c5), a_c5)
    a5_c5 = mat_mul(a3_c5, mat_mul(a_c5, a_c5))
    assert trace(a3_c5) == 0 and trace(a5_c5) == 10 > 0


def verify_p07() -> float:
    """P07: fulerenos (f_5 = 12, C_60 tem f_6 = 20) e 3-regulares de faces 4 e 6 (f_4 = 6, bipartidos)."""
    # (a)-(b) Para v par >= 20: e = 3v/2, f = 2 + v/2, f_5 = 12, f_6 = v/2 - 10
    for v in (20, 24, 30, 60, 70):
        e = (3 * v) // 2
        f = 2 + v // 2
        f5 = 12
        f6 = v // 2 - 10
        assert v - e + f == 2
        assert f5 + f6 == f
        assert 5 * f5 + 6 * f6 == 2 * e

    # (c) Fulereno C_60
    v60 = 60
    e60 = 90
    f60 = 32
    f5_60 = 12
    f6_60 = 20
    assert v60 - e60 + f60 == 2
    assert f5_60 + f6_60 == f60 and 5 * f5_60 + 6 * f6_60 == 2 * e60

    # (d) Faces de 4 e 6 lados em grafo cúbico planar: 2 f_4 = 12 => f_4 = 6, f_6 = v/2 - 4
    for v in (8, 12, 24):
        e = (3 * v) // 2
        f = 2 + v // 2
        f4 = 6
        f6 = v // 2 - 4
        assert v - e + f == 2
        assert f4 + f6 == f and 4 * f4 + 6 * f6 == 2 * e

    # Conferir cubo (v=8, f4=6, f6=0) é bipartido
    q3_edges = [(u, u ^ (1 << b)) for u in range(8) for b in range(3) if u < (u ^ (1 << b))]
    assert len(q3_edges) == 12 and is_bipartite(8, q3_edges)[0]

    # Traps para expected = 20:
    # 12 (f_5), 32 (total de faces f), 30 (v/2 sem subtrair 10), 90 (arestas e)
    assert f5_60 == 12
    assert f60 == 32
    assert v60 // 2 == 30
    assert e60 == 90

    return float(f6_60)


def verify_p08() -> float:
    """P08: alocação com demandas e capacidades via Edmonds-Karp, reversas e violador generalizado de Hall."""
    demands = {"u1": 3, "u2": 2, "u3": 2, "u4": 3}
    caps = {"w1": 3, "w2": 2, "w3": 3, "w4": 2}
    adj = {
        "u1": ["w1", "w2"],
        "u2": ["w1"],
        "u3": ["w3", "w4"],
        "u4": ["w2", "w4"],
    }
    big_m = 11
    cap_net: dict[str, dict[str, int]] = {"s": dict(demands), "t": {}}
    for u, nbrs in adj.items():
        cap_net[u] = {w: big_m for w in nbrs}
    for w, kw in caps.items():
        cap_net[w] = {"t": kw}

    f_max, cut_s, cut_t, paths = edmonds_karp(cap_net, "s", "t")
    assert f_max == 9
    assert cut_s == {"s", "u1", "u2", "u4", "w1", "w2", "w4"}
    assert cut_t == {"u3", "w3", "t"}
    # Gargalos não crescentes e 5.º passo usa duas reversas
    assert [bn for _, bn, _ in paths] == [3, 2, 2, 1, 1]
    assert paths[4][2] == [("w1", "u1"), ("w2", "u4")]

    # Conferir capacidades residuais exatas ao longo de P_5 após P_1..P_4 com M = 11
    res_check: dict[str, dict[str, int]] = {
        u: {} for u in ({"s", "t"} | set(demands) | set(caps))
    }
    for u, nbrs in cap_net.items():
        for v, c in nbrs.items():
            res_check[u][v] = c
            res_check[v].setdefault(u, 0)
    for path_edges, bn, _ in paths[:4]:
        for u, v in path_edges:
            res_check[u][v] -= bn
            res_check[v][u] += bn
    p5_res_caps = [res_check[u][v] for u, v in paths[4][0]]
    assert p5_res_caps == [2, 11, 3, 11, 2, 10, 1]

    # Verificar que nenhum subconjunto próprio de A = {u1, u2, u4} viola Hall ponderado
    witness = {"u1", "u2", "u4"}
    for r in range(1, 5):
        for sub in itertools.combinations(sorted(demands), r):
            sset = set(sub)
            n_sub = set().union(*(set(adj[u]) for u in sset))
            defic = sum(demands[u] for u in sset) - sum(caps[w] for w in n_sub)
            if sset == witness:
                assert defic == 1
            else:
                assert defic <= 0

    # Traps para expected = 9:
    # 10 (demanda total ignorando gargalo), 8 (parou nos 4 caminhos diretos sem reversa),
    # 7 (capacidade de N(A) = 3 + 2 + 2), 11 (soma errada) -> usar 10, 8, 7, 1
    assert sum(demands.values()) == 10
    assert sum(bn for _, bn, _ in paths[:4]) == 8
    assert sum(caps[w] for w in ("w1", "w2", "w4")) == 7
    assert 10 - f_max == 1

    return float(f_max)


def verify_p09() -> None:
    """P09: construção de Cadeia de Kempe (Subcaso 2b, v=7) e instância 3x3 de Gale-Shapley com 3 estáveis."""
    # (a) Grafo planar com v = 7, e = 14, f = 9:
    # Centro v=0, vizinhos v1..v5 = 1..5 em ciclo, arco externo {1, 3}, e vértice w=6 dentro da face 1-2-3 ligado a 1, 2, 3
    edges_k = [
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 2), (2, 3), (3, 4), (4, 5), (5, 1),
        (1, 3),
        (6, 1), (6, 2), (6, 3),
    ]
    assert len(edges_k) == 14
    assert 2 - 7 + 14 == 9
    assert len(edges_k) <= 3 * 7 - 6

    # Coloração inicial de G - 0: c(v_i) = i e c(w) = 4
    col = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4}
    edges_minus_v = [(u, w) for u, w in edges_k if u != 0 and w != 0]
    assert all(col[u] != col[w] for u, w in edges_minus_v)

    # Em H_{1,3}, 1 e 3 são adjacentes (v_3 in K_1)
    assert (1, 3) in edges_minus_v

    # Componente K_2 de v_2 = 2 em H_{2,4} (cores 2 e 4 em G - 0)
    adj_24: dict[int, list[int]] = {u: [] for u in col if col[u] in (2, 4)}
    for u, w in edges_minus_v:
        if u in adj_24 and w in adj_24:
            adj_24[u].append(w)
            adj_24[w].append(u)
    k2 = {2}
    q: deque[int] = deque([2])
    while q:
        cur = q.popleft()
        for nxt in adj_24[cur]:
            if nxt not in k2:
                k2.add(nxt)
                q.append(nxt)
    assert k2 == {2, 6} and 4 not in k2

    # Troca 2 <-> 4 em K_2 libera cor 2 para v = 0
    col2 = {u: (6 - c if u in k2 else c) for u, c in col.items()}
    col2[0] = 2
    assert set(col2.values()) <= {1, 2, 3, 4, 5}
    assert all(col2[u] != col2[w] for u, w in edges_k)

    # (b) Instância 3x3 cíclica com exatamente 3 emparelhamentos estáveis
    lp = {
        "a1": ["b1", "b2", "b3"],
        "a2": ["b2", "b3", "b1"],
        "a3": ["b3", "b1", "b2"],
    }
    rp = {
        "b1": ["a2", "a3", "a1"],
        "b2": ["a3", "a1", "a2"],
        "b3": ["a1", "a2", "a3"],
    }
    m_l = gale_shapley(lp, rp)
    m_r_rev = gale_shapley(rp, lp)
    m_r = {a: b for b, a in m_r_rev.items()}
    assert m_l == {"a1": "b1", "a2": "b2", "a3": "b3"}
    assert m_r == {"a1": "b3", "a2": "b1", "a3": "b2"}

    stables = []
    for perm in itertools.permutations(["b1", "b2", "b3"]):
        m = {"a1": perm[0], "a2": perm[1], "a3": perm[2]}
        if not blocking_pairs(m, lp, rp):
            stables.append(m)
    assert len(stables) == 3
    m_med = {"a1": "b2", "a2": "b3", "a3": "b1"}
    assert m_l in stables and m_med in stables and m_r in stables
    # Verificar pares bloqueantes exatos das 3 transposições
    assert blocking_pairs({"a1": "b1", "a2": "b3", "a3": "b2"}, lp, rp) == [("a3", "b1")]
    assert blocking_pairs({"a1": "b3", "a2": "b2", "a3": "b1"}, lp, rp) == [("a1", "b2")]
    assert blocking_pairs({"a1": "b2", "a2": "b1", "a3": "b3"}, lp, rp) == [("a2", "b3")]


def verify_p10() -> None:
    """P10: autópsia de 3 argumentos — (I) aresta estritamente mínima em u (V), (II) guloso em bipartido (F, n=2), (III) saturada +1 (F, v=3)."""
    # Tentativa I (Válida): testar em grafos pequenos com pesos aleatórios/fixos
    # Se u tem única aresta estritamente mínima e_min, ela está em TODA AGM
    edges_i = [(0, 1, 1), (0, 2, 3), (0, 3, 4), (1, 2, 2), (2, 3, 2), (1, 3, 2)]
    # Arestas incidentes em 0 têm pesos 1, 3, 4 -> (0, 1, 1) é única estritamente mínima
    all_trees = [
        comb
        for comb in itertools.combinations(edges_i, 3)
        if is_connected(4, [(u, v) for u, v, _ in comb])
    ]
    min_w = min(sum(w for _, _, w in t) for t in all_trees)
    msts = [t for t in all_trees if sum(w for _, _, w in t) == min_w]
    assert len(msts) == 3  # empate nos pesos 2 no triângulo {1, 2, 3}
    assert all((0, 1, 1) in t for t in msts)

    # Tentativa II (Falsa): mínimo n = 2 (P_4)
    # n = 1: único bipartido com emparelhamento perfeito é K_{1,1} -> guloso sempre acerta
    # n = 2: L = {l1, l2}, R = {r1, r2}, N(l1)={r1,r2}, N(l2)={r1}
    adj_ii = {"l1": ["r1", "r2"], "l2": ["r1"]}
    used_r: set[str] = set()
    greedy: list[tuple[str, str]] = []
    for l_node in ("l1", "l2"):
        for r_node in adj_ii[l_node]:
            if r_node not in used_r:
                used_r.add(r_node)
                greedy.append((l_node, r_node))
                break
    assert greedy == [("l1", "r1")] and len(greedy) == 1
    # Mas existe perfeito {("l1","r2"), ("l2","r1")}
    assert "r2" in adj_ii["l1"] and "r1" in adj_ii["l2"]

    # Tentativa III (Falsa): mínimo |V| = 3, |E| = 2: s -(1)-> a -(1)-> t
    # Em |V| = 2 (sem paralelas), única aresta (s, t) tem f* = c(s, t), logo +1 sempre sobe +1
    cap_iii = {"s": {"a": 1}, "a": {"t": 1}}
    f_before, _, _, _ = edmonds_karp(cap_iii, "s", "t")
    cap_iii_plus = {"s": {"a": 2}, "a": {"t": 1}}
    f_after, _, _, _ = edmonds_karp(cap_iii_plus, "s", "t")
    assert f_before == 1 and f_after == 1


def verify_p11() -> float:
    """P11: cadeia de variação — Menger arestas (3), vértices (2), cap(d)=2 (3), superfonte/supersumidouro (8)."""
    d_base = {
        "s": {"a": 1, "b": 1, "c": 1},
        "a": {"d": 1},
        "b": {"d": 1},
        "c": {"e": 1},
        "d": {"f": 1, "t": 1},
        "e": {"f": 1, "t": 1},
        "f": {"t": 1},
    }
    k_e, s_a, _, _ = edmonds_karp(d_base, "s", "t")
    assert k_e == 3 and s_a == {"s"}

    def build_split(vcaps: dict[str, int]) -> dict[str, dict[str, int]]:
        net: dict[str, dict[str, int]] = {}
        for u, nbrs in d_base.items():
            uo = u if u in ("s", "t") else f"{u}_out"
            for v, c in nbrs.items():
                vi = v if v in ("s", "t") else f"{v}_in"
                net.setdefault(uo, {})[vi] = c
        for v, vc in vcaps.items():
            net.setdefault(f"{v}_in", {})[f"{v}_out"] = vc
        return net

    # (b) Vértice-disjuntos (vcaps = 1)
    k_v, s_b, _, _ = edmonds_karp(build_split({v: 1 for v in "abcdef"}), "s", "t")
    assert k_v == 2
    assert "d_in" in s_b and "d_out" not in s_b

    # (c) Capacidade do nó d elevada para 2
    f_c, _, _, _ = edmonds_karp(
        build_split({"a": 1, "b": 1, "c": 1, "d": 2, "e": 1, "f": 1}), "s", "t"
    )
    assert f_c == 3

    # (d) Múltiplas fontes s1(5), s2(4) e sumidouros t1(4), t2(6)
    d_multi = {
        "s*": {"s1": 5, "s2": 4},
        "s1": {"a": 3, "b": 2},
        "s2": {"b": 2, "c": 3},
        "a": {"d": 2},
        "b": {"d": 2, "e": 2},
        "c": {"e": 2},
        "d": {"t1": 4, "t2": 2},
        "e": {"t1": 2, "t2": 4},
        "t1": {"t*": 4},
        "t2": {"t*": 6},
    }
    f_d, s_d, t_d, paths_d = edmonds_karp(d_multi, "s*", "t*")
    assert f_d == 8
    assert s_d == {"s*", "s1", "a"}
    assert t_d == {"s2", "b", "c", "d", "e", "t1", "t2", "t*"}
    assert [bn for _, bn, _ in paths_d] == [2, 2, 2, 2]
    # Conferir segundo corte mínimo S' = {s*, s1, s2, a, b, c}
    s_alt = {"s*", "s1", "s2", "a", "b", "c"}
    t_alt = (s_d | t_d) - s_alt
    assert sum(c for u in s_alt for v, c in d_multi.get(u, {}).items() if v in t_alt) == 8

    # Traps para expected = 8:
    # 9 (oferta total 5+4), 10 (demanda total 4+6), 6 (esqueceu ramo por b ou c), 11 (soma saindo de s1 e s2 = 3+2+2+3=10 -> 12 soma entrando em t1,t2)
    assert 5 + 4 == 9
    assert 4 + 6 == 10
    assert 2 + 2 + 2 == 6
    assert 4 + 2 + 2 + 4 == 12

    return float(f_d)


def verify_p12() -> None:
    """P12: quatro vereditos — multiconjunto de pesos da AGM (V), |E| <= floor(n^2/4) (V), estável/1.ª opção (F, n=2), gargalos EK (F, v=3)."""
    # (a) Testar invariância do multiconjunto de pesos em grafo com várias AGMs empatadas
    edges_a = [
        (0, 1, 2), (1, 2, 2), (2, 3, 2), (3, 0, 2),
        (0, 2, 3), (1, 3, 3),
        (3, 4, 1), (2, 4, 1),
    ]
    trees = [
        comb
        for comb in itertools.combinations(edges_a, 4)
        if is_connected(5, [(u, v) for u, v, _ in comb])
    ]
    min_w = min(sum(w for _, _, w in t) for t in trees)
    msts = [t for t in trees if sum(w for _, _, w in t) == min_w]
    assert len(msts) > 1
    weight_multisets = {tuple(sorted(w for _, _, w in t)) for t in msts}
    assert len(weight_multisets) == 1

    # (b) |E| <= floor(n^2 / 4) para todo bipartido com n >= 4
    for n in range(4, 15):
        max_bip = max(a * (n - a) for a in range(n + 1))
        assert max_bip == (n * n) // 4

    # (c) Contraexemplo mínimo n = 2: (a2, b2) está no único estável, mas nenhum põe o outro em 1.º
    lp2 = {"a1": ["b1", "b2"], "a2": ["b1", "b2"]}
    rp2 = {"b1": ["a1", "a2"], "b2": ["a1", "a2"]}
    stables2 = [
        {"a1": p[0], "a2": p[1]}
        for p in itertools.permutations(["b1", "b2"])
        if not blocking_pairs({"a1": p[0], "a2": p[1]}, lp2, rp2)
    ]
    assert stables2 == [{"a1": "b1", "a2": "b2"}]
    assert lp2["a2"][0] != "b2" and rp2["b2"][0] != "a2"

    # (d) Contraexemplo mínimo |V| = 3 para gargalos não crescentes em Edmonds-Karp
    cap_ek = {"s": {"t": 1, "a": 5}, "a": {"t": 5}}
    f_ek, _, _, paths_ek = edmonds_karp(cap_ek, "s", "t")
    assert f_ek == 6
    assert [bn for _, bn, _ in paths_ek] == [1, 5]
    assert paths_ek[0][1] < paths_ek[1][1]


def verify_p13() -> float:
    """P13: Teorema de König, defeito de Hall, matriz 5x5 (nu = tau = 4) e fronteira K_3."""
    b_mat = [
        [1, 1, 1, 0, 1],  # r1: c1, c2, c3, c5
        [1, 0, 1, 1, 1],  # r2: c1, c3, c4, c5
        [0, 1, 0, 1, 0],  # r3: c2, c4
        [0, 1, 0, 1, 0],  # r4: c2, c4
        [0, 1, 0, 1, 0],  # r5: c2, c4
    ]
    edges_b = [
        (f"r{i + 1}", f"c{j + 1}")
        for i in range(5)
        for j in range(5)
        if b_mat[i][j] == 1
    ]
    assert len(edges_b) == 14
    # Graus de linhas e colunas todos >= 2
    row_degs = [sum(row) for row in b_mat]
    col_degs = [sum(b_mat[i][j] for i in range(5)) for j in range(5)]
    assert row_degs == [4, 4, 2, 2, 2]
    assert col_degs == [2, 4, 2, 4, 2]
    assert sum(row_degs) == sum(col_degs) == 14

    # Rede de fluxo bipartida
    big_m = 6
    cap13: dict[str, dict[str, int]] = {"s": {f"r{i}": 1 for i in range(1, 6)}, "t": {}}
    for i in range(1, 6):
        cap13[f"r{i}"] = {f"c{j}": big_m for j in range(1, 6) if b_mat[i - 1][j - 1] == 1}
    for j in range(1, 6):
        cap13[f"c{j}"] = {"t": 1}

    nu, cut_s, cut_t, _ = edmonds_karp(cap13, "s", "t")
    assert nu == 4
    left = {f"r{i}" for i in range(1, 6)}
    right = {f"c{j}" for j in range(1, 6)}
    cover = (left & cut_t) | (right & cut_s)
    assert cover == {"r1", "r2", "c2", "c4"} and len(cover) == 4
    # Verificar que C* cobre todas as 14 arestas
    assert all((u in cover) or (v in cover) for u, v in edges_b)
    # Testemunha de Hall A = L & S = {r3, r4, r5}, N(A) = {c2, c4}, déficit = 1
    witness_a = left & cut_s
    assert witness_a == {"r3", "r4", "r5"}
    n_a = {v for u, v in edges_b if u in witness_a}
    assert n_a == {"c2", "c4"} and len(witness_a) - len(n_a) == 1

    # Busca exaustiva da menor cobertura por vértices em B
    all_v = sorted(left | right)
    min_cov = None
    for k in range(1, 6):
        for comb in itertools.combinations(all_v, k):
            cset = set(comb)
            if all((u in cset) or (v in cset) for u, v in edges_b):
                min_cov = k
                break
        if min_cov is not None:
            break
    assert min_cov == 4 == nu

    # (d) Menor grafo simples com nu(G) < tau(G) é K_3 (v = 3: nu = 1, tau = 2)
    min_non_konig = None
    for n in range(1, 5):
        all_e = list(itertools.combinations(range(n), 2))
        for m in range(1, len(all_e) + 1):
            for edges in itertools.combinations(all_e, m):
                elist = list(edges)
                # nu(G)
                best_m = 0
                for r in range(1, n // 2 + 1):
                    for mc in itertools.combinations(elist, r):
                        verts = [x for e in mc for x in e]
                        if len(verts) == len(set(verts)):
                            best_m = r
                            break
                # tau(G)
                best_c = n
                for r in range(1, n + 1):
                    found_c = False
                    for cc in itertools.combinations(range(n), r):
                        cset = set(cc)
                        if all(u in cset or v in cset for u, v in elist):
                            best_c = r
                            found_c = True
                            break
                    if found_c:
                        break
                assert best_m <= best_c <= 2 * best_m
                if best_m < best_c:
                    min_non_konig = (n, m, best_m, best_c)
                    break
            if min_non_konig is not None:
                break
        if min_non_konig is not None:
            break
    assert min_non_konig == (3, 3, 1, 2)

    # Traps para expected = 4:
    # 5 (achou que grau >= 2 implica perfeito), 3 (subestimou nu), 2 (|N(A)| ou linhas na cobertura), 1 (déficit de Hall)
    assert len(left) == 5
    assert len(witness_a) == 3
    assert len(n_a) == 2
    assert len(witness_a) - len(n_a) == 1

    return float(nu)


def verify_p14() -> None:
    """P14: Teorema de Coloração de Arestas de König em bipartidos, instância 4x4 -> Q_3 e fronteira ímpar."""
    # (c) G_0 em L = {a1..a4}, R = {b1..b4}: Q_3 sem {(a1,b4), (a4,b1)} -> 10 arestas, Delta = 3
    q3_edges = {(f"a{i}", f"b{j}") for i in range(1, 5) for j in range(1, 5) if i != j}
    g0_edges = q3_edges - {("a1", "b4"), ("a4", "b1")}
    assert len(g0_edges) == 10
    deg_l = {f"a{i}": sum(1 for u, _ in g0_edges if u == f"a{i}") for i in range(1, 5)}
    deg_r = {f"b{j}": sum(1 for _, v in g0_edges if v == f"b{j}") for j in range(1, 5)}
    assert deg_l == {"a1": 2, "a2": 3, "a3": 3, "a4": 2}
    assert deg_r == {"b1": 2, "b2": 3, "b3": 3, "b4": 2}
    assert max(max(deg_l.values()), max(deg_r.values())) == 3

    # Ambas as regularizações possíveis de G_0 com 2 arestas fictícias produzem grafo simples 3-regular =~ Q_3
    reg1 = g0_edges | {("a1", "b4"), ("a4", "b1")}
    reg2 = g0_edges | {("a1", "b1"), ("a4", "b4")}
    for reg in (reg1, reg2):
        assert len(reg) == 12
        for i in range(1, 5):
            assert sum(1 for u, _ in reg if u == f"a{i}") == 3
            assert sum(1 for _, v in reg if v == f"b{i}") == 3
        # Complemento em K_{4,4} é exatamente um emparelhamento perfeito (4 arestas disjuntas)
        comp = {(f"a{i}", f"b{j}") for i in range(1, 5) for j in range(1, 5)} - reg
        assert len(comp) == 4
        assert len({u for u, _ in comp}) == 4 and len({v for _, v in comp}) == 4

    # Decomposição de reg1 (= Q_3) em 3 emparelhamentos perfeitos disjuntos
    m1 = {("a1", "b2"), ("a2", "b3"), ("a3", "b4"), ("a4", "b1")}
    m2 = {("a1", "b3"), ("a2", "b4"), ("a3", "b1"), ("a4", "b2")}
    m3 = {("a1", "b4"), ("a2", "b1"), ("a3", "b2"), ("a4", "b3")}
    assert m1.isdisjoint(m2) and m1.isdisjoint(m3) and m2.isdisjoint(m3)
    assert m1 | m2 | m3 == reg1
    for m in (m1, m2, m3):
        assert len({u for u, _ in m}) == 4 and len({v for _, v in m}) == 4
    # Removendo as 2 fictícias, restam 3 pulsos válidos cobrindo todas as 10 arestas de G_0
    p1 = m1 & g0_edges
    p2 = m2 & g0_edges
    p3 = m3 & g0_edges
    assert len(p1) == 3 and len(p2) == 4 and len(p3) == 3
    assert p1 | p2 | p3 == g0_edges

    # Planaridade de Q_3: v = 8, e = 12 = 2*8 - 4, f = 6
    assert 2 - 8 + 12 == 6 and 12 == 2 * 8 - 4

    # (d) Fronteira: todo d-regular com n = 2m + 1 ímpar (d >= 2 par) tem d*m < d*(2m+1)/2
    for m in range(1, 10):
        n = 2 * m + 1
        for d in range(2, n, 2):
            edges_cnt = (d * n) // 2
            assert d * m < edges_cnt


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-05.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
        "pratica-parte-05-p01": p01_val,
        "pratica-parte-05-p03": p03_val,
        "pratica-parte-05-p07": p07_val,
        "pratica-parte-05-p08": p08_val,
        "pratica-parte-05-p11": p11_val,
        "pratica-parte-05-p13": p13_val,
    })
    print("pratica_parte_05_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
