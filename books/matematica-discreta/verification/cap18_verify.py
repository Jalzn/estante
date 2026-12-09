from __future__ import annotations

from collections import deque
import itertools
import json
import os
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


def bipartite_bfs(adj: Dict[int, List[int]]) -> Tuple[bool, Dict[int, int]]:
    """2-coloracao por paridade BFS; devolve False se existir aresta intracamada."""
    color: Dict[int, int] = {}
    for start in adj:
        if start in color:
            continue
        color[start] = 0
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in color:
                    color[w] = 1 - color[u]
                    q.append(w)
                elif color[w] == color[u]:
                    return False, color
    return True, color


def is_proper_coloring(adj: Dict[int, Iterable[int]], coloring: Dict[int, int]) -> bool:
    """Confere se nenhum par adjacente recebe a mesma cor."""
    for u, nbrs in adj.items():
        if u not in coloring:
            return False
        for w in nbrs:
            if coloring[u] == coloring[w]:
                return False
    return True


def greedy_color_in_order(adj: Dict[int, Iterable[int]], order: Sequence[int]) -> Dict[int, int]:
    """Coloracao gulosa na ordem especificada."""
    colors: Dict[int, int] = {}
    for v in order:
        used = {colors[w] for w in adj[v] if w in colors}
        c = 1
        while c in used:
            c += 1
        colors[v] = c
    return colors


def greedy_degeneracy_color(adj: Dict[int, List[int]]) -> Dict[int, int]:
    """Coloracao gulosa em ordem de menor grau (degenerescencia)."""
    rem: Dict[int, Set[int]] = {u: set(nb) for u, nb in adj.items()}
    order: List[int] = []
    while rem:
        v = min(rem, key=lambda u: (len(rem[u]), u))
        order.append(v)
        for w in rem.pop(v):
            rem[w].discard(v)
    return greedy_color_in_order(adj, list(reversed(order)))


def clique_number(adj: Dict[int, List[int]]) -> int:
    """Calcula omega(G) por busca exaustiva em grafos pequenos."""
    verts = list(adj.keys())
    adj_sets = {u: set(nb) for u, nb in adj.items()}
    best = 0
    for r in range(1, len(verts) + 1):
        found = False
        for sub in itertools.combinations(verts, r):
            if all(v in adj_sets[u] for i, u in enumerate(sub) for v in sub[i + 1 :]):
                found = True
                break
        if found:
            best = r
        else:
            break
    return best


def is_k_colorable(adj: Dict[int, List[int]], k: int) -> bool:
    """Decide se G admite k-coloracao propria por backtracking em grafos pequenos."""
    verts = sorted(adj.keys(), key=lambda u: -len(adj[u]))
    colors: Dict[int, int] = {}

    def backtrack(idx: int) -> bool:
        if idx == len(verts):
            return True
        u = verts[idx]
        used = {colors[w] for w in adj[u] if w in colors}
        for c in range(1, k + 1):
            if c not in used:
                colors[u] = c
                if backtrack(idx + 1):
                    return True
                del colors[u]
        return False

    return backtrack(0)


def chromatic_number(adj: Dict[int, List[int]]) -> int:
    """Retorna o numero cromatico exato chi(G) para grafos pequenos."""
    if not adj:
        return 0
    for k in range(1, len(adj) + 1):
        if is_k_colorable(adj, k):
            return k
    return len(adj)


def hall_witness(left: Sequence[str], adj: Dict[str, Set[str]]) -> Optional[Tuple[str, ...]]:
    """Devolve o menor subconjunto S de L violando |N(S)| >= |S|, ou None."""
    for r in range(1, len(left) + 1):
        for sub in itertools.combinations(left, r):
            nbrs: Set[str] = set()
            for u in sub:
                nbrs |= adj[u]
            if len(nbrs) < r:
                return sub
    return None


def max_bipartite_matching(left: Sequence[str], adj: Dict[str, Set[str]]) -> Dict[str, str]:
    """Emparelhamento maximo exato em grafo bipartido via caminhos aumentantes."""
    match_r: Dict[str, str] = {}

    def dfs(u: str, seen: Set[str]) -> bool:
        for v in sorted(adj[u]):
            if v in seen:
                continue
            seen.add(v)
            if v not in match_r or dfs(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    for u in left:
        dfs(u, set())
    return {u: v for v, u in match_r.items()}


def gale_shapley(
    l_prefs: Dict[str, List[str]], r_prefs: Dict[str, List[str]]
) -> Dict[str, str]:
    """Algoritmo de Aceitacao Diferida com L propondo."""
    rank = {r: {a: i for i, a in enumerate(lst)} for r, lst in r_prefs.items()}
    free: deque[str] = deque(l_prefs)
    idx = {a: 0 for a in l_prefs}
    held: Dict[str, str] = {}
    while free:
        a = free.popleft()
        b = l_prefs[a][idx[a]]
        idx[a] += 1
        if b not in held:
            held[b] = a
        elif rank[b][a] < rank[b][held[b]]:
            free.append(held[b])
            held[b] = a
        else:
            free.append(a)
    return {a: b for b, a in held.items()}


def gale_shapley_synchronous(
    l_prefs: Dict[str, List[str]], r_prefs: Dict[str, List[str]]
) -> Tuple[Dict[str, str], int, int]:
    """Execucao em rodadas sincronas; retorna (emparelhamento, rodadas, total_propostas)."""
    rank = {r: {a: i for i, a in enumerate(lst)} for r, lst in r_prefs.items()}
    free_set: Set[str] = set(l_prefs.keys())
    idx = {a: 0 for a in l_prefs}
    held: Dict[str, str] = {}
    rounds = 0
    proposals = 0

    while free_set:
        rounds += 1
        inbox: Dict[str, List[str]] = {}
        for a in sorted(free_set):
            b = l_prefs[a][idx[a]]
            idx[a] += 1
            proposals += 1
            inbox.setdefault(b, []).append(a)
        free_set.clear()
        for b, offers in inbox.items():
            candidates = list(offers)
            if b in held:
                candidates.append(held[b])
            best = min(candidates, key=lambda a: rank[b][a])
            held[b] = best
            for a in candidates:
                if a != best:
                    free_set.add(a)

    return {a: b for b, a in held.items()}, rounds, proposals


def blocking_pairs(
    match: Dict[str, str],
    l_prefs: Dict[str, List[str]],
    r_prefs: Dict[str, List[str]],
) -> List[Tuple[str, str]]:
    """Lista todos os pares bloqueantes de um emparelhamento perfeito."""
    inv = {b: a for a, b in match.items()}
    return [
        (a, b)
        for a in l_prefs
        for b in r_prefs
        if l_prefs[a].index(b) < l_prefs[a].index(match[a])
        and r_prefs[b].index(a) < r_prefs[b].index(inv[b])
    ]


def all_stable_matchings(
    l_prefs: Dict[str, List[str]], r_prefs: Dict[str, List[str]]
) -> List[Dict[str, str]]:
    """Enumera todos os emparelhamentos estaveis em instancias pequenas."""
    left = list(l_prefs.keys())
    right = list(r_prefs.keys())
    out: List[Dict[str, str]] = []
    for perm in itertools.permutations(right):
        m = dict(zip(left, perm))
        if not blocking_pairs(m, l_prefs, r_prefs):
            out.append(m)
    return out


def verify_prose_and_pitfalls() -> None:
    """Confirma contas da prosa, armadilha da coroa, Kempe, Hall regular e checkpoint 2."""
    # C5: omega=2, chi=3, Delta+1=3
    c5 = {i: [(i - 1) % 5, (i + 1) % 5] for i in range(5)}
    assert clique_number(c5) == 2
    assert chromatic_number(c5) == 3
    assert max(len(nb) for nb in c5.values()) + 1 == 3
    assert not bipartite_bfs(c5)[0]

    # K_n: omega = chi = Delta + 1 = n
    for n in (3, 4, 5):
        kn = {i: [j for j in range(n) if j != i] for i in range(n)}
        assert clique_number(kn) == chromatic_number(kn) == n

    # Grafo coroa K_{n,n} - M: bipartido (chi=2), mas guloso alternado usa n cores
    for n in (4, 5):
        # a_i = 2*i, b_i = 2*i + 1
        crown: Dict[int, List[int]] = {v: [] for v in range(2 * n)}
        for i in range(n):
            for j in range(n):
                if i != j:
                    crown[2 * i].append(2 * j + 1)
                    crown[2 * j + 1].append(2 * i)
        ok_bip, bip_col = bipartite_bfs(crown)
        assert ok_bip and is_proper_coloring(crown, bip_col)
        alt_order = list(range(2 * n))  # a_0, b_0, a_1, b_1, ...
        g_col = greedy_color_in_order(crown, alt_order)
        assert is_proper_coloring(crown, g_col)
        assert max(g_col.values()) == n

    # Grafo bipartido k-regular (Q_3, 3-regular com |L|=|R|=4) satisfaz Hall e tem emparelhamento perfeito
    q3_l = ["000", "011", "101", "110"]
    q3_r = ["001", "010", "100", "111"]
    q3_adj: Dict[str, Set[str]] = {
        u: {v for v in q3_r if sum(a != b for a, b in zip(u, v)) == 1}
        for u in q3_l
    }
    assert all(len(nb) == 3 for nb in q3_adj.values())
    assert hall_witness(q3_l, q3_adj) is None
    assert len(max_bipartite_matching(q3_l, q3_adj)) == 4

    # Checkpoint 2 (cap18-chk-hall-graus): |L|=4, |R|=6, deg(l)=3, deg(r)=2 (incidencia de K_4)
    k4_l = ["l1", "l2", "l3", "l4"]
    pairs = list(itertools.combinations(k4_l, 2))
    assert len(pairs) == 6
    inc_adj: Dict[str, Set[str]] = {u: set() for u in k4_l}
    for idx, (u, v) in enumerate(pairs):
        r_name = f"r{idx + 1}"
        inc_adj[u].add(r_name)
        inc_adj[v].add(r_name)
    assert all(len(nb) == 3 for nb in inc_adj.values())
    assert hall_witness(k4_l, inc_adj) is None
    assert len(max_bipartite_matching(k4_l, inc_adj)) == 4

    # Exemplo 2x2 de par bloqueante na prosa
    lp2 = {"a1": ["b1", "b2"], "a2": ["b1", "b2"]}
    rp2 = {"b1": ["a1", "a2"], "b2": ["a1", "a2"]}
    assert blocking_pairs({"a1": "b2", "a2": "b1"}, lp2, rp2) == [("a1", "b1")]
    assert blocking_pairs({"a1": "b1", "a2": "b2"}, lp2, rp2) == []


def verify_chk_cromatico_graus() -> float:
    """Checkpoint 1: roda planar W_5 tem chi(W_5) = 4, omega(W_5) = 3, Delta+1 = 6."""
    w5: Dict[int, List[int]] = {0: [1, 2, 3, 4, 5]}
    for i in range(1, 6):
        w5[i] = [0, (i % 5) + 1, ((i - 2) % 5) + 1]
    assert len(w5) == 6
    assert clique_number(w5) == 3
    assert max(len(nb) for nb in w5.values()) + 1 == 6
    chi = chromatic_number(w5)
    assert chi == 4
    assert not is_k_colorable(w5, 3)
    # Traps: 3 = omega, 6 = Delta + 1, 5 = teto planar
    assert clique_number(w5) == 3
    assert max(len(nb) for nb in w5.values()) + 1 == 6
    return float(chi)


def verify_we_hall_testemunha() -> None:
    """Exemplo 18.1: testemunha S = {t1,t2,t3,t4} e emparelhamento apos adicionar {t4,s4}."""
    left = ["t1", "t2", "t3", "t4", "t5"]
    adj: Dict[str, Set[str]] = {
        "t1": {"s1", "s2"},
        "t2": {"s2", "s3"},
        "t3": {"s1", "s3"},
        "t4": {"s1", "s2", "s3"},
        "t5": {"s4", "s5"},
    }
    assert [len(adj[t]) for t in left] == [2, 2, 2, 3, 2]
    assert len(set().union(*adj.values())) == 5
    witness = hall_witness(left, adj)
    assert witness == ("t1", "t2", "t3", "t4")
    assert len(max_bipartite_matching(left, adj)) == 4

    # Apos adicionar {t4, s4}
    adj_fixed = {k: set(v) for k, v in adj.items()}
    adj_fixed["t4"].add("s4")
    assert hall_witness(left, adj_fixed) is None
    explicit = {"t1": "s1", "t2": "s2", "t3": "s3", "t4": "s4", "t5": "s5"}
    assert len(set(explicit.values())) == 5
    assert all(explicit[t] in adj_fixed[t] for t in left)


def verify_we_gale_shapley_3x3() -> None:
    """Exemplo 18.2: Gale-Shapley 3x3 com L propondo vs R propondo."""
    lp = {
        "a1": ["b1", "b2", "b3"],
        "a2": ["b1", "b3", "b2"],
        "a3": ["b2", "b1", "b3"],
    }
    rp = {
        "b1": ["a3", "a1", "a2"],
        "b2": ["a1", "a2", "a3"],
        "b3": ["a2", "a3", "a1"],
    }
    m_l, rounds_l, props_l = gale_shapley_synchronous(lp, rp)
    assert m_l == {"a1": "b1", "a2": "b3", "a3": "b2"}
    assert rounds_l == 2 and props_l == 4
    assert m_l == gale_shapley(lp, rp)
    assert blocking_pairs(m_l, lp, rp) == []

    m_r_inv, rounds_r, props_r = gale_shapley_synchronous(rp, lp)
    m_r = {a: b for b, a in m_r_inv.items()}
    assert m_r == {"a1": "b2", "a2": "b3", "a3": "b1"}
    assert rounds_r == 1 and props_r == 3
    assert blocking_pairs(m_r, lp, rp) == []
    assert m_l != m_r

    # Confere todos os emparelhamentos estaveis: apenas M_L e M_R, ambos contendo (a2, b3)
    stables = all_stable_matchings(lp, rp)
    assert len(stables) == 2
    assert m_l in stables and m_r in stables
    assert all(m["a2"] == "b3" for m in stables)


def verify_codewalk() -> None:
    """Espelho do codewalk cap18-code-coloracao-hall-gs."""
    c5 = {i: [(i - 1) % 5, (i + 1) % 5] for i in range(5)}
    assert not bipartite_bfs(c5)[0]
    w5 = {0: [1, 2, 3, 4, 5], **{i: [0, (i % 5) + 1, ((i - 2) % 5) + 1] for i in range(1, 6)}}
    col_w5 = greedy_degeneracy_color(w5)
    assert is_proper_coloring(w5, col_w5) and max(col_w5.values()) == 4
    hall_ex = {
        "t1": {"s1", "s2"},
        "t2": {"s2", "s3"},
        "t3": {"s1", "s3"},
        "t4": {"s1", "s2", "s3"},
        "t5": {"s4", "s5"},
    }
    assert hall_witness(["t1", "t2", "t3", "t4", "t5"], hall_ex) == ("t1", "t2", "t3", "t4")
    lp = {"a1": ["b1", "b2", "b3"], "a2": ["b1", "b3", "b2"], "a3": ["b2", "b1", "b3"]}
    rp = {"b1": ["a3", "a1", "a2"], "b2": ["a1", "a2", "a3"], "b3": ["a2", "a3", "a1"]}
    m_l = gale_shapley(lp, rp)
    assert m_l == {"a1": "b1", "a2": "b3", "a3": "b2"} and blocking_pairs(m_l, lp, rp) == []


def verify_ex_01() -> float:
    """Ex 1: K_{3,4} (chi=2), prisma triangular (chi=3), Petersen (chi=3); soma = 8."""
    # (a) K_{3,4}
    k34: Dict[int, List[int]] = {}
    for u in range(3):
        k34[u] = [3, 4, 5, 6]
    for v in range(3, 7):
        k34[v] = [0, 1, 2]
    assert clique_number(k34) == 2
    assert max(len(nb) for nb in k34.values()) + 1 == 5
    chi_k34 = chromatic_number(k34)
    assert chi_k34 == 2 and bipartite_bfs(k34)[0]

    # (b) Prisma triangular K_3 □ K_2
    prism: Dict[int, List[int]] = {
        0: [1, 2, 3],
        1: [0, 2, 4],
        2: [0, 1, 5],
        3: [4, 5, 0],
        4: [3, 5, 1],
        5: [3, 4, 2],
    }
    assert clique_number(prism) == 3
    assert max(len(nb) for nb in prism.values()) + 1 == 4
    chi_prism = chromatic_number(prism)
    assert chi_prism == 3
    prism_sol = {0: 1, 1: 2, 2: 3, 3: 2, 4: 3, 5: 1}
    assert is_proper_coloring(prism, prism_sol)

    # (c) Grafo de Petersen: externo 0..4 (ciclo), interno 5..9 (estrela passo 2), raios i <-> i+5
    petersen: Dict[int, List[int]] = {}
    for i in range(5):
        petersen[i] = [(i - 1) % 5, (i + 1) % 5, i + 5]
        petersen[i + 5] = [i, ((i - 2) % 5) + 5, ((i + 2) % 5) + 5]
    assert all(len(nb) == 3 for nb in petersen.values())
    assert clique_number(petersen) == 2
    assert not bipartite_bfs(petersen)[0]
    chi_pet = chromatic_number(petersen)
    assert chi_pet == 3
    pet_sol = {0: 1, 1: 2, 2: 1, 3: 2, 4: 3, 5: 2, 6: 3, 7: 3, 8: 1, 9: 1}
    assert is_proper_coloring(petersen, pet_sol)

    total = chi_k34 + chi_prism + chi_pet
    assert total == 8
    # Traps: 9, 7, 13
    assert 2 + 3 + 4 == 9
    assert 2 + 3 + 2 == 7
    assert 5 + 4 + 4 == 13
    return float(total)


def verify_ex_02() -> float:
    """Ex 2: deficiencia maxima delta_max = 2 em S={u1..u5}, emparelhamento maximo = 4."""
    left = ["u1", "u2", "u3", "u4", "u5", "u6"]
    adj: Dict[str, Set[str]] = {
        "u1": {"v1", "v2"},
        "u2": {"v2", "v3"},
        "u3": {"v1", "v3"},
        "u4": {"v1", "v2", "v3"},
        "u5": {"v1", "v2"},
        "u6": {"v4", "v5", "v6"},
    }
    best_def = 0
    best_sets: List[Tuple[str, ...]] = []
    for r in range(1, len(left) + 1):
        for sub in itertools.combinations(left, r):
            nbrs = set().union(*(adj[u] for u in sub))
            d = r - len(nbrs)
            if d > best_def:
                best_def = d
                best_sets = [sub]
            elif d == best_def:
                best_sets.append(sub)
    assert best_def == 2
    assert best_sets == [("u1", "u2", "u3", "u4", "u5")]

    matching = max_bipartite_matching(left, adj)
    assert len(matching) == len(left) - best_def == 4
    explicit = {"u1": "v1", "u2": "v2", "u3": "v3", "u6": "v4"}
    assert len(explicit) == 4 and len(set(explicit.values())) == 4
    assert all(explicit[u] in adj[u] for u in explicit)
    return 4.0


def verify_ex_03() -> float:
    """Ex 3: Gale-Shapley 4x4 -> M_L, 8 rodadas sincronas, 12 propostas individuais."""
    lp = {
        "p1": ["q1", "q2", "q3", "q4"],
        "p2": ["q1", "q2", "q3", "q4"],
        "p3": ["q2", "q1", "q3", "q4"],
        "p4": ["q1", "q3", "q2", "q4"],
    }
    rp = {
        "q1": ["p3", "p2", "p1", "p4"],
        "q2": ["p4", "p1", "p2", "p3"],
        "q3": ["p1", "p2", "p3", "p4"],
        "q4": ["p1", "p2", "p3", "p4"],
    }
    m_sync, rounds, proposals = gale_shapley_synchronous(lp, rp)
    expected_m = {"p1": "q3", "p2": "q4", "p3": "q1", "p4": "q2"}
    assert m_sync == expected_m
    assert m_sync == gale_shapley(lp, rp)
    assert blocking_pairs(m_sync, lp, rp) == []
    assert rounds == 8
    assert proposals == 12
    # Soma das posicoes finais (1-based) = 3 + 4 + 2 + 3 = 12
    rank_sum = sum(lp[p].index(q) + 1 for p, q in m_sync.items())
    assert rank_sum == 12
    # Traps: 8 rodadas, 13 = n^2 - n + 1, 16 = n^2
    assert 4**2 - 4 + 1 == 13
    assert 4**2 == 16
    return float(proposals)


def verify_ex_04() -> None:
    """Ex 4: claim_eval sobre planar sem triangulos, K_{3,2} U K_{2,3} e M_L cap M_R."""
    # (a) Cubo Q_3: planar, sem triangulos, v=8, e=12 <= 2*8 - 4 = 12, delta=3, chi=2 <= 4
    q3: Dict[int, List[int]] = {
        u: [u ^ (1 << b) for b in range(3)] for u in range(8)
    }
    e_q3 = sum(len(nb) for nb in q3.values()) // 2
    assert e_q3 == 12 <= 2 * 8 - 4
    assert clique_number(q3) == 2
    assert chromatic_number(q3) <= 4

    # (b) Contraexemplo K_{3,2} U K_{2,3} (e variante conexa) com delta(G) = 2 e sem emparelhamento perfeito
    left = ["l1", "l2", "l3", "l4", "l5"]
    right = ["r1", "r2", "r3", "r4", "r5"]
    adj_b: Dict[str, Set[str]] = {
        "l1": {"r1", "r2"},
        "l2": {"r1", "r2"},
        "l3": {"r1", "r2"},
        "l4": {"r3", "r4", "r5"},
        "l5": {"r3", "r4", "r5"},
    }
    deg_r = {r: sum(1 for u in left if r in adj_b[u]) for r in right}
    assert all(len(adj_b[u]) >= 2 for u in left)
    assert all(deg_r[r] >= 2 for r in right)
    assert hall_witness(left, adj_b) == ("l1", "l2", "l3")
    assert len(max_bipartite_matching(left, adj_b)) == 4 < 5

    # Variante conexa adicionando {l4, r1}
    adj_conn = {k: set(v) for k, v in adj_b.items()}
    adj_conn["l4"].add("r1")
    assert hall_witness(left, adj_conn) == ("l1", "l2", "l3")
    assert len(max_bipartite_matching(left, adj_conn)) == 4 < 5

    # (c) Instancia 4x4 com multiplos estaveis confirmando M_L cap M_R subseteq M para todo M estavel
    lp_c = {
        "a1": ["b1", "b2", "b3", "b4"],
        "a2": ["b2", "b1", "b4", "b3"],
        "a3": ["b3", "b4", "b1", "b2"],
        "a4": ["b4", "b3", "b2", "b1"],
    }
    rp_c = {
        "b1": ["a2", "a1", "a3", "a4"],
        "b2": ["a1", "a2", "a4", "a3"],
        "b3": ["a3", "a4", "a1", "a2"],
        "b4": ["a4", "a3", "a2", "a1"],
    }
    ml_c = gale_shapley(lp_c, rp_c)
    mr_c = {a: b for b, a in gale_shapley(rp_c, lp_c).items()}
    common = {(a, b) for a, b in ml_c.items() if mr_c[a] == b}
    assert common == {("a3", "b3"), ("a4", "b4")}
    stables_c = all_stable_matchings(lp_c, rp_c)
    assert len(stables_c) >= 2
    for m in stables_c:
        for a, b in common:
            assert m[a] == b


def verify_ex_05() -> float:
    """Ex 5: bipiramide pentagonal (v=7, e=15, f=10, floor(2e/v)=4) e falha de Kempe."""
    # Bipiramide pentagonal: ciclo 0..4 ligado aos polos 5 (N) e 6 (S)
    bipyr: Dict[int, List[int]] = {
        5: [0, 1, 2, 3, 4],
        6: [0, 1, 2, 3, 4],
    }
    for i in range(5):
        bipyr[i] = [(i - 1) % 5, (i + 1) % 5, 5, 6]

    v = len(bipyr)
    deg_sum = sum(len(nb) for nb in bipyr.values())
    e = deg_sum // 2
    f = 2 - v + e
    assert v == 7 and e == 15 and f == 10
    assert e == 3 * v - 6
    assert deg_sum == 30
    assert sorted(len(nb) for nb in bipyr.values()) == [4, 4, 4, 4, 4, 5, 5]
    floor_avg = (2 * e) // v
    assert floor_avg == 4
    assert min(len(nb) for nb in bipyr.values()) == 4

    # 4-coloracao explicita mencionada no sanity_check
    col = {0: 1, 1: 2, 2: 1, 3: 2, 4: 3, 5: 4, 6: 4}
    assert is_proper_coloring(bipyr, col)
    assert chromatic_number(bipyr) == 4
    return float(floor_avg)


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
    chk_w5 = verify_chk_cromatico_graus()
    verify_we_hall_testemunha()
    verify_we_gale_shapley_3x3()
    verify_codewalk()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap18-chk-cromatico-graus": chk_w5,
        "cap18-ex-01": ex01,
        "cap18-ex-02": ex02,
        "cap18-ex-03": ex03,
        "cap18-ex-05": ex05,
    })
    print("cap18_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
