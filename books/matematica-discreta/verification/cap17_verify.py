from __future__ import annotations

import heapq
import json
import math
import os
from typing import Dict, List, Sequence, Set, Tuple

Edge = Tuple[int, str, str]  # (peso, u, v)


class UnionFind:
    """Estrutura Union-Find com compressao de caminho e uniao por posto."""

    def __init__(self, vertices: Sequence[str]) -> None:
        self.parent: Dict[str, str] = {v: v for v in vertices}
        self.rank: Dict[str, int] = {v: 0 for v in vertices}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def kruskal_mst(
    vertices: Sequence[str], edges: Sequence[Edge]
) -> Tuple[int, List[Edge]]:
    """Retorna (peso_total, arestas_agm) pelo Algoritmo de Kruskal."""
    uf = UnionFind(vertices)
    mst: List[Edge] = []
    total = 0
    for w, u, v in sorted(edges):
        if uf.union(u, v):
            mst.append((w, u, v))
            total += w
            if len(mst) == len(vertices) - 1:
                break
    assert len(mst) == len(vertices) - 1, "Grafo desconexo."
    return total, mst


def prim_mst(
    vertices: Sequence[str], edges: Sequence[Edge], start: str
) -> Tuple[int, List[Edge]]:
    """Retorna (peso_total, arestas_agm) pelo Algoritmo de Prim com heapq."""
    adj: Dict[str, List[Tuple[int, str]]] = {v: [] for v in vertices}
    for w, u, v in edges:
        adj[u].append((w, v))
        adj[v].append((w, u))
    visited: Set[str] = {start}
    heap: List[Edge] = [(w, start, nxt) for w, nxt in adj[start]]
    heapq.heapify(heap)
    mst: List[Edge] = []
    total = 0
    while heap and len(visited) < len(vertices):
        w, u, v = heapq.heappop(heap)
        if v in visited:
            continue
        visited.add(v)
        mst.append((w, u, v))
        total += w
        for nw, nxt in adj[v]:
            if nxt not in visited:
                heapq.heappush(heap, (nw, v, nxt))
    assert len(mst) == len(vertices) - 1, "Grafo desconexo."
    return total, mst


def all_minimum_spanning_trees(
    vertices: Sequence[str], edges: Sequence[Edge]
) -> Tuple[int, List[Tuple[Edge, ...]]]:
    """Enumera todas as AGMs de um grafo pequeno por forca bruta."""
    import itertools

    n = len(vertices)
    best_weight: int | None = None
    best_trees: List[Tuple[Edge, ...]] = []
    for subset in itertools.combinations(edges, n - 1):
        uf = UnionFind(vertices)
        ok = True
        for _, u, v in subset:
            if not uf.union(u, v):
                ok = False
                break
        if not ok:
            continue
        roots = {uf.find(v) for v in vertices}
        if len(roots) != 1:
            continue
        weight = sum(w for w, _, _ in subset)
        if best_weight is None or weight < best_weight:
            best_weight = weight
            best_trees = [subset]
        elif weight == best_weight:
            best_trees.append(subset)
    assert best_weight is not None
    return best_weight, best_trees


def planar_edge_bounds(v: int, e: int, triangle_free: bool = False) -> Tuple[bool, int]:
    """Verifica a cota necessaria de arestas para grafos planares simples (v >= 3)."""
    assert v >= 3
    limit = (2 * v - 4) if triangle_free else (3 * v - 6)
    return (e <= limit), limit


def verify_prose_tables_and_pitfalls() -> None:
    """Confirma contas da prosa, tabela dos solidos platonicos e pitfalls."""
    # Casos extremos de caracterizacao de arvores: K_3 U K_1 tem v=4, e=3 mas desconexo
    v_cex, e_cex = 4, 3
    assert e_cex == v_cex - 1

    # Tabela dos 5 solidos platonicos: (nome, d, k, v, e, f)
    platonics = [
        ("Tetraedro", 3, 3, 4, 6, 4),
        ("Cubo", 3, 4, 8, 12, 6),
        ("Octaedro", 4, 3, 6, 12, 8),
        ("Dodecaedro", 3, 5, 20, 30, 12),
        ("Icosaedro", 5, 3, 12, 30, 20),
    ]
    found_pairs: List[Tuple[int, int]] = []
    for d in range(3, 10):
        for k in range(3, 10):
            if 2 * d + 2 * k > d * k:
                found_pairs.append((d, k))
    assert found_pairs == [(3, 3), (3, 4), (3, 5), (4, 3), (5, 3)]

    for _, d, k, v, e, f in platonics:
        assert d * v == 2 * e
        assert k * f == 2 * e
        assert v - e + f == 2
        assert e <= 3 * v - 6

    # Nao planaridade de K_5 e K_{3,3}
    ok_k5, lim_k5 = planar_edge_bounds(5, math.comb(5, 2), triangle_free=False)
    assert (not ok_k5) and lim_k5 == 9 and math.comb(5, 2) == 10

    ok_k33_gen, lim_k33_gen = planar_edge_bounds(6, 9, triangle_free=False)
    ok_k33_tf, lim_k33_tf = planar_edge_bounds(6, 9, triangle_free=True)
    assert ok_k33_gen and lim_k33_gen == 12  # armadilha: passa em 3v - 6!
    assert (not ok_k33_tf) and lim_k33_tf == 8  # falha em 2v - 4!

    # Pitfalls: K_3 (3 - 3 + 2 = 2) e K_3 U K_3 (v=6, e=6, f=3 -> 6 - 6 + 3 = 3 = 1 + 2)
    assert 3 - 3 + 2 == 2
    assert 6 - 6 + 3 == 1 + 2


def verify_we_agm_rede() -> None:
    """Exemplo 17.1: rede de 6 centros de dados (pesos distintos vs. empate)."""
    vertices = ["A", "B", "C", "D", "E", "F"]
    edges: List[Edge] = [
        (4, "A", "B"),
        (2, "A", "C"),
        (5, "B", "C"),
        (10, "B", "D"),
        (3, "C", "D"),
        (8, "C", "E"),
        (1, "D", "E"),
        (7, "D", "F"),
        (6, "E", "F"),
    ]
    w_k, mst_k = kruskal_mst(vertices, edges)
    w_p, mst_p = prim_mst(vertices, edges, "A")
    assert w_k == w_p == 16
    assert len(mst_k) == len(mst_p) == 5

    # Conferir conjunto exato de arestas e unicidade
    norm_k = {tuple(sorted((u, v))) for _, u, v in mst_k}
    norm_p = {tuple(sorted((u, v))) for _, u, v in mst_p}
    expected_set = {("D", "E"), ("A", "C"), ("C", "D"), ("A", "B"), ("E", "F")}
    assert norm_k == norm_p == expected_set

    best_w, best_trees = all_minimum_spanning_trees(vertices, edges)
    assert best_w == 16 and len(best_trees) == 1

    # Variante com empate: (D, F) cai de 7 para 6
    edges_tie: List[Edge] = [
        (6, "D", "F") if (u, v) == ("D", "F") else (w, u, v)
        for w, u, v in edges
    ]
    best_w_tie, best_trees_tie = all_minimum_spanning_trees(vertices, edges_tie)
    assert best_w_tie == 16 and len(best_trees_tie) == 2


def verify_chk_corte_agm() -> float:
    """Checkpoint 1: somar +3 a toda aresta em grafo conexo com v=8 e AGM=25 -> 46."""
    v = 8
    orig_weight = 25
    delta = 3
    new_weight = orig_weight + (v - 1) * delta
    assert new_weight == 46
    # Traps: 49 (usou v em vez de v-1), 28 (somou +3 uma vez), 43 (usou v-2)
    assert orig_weight + v * delta == 49
    assert orig_weight + delta == 28
    assert orig_weight + (v - 2) * delta == 43
    return float(new_weight)


def verify_we_euler_poliedros() -> None:
    """Exemplo 17.2: classificacao dos 5 platonicos e sistema do dodecaedro."""
    # Para d=3, k=5: 1/e = 1/3 + 1/5 - 1/2 = 1/30 -> e=30, v=20, f=12
    from fractions import Fraction

    inv_e = Fraction(1, 3) + Fraction(1, 5) - Fraction(1, 2)
    assert inv_e == Fraction(1, 30)
    e = int(1 / inv_e)
    v = (2 * e) // 3
    f = (2 * e) // 5
    assert (v, e, f) == (20, 30, 12)
    assert v - e + f == 2


def verify_codewalk() -> None:
    """Espelho do codewalk cap17-code-agm-planaridade."""
    vertices = ["A", "B", "C", "D", "E", "F"]
    edges: List[Edge] = [
        (4, "A", "B"),
        (2, "A", "C"),
        (5, "B", "C"),
        (10, "B", "D"),
        (3, "C", "D"),
        (8, "C", "E"),
        (1, "D", "E"),
        (7, "D", "F"),
        (6, "E", "F"),
    ]
    wk, mk = kruskal_mst(vertices, edges)
    wp, mp = prim_mst(vertices, edges, "A")
    assert wk == wp == 16
    assert len(mk) == len(mp) == len(vertices) - 1
    assert planar_edge_bounds(5, 10, triangle_free=False) == (False, 9)
    assert planar_edge_bounds(6, 9, triangle_free=False) == (True, 12)
    assert planar_edge_bounds(6, 9, triangle_free=True) == (False, 8)


def verify_chk_euler_planar() -> float:
    """Checkpoint 2: grafo planar simples conexo v=10, e=21 -> f=13; nao livre de triangulos."""
    v, e = 10, 21
    f = 2 - v + e
    assert f == 13
    ok_gen, lim_gen = planar_edge_bounds(v, e, triangle_free=False)
    ok_tf, lim_tf = planar_edge_bounds(v, e, triangle_free=True)
    assert ok_gen and lim_gen == 24
    assert (not ok_tf) and lim_tf == 16
    # Traps: 12 (esqueceu face externa), 9 (sinal trocado), 11 (e - v)
    assert f - 1 == 12
    assert e - v - 2 == 9
    assert e - v == 11
    return float(f)


def verify_ex_01() -> float:
    """Ex 1: floresta v=14, c=3 -> e=11; arvore v=10 com graus (4,3,3,2) -> 6 folhas."""
    v_f, c_f = 14, 3
    e_f = v_f - c_f
    assert e_f == 11

    # Arvore com v=10, graus internos 4, 3, 3, 2 e L folhas
    internal_degrees = [4, 3, 3, 2]
    v_t = 10
    e_t = v_t - 1
    leaves = v_t - len(internal_degrees)
    assert leaves == 6
    assert sum(internal_degrees) + leaves * 1 == 2 * e_t == 18
    # Formula geral: L = 2 + sum_{deg >= 3} (deg - 2)
    assert leaves == 2 + sum(d - 2 for d in internal_degrees if d >= 3)

    # Construir arvore concreta com exatamente essa sequencia de graus [4,3,3,2,1,1,1,1,1,1]
    tree_edges = [
        (0, 1), (0, 2), (0, 4), (0, 5),   # deg(0) = 4
        (1, 3), (1, 6),                   # deg(1) = 3
        (2, 7), (2, 8),                   # deg(2) = 3
        (3, 9),                           # deg(3) = 2; folhas: 4,5,6,7,8,9
    ]
    assert len(tree_edges) == 9
    deg: Dict[int, int] = {i: 0 for i in range(10)}
    for u, v in tree_edges:
        deg[u] += 1
        deg[v] += 1
    assert sorted(deg.values(), reverse=True) == [4, 3, 3, 2, 1, 1, 1, 1, 1, 1]

    # Traps para L=6: 5, 7, 4
    return float(leaves)


def verify_ex_02() -> float:
    """Ex 2: AGM de 7 servidores (Kruskal e Prim = 25; perturbacao (S6,S7) +5 -> 26)."""
    vertices = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
    edges: List[Edge] = [
        (3, "S1", "S2"),
        (6, "S1", "S3"),
        (2, "S2", "S3"),
        (5, "S2", "S4"),
        (8, "S3", "S4"),
        (4, "S3", "S5"),
        (9, "S4", "S5"),
        (7, "S4", "S6"),
        (1, "S5", "S6"),
        (11, "S5", "S7"),
        (10, "S6", "S7"),
    ]
    assert len(edges) == 11
    wk, mk = kruskal_mst(vertices, edges)
    wp, mp = prim_mst(vertices, edges, "S1")
    assert wk == wp == 25
    assert len(mk) == len(mp) == 6
    expected_edges = {
        ("S5", "S6"),
        ("S2", "S3"),
        ("S1", "S2"),
        ("S3", "S5"),
        ("S2", "S4"),
        ("S6", "S7"),
    }
    assert {tuple(sorted((u, v))) for _, u, v in mk} == expected_edges
    assert {tuple(sorted((u, v))) for _, u, v in mp} == expected_edges

    # Perturbacao: (S6, S7) sobe de 10 para 15 -> entra (S5, S7) de peso 11
    edges_pert = [
        (15, "S6", "S7") if (u, v) == ("S6", "S7") else (w, u, v)
        for w, u, v in edges
    ]
    wk2, mk2 = kruskal_mst(vertices, edges_pert)
    assert wk2 == 26
    assert ("S5", "S7") in {tuple(sorted((u, v))) for _, u, v in mk2}

    # Traps: 26 (peso apos perturbacao), 27 (incluiu (S4,S6) no lugar de (S2,S4)), 30 (25+5 sem trocar)
    assert 25 - 5 + 7 == 27
    assert 25 + 5 == 30
    return float(wk)


def verify_ex_03() -> float:
    """Ex 3: cuboctaedro (planar simples conexo 4-regular com v=12 -> e=24, f=14, f3=8, f4=6)."""
    v = 12
    e = (4 * v) // 2
    f = 2 - v + e
    assert (e, f) == (24, 14)

    # Sistema: f3 + f4 = 14 e 3*f3 + 4*f4 = 2*e = 48
    f4 = 2 * e - 3 * f
    f3 = f - f4
    assert (f3, f4) == (8, 6)
    assert f3 + f4 == f and 3 * f3 + 4 * f4 == 2 * e

    # Realizacao explicita do grafo do cuboctaedro (12 vertices de coordenadas perm(+-1, +-1, 0))
    verts: List[Tuple[int, int, int]] = []
    for axis in range(3):
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                coords = [0, 0, 0]
                others = [i for i in range(3) if i != axis]
                coords[others[0]] = s1
                coords[others[1]] = s2
                verts.append((coords[0], coords[1], coords[2]))
    assert len(verts) == 12
    adj_count = 0
    for i in range(12):
        deg_i = 0
        for j in range(12):
            if i != j:
                dist2 = sum((verts[i][k] - verts[j][k]) ** 2 for k in range(3))
                if dist2 == 2:
                    deg_i += 1
        assert deg_i == 4
        adj_count += deg_i
    assert adj_count // 2 == 24

    # Traps: 6 (trocou f3 por f4), 14 (total de faces), 4 (esqueceu face externa f=13 -> f4=9, f3=4)
    assert 48 - 3 * 13 == 9 and 13 - 9 == 4
    return float(f3)


def verify_ex_04() -> None:
    """Ex 4: claim_eval sobre unicidade da AGM, propriedade do ciclo e contraexemplo e <= 2v - 4."""
    # (a) e (b): testar em grafo com pesos distintos que a aresta maxima de cada ciclo nao entra na AGM
    verts = ["A", "B", "C", "D"]
    edges: List[Edge] = [
        (1, "A", "B"),
        (2, "B", "C"),
        (3, "C", "D"),
        (4, "D", "A"),
        (5, "A", "C"),
    ]
    w, trees = all_minimum_spanning_trees(verts, edges)
    assert w == 6 and len(trees) == 1
    mst_edges = {tuple(sorted((u, v))) for _, u, v in trees[0]}
    assert ("A", "C") not in mst_edges  # maxima no ciclo A-B-C-A
    assert ("A", "D") not in mst_edges  # maxima no ciclo A-B-C-D-A

    # (c) Contraexemplo minimo: K_5 + 4 folhas pendentes -> v=9, e=14, 2v - 4 = 14, nao planar!
    v_cex = 5 + 4
    e_cex = math.comb(5, 2) + 4
    assert (v_cex, e_cex) == (9, 14)
    assert e_cex <= 2 * v_cex - 4  # 14 <= 14!
    assert math.comb(5, 2) > 3 * 5 - 6  # contem K_5 -> nao planar


def verify_ex_05() -> float:
    """Ex 5: auditoria de inducao em arvores, Euler em Q_3 U Q_3 (f=11) e antiprisma pentagonal."""
    # (2) Q_3 U Q_3: c=2 componentes, v=16, e=24 -> f = 1 + c - v + e = 1 + 2 - 16 + 24 = 11
    v_q, e_q, c_q = 16, 24, 2
    f_q = 1 + c_q - v_q + e_q
    assert f_q == 11
    # Conferir: cada cubo tem 5 faces internas + 1 externa compartilhada -> 5 + 5 + 1 = 11
    assert 5 + 5 + 1 == 11

    # (3) Antiprisma pentagonal: v=10, 4-regular, e=20 <= 3(10)-6 = 24, f=12 (planar simples conexo!)
    v_a, e_a = 10, 20
    assert e_a <= 3 * v_a - 6
    assert 2 - v_a + e_a == 12
    # Construir antiprisma pentagonal: ciclo superior 0..4, inferior 5..9, ziguezague
    anti_edges: Set[Tuple[int, int]] = set()
    for i in range(5):
        anti_edges.add(tuple(sorted((i, (i + 1) % 5))))
        anti_edges.add(tuple(sorted((5 + i, 5 + (i + 1) % 5))))
        anti_edges.add(tuple(sorted((i, 5 + i))))
        anti_edges.add(tuple(sorted((i, 5 + (i + 1) % 5))))
    assert len(anti_edges) == 20
    deg_a = {i: 0 for i in range(10)}
    for u, v in anti_edges:
        deg_a[u] += 1
        deg_a[v] += 1
    assert all(d == 4 for d in deg_a.values())

    # Traps para f_q = 11: 10 (v - e + f = 2), 12 (6 + 6), 9
    assert 2 - v_q + e_q == 10
    assert 6 + 6 == 12
    return float(f_q)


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
    verify_prose_tables_and_pitfalls()
    verify_we_agm_rede()
    chk_corte = verify_chk_corte_agm()
    verify_we_euler_poliedros()
    verify_codewalk()
    chk_euler = verify_chk_euler_planar()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap17-chk-corte-agm": chk_corte,
        "cap17-chk-euler-planar": chk_euler,
        "cap17-ex-01": ex01,
        "cap17-ex-02": ex02,
        "cap17-ex-03": ex03,
        "cap17-ex-05": ex05,
    })
    print("cap17_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
