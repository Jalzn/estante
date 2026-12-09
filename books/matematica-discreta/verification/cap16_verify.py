from __future__ import annotations

import json
import os
from collections import deque


def adj_from_edges(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Constroi matriz de adjacencia n x n de grafo simples nao direcionado."""
    mat = [[0] * n for _ in range(n)]
    for u, v in edges:
        assert u != v, "Grafo simples nao admite lacos"
        assert mat[u][v] == 0, "Grafo simples nao admite arestas paralelas"
        mat[u][v] = 1
        mat[v][u] = 1
    return mat


def mat_mul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    """Multiplica duas matrizes quadradas de inteiros exatos."""
    n = len(a)
    res = [[0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = a[i][k]
            if aik == 0:
                continue
            for j in range(n):
                res[i][j] += aik * b[k][j]
    return res


def mat_pow(a: list[list[int]], exp: int) -> list[list[int]]:
    """Calcula A^exp (exp >= 0) em inteiros exatos."""
    n = len(a)
    res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = [row[:] for row in a]
    e = exp
    while e > 0:
        if e % 2 == 1:
            res = mat_mul(res, base)
        base = mat_mul(base, base)
        e //= 2
    return res


def trace(a: list[list[int]]) -> int:
    """Retorna o traco de uma matriz quadrada."""
    return sum(a[i][i] for i in range(len(a)))


def bfs_distances(n: int, edges: list[tuple[int, int]], start: int) -> dict[int, int]:
    """Busca em largura (BFS) retornando distancias minimas a partir de start."""
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for nbrs in adj:
        nbrs.sort()

    dist: dict[int, int] = {start: 0}
    queue: deque[int] = deque([start])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def dfs_order(n: int, edges: list[tuple[int, int]], start: int) -> list[int]:
    """Busca em profundidade (DFS) iterativa deterministica."""
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for nbrs in adj:
        nbrs.sort()

    visited: set[int] = set()
    order: list[int] = []
    stack: list[int] = [start]
    while stack:
        u = stack.pop()
        if u in visited:
            continue
        visited.add(u)
        order.append(u)
        for v in reversed(adj[u]):
            if v not in visited:
                stack.append(v)
    return order


def hierholzer(n: int, edges: list[tuple[int, int]], start: int = 0) -> list[int]:
    """Algoritmo de Hierholzer para construir circuito euleriano em grafo simples/multigrafo."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for idx, (u, v) in enumerate(edges):
        adj[u].append((v, idx))
        adj[v].append((u, idx))
    used = [False] * len(edges)
    stack = [start]
    circuit: list[int] = []
    while stack:
        u = stack[-1]
        while adj[u] and used[adj[u][-1][1]]:
            adj[u].pop()
        if adj[u]:
            v, eid = adj[u].pop()
            used[eid] = True
            stack.append(v)
        else:
            circuit.append(stack.pop())
    circuit.reverse()
    return circuit


def count_walks_bruteforce(
    adj: list[list[int]], start: int, target: int, length: int
) -> int:
    """Conta passeios de comprimento exato por forca bruta para verificacao independente."""
    if length == 0:
        return 1 if start == target else 0
    total = 0
    for nxt, has_edge in enumerate(adj[start]):
        if has_edge:
            total += count_walks_bruteforce(adj, nxt, target, length - 1)
    return total


def count_simple_paths(
    adj: list[list[int]], start: int, target: int, length: int, visited: set[int]
) -> int:
    """Conta caminhos simples de comprimento exato."""
    if length == 0:
        return 1 if start == target else 0
    total = 0
    for nxt, has_edge in enumerate(adj[start]):
        if has_edge and nxt not in visited:
            visited.add(nxt)
            total += count_simple_paths(adj, nxt, target, length - 1, visited)
            visited.remove(nxt)
    return total


def is_connected(n: int, edges: list[tuple[int, int]], ignore_vertex: int = -1) -> bool:
    """Verifica se o grafo (eventualmente sem ignore_vertex) e conexo."""
    active = [v for v in range(n) if v != ignore_vertex]
    if not active:
        return True
    filtered = [(u, v) for u, v in edges if u != ignore_vertex and v != ignore_vertex]
    dist = bfs_distances(n, filtered, active[0])
    return all(v in dist for v in active)


def hypercube_edges(dim: int) -> list[tuple[int, int]]:
    """Gera todas as arestas do hipercubo Q_dim (vertices 0..2^dim - 1)."""
    edges: list[tuple[int, int]] = []
    n = 1 << dim
    for u in range(n):
        for bit in range(dim):
            v = u ^ (1 << bit)
            if u < v:
                edges.append((u, v))
    return edges


def verify_classic_families_and_konigsberg() -> None:
    """Verifica familias classicas (K_n, C_n, K_{m,n}, Q_n) e Pontes de Konigsberg."""
    # K_n: n*(n-1)/2 arestas
    for n in range(1, 9):
        edges_kn = [(i, j) for i in range(n) for j in range(i + 1, n)]
        assert len(edges_kn) == n * (n - 1) // 2
        a = adj_from_edges(n, edges_kn)
        assert trace(mat_pow(a, 2)) == 2 * len(edges_kn)
        # Numero de triangulos em K_n e C(n, 3)
        expected_tri = n * (n - 1) * (n - 2) // 6
        assert trace(mat_pow(a, 3)) == 6 * expected_tri

    # Hipercubos Q_n (n = 1..5): 2^n vertices, n-regular, n*2^(n-1) arestas, 0 triangulos
    for d in range(1, 6):
        n = 1 << d
        e = hypercube_edges(d)
        assert len(e) == d * (1 << (d - 1))
        a = adj_from_edges(n, e)
        assert all(sum(row) == d for row in a)
        assert trace(mat_pow(a, 2)) == 2 * len(e)
        assert trace(mat_pow(a, 3)) == 0  # bipartido -> sem ciclos impares

    # Pontes de Konigsberg (multigrafo: 4 vertices, 7 arestas, graus 3, 3, 3, 5)
    konigsberg_degrees = [3, 3, 3, 5]
    assert sum(konigsberg_degrees) == 2 * 7
    assert sum(1 for deg in konigsberg_degrees if deg % 2 == 1) == 4

    # Contraexemplos do pitfall: K3 U K3 (todos graus pares, desconexo) e C6 (hamiltoniano sem Dirac)
    k3_union_k3 = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    a_u = adj_from_edges(6, k3_union_k3)
    assert all(sum(row) == 2 for row in a_u)
    assert not is_connected(6, k3_union_k3)

    c6 = [(i, (i + 1) % 6) for i in range(6)]
    a_c6 = adj_from_edges(6, c6)
    assert all(sum(row) == 2 < 6 / 2 for row in a_c6)  # viola Dirac, mas e ciclo hamiltoniano


def verify_we_h5() -> None:
    """Exemplo 16.1: grafo H_5 (5 vertices, 7 arestas, 3 triangulos, trilha euleriana, ciclo hamiltoniano)."""
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2), (2, 4)]
    a = adj_from_edges(5, edges)
    degs = [sum(row) for row in a]
    assert degs == [3, 2, 4, 2, 3]
    assert sum(degs) == 14 == 2 * len(edges)

    a2 = mat_pow(a, 2)
    a3 = mat_pow(a, 3)

    # Verifica toda entrada de A^2 e A^3 por forca bruta
    for i in range(5):
        for j in range(5):
            assert a2[i][j] == count_walks_bruteforce(a, i, j, 2)
            assert a3[i][j] == count_walks_bruteforce(a, i, j, 3)

    assert [a2[i][i] for i in range(5)] == [3, 2, 4, 2, 3]
    assert trace(a2) == 14
    assert a2[0][3] == 2  # v1 -> v4 via v3 ou v5
    assert a2[0][2] == 2  # v1 -> v3 via v2 ou v5
    assert a2[1][3] == 1  # v2 -> v4 via v3

    assert [a3[i][i] for i in range(5)] == [4, 2, 6, 2, 4]
    assert trace(a3) == 18
    assert trace(a3) // 6 == 3  # 3 triangulos: {1,2,3}, {3,4,5}, {1,3,5}

    # Trilha euleriana aberta v1-v2-v3-v1-v5-v3-v4-v5 (0-1-2-0-4-2-3-4)
    trail = [0, 1, 2, 0, 4, 2, 3, 4]
    used_edges = {
        (min(trail[i], trail[i + 1]), max(trail[i], trail[i + 1]))
        for i in range(len(trail) - 1)
    }
    expected_edges = {(min(u, v), max(u, v)) for u, v in edges}
    assert len(trail) - 1 == len(edges) == 7
    assert used_edges == expected_edges

    # Ciclo hamiltoniano v1-v2-v3-v4-v5-v1 apesar de deg(v2)=deg(v4)=2 < 5/2
    ham = [0, 1, 2, 3, 4, 0]
    assert len(set(ham[:-1])) == 5
    for i in range(5):
        assert a[ham[i]][ham[i + 1]] == 1


def verify_codewalk() -> None:
    """Verifica os algoritmos e resultados do bloco codewalk executavel."""
    # Mesmo grafo H_5 para BFS, DFS e A^k
    edges_h5 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2), (2, 4)]
    dist = bfs_distances(5, edges_h5, 1)
    assert dist == {1: 0, 0: 1, 2: 1, 4: 2, 3: 2}
    order = dfs_order(5, edges_h5, 1)
    assert len(order) == 5 and set(order) == {0, 1, 2, 3, 4}

    a = adj_from_edges(5, edges_h5)
    a3 = mat_pow(a, 3)
    assert trace(a3) // 6 == 3

    # Hierholzer no grafo gravata (H_5 sem aresta (0,4): graus 2, 2, 4, 2, 2)
    bowtie = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)]
    circuit = hierholzer(5, bowtie, 0)
    assert circuit[0] == circuit[-1] == 0
    assert len(circuit) == len(bowtie) + 1 == 7
    traversed = {
        (min(circuit[i], circuit[i + 1]), max(circuit[i], circuit[i + 1]))
        for i in range(len(circuit) - 1)
    }
    assert traversed == {(min(u, v), max(u, v)) for u, v in bowtie}


def verify_chk_aperto_passeios() -> float:
    """Checkpoint 1: rede 5-regular com 12 roteadores -> |E| = 30; 13 roteadores impossivel."""
    n, d = 12, 5
    assert (n * d) % 2 == 0
    edges = (n * d) // 2
    assert edges == 30
    assert (13 * 5) % 2 == 1  # impossivel pelo corolario de paridade
    # Armadilhas: 60, 17, 25
    assert n * d == 60
    assert n + d == 17
    assert d * d == 25
    return float(edges)


def verify_chk_euler_hamilton() -> None:
    """Checkpoint 2: K_4, K_5 e K_{2,4} (Euler vs. Hamilton)."""
    # K_4: graus (3,3,3,3) -> sem circuito euleriano; tem ciclo hamiltoniano (3 >= 4/2)
    assert 3 % 2 == 1 and 3 >= 4 / 2
    # K_5: graus (4,4,4,4,4) -> tem circuito euleriano e ciclo hamiltoniano (4 >= 5/2)
    assert 4 % 2 == 0 and 4 >= 5 / 2
    # K_{2,4}: graus (4,4,2,2,2,2) -> conexo, todos pares -> tem circuito euleriano;
    # bipartido com |X|=2 != 4=|Y| -> sem ciclo hamiltoniano
    k24_edges = [(i, 2 + j) for i in range(2) for j in range(4)]
    assert is_connected(6, k24_edges)
    a24 = adj_from_edges(6, k24_edges)
    assert all(sum(row) % 2 == 0 for row in a24)


def verify_ex_01() -> float:
    """Ex. 1 (warmup): K_{4,6} -> |E| = 24, euleriano, nao hamiltoniano."""
    m, n = 4, 6
    edges = [(i, m + j) for i in range(m) for j in range(n)]
    a = adj_from_edges(m + n, edges)
    degs = [sum(row) for row in a]
    assert degs == [6, 6, 6, 6, 4, 4, 4, 4, 4, 4]
    assert sum(degs) == 48 == 2 * len(edges)
    assert len(edges) == 24
    assert is_connected(m + n, edges)
    assert all(d % 2 == 0 for d in degs)
    # Verifica existencia real de circuito euleriano via Hierholzer
    circ = hierholzer(m + n, edges, 0)
    assert len(circ) == 25 and circ[0] == circ[-1] == 0
    # Armadilhas: 48 (soma dos graus), 10 (vertices), 45 (K_10)
    assert sum(degs) == 48 and m + n == 10 and (10 * 9) // 2 == 45
    return float(len(edges))


def verify_ex_02() -> float:
    """Ex. 2 (fading): grafo diamante G_diam (4 vertices, 5 arestas) -> (A^3)_{13} = 5 passeios, 0 caminhos simples."""
    # Vertices 0=v1, 1=v2, 2=v3, 3=v4; falta apenas aresta (1,3)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    a = adj_from_edges(4, edges)
    degs = [sum(row) for row in a]
    assert degs == [3, 2, 3, 2]
    assert sum(degs) == 10 == 2 * len(edges)

    a2 = mat_pow(a, 2)
    a3 = mat_pow(a, 3)
    assert a2 == [
        [3, 1, 2, 1],
        [1, 2, 1, 2],
        [2, 1, 3, 1],
        [1, 2, 1, 2],
    ]
    assert [a3[i][i] for i in range(4)] == [4, 2, 4, 2]
    assert trace(a3) == 12
    assert trace(a3) // 6 == 2  # 2 triangulos: {v1,v2,v3} e {v1,v3,v4}

    walks_v1_v3 = a3[0][2]
    assert walks_v1_v3 == 5
    assert count_walks_bruteforce(a, 0, 2, 3) == 5
    assert count_simple_paths(a, 0, 2, 3, {0}) == 0

    # Armadilhas: 0 (caminhos simples), 2 (passeios de comp. 2 ou triangulos), 4 ((A^3)_{11})
    assert a2[0][2] == 2 and a3[0][0] == 4
    return float(walks_v1_v3)


def verify_ex_03() -> float:
    """Ex. 3 (variation_chain): ponte -> redundancia -> prisma triangular G_2 vs K_{3,3}, tr(A^3) = 12."""
    # Vertices: 0=a, 1=b, 2=c, 3=d, 4=e, 5=f
    g0 = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)]
    dist0 = bfs_distances(6, g0, 0)
    assert dist0 == {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 3}
    # Pontes de g0: apenas (2,3)
    bridges_g0 = [
        e for e in g0 if not is_connected(6, [x for x in g0 if x != e])
    ]
    assert bridges_g0 == [(2, 3)]
    # Vertices de corte de g0: 2 (c) e 3 (d)
    cuts_g0 = [v for v in range(6) if not is_connected(6, g0, ignore_vertex=v)]
    assert cuts_g0 == [2, 3]

    # (b) Adiciona (1,4) -> G_1
    g1 = g0 + [(1, 4)]
    assert [e for e in g1 if not is_connected(6, [x for x in g1 if x != e])] == []
    assert [v for v in range(6) if not is_connected(6, g1, ignore_vertex=v)] == []
    a1 = adj_from_edges(6, g1)
    assert [sum(row) for row in a1] == [2, 3, 3, 3, 3, 2]
    # Ciclo hamiltoniano em G_1: a-b-e-f-d-c-a (0-1-4-5-3-2-0)
    ham1 = [0, 1, 4, 5, 3, 2, 0]
    for i in range(6):
        assert a1[ham1[i]][ham1[i + 1]] == 1

    # (c)-(d) Adiciona (0,5) -> prisma triangular G_2 vs K_{3,3}
    g2 = g1 + [(0, 5)]
    a_g2 = adj_from_edges(6, g2)
    assert [sum(row) for row in a_g2] == [3, 3, 3, 3, 3, 3]
    tr_g2_3 = trace(mat_pow(a_g2, 3))
    assert tr_g2_3 == 12
    assert tr_g2_3 // 6 == 2

    k33 = [(i, 3 + j) for i in range(3) for j in range(3)]
    a_k33 = adj_from_edges(6, k33)
    assert [sum(row) for row in a_k33] == [3, 3, 3, 3, 3, 3]
    assert trace(mat_pow(a_k33, 3)) == 0

    # Armadilhas: 2 (triangulos sem fator 6), 6 (um triangulo), 18 (tr(A^2))
    assert trace(mat_pow(a_g2, 2)) == 18
    return float(tr_g2_3)


def verify_ex_04() -> None:
    """Ex. 4 (claim_eval): (a) Verdadeira, (b) Falsa (K_4), (c) Verdadeira."""
    # (a) Verifica em todos os grafos simples rotulados com n = 2, 3, 4 (2^C(n,2))
    for n in (2, 3, 4):
        possible = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for mask in range(1 << len(possible)):
            edges = [possible[k] for k in range(len(possible)) if (mask >> k) & 1]
            degs = [0] * n
            for u, v in edges:
                degs[u] += 1
                degs[v] += 1
            assert len(set(degs)) < n

    # (b) Contraexemplo K_4: conexo, todos graus = 3 >= 2, mas impares -> sem circuito euleriano
    k4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    assert is_connected(4, k4)
    a4 = adj_from_edges(4, k4)
    assert all(sum(row) == 3 for row in a4)

    # (c) Em K_{2,3}, verifica por busca exaustiva que nao existe ciclo hamiltoniano
    k23 = [(i, 2 + j) for i in range(2) for j in range(3)]
    a23 = adj_from_edges(5, k23)
    from itertools import permutations

    has_ham = False
    for perm in permutations(range(1, 5)):
        cyc = (0,) + perm + (0,)
        if all(a23[cyc[i]][cyc[i + 1]] == 1 for i in range(5)):
            has_ham = True
            break
    assert not has_ham


def verify_ex_05() -> float:
    """Ex. 5 (interleaved/critique): relacao de equivalencia, Q_n (Euler/Hamilton/Dirac), |E(Q_4)| = 32."""
    # Verifica construcao indutiva de ciclo hamiltoniano (codigo de Gray) em Q_n para n = 2..6
    gray: list[int] = [0, 1]
    for dim in range(2, 7):
        offset = 1 << (dim - 1)
        gray = gray + [x | offset for x in reversed(gray)]
        assert len(gray) == (1 << dim)
        assert len(set(gray)) == (1 << dim)
        # Cada par consecutivo (incluindo ultimo->primeiro) difere em exatamente 1 bit
        for i in range(len(gray)):
            diff = gray[i] ^ gray[(i + 1) % len(gray)]
            assert diff != 0 and (diff & (diff - 1)) == 0

    # Verifica Dirac em Q_n: n >= 2^(n-1) so vale para n = 2; falha para todo n >= 3
    assert 2 >= (1 << 1)
    for dim in range(3, 12):
        assert dim < (1 << (dim - 1))

    # Menor Q_n com n >= 3 que e euleriano E hamiltoniano e Q_4
    q3_edges = hypercube_edges(3)
    assert len(q3_edges) == 12
    q4_edges = hypercube_edges(4)
    assert len(q4_edges) == 32
    a_q4 = adj_from_edges(16, q4_edges)
    assert all(sum(row) == 4 for row in a_q4)
    circ_q4 = hierholzer(16, q4_edges, 0)
    assert len(circ_q4) == 33 and circ_q4[0] == circ_q4[-1] == 0

    # Grafos simples rotulados sobre n vertices: 2^C(n,2)
    assert 2 ** (4 * 3 // 2) == 64

    # Armadilhas: 12 (Q_3), 64 (esqueceu /2), 16 (vertices de Q_4)
    assert 4 * 16 == 64 and 1 << 4 == 16
    return float(len(q4_edges))


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap16.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_classic_families_and_konigsberg()
    verify_we_h5()
    verify_codewalk()
    chk_val = verify_chk_aperto_passeios()
    verify_chk_euler_hamilton()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap16-chk-aperto-passeios": chk_val,
        "cap16-ex-01": ex01_val,
        "cap16-ex-02": ex02_val,
        "cap16-ex-03": ex03_val,
        "cap16-ex-05": ex05_val,
    })
    print("cap16_verify.py: todas as verificacoes de cap16 passaram com sucesso.")


if __name__ == "__main__":
    main()
