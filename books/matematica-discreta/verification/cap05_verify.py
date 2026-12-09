from __future__ import annotations

import itertools
import json
import os
from typing import Dict, FrozenSet, List, Sequence, Set, Tuple


Relation = Set[Tuple[int, int]]


def rel_to_matrix(n: int, rel: Relation) -> List[List[int]]:
    """Converte relacao sobre {1, ..., n} em matriz booleana n x n."""
    return [[1 if (i + 1, j + 1) in rel else 0 for j in range(n)] for i in range(n)]


def matrix_to_rel(mat: Sequence[Sequence[int]]) -> Relation:
    n = len(mat)
    return {
        (i + 1, j + 1)
        for i in range(n)
        for j in range(n)
        if mat[i][j]
    }


def bool_matmul(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> List[List[int]]:
    n, m, p = len(a), len(b), len(b[0])
    return [
        [1 if any(a[i][k] and b[k][j] for k in range(m)) else 0 for j in range(p)]
        for i in range(n)
    ]


def compose(s_rel: Relation, r_rel: Relation) -> Relation:
    """Calcula S o R = {(a, c) | exists b, (a, b) in R and (b, c) in S}."""
    return {
        (a, c)
        for (a, b1) in r_rel
        for (b2, c) in s_rel
        if b1 == b2
    }


def warshall_steps(mat: Sequence[Sequence[int]]) -> List[List[List[int]]]:
    n = len(mat)
    w = [list(row) for row in mat]
    history = [[row[:] for row in w]]
    for k in range(n):
        for i in range(n):
            if w[i][k]:
                for j in range(n):
                    w[i][j] = w[i][j] | w[k][j]
        history.append([row[:] for row in w])
    return history


def audit_rel(domain: Sequence[int], rel: Relation) -> Dict[str, bool]:
    refl = all((a, a) in rel for a in domain)
    irrefl = all((a, a) not in rel for a in domain)
    sym = all((b, a) in rel for (a, b) in rel)
    antisym = all((a == b) for (a, b) in rel if (b, a) in rel)
    asym = irrefl and antisym
    trans = all(
        (a, c) in rel
        for (a, b1) in rel
        for (b2, c) in rel
        if b1 == b2
    )
    return {
        "reflexiva": refl,
        "irreflexiva": irrefl,
        "simetrica": sym,
        "antissimetrica": antisym,
        "assimetrica": asym,
        "transitiva": trans,
    }


def verify_pitfall_and_identities() -> None:
    """Confirma exemplos da prosa, pitfall e Eq. (5.1)-(5.3)."""
    dom = [1, 2, 3]
    diag = {(1, 1), (2, 2), (3, 3)}
    p_diag = audit_rel(dom, diag)
    assert p_diag["simetrica"] and p_diag["antissimetrica"]

    r_neither = {(1, 2), (2, 1), (1, 3)}
    p_neither = audit_rel(dom, r_neither)
    assert (not p_neither["simetrica"]) and (not p_neither["antissimetrica"])

    # Teste de sanidade de (5.2): R = {(1, 2), (2, 3)} em {1, 2, 3}
    r_chain = {(1, 2), (2, 3)}
    w_hist = warshall_steps(rel_to_matrix(3, r_chain))
    r_plus = matrix_to_rel(w_hist[-1])
    assert r_plus == {(1, 2), (2, 3), (1, 3)}
    assert (r_plus | diag) == {(1, 1), (2, 2), (3, 3), (1, 2), (2, 3), (1, 3)}

    # Poset ({2, 3, 4, 6}, |): minimais 2 e 3, sem minimo
    s_div = [2, 3, 4, 6]
    div_rel = {(x, y) for x in s_div for y in s_div if y % x == 0}
    minimals = [m for m in s_div if not any(x != m and (x, m) in div_rel for x in s_div)]
    minimums = [m for m in s_div if all((m, x) in div_rel for x in s_div)]
    assert set(minimals) == {2, 3}
    assert minimums == []


def verify_chk_propriedades() -> float:
    """Checkpoint 1: R = {(1,1),(2,2),(1,2),(2,1)} em {1,2,3}."""
    props = audit_rel([1, 2, 3], {(1, 1), (2, 2), (1, 2), (2, 1)})
    assert props["reflexiva"] is False
    assert props["simetrica"] is True
    assert props["antissimetrica"] is False
    assert props["transitiva"] is True
    count = sum(
        1 for key in ("reflexiva", "simetrica", "antissimetrica", "transitiva")
        if props[key]
    )
    assert count == 2
    return float(count)


def verify_we_5_1() -> None:
    """Exemplo 5.1: Warshall em R = {(1,2),(2,3),(3,4),(4,2)} sobre {1,2,3,4}."""
    r = {(1, 2), (2, 3), (3, 4), (4, 2)}
    m0 = rel_to_matrix(4, r)
    hist = warshall_steps(m0)

    assert hist[1] == hist[0]
    assert hist[2] == [
        [0, 1, 1, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, 1, 1, 0],
    ]
    assert hist[3] == [
        [0, 1, 1, 1],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [0, 1, 1, 1],
    ]
    assert hist[4] == [
        [0, 1, 1, 1],
        [0, 1, 1, 1],
        [0, 1, 1, 1],
        [0, 1, 1, 1],
    ]

    r_plus = matrix_to_rel(hist[4])
    assert len(r_plus) == 12
    assert len(r_plus - r) == 8
    props = audit_rel([1, 2, 3, 4], r_plus)
    assert props["transitiva"] is True
    assert props["reflexiva"] is False
    assert props["simetrica"] is False
    assert props["antissimetrica"] is False


def verify_chk_minimal_minimo() -> float:
    """Checkpoint 2: ({2,3,4,6,8,12}, |)."""
    elems = [2, 3, 4, 6, 8, 12]
    div_rel = {(x, y) for x in elems for y in elems if y % x == 0}
    props = audit_rel(elems, div_rel)
    assert props["reflexiva"] and props["antissimetrica"] and props["transitiva"]

    minimals = {m for m in elems if not any(x != m and (x, m) in div_rel for x in elems)}
    maximals = {m for m in elems if not any(x != m and (m, x) in div_rel for x in elems)}
    assert minimals == {2, 3}
    assert maximals == {8, 12}

    # Maior cadeia por busca exaustiva em subconjuntos
    max_chain_len = 0
    for k in range(1, len(elems) + 1):
        for sub in itertools.combinations(elems, k):
            if all((a, b) in div_rel or (b, a) in div_rel for a in sub for b in sub):
                max_chain_len = max(max_chain_len, k)
    assert max_chain_len == 3
    return float(max_chain_len)


def verify_codewalk_network_dag() -> None:
    """Espelho do codewalk cap05-code-warshall-topo."""
    nodes = ["config", "chaves", "autenticacao", "log", "roteador", "painel"]
    edges = [(0, 1), (0, 3), (1, 2), (2, 4), (3, 4), (3, 5), (4, 5)]
    n = len(nodes)
    m_rel = [[1 if (i, j) in edges else 0 for j in range(n)] for i in range(n)]
    w_plus = warshall_steps(m_rel)[-1]
    w_star = [[1 if (i == j or w_plus[i][j]) else 0 for j in range(n)] for i in range(n)]

    r_star = matrix_to_rel(w_star)
    props = audit_rel(list(range(1, n + 1)), r_star)
    assert props["reflexiva"] is True
    assert props["simetrica"] is False
    assert props["antissimetrica"] is True
    assert props["transitiva"] is True

    remaining = list(range(n))
    order: List[int] = []
    while remaining:
        minimals = [
            v for v in remaining
            if not any(w_star[u][v] == 1 for u in remaining if u != v)
        ]
        assert minimals
        chosen = minimals[0]
        order.append(chosen)
        remaining.remove(chosen)

    pos = {idx: rank for rank, idx in enumerate(order)}
    assert all(pos[u] < pos[v] for u, v in edges)
    assert [nodes[i] for i in order] == [
        "config", "chaves", "autenticacao", "log", "roteador", "painel"
    ]


def verify_ex_01() -> float:
    """Ex 1: propriedades de R, composicoes S o R e R o S, uniao = 7."""
    dom = [1, 2, 3, 4]
    r = {(1, 2), (2, 3), (3, 1), (4, 4)}
    s = {(1, 3), (2, 4), (3, 2), (4, 1)}

    props = audit_rel(dom, r)
    assert props == {
        "reflexiva": False,
        "irreflexiva": False,
        "simetrica": False,
        "antissimetrica": True,
        "assimetrica": False,
        "transitiva": False,
    }

    s_o_r = compose(s, r)
    r_o_s = compose(r, s)
    assert s_o_r == {(1, 4), (2, 2), (3, 3), (4, 1)}
    assert r_o_s == {(1, 1), (2, 4), (3, 3), (4, 2)}
    assert s_o_r != r_o_s

    # Conferencia via produto booleano de matrizes: M_{S o R} = M_R @ M_S
    m_r = rel_to_matrix(4, r)
    m_s = rel_to_matrix(4, s)
    assert matrix_to_rel(bool_matmul(m_r, m_s)) == s_o_r
    assert matrix_to_rel(bool_matmul(m_s, m_r)) == r_o_s

    union_rel = s_o_r | r_o_s
    inter_rel = s_o_r & r_o_s
    assert inter_rel == {(3, 3)}
    assert len(union_rel) == 7
    # Traps: 8 (soma sem descontar intersecao), 4 (uma composicao), 1 (intersecao)
    assert len(s_o_r) + len(r_o_s) == 8
    assert len(s_o_r) == 4
    assert len(inter_rel) == 1
    return float(len(union_rel))


def verify_ex_02() -> float:
    """Ex 2: Warshall em R = {(1,2),(1,4),(2,3),(3,4),(4,3)}, |R^*| = 11."""
    dom = [1, 2, 3, 4]
    r = {(1, 2), (1, 4), (2, 3), (3, 4), (4, 3)}
    hist = warshall_steps(rel_to_matrix(4, r))
    assert hist[1] == hist[0]
    assert matrix_to_rel(hist[2]) - r == {(1, 3)}
    assert matrix_to_rel(hist[3]) - matrix_to_rel(hist[2]) == {(2, 4), (4, 4)}
    assert matrix_to_rel(hist[4]) - matrix_to_rel(hist[3]) == {(3, 3)}

    r_plus = matrix_to_rel(hist[4])
    assert len(r_plus) == 9
    assert len(r_plus - r) == 4  # trap 4

    diag = {(i, i) for i in dom}
    r_star = r_plus | diag
    assert len(r_star) == 11
    assert len(r_plus) + len(dom) == 13  # trap 13 (contagem dupla de (3,3) e (4,4))

    m_star = rel_to_matrix(4, r_star)
    assert bool_matmul(m_star, m_star) == m_star
    props = audit_rel(dom, r_star)
    assert props["reflexiva"] is True
    assert props["transitiva"] is True
    assert props["antissimetrica"] is False
    return float(len(r_star))


def verify_ex_03() -> float:
    """Ex 3: poset em M={a,b,c,d,e}, diagrama de Hasse e 5 ordenacoes topologicas."""
    nodes = ["a", "b", "c", "d", "e"]
    idx = {name: i + 1 for i, name in enumerate(nodes)}
    raw_edges = {
        (idx["a"], idx["b"]),
        (idx["a"], idx["c"]),
        (idx["b"], idx["d"]),
        (idx["c"], idx["d"]),
        (idx["c"], idx["e"]),
        (idx["a"], idx["d"]),
    }
    w_plus = matrix_to_rel(warshall_steps(rel_to_matrix(5, raw_edges))[-1])
    poset = w_plus | {(i, i) for i in range(1, 6)}
    props = audit_rel([1, 2, 3, 4, 5], poset)
    assert props["reflexiva"] and props["antissimetrica"] and props["transitiva"]

    # Arestas de cobertura (Hasse)
    covers = {
        (u, v)
        for (u, v) in w_plus
        if not any((u, mid) in w_plus and (mid, v) in w_plus for mid in range(1, 6))
    }
    expected_covers = {
        (idx["a"], idx["b"]),
        (idx["a"], idx["c"]),
        (idx["b"], idx["d"]),
        (idx["c"], idx["d"]),
        (idx["c"], idx["e"]),
    }
    assert covers == expected_covers
    assert (idx["a"], idx["d"]) not in covers

    # Minimais, maximais, maior cadeia e maior anticadeia
    minimals = {m for m in range(1, 6) if not any((x, m) in w_plus for x in range(1, 6))}
    maximals = {m for m in range(1, 6) if not any((m, x) in w_plus for x in range(1, 6))}
    assert minimals == {idx["a"]}
    assert maximals == {idx["d"], idx["e"]}

    max_chain = max(
        k
        for k in range(1, 6)
        for sub in itertools.combinations(range(1, 6), k)
        if all((x, y) in poset or (y, x) in poset for x in sub for y in sub)
    )
    max_antichain = max(
        k
        for k in range(1, 6)
        for sub in itertools.combinations(range(1, 6), k)
        if all((x, y) not in w_plus and (y, x) not in w_plus for x in sub for y in sub)
    )
    assert max_chain == 3
    assert max_antichain == 2

    # Enumeracao exaustiva de todas as 5! = 120 permutacoes
    valid_orders = []
    for perm in itertools.permutations(range(1, 6)):
        rank = {el: pos for pos, el in enumerate(perm)}
        if all(rank[u] < rank[v] for (u, v) in covers):
            valid_orders.append(tuple(nodes[el - 1] for el in perm))
    assert set(valid_orders) == {
        ("a", "b", "c", "d", "e"),
        ("a", "b", "c", "e", "d"),
        ("a", "c", "b", "d", "e"),
        ("a", "c", "b", "e", "d"),
        ("a", "c", "e", "b", "d"),
    }
    assert len(valid_orders) == 5
    return float(len(valid_orders))


def verify_ex_04() -> None:
    """Ex 4: (a) falso, (b) verdadeiro (intersecao de equivalencias), (c) falso (uniao)."""
    # (a) Contraexemplo minimo: A={1}, R=vazio
    p_empty = audit_rel([1], set())
    assert p_empty["simetrica"] and p_empty["transitiva"] and not p_empty["reflexiva"]

    # Contraexemplo nao vazio: A={1,2}, R={(1,1)}
    p_nonempty = audit_rel([1, 2], {(1, 1)})
    assert p_nonempty["simetrica"] and p_nonempty["transitiva"] and not p_nonempty["reflexiva"]

    # (b) Teste exaustivo sobre todas as equivalencias em {1,2,3,4} (Bell(4)=15)
    dom4 = [1, 2, 3, 4]

    def partitions(elems: List[int]) -> List[List[List[int]]]:
        if not elems:
            return [[]]
        first, rest = elems[0], elems[1:]
        res: List[List[List[int]]] = []
        for part in partitions(rest):
            res.append([[first]] + part)
            for i in range(len(part)):
                res.append(part[:i] + [[first] + part[i]] + part[i + 1:])
        return res

    eq_rels = [
        {(a, b) for block in part for a in block for b in block}
        for part in partitions(dom4)
    ]
    assert len(eq_rels) == 15
    for r1 in eq_rels:
        for r2 in eq_rels:
            inter = r1 & r2
            p_inter = audit_rel(dom4, inter)
            assert p_inter["reflexiva"] and p_inter["simetrica"] and p_inter["transitiva"]

    # (c) Contraexemplo minimo em A={1,2,3}
    r1 = {(1, 1), (2, 2), (3, 3), (1, 2), (2, 1)}
    r2 = {(1, 1), (2, 2), (3, 3), (2, 3), (3, 2)}
    p_union = audit_rel([1, 2, 3], r1 | r2)
    assert p_union["reflexiva"] and p_union["simetrica"] and not p_union["transitiva"]

    # Conferir que em |A|=2 toda uniao de equivalencias ainda e equivalencia
    eq2 = [{(1, 1), (2, 2)}, {(1, 1), (2, 2), (1, 2), (2, 1)}]
    for a_rel in eq2:
        for b_rel in eq2:
            pu = audit_rel([1, 2], a_rel | b_rel)
            assert pu["reflexiva"] and pu["simetrica"] and pu["transitiva"]


def verify_ex_05() -> float:
    """Ex 5: P = P(S)\\{vazio} e Q = P(S)\\{vazio, S} para |S|=4 (24 arestas de Hasse)."""
    # (a) Contraexemplo S={1,2}, M={1}, X={2}
    m_set: FrozenSet[int] = frozenset({1})
    x_set: FrozenSet[int] = frozenset({2})
    assert (m_set & x_set) == frozenset()
    assert not m_set.issubset(x_set)

    # (c) |S| = 4
    base = [1, 2, 3, 4]
    power_set = [
        frozenset(sub)
        for k in range(len(base) + 1)
        for sub in itertools.combinations(base, k)
    ]
    p_set = [s for s in power_set if len(s) >= 1]
    q_set = [s for s in power_set if 1 <= len(s) <= 3]

    assert len(power_set) == 16
    assert len(p_set) == 15
    assert len(q_set) == 14  # trap 14

    def count_hasse_edges(subsets: Sequence[FrozenSet[int]]) -> int:
        return sum(
            1
            for a in subsets
            for b in subsets
            if a.issubset(b) and len(b) == len(a) + 1
        )

    edges_full = count_hasse_edges(power_set)
    edges_p = count_hasse_edges(p_set)
    edges_q = count_hasse_edges(q_set)
    assert edges_full == 32  # trap 32
    assert edges_p == 28  # trap 28
    assert edges_q == 24
    # Camadas individuais: 1->2 (12) e 2->3 (12)
    layer12 = sum(
        1 for a in q_set for b in q_set
        if len(a) == 1 and len(b) == 2 and a.issubset(b)
    )
    layer23 = sum(
        1 for a in q_set for b in q_set
        if len(a) == 2 and len(b) == 3 and a.issubset(b)
    )
    assert layer12 == 12  # trap 12
    assert layer23 == 12
    assert layer12 + layer23 == edges_q
    return float(edges_q)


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
    verify_pitfall_and_identities()
    chk_props = verify_chk_propriedades()
    verify_we_5_1()
    chk_min = verify_chk_minimal_minimo()
    verify_codewalk_network_dag()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap05-chk-propriedades": chk_props,
        "cap05-chk-minimal-minimo": chk_min,
        "cap05-ex-01": ex01,
        "cap05-ex-02": ex02,
        "cap05-ex-03": ex03,
        "cap05-ex-05": ex05,
    })
    print("cap05_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
