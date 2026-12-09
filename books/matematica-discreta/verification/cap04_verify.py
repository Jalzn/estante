from __future__ import annotations

from itertools import combinations, product
import json
import math
import os


def powerset(items: set[str]) -> list[frozenset[str]]:
    ordered = sorted(items)
    return [
        frozenset(comb)
        for r in range(len(ordered) + 1)
        for comb in combinations(ordered, r)
    ]


def verify_codewalk_algebra_rede() -> None:
    """Verifica todas as asserções e saídas do codewalk cap04-code-algebra-rede."""
    perms = {"ler", "gravar", "assinar", "rotear"}
    profiles = powerset(perms)
    assert len(profiles) == 2 ** len(perms) == 16
    assert len(set(profiles)) == 16

    borda = {"b1", "b2"}
    nucleo = {"n1", "n2", "n3"}
    canais = set(product(borda, nucleo))
    reversos = set(product(nucleo, borda))
    assert len(canais) == len(borda) * len(nucleo) == 6
    assert canais != reversos

    U = set(range(8))
    A = {0, 1, 2, 3}
    I = {2, 3, 4, 5}
    C = {1, 3, 5, 7}

    def comp(X: set[int]) -> set[int]:
        return U - X

    assert comp(A | I) == comp(A) & comp(I) == {6, 7}
    assert comp(A & I) == comp(A) | comp(I) == {0, 1, 4, 5, 6, 7}
    assert (A & (I | C)) == ((A & I) | (A & C))
    assert (A | (I & C)) == ((A | I) & (A | C))
    assert (A ^ I) == ((A - I) | (I - A)) == {0, 1, 4, 5}

    zonas = [A, I, C]
    uniao_zonas = set().union(*zonas)
    inter_comp = set.intersection(*(comp(Z) for Z in zonas))
    assert comp(uniao_zonas) == inter_comp == {6}

    inter_zonas = set.intersection(*zonas)
    uniao_comp = set().union(*(comp(Z) for Z in zonas))
    assert comp(inter_zonas) == uniao_comp


def verify_chk_partes_cartesiano() -> float:
    """Checkpoint 2: |P(A x B)| para |A|=2, |B|=3 (esperado: 64)."""
    A = {"a", "b"}
    B = {1, 2, 3}
    cart = list(product(A, B))
    assert len(cart) == 6
    total_subsets = sum(math.comb(len(cart), r) for r in range(len(cart) + 1))
    assert total_subsets == 2 ** len(cart) == 64

    # Conferência dos traps
    assert len(cart) == 6
    assert 2 ** (len(A) + len(B)) == 32
    assert 2 ** len(A) + 2 ** len(B) == 12
    assert len(cart) ** 2 == 36
    return 64.0


def verify_worked_example() -> None:
    """Exemplo 4.1: (A\\B)\\C = A\\(B u C) em todo subconjunto de U={0,1,2,3} e contraexemplo de associatividade."""
    U = {0, 1, 2, 3}
    all_subs = [set(comb) for r in range(len(U) + 1) for comb in combinations(U, r)]
    for A in all_subs:
        for B in all_subs:
            for C in all_subs:
                lhs = (A - B) - C
                rhs = A - (B | C)
                bool_form = A & (U - (B | C))
                assert lhs == rhs == bool_form

    # Contraexemplo de associatividade
    A_ce, B_ce, C_ce = {1, 2}, {2}, {2}
    assert (A_ce - B_ce) - C_ce == {1}
    assert A_ce - (B_ce - C_ce) == {1, 2}
    assert ((A_ce - B_ce) - C_ce) != (A_ce - (B_ce - C_ce))


def verify_ex_01() -> float:
    """Ex. 1: operações e diferença simétrica em U={1..8}; soma de (A u B)^c u (A Δ B) = 30."""
    U = set(range(1, 9))
    A = {1, 2, 4, 6}
    B = {2, 3, 4, 7}
    C = {4, 5, 6, 8}

    comp_union = U - (A | B)
    sym_diff = (A - B) | (B - A)
    assert comp_union == {5, 8}
    assert sym_diff == (A ^ B) == {1, 3, 6, 7}
    assert (sym_diff - C) == {1, 3, 7}

    target = comp_union | sym_diff
    assert target == {1, 3, 5, 6, 7, 8}
    assert target == U - (A & B)
    total = sum(target)
    assert total == 30

    # Traps
    assert sum(sym_diff) == 17
    assert sum(comp_union) == 13
    assert sum(U) == 36
    assert sum(sym_diff - C) == 11
    return float(total)


def verify_ex_02() -> None:
    """Ex. 2: A <= B <=> A & B = A <=> A | B = B em todos os pares de subconjuntos de U={0,1,2,3}."""
    U = {0, 1, 2, 3}
    all_subs = [set(comb) for r in range(len(U) + 1) for comb in combinations(U, r)]
    for A in all_subs:
        for B in all_subs:
            cond_sub = A <= B
            assert cond_sub == ((A & B) == A)
            assert cond_sub == ((A | B) == B)
            assert cond_sub == ((U - B) <= (U - A))


def verify_ex_03() -> float:
    """Ex. 3: políticas com p1 e sem p5 (8), (A Δ B) Δ C = {s2, s4, s5} (3), produto = 24."""
    P = {"p1", "p2", "p3", "p4", "p5"}
    valid_policies = [S for S in powerset(P) if "p1" in S and "p5" not in S]
    assert len(valid_policies) == 8

    A = {"s1", "s2", "s3"}
    B = {"s2", "s3", "s4"}
    C = {"s1", "s2", "s5"}
    left = (A ^ B) ^ C
    right = A ^ (B ^ C)
    assert (A ^ B) == {"s1", "s4"}
    assert (B ^ C) == {"s1", "s3", "s4", "s5"}
    assert left == right == {"s2", "s4", "s5"}

    # Regra de paridade (número ímpar de conjuntos)
    for s in A | B | C:
        count = sum(s in X for X in (A, B, C))
        assert (s in left) == (count % 2 == 1)

    cart = list(product(left, valid_policies))
    assert len(cart) == 24

    # Traps
    assert 2 * 8 == 16
    assert 3 * 16 == 48
    assert 3 * 32 == 96
    return float(len(cart))


def verify_ex_04() -> None:
    """Ex. 4: (a) P(A&B)=P(A)&P(B) V; (b) P(A|B)=P(A)|P(B) F; (c) Ax(B|C)=(AxB)|(AxC) V; (d) AxC=BxC=>A=B F."""
    U = {0, 1, 2}
    all_subs = [frozenset(comb) for r in range(len(U) + 1) for comb in combinations(U, r)]

    def pset(X: frozenset[int]) -> set[frozenset[int]]:
        return {frozenset(c) for r in range(len(X) + 1) for c in combinations(X, r)}

    # (a) Verdadeira para todos A, B <= U
    for A in all_subs:
        for B in all_subs:
            assert pset(A & B) == (pset(A) & pset(B))

    # (b) Falsa: contraexemplo mínimo A={1}, B={2}
    A_b, B_b = frozenset({1}), frozenset({2})
    assert pset(A_b | B_b) != (pset(A_b) | pset(B_b))
    assert frozenset({1, 2}) in pset(A_b | B_b)
    assert frozenset({1, 2}) not in (pset(A_b) | pset(B_b))
    assert len(pset(A_b | B_b)) == 4 and len(pset(A_b) | pset(B_b)) == 3

    # (c) Verdadeira para todos A, B, C <= U
    for A in all_subs:
        for B in all_subs:
            for C in all_subs:
                lhs = set(product(A, B | C))
                rhs = set(product(A, B)) | set(product(A, C))
                assert lhs == rhs

    # (d) Falsa para C=vazio; verdadeira quando C != vazio
    A_d, B_d, C_d = frozenset({1}), frozenset(), frozenset()
    assert set(product(A_d, C_d)) == set(product(B_d, C_d)) == set()
    assert A_d != B_d

    for A in all_subs:
        for B in all_subs:
            for C in all_subs:
                if C and set(product(A, C)) == set(product(B, C)):
                    assert A == B


def verify_ex_05() -> float:
    """Ex. 5: D_a & D_b = D_{ab}; contraexemplo mínimo n=12 para (4,6) e prova de D_2 & D_3 = D_6."""
    # (b) Menor inteiro positivo em (D_4 & D_6) ^ D_24
    diff_4_6 = [
        n for n in range(1, 100)
        if ((n % 4 == 0 and n % 6 == 0) != (n % 24 == 0))
    ]
    assert diff_4_6[0] == 12
    assert 12 % 4 == 0 and 12 % 6 == 0 and 12 % 24 != 0
    assert (12 * 12) % 24 == 0  # 24 | 12^2 mas 24 não divide 12!

    # Sanity check em [1, 36]
    d4_d6 = [n for n in range(1, 37) if n % 4 == 0 and n % 6 == 0]
    d24 = [n for n in range(1, 37) if n % 24 == 0]
    assert d4_d6 == [12, 24, 36]
    assert d24 == [24]

    # (c) D_2 & D_3 = D_6 em [-200, 200]
    for n in range(-200, 201):
        assert (n % 2 == 0 and n % 3 == 0) == (n % 6 == 0)

    d2_d3 = [n for n in range(1, 37) if n % 2 == 0 and n % 3 == 0]
    d6 = [n for n in range(1, 37) if n % 6 == 0]
    assert d2_d3 == d6 == [6, 12, 18, 24, 30, 36]

    # Traps: 24 (em ambos), 6 (não div por 4), 4 (não div por 6), 36 (não mínimo)
    assert 24 % 4 == 0 and 24 % 6 == 0 and 24 % 24 == 0
    assert 6 % 6 == 0 and 6 % 4 != 0
    assert 4 % 4 == 0 and 4 % 6 != 0
    assert 36 in diff_4_6 and 36 > 12
    return 12.0


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap04.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_codewalk_algebra_rede()
    chk_partes = verify_chk_partes_cartesiano()
    verify_worked_example()
    ex01_sum = verify_ex_01()
    verify_ex_02()
    ex03_card = verify_ex_03()
    verify_ex_04()
    ex05_min = verify_ex_05()

    validate_env_numeric_checks({
        "cap04-chk-cardinalidade-partes": chk_partes,
        "cap04-ex-01": ex01_sum,
        "cap04-ex-03": ex03_card,
        "cap04-ex-05": ex05_min,
    })
    print("cap04_verify.py: todas as verificacoes de cap04 passaram com sucesso.")


if __name__ == "__main__":
    main()
