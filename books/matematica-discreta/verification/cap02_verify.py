from __future__ import annotations

import itertools
import json
import os
from typing import Dict, List, Set, Tuple


def implies(p: bool, q: bool) -> bool:
    return (not p) or q


def verify_chk_1() -> None:
    """Checkpoint 1: falso alarme de exists x (F(x) -> A(x)) por vacuidade."""
    domain = ["s1", "s2", "s3"]
    F = {"s1": True, "s2": False, "s3": False}
    A = {"s1": False, "s2": False, "s3": False}

    wrong_query = any(implies(F[x], A[x]) for x in domain)
    right_query = any(F[x] and A[x] for x in domain)
    spurious_witnesses = [x for x in domain if implies(F[x], A[x])]

    assert wrong_query is True
    assert right_query is False
    assert spurious_witnesses == ["s2", "s3"]


def verify_we_2_1() -> None:
    """Exemplo 2.1: sub-rede 3x2 com filtro A(u) -> R(u, v), negacao em cascata e alternancia."""
    B = ["b1", "b2", "b3"]
    C = ["c1", "c2"]
    A = {"b1": True, "b2": True, "b3": False}
    R: Set[Tuple[str, str]] = {("b1", "c1"), ("b2", "c2")}

    phi = any(all(implies(A[u], (u, v) in R) for u in B) for v in C)
    neg_phi = all(any(A[u] and ((u, v) not in R) for u in B) for v in C)
    phi_weak = all(any(implies(A[u], (u, v) in R) for v in C) for u in B)

    assert phi is False
    assert neg_phi is True
    assert neg_phi is (not phi)
    assert phi_weak is True

    # Testemunhas concretas de falha para cada nucleo
    witnesses = {
        v: [u for u in B if A[u] and (u, v) not in R]
        for v in C
    }
    assert witnesses == {"c1": ["b2"], "c2": ["b1"]}
    # b3 inativo satisfaz A(b3) -> R(b3, v) por vacuidade para todo v
    assert all(implies(A["b3"], ("b3", v) in R) for v in C)


def verify_codewalk() -> None:
    """Verifica a logica do codewalk cap02-code-quantificadores em rede 4x3."""
    edges = ["e0", "e1", "e2", "e3"]
    cores = ["n0", "n1", "n2"]
    routes = {
        ("e0", "n0"), ("e0", "n1"),
        ("e1", "n1"), ("e1", "n2"),
        ("e2", "n0"), ("e2", "n2"),
        ("e3", "n0"), ("e3", "n1"),
    }

    weak = all(any((u, v) in routes for v in cores) for u in edges)
    strong = any(all((u, v) in routes for u in edges) for v in cores)
    de_morgan_neg = all(any((u, v) not in routes for u in edges) for v in cores)

    assert weak is True
    assert strong is False
    assert de_morgan_neg is (not strong)

    witnesses = {}
    for v in cores:
        missing = [u for u in edges if (u, v) not in routes]
        if missing:
            witnesses[v] = missing[0]
    assert witnesses == {"n0": "e1", "n1": "e2", "n2": "e0"}

    # Adicionando ("e1", "n0"), n0 torna-se nucleo universal
    routes_plus = routes | {("e1", "n0")}
    assert any(all((u, v) in routes_plus for u in edges) for v in cores) is True


def verify_we_2_2() -> None:
    """Exemplo 2.2: validade semantica da deducao de contingencia e falacia de reuso de IE."""
    # Para a testemunha u0 instanciada de H3, verificamos exaustivamente todas as 16 atribuicoes
    # de (E, C, B, K) em que as premissas instanciadas sao verdadeiras.
    for E, C, B, K in itertools.product([False, True], repeat=4):
        h1 = implies(E, C or B)
        h2 = implies(C, K)
        h3 = E and (not K)
        if h1 and h2 and h3:
            assert not C  # Passo 2 (MT)
            assert E and B  # Passo 3 (MP + SD)

    # Checkpoint 2: em Z, existem testemunhas distintas c1 > 5 e c2 < 3 sem contradicao
    c1, c2 = 6, 2
    assert c1 > 5 and c2 < 3 and c1 != c2


def verify_ex_01() -> float:
    """Ex 1: dominio D = {-3..3}, P(x): x^2 < 5, Q(x): x > 0."""
    D = [-3, -2, -1, 0, 1, 2, 3]
    P = lambda x: x * x < 5
    Q = lambda x: x > 0

    truth_P = [x for x in D if P(x)]
    truth_Q = [x for x in D if Q(x)]
    assert truth_P == [-2, -1, 0, 1, 2]
    assert truth_Q == [1, 2, 3]

    assert all(implies(P(x), Q(x)) for x in D) is False
    assert any(P(x) and Q(x) for x in D) is True

    true_impl = [x for x in D if implies(P(x), Q(x))]
    counterexamples = [x for x in D if P(x) and not Q(x)]
    conjunction = [x for x in D if P(x) and Q(x)]

    assert true_impl == [-3, 1, 2, 3]
    assert counterexamples == [-2, -1, 0]
    assert conjunction == [1, 2]
    assert len(true_impl) + len(counterexamples) == len(D)

    # Expected e traps
    expected = len(true_impl)
    assert expected == 4
    assert len(conjunction) == 2      # trap 1: confundir -> com ^
    assert len(counterexamples) == 3  # trap 2: contar contraexemplos
    assert len(truth_P) == 5          # trap 3: contar apenas P(x)

    return float(expected)


def verify_ex_02() -> None:
    """Ex 2: negacao positiva de Psi1 e Psi2 e contraexemplo minimo 2x2."""
    # Verificacao exaustiva em todos os modelos 2x2 (2 bits para R, 4 bits para V)
    S = [0, 1]
    K = [0, 1]
    for r_bits in itertools.product([False, True], repeat=2):
        for v_bits in itertools.product([False, True], repeat=4):
            R = {s: r_bits[s] for s in S}
            V = {(s, k): v_bits[2 * s + k] for s in S for k in K}

            psi1 = all(implies(R[s], any(V[(s, k)] for k in K)) for s in S)
            neg_psi1_pos = any(R[s] and all(not V[(s, k)] for k in K) for s in S)
            assert (not psi1) == neg_psi1_pos

            psi2 = any(all(implies(R[s], V[(s, k)]) for s in S) for k in K)
            neg_psi2_pos = all(any(R[s] and (not V[(s, k)]) for s in S) for k in K)
            assert (not psi2) == neg_psi2_pos

            # Psi2 sempre implica Psi1
            assert implies(psi2, psi1)

    # Contraexemplo explicito: matriz identidade 2x2 com ambos servidores ativos
    R_ex = {0: True, 1: True}
    V_ex = {(0, 0): True, (0, 1): False, (1, 0): False, (1, 1): True}
    psi1_ex = all(implies(R_ex[s], any(V_ex[(s, k)] for k in K)) for s in S)
    psi2_ex = any(all(implies(R_ex[s], V_ex[(s, k)]) for s in S) for k in K)
    assert psi1_ex is True
    assert psi2_ex is False


def verify_ex_03() -> float:
    """Ex 3: rede 6x4 com L(u, v) iff v <= u <= 2v; custo minimo de reforco para nucleo universal."""
    U = [1, 2, 3, 4, 5, 6]
    V = [1, 2, 3, 4]
    L = lambda u, v: (v <= u) and (u <= 2 * v)

    covered_by_v = {v: [u for u in U if L(u, v)] for v in V}
    missing_by_v = {v: [u for u in U if not L(u, v)] for v in V}

    assert covered_by_v == {
        1: [1, 2],
        2: [2, 3, 4],
        3: [3, 4, 5, 6],
        4: [4, 5, 6],
    }
    assert missing_by_v == {
        1: [3, 4, 5, 6],
        2: [1, 5, 6],
        3: [1, 2],
        4: [1, 2, 3],
    }

    # (a) forall u exists v e unicidade exists! v
    assert all(any(L(u, v) for v in V) for u in U) is True
    unique_nodes = [u for u in U if sum(1 for v in V if L(u, v)) == 1]
    assert unique_nodes == [1]

    # (b) exists v forall u falha
    assert any(all(L(u, v) for u in U) for v in V) is False

    # Sanidade: soma de coberturas + faltantes = |U| * |V|
    assert sum(len(xs) for xs in covered_by_v.values()) == 12
    assert sum(len(xs) for xs in missing_by_v.values()) == 12

    # (c) minimo de novos enlaces
    min_missing = min(len(xs) for xs in missing_by_v.values())
    assert min_missing == 2
    assert len(missing_by_v[3]) == 2

    # Traps verificados
    # Trap 1: ignorar limite inferior v <= u em v = 3 (esqueceria u=2, contando so u=1 -> 1)
    assert len([u for u in U if not (u <= 2 * 3)]) == 0
    assert len(missing_by_v[3]) - 1 == 1
    # Trap 3: escolher v = 2 ou v = 4 (3 faltantes)
    assert len(missing_by_v[2]) == 3 and len(missing_by_v[4]) == 3
    # Trap 4: contar nos ja cobertos por v = 3 (4) ou faltantes em v = 1 (4)
    assert len(covered_by_v[3]) == 4 and len(missing_by_v[1]) == 4

    return float(min_missing)


def verify_ex_04() -> None:
    """Ex 4: distribuicao de quantificadores sobre ^ e v em dominios |D| = 1, 2, 3."""
    for size in (1, 2, 3):
        D = list(range(size))
        b_counter = 0
        c_counter = 0
        for p_bits in itertools.product([False, True], repeat=size):
            for q_bits in itertools.product([False, True], repeat=size):
                P = {x: p_bits[x] for x in D}
                Q = {x: q_bits[x] for x in D}

                # (a) sempre equivalente
                lhs_a = all(P[x] and Q[x] for x in D)
                rhs_a = all(P[x] for x in D) and all(Q[x] for x in D)
                assert lhs_a == rhs_a

                # (b) rhs -> lhs sempre vale; lhs -> rhs falha para size >= 2
                lhs_b = all(P[x] or Q[x] for x in D)
                rhs_b = all(P[x] for x in D) or all(Q[x] for x in D)
                assert implies(rhs_b, lhs_b)
                if lhs_b != rhs_b:
                    b_counter += 1

                # (c) lhs -> rhs sempre vale; rhs -> lhs falha para size >= 2
                lhs_c = any(P[x] and Q[x] for x in D)
                rhs_c = any(P[x] for x in D) and any(Q[x] for x in D)
                assert implies(lhs_c, rhs_c)
                if lhs_c != rhs_c:
                    c_counter += 1

        if size == 1:
            assert b_counter == 0 and c_counter == 0
        else:
            assert b_counter > 0 and c_counter > 0

    # Contraexemplo explicito D = {0, 1}, P = par, Q = impar
    D2 = [0, 1]
    P2 = lambda x: x % 2 == 0
    Q2 = lambda x: x % 2 == 1
    assert all(P2(x) or Q2(x) for x in D2) is True
    assert (all(P2(x) for x in D2) or all(Q2(x) for x in D2)) is False
    assert (any(P2(x) for x in D2) and any(Q2(x) for x in D2)) is True
    assert any(P2(x) and Q2(x) for x in D2) is False


def verify_ex_05() -> None:
    """Ex 5: auditoria de cadeia dedutiva (falacia da negacao do antecedente) e reparo."""
    # (b) Modelo unitario D = {p0} refutando H1, H2, H3 |- exists x R(x)
    A, C, E, R = False, False, True, False
    H1 = implies(A and C, E)
    H2 = implies(not E, R)
    H3 = (not A) or (not C)
    assert H1 is True
    assert H2 is True
    assert H3 is True
    assert R is False

    # (c) Com H3' = exists x (not E(x)), ambas as conclusoes seguem para toda atribuicao de (A, C, E, R)
    valid_models = 0
    for a, c, e, r in itertools.product([False, True], repeat=4):
        h1 = implies(a and c, e)
        h2 = implies(not e, r)
        h3_prime = not e
        if h1 and h2 and h3_prime:
            valid_models += 1
            assert r is True
            assert (not a) or (not c) is True
    assert valid_models == 3  # (F,F), (F,T), (T,F) com E=F e R=T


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
    verify_chk_1()
    verify_we_2_1()
    verify_codewalk()
    verify_we_2_2()
    ex01_val = verify_ex_01()
    verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks({
        "cap02-ex-01": ex01_val,
        "cap02-ex-03": ex03_val,
    })
    print("cap02_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
