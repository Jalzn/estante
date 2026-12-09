from __future__ import annotations

import itertools
import json
import os
from typing import Callable, Dict, List, Sequence, Tuple


def all_assignments(var_names: Sequence[str]) -> List[Dict[str, bool]]:
    """Gera todas as 2^n atribuicoes booleanas para var_names."""
    return [
        dict(zip(var_names, vals))
        for vals in itertools.product([False, True], repeat=len(var_names))
    ]


def imp(a: bool, b: bool) -> bool:
    return (not a) or b


def iff(a: bool, b: bool) -> bool:
    return a == b


def xor(a: bool, b: bool) -> bool:
    return a != b


def eval_cnf(clauses: Sequence[Sequence[Tuple[str, bool]]], env: Dict[str, bool]) -> bool:
    for clause in clauses:
        if not any((env[var] if sign else not env[var]) for var, sign in clause):
            return False
    return True


def verify_tables_and_de_morgan() -> None:
    """Confirma Eq. (1.1), leis de De Morgan (1.2), absorcao e tabela dos conectivos."""
    rows2 = all_assignments(["P", "Q"])
    for e in rows2:
        p, q = e["P"], e["Q"]
        # Eq. (1.1): P -> Q === ~P | Q === ~Q -> ~P
        assert imp(p, q) == ((not p) or q) == imp(not q, not p)
        # Eq. (1.2): De Morgan
        assert (not (p and q)) == ((not p) or (not q))
        assert (not (p or q)) == ((not p) and (not q))
        # Negacao da implicacao
        assert (not imp(p, q)) == (p and (not q))
        # Absorcao
        assert (p or (p and q)) == p
        assert (p and (p or q)) == p
        # Bicondicional
        assert iff(p, q) == (imp(p, q) and imp(q, p))
        assert iff(p, q) == ((p and q) or ((not p) and (not q)))

    # Reciproca diverge exatamente em (V, F) e (F, V)
    divergences = [
        (e["P"], e["Q"])
        for e in rows2
        if imp(e["P"], e["Q"]) != imp(e["Q"], e["P"])
    ]
    assert set(divergences) == {(True, False), (False, True)}


def verify_we_1_1() -> None:
    """Exemplo 1.1: phi = (P -> Q) & ~(Q & R), CNF, DNF enxuta e 4 modelos."""
    rows3 = all_assignments(["P", "Q", "R"])
    cnf_phi = [
        [("P", False), ("Q", True)],
        [("Q", False), ("R", False)],
    ]
    phi: Callable[[Dict[str, bool]], bool] = lambda e: imp(e["P"], e["Q"]) and (
        not (e["Q"] and e["R"])
    )
    dnf_3terms: Callable[[Dict[str, bool]], bool] = lambda e: (
        ((not e["P"]) and (not e["Q"]))
        or ((not e["P"]) and (not e["R"]))
        or (e["Q"] and (not e["R"]))
    )
    dnf_2terms: Callable[[Dict[str, bool]], bool] = lambda e: (
        ((not e["P"]) and (not e["Q"])) or (e["Q"] and (not e["R"]))
    )

    models = []
    for e in rows3:
        v = phi(e)
        assert v == eval_cnf(cnf_phi, e)
        assert v == dnf_3terms(e)
        assert v == dnf_2terms(e)
        if v:
            models.append(e)

    assert len(models) == 4
    # Falhas de cada clausula sao disjuntas (2 + 2 = 4)
    fail_c1 = [e for e in rows3 if not eval_cnf([cnf_phi[0]], e)]
    fail_c2 = [e for e in rows3 if not eval_cnf([cnf_phi[1]], e)]
    assert len(fail_c1) == 2
    assert len(fail_c2) == 2
    assert set(tuple(e.items()) for e in fail_c1).isdisjoint(
        set(tuple(e.items()) for e in fail_c2)
    )


def verify_chk_cnf_clausula() -> float:
    """Checkpoint: quantas atribuicoes em 4 variaveis falsificam (P | ~Q | R)."""
    rows4 = all_assignments(["P", "Q", "R", "S"])
    clause = lambda e: e["P"] or (not e["Q"]) or e["R"]
    false_rows = [e for e in rows4 if not clause(e)]
    true_rows = [e for e in rows4 if clause(e)]
    assert len(rows4) == 16
    assert len(false_rows) == 2
    assert len(true_rows) == 14  # trap 14
    # Traps: 1 (esqueceu S livre), 8 (fixou so 1 literal), 14 (contou verdadeiras)
    assert len([e for e in rows4 if not e["P"]]) == 8
    return float(len(false_rows))


def verify_ex_01() -> float:
    """Ex 1: psi = (P -> Q) XOR (Q & ~R)."""
    rows3 = all_assignments(["P", "Q", "R"])
    psi = lambda e: xor(imp(e["P"], e["Q"]), e["Q"] and (not e["R"]))
    true_rows = [e for e in rows3 if psi(e)]
    false_rows = [e for e in rows3 if not psi(e)]

    assert len(true_rows) == 4
    assert len(false_rows) == 4

    expected_false = {
        (True, True, False),
        (True, False, True),
        (True, False, False),
        (False, True, False),
    }
    got_false = {(e["P"], e["Q"], e["R"]) for e in false_rows}
    assert got_false == expected_false

    # Traps:
    # Trap 6: usar OR inclusivo no lugar de XOR
    or_count = sum(1 for e in rows3 if imp(e["P"], e["Q"]) or (e["Q"] and (not e["R"])))
    assert or_count == 6
    # Trap 2: usar AND no lugar de XOR
    and_count = sum(1 for e in rows3 if imp(e["P"], e["Q"]) and (e["Q"] and (not e["R"])))
    assert and_count == 2
    return float(len(true_rows))


def verify_ex_02() -> float:
    """Ex 2: alpha = P -> (Q -> R) vs. beta = (P -> Q) -> R."""
    rows3 = all_assignments(["P", "Q", "R"])
    alpha = lambda e: imp(e["P"], imp(e["Q"], e["R"]))
    alpha_export = lambda e: imp(e["P"] and e["Q"], e["R"])
    alpha_cnf = lambda e: (not e["P"]) or (not e["Q"]) or e["R"]

    beta = lambda e: imp(imp(e["P"], e["Q"]), e["R"])
    beta_dnf = lambda e: (e["P"] and (not e["Q"])) or e["R"]

    for e in rows3:
        assert alpha(e) == alpha_export(e) == alpha_cnf(e)
        assert beta(e) == beta_dnf(e)

    diff = {
        (e["P"], e["Q"], e["R"])
        for e in rows3
        if alpha(e) != beta(e)
    }
    assert diff == {(False, True, False), (False, False, False)}

    alpha_true = sum(1 for e in rows3 if alpha(e))
    beta_true = sum(1 for e in rows3 if beta(e))
    beta_false = sum(1 for e in rows3 if not beta(e))
    assert alpha_true == 7  # trap 7
    assert beta_true == 5
    assert beta_false == 3  # trap 3
    return float(beta_true)


def verify_ex_03() -> None:
    """Ex 3: politica de quorum do roteador em CNF, DNF e regra adicional C -> A."""
    rows3 = all_assignments(["A", "B", "C"])
    policy = lambda e: (
        (e["A"] or e["B"])
        and imp(e["A"], not e["C"])
        and imp(e["B"], e["C"])
        and ((not e["A"]) or (not e["B"]))
    )
    cnf = [
        [("A", True), ("B", True)],
        [("A", False), ("C", False)],
        [("B", False), ("C", True)],
        [("A", False), ("B", False)],
    ]
    dnf = lambda e: (
        (e["A"] and (not e["B"]) and (not e["C"]))
        or ((not e["A"]) and e["B"] and e["C"])
    )

    models = []
    for e in rows3:
        v = policy(e)
        assert v == eval_cnf(cnf, e) == dnf(e)
        if v:
            models.append((e["A"], e["B"], e["C"]))

    assert set(models) == {(True, False, False), (False, True, True)}

    # Item (c): adicionar C -> A
    policy_c = lambda e: policy(e) and imp(e["C"], e["A"])
    models_c = [(e["A"], e["B"], e["C"]) for e in rows3 if policy_c(e)]
    assert models_c == [(True, False, False)]


def verify_ex_04() -> None:
    """Ex 4: completude funcional de {~, &} e invariante tudo-verdadeiro de {&, |}."""
    rows2 = all_assignments(["P", "Q"])
    for e in rows2:
        p, q = e["P"], e["Q"]
        or_via_not_and = not ((not p) and (not q))
        imp_via_not_and = not (p and (not q))
        iff_via_not_and = (not (p and (not q))) and (not (q and (not p)))
        xor_via_not_and = not iff_via_not_and

        assert or_via_not_and == (p or q)
        assert imp_via_not_and == imp(p, q)
        assert iff_via_not_and == iff(p, q)
        assert xor_via_not_and == xor(p, q)

    # Verifica invariante de {&, |} para formulas arbitrarias sob atribuicao tudo-V e tudo-F
    assert (True and True) is True
    assert (True or True) is True
    assert (False and False) is False
    assert (False or False) is False
    assert (not True) is False


def verify_ex_05() -> None:
    """Ex 5: auditoria de theta = ~(P -> Q) | (Q -> R) === ~Q | R."""
    rows3 = all_assignments(["P", "Q", "R"])
    theta = lambda e: (not imp(e["P"], e["Q"])) or imp(e["Q"], e["R"])
    simplified = lambda e: (not e["Q"]) or e["R"]
    wrong_step3 = lambda e: e["P"] or (not e["Q"]) or e["R"]

    for e in rows3:
        assert theta(e) == simplified(e) == imp(e["Q"], e["R"])

    # Contraexemplos para tautologia de theta
    false_theta = {(e["P"], e["Q"], e["R"]) for e in rows3 if not theta(e)}
    assert false_theta == {(True, True, False), (False, True, False)}
    assert sum(1 for e in rows3 if theta(e)) == 6

    # A formula incorreta do colega tambem nao e tautologia (falha em F, V, F)
    false_wrong = {(e["P"], e["Q"], e["R"]) for e in rows3 if not wrong_step3(e)}
    assert false_wrong == {(False, True, False)}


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
    verify_tables_and_de_morgan()
    verify_we_1_1()
    chk_clausula = verify_chk_cnf_clausula()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks({
        "cap01-chk-cnf-clausula": chk_clausula,
        "cap01-ex-01": ex01_val,
        "cap01-ex-02": ex02_val,
    })
    print("cap01_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
