from __future__ import annotations

import itertools
import json
import os


def tile_board(
    size: int,
    top: int,
    left: int,
    mr: int,
    mc: int,
    board: list[list[int]],
    tid: int,
) -> int:
    """Pavimenta tabuleiro 2^n x 2^n com casa (mr, mc) removida usando triminós em L."""
    if size == 2:
        for r in range(top, top + 2):
            for c in range(left, left + 2):
                if (r, c) != (mr, mc):
                    board[r][c] = tid
        return tid + 1

    half = size // 2
    mid_r, mid_c = top + half, left + half
    quad = (0 if mr < mid_r else 2) + (0 if mc < mid_c else 1)
    centers = [
        (mid_r - 1, mid_c - 1),
        (mid_r - 1, mid_c),
        (mid_r, mid_c - 1),
        (mid_r, mid_c),
    ]
    cur_tid, tid = tid, tid + 1
    for q, (cr, cc) in enumerate(centers):
        if q != quad:
            board[cr][cc] = cur_tid

    origins = [(top, left), (top, mid_c), (mid_r, left), (mid_r, mid_c)]
    for q, (qr, qc) in enumerate(origins):
        sub_r, sub_c = (mr, mc) if q == quad else centers[q]
        tid = tile_board(half, qr, qc, sub_r, sub_c, board, tid)
    return tid


def verify_tiling(n: int, mr: int, mc: int) -> int:
    """Valida cobertura completa sem sobreposição e geometria em L de cada triminó."""
    size = 1 << n
    board = [[0] * size for _ in range(size)]
    used = tile_board(size, 0, 0, mr, mc, board, 1) - 1
    assert used == (4**n - 1) // 3
    assert board[mr][mc] == 0

    cells: dict[int, list[tuple[int, int]]] = {}
    for r in range(size):
        for c in range(size):
            if (r, c) != (mr, mc):
                val = board[r][c]
                assert 1 <= val <= used
                cells.setdefault(val, []).append((r, c))

    assert len(cells) == used
    for pts in cells.values():
        assert len(pts) == 3
        rs = [r for r, _ in pts]
        cs = [c for _, c in pts]
        assert max(rs) - min(rs) == 1 and max(cs) - min(cs) == 1
    return used


def decompose_3_5(n: int) -> tuple[int, int]:
    """Decomposição por indução forte n = 3a + 5b para todo n >= 8."""
    bases = {8: (1, 1), 9: (3, 0), 10: (0, 2)}
    if n in bases:
        return bases[n]
    assert n > 10
    a, b = decompose_3_5(n - 3)
    return (a + 1, b)


def decompose_4_5(n: int) -> tuple[int, int]:
    """Decomposição por indução forte n = 4a + 5b para todo n >= 12."""
    bases = {12: (3, 0), 13: (2, 1), 14: (1, 2), 15: (0, 3)}
    if n in bases:
        return bases[n]
    assert n > 15
    a, b = decompose_4_5(n - 4)
    return (a + 1, b)


def verify_codewalk_and_core_identities() -> None:
    """Verifica o codewalk executável, Eq. (8.4), soma de ímpares e indução estrutural."""
    # Soma dos primeiros n ímpares = n^2
    for n in range(1, 100):
        assert sum(2 * i + 1 for i in range(n)) == n * n

    # Pavimentação por triminós: todos os furos para n=1,2,3 e amostra para n=4
    for n in (1, 2, 3):
        size = 1 << n
        expected = (4**n - 1) // 3
        for r in range(size):
            for c in range(size):
                assert verify_tiling(n, r, c) == expected
    assert verify_tiling(4, 0, 0) == 85
    assert verify_tiling(4, 7, 11) == 85

    # Recorrência Eq. (8.4): T(1)=1, T(2)=5, T(3)=21
    t = 1
    for n in range(1, 12):
        assert t == (4**n - 1) // 3
        assert (4**n - 1) % 3 == 0
        t = 4 * t + 1

    # Árvores binárias cheias geradas recursivamente: L(T) = I(T) + 1 e V(T) = 2*I(T) + 1
    # Representação: None = folha; (left, right) = nó interno
    trees_by_internals: dict[int, list[object]] = {0: [None]}
    for internal_count in range(1, 7):
        gen: list[object] = []
        for left_i in range(internal_count):
            right_i = internal_count - 1 - left_i
            for lt in trees_by_internals[left_i]:
                for rt in trees_by_internals[right_i]:
                    gen.append((lt, rt))
        trees_by_internals[internal_count] = gen

    def count_leaves_internals(tree: object) -> tuple[int, int]:
        if tree is None:
            return (1, 0)
        lt, rt = tree  # type: ignore[misc]
        ll, li = count_leaves_internals(lt)
        rl, ri = count_leaves_internals(rt)
        return (ll + rl, li + ri + 1)

    for i_expected, tree_list in trees_by_internals.items():
        for tree in tree_list:
            leaves, internals = count_leaves_internals(tree)
            assert internals == i_expected
            assert leaves == internals + 1
            assert leaves + internals == 2 * internals + 1

    # Teste mencionado na prosa: I = 6 => L = 7, V = 13
    assert 6 + 1 == 7 and 7 + 6 == 13


def verify_worked_example() -> None:
    """Exemplo 8.1: 3a + 5b = n para todo n >= 8, n = 17 = 3(4)+5(1), n = 7 impossível."""
    # n = 7 impossível
    possible_le_15 = {
        3 * a + 5 * b
        for a in range(6)
        for b in range(4)
        if 3 * a + 5 * b <= 15
    }
    assert 7 not in possible_le_15
    assert {8, 9, 10}.issubset(possible_le_15)

    # Indução forte para 8..200
    for n in range(8, 201):
        a, b = decompose_3_5(n)
        assert a >= 0 and b >= 0 and 3 * a + 5 * b == n

    assert decompose_3_5(8) == (1, 1)
    assert decompose_3_5(9) == (3, 0)
    assert decompose_3_5(10) == (0, 2)
    assert decompose_3_5(17) == (4, 1)


def verify_chk_folhas() -> float:
    """Checkpoint 2: árvore cheia com V = 19 nós tem I = 9 e L = 10."""
    v = 19
    assert (v - 1) % 2 == 0
    internals = (v - 1) // 2
    leaves = internals + 1
    assert internals == 9
    assert leaves == 10
    assert leaves + internals == v
    # Traps: 9 (internos), 18 (V - 1), 20 (V + 1)
    assert v - 1 == 18
    assert v + 1 == 20
    return float(leaves)


def verify_ex_01() -> float:
    """Ex. 1: sum_{i=0}^n 2^i = 2^{n+1} - 1; para n = 9 vale 1023."""
    for n in range(0, 30):
        assert sum(1 << i for i in range(n + 1)) == (1 << (n + 1)) - 1
    val = sum(1 << i for i in range(10))
    assert val == 1023
    # Traps
    assert (1 << 9) - 1 == 511
    assert (1 << 10) == 1024
    assert sum(1 << i for i in range(1, 10)) == 1022
    return float(val)


def verify_ex_02() -> float:
    """Ex. 2: decomposição 4a + 5b = n; limiar exato n_0 = 12 e 11 impossível."""
    achievable = {
        4 * a + 5 * b
        for a in range(10)
        for b in range(10)
        if 4 * a + 5 * b <= 30
    }
    assert 11 not in achievable
    for n in range(12, 31):
        assert n in achievable

    for n in range(12, 201):
        a, b = decompose_4_5(n)
        assert a >= 0 and b >= 0 and 4 * a + 5 * b == n

    assert decompose_4_5(12) == (3, 0)
    assert decompose_4_5(13) == (2, 1)
    assert decompose_4_5(14) == (1, 2)
    assert decompose_4_5(15) == (0, 3)
    assert decompose_4_5(16) == (4, 0)
    assert decompose_4_5(23) == (2, 3)
    return 12.0


def verify_ex_03() -> float:
    """Ex. 3: recorrência a_n = a_{n-1} + a_{n-2} + a_{n-3}, a_n < 2^n para n >= 2, a_7 = 68."""
    seq = [1, 2, 3]
    for _ in range(3, 35):
        seq.append(seq[-1] + seq[-2] + seq[-3])

    assert seq[0] == 1 and not (seq[0] < 1)
    assert seq[1] == 2 and not (seq[1] < 2)
    assert seq[2] == 3 < 4
    assert seq[3] == 6 < 8
    assert seq[4] == 11 < 16
    assert seq[5] == 20 < 32
    assert seq[6] == 37 < 64
    assert seq[7] == 68 < 128
    assert seq[8] == 125 < 256

    for n in range(2, len(seq)):
        assert seq[n] < (1 << n)

    # Traps: 37 (a_6), 125 (a_8), 57 (a_6 + a_5)
    assert seq[6] + seq[5] == 57
    return float(seq[7])


def verify_ex_04() -> None:
    """Ex. 4: gramática F de fórmulas proposicionais totalmente parentetizadas."""
    # Construção por profundidade até 3 para validar (a) e contraexemplo (b)
    # Representação: ("var", name) | ("not", sub) | ("bin", op, left, right)
    def stats(formula: tuple[object, ...]) -> tuple[int, int, int, int, int]:
        """Retorna (E, D, C_total, C_bin, A)."""
        tag = formula[0]
        if tag == "var":
            return (0, 0, 0, 0, 1)
        if tag == "not":
            e, d, c, cb, a = stats(formula[1])  # type: ignore[arg-type]
            return (e + 1, d + 1, c + 1, cb, a)
        assert tag == "bin"
        e1, d1, c1, cb1, a1 = stats(formula[2])  # type: ignore[arg-type]
        e2, d2, c2, cb2, a2 = stats(formula[3])  # type: ignore[arg-type]
        return (e1 + e2 + 1, d1 + d2 + 1, c1 + c2 + 1, cb1 + cb2 + 1, a1 + a2)

    atoms: list[tuple[object, ...]] = [("var", "p"), ("var", "q"), ("var", "r")]
    level0 = list(atoms)
    level1 = list(level0) + [("not", f) for f in level0] + [
        ("bin", "->", f, g) for f, g in itertools.product(level0[:2], repeat=2)
    ]
    level2 = list(level1) + [("not", f) for f in level1] + [
        ("bin", "&", f, g) for f, g in itertools.product(level1[:5], repeat=2)
    ]

    for form in level2:
        e, d, c, cb, a = stats(form)
        # (a) Verdadeira para toda fórmula
        assert e == d == c
        # Relação correta com conectivos binários
        assert a == cb + 1

    # (b) Contraexemplo mínimo: (~p)
    ce = ("not", ("var", "p"))
    e, d, c, cb, a = stats(ce)
    assert (e, d, c, cb, a) == (1, 1, 1, 0, 1)
    assert a != c + 1

    # Sanity check da solução: ((~p) -> (q & r))
    sc = ("bin", "->", ("not", ("var", "p")), ("bin", "&", ("var", "q"), ("var", "r")))
    assert stats(sc) == (3, 3, 3, 2, 3)


def verify_ex_05() -> float:
    """Ex. 5: paridade de cubos, |P(A)| = 2^n e 126 subconjuntos próprios não vazios para n = 7."""
    # Paridade de cubos em faixa ampla
    for p in range(-100, 101):
        assert ((p**3) % 2 == 0) == (p % 2 == 0)

    # Não há solução inteira positiva p^3 = 2 q^3 em faixa finita
    cubes = {k**3 for k in range(1, 200)}
    for q in range(1, 100):
        assert 2 * (q**3) not in cubes

    # |P(A)| = 2^n por enumeração direta para n = 0..7
    for n in range(8):
        subsets = [
            s
            for r in range(n + 1)
            for s in itertools.combinations(range(n), r)
        ]
        assert len(subsets) == (1 << n)
        if n == 7:
            proper_nonempty = [s for s in subsets if 0 < len(s) < n]
            assert len(proper_nonempty) == 126

    # Sanity checks da solução
    assert (1 << 2) - 2 == 2
    assert (1 << 3) - 2 == 6
    # Traps: 128 (2^7), 127 (2^7 - 1), 62 (2^6 - 2)
    assert (1 << 7) == 128
    assert (1 << 7) - 1 == 127
    assert (1 << 6) - 2 == 62
    return 126.0


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap08.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_codewalk_and_core_identities()
    verify_worked_example()
    chk_val = verify_chk_folhas()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap08-chk-folhas-arvore": chk_val,
        "cap08-ex-01": ex01_val,
        "cap08-ex-02": ex02_val,
        "cap08-ex-03": ex03_val,
        "cap08-ex-05": ex05_val,
    })
    print("cap08_verify.py: todas as verificacoes de cap08 passaram com sucesso.")


if __name__ == "__main__":
    main()
