from __future__ import annotations

import json
import math
import os
from fractions import Fraction


def bij_n_to_z(n: int) -> int:
    """Equação (7.1): bijeção explícita N -> Z."""
    assert n >= 0
    return n // 2 if n % 2 == 0 else -(n + 1) // 2


def inv_z_to_n(z: int) -> int:
    """Inversa explícita Z -> N da Equação (7.1)."""
    return 2 * z if z >= 0 else -2 * z - 1


def cantor_pair(m: int, n: int) -> int:
    """Equação (7.2): função de pareamento de Cantor N x N -> N."""
    assert m >= 0 and n >= 0
    s = m + n
    return s * (s + 1) // 2 + n


def cantor_unpair(k: int) -> tuple[int, int]:
    """Inversa exata N -> N x N da função de pareamento de Cantor."""
    assert k >= 0
    s = (math.isqrt(8 * k + 1) - 1) // 2
    t_s = s * (s + 1) // 2
    n = k - t_s
    return (s - n, n)


def enumerate_q_pos(limit: int) -> list[tuple[int, int]]:
    """Enumeração sem duplicatas de Q+ por diagonais s = p + q crescentes."""
    rationals: list[tuple[int, int]] = []
    s = 2
    while len(rationals) < limit:
        for p in range(1, s):
            q = s - p
            if math.gcd(p, q) == 1:
                rationals.append((p, q))
                if len(rationals) == limit:
                    break
        s += 1
    return rationals


def antidiagonal_digits(rows: list[str]) -> str:
    """Equação (7.4): regra anti-diagonal segura em {3, 7}."""
    return "".join("7" if row[k] == "3" else "3" for k, row in enumerate(rows))


def verify_codewalk_and_core_bijections() -> None:
    """Verifica o codewalk executável e as propriedades centrais das Eq. (7.1)-(7.5)."""
    # Bijeção N <-> Z em faixa ampla
    for n in range(1000):
        z = bij_n_to_z(n)
        assert inv_z_to_n(z) == n
    for z in range(-500, 501):
        n = inv_z_to_n(z)
        assert bij_n_to_z(n) == z
    assert [bij_n_to_z(n) for n in range(6)] == [0, -1, 1, -2, 2, -3]

    # Pareamento de Cantor e inversa exata
    seen_k: set[int] = set()
    for m in range(50):
        for n in range(50):
            k = cantor_pair(m, n)
            assert k not in seen_k
            seen_k.add(k)
            assert cantor_unpair(k) == (m, n)
    for k in range(2000):
        m, n = cantor_unpair(k)
        assert cantor_pair(m, n) == k

    # Fronteiras citadas na prosa
    assert cantor_pair(0, 0) == 0
    assert cantor_pair(1, 0) == 1
    assert cantor_pair(0, 1) == 2
    assert cantor_pair(2, 0) == 3
    assert cantor_pair(1, 1) == 4
    assert cantor_pair(0, 2) == 5

    # Enumeração de Q+ (Eq. 7.3 e codewalk)
    q9 = enumerate_q_pos(9)
    assert q9 == [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (2, 3), (3, 2), (4, 1)]
    # Garantir injetividade como valores racionais
    fracs = [Fraction(p, q) for p, q in enumerate_q_pos(200)]
    assert len(set(fracs)) == 200

    # Codewalk sample_rows
    sample_rows = ["14159", "33333", "50000", "27182", "61803"]
    anti = antidiagonal_digits(sample_rows)
    assert anti == "37337"
    for k, row in enumerate(sample_rows):
        assert anti[k] != row[k]
        assert anti[k] in {"3", "7"}

    # Bijeção algébrica R <-> (0, 1): phi(t) = 1/2 + t / (2*(1 + |t|))
    for t in [-100.0, -3.5, -1.0, 0.0, 0.5, 4.0, 250.0]:
        u = 0.5 + t / (2.0 * (1.0 + abs(t)))
        assert 0.0 < u < 1.0
        s = 2.0 * u - 1.0
        t_back = s / (1.0 - abs(s))
        assert abs(t_back - t) < 1e-12

    # Checkpoint 2 (sem numeric_check): A = {1,2,3}, f(1)={1,3}, f(2)={3}, f(3)={1,2}
    f_fin = {1: {1, 3}, 2: {3}, 3: {1, 2}}
    d_set = {a for a in f_fin if a not in f_fin[a]}
    assert d_set == {2, 3}
    assert d_set not in f_fin.values()


def verify_worked_example() -> None:
    """Exemplo 7.1: f(9) = -5, f^-1(-5) = 9, pi(3, 2) = 17 e pi^-1(25) = (2, 4)."""
    assert bij_n_to_z(9) == -5
    assert inv_z_to_n(-5) == 9
    assert cantor_pair(3, 2) == 17
    assert cantor_unpair(25) == (2, 4)
    assert cantor_pair(2, 4) == 25
    # Diagonais T_6 = 21 <= 25 < 28 = T_7
    assert 6 * 7 // 2 == 21
    assert 7 * 8 // 2 == 28


def verify_chk_pareamento() -> float:
    """Checkpoint 1: pi(2, 5) = 33 e armadilhas 30, 26, 35."""
    val = cantor_pair(2, 5)
    assert val == 33
    assert cantor_unpair(33) == (2, 5)
    # Conferir que as armadilhas correspondem aos erros descritos
    s = 2 + 5
    t_s = s * (s + 1) // 2
    assert t_s == 28
    assert t_s + 2 == 30        # somou m em vez de n
    assert s * (s - 1) // 2 + 5 == 26  # usou T_{s-1}
    assert s * 5 == 35          # multiplicou s * n
    return float(val)


def verify_ex_01() -> float:
    """Ex. 1: b(n) = 3*f(n), b(14) = 21, b(15) = -24, b^-1(-18) = 11."""
    def b(n: int) -> int:
        return 3 * bij_n_to_z(n)

    assert b(14) == 21
    assert b(15) == -24
    k = inv_z_to_n(-18 // 3)
    assert k == 11
    assert b(k) == -18
    # Traps
    assert b(12) == 18
    assert inv_z_to_n(-18) == 35
    assert b(10) == 15
    return float(k)


def verify_ex_02() -> None:
    """Ex. 2: bijeção explícita h: [0, 1] -> (0, 1) usando S = {1/2, 1/3, ...}."""
    def h(x: Fraction) -> Fraction:
        if x == Fraction(0, 1):
            return Fraction(1, 2)
        if x == Fraction(1, 1):
            return Fraction(1, 3)
        if x.numerator == 1 and x.denominator >= 2:
            return Fraction(1, x.denominator + 2)
        return x

    # Verificar sobre amostras de S, extremos e pontos fora de S
    domain_sample = (
        [Fraction(0, 1), Fraction(1, 1)]
        + [Fraction(1, n) for n in range(2, 50)]
        + [Fraction(2, 5), Fraction(3, 7), Fraction(5, 6), Fraction(7, 10)]
    )
    images = [h(x) for x in domain_sample]
    # Todas as imagens em (0, 1) e todas distintas
    assert all(Fraction(0, 1) < y < Fraction(1, 1) for y in images)
    assert len(set(images)) == len(domain_sample)
    # Sanity check mencionado na solução
    five_in = [Fraction(0, 1), Fraction(1, 1), Fraction(1, 2), Fraction(1, 3), Fraction(1, 4)]
    five_out = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 4), Fraction(1, 5), Fraction(1, 6)]
    assert [h(x) for x in five_in] == five_out
    assert h(Fraction(2, 5)) == Fraction(2, 5)


def verify_ex_03() -> float:
    """Ex. 3: lista de Q+ nas diagonais s = 2..6 e índice k = 13 para 3/4."""
    by_diag: dict[int, tuple[list[tuple[int, int]], list[tuple[int, int]]]] = {}
    for s in range(2, 7):
        kept: list[tuple[int, int]] = []
        dropped: list[tuple[int, int]] = []
        for p in range(1, s):
            q = s - p
            if math.gcd(p, q) == 1:
                kept.append((p, q))
            else:
                dropped.append((p, q))
        by_diag[s] = (kept, dropped)

    assert by_diag[2] == ([(1, 1)], [])
    assert by_diag[3] == ([(1, 2), (2, 1)], [])
    assert by_diag[4] == ([(1, 3), (3, 1)], [(2, 2)])
    assert by_diag[5] == ([(1, 4), (2, 3), (3, 2), (4, 1)], [])
    assert by_diag[6] == ([(1, 5), (5, 1)], [(2, 4), (3, 3), (4, 2)])

    all_dropped = sum((d for _, d in by_diag.values()), [])
    assert all_dropped == [(2, 2), (2, 4), (3, 3), (4, 2)]
    assert len(all_dropped) == 4

    q_list = enumerate_q_pos(20)
    assert q_list[11] == (1, 6)
    assert q_list[12] == (2, 5)
    assert q_list[13] == (3, 4)
    idx = q_list.index((3, 4))
    assert idx == 13

    # Sanity check: 18 pares brutos até (3,4) - 4 descartados = 14 elementos -> índice 13
    raw_pairs = [(p, s - p) for s in range(2, 8) for p in range(1, s)]
    raw_idx_0 = raw_pairs.index((3, 4))
    assert raw_idx_0 == 17      # trap 17 (sem descartar, 0-based)
    assert raw_idx_0 + 1 == 18  # trap 18 (sem descartar, 1-based)
    assert raw_idx_0 + 1 - len(all_dropped) - 1 == 13
    return float(idx)


def verify_ex_04() -> None:
    """Ex. 4: bijeção binária beta: P_fin(N) -> N e intercalação A U B."""
    def beta(subset: set[int]) -> int:
        return sum(1 << k for k in subset)

    def beta_inv(n: int) -> set[int]:
        res: set[int] = set()
        bit = 0
        while n > 0:
            if n & 1:
                res.add(bit)
            n >>= 1
            bit += 1
        return res

    # Verificar bijeção exata em 0..511
    for n in range(512):
        s = beta_inv(n)
        assert beta(s) == n

    # Sanity check da solução
    assert beta(set()) == 0
    assert beta({0}) == 1
    assert beta({1}) == 2
    assert beta({0, 1}) == 3
    assert beta({2}) == 4
    assert beta({0, 2}) == 5

    # Intercalação com interseção não vazia (A = pares, B = múltiplos de 3)
    a_seq = [2 * k for k in range(30)]
    b_seq = [3 * k for k in range(30)]
    c_seq: list[int] = []
    for k in range(30):
        c_seq.append(a_seq[k])
        c_seq.append(b_seq[k])
    union_elems = set(a_seq) | set(b_seq)
    r_map = {x: c_seq.index(x) for x in union_elems}
    # r é injetiva
    assert len(set(r_map.values())) == len(union_elems)


def verify_ex_05() -> float:
    """Ex. 5: conjunto diagonal D = {} para g(n) = {n} e prefixo anti-diagonal 37337."""
    # Parte (b): D = {n in N | n not in {n}} = vazio em amostra finita
    d_sample = {n for n in range(100) if n not in {n}}
    assert d_sample == set()

    # Parte (c): linhas da lista
    rows = ["50000", "33333", "25000", "12345", "87653"]
    diag = "".join(row[k] for k, row in enumerate(rows))
    assert diag == "53043"  # trap: diagonal original
    anti = antidiagonal_digits(rows)
    assert anti == "37337"
    val = int(anti)
    assert val == 37337

    # Verificar demais armadilhas
    inverted = "".join("3" if row[k] == "3" else "7" for k, row in enumerate(rows))
    assert int(inverted) == 73773
    plus_one = "".join(str((int(ch) + 1) % 10) for ch in diag)
    assert int(plus_one) == 64154

    # Sanity check: difere de cada linha na posição k
    for k, row in enumerate(rows):
        assert anti[k] != row[k]

    return float(val)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap07.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_codewalk_and_core_bijections()
    verify_worked_example()
    chk_val = verify_chk_pareamento()
    ex01_val = verify_ex_01()
    verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap07-chk-pareamento-inverso": chk_val,
        "cap07-ex-01": ex01_val,
        "cap07-ex-03": ex03_val,
        "cap07-ex-05": ex05_val,
    })
    print("cap07_verify.py: todas as verificacoes de cap07 passaram com sucesso.")


if __name__ == "__main__":
    main()
