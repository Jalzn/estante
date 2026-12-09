from __future__ import annotations

import json
import math
import os
from collections import deque
from fractions import Fraction


def binary_search_verified(arr: list[int], target: int) -> tuple[int | None, int]:
    """Busca binária com auditoria do invariante I_BB e do variante V_BB; retorna (índice, iterações)."""
    n = len(arr)
    assert all(arr[i] <= arr[i + 1] for i in range(n - 1))
    lo, hi = 0, n - 1
    present = target in arr
    assert 0 <= lo <= hi + 1 <= n and ((target in arr[lo:hi + 1]) == present)
    iters = 0
    while lo <= hi:
        iters += 1
        prev_v = hi - lo + 1
        mid = (lo + hi) // 2
        assert 0 <= mid < n
        if arr[mid] == target:
            return mid, iters
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
        new_v = hi - lo + 1
        assert 0 <= new_v <= prev_v // 2 and new_v < prev_v
        assert 0 <= lo <= hi + 1 <= n
        assert (target in arr[lo:hi + 1]) == present
    assert lo == hi + 1 and not present
    return None, iters


def fast_exp_verified(x: int, n0: int) -> tuple[int, list[tuple[int, int, int]]]:
    """Exponenciação rápida com auditoria de I_exp e V_exp; retorna (x**n0, trilha de estados)."""
    assert n0 >= 0
    expected = x ** n0
    r, b, e = 1, x, n0
    trace: list[tuple[int, int, int]] = [(r, b, e)]
    assert r * (b ** e) == expected and e >= 0
    while e > 0:
        prev_e = e
        if e % 2 == 1:
            r *= b
        b *= b
        e //= 2
        assert 0 <= e < prev_e and e == prev_e // 2
        assert r * (b ** e) == expected
        trace.append((r, b, e))
    assert e == 0 and r == expected
    return r, trace


def verify_codewalk_and_core_algorithms() -> None:
    """Verifica o codewalk executável e os teoremas centrais do cap09 em faixa ampla."""
    # Casos de fronteira da busca binária: n = 0, n = 1, n até 65
    idx0, it0 = binary_search_verified([], 42)
    assert idx0 is None and it0 == 0

    idx1_hit, it1_hit = binary_search_verified([7], 7)
    assert idx1_hit == 0 and it1_hit == 1
    idx1_miss, it1_miss = binary_search_verified([7], 8)
    assert idx1_miss is None and it1_miss == 1

    for n in range(1, 66):
        arr = [2 * i for i in range(n)]
        max_bound = int(math.floor(math.log2(n))) + 1
        for target in [-1, 0, 1, n - 1, n, 2 * (n - 1), 2 * n]:
            idx, iters = binary_search_verified(arr, target)
            assert iters <= max_bound
            if target in arr:
                assert idx is not None and arr[idx] == target
            else:
                assert idx is None

    # Exemplos do codewalk
    data = [4, 7, 11, 15, 19, 23, 28, 31, 37, 42, 46, 50, 55, 61, 68]
    idx37, _ = binary_search_verified(data, 37)
    assert idx37 == 8
    idx30, it30 = binary_search_verified(data, 30)
    assert idx30 is None and it30 == 4

    # Exponenciação rápida: prosa (3^13) e faixa ampla
    val_3_13, trace_3_13 = fast_exp_verified(3, 13)
    assert val_3_13 == 1_594_323
    assert trace_3_13 == [
        (1, 3, 13),
        (3, 9, 6),
        (3, 81, 3),
        (243, 6561, 1),
        (1594323, 43046721, 0),
    ]
    assert len(trace_3_13) - 1 == 4 == int(math.floor(math.log2(13))) + 1

    val_5_0, trace_5_0 = fast_exp_verified(5, 0)
    assert val_5_0 == 1 and trace_5_0 == [(1, 5, 0)]

    for x in [-3, 0, 1, 2, 5]:
        for n0 in range(0, 40):
            res, tr = fast_exp_verified(x, n0)
            assert res == x ** n0
            expected_iters = 0 if n0 == 0 else int(math.floor(math.log2(n0))) + 1
            assert len(tr) - 1 == expected_iters


def verify_worked_example() -> None:
    """Exemplo 9.1: robô diagonal em Z^2 com invariante x + y par."""
    deltas = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    # BFS até 6 passos a partir de (0, 0)
    reached: set[tuple[int, int]] = {(0, 0)}
    frontier: set[tuple[int, int]] = {(0, 0)}
    for _ in range(6):
        nxt: set[tuple[int, int]] = set()
        for x, y in frontier:
            for dx, dy in deltas:
                p = (x + dx, y + dy)
                assert (p[0] + p[1]) % 2 == 0
                nxt.add(p)
        reached |= nxt
        frontier = nxt

    assert (1, 0) not in reached and (1 + 0) % 2 == 1
    assert (5, 4) not in reached and (5 + 4) % 2 == 1
    assert (4, -2) in reached and (4 + (-2)) % 2 == 0

    # Trajetória explícita citada no Passo 3
    path = [(0, 0), (1, -1), (2, -2), (3, -1), (4, -2)]
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        assert (x2 - x1, y2 - y1) in deltas
    assert len(path) - 1 == 4


def verify_chk_variante() -> float:
    """Checkpoint: menor c positivo para V(a, b) = c*a + b em (a-1, b+2) e (a, b-1)."""
    valid_cs = [c for c in range(1, 20) if (-c + 2 < 0) and (-1 < 0)]
    min_c = valid_cs[0]
    assert min_c == 3

    def v_fn(a: int, b: int, c: int) -> int:
        return c * a + b

    val = v_fn(3, 4, min_c)
    assert val == 13

    # Armadilhas: c = 2 -> 10 (delta = 0), c = 1 -> 7 (delta = +1), c = 4 -> 16 (não mínimo)
    assert v_fn(3, 4, 2) == 10 and (-2 + 2 == 0)
    assert v_fn(3, 4, 1) == 7 and (-1 + 2 == 1)
    assert v_fn(3, 4, 4) == 16

    # Verificar que a execução máxima real a partir de (3, 4) atinge exatamente 13 passos
    memo: dict[tuple[int, int], int] = {}

    def max_steps(a: int, b: int) -> int:
        if (a, b) in memo:
            return memo[(a, b)]
        best = 0
        if a >= 1:
            assert v_fn(a - 1, b + 2, min_c) < v_fn(a, b, min_c)
            best = max(best, 1 + max_steps(a - 1, b + 2))
        if b >= 1:
            assert v_fn(a, b - 1, min_c) < v_fn(a, b, min_c)
            best = max(best, 1 + max_steps(a, b - 1))
        memo[(a, b)] = best
        return best

    assert max_steps(3, 4) == 13
    return float(val)


def verify_ex_01() -> float:
    """Ex. 1: exponenciação rápida para 3^11 e acumulador r após 3.ª iteração = 27."""
    val, trace = fast_exp_verified(3, 11)
    assert val == 177_147 == 3 ** 11
    assert trace == [
        (1, 3, 11),
        (3, 9, 5),
        (27, 81, 2),
        (27, 6561, 1),
        (177147, 43046721, 0),
    ]
    r_after_3 = trace[3][0]
    assert r_after_3 == 27
    # Armadilhas
    assert trace[2][0] * trace[2][1] == 2187  # multiplicou no ramo par e = 2
    assert trace[2][1] == 81                  # confundiu b com r
    assert trace[1][1] == 9                   # confundiu b da 1.ª iteração com r
    return float(r_after_3)


def verify_ex_02() -> float:
    """Ex. 2: protocolo de filas iniciando em (9, 3), invariantes 3|(a-b) e a+b>=1, 10 passos."""
    start = (9, 3)
    # Explorar TODOS os estados e distâncias alcançáveis
    dist: dict[tuple[int, int], set[int]] = {start: {0}}
    queue: deque[tuple[tuple[int, int], int]] = deque([(start, 0)])
    terminals: set[tuple[int, int]] = set()
    terminal_steps: set[int] = set()

    while queue:
        (a, b), d = queue.popleft()
        assert (a - b) % 3 == 0
        assert a + b >= 1
        assert a + b == (start[0] + start[1]) - d

        next_states: list[tuple[int, int]] = []
        if a >= 2:
            next_states.append((a - 2, b + 1))
        if b >= 2:
            next_states.append((a + 1, b - 2))

        if not next_states:
            terminals.add((a, b))
            terminal_steps.add(d)
        else:
            for nxt in next_states:
                assert (nxt[0] + nxt[1]) == (a + b) - 1
                if nxt not in dist or (d + 1) not in dist[nxt]:
                    dist.setdefault(nxt, set()).add(d + 1)
                    queue.append((nxt, d + 1))

    assert terminals == {(1, 1)}
    assert terminal_steps == {10}

    # Verificar trajetória concreta do sanity_check
    sample_path = [
        (9, 3), (7, 4), (5, 5), (3, 6), (1, 7),
        (2, 5), (0, 6), (1, 4), (2, 2), (0, 3), (1, 1),
    ]
    assert len(sample_path) - 1 == 10
    for (a1, b1), (a2, b2) in zip(sample_path, sample_path[1:]):
        assert (a2, b2) in {(a1 - 2, b1 + 1), (a1 + 1, b1 - 2)}
        assert a2 >= 0 and b2 >= 0

    # Armadilhas: 12 (terminar em (0,0)), 11 (terminar em (1,0)/(0,1)), 6 (12//2)
    assert (9 + 3) - 0 == 12
    assert (9 + 3) - 1 == 11
    assert (9 + 3) // 2 == 6
    return 10.0


def verify_ex_03() -> float:
    """Ex. 3: rastreamento em n = 15 para x = 30 e cota para n = 1_000_000."""
    arr = [4, 7, 11, 15, 19, 23, 28, 31, 37, 42, 46, 50, 55, 61, 68]
    assert len(arr) == 15
    target = 30
    lo, hi = 0, len(arr) - 1
    steps_trace: list[tuple[int, int, int, int, int]] = []
    while lo <= hi:
        v = hi - lo + 1
        mid = (lo + hi) // 2
        steps_trace.append((lo, hi, mid, arr[mid], v))
        if arr[mid] < target:
            lo = mid + 1
        elif arr[mid] > target:
            hi = mid - 1
        else:
            raise AssertionError("30 não deveria estar em arr")
    assert steps_trace == [
        (0, 14, 7, 31, 15),
        (0, 6, 3, 15, 7),
        (4, 6, 5, 23, 3),
        (6, 6, 6, 28, 1),
    ]
    assert (lo, hi) == (7, 6) and (hi - lo + 1) == 0

    n_large = 1_000_000
    assert (2 ** 19) <= n_large < (2 ** 20)
    assert 2 ** 19 == 524_288 and 2 ** 20 == 1_048_576
    max_iters = int(math.floor(math.log2(n_large))) + 1
    assert max_iters == 20

    # Conferir que 19 reduções v -> v // 2 ainda deixam v = 1 e 20 reduções chegam a 0
    v_sim = n_large
    for _ in range(19):
        v_sim //= 2
    assert v_sim == 1
    v_sim //= 2
    assert v_sim == 0
    return float(max_iters)


def verify_ex_04() -> None:
    """Ex. 4: verificação dos contraexemplos de (b) e (c)."""
    # (b) Q = {0, 1, 2}, Q0 = {0}, delta = {(1, 2)}, P(q): q in {0, 1}
    delta_b = {(1, 2)}
    reachable_b = {0}
    p_set = {0, 1}
    assert reachable_b.issubset(p_set)
    # Preservação falha em (1, 2)
    assert any((q in p_set) and (q2 not in p_set) for q, q2 in delta_b)

    # (c) Sequência estritamente decrescente em Q_{>= 0}: 1/2^k
    seq = [Fraction(1, 2 ** k) for k in range(50)]
    assert all(x >= 0 for x in seq)
    assert all(seq[k + 1] < seq[k] for k in range(len(seq) - 1))


def verify_ex_05() -> float:
    """Ex. 5: busca binária defeituosa (lo = mid) e 3-ciclo irreflexivo/antissimétrico."""
    def buggy_binary_search(arr: list[int], target: int, max_steps: int = 20) -> list[tuple[int, int, int]]:
        lo, hi = 0, len(arr) - 1
        history: list[tuple[int, int, int]] = []
        for _ in range(max_steps):
            if lo > hi:
                break
            v = hi - lo + 1
            history.append((lo, hi, v))
            mid = (lo + hi) // 2
            if arr[mid] == target:
                break
            if arr[mid] < target:
                lo = mid  # BUG proposital do Rascunho I
            else:
                hi = mid - 1
        return history

    # (a) Contraexemplo mínimo n = 2: A = [1, 3], x = 3
    hist_a = buggy_binary_search([1, 3], 3, max_steps=6)
    assert hist_a == [(0, 1, 2)] * 6

    # (b) Contraexemplo mínimo: 3-ciclo em Q = {0, 1, 2}
    q_b = {0, 1, 2}
    delta_b = {(0, 1), (1, 2), (2, 0)}
    # Irreflexiva
    assert all((q, q) not in delta_b for q in q_b)
    # Antissimétrica
    assert all(not ((u, v) in delta_b and (v, u) in delta_b and u != v) for u, v in delta_b)
    # Admite ciclo infinito 0 -> 1 -> 2 -> 0
    cur = 0
    visited_cycle = [cur]
    for _ in range(3):
        cur = next(v for u, v in delta_b if u == cur)
        visited_cycle.append(cur)
    assert visited_cycle == [0, 1, 2, 0]

    # (c) A = [2, 5, 8, 11, 14, 17], x = 15
    hist_c = buggy_binary_search([2, 5, 8, 11, 14, 17], 15, max_steps=8)
    assert hist_c[:4] == [(0, 5, 6), (2, 5, 4), (3, 5, 3), (4, 5, 2)]
    assert all(item == (4, 5, 2) for item in hist_c[3:])
    stuck_v = hist_c[-1][2]
    assert stuck_v == 2
    return float(stuck_v)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap09.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_codewalk_and_core_algorithms()
    verify_worked_example()
    chk_val = verify_chk_variante()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap09-chk-variante-pbo": chk_val,
        "cap09-ex-01": ex01_val,
        "cap09-ex-02": ex02_val,
        "cap09-ex-03": ex03_val,
        "cap09-ex-05": ex05_val,
    })
    print("cap09_verify.py: todas as verificacoes de cap09 passaram com sucesso.")


if __name__ == "__main__":
    main()
