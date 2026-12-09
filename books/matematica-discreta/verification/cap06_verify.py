from __future__ import annotations

from fractions import Fraction
import itertools
import json
import os


def classify_function(
    f: dict[object, object], codomain: set[object]
) -> tuple[bool, bool, bool]:
    """Classifica função finita (injetora, sobrejetora, bijetora)."""
    image = set(f.values())
    assert image.issubset(codomain), "Valor fora do contradomínio"
    is_inj = len(image) == len(f)
    is_surj = image == codomain
    return is_inj, is_surj, is_inj and is_surj


def compose_functions(
    g: dict[object, object], f: dict[object, object]
) -> dict[object, object]:
    """Retorna a composição g o f."""
    return {a: g[b] for a, b in f.items()}


def direct_image(f: dict[object, object], subset_x: set[object]) -> set[object]:
    return {f[a] for a in subset_x}


def preimage(f: dict[object, object], subset_y: set[object]) -> set[object]:
    return {a for a, b in f.items() if b in subset_y}


def kernel_partition(f: dict[object, object]) -> list[frozenset[object]]:
    fibers: dict[object, set[object]] = {}
    for a, b in f.items():
        fibers.setdefault(b, set()).add(a)
    return [frozenset(xs) for xs in fibers.values()]


def verify_codewalk_funcoes_finitas() -> None:
    """Verifica 100% das asserções e exemplos do codewalk cap06-code-funcoes-finitas."""
    # 1. Composição com g o f injetora sem g injetora
    f: dict[object, object] = {1: "a", 2: "b"}
    g: dict[object, object] = {"a": 10, "b": 20, "c": 10}
    gf = compose_functions(g, f)
    assert classify_function(f, {"a", "b", "c"}) == (True, False, False)
    assert classify_function(g, {10, 20}) == (False, True, False)
    assert classify_function(gf, {10, 20}) == (True, True, True)

    # 2. Núcleo de equivalência (fibras não vazias) de h(x) = x^2 mod 4 em {0..5}
    h: dict[object, object] = {x: (x * x) % 4 for x in range(6)}
    part = kernel_partition(h)
    assert sum(len(cls) for cls in part) == len(h)
    assert len(part) == len(set(h.values())) == 2
    assert set(part) == {frozenset({0, 2, 4}), frozenset({1, 3, 5})}

    # 3. Bijeção canônica P(A) <-> {0, 1}^4
    services = ("auth", "log", "route", "tls")

    def subset_to_bits(subset_s: frozenset[str]) -> tuple[int, ...]:
        return tuple(1 if s in subset_s else 0 for s in services)

    def bits_to_subset(vec: tuple[int, ...]) -> frozenset[str]:
        return frozenset(s for s, bit in zip(services, vec) if bit == 1)

    powerset = [
        frozenset(comb)
        for k in range(len(services) + 1)
        for comb in itertools.combinations(services, k)
    ]
    chi: dict[object, object] = {s: subset_to_bits(s) for s in powerset}
    psi: dict[object, object] = {
        v: bits_to_subset(v) for v in itertools.product((0, 1), repeat=4)
    }
    assert len(chi) == 16 and len(psi) == 16
    assert classify_function(chi, set(psi.keys())) == (True, True, True)
    assert all(psi[chi[s]] == s for s in powerset)
    assert all(chi[psi[v]] == v for v in psi)


def verify_worked_example() -> None:
    """Exemplo 6.1: f(x) = (3x + 1)/(x - 2) em R\\{2} -> R\\{3}, f^{-1}(y) = (2y + 1)/(y - 3)."""
    def f(x: Fraction) -> Fraction:
        assert x != 2
        return (3 * x + 1) / (x - 2)

    def f_inv(y: Fraction) -> Fraction:
        assert y != 3
        return (2 * y + 1) / (y - 3)

    # Verifica f(f^{-1}(y)) = y e f^{-1}(f(x)) = x em grade racional exata
    rationals = [Fraction(p, q) for p in range(-12, 13) for q in (1, 2, 3, 5)]
    for x in rationals:
        if x != 2:
            y = f(x)
            assert y != 3
            assert f_inv(y) == x
    for y in rationals:
        if y != 3:
            x = f_inv(y)
            assert x != 2
            assert f(x) == y

    # Verifica pré-imagem de {4, 10}
    assert f_inv(Fraction(4)) == Fraction(9)
    assert f_inv(Fraction(10)) == Fraction(3)
    assert f(Fraction(9)) == Fraction(4)
    assert f(Fraction(3)) == Fraction(10)

    # Também valida exemplos do texto: não comutatividade e checkpoint 1
    assert (2 + 1) ** 2 == 9
    assert (2**2) + 1 == 5

    f_chk: dict[object, object] = {1: "a", 2: "b"}
    g_chk: dict[object, object] = {"a": 1, "b": 2, "c": 1}
    assert compose_functions(g_chk, f_chk) == {1: 1, 2: 2}
    fg_chk = compose_functions(f_chk, g_chk)
    assert fg_chk["c"] == "a" and fg_chk["c"] != "c"

    # Contraexemplo da proposição de imagem direta da interseção: f(x) = x^2
    sq: dict[object, object] = {x: x * x for x in range(-3, 4)}
    x1, x2 = {-1}, {1}
    assert direct_image(sq, x1 & x2) == set()
    assert direct_image(sq, x1) & direct_image(sq, x2) == {1}


def verify_chk_preimagem() -> float:
    """Checkpoint 2: f(n) = n^2 - 1 em Z -> Z, |f^{-1}({-1, 0, 3, 5})| = 5."""
    target = {-1, 0, 3, 5}
    # Para n^2 - 1 <= 5, basta testar |n| <= 10 (pois |n| >= 3 => n^2 - 1 >= 8 > 5)
    pre = {n for n in range(-10, 11) if n * n - 1 in target}
    assert pre == {-2, -1, 0, 1, 2}
    assert {n for n in range(-10, 11) if n * n - 1 == -1} == {0}
    assert {n for n in range(-10, 11) if n * n - 1 == 0} == {-1, 1}
    assert {n for n in range(-10, 11) if n * n - 1 == 3} == {-2, 2}
    assert {n for n in range(-10, 11) if n * n - 1 == 5} == set()

    # Traps: 3 (apenas n >= 0), 4 (|Y|), 6, 7 (com +-sqrt(6))
    assert len({n for n in pre if n >= 0}) == 3
    assert len(target) == 4
    return float(len(pre))


def verify_ex_01() -> float:
    """Ex. 1: h(x) = floor(x/2) + 1 em {0..9} -> {0..5}, Im(h) e |h^{-1}({0, 2, 5})| = 4."""
    domain = set(range(10))
    codomain: set[object] = set(range(6))
    h: dict[object, object] = {x: (x // 2) + 1 for x in domain}
    img = set(h.values())
    assert img == {1, 2, 3, 4, 5}
    assert classify_function(h, codomain) == (False, False, False)

    fiber_0 = preimage(h, {0})
    fiber_2 = preimage(h, {2})
    fiber_5 = preimage(h, {5})
    assert fiber_0 == set()
    assert fiber_2 == {2, 3}
    assert fiber_5 == {8, 9}

    pre = preimage(h, {0, 2, 5})
    assert pre == {2, 3, 8, 9}
    assert len(pre) == 4

    # Sanity check: soma dos tamanhos das fibras = |A| = 10
    assert sum(len(preimage(h, {b})) for b in codomain) == len(domain) == 10
    return float(len(pre))


def verify_ex_02() -> float:
    """Ex. 2: g(x) = (2x - 5)/(x + 1) em R\\{-1} -> R\\{2}, g^{-1}(y) = (-y - 5)/(y - 2), g^{-1}(3) = -8."""
    def g(x: Fraction) -> Fraction:
        assert x != -1
        return (2 * x - 5) / (x + 1)

    def g_inv(y: Fraction) -> Fraction:
        assert y != 2
        return (-y - 5) / (y - 2)

    rationals = [Fraction(p, q) for p in range(-10, 11) for q in (1, 2, 3)]
    for x in rationals:
        if x != -1:
            y = g(x)
            assert y != 2
            assert g_inv(y) == x
    for y in rationals:
        if y != 2:
            x = g_inv(y)
            assert x != -1
            assert g(x) == y

    val = g_inv(Fraction(3))
    assert val == Fraction(-8)
    assert g(Fraction(-8)) == Fraction(3)

    # Traps verificados
    assert g(Fraction(3)) == Fraction(1, 4)  # 0.25
    assert g(Fraction(8)) == Fraction(11, 9)
    assert g(Fraction(-2)) == Fraction(9)
    assert g(Fraction(2)) == Fraction(-1, 3)
    return float(val)


def verify_ex_03() -> float:
    """Ex. 3: P(S) <-> {0, 1}^6 para |S| = 6; perfis não vazios = 63; impossibilidade em {0, 1}^5."""
    services = ("s1", "s2", "s3", "s4", "s5", "s6")

    def chi(subset_p: frozenset[str]) -> tuple[int, ...]:
        return tuple(1 if s in subset_p else 0 for s in services)

    def chi_inv(vec: tuple[int, ...]) -> frozenset[str]:
        return frozenset(s for s, bit in zip(services, vec) if bit == 1)

    assert chi(frozenset({"s1", "s3", "s6"})) == (1, 0, 1, 0, 0, 1)
    assert chi_inv((0, 1, 1, 0, 1, 0)) == frozenset({"s2", "s3", "s5"})

    powerset = [
        frozenset(comb)
        for k in range(len(services) + 1)
        for comb in itertools.combinations(services, k)
    ]
    assert len(powerset) == 64 == 2**6
    nonempty = [p for p in powerset if len(p) > 0]
    assert len(nonempty) == 63

    # Impossibilidade de injeção em {0, 1}^5 e menor k = 6
    assert len(nonempty) > 2**5
    min_k = min(k for k in range(1, 12) if 2**k >= len(nonempty))
    assert min_k == 6

    # Sanity check: n = 2
    assert (2**2 - 1) == 3 > 2**1
    return float(len(nonempty))


def verify_ex_04() -> None:
    """Ex. 4: claim_eval sobre (a) g o f inj => g inj (F), (b) f(X1 n X2) = f(X1) n f(X2) <=> f inj (V), (c) f(f^{-1}(Y)) = Y (F)."""
    # (a) Contraexemplo mínimo
    f_a: dict[object, object] = {1: "a"}
    g_a: dict[object, object] = {"a": 0, "b": 0}
    gf_a = compose_functions(g_a, f_a)
    assert classify_function(gf_a, {0})[0] is True
    assert classify_function(g_a, {0})[0] is False

    # (b) Verificação exaustiva sobre todas as funções {1, 2, 3} -> {a, b, c}
    dom = (1, 2, 3)
    cod = ("a", "b", "c")
    subsets_dom = [
        set(comb)
        for k in range(len(dom) + 1)
        for comb in itertools.combinations(dom, k)
    ]
    for vals in itertools.product(cod, repeat=len(dom)):
        fn: dict[object, object] = dict(zip(dom, vals))
        is_inj = classify_function(fn, set(cod))[0]
        preserves_all_intersections = all(
            direct_image(fn, x1 & x2) == (direct_image(fn, x1) & direct_image(fn, x2))
            for x1 in subsets_dom
            for x2 in subsets_dom
        )
        assert is_inj == preserves_all_intersections

    # (c) Contraexemplo mínimo e caracterização por sobrejetividade
    f_c: dict[object, object] = {1: "a"}
    y_c: set[object] = {"b"}
    assert preimage(f_c, y_c) == set()
    assert direct_image(f_c, preimage(f_c, y_c)) == set() != y_c

    # Checa também que f(f^{-1}(Y)) = Y para todo Y <=> f sobrejetora em {1, 2} -> {a, b}
    dom2 = (1, 2)
    cod2 = ("a", "b")
    subsets_cod2 = [
        set(comb)
        for k in range(len(cod2) + 1)
        for comb in itertools.combinations(cod2, k)
    ]
    for vals in itertools.product(cod2, repeat=len(dom2)):
        fn2: dict[object, object] = dict(zip(dom2, vals))
        is_surj = classify_function(fn2, set(cod2))[1]
        all_eq = all(direct_image(fn2, preimage(fn2, y)) == y for y in subsets_cod2)
        assert is_surj == all_eq


def verify_ex_05() -> None:
    """Ex. 5: auditoria do núcleo de equivalência, contraexemplos mínimos e bijeção A/~_f -> Im(f)."""
    # (b1) Refuta (1) e (3): A = {1}, B = {a, b}, f(1) = a
    f1: dict[object, object] = {1: "a"}
    b1: set[object] = {"a", "b"}
    part1 = kernel_partition(f1)
    assert len(part1) == 1 != len(b1)
    assert len(part1) == len(set(f1.values()))

    # (b2) Satisfaz (1) e (3), refuta (2): A' = {1, 2}, B' = {a}, f'(1)=f'(2)=a, g'(a)=1
    f2: dict[object, object] = {1: "a", 2: "a"}
    g2: dict[object, object] = {"a": 1}
    assert compose_functions(f2, g2) == {"a": "a"}  # f' o g' = id_{B'}
    gf2 = compose_functions(g2, f2)
    assert gf2[2] == 1 != 2  # g' o f' != id_{A'}
    assert classify_function(f2, {"a"}) == (False, True, False)

    # (c) Verifica bijeção quociente f_bar: A/~_f -> Im(f) em todas as funções {1, 2, 3} -> {a, b, c}
    dom = (1, 2, 3)
    cod = ("a", "b", "c")
    for vals in itertools.product(cod, repeat=len(dom)):
        fn: dict[object, object] = dict(zip(dom, vals))
        part = kernel_partition(fn)
        img = set(fn.values())
        # Verifica boa definição: todos os elementos de cada classe têm mesma imagem
        f_bar: dict[object, object] = {}
        for cls in part:
            imgs_in_cls = {fn[a] for a in cls}
            assert len(imgs_in_cls) == 1
            f_bar[cls] = next(iter(imgs_in_cls))
        assert classify_function(f_bar, img) == (True, True, True)
        assert len(part) == len(img)

        # Inversa bilateral g_bar(b) = f^{-1}({b})
        g_bar: dict[object, object] = {b: frozenset(preimage(fn, {b})) for b in img}
        assert compose_functions(f_bar, g_bar) == {b: b for b in img}
        assert compose_functions(g_bar, f_bar) == {cls: cls for cls in part}


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap06.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_codewalk_funcoes_finitas()
    verify_worked_example()
    chk_pre = verify_chk_preimagem()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks({
        "cap06-chk-preimagem-quadratica": chk_pre,
        "cap06-ex-01": ex01_val,
        "cap06-ex-02": ex02_val,
        "cap06-ex-03": ex03_val,
    })
    print("cap06_verify.py: todas as verificacoes de cap06 passaram com sucesso.")


if __name__ == "__main__":
    main()
