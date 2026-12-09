from __future__ import annotations

import itertools
import json
import math
import os
from fractions import Fraction


def is_prime(m: int) -> bool:
    """Testa primalidade exata de inteiros via divisão até isqrt(m)."""
    if m < 2:
        return False
    for d in range(2, math.isqrt(m) + 1):
        if m % d == 0:
            return False
    return True


def verify_p01() -> float:
    """P01: política de acesso em CNF com 4 variáveis, contagem de perfis e traps."""
    vars_names = ("A", "B", "C", "D")
    sat_models: list[dict[str, bool]] = []
    unsat_models: list[dict[str, bool]] = []
    clause1_fail = 0
    clause2_fail = 0
    clause3_fail = 0
    a_true_sat = 0

    for vals in itertools.product((False, True), repeat=4):
        e = dict(zip(vars_names, vals))
        A, B, C, D = e["A"], e["B"], e["C"], e["D"]

        # Política original: (A -> (B v C)) ^ ~(B ^ D) ^ (C -> A)
        orig = ((not A) or B or C) and (not (B and D)) and ((not C) or A)
        # CNF de 3 cláusulas: (~A v B v C) ^ (~B v ~D) ^ (~C v A)
        c1 = (not A) or B or C
        c2 = (not B) or (not D)
        c3 = (not C) or A
        cnf = c1 and c2 and c3
        assert orig == cnf

        # Negação em DNF: (A ^ ~B ^ ~C) v (B ^ D) v (C ^ ~A)
        neg_dnf = (A and (not B) and (not C)) or (B and D) or (C and (not A))
        assert neg_dnf == (not cnf)

        # Propriedade universal: Phi(x) -> (A(x) v ~C(x))
        assert (not cnf) or (A or (not C))

        if not c1:
            clause1_fail += 1
        if not c2:
            clause2_fail += 1
        if not c3:
            clause3_fail += 1

        if cnf:
            sat_models.append(e)
            if A:
                a_true_sat += 1
        else:
            unsat_models.append(e)

    assert len(sat_models) == 7
    assert len(unsat_models) == 9
    assert clause1_fail == 2 and clause2_fail == 4 and clause3_fail == 4
    # Sobreposição de C2 e C3: apenas (A=F, B=V, C=V, D=V) -> 1 atribuição
    overlap_c2_c3 = sum(
        1
        for A, B, C, D in itertools.product((False, True), repeat=4)
        if (B and D) and (C and not A)
    )
    assert overlap_c2_c3 == 1
    assert 16 - (clause1_fail + clause2_fail + clause3_fail - overlap_c2_c3) == 7

    # Traps para expected = 7:
    # Trap 1: 9 (contar perfis bloqueados ~Phi)
    assert len(unsat_models) == 9
    # Trap 2: 6 (16 - (2 + 4 + 4), sem descontar a sobreposição de C2 e C3)
    assert 16 - (clause1_fail + clause2_fail + clause3_fail) == 6
    # Trap 3: 4 (contar apenas perfis com A = V, descartando vacuidade)
    assert a_true_sat == 4

    return float(len(sat_models))


def verify_p02() -> None:
    """P02: cadeia de variação sobre paridade, m^2 + n^2 e m^2 - n^2."""
    odds = [2 * k + 1 for k in range(-25, 26)]
    evens = [2 * k for k in range(-25, 26)]

    # (a) m, n ímpares => m^2 + n^2 par
    for m in odds:
        for n in odds:
            assert (m * m + n * n) % 2 == 0
            # (b) Na verdade m^2 + n^2 nunca é múltiplo de 4
            assert (m * m + n * n) % 4 == 2
            # (c) m^2 - n^2 sempre é múltiplo de 8
            assert (m * m - n * n) % 8 == 0

    # (b) Menor contraexemplo positivo: (1, 1)
    assert (1 * 1 + 1 * 1) == 2 and 2 % 4 != 0

    # (d) Mesma paridade (ambos pares): falha em (4, 2) -> 12 não divisível por 8
    assert (4 * 4 - 2 * 2) == 12 and 12 % 8 != 0
    # Confirma que para pares positivos m > n >= 1 pares, (4, 2) é mínimo
    for m in evens:
        for n in evens:
            assert (m * m - n * n) % 4 == 0


def verify_p03() -> float:
    """P03: grade 5x6 com P(x,y) <=> (x|y) v (x+y=7), quantificadores e implicação."""
    X = list(range(1, 6))
    Y = list(range(1, 7))

    def P(x: int, y: int) -> bool:
        return (y % x == 0) or (x + y == 7)

    # (a) forall x exists y P(x, y) é True; exists y forall x P(x, y) é False
    assert all(any(P(x, y) for y in Y) for x in X)
    assert not any(all(P(x, y) for x in X) for y in Y)

    # Contraexemplos por coluna y em Y
    missing_by_y = {y: [x for x in X if not P(x, y)] for y in Y}
    assert all(len(v) >= 1 for v in missing_by_y.values())

    # (b) exists! y P(x, y) falha para todo x em X (cada linha tem >= 2 verdadeiros)
    row_counts = {x: sum(1 for y in Y if P(x, y)) for x in X}
    assert row_counts == {1: 6, 2: 4, 3: 3, 4: 2, 5: 2}
    assert not any(cnt == 1 for cnt in row_counts.values())
    # exists x forall y P(x, y) é True (x = 1)
    assert any(all(P(x, y) for y in Y) for x in X)
    assert all(P(1, y) for y in Y)

    # (c) Contagem de pares que satisfazem (x | y) -> (x + y = 7)
    imp_true = sum(1 for x in X for y in Y if (y % x != 0) or (x + y == 7))
    imp_false = sum(1 for x in X for y in Y if (y % x == 0) and (x + y != 7))
    both_true = sum(1 for x in X for y in Y if (y % x == 0) and (x + y == 7))
    div_only = sum(1 for x in X for y in Y if (y % x == 0))
    disj_true = sum(1 for x in X for y in Y if P(x, y))

    assert imp_true == 18
    assert imp_false == 12
    assert imp_true + imp_false == 30
    assert both_true == 1
    assert div_only == 13
    assert disj_true == 17

    return float(imp_true)


def verify_p04() -> None:
    """P04: tradução formal, negação de (II) e modelos separadores mínimos |D|=1."""
    # Modelo 1 (|D|=1): separa (I) de Psi_err
    D1 = ["s1"]
    B1 = {"s1": False}
    M1 = {"s1": False}
    C1 = {"s1": False}
    sent_I = all((not (B1[x] and not M1[x])) or C1[x] for x in D1)
    psi_err = all((B1[x] and not M1[x]) and C1[x] for x in D1)
    assert sent_I is True and psi_err is False

    # Modelo 2 (|D|=1): separa (II) de Theta_err
    D2 = ["s1"]
    B2 = {"s1": False}
    C2 = {"s1": False}
    L2: set[tuple[str, str]] = set()
    sent_II = any(
        B2[x] and C2[x] and all(((x, y) not in L2) or C2[y] for y in D2)
        for x in D2
    )
    theta_err = any(
        (not (B2[x] and C2[x])) or all(((x, y) not in L2) or C2[y] for y in D2)
        for x in D2
    )
    assert sent_II is False and theta_err is True

    # Verifica equivalência entre ~(II) e sua forma positiva em modelos aleatórios determinísticos
    D3 = ["a", "b"]
    for b_bits in itertools.product((False, True), repeat=2):
        for c_bits in itertools.product((False, True), repeat=2):
            for l_bits in itertools.product((False, True), repeat=4):
                B = dict(zip(D3, b_bits))
                C = dict(zip(D3, c_bits))
                L = {
                    (D3[i // 2], D3[i % 2])
                    for i, flag in enumerate(l_bits)
                    if flag
                }
                s2 = any(
                    B[x] and C[x] and all(((x, y) not in L) or C[y] for y in D3)
                    for x in D3
                )
                neg_s2 = all(
                    (not B[x])
                    or (not C[x])
                    or any(((x, y) in L) and (not C[y]) for y in D3)
                    for x in D3
                )
                assert neg_s2 == (not s2)


def verify_p05() -> None:
    """P05: quatro vereditos sobre implicações e divisibilidade."""
    # (a) (P v Q) -> R === (P -> R) ^ (Q -> R): Verdadeira
    for P, Q, R in itertools.product((False, True), repeat=3):
        lhs_a = (not (P or Q)) or R
        rhs_a = ((not P) or R) and ((not Q) or R)
        assert lhs_a == rhs_a

    # (b) (P ^ Q) -> R === (P -> R) ^ (Q -> R): Falsa; contraexemplo (V, F, F)
    P, Q, R = True, False, False
    lhs_b = (not (P and Q)) or R
    rhs_b = ((not P) or R) and ((not Q) or R)
    assert lhs_b is True and rhs_b is False

    # (c) a|(b+c) e a|(b-c) => a|b e a|c: Falsa; contraexemplo a=2, b=1, c=1
    a, b, c = 2, 1, 1
    assert (b + c) % a == 0 and (b - c) % a == 0
    assert b % a != 0 and c % a != 0

    # (d) a|b e b|a => a = b ou a = -b: Verdadeira (checado em [-20, 20])
    for x in range(-20, 21):
        for y in range(-20, 21):
            x_div_y = (y == 0) if x == 0 else (y % x == 0)
            y_div_x = (x == 0) if y == 0 else (x % y == 0)
            if x_div_y and y_div_x:
                assert x == y or x == -y


def verify_p06() -> None:
    """P06: caça às falhas em dois argumentos (divisão por zero e reuso em IE)."""
    # Argumento I: x = 1 satisfaz x^2 - 4x + 3 = 0, mas x != 3
    x = 1
    assert x * x - 4 * x + 3 == 0
    assert x != 3
    assert x - 1 == 0  # divisor nulo oculto

    # Argumento II: contramodelo com |D| = 2 (|D| = 1 não refuta!)
    D = ["m1", "m2"]
    S = {"m1": True, "m2": False}
    V = {"m1": True, "m2": False}
    L = {"m1": False, "m2": True}
    H1 = all((not S[u]) or V[u] for u in D)
    H2 = any(S[u] for u in D)
    H3 = any(L[u] for u in D)
    concl = any(V[u] and L[u] for u in D)
    assert H1 and H2 and H3 and (not concl)

    # Verifica que nenhum modelo de |D|=1 refuta Argumento II
    for s_val, v_val, l_val in itertools.product((False, True), repeat=3):
        if ((not s_val) or v_val) and s_val and l_val:
            assert v_val and l_val


def verify_p07() -> float:
    """P07: família f_c(n) = n^2 - n + c e menor contraexemplo de g(n) = n^3 - 3n^2 + 2n + 7."""
    # (b) Para todo c >= 2, f_c(c) = c^2 é composto
    for c in range(2, 100):
        val = c * c - c + c
        assert val == c * c and not is_prime(val)

    # (c) Para c = 29, f_29(1)=29 (primo), f_29(2)=31 (primo), f_29(3)=35=5*7 (menor composto < 29)
    f29 = lambda n: n * n - n + 29
    assert is_prime(f29(1)) and f29(1) == 29
    assert is_prime(f29(2)) and f29(2) == 31
    assert not is_prime(f29(3)) and f29(3) == 35
    assert f29(29) == 29 * 29 == 841

    # (d) g(n) = n^3 - 3n^2 + 2n + 7 = n(n-1)(n-2) + 7
    def g(n: int) -> int:
        val = n**3 - 3 * n**2 + 2 * n + 7
        assert val == n * (n - 1) * (n - 2) + 7
        return val

    primes_prefix = [g(n) for n in range(7)]
    assert primes_prefix == [7, 7, 7, 13, 31, 67, 127]
    assert all(is_prime(v) for v in primes_prefix)

    first_comp_n = next(n for n in range(100) if not is_prime(g(n)))
    assert first_comp_n == 7
    assert g(7) == 217 == 7 * 31
    assert g(8) == 343 == 7**3

    # Traps para expected = 7:
    # Trap 1: 217 (valor g(7), não o índice n)
    assert g(7) == 217
    # Trap 2: 6 (shift errado c - 1, mas g(6) = 127 é primo)
    assert is_prime(g(6))
    # Trap 3: 8 (g(8) = 343 é composto, mas n = 7 é menor)
    assert not is_prime(g(8))

    return float(first_comp_n)


def verify_p08() -> float:
    """P08: dedução formal, refutação por Resolução e contagem de modelos das premissas."""
    # Premissas instanciadas em s0:
    # H1: (A ^ B) -> C, H2: ~C -> (D v E), H3: D -> ~A, H4: A ^ ~E
    valid_models: list[tuple[bool, bool, bool, bool, bool]] = []
    valid_without_H3 = 0
    valid_only_H4 = 0

    for A, B, C, D, E in itertools.product((False, True), repeat=5):
        h1 = (not (A and B)) or C
        h2 = C or D or E
        h3 = (not D) or (not A)
        h4 = A and (not E)

        if h4:
            valid_only_H4 += 1
        if h1 and h2 and h4:
            valid_without_H3 += 1
        if h1 and h2 and h3 and h4:
            valid_models.append((A, B, C, D, E))
            # (a) Toda atribuição válida força A ^ C
            assert A and C
            # (b) Juntar ~C torna insatisfatível
            assert not (not C)

    assert len(valid_models) == 2
    assert valid_models == [
        (True, False, True, False, False),
        (True, True, True, False, False),
    ]
    # (c) Contraexemplo para B ^ C: (A=V, B=F, C=V, D=F, E=F)
    assert valid_models[0][1] is False

    # Confirma clausulado CNF da refutação por Resolução em (b)
    # Clauses: (~A v ~B v C), (C v D v E), (~D v ~A), (A), (~E), (~C)
    for A, B, C, D, E in itertools.product((False, True), repeat=5):
        sat_refut = (
            ((not A) or (not B) or C)
            and (C or D or E)
            and ((not D) or (not A))
            and A
            and (not E)
            and (not C)
        )
        assert not sat_refut

    # Traps para expected = 2:
    # Trap 1: 1 (supor que B também fica forçado a V por H1)
    # Trap 2: 4 (manter C=V já deduzido em (a), mas deixar D e B livres sem aplicar H3)
    # Trap 3: 8 (fixar apenas H4: A=V, E=F)
    # Trap 4: 0 (confundir consistência das premissas com a refutação de (b))
    assert valid_without_H3 == 5
    assert valid_only_H4 == 8
    models_c_true_no_h3 = sum(
        1
        for A, B, C, D, E in itertools.product((False, True), repeat=5)
        if A and (not E) and C
    )
    assert models_c_true_no_h3 == 4

    return float(len(valid_models))


def verify_p09() -> None:
    """P09: restos de quadrados por 4, 3|(n^2-1), rx+1=x e soma/diferença de irracionais."""
    # (a) n^2 mod 4 pertence a {0, 1}
    for n in range(-100, 101):
        assert (n * n) % 4 in (0, 1)

    # (b) 3 nmid n => 3 | (n^2 - 1)
    for n in range(-100, 101):
        if n % 3 != 0:
            assert (n * n - 1) % 3 == 0

    # (c) rx + 1 = x falha para r = 1 (sem solução!)
    r = Fraction(1, 1)
    assert r != 0
    assert (1 - r) == 0
    # Para r != 1, solução única x = 1 / (1 - r)
    for num in range(-5, 6):
        for den in range(1, 5):
            rq = Fraction(num, den)
            if rq != 0 and rq != 1:
                x = Fraction(1, 1) / (1 - rq)
                assert rq * x + 1 == x

    # (d) Teste em exemplos concretos: a = sqrt(2), b = -sqrt(2) -> a+b=0 racional, a-b=2*sqrt(2) irracional
    a = math.sqrt(2.0)
    b = -math.sqrt(2.0)
    assert abs((a + b) - 0.0) < 1e-12
    assert abs((a - b) - 2.0 * math.sqrt(2.0)) < 1e-12


def verify_p10() -> None:
    """P10: autópsia de 3 tentativas (circularidade, prova válida 8|n^2=>4|n, divisão com sinal)."""
    # Tentativa I: x/y + y/x >= 2 é verdadeira para x, y > 0
    for x in [0.1, 0.5, 1.0, 2.0, 7.5]:
        for y in [0.2, 1.0, 3.0, 7.5, 12.0]:
            assert (x / y) + (y / x) >= 2.0 - 1e-12

    # Tentativa II: 8 | n^2 => 4 | n é verdadeira (e prova é válida)
    for n in range(-200, 201):
        if (n * n) % 8 == 0:
            assert n % 4 == 0

    # Tentativa III: x^2 > x => x > 1 é falsa; contraexemplo x = -1
    x_ce = -1
    assert x_ce * x_ce > x_ce and not (x_ce > 1)


def verify_p11() -> float:
    """P11: completude funcional de NAND, falha de {->, ^} e mínimo de portas NAND para P v Q."""
    def nand(a: bool, b: bool) -> bool:
        return not (a and b)

    # (a) Verifica traduções de ~P, P^Q, PvQ, P->Q usando apenas NAND
    for P, Q in itertools.product((False, True), repeat=2):
        assert nand(P, P) == (not P)
        assert nand(nand(P, Q), nand(P, Q)) == (P and Q)
        assert nand(nand(P, P), nand(Q, Q)) == (P or Q)
        assert nand(P, nand(Q, Q)) == ((not P) or Q)

    # (c) Preservação do tudo-verdadeiro em {->, ^}
    assert ((not True) or True) is True
    assert (True and True) is True

    # (d) Busca exaustiva das tabelas-verdade atingíveis com k = 0, 1, 2, 3 portas NAND
    # Representamos cada função booleana de (P, Q) como tupla de 4 bits na ordem (F,F),(F,V),(V,F),(V,V)
    order = [(False, False), (False, True), (True, False), (True, True)]
    f_P = tuple(p for p, _ in order)
    f_Q = tuple(q for _, q in order)
    f_OR = tuple(p or q for p, q in order)

    def combine_nand(f1: tuple[bool, ...], f2: tuple[bool, ...]) -> tuple[bool, ...]:
        return tuple(not (a and b) for a, b in zip(f1, f2))

    # exact[k] = funções expressáveis com exatamente k ocorrências de NAND
    exact: list[set[tuple[bool, ...]]] = [{f_P, f_Q}]
    for k in range(1, 4):
        curr: set[tuple[bool, ...]] = set()
        for left_k in range(k):
            right_k = k - 1 - left_k
            for f1 in exact[left_k]:
                for f2 in exact[right_k]:
                    curr.add(combine_nand(f1, f2))
        exact.append(curr)

    assert f_OR not in exact[0]
    assert f_OR not in exact[1]
    assert f_OR not in exact[2]
    assert f_OR in exact[3]

    # Confirma que toda função com <= 2 portas NAND vale True em (F, F) ou é uma variável
    for k in (1, 2):
        for fn in exact[k]:
            assert fn[0] is True  # em (F, F) todas valem True!

    return 3.0


def verify_p12() -> None:
    """P12: irracionalidade de sqrt(6), qx com q=0, x^2-2x-1=0 e densidade de irracionais."""
    # (a) Verifica que 3q^2 par => q par (base da prova de sqrt(6) irracional)
    for q in range(-50, 51):
        assert ((3 * q * q) % 2 == 0) == (q % 2 == 0)

    # (b) Contraexemplo q = 0
    assert 0 * math.sqrt(2.0) == 0.0

    # (c) Raízes de x^2 - 2x - 1 = 0 são 1 +- sqrt(2)
    for sign in (-1.0, 1.0):
        x = 1.0 + sign * math.sqrt(2.0)
        assert abs(x * x - 2.0 * x - 1.0) < 1e-12
        assert abs((x - 1.0) ** 2 - 2.0) < 1e-12

    # (d) t = r + (s - r) / sqrt(2) está estritamente entre r e s
    for r, s in [(-3.0, -2.0), (0.0, 1.0), (Fraction(1, 3), Fraction(1, 2)), (10.0, 10.001)]:
        rf, sf = float(r), float(s)
        t = rf + (sf - rf) / math.sqrt(2.0)
        assert rf < t < sf
        # Reconstrução algébrica: (s - r) / (t - r) == sqrt(2)
        assert abs((sf - rf) / (t - rf) - math.sqrt(2.0)) < 1e-9


def verify_p13() -> float:
    """P13: 2-SAT com 4 cláusulas (3 modelos), extensão insatisfatível e critério geral."""
    vars_names = ("X1", "X2", "X3", "X4")

    def eval_base(x1: bool, x2: bool, x3: bool, x4: bool) -> bool:
        c1 = (not x1) or x2
        c2 = (not x2) or x3
        c3 = (not x3) or (not x1)
        c4 = x1 or x4
        return c1 and c2 and c3 and c4

    models = [
        vals
        for vals in itertools.product((False, True), repeat=4)
        if eval_base(*vals)
    ]
    assert len(models) == 3
    assert models == [
        (False, False, False, True),
        (False, False, True, True),
        (False, True, True, True),
    ]
    # Toda solução obriga X1 = False e X4 = True
    assert all((not m[0]) and m[3] for m in models)

    # Confirma não redundância de cada uma das 4 cláusulas
    assert eval_base(True, False, False, True) is False
    # Sem C1: (T,F,F,T) satisfaz C2, C3, C4
    assert ((not False) or False) and ((not False) or (not True)) and (True or True)
    # Sem C2: (T,T,F,T) satisfaz C1, C3, C4
    assert ((not True) or True) and ((not False) or (not True)) and (True or True)
    # Sem C3: (T,T,T,T) satisfaz C1, C2, C4
    assert ((not True) or True) and ((not True) or True) and (True or True)
    # Sem C4: (F,F,F,F) satisfaz C1, C2, C3
    assert ((not False) or False) and ((not False) or False) and ((not False) or (not False))

    # (c) Acrescentando C5 = (~X4 v X2) e C6 = (~X3 v X1) -> insatisfatível
    models_ext = [
        vals
        for vals in models
        if ((not vals[3]) or vals[1]) and ((not vals[2]) or vals[0])
    ]
    assert len(models_ext) == 0

    # Critério geral: (P -> ~P) ^ (~P -> P) é contradição
    for P in (False, True):
        assert not (((not P) or (not P)) and (P or P))

    # Traps para expected = 3:
    # Trap 1: 4 (esquecer restrição C2 sobre X2, X3 após fixar X1=F, X4=V)
    # Trap 2: 6 (esquecer C4 que fixa X4=V -> 3 * 2 = 6)
    # Trap 3: 0 (achar que X1 -> ~X1 sozinho torna a fórmula insatisfatível)
    # Trap 4: 1 (supor X2 e X3 também fixados)
    models_no_c2 = sum(
        1
        for x1, x2, x3, x4 in itertools.product((False, True), repeat=4)
        if (not x1) and x4
    )
    models_no_c4 = sum(
        1
        for x1, x2, x3, x4 in itertools.product((False, True), repeat=4)
        if ((not x1) or x2) and ((not x2) or x3) and ((not x3) or (not x1))
    )
    assert models_no_c2 == 4
    assert models_no_c4 == 6

    return float(len(models))


def verify_p14() -> None:
    """P14: ax^2 + bx + c = 0 com a, b, c ímpares sem raiz racional, recíproca e u, v de x^2+3x+1=0."""
    # (b) Verifica os 3 casos exaustivos de paridade (p, q) não ambos pares
    for p_odd, q_odd in [(False, True), (True, False), (True, True)]:
        # Com a, b, c ímpares (1 mod 2): a*p^2 + b*p*q + c*q^2 mod 2
        val_mod2 = ((1 if p_odd else 0) + (1 if (p_odd and q_odd) else 0) + (1 if q_odd else 0)) % 2
        assert val_mod2 == 1  # sempre ímpar, nunca igual a 0!

    # Confirma em malha de inteiros ímpares e racionais p/q reduzidos que ax^2+bx+c != 0
    for a in (-3, -1, 1, 3):
        for b in (-3, -1, 1, 3):
            for c in (-3, -1, 1, 3):
                for p in range(-10, 11):
                    for q in range(1, 11):
                        if math.gcd(abs(p), q) == 1:
                            assert a * p * p + b * p * q + c * q * q != 0

    # (c) Contraexemplo para a recíproca: x^2 - 2 = 0 (a=1, b=0, c=-2) -> sem raiz racional, mas b, c pares
    # Contraexemplo para "exatamente dois ímpares": x^2 + 2x + 1 = 0 (a=1, c=1 ímpares, b=2 par) -> x = -1
    assert (-1) ** 2 + 2 * (-1) + 1 == 0
    # Também x^2 + x = 0 (a=1, b=1 ímpares, c=0 par) -> x = 0
    assert 0**2 + 0 == 0

    # (d) Raízes de x^2 + 3x + 1 = 0: u = (-3 + sqrt(5))/2, v = (-3 - sqrt(5))/2
    u = (-3.0 + math.sqrt(5.0)) / 2.0
    v = (-3.0 - math.sqrt(5.0)) / 2.0
    assert abs(u * u + 3.0 * u + 1.0) < 1e-12
    assert abs(v * v + 3.0 * v + 1.0) < 1e-12
    assert abs((u + v) - (-3.0)) < 1e-12
    assert abs((u * v) - 1.0) < 1e-12
    assert abs((2.0 * u + 3.0) - math.sqrt(5.0)) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-01.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    p01_count = verify_p01()
    verify_p02()
    p03_count = verify_p03()
    verify_p04()
    verify_p05()
    verify_p06()
    p07_min_n = verify_p07()
    p08_models = verify_p08()
    verify_p09()
    verify_p10()
    p11_min_nand = verify_p11()
    verify_p12()
    p13_models = verify_p13()
    verify_p14()

    validate_env_numeric_checks({
        "pratica-parte-01-p01": p01_count,
        "pratica-parte-01-p03": p03_count,
        "pratica-parte-01-p07": p07_min_n,
        "pratica-parte-01-p08": p08_models,
        "pratica-parte-01-p11": p11_min_nand,
        "pratica-parte-01-p13": p13_models,
    })
    print("pratica_parte_01_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
