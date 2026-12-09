from __future__ import annotations

import json
import math
import os
from collections import Counter
from itertools import combinations, permutations, product
from typing import Dict, List, Tuple


def estrelas_barras_solucoes(n: int, k: int) -> List[Tuple[int, ...]]:
    """Enumera solucoes em N^k de x_1 + ... + x_k = n via posicoes das k-1 barras."""
    total_slots = n + k - 1
    solucoes: List[Tuple[int, ...]] = []
    for barras in combinations(range(total_slots), k - 1):
        limites = (-1,) + barras + (total_slots,)
        vetor = tuple(limites[i + 1] - limites[i] - 1 for i in range(k))
        solucoes.append(vetor)
    return solucoes


def verify_prose_and_pitfalls() -> None:
    """Confirma todas as contas da abertura, prosa, pitfalls e formulas do cap12."""
    # Abertura e pitfall: 4 criticos, 6 comuns, comites de 3 com >= 1 critico
    criticos = [f"C{i}" for i in range(4)]
    comuns = [f"N{j}" for j in range(6)]
    todos = criticos + comuns

    comites_validos = [
        c for c in combinations(todos, 3) if any(x in criticos for x in c)
    ]
    assert len(comites_validos) == 100
    assert math.comb(10, 3) - math.comb(6, 3) == 120 - 20 == 100

    # Contagem inflada do engenheiro: escolher 1 critico e 2 dos 9 restantes
    escolhas_engenheiro = [
        (c, par)
        for c in criticos
        for par in combinations([x for x in todos if x != c], 2)
    ]
    assert len(escolhas_engenheiro) == 4 * math.comb(9, 2) == 4 * 36 == 144
    assert 144 - 100 == 44

    # Multiplicidade por numero de criticos no comite
    por_k = {
        k: math.comb(4, k) * math.comb(6, 3 - k)
        for k in (1, 2, 3)
    }
    assert por_k == {1: 60, 2: 36, 3: 4}
    assert sum(por_k.values()) == 100
    assert 60 * 1 + 36 * 2 + 4 * 3 == 60 + 72 + 12 == 144

    # Permutacoes circulares: n = 4 -> 3! = 6
    assert math.factorial(4) // 4 == math.factorial(3) == 6

    # Coeficiente multinomial: 6 simbolos com tres '0', dois '1' e um '2'
    palavras_mult = set(permutations(["0", "0", "0", "1", "1", "2"]))
    assert len(palavras_mult) == math.factorial(6) // (
        math.factorial(3) * math.factorial(2) * math.factorial(1)
    ) == 60

    # Identidade de Pascal em n=5, k=2
    assert math.comb(4, 1) + math.comb(4, 2) == 4 + 6 == 10 == math.comb(5, 2)
    for n in range(1, 10):
        for k in range(1, n):
            assert math.comb(n, k) == math.comb(n - 1, k - 1) + math.comb(n - 1, k)

    # Teorema Binomial e corolarios
    for n in range(0, 9):
        assert sum(math.comb(n, k) for k in range(n + 1)) == 2 ** n
        if n >= 1:
            assert sum(((-1) ** k) * math.comb(n, k) for k in range(n + 1)) == 0
        for x, y in ((2, 3), (3, -2), (-1, 4)):
            lhs = (x + y) ** n
            rhs = sum(math.comb(n, k) * (x ** (n - k)) * (y ** k) for k in range(n + 1))
            assert lhs == rhs

    # Comite com lider: n = 4 -> 32
    assert sum(k * math.comb(4, k) for k in range(5)) == 32 == 4 * (2 ** 3)
    for n in range(1, 10):
        assert sum(k * math.comb(n, k) for k in range(n + 1)) == n * (2 ** (n - 1))

    # Identidade de Vandermonde e corolario soma dos quadrados (n = 3 -> 20)
    assert sum(math.comb(3, k) ** 2 for k in range(4)) == 1 + 9 + 9 + 1 == 20 == math.comb(6, 3)
    for m in range(0, 7):
        for n in range(0, 7):
            for r in range(0, m + n + 1):
                lhs = sum(math.comb(m, k) * math.comb(n, r - k) for k in range(r + 1))
                assert lhs == math.comb(m + n, r)


def verify_chk_cotas_canais() -> float:
    """Checkpoint 1: x1 + x2 + x3 + x4 = 12 com xi >= 1 -> 165."""
    sols = [
        (x1, x2, x3, x4)
        for x1 in range(1, 13)
        for x2 in range(1, 13 - x1)
        for x3 in range(1, 13 - x1 - x2)
        for x4 in [12 - x1 - x2 - x3]
        if x4 >= 1
    ]
    ans = math.comb(8 + 4 - 1, 4 - 1)
    assert ans == math.comb(11, 3) == 165
    assert len(sols) == 165
    # Traps conferidos
    assert math.comb(12 + 4 - 1, 4 - 1) == 455
    assert math.comb(11, 4) == 330
    assert math.comb(12, 4) == 495
    return float(ans)


def verify_we_banda_contagem_dupla() -> None:
    """Exemplo 12.1: banda (18 blocos, cotas 2,3,1,2 -> 286) e contagem dupla (336)."""
    # Parte A
    cotas = (2, 3, 1, 2)
    assert sum(cotas) == 8
    saldo = 18 - sum(cotas)
    assert saldo == 10
    sols_a = estrelas_barras_solucoes(saldo, 4)
    assert len(sols_a) == math.comb(13, 3) == 286

    # Conferencia direta sem deslocamento
    direto_a = [
        (x1, x2, x3, x4)
        for x1 in range(2, 19)
        for x2 in range(3, 19 - x1)
        for x3 in range(1, 19 - x1 - x2)
        for x4 in [18 - x1 - x2 - x3]
        if x4 >= 2
    ]
    assert len(direto_a) == 286

    # Parte B: sum_{k=0}^4 k * C(4,k) * C(6, 4-k) = 4 * C(9, 3) = 336
    parcelas = [k * math.comb(4, k) * math.comb(6, 4 - k) for k in range(5)]
    assert parcelas == [0, 80, 180, 72, 4]
    assert sum(parcelas) == 336
    assert 4 * math.comb(9, 3) == 4 * 84 == 336


def verify_codewalk_contagem_bijecoes() -> None:
    """Espelho do codewalk cap12-code-contagem-bijecoes."""
    sols = estrelas_barras_solucoes(5, 3)
    assert len(sols) == len(set(sols)) == math.comb(5 + 3 - 1, 3 - 1) == 21
    assert all(sum(v) == 5 and all(x >= 0 for x in v) for v in sols)

    # Comite-lider para n = 5
    servidores = range(5)
    via_comite = sum(
        len(comite)
        for k in range(6)
        for comite in combinations(servidores, k)
    )
    via_lider = sum(
        1
        for lider in servidores
        for r in range(5)
        for _ in combinations([s for s in servidores if s != lider], r)
    )
    assert via_comite == via_lider == 5 * (2 ** 4) == 80

    # Vandermonde para m=4, n=5, r=3
    criticos = [f"C{i}" for i in range(4)]
    comuns = [f"N{j}" for j in range(5)]
    todos = criticos + comuns
    lado_direito = sum(1 for _ in combinations(todos, 3))
    lado_esquerdo = sum(
        1
        for k in range(4)
        for _ in combinations(criticos, k)
        for _ in combinations(comuns, 3 - k)
    )
    assert lado_esquerdo == lado_direito == math.comb(9, 3) == 84


def verify_chk_contagem_dupla() -> float:
    """Checkpoint 2: 3m = 12 * 5 -> m = 20."""
    total_incidencias = 12 * 5
    assert total_incidencias == 60
    assert total_incidencias % 3 == 0
    m = total_incidencias // 3
    assert m == 20
    # Traps conferidos: 60, 15, 36
    assert 12 * 3 == 36
    return float(m)


def verify_ex_01() -> float:
    """Ex 1: P(6,4)=360, anagramas de PARIDADE=10080, C(8,3)=56."""
    item_a = math.perm(6, 4)
    assert item_a == 360

    palavra = "PARIDADE"
    counts = Counter(palavra)
    assert counts["A"] == 2 and counts["D"] == 2 and len(palavra) == 8
    denom = 1
    for c in counts.values():
        denom *= math.factorial(c)
    item_b = math.factorial(len(palavra)) // denom
    assert item_b == 10080
    # Verificacao por escolhas encadeadas e enumeracao exaustiva
    assert math.comb(8, 2) * math.comb(6, 2) * math.factorial(4) == 28 * 15 * 24 == 10080
    assert len(set(permutations(palavra))) == 10080

    item_c = math.comb(8, 3)
    assert item_c == 56

    # Traps: 40320 (8!), 20160 (8!/2!), 360 (item a)
    assert math.factorial(8) == 40320
    assert math.factorial(8) // 2 == 20160
    return float(item_b)


def verify_ex_02() -> float:
    """Ex 2: x1+..+x5 = 20 com cotas (3,2,2,1,0) -> 1820; desigualdade <=20 -> 6188."""
    cotas = (3, 2, 2, 1, 0)
    assert sum(cotas) == 8
    saldo = 20 - sum(cotas)
    assert saldo == 12

    item_b = math.comb(saldo + 5 - 1, 5 - 1)
    assert item_b == math.comb(16, 4) == 1820
    assert len(estrelas_barras_solucoes(12, 5)) == 1820

    item_c = math.comb(saldo + 6 - 1, 6 - 1)
    assert item_c == math.comb(17, 5) == 6188
    assert sum(math.comb(s + 4, 4) for s in range(saldo + 1)) == 6188

    # Sanity check: n' = 0
    assert math.comb(4, 4) == 1 and math.comb(5, 5) == 1

    # Traps: 10626 = C(24,4), 4368 = C(16,5), 6188 = item (c)
    assert math.comb(20 + 5 - 1, 4) == 10626
    assert math.comb(16, 5) == 4368
    return float(item_b)


def verify_ex_03() -> float:
    """Ex 3: coef x^6 y^3 em (2x^2 - y)^6 = -160; subconjuntos pares != vazio em n=9 -> 255; sum k^2 C(9,k) = 11520."""
    # (a) k = 3
    coef = math.comb(6, 3) * (2 ** 3) * ((-1) ** 3)
    assert coef == -160

    # (b) subconjuntos nao vazios de tamanho par em n = 9
    pares_nao_vazios = sum(math.comb(9, k) for k in range(2, 10, 2))
    assert pares_nao_vazios == (2 ** 8) - 1 == 256 - 1 == 255

    # (c) sum_{k=0}^9 k^2 C(9, k) = 9 * 10 * 2^7 = 11520
    soma_k2 = sum((k ** 2) * math.comb(9, k) for k in range(10))
    formula_k2 = 9 * 10 * (2 ** 7)
    assert soma_k2 == formula_k2 == 90 * 128 == 11520

    # Sanity check n = 3 -> 24
    assert sum((k ** 2) * math.comb(3, k) for k in range(4)) == 3 * 4 * 2 == 24

    # Traps: 160, -20, 255
    assert -math.comb(6, 3) == -20
    return float(coef)


def verify_ex_04() -> None:
    """Ex 4: claim_eval sobre taco de hoquei (V), caixas identicas k^n/k! (F), sum C(n,k)2^k=3^n (V)."""
    # (a) Taco de hoquei
    for r in range(0, 6):
        for n in range(r, 10):
            lhs = sum(math.comb(j, r) for j in range(r, n + 1))
            assert lhs == math.comb(n + 1, r + 1)
    assert sum(math.comb(j, 2) for j in range(2, 6)) == 1 + 3 + 6 + 10 == 20 == math.comb(6, 3)

    # (b) Contraexemplo n = 2, k = 3: 3^2 / 3! = 1.5 nao e inteiro; real = 2 particoes
    assert (3 ** 2) % math.factorial(3) != 0
    # Enumeracao de particoes de {0, 1} em ate 3 grupos nao rotulados
    particoes_2_em_3 = set()
    for atribuicao in product(range(3), repeat=2):
        grupos = frozenset(
            frozenset(i for i, box in enumerate(atribuicao) if box == b)
            for b in range(3)
            if any(box == b for box in atribuicao)
        )
        particoes_2_em_3.add(grupos)
    assert len(particoes_2_em_3) == 2

    # Caso fortuito n = 2, k = 2 mencionado em common_pitfall
    assert (2 ** 2) // math.factorial(2) == 2

    # (c) sum C(n, k) 2^k = 3^n
    for n in range(0, 10):
        assert sum(math.comb(n, k) * (2 ** k) for k in range(n + 1)) == 3 ** n
    assert [math.comb(4, k) * (2 ** k) for k in range(5)] == [1, 8, 24, 32, 16]
    assert sum([1, 8, 24, 32, 16]) == 81 == 3 ** 4


def verify_ex_05() -> float:
    """Ex 5: auditoria de comites de 4 dentre 5 dados + 3 controle com >= 2 dados -> 65."""
    dados = [f"D{i}" for i in range(5)]
    controle = [f"C{j}" for j in range(3)]
    todos = dados + controle

    # Total alegado pelo analista
    alegado = math.comb(5, 2) * math.comb(6, 2)
    assert alegado == 10 * 15 == 150

    # Enumeracao exaustiva dos comites validos
    comites_validos = [
        c for c in combinations(todos, 4) if sum(1 for x in c if x in dados) >= 2
    ]
    assert len(comites_validos) == 65

    # Particao por k in {2, 3, 4} e fibras C(k, 2)
    c_k = {k: math.comb(5, k) * math.comb(3, 4 - k) for k in (2, 3, 4)}
    assert c_k == {2: 30, 3: 30, 4: 5}
    assert sum(c_k.values()) == 65

    soma_ponderada = sum(c_k[k] * math.comb(k, 2) for k in (2, 3, 4))
    assert (30 * 1, 30 * 3, 5 * 6) == (30, 90, 30)
    assert soma_ponderada == 150 == alegado

    # Conferencia por complemento (nao ha comite com 0 dados pois so ha 3 de controle)
    assert math.comb(8, 4) == 70
    assert 70 - math.comb(5, 1) * math.comb(3, 3) == 65

    # Item (c): sum_{k=2}^n C(k,2) C(n,k) = C(n,2) 2^(n-2)
    for n in range(2, 12):
        lhs = sum(math.comb(k, 2) * math.comb(n, k) for k in range(2, n + 1))
        rhs = math.comb(n, 2) * (2 ** (n - 2))
        assert lhs == rhs
    assert [math.comb(k, 2) * math.comb(4, k) for k in (2, 3, 4)] == [6, 12, 6]
    assert sum([6, 12, 6]) == 24 == math.comb(4, 2) * (2 ** 2)

    # Traps: 150, 75 (= 150 / 2), 70 (= C(8,4))
    assert alegado // 2 == 75
    return float(65)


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
    verify_prose_and_pitfalls()
    chk_cotas = verify_chk_cotas_canais()
    verify_we_banda_contagem_dupla()
    verify_codewalk_contagem_bijecoes()
    chk_dupla = verify_chk_contagem_dupla()
    ex01 = verify_ex_01()
    ex02 = verify_ex_02()
    ex03 = verify_ex_03()
    verify_ex_04()
    ex05 = verify_ex_05()

    validate_env_numeric_checks({
        "cap12-chk-cotas-canais": chk_cotas,
        "cap12-chk-contagem-dupla": chk_dupla,
        "cap12-ex-01": ex01,
        "cap12-ex-02": ex02,
        "cap12-ex-03": ex03,
        "cap12-ex-05": ex05,
    })
    print("cap12_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
