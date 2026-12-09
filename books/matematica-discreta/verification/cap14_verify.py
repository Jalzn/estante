from __future__ import annotations

import json
import math
import os
from fractions import Fraction


def fib_iterative(n: int) -> int:
    """Calcula F_n em O(n) com inteiros de precisão arbitrária."""
    if n < 0:
        raise ValueError("n deve ser não negativo")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def fib_binet_float(n: int) -> int:
    """Aproxima F_n pela fórmula de Binet em ponto flutuante IEEE 754 (float64)."""
    sqrt5 = math.sqrt(5.0)
    phi = (1.0 + sqrt5) / 2.0
    psi = (1.0 - sqrt5) / 2.0
    return round((phi ** n - psi ** n) / sqrt5)


def mat2_mul(
    a: tuple[tuple[int, int], tuple[int, int]],
    b: tuple[tuple[int, int], tuple[int, int]],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Multiplica duas matrizes 2x2 de inteiros exatos."""
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ),
    )


def mat2_pow(
    m: tuple[tuple[int, int], tuple[int, int]],
    n: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Eleva matriz 2x2 à n-ésima potência em O(log n) multiplicações."""
    res: tuple[tuple[int, int], tuple[int, int]] = ((1, 0), (0, 1))
    base = m
    exp = n
    while exp > 0:
        if exp % 2 == 1:
            res = mat2_mul(res, base)
        base = mat2_mul(base, base)
        exp //= 2
    return res


def fib_matrix(n: int) -> int:
    """Calcula F_n via potência da matriz companheira M^n em O(log n)."""
    if n == 0:
        return 0
    m_pow = mat2_pow(((1, 1), (1, 0)), n)
    return m_pow[1][0]


def linear_rec_matrix(c1: int, c2: int, a0: int, a1: int, n: int) -> int:
    """Calcula a_n = c1*a_{n-1} + c2*a_{n-2} via potência da matriz companheira."""
    if n == 0:
        return a0
    m_pow = mat2_pow(((c1, c2), (1, 0)), n)
    return m_pow[1][0] * a1 + m_pow[1][1] * a0


def verify_intro_models() -> None:
    """Verifica cadeias binárias sem '11' e Torres de Hanói."""
    # Cadeias binárias sem '11' por força bruta até n = 10
    b = {1: 2, 2: 3}
    for n in range(3, 13):
        b[n] = b[n - 1] + b[n - 2]
    for n in range(1, 11):
        brute = sum(
            1
            for mask in range(1 << n)
            if "11" not in format(mask, f"0{n}b")
        )
        assert brute == b[n] == fib_iterative(n + 2)
    assert b[3] == 5 and b[4] == 8 and b[8] == 55

    # Torres de Hanói: H_n = 2*H_{n-1} + 1, H_0 = 0, H_1 = 1
    h = 0
    for n in range(1, 21):
        h = 2 * h + 1
        assert h == (1 << n) - 1


def verify_chart_data() -> None:
    """Verifica todos os pontos do gráfico cap14-chart-recorrencias (n = 2, 4, ..., 24)."""
    ns = list(range(2, 25, 2))
    expected_labels = [str(n) for n in ns]
    assert expected_labels == [
        "2", "4", "6", "8", "10", "12", "14", "16", "18", "20", "22", "24"
    ]

    n_log_n_yaml = [2.0, 8.0, 15.51, 24.0, 33.22, 43.02, 53.3, 64.0, 75.06, 86.44, 98.11, 110.04]
    n_sq_yaml = [4, 16, 36, 64, 100, 144, 196, 256, 324, 400, 484, 576]
    fib_yaml = [1, 3, 8, 21, 55, 144, 377, 987, 2584, 6765, 17711, 46368]
    pow2_yaml = [4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216]

    for idx, n in enumerate(ns):
        val_nlogn = round(n * math.log2(n), 2)
        assert abs(val_nlogn - n_log_n_yaml[idx]) <= 1e-9, f"n={n}: {val_nlogn} != {n_log_n_yaml[idx]}"
        assert n * n == n_sq_yaml[idx]
        assert fib_iterative(n) == fib_yaml[idx]
        assert (1 << n) == pow2_yaml[idx]
        # Todos os valores devem ser estritamente positivos para y_scale: log
        assert n_log_n_yaml[idx] > 0 and n_sq_yaml[idx] > 0
        assert fib_yaml[idx] > 0 and pow2_yaml[idx] > 0

    # Marcos citados na prosa e anotações do gráfico
    assert fib_iterative(12) == 144 == 12 ** 2
    assert fib_iterative(24) == 46368
    assert 24 ** 2 == 576
    assert fib_iterative(24) / (24 ** 2) == 80.5
    assert (1 << 20) == 1_048_576
    assert (1 << 24) == 16_777_216


def verify_codewalk_and_presets() -> None:
    """Verifica o codewalk executável, divergência de Binet em float64 e presets do lab."""
    # Conferir que Binet em float64 acerta até n = 70 e erra em n = 71
    for n in range(0, 71):
        exact = fib_iterative(n)
        assert fib_matrix(n) == exact
        assert fib_binet_float(n) == exact
    f71_exact = fib_iterative(71)
    assert f71_exact == 308_061_521_170_129
    assert fib_matrix(71) == f71_exact
    assert fib_binet_float(71) != f71_exact

    # F_75 citado no codewalk
    f75 = fib_iterative(75)
    assert f75 == 2_111_485_077_978_050
    assert fib_matrix(75) == f75
    assert fib_binet_float(75) != f75

    # Raiz dupla no codewalk: a_n = 4*a_{n-1} - 4*a_{n-2}, a_0 = 1, a_1 = 5 -> (1 + 1.5*n)*2^n
    a0, a1 = 1, 5
    seq = [a0, a1]
    for _ in range(2, 20):
        seq.append(4 * seq[-1] - 4 * seq[-2])
    for n in range(20):
        closed = Fraction(1, 1) + Fraction(3, 2) * n
        closed_val = closed * (2 ** n)
        assert closed_val.denominator == 1
        assert int(closed_val) == seq[n] == linear_rec_matrix(4, -4, a0, a1, n)

    # Raízes complexas (oscilação pura): a_n = -a_{n-2}, a_0 = 1, a_1 = 0 -> cos(n*pi/2)
    osc = [1, 0]
    for n in range(2, 16):
        osc.append(-osc[n - 2])
    for n in range(16):
        assert abs(osc[n] - math.cos(n * math.pi / 2.0)) <= 1e-12


def verify_we_raiz_dupla_ressonancia() -> None:
    """Exemplo 14.1: a_n = 4*a_{n-1} - 4*a_{n-2} + 3*2^n, a_0 = 1, a_1 = 5."""
    seq = [1, 5]
    for n in range(2, 16):
        seq.append(4 * seq[n - 1] - 4 * seq[n - 2] + 3 * (2 ** n))
    for n in range(16):
        closed = (Fraction(1, 1) + Fraction(3, 2) * n * n) * (2 ** n)
        assert closed.denominator == 1
        assert int(closed) == seq[n]
    assert seq[0] == 1 and seq[1] == 5 and seq[2] == 28 and seq[3] == 116 and seq[4] == 400


def verify_we_teorema_mestre() -> None:
    """Exemplo 14.2: verificação exata de Karatsuba, mergesort, Caso 3 e Strassen em potências de 2."""
    # Expoentes críticos
    log2_3 = math.log2(3)
    log2_7 = math.log2(7)
    assert abs(round(log2_3, 3) - 1.585) <= 1e-9
    assert abs(round(log2_7, 3) - 2.807) <= 1e-9

    # Karatsuba: T(n) = 3*T(n/2) + n, T(1) = 1 -> T(2^k) = 3^{k+1} - 2^{k+1}
    t_kar = 1
    for k in range(1, 12):
        n = 1 << k
        t_kar = 3 * t_kar + n
        assert t_kar == (3 ** (k + 1)) - (2 ** (k + 1))

    # Mergesort: T(n) = 2*T(n/2) + n, T(1) = 1 -> T(2^k) = 2^k * (k + 1)
    t_ms = 1
    for k in range(1, 12):
        n = 1 << k
        t_ms = 2 * t_ms + n
        assert t_ms == n * (k + 1)

    # Caso 3: T(n) = 2*T(n/2) + n^2, T(1) = 1 -> 2*(n/2)^2 = 0.5*n^2 (c = 1/2 < 1)
    t_c3 = 1
    for k in range(1, 12):
        n = 1 << k
        assert 2 * ((n // 2) ** 2) == Fraction(1, 2) * (n ** 2)
        t_c3 = 2 * t_c3 + n * n
        # T(2^k) = 2*4^k - 2^k
        assert t_c3 == 2 * (4 ** k) - (2 ** k)

    # Strassen: T(n) = 7*T(n/2) + n^2, T(1) = 1 -> T(2^k) = (7/3)*7^k - (4/3)*4^k
    t_str = 1
    for k in range(1, 10):
        n = 1 << k
        t_str = 7 * t_str + n * n
        closed = Fraction(7, 3) * (7 ** k) - Fraction(4, 3) * (4 ** k)
        assert closed.denominator == 1 and int(closed) == t_str


def verify_chk_ressonancia() -> float:
    """Checkpoint 1: a_n = 3*a_{n-1} - 2*a_{n-2} + 4*2^n, a_0 = 0, a_1 = 4 -> C = 8."""
    # Substituindo a_n^(p) = C * n * 2^n na recorrência:
    # C*n*2^n - 3*C*(n-1)*2^{n-1} + 2*C*(n-2)*2^{n-2} = (C/2)*2^n = 4*2^n -> C = 8
    c_val = 8
    seq = [0, 4]
    for n in range(2, 16):
        seq.append(3 * seq[n - 1] - 2 * seq[n - 2] + 4 * (2 ** n))
    for n in range(16):
        closed = 12 - 12 * (2 ** n) + c_val * n * (2 ** n)
        assert closed == seq[n]
    assert seq[2] == 28 and seq[3] == 108
    # Conferir armadilhas (4, 2, -8)
    assert c_val != 4 and c_val != 2 and c_val != -8
    return float(c_val)


def verify_ex_01() -> float:
    """Ex. 1: cadeias binárias sem '11' de comprimento n = 8 -> b_8 = F_10 = 55."""
    b = {1: 2, 2: 3}
    for n in range(3, 11):
        b[n] = b[n - 1] + b[n - 2]
    assert b[8] == 55 == fib_iterative(10) == fib_binet_float(10)
    # Conferir armadilhas: b_7 = 34, F_8 = 21, b_9 = 89
    assert b[7] == 34 and fib_iterative(8) == 21 and b[9] == 89
    return float(b[8])


def verify_ex_02() -> float:
    """Ex. 2: a_n = 6*a_{n-1} - 9*a_{n-2} + 4, a_0 = 2, a_1 = 10 -> a_n = (1 + 2n)*3^n + 1, a_4 = 730."""
    seq = [2, 10]
    for n in range(2, 12):
        seq.append(6 * seq[n - 1] - 9 * seq[n - 2] + 4)
    for n in range(12):
        closed = (1 + 2 * n) * (3 ** n) + 1
        assert closed == seq[n]
    assert seq[2] == 46 and seq[3] == 190 and seq[4] == 730
    # Armadilhas
    assert (1 + 2 * 4) * (3 ** 4) == 729      # esqueceu particular +1
    assert 3 * (3 ** 4) + 1 == 244            # esqueceu termo beta*n*3^n (usou 3*3^n + 1 tentando a_1=10)
    assert (2 + 4) * (3 ** 4) + 1 == 487      # trocou alpha e beta
    return float(seq[4])


def verify_ex_03() -> float:
    """Ex. 3: cadeia de variação no Teorema Mestre e cálculo exato T_2(16) = 1280."""
    # T_2(n) = 4*T_2(n/2) + n^2, T_2(1) = 1 -> T_2(2^k) = 4^k * (k + 1)
    t2 = 1
    for k in range(1, 8):
        n = 1 << k
        t2 = 4 * t2 + n * n
        assert t2 == (4 ** k) * (k + 1)
        if n == 16:
            t2_16 = t2
    assert t2_16 == 1280 == 256 * 5

    # Caso 3 em (c): T_3(n) = 4*T_3(n/2) + n^3 -> 4*(n/2)^3 = (1/2)*n^3 (regularidade c = 1/2 < 1)
    for k in range(1, 8):
        n = 1 << k
        assert 4 * ((n // 2) ** 3) == Fraction(1, 2) * (n ** 3)

    # Armadilhas para T_2(16)
    assert (16 ** 2) * 4 == 1024  # esqueceu o custo das folhas 4^4 * T_2(1)
    assert (16 ** 2) == 256       # esqueceu o fator log_2 n
    assert 4 * 16 * 16 == 1024
    assert 1280 - 256 == 1024
    return float(t2_16)


def verify_ex_04() -> None:
    """Ex. 4: avaliação de afirmações (a) Verdadeira, (b) Falsa, (c) Verdadeira (Cassini)."""
    # (a) Exemplo com raízes complexas conjugadas |r| = 0.5 < 1: r = 0.5*e^{+-i*pi/3}
    # c1 = 2*0.5*cos(pi/3) = 0.5, c2 = -0.25
    c1, c2 = 0.5, -0.25
    seq_a = [10.0, -7.0]
    for _ in range(2, 80):
        seq_a.append(c1 * seq_a[-1] + c2 * seq_a[-2])
    assert abs(seq_a[-1]) < 1e-18

    # (b) T(n) = 2*T(n/2) + n*log_2(n), T(1) = 0 -> T(2^k) = 2^k * k*(k+1)/2 = Theta(n log^2 n)
    t_b = 0
    for k in range(1, 14):
        n = 1 << k
        t_b = 2 * t_b + n * k
        assert t_b == n * k * (k + 1) // 2
    # Verificar que razão T(n)/(n log_2 n) = (k + 1)/2 cresce sem limite
    ratios = [(k + 1) / 2.0 for k in range(1, 14)]
    assert ratios[-1] == 7.0 and ratios[-1] > ratios[0]

    # (c) Identidade de Cassini via matriz companheira M^n
    m = ((1, 1), (1, 0))
    for n in range(1, 40):
        mp = mat2_pow(m, n)
        fn1, fn, fn_1 = fib_iterative(n + 1), fib_iterative(n), fib_iterative(n - 1)
        assert mp == ((fn1, fn), (fn, fn_1))
        det_mp = mp[0][0] * mp[1][1] - mp[0][1] * mp[1][0]
        assert det_mp == ((-1) ** n) == fn1 * fn_1 - fn * fn


def verify_ex_05() -> float:
    """Ex. 5: auditoria de a_n = 2*a_{n-1} + 2^n (a_0 = 1) -> a_n = (n + 1)*2^n, a_6 = 448."""
    seq = [1]
    for n in range(1, 12):
        seq.append(2 * seq[n - 1] + (2 ** n))
    for n in range(12):
        assert seq[n] == (n + 1) * (2 ** n)
    assert seq[0] == 1 and seq[1] == 4 and seq[2] == 12 and seq[6] == 448

    # Verificação combinatória direta até n = 7: cadeias de comprimento n+1 sobre {0, 1, *} com exatamente um '*'
    for n in range(0, 8):
        count = 0
        # Escolhe posição do '*' e preenche os outros n lugares com bits
        for pos in range(n + 1):
            for _mask in range(1 << n):
                count += 1
        assert count == seq[n]

    # Armadilhas
    assert (6 + 1) * (2 ** 5) == 224  # fórmula defeituosa do rascunho
    assert 6 * (2 ** 6) == 384        # esqueceu o termo homogêneo alpha = 1
    assert 2 ** 6 == 64               # apenas a parte homogênea
    return float(seq[6])


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap14.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_intro_models()
    verify_chart_data()
    verify_codewalk_and_presets()
    verify_we_raiz_dupla_ressonancia()
    verify_we_teorema_mestre()
    chk_val = verify_chk_ressonancia()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap14-chk-ressonancia": chk_val,
        "cap14-ex-01": ex01_val,
        "cap14-ex-02": ex02_val,
        "cap14-ex-03": ex03_val,
        "cap14-ex-05": ex05_val,
    })
    print("cap14_verify.py: todas as verificacoes de cap14 passaram com sucesso.")


if __name__ == "__main__":
    main()
