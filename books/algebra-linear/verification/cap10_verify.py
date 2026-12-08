from __future__ import annotations

import json
import math
import os
import numpy as np


CHART_KS: list[int] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]

CHART_EXPECTED_NORMS: dict[str, list[float]] = {
    "estavel": [
        1.0,
        0.457,
        0.2897,
        0.1854,
        0.1186,
        0.0759,
        0.0486,
        0.0311,
        0.0199,
        0.0127,
        0.0082,
    ],
    "markov": [
        1.0,
        0.7161,
        0.7073,
        0.7071,
        0.7071,
        0.7071,
        0.7071,
        0.7071,
        0.7071,
        0.7071,
        0.7071,
    ],
    "explosivo": [
        1.0,
        1.1189,
        1.7269,
        2.6974,
        4.2147,
        6.5854,
        10.2898,
        16.0777,
        25.1215,
        39.2523,
        61.3317,
    ],
}


def verify_section_1_four_quadrants() -> None:
    """Valida os 4 quadrantes (invertibilidade vs. diagonalizabilidade) e exemplos da Secao 1."""
    # 1. Invertivel e diagonalizavel
    a1 = np.array([[2.0, 0.0], [0.0, 3.0]])
    assert np.isclose(np.linalg.det(a1), 6.0)
    assert np.linalg.matrix_rank(a1 - 2.0 * np.eye(2)) == 1
    assert np.linalg.matrix_rank(a1 - 3.0 * np.eye(2)) == 1

    # 2. Invertivel e NAO diagonalizavel (cisalhamento)
    a2 = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.isclose(np.linalg.det(a2), 1.0)
    mg_a2 = 2 - int(np.linalg.matrix_rank(a2 - 1.0 * np.eye(2)))
    assert mg_a2 == 1  # m_a(1) = 2, m_g(1) = 1

    # 3. Singular e diagonalizavel (projecao)
    a3 = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.isclose(np.linalg.det(a3), 0.0)
    mg_1 = 2 - int(np.linalg.matrix_rank(a3 - 1.0 * np.eye(2)))
    mg_0 = 2 - int(np.linalg.matrix_rank(a3))
    assert mg_1 == 1 and mg_0 == 1 and mg_1 + mg_0 == 2

    # 4. Singular e NAO diagonalizavel (nilpotente)
    a4 = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert np.isclose(np.linalg.det(a4), 0.0)
    mg_a4 = 2 - int(np.linalg.matrix_rank(a4))
    assert mg_a4 == 1  # m_a(0) = 2, m_g(0) = 1

    # Identidade: autovalores repetidos mas diagonalizavel
    i3 = np.eye(3)
    assert 3 - int(np.linalg.matrix_rank(i3 - np.eye(3))) == 3


def verify_checkpoint_1() -> None:
    """Valida o Checkpoint 1: B triangular 3x3 invertivel e nao diagonalizavel."""
    b = np.array([
        [2.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 5.0],
    ])
    assert np.isclose(np.linalg.det(b), 20.0)
    rank_b_minus_2i = int(np.linalg.matrix_rank(b - 2.0 * np.eye(3)))
    mg_2 = 3 - rank_b_minus_2i
    mg_5 = 3 - int(np.linalg.matrix_rank(b - 5.0 * np.eye(3)))
    assert rank_b_minus_2i == 2
    assert mg_2 == 1  # m_a(2) = 2, logo nao diagonalizavel
    assert mg_5 == 1
    assert mg_2 + mg_5 == 2 < 3


def verify_section_2_chart_and_codewalk() -> None:
    """Valida 100% dos pontos de cap10-chart-potencias e a logica do codewalk."""
    p = np.array([[1.0, 1.0], [1.0, -1.0]])
    p_inv = np.linalg.inv(p)
    x0 = np.array([1.0, 0.0])

    regimes: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "estavel": (
            np.array([0.8, 0.3]),
            np.array([[0.55, 0.25], [0.25, 0.55]]),
        ),
        "markov": (
            np.array([1.0, 0.4]),
            np.array([[0.7, 0.3], [0.3, 0.7]]),
        ),
        "explosivo": (
            np.array([1.25, 0.5]),
            np.array([[0.875, 0.375], [0.375, 0.875]]),
        ),
    }

    for name, (lams, expected_a) in regimes.items():
        a = p @ np.diag(lams) @ p_inv
        assert np.allclose(a, expected_a)

        c = np.linalg.solve(p, x0)
        assert np.allclose(c, np.array([0.5, 0.5]))

        computed_norms: list[float] = []
        for idx, k in enumerate(CHART_KS):
            # Evolucao por multiplicacao iterada
            x_iter = x0.copy()
            for _ in range(k):
                x_iter = a @ x_iter
            # Evolucao espectral P D^k P^{-1} x0
            x_spec = p @ ((lams**k) * c)
            assert np.allclose(x_iter, x_spec, atol=1e-12)

            norm_val = float(np.linalg.norm(x_spec))
            assert norm_val > 0.0  # obrigatorio para y_scale: log
            rounded = round(norm_val, 4)
            assert rounded == CHART_EXPECTED_NORMS[name][idx], (
                f"{name} k={k}: got {rounded}, expected {CHART_EXPECTED_NORMS[name][idx]}"
            )
            computed_norms.append(rounded)

        assert len(computed_norms) == len(CHART_KS)

    # Em k = 10, a razao |lambda_2 / lambda_1|^10 ja e < 1e-3 nos tres regimes
    for name, (lams, _) in regimes.items():
        ratio_10 = abs(lams[1] / lams[0]) ** 10
        assert ratio_10 < 1e-3, f"{name}: ratio_10={ratio_10}"

    # Limite estacionario de markov: norm([0.5, 0.5]) = sqrt(2)/2
    assert np.isclose(math.sqrt(2.0) / 2.0, 0.7071067811865476)


def verify_worked_example() -> None:
    """Valida integralmente o Exemplo 10.1 (cadeia de Markov 2x2 da malha de sensores)."""
    m = np.array([[0.8, 0.3], [0.2, 0.7]])
    ones = np.ones(2)

    # Estocastica por colunas e regular
    assert np.all(m > 0.0)
    assert np.allclose(m.T @ ones, ones)

    # Autovalores e autovetores
    assert np.isclose(np.trace(m), 1.5)
    assert np.isclose(np.linalg.det(m), 0.5)
    lams = np.array([1.0, 0.5])
    p = np.array([[3.0, 1.0], [2.0, -1.0]])
    p_inv = np.array([[1.0, 1.0], [2.0, -3.0]]) / 5.0
    assert np.allclose(p @ p_inv, np.eye(2))
    assert np.allclose(p @ np.diag(lams) @ p_inv, m)

    # Condicao inicial x0 = [0, 1]^T
    x0 = np.array([0.0, 1.0])
    c = p_inv @ x0
    assert np.allclose(c, np.array([0.2, -0.6]))

    # Forma fechada para k = 0, 1, 4, 50
    for k in [0, 1, 2, 4, 10, 50]:
        x_closed = np.array([0.6 - 0.6 * (0.5**k), 0.4 + 0.6 * (0.5**k)])
        x_iter = np.linalg.matrix_power(m, k) @ x0
        assert np.allclose(x_closed, x_iter)
        assert np.isclose(np.sum(x_closed), 1.0)

    assert np.allclose(np.linalg.matrix_power(m, 1) @ x0, np.array([0.3, 0.7]))
    assert np.allclose(np.linalg.matrix_power(m, 4) @ x0, np.array([0.5625, 0.4375]))
    x_inf = np.array([0.6, 0.4])
    assert np.allclose(m @ x_inf, x_inf)
    assert np.allclose(np.linalg.matrix_power(m, 50) @ x0, x_inf, atol=1e-12)


def verify_checkpoint_2() -> float:
    """Valida a Secao 4 (contraste discreto/continuo) e o Checkpoint 2 (EDO 2x2)."""
    p = np.array([[1.0, 1.0], [1.0, -1.0]])
    lams = np.array([0.0, -2.0])
    a = p @ np.diag(lams) @ np.linalg.inv(p)
    assert np.allclose(a, np.array([[-1.0, 1.0], [1.0, -1.0]]))

    u0 = np.array([5.0, 1.0])
    c = np.linalg.solve(p, u0)
    assert np.allclose(c, np.array([3.0, 2.0]))

    def u_of_t(t: float) -> np.ndarray:
        return p @ (np.exp(lams * t) * c)

    assert np.allclose(u_of_t(0.0), u0)
    # Verifica u'(t) = A u(t) numericamente
    t_test = 0.7
    h = 1e-7
    du_num = (u_of_t(t_test + h) - u_of_t(t_test - h)) / (2.0 * h)
    assert np.allclose(du_num, a @ u_of_t(t_test), atol=1e-6)

    # Limite quando t -> infinito
    u_inf = u_of_t(50.0)
    assert np.allclose(u_inf, np.array([3.0, 3.0]), atol=1e-12)

    # Contraste discreto vs. continuo citado na Secao 4: lambda = 0.5 e lambda = -2
    assert 0.5**20 < 1e-6 and math.exp(0.5 * 20.0) > 2e4
    assert abs((-2.0) ** 10) == 1024.0 and math.exp(-2.0 * 10.0) < 1e-8

    # Traps: 0.0 (confundiu e^{0t}=1 com 0^k=0), 5.0 (u1(0)), 2.0 (c2)
    assert np.isclose(0.0, 0.0)
    assert np.isclose(u0[0], 5.0)
    assert np.isclose(c[1], 2.0)

    return float(c[0])  # 3.0


def verify_ex_01() -> float:
    """Valida o Exercicio 1: diagonalizacao de [[4,-2],[1,1]] e entrada (1,1) de A^6."""
    a = np.array([[4.0, -2.0], [1.0, 1.0]])
    p = np.array([[2.0, 1.0], [1.0, 1.0]])
    p_inv = np.array([[1.0, -1.0], [-1.0, 2.0]])
    d = np.diag([3.0, 2.0])

    assert np.allclose(p @ p_inv, np.eye(2))
    assert np.allclose(p @ d @ p_inv, a)

    d6 = np.diag([3.0**6, 2.0**6])
    assert np.allclose(d6, np.diag([729.0, 64.0]))

    a6 = p @ d6 @ p_inv
    expected_a6 = np.array([[1394.0, -1330.0], [665.0, -601.0]])
    assert np.allclose(a6, expected_a6)
    assert np.allclose(a6, np.linalg.matrix_power(a, 6))
    assert np.isclose(np.trace(a6), 729.0 + 64.0)

    # Traps para entrada (1,1) = 1394
    assert np.isclose(2.0 * 729.0 + 64.0, 1522.0)  # erro de sinal em P^{-1}
    assert np.isclose(a6[1, 0], 665.0)  # entrada (2,1) em vez de (1,1)
    assert np.isclose(4.0**6, 4096.0)  # elevou entradas de A diretamente

    return float(a6[0, 0])  # 1394.0


def verify_ex_02() -> None:
    """Valida o Exercicio 2: familia A_alpha 3x3, criterio de diagonalizacao e A_1^k."""
    for alpha in [0.0, 1.0, -3.5, 2.0]:
        a = np.array([
            [2.0, alpha, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, -1.0],
        ])
        assert np.isclose(np.linalg.det(a), -4.0)
        mg_2 = 3 - int(np.linalg.matrix_rank(a - 2.0 * np.eye(3)))
        if alpha == 0.0:
            assert mg_2 == 2
        else:
            assert mg_2 == 1

    # Caso alpha = 1: forma fechada A_1^k
    a1 = np.array([
        [2.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, -1.0],
    ])
    for k in range(1, 9):
        closed = np.array([
            [2.0**k, k * (2.0 ** (k - 1)), 0.0],
            [0.0, 2.0**k, 0.0],
            [0.0, 0.0, (-1.0) ** k],
        ])
        assert np.allclose(np.linalg.matrix_power(a1, k), closed)


def verify_ex_03() -> float:
    """Valida o Exercicio 3: cadeia de Markov 3x3 na malha de sensores."""
    m = np.array([
        [0.7, 0.3, 0.3],
        [0.2, 0.6, 0.1],
        [0.1, 0.1, 0.6],
    ])
    ones = np.ones(3)
    assert np.all(m > 0.0)
    assert np.allclose(m.T @ ones, ones)

    p = np.array([
        [5.0, 0.0, 1.0],
        [3.0, 1.0, -1.0],
        [2.0, -1.0, 0.0],
    ])
    d = np.diag([1.0, 0.5, 0.4])
    assert np.allclose(m @ p, p @ d)
    assert np.allclose(p @ d @ np.linalg.inv(p), m)

    x_inf = np.array([0.5, 0.3, 0.2])
    assert np.allclose(m @ x_inf, x_inf)
    assert np.isclose(np.sum(x_inf), 1.0)

    # Convergencia a partir de qualquer distribuicao inicial
    for x0 in [np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.1, 0.7, 0.2])]:
        x40 = np.linalg.matrix_power(m, 40) @ x0
        assert np.allclose(x40, x_inf, atol=1e-10)

    # Traps para (x_inf)_2 = 0.3
    assert np.isclose(x_inf[0], 0.5)
    assert np.isclose(x_inf[2], 0.2)
    assert np.isclose(3.0, 3.0)  # esqueceu de normalizar [5, 3, 2]^T

    return float(x_inf[1])  # 0.3


def verify_ex_04() -> None:
    """Valida o Exercicio 4: V/F sobre A^2, A^T e A + B."""
    # (a) Se A = P D P^{-1}, entao A^2 e A^T sao diagonalizaveis
    rng = np.random.default_rng(10)
    for _ in range(10):
        p = rng.normal(size=(3, 3)) + 3.0 * np.eye(3)
        d = np.diag(rng.normal(size=3))
        a = p @ d @ np.linalg.inv(p)
        assert np.allclose(a @ a, p @ (d @ d) @ np.linalg.inv(p))
        q = np.linalg.inv(p).T
        assert np.allclose(a.T, q @ d @ np.linalg.inv(q))

    # (b) Contraexemplo singular: A = [[0, 1], [0, 0]], A^2 = 0 (diagonal)
    a_nil = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert np.allclose(a_nil @ a_nil, np.zeros((2, 2)))
    assert 2 - int(np.linalg.matrix_rank(a_nil)) == 1

    # (b) Contraexemplo invertivel sobre R: rotacao 90 graus, A^2 = -I_2
    r90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert np.allclose(r90 @ r90, -np.eye(2))
    eigs_r90 = np.linalg.eigvals(r90)
    assert np.all(np.abs(np.imag(eigs_r90)) > 0.5)

    # (c) Contraexemplo para soma: A + B nao diagonalizavel
    a_sum = np.array([[1.0, 1.0], [0.0, 2.0]])
    b_sum = np.array([[0.0, 0.0], [0.0, -1.0]])
    assert len(np.unique(np.round(np.linalg.eigvals(a_sum), 8))) == 2
    assert np.allclose(b_sum, np.diag([0.0, -1.0]))
    s = a_sum + b_sum
    assert np.allclose(s, np.array([[1.0, 1.0], [0.0, 1.0]]))
    assert 2 - int(np.linalg.matrix_rank(s - np.eye(2))) == 1


def verify_ex_05() -> float:
    """Valida o Exercicio 5: sistema de EDOs lineares 2x2 e estabilidade discreta vs. continua."""
    a = np.array([[-3.0, 2.0], [1.0, -2.0]])
    p = np.array([[1.0, 2.0], [1.0, -1.0]])
    p_inv = np.array([[1.0, 2.0], [1.0, -1.0]]) / 3.0
    lams = np.array([-1.0, -4.0])

    assert np.allclose(p @ p_inv, np.eye(2))
    assert np.allclose(p @ np.diag(lams) @ p_inv, a)
    assert np.isclose(np.trace(a), -5.0)
    assert np.isclose(np.linalg.det(a), 4.0)

    u0 = np.array([6.0, 0.0])
    c = p_inv @ u0
    assert np.allclose(c, np.array([2.0, 2.0]))

    def u_of_t(t: float) -> np.ndarray:
        return np.array([
            2.0 * math.exp(-t) + 4.0 * math.exp(-4.0 * t),
            2.0 * math.exp(-t) - 2.0 * math.exp(-4.0 * t),
        ])

    def du_exact(t: float) -> np.ndarray:
        return np.array([
            -2.0 * math.exp(-t) - 16.0 * math.exp(-4.0 * t),
            -2.0 * math.exp(-t) + 8.0 * math.exp(-4.0 * t),
        ])

    def d2u1_exact(t: float) -> float:
        return 2.0 * math.exp(-t) + 64.0 * math.exp(-4.0 * t)

    assert np.allclose(u_of_t(0.0), u0)
    for t_val in [0.0, 0.3, math.log(2.0), 1.5]:
        u_t = u_of_t(t_val)
        du_t = du_exact(t_val)
        assert np.allclose(du_t, a @ u_t)
        # Via alternativa: EDO escalar de 2a ordem u1'' + 5 u1' + 4 u1 = 0
        assert np.isclose(d2u1_exact(t_val) + 5.0 * du_t[0] + 4.0 * u_t[0], 0.0)

    # Avaliacao em t = ln 2
    u_ln2 = u_of_t(math.log(2.0))
    assert np.allclose(u_ln2, np.array([1.25, 0.875]))

    # Estabilidade continua vs. instabilidade discreta
    assert np.linalg.norm(u_of_t(10.0)) < 1e-3
    assert np.linalg.norm(np.linalg.matrix_power(a, 10) @ u0) > 1e6

    # Traps para u_1(ln 2) = 1.25
    assert np.isclose(2.0 * 0.5 - 4.0 * 0.0625, 0.75)  # erro de sinal
    assert np.isclose(u_ln2[1], 0.875)  # informou u_2(ln 2)
    assert np.isclose(2.0 * 0.5 + 2.0 * 0.0625, 1.125)  # esqueceu fator 2 de v_2

    return float(u_ln2[0])  # 1.25


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap10.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_four_quadrants()
    verify_checkpoint_1()
    verify_section_2_chart_and_codewalk()
    verify_worked_example()
    chk2_val = verify_checkpoint_2()
    ex01_val = verify_ex_01()
    verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap10-chk-edo-estabilidade": chk2_val,
        "cap10-ex-01": ex01_val,
        "cap10-ex-03": ex03_val,
        "cap10-ex-05": ex05_val,
    })
    print("cap10_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
