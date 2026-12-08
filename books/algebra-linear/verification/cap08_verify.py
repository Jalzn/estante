from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.linalg import lu, lu_factor, lu_solve


def perm_sign(P: np.ndarray) -> int:
    """Calcula a paridade (-1)^s de uma matriz de permutacao P via ciclos."""
    perm = np.argmax(P, axis=1)
    seen = [False] * len(perm)
    swaps = 0
    for i in range(len(perm)):
        if not seen[i]:
            j, cycle_len = i, 0
            while not seen[j]:
                seen[j] = True
                j = int(perm[j])
                cycle_len += 1
            swaps += cycle_len - 1
    return -1 if (swaps % 2) else 1


def det_via_lu(A: np.ndarray) -> float:
    P_scipy, _, U = lu(A)
    s = perm_sign(P_scipy.T)
    return float(s * np.prod(np.diag(U)))


def verify_section_1_axioms_and_2x2() -> None:
    """Valida a Eq. 8.1, testes em R^2 e propriedades da Proposicao 1."""
    # Cisalhamento, reflexao e projecao
    for k in [-3.0, 0.0, 1.0, 2.5]:
        Sh = np.array([[1.0, k], [0.0, 1.0]])
        assert np.isclose(np.linalg.det(Sh), 1.0)
    assert np.isclose(np.linalg.det(np.array([[1.0, 0.0], [0.0, -1.0]])), -1.0)
    assert np.isclose(np.linalg.det(np.array([[1.0, 0.0], [0.0, 0.0]])), 0.0)

    # A = 10^-3 I_10 -> det = 10^-30, kappa_2 = 1
    A_scale = 1e-3 * np.eye(10)
    assert np.isclose(np.linalg.det(A_scale), 1e-30, rtol=1e-12)
    assert np.isclose(np.linalg.cond(A_scale), 1.0)

    # Propriedades multilineares e alternadas em matriz aleatoria 4x4
    rng = np.random.default_rng(801)
    M = rng.normal(size=(4, 4))
    det_M = float(np.linalg.det(M))
    assert abs(det_M) > 1e-4

    # Troca de linhas inverte sinal
    M_swap = M.copy()
    M_swap[[0, 2]] = M_swap[[2, 0]]
    assert np.isclose(np.linalg.det(M_swap), -det_M)

    # Operacao de cisalhamento preserva det
    M_elim = M.copy()
    M_elim[3] = M_elim[3] + 3.7 * M_elim[1]
    assert np.isclose(np.linalg.det(M_elim), det_M)

    # Escala global c^n
    c = -2.5
    assert np.isclose(np.linalg.det(c * M), (c ** 4) * det_M)

    # Linhas identicas e linha nula
    M_dup = M.copy()
    M_dup[2] = M_dup[0]
    assert np.isclose(np.linalg.det(M_dup), 0.0)
    M_zero = M.copy()
    M_zero[1] = 0.0
    assert np.isclose(np.linalg.det(M_zero), 0.0)


def verify_checkpoint_1() -> float:
    """Valida o Checkpoint 1 (cap08-chk-escala-volume): det(A) = 3 em R^{4x4}."""
    A = np.diag([3.0, 1.0, 1.0, 1.0])
    assert np.isclose(np.linalg.det(A), 3.0)
    B = A.copy()
    B[[0, 2]] = B[[2, 0]]
    assert np.isclose(np.linalg.det(B), -3.0)
    C = -2.0 * B
    det_C = float(np.linalg.det(C))
    assert np.isclose(det_C, -48.0)

    # Traps: 48 (esqueceu troca), -6 (esqueceu expoente 4), 6 (ambos)
    assert np.isclose(((-2.0) ** 4) * 3.0, 48.0)
    assert np.isclose((-2.0) * 3.0, -6.0)
    assert np.isclose((-2.0) * (-3.0), 6.0)
    return det_C


def verify_section_2_product_transpose_similarity() -> None:
    """Valida Teorema Multiplicativo, transposta, semelhança e nao-aditividade."""
    # Nao-aditividade: det(I_2 + I_2) = 4 != 2
    I2 = np.eye(2)
    assert np.isclose(np.linalg.det(I2 + I2), 4.0)
    assert not np.isclose(np.linalg.det(I2 + I2), np.linalg.det(I2) + np.linalg.det(I2))

    rng = np.random.default_rng(802)
    for _ in range(10):
        A = rng.normal(size=(5, 5))
        B = rng.normal(size=(5, 5))
        P = rng.normal(size=(5, 5)) + 4.0 * np.eye(5)
        assert np.isclose(np.linalg.det(A @ B), np.linalg.det(A) * np.linalg.det(B))
        assert np.isclose(np.linalg.det(A.T), np.linalg.det(A))
        assert np.isclose(np.linalg.det(np.linalg.inv(P)), 1.0 / np.linalg.det(P))
        assert np.isclose(np.linalg.det(np.linalg.inv(P) @ A @ P), np.linalg.det(A))


def verify_section_3_table_adjugate_and_pitfall() -> None:
    """Valida a Tabela LU vs Laplace, adjunta 2x2 e contraexemplos do pitfall."""
    # Tabela cap08-tab-lu-vs-laplace
    expected_rows = [
        (3, 18.0, 6, 0.33),
        (5, 83.33333333333333, 120, 1.44),
        (10, 666.6666666666666, 3628800, 5443.2),
        (20, 5333.333333333333, math.factorial(20), math.factorial(20) / (2.0 / 3.0 * 20**3)),
        (50, 83333.33333333333, math.factorial(50), math.factorial(50) / (2.0 / 3.0 * 50**3)),
    ]
    for n, lu_flops, fact_n, ratio in expected_rows:
        assert np.isclose((2.0 / 3.0) * (n ** 3), lu_flops, rtol=1e-9)
        assert math.factorial(n) == fact_n
        assert np.isclose(fact_n / lu_flops, ratio, rtol=2e-2)

    # Adjunta 2x2
    A2 = np.array([[3.0, 5.0], [2.0, 7.0]])
    adj_A2 = np.array([[7.0, -5.0], [-2.0, 3.0]])
    assert np.allclose(A2 @ adj_A2, np.linalg.det(A2) * np.eye(2))

    # Pitfall: det minúsculo bem condicionado vs det=1 mal condicionado
    A_good = 1e-3 * np.eye(10)
    assert np.isclose(np.linalg.det(A_good), 1e-30, rtol=1e-12)
    assert np.isclose(np.linalg.cond(A_good), 1.0)

    B_bad = np.diag([1e6, 1e-6])
    assert np.isclose(np.linalg.det(B_bad), 1.0)
    assert np.isclose(np.linalg.cond(B_bad), 1e12, rtol=1e-9)


def verify_worked_example() -> None:
    """Valida integralmente o Exemplo 8.1, o codewalk e o Checkpoint 2."""
    A = np.array([
        [0.0, 2.0, 1.0],
        [2.0, 4.0, -2.0],
        [1.0, 2.0, 3.0],
    ])
    b = np.array([5.0, 0.0, 12.0])

    P_expected = np.array([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    L_expected = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.0, 1.0],
    ])
    U_expected = np.array([
        [2.0, 4.0, -2.0],
        [0.0, 2.0, 1.0],
        [0.0, 0.0, 4.0],
    ])
    assert np.allclose(P_expected @ A, L_expected @ U_expected)
    assert perm_sign(P_expected) == -1
    assert np.isclose(det_via_lu(A), -16.0)
    assert np.isclose(np.linalg.det(A), -16.0)

    # Expansao por cofatores na linha 1
    det_cof = (
        0.0
        - 2.0 * np.linalg.det(np.array([[2.0, -2.0], [1.0, 3.0]]))
        + 1.0 * np.linalg.det(np.array([[2.0, 4.0], [1.0, 2.0]]))
    )
    assert np.isclose(det_cof, -16.0)

    # Regra de Cramer para x_3
    A3 = A.copy()
    A3[:, 2] = b
    det_A3 = float(np.linalg.det(A3))
    assert np.isclose(det_A3, -48.0)
    x3 = det_A3 / np.linalg.det(A)
    assert np.isclose(x3, 3.0)
    x_full = lu_solve(lu_factor(A), b)
    assert np.allclose(x_full, np.array([1.0, 1.0, 3.0]))

    # Codewalk: underflow e overflow em n=200
    A_small = 1e-3 * np.eye(200)
    A_large = 1e3 * np.eye(200)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        assert det_via_lu(A_small) == 0.0
        assert np.linalg.det(A_small) == 0.0
        assert np.isinf(det_via_lu(A_large))
        sgn_s, log_s = np.linalg.slogdet(A_small)
        sgn_l, log_l = np.linalg.slogdet(A_large)
    assert sgn_s == 1.0 and np.isclose(log_s, 200.0 * math.log(1e-3))
    assert sgn_l == 1.0 and np.isclose(log_l, 200.0 * math.log(1e3))
    assert np.isclose(log_s, -1381.5510557964274, atol=1e-6)

    # Checkpoint 2: A = 0.1 I_400
    A_chk2 = 0.1 * np.eye(400)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        assert np.linalg.det(A_chk2) == 0.0
        sgn_c2, log_c2 = np.linalg.slogdet(A_chk2)
    assert sgn_c2 == 1.0
    assert np.isclose(log_c2, 400.0 * math.log(0.1))
    assert np.isclose(log_c2, -921.0340371976184, atol=1e-6)
    assert np.isclose(log_c2 / math.log(10.0), -400.0)


def verify_ex_01() -> float:
    """Valida o Exercicio 1: operacoes elementares em 3x3 com det(A) = 5."""
    A = np.array([
        [5.0, 1.0, 2.0],
        [0.0, 1.0, -1.0],
        [0.0, 0.0, 1.0],
    ])
    assert np.isclose(np.linalg.det(A), 5.0)
    assert np.isclose(np.linalg.det(2.0 * A), 40.0)
    assert np.isclose(np.linalg.det(A.T @ A), 25.0)
    assert np.isclose(np.linalg.det(np.linalg.inv(A)), 0.2)

    B = A.copy()
    B[[0, 2]] = B[[2, 0]]
    B[0] = B[0] + 4.0 * B[1]
    B[1] = -3.0 * B[1]
    det_B = float(np.linalg.det(B))
    assert np.isclose(det_B, 15.0)

    # Traps: -15, 135, -135
    assert np.isclose((-3.0) * 5.0, -15.0)
    assert np.isclose(((-3.0) ** 3) * (-5.0), 135.0)
    assert np.isclose(((-3.0) ** 3) * 5.0, -135.0)
    return det_B


def verify_ex_02() -> float:
    """Valida o Exercicio 2: determinante 4x4 via PA = LU e cofatores."""
    A = np.array([
        [0.0, 2.0, 0.0, 1.0],
        [2.0, 4.0, 2.0, 0.0],
        [0.0, 0.0, 3.0, 6.0],
        [1.0, 2.0, 0.0, 2.0],
    ])
    P = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    L = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.5, 0.0, -1.0 / 3.0, 1.0],
    ])
    U = np.array([
        [2.0, 4.0, 2.0, 0.0],
        [0.0, 2.0, 0.0, 1.0],
        [0.0, 0.0, 3.0, 6.0],
        [0.0, 0.0, 0.0, 4.0],
    ])
    assert np.allclose(P @ A, L @ U)
    assert perm_sign(P) == -1
    det_A = float(np.linalg.det(A))
    assert np.isclose(det_A, -48.0)
    assert np.isclose(det_via_lu(A), -48.0)

    # Cofatores pela coluna 1
    M21 = np.array([[2.0, 0.0, 1.0], [0.0, 3.0, 6.0], [2.0, 0.0, 2.0]])
    M41 = np.array([[2.0, 0.0, 1.0], [4.0, 2.0, 0.0], [0.0, 3.0, 6.0]])
    assert np.isclose(np.linalg.det(M21), 6.0)
    assert np.isclose(np.linalg.det(M41), 36.0)
    assert np.isclose(-2.0 * np.linalg.det(M21) - 1.0 * np.linalg.det(M41), -48.0)

    # Alternative approach: cofatores pela coluna 3
    M23 = np.array([[0.0, 2.0, 1.0], [0.0, 0.0, 6.0], [1.0, 2.0, 2.0]])
    M33 = np.array([[0.0, 2.0, 1.0], [2.0, 4.0, 0.0], [1.0, 2.0, 2.0]])
    assert np.isclose(np.linalg.det(M23), 12.0)
    assert np.isclose(np.linalg.det(M33), -8.0)
    assert np.isclose(-2.0 * np.linalg.det(M23) + 3.0 * np.linalg.det(M33), -48.0)

    # Traps: 48 (esqueceu troca), -24 (u44=2), 24 (ambos)
    assert np.isclose(2.0 * 2.0 * 3.0 * 4.0, 48.0)
    assert np.isclose(-1.0 * 2.0 * 2.0 * 3.0 * 2.0, -24.0)
    assert np.isclose(2.0 * 2.0 * 3.0 * 2.0, 24.0)
    return det_A


def verify_ex_03() -> float:
    """Valida o Exercicio 3: volume parametrico A(k) e Cramer para x_2."""
    def A_of(k: float) -> np.ndarray:
        return np.array([
            [1.0, 2.0, 0.0],
            [0.0, 1.0, k],
            [2.0, 1.0, 3.0],
        ])

    for k in [-5.0, -1.0, 0.0, 2.0, 4.5]:
        assert np.isclose(np.linalg.det(A_of(k)), 3.0 * (1.0 + k))

    # k = 2 e Cramer para x_2
    A2 = A_of(2.0)
    b = np.array([5.0, 0.0, 1.0])
    assert np.isclose(np.linalg.det(A2), 9.0)

    A2_b = A2.copy()
    A2_b[:, 1] = b
    det_A2_b = float(np.linalg.det(A2_b))
    assert np.isclose(det_A2_b, 18.0)
    x2 = det_A2_b / float(np.linalg.det(A2))
    assert np.isclose(x2, 2.0)

    # Sanity check: solucao completa x = [1, 2, -1]^T
    x_full = np.linalg.solve(A2, b)
    assert np.allclose(x_full, np.array([1.0, 2.0, -1.0]))

    # Traps: -2 (sinal cofator), 18 (nao dividiu por 9), -1 (k_0)
    assert np.isclose(-det_A2_b / float(np.linalg.det(A2)), -2.0)
    assert np.isclose(det_A2_b, 18.0)
    assert np.isclose(np.linalg.det(A_of(-1.0)), 0.0)
    return x2


def verify_ex_04() -> None:
    """Valida o Exercicio 4 (claim_eval): antissimetrica impar, semelhança, A^2=A."""
    # (i) Antissimetrica 3x3 e 5x5 -> singular; 2x2 pode ser invertivel
    rng = np.random.default_rng(804)
    for n in [3, 5]:
        R = rng.normal(size=(n, n))
        K = R - R.T
        assert np.allclose(K.T, -K)
        assert np.isclose(np.linalg.det(K), 0.0)
    J = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert np.allclose(J.T, -J) and np.isclose(np.linalg.det(J), 1.0)

    # (ii) Contraexemplo: 2I_2 vs [[2, 1], [0, 2]]
    A = 2.0 * np.eye(2)
    B = np.array([[2.0, 1.0], [0.0, 2.0]])
    assert np.isclose(np.linalg.det(A), 4.0) and np.isclose(np.linalg.det(B), 4.0)
    assert np.isclose(np.trace(A), 4.0) and np.isclose(np.trace(B), 4.0)
    P = rng.normal(size=(2, 2)) + 3.0 * np.eye(2)
    assert np.allclose(np.linalg.inv(P) @ A @ P, A)
    assert not np.allclose(A, B)

    # (iii) Projecoes A^2 = A -> det em {0, 1}
    P_proj = np.diag([1.0, 0.0])
    assert np.allclose(P_proj @ P_proj, P_proj) and np.isclose(np.linalg.det(P_proj), 0.0)
    I2 = np.eye(2)
    assert np.allclose(I2 @ I2, I2) and np.isclose(np.linalg.det(I2), 1.0)


def verify_ex_05() -> float:
    """Valida o Exercicio 5: blocos triangulares, det(N)=30 e det(B - lambda I)=0."""
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    C = np.array([[5.0, -3.0], [0.0, 4.0]])
    B = np.array([[4.0, -2.0], [1.0, 1.0]])
    N = np.block([[A, C], [np.zeros((2, 2)), B]])

    assert np.isclose(np.linalg.det(A), 5.0)
    assert np.isclose(np.linalg.det(B), 6.0)
    det_N = float(np.linalg.det(N))
    assert np.isclose(det_N, 30.0)

    # Fatoracao por blocos quando A e invertivel
    F1 = np.block([[A, np.zeros((2, 2))], [np.zeros((2, 2)), np.eye(2)]])
    F2 = np.block([[np.eye(2), np.linalg.inv(A) @ C], [np.zeros((2, 2)), B]])
    assert np.allclose(F1 @ F2, N)

    # Invariancia de det(B - lambda I) e raizes lambda = 2, 3
    P = np.array([[1.0, 2.0], [1.0, 1.0]])
    B_sim = np.linalg.inv(P) @ B @ P
    for lam in [-1.0, 0.0, 2.0, 3.0, 5.0]:
        p_B = np.linalg.det(B - lam * np.eye(2))
        p_Bsim = np.linalg.det(B_sim - lam * np.eye(2))
        assert np.isclose(p_B, p_Bsim)
        assert np.isclose(p_B, (lam - 2.0) * (lam - 3.0))

    # ker(B - 3I_2) = span{[2, 1]^T}
    v = np.array([2.0, 1.0])
    assert np.allclose((B - 3.0 * np.eye(2)) @ v, np.zeros(2))
    assert np.allclose(B @ v, 3.0 * v)
    assert np.isclose(2.0 + 3.0, np.trace(B))
    assert np.isclose(2.0 * 3.0, np.linalg.det(B))

    # Traps: 11 (5+6), 10 (5*2), 42 (7*6)
    assert np.isclose(5.0 + 6.0, 11.0)
    assert np.isclose(5.0 * 2.0, 10.0)
    assert np.isclose(7.0 * 6.0, 42.0)
    return det_N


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
    verify_section_1_axioms_and_2x2()
    chk1_val = verify_checkpoint_1()
    verify_section_2_product_transpose_similarity()
    verify_section_3_table_adjugate_and_pitfall()
    verify_worked_example()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap08-chk-escala-volume": chk1_val,
        "cap08-ex-01": ex01_val,
        "cap08-ex-02": ex02_val,
        "cap08-ex-03": ex03_val,
        "cap08-ex-05": ex05_val,
    })
    print("cap08_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
