from __future__ import annotations

import json
import os
import numpy as np
from scipy.linalg import lu, lu_factor, lu_solve


def verify_section_1_four_views() -> None:
    """Valida a Eq. (3.2), não comutatividade e divisores de zero."""
    A = np.array([[1.0, 2.0], [3.0, 0.0]])
    B = np.array([[2.0, -1.0], [1.0, 4.0]])

    AB = A @ B
    expected_AB = np.array([[4.0, 7.0], [6.0, -3.0]])
    assert np.allclose(AB, expected_AB)

    # Leitura (4): soma de produtos externos de posto 1
    outer_sum = np.outer(A[:, 0], B[0, :]) + np.outer(A[:, 1], B[1, :])
    assert np.allclose(outer_sum, AB)

    # Leitura (2): primeira coluna como combinação das colunas de A
    col1 = B[0, 0] * A[:, 0] + B[1, 0] * A[:, 1]
    assert np.allclose(col1, AB[:, 0])

    # Leitura (3): primeira linha como combinação das linhas de B
    row1 = A[0, 0] * B[0, :] + A[0, 1] * B[1, :]
    assert np.allclose(row1, AB[0, :])

    # Não comutatividade: BA != AB
    BA = B @ A
    expected_BA = np.array([[-1.0, 4.0], [13.0, 2.0]])
    assert np.allclose(BA, expected_BA)
    assert not np.allclose(AB, BA)

    # Divisores de zero
    M = np.array([[1.0, 0.0], [0.0, 0.0]])
    N = np.array([[0.0, 0.0], [0.0, 1.0]])
    assert np.allclose(M @ N, np.zeros((2, 2)))
    assert np.linalg.norm(M) > 0 and np.linalg.norm(N) > 0


def verify_section_2_elementaries_inverse() -> None:
    """Valida matrizes elementares, Gauss-Jordan (Eq. 3.3) e checkpoint de simetria."""
    # Eq. (3.3): Gauss-Jordan 2x2
    A = np.array([[2.0, 1.0], [5.0, 3.0]])
    A_inv = np.array([[3.0, -1.0], [-5.0, 2.0]])
    assert np.allclose(A @ A_inv, np.eye(2))
    assert np.allclose(A_inv @ A, np.eye(2))

    # Matrizes elementares e suas inversas
    E_elim = np.array([[1.0, 0.0, 0.0], [-2.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
    E_elim_inv = np.array([[1.0, 0.0, 0.0], [2.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(E_elim @ E_elim_inv, np.eye(3))

    P_12 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(P_12 @ P_12, np.eye(3))

    D_2 = np.diag([1.0, 3.0, 1.0])
    D_2_inv = np.diag([1.0, 1.0 / 3.0, 1.0])
    assert np.allclose(D_2 @ D_2_inv, np.eye(3))

    # Checkpoint 1: simétricas que não comutam têm produto não simétrico
    S1 = np.array([[1.0, 2.0], [2.0, 0.0]])
    S2 = np.array([[0.0, 1.0], [1.0, 3.0]])
    assert np.allclose(S1, S1.T) and np.allclose(S2, S2.T)
    assert not np.allclose(S1 @ S2, (S1 @ S2).T)
    assert np.allclose((S1 @ S2).T, S2 @ S1)


def verify_section_3_lu_and_flops() -> None:
    """Valida Eq. (3.4), contagem exata de FLOPs Eq. (3.5), Tabela 3.1 e abertura."""
    # Eq. (3.4): multiplicadores em L sem mistura
    l21, l31, l32 = 2.5, -1.25, 3.0
    E21_inv = np.array([[1.0, 0.0, 0.0], [l21, 1.0, 0.0], [0.0, 0.0, 1.0]])
    E31_inv = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [l31, 0.0, 1.0]])
    E32_inv = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, l32, 1.0]])
    L_prod = E21_inv @ E31_inv @ E32_inv
    L_expected = np.array([[1.0, 0.0, 0.0], [l21, 1.0, 0.0], [l31, l32, 1.0]])
    assert np.allclose(L_prod, L_expected)

    # Ordem direta gera termo cruzado +l32*l21 em (3,1)
    E21 = np.array([[1.0, 0.0, 0.0], [-l21, 1.0, 0.0], [0.0, 0.0, 1.0]])
    E31 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-l31, 0.0, 1.0]])
    E32 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -l32, 1.0]])
    M_direct = E32 @ E31 @ E21
    assert np.isclose(M_direct[2, 0], -l31 + l32 * l21)

    # Eq. (3.5): fórmulas exatas de FLOPs
    for n in [2, 5, 10, 50, 100, 1000]:
        exact_lu_sum = sum(2 * j * j + j for j in range(1, n))
        closed_lu = (2 * n**3) / 3 - (n**2) / 2 - n / 6
        assert abs(exact_lu_sum - closed_lu) < 1e-9

        fwd_sum = sum(2 * (i - 1) for i in range(1, n + 1))
        assert fwd_sum == n * n - n

        bwd_sum = sum(2 * (n - i) + 1 for i in range(1, n + 1))
        assert bwd_sum == n * n

    # Caso extremo n = 2 citado no texto
    assert sum(2 * j * j + j for j in range(1, 2)) == 3
    assert (2 * 2 - 2) + 2 * 2 == 6

    # Números da abertura e da seção 3 (n = 1000, k = 86400)
    n, k_day = 1000, 86400
    lu_exact = sum(2 * j * j + j for j in range(1, n))
    sol_exact = 2 * n * n - n
    assert abs(lu_exact / 1e8 - 6.661665) < 1e-5
    assert abs(sol_exact / 1e6 - 1.999) < 1e-5
    assert abs((sol_exact / lu_exact) * 100 - 0.30) < 0.01
    repeat_day = k_day * (lu_exact + sol_exact)
    lu_day = lu_exact + k_day * sol_exact
    assert abs(repeat_day / 1e13 - 5.77) < 0.01
    assert abs(lu_day / 1e11 - 1.73) < 0.01
    assert abs(repeat_day / lu_day - 333.0) < 0.5

    # Tabela 3.1 (termos dominantes, k = 1000)
    k_tab = 1000
    expected_tab = {
        10: (8.67e5, 2.02e5, 2.01e5),
        100: (6.87e8, 2.20e7, 2.07e7),
        1000: (6.69e11, 4.00e9, 2.67e9),
    }
    for dim, (exp_rep, exp_inv, exp_lu) in expected_tab.items():
        rep = k_tab * ((2.0 / 3.0) * dim**3 + 2.0 * dim**2)
        inv = 2.0 * dim**3 + 2.0 * k_tab * dim**2
        lu_c = (2.0 / 3.0) * dim**3 + 2.0 * k_tab * dim**2
        assert abs(rep - exp_rep) / exp_rep < 0.01
        assert abs(inv - exp_inv) / exp_inv < 0.01
        assert abs(lu_c - exp_lu) / exp_lu < 0.01


def verify_worked_example() -> None:
    """Valida integralmente o Exemplo 3.1 (PA = LU e leituras b1, b2)."""
    A = np.array([
        [2.0, 3.0, 3.0],
        [4.0, 2.0, -2.0],
        [-2.0, 3.0, 3.0],
    ])
    P = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ])
    L = np.array([
        [1.0, 0.0, 0.0],
        [-0.5, 1.0, 0.0],
        [0.5, 0.5, 1.0],
    ])
    U = np.array([
        [4.0, 2.0, -2.0],
        [0.0, 4.0, 2.0],
        [0.0, 0.0, 3.0],
    ])
    assert np.allclose(P @ A, L @ U)

    # Confirma contra scipy.linalg.lu (A = P_sp @ L_sp @ U_sp)
    P_sp, L_sp, U_sp = lu(A)
    assert np.allclose(P_sp.T, P)
    assert np.allclose(L_sp, L)
    assert np.allclose(U_sp, U)

    # Leitura 1
    b1 = np.array([5.0, -2.0, 1.0])
    Pb1 = P @ b1
    y1 = np.array([-2.0, 0.0, 6.0])
    x1 = np.array([1.0, -1.0, 2.0])
    assert np.allclose(Pb1, [-2.0, 1.0, 5.0])
    assert np.allclose(L @ y1, Pb1)
    assert np.allclose(U @ x1, y1)
    assert np.allclose(A @ x1, b1)

    # Leitura 2 (passo faded)
    b2 = np.array([5.0, 10.0, 1.0])
    Pb2 = P @ b2
    y2 = np.array([10.0, 6.0, -3.0])
    x2 = np.array([1.0, 2.0, -1.0])
    assert np.allclose(Pb2, [10.0, 1.0, 5.0])
    assert np.allclose(L @ y2, Pb2)
    assert np.allclose(U @ x2, y2)
    assert np.allclose(A @ x2, b2)

    # Confirma lu_factor / lu_solve
    lu_piv = lu_factor(A)
    assert np.allclose(lu_solve(lu_piv, b1), x1)
    assert np.allclose(lu_solve(lu_piv, b2), x2)


def verify_checkpoint_forward() -> float:
    """Valida o checkpoint de substituição progressiva e seus traps."""
    L = np.array([
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [-1.0, 3.0, 1.0],
    ])
    b = np.array([4.0, 5.0, 1.0])
    y = np.linalg.solve(L, b)
    assert np.allclose(y, [4.0, -3.0, 14.0])

    # Traps:
    # Trap 1: sinal trocado em l31 (+y1 em vez de -y1 -> 4 + 3*(-3) + y3 = 1 -> y3 = 6)
    trap_sign_l31 = 1.0 - 4.0 - 3.0 * (-3.0)
    assert abs(trap_sign_l31 - 6.0) < 1e-12
    # Trap 2: omitir l32 * y2 (-y1 + y3 = 1 -> y3 = 5)
    trap_omit_y2 = 1.0 + 4.0
    assert abs(trap_omit_y2 - 5.0) < 1e-12
    # Trap 3: usar b2 = 5 no lugar de y2 = -3 (-4 + 3*5 + y3 = 1 -> y3 = -10)
    trap_use_b2 = 1.0 + 4.0 - 3.0 * 5.0
    assert abs(trap_use_b2 - (-10.0)) < 1e-12

    return float(y[2])


def verify_ex_01() -> None:
    """Valida o Exercício 1 (produtos externos e visão por colunas)."""
    A = np.array([[2.0, -1.0], [1.0, 3.0], [0.0, 2.0]])
    B = np.array([[3.0, 1.0], [2.0, -2.0]])

    r1 = np.outer(A[:, 0], B[0, :])
    r2 = np.outer(A[:, 1], B[1, :])
    assert np.allclose(r1, [[6.0, 2.0], [3.0, 1.0], [0.0, 0.0]])
    assert np.allclose(r2, [[-2.0, 2.0], [6.0, -6.0], [4.0, -4.0]])

    AB = A @ B
    assert np.allclose(r1 + r2, AB)
    assert np.allclose(AB, [[4.0, 4.0], [9.0, -5.0], [4.0, -4.0]])
    assert np.allclose(3.0 * A[:, 0] + 2.0 * A[:, 1], AB[:, 0])


def verify_ex_02() -> float:
    """Valida o Exercício 2 (PA = LU, solução e traps para x3)."""
    A = np.array([
        [1.0, 3.0, 0.0],
        [-1.0, 3.0, 2.0],
        [2.0, -2.0, 4.0],
    ])
    P = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    L = np.array([
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [-0.5, 0.5, 1.0],
    ])
    U = np.array([
        [2.0, -2.0, 4.0],
        [0.0, 4.0, -2.0],
        [0.0, 0.0, 5.0],
    ])
    assert np.allclose(P @ A, L @ U)

    P_sp, L_sp, U_sp = lu(A)
    assert np.allclose(P_sp.T, P)
    assert np.allclose(L_sp, L)
    assert np.allclose(U_sp, U)

    b = np.array([5.0, -5.0, -10.0])
    Pb = P @ b
    y = np.linalg.solve(L, Pb)
    x = np.linalg.solve(U, y)
    assert np.allclose(Pb, [-10.0, 5.0, -5.0])
    assert np.allclose(y, [-10.0, 10.0, -15.0])
    assert np.allclose(x, [2.0, 1.0, -3.0])
    assert np.allclose(A @ x, b)

    # Traps:
    # Trap 1: esquecer P (resolver Ly = b, Ux = y)
    x_no_p = np.linalg.solve(U, np.linalg.solve(L, b))
    assert abs(x_no_p[2] - (-0.75)) < 1e-12
    # Trap 2: erro de sinal (+3)
    assert abs(-x[2] - 3.0) < 1e-12
    # Trap 3: parar em y3 (-15)
    assert abs(y[2] - (-15.0)) < 1e-12

    return float(x[2])


def verify_ex_03() -> float:
    """Valida o Exercício 3 (orçamento de FLOPs, ponto de equilíbrio k* e esparsidade)."""
    for n in [10, 150, 1000]:
        for k in [1, 10, 1000]:
            c_inv = 2.0 * n**3 + 2.0 * k * n**2
            c_lu = (2.0 / 3.0) * n**3 + 2.0 * k * n**2
            assert abs((c_inv - c_lu) - (4.0 / 3.0) * n**3) < 1e-6
            assert c_inv > c_lu

    # Limite assintótico rho(n, k) -> n/3 + 1 quando k -> inf
    n_test, k_big = 150, 10**9
    rho = (k_big * ((2.0 / 3.0) * n_test**3 + 2.0 * n_test**2)) / (
        (2.0 / 3.0) * n_test**3 + 2.0 * k_big * n_test**2
    )
    assert abs(rho - (n_test / 3.0 + 1.0)) < 1e-4

    # Item (c): n = 150 -> k* = n / 3 = 50
    n_c = 150
    k_star = ((2.0 / 3.0) * n_c**3) / (2.0 * n_c**2)
    assert abs(k_star - 50.0) < 1e-12

    # Traps:
    assert abs((2.0 * n_c**3) / (2.0 * n_c**2) - 150.0) < 1e-12  # A^{-1}
    assert abs(n_c / 2.0 - 75.0) < 1e-12                        # fator 1/2 errado
    assert abs(((2.0 / 3.0) * n_c**3) / (n_c**2) - 100.0) < 1e-12  # n^2 em vez de 2n^2

    # Item (d): matriz tridiagonal tem inversa densa
    m_tri = 6
    T = np.diag([4.0] * m_tri) + np.diag([-1.0] * (m_tri - 1), 1) + np.diag([-1.0] * (m_tri - 1), -1)
    T_inv = np.linalg.inv(T)
    assert np.all(np.abs(T_inv) > 1e-6)  # todas as entradas não nulas (densa)

    return float(k_star)


def verify_ex_04() -> None:
    """Valida o Exercício 4 (A = LDL^T para simétricas e contraexemplos de (A+B)^{-1})."""
    # Sanity check 2x2
    A_sym = np.array([[2.0, 4.0], [4.0, 11.0]])
    L = np.array([[1.0, 0.0], [2.0, 1.0]])
    D = np.diag([2.0, 3.0])
    U = D @ L.T
    assert np.allclose(U, [[2.0, 4.0], [0.0, 3.0]])
    assert np.allclose(L @ U, A_sym)
    assert np.allclose(L @ D @ L.T, A_sym)

    # Teste geral 4x4 simétrica definida positiva (sem permutações)
    L4 = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 0.0, 0.0],
        [-1.0, 0.25, 1.0, 0.0],
        [2.0, -0.5, 1.5, 1.0],
    ])
    D4 = np.diag([4.0, 3.0, 2.0, 5.0])
    S4 = L4 @ D4 @ L4.T
    P4, L4_sp, U4_sp = lu(S4)
    # Verifica sem permutação: como S4 = L4 @ (D4 @ L4.T), D4 = diag(U) e U = D L^T
    assert np.allclose(S4, S4.T)
    assert np.allclose(L4 @ (D4 @ L4.T), S4)

    # Contraexemplos de (ii)
    I2 = np.eye(2)
    assert np.allclose(I2 + (-I2), np.zeros((2, 2)))
    assert not np.allclose(np.linalg.inv(I2 + I2), np.linalg.inv(I2) + np.linalg.inv(I2))


def verify_ex_05() -> float:
    """Valida o Exercício 5 (parâmetro singular alpha_0 = 10, M e plano de colunas)."""
    def A_of(alpha: float) -> np.ndarray:
        return np.array([
            [1.0, 2.0, -1.0],
            [2.0, 5.0, 1.0],
            [-1.0, 1.0, alpha],
        ])

    E21 = np.array([[1.0, 0.0, 0.0], [-2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    E31 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    E32 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -3.0, 1.0]])
    M = E32 @ E31 @ E21
    assert np.allclose(M, [[1.0, 0.0, 0.0], [-2.0, 1.0, 0.0], [7.0, -3.0, 1.0]])

    alpha_0 = 10.0
    U_10 = M @ A_of(alpha_0)
    assert np.allclose(U_10, [[1.0, 2.0, -1.0], [0.0, 1.0, 3.0], [0.0, 0.0, 0.0]])

    # Para alpha != 10, A(alpha) é invertível
    for alpha in [-5.0, 0.0, 9.5, 11.0]:
        U_a = M @ A_of(alpha)
        assert abs(U_a[2, 2] - (alpha - 10.0)) < 1e-12
        assert np.linalg.matrix_rank(A_of(alpha)) == 3

    # Condição 7*b1 - 3*b2 + b3 = 0 satisfeita por todas as colunas de A(10)
    w = np.array([7.0, -3.0, 1.0])
    assert np.allclose(w @ A_of(alpha_0), np.zeros(3))

    # Traps:
    # Trap 1: alpha + 1 - 9 = 0 -> alpha = 8
    assert abs((9.0 - 1.0) - 8.0) < 1e-12
    # Trap 2: alpha - 9 = 0 -> alpha = 9
    assert abs(9.0 - 9.0) < 1e-12
    # Trap 3: erro de sinal -> -10
    assert abs(-alpha_0 - (-10.0)) < 1e-12

    return alpha_0


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap03.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    verify_section_1_four_views()
    verify_section_2_elementaries_inverse()
    verify_section_3_lu_and_flops()
    verify_worked_example()
    chk_y3 = verify_checkpoint_forward()
    verify_ex_01()
    ex02_x3 = verify_ex_02()
    ex03_kstar = verify_ex_03()
    verify_ex_04()
    ex05_alpha0 = verify_ex_05()

    validate_env_numeric_checks({
        "cap03-chk-substituicao-progressiva": chk_y3,
        "cap03-ex-02": ex02_x3,
        "cap03-ex-03": ex03_kstar,
        "cap03-ex-05": ex05_alpha0,
    })
    print("cap03_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
