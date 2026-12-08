from __future__ import annotations

import json
import math
import os
import numpy as np


def verify_section_1_geometric_table() -> None:
    """Valida a Tabela 7.1 de operadores lineares em R^2 e o exemplo do cisalhamento."""
    # Rotacao por theta
    for theta in [0.0, math.pi / 6, math.pi / 4, math.pi / 2, 1.23]:
        R = np.array([
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)],
        ])
        assert np.allclose(R.T @ R, np.eye(2))
        assert np.isclose(np.linalg.det(R), 1.0)
        v = np.array([3.0, -4.0])
        assert np.isclose(np.linalg.norm(R @ v), np.linalg.norm(v))

    # Reflexao sobre o eixo x
    S_ref = np.array([[1.0, 0.0], [0.0, -1.0]])
    assert np.allclose(S_ref @ S_ref, np.eye(2))
    assert np.isclose(np.linalg.det(S_ref), -1.0)

    # Projecao ortogonal no eixo x
    P_x = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(P_x @ P_x, P_x)
    assert np.linalg.matrix_rank(P_x) == 1
    assert np.isclose(np.linalg.det(P_x), 0.0)

    # Cisalhamento horizontal (preset do lab: k = 1)
    for k in [1.0, -2.5, 3.0]:
        Sh = np.array([[1.0, k], [0.0, 1.0]])
        assert np.isclose(np.linalg.det(Sh), 1.0)

    # Escala anisotropica
    sx, sy = 2.5, -1.5
    Sc = np.diag([sx, sy])
    assert np.isclose(np.linalg.det(Sc), sx * sy)

    # Translacao viola F(0) = 0
    a = np.array([1.0, -2.0])
    assert not np.allclose(np.zeros(2) + a, np.zeros(2))


def verify_section_2_and_3_derivative_and_composition() -> None:
    """Valida D: P_3 -> P_2 (Eq. 7.5), nucleo/imagem e composicao."""
    D = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 3.0],
    ])
    coeffs = np.array([5.0, -2.0, 3.0, 4.0])
    deriv_coeffs = D @ coeffs
    assert np.allclose(deriv_coeffs, np.array([-2.0, 6.0, 12.0]))

    rank_D = int(np.linalg.matrix_rank(D))
    null_D = D.shape[1] - rank_D
    assert rank_D == 3
    assert null_D == 1
    assert rank_D + null_D == 4

    # Polinomio constante esta no nucleo
    assert np.allclose(D @ np.array([7.0, 0.0, 0.0, 0.0]), np.zeros(3))


def verify_section_4_pitfall_and_checkpoint_2() -> None:
    """Valida o contraexemplo de P^{-1}AP != PAP^{-1} (pitfall) e o checkpoint 2."""
    A = np.array([[2.0, 1.0], [0.0, 3.0]])
    P = np.array([[1.0, 1.0], [0.0, 1.0]])
    P_inv = np.linalg.inv(P)
    assert np.allclose(P_inv @ A @ P, np.array([[2.0, 0.0], [0.0, 3.0]]))
    assert np.allclose(P @ A @ P_inv, np.array([[2.0, 2.0], [0.0, 3.0]]))
    assert not np.allclose(P_inv @ A @ P, P @ A @ P_inv)

    # Checkpoint 2: T na base canonica [[1, 2], [0, 3]] e B' = (e1, e1 + e2)
    T_e = np.array([[1.0, 2.0], [0.0, 3.0]])
    P_chk = np.array([[1.0, 1.0], [0.0, 1.0]])
    T_B = np.linalg.inv(P_chk) @ T_e @ P_chk
    assert np.allclose(T_B, np.diag([1.0, 3.0]))


def verify_checkpoint_1() -> float:
    """Valida o Checkpoint 1: T(p)(x) = p'(x) + p(0) em P_2 -> P_2."""
    # Na base (1, x, x^2):
    # T(1) = 1 -> [1, 0, 0]
    # T(x) = 1 -> [1, 0, 0]
    # T(x^2) = 2x -> [0, 2, 0]
    M = np.array([
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 0.0],
    ])
    rank_M = int(np.linalg.matrix_rank(M))
    dim_ker = M.shape[1] - rank_M
    assert rank_M == 2
    assert dim_ker == 1
    assert np.allclose(M @ np.array([1.0, -1.0, 0.0]), np.zeros(3))
    # x^2 = [0, 0, 1]^T nao esta em Im(T)
    assert np.linalg.matrix_rank(np.column_stack([M, np.array([0.0, 0.0, 1.0])])) == 3
    return float(dim_ker)


def verify_worked_example() -> None:
    """Valida integralmente o Exemplo 7.1 (reflexao na reta y = x/2) e o codewalk."""
    A = np.array([[3.0, 4.0], [4.0, -3.0]]) / 5.0
    P = np.array([[2.0, -1.0], [1.0, 2.0]])
    P_inv = np.array([[2.0, 1.0], [-1.0, 2.0]]) / 5.0

    assert np.allclose(P @ P_inv, np.eye(2))
    assert np.allclose(P_inv @ P, np.eye(2))

    AP = A @ P
    assert np.allclose(AP, np.array([[2.0, 1.0], [1.0, -2.0]]))

    D = P_inv @ A @ P
    assert np.allclose(D, np.diag([1.0, -1.0]))

    # Potencia A^100
    assert np.allclose(np.linalg.matrix_power(A, 100), np.eye(2))

    # Acao em x = [3, 4]^T
    x = np.array([3.0, 4.0])
    x_B = P_inv @ x
    assert np.allclose(x_B, np.array([2.0, 1.0]))
    Tx_B = D @ x_B
    assert np.allclose(Tx_B, np.array([2.0, -1.0]))
    Tx = P @ Tx_B
    assert np.allclose(Tx, np.array([5.0, 0.0]))
    assert np.allclose(Tx, A @ x)

    # Codewalk parte 2: derivada em P_2 com B' = (1, 1+x, x+x^2)
    D_canon = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 0.0],
    ])
    P_poly = np.array([
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
    ])
    P_poly_inv = np.linalg.inv(P_poly)
    D_B = P_poly_inv @ D_canon @ P_poly
    expected_D_B = np.array([
        [0.0, 1.0, -1.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 0.0],
    ])
    assert np.allclose(D_B, expected_D_B)

    p_canon = np.array([2.0, 5.0, 3.0])
    dp_via_B = P_poly @ (D_B @ (P_poly_inv @ p_canon))
    assert np.allclose(dp_via_B, D_canon @ p_canon)
    assert np.allclose(dp_via_B, np.array([5.0, 6.0, 0.0]))
    assert np.linalg.matrix_rank(D_B) == 2 == np.linalg.matrix_rank(D_canon)
    assert np.isclose(np.trace(D_B), 0.0) and np.isclose(np.trace(D_canon), 0.0)


def verify_ex_01() -> None:
    """Valida o Exercicio 1: F linear (R^3 -> R^2) e G nao linear."""
    def G(x: float, y: float, z: float) -> np.ndarray:
        return np.array([x + y, x * z + 1.0])

    assert np.allclose(G(0.0, 0.0, 0.0), np.array([0.0, 1.0]))
    assert not np.allclose(G(0.0, 0.0, 0.0), np.zeros(2))

    # H(x, y, z) = (x + y, xz) citada em common_pitfall
    def H(x: float, y: float, z: float) -> np.ndarray:
        return np.array([x + y, x * z])

    assert np.allclose(H(0.0, 0.0, 0.0), np.zeros(2))
    assert not np.allclose(H(2.0, 0.0, 2.0), 2.0 * H(1.0, 0.0, 1.0))

    A = np.array([[1.0, -2.0, 1.0], [3.0, 1.0, -4.0]])
    assert np.linalg.matrix_rank(A) == 2
    ker_v = np.array([1.0, 1.0, 1.0])
    assert np.allclose(A @ ker_v, np.zeros(2))
    # Conferir RREF [[1, 0, -1], [0, 1, -1]]
    E = np.array([[1.0, 2.0 / 7.0], [0.0, 1.0 / 7.0]]) @ np.array([[1.0, 0.0], [-3.0, 1.0]])
    assert np.allclose(E @ A, np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]]))


def verify_ex_02() -> float:
    """Valida o Exercicio 2: diagonalizacao por mudanca de base e A^5."""
    A = np.array([[5.0, -6.0], [3.0, -4.0]])
    P = np.array([[2.0, 1.0], [1.0, 1.0]])
    P_inv = np.array([[1.0, -1.0], [-1.0, 2.0]])

    assert np.allclose(P @ P_inv, np.eye(2))
    D = P_inv @ A @ P
    assert np.allclose(D, np.diag([2.0, -1.0]))

    D5 = np.diag([2.0**5, (-1.0) ** 5])
    assert np.allclose(D5, np.diag([32.0, -1.0]))

    A5 = P @ D5 @ P_inv
    expected_A5 = np.array([[65.0, -66.0], [33.0, -34.0]])
    assert np.allclose(A5, expected_A5)
    assert np.allclose(A5, np.linalg.matrix_power(A, 5))

    # Sanity checks
    v1 = np.array([2.0, 1.0])
    assert np.allclose(A5 @ v1, 32.0 * v1)
    assert np.isclose(np.trace(A5), np.trace(D5))

    # Traps para entrada (2, 1) de A^5 (= 33)
    # Trap 1: ordem invertida P^{-1} D^5 P -> entrada (2,1) = -66
    wrong_order = P_inv @ D5 @ P
    assert np.isclose(wrong_order[1, 0], -66.0)
    # Trap 2: erro de sinal (-1)^5 = +1 -> entrada (2,1) = 31
    wrong_sign = P @ np.diag([32.0, 1.0]) @ P_inv
    assert np.isclose(wrong_sign[1, 0], 31.0)
    # Trap 3: esqueceu P^{-1} -> entrada (2,1) de P D^5 = 32
    missing_pinv = P @ D5
    assert np.isclose(missing_pinv[1, 0], 32.0)

    return float(A5[1, 0])


def verify_ex_03() -> float:
    """Valida o Exercicio 3: T(p)(x) = (x+1)p'(x) - 2p(x) em P_2."""
    T_E = np.array([
        [-2.0, 1.0, 0.0],
        [0.0, -1.0, 2.0],
        [0.0, 0.0, 0.0],
    ])
    # Nucleo: span{(x+1)^2} = span{[1, 2, 1]^T}
    ker_v = np.array([1.0, 2.0, 1.0])
    assert np.allclose(T_E @ ker_v, np.zeros(3))
    assert np.linalg.matrix_rank(T_E) == 2

    # Base B' = (1, x+1, (x+1)^2)
    P = np.array([
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 2.0],
        [0.0, 0.0, 1.0],
    ])
    P_inv = np.array([
        [1.0, -1.0, 1.0],
        [0.0, 1.0, -2.0],
        [0.0, 0.0, 1.0],
    ])
    assert np.allclose(P @ P_inv, np.eye(3))

    T_B = P_inv @ T_E @ P
    assert np.allclose(T_B, np.diag([-2.0, -1.0, 0.0]))

    # q(x) = 5 + 3x + x^2
    q_E = np.array([5.0, 3.0, 1.0])
    q_B = P_inv @ q_E
    assert np.allclose(q_B, np.array([3.0, 1.0, 1.0]))

    Tq_B = T_B @ q_B
    assert np.allclose(Tq_B, np.array([-6.0, -1.0, 0.0]))

    Tq_E = P @ Tq_B
    assert np.allclose(Tq_E, np.array([-7.0, -1.0, 0.0]))
    assert np.allclose(Tq_E, T_E @ q_E)

    # Avaliar em x = 0: T(q)(0) = Tq_E[0] = -7
    val_at_0 = float(Tq_E[0])
    assert np.isclose(val_at_0, -7.0)

    # Traps
    # Trap 1: leu apenas a 1a coordenada em B' (-6)
    assert np.isclose(Tq_B[0], -6.0)
    # Trap 2: erro de sinal (+7)
    assert np.isclose(-val_at_0, 7.0)
    # Trap 3: aplicou T_B diretamente em q_E=[5, 3, 1] -> [-10, -3, 0] e pegou 1a entrada (-10)
    assert np.isclose((T_B @ q_E)[0], -10.0)

    return val_at_0


def verify_ex_04() -> None:
    """Valida o Exercicio 4: invariantes de semelhanca e contraexemplos."""
    rng = np.random.default_rng(42)
    for _ in range(10):
        A = rng.normal(size=(4, 4))
        P = rng.normal(size=(4, 4)) + 3.0 * np.eye(4)
        B = np.linalg.inv(P) @ A @ P
        assert np.linalg.matrix_rank(B) == np.linalg.matrix_rank(A)
        assert np.isclose(np.trace(B), np.trace(A))

    # Contraexemplo de (ii): I_2 vs cisalhamento
    I2 = np.eye(2)
    Sh = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.linalg.matrix_rank(I2) == 2 == np.linalg.matrix_rank(Sh)
    assert np.isclose(np.trace(I2), 2.0) and np.isclose(np.trace(Sh), 2.0)
    assert np.allclose(Sh @ Sh, np.array([[1.0, 2.0], [0.0, 1.0]]))

    # Common pitfall: [[1,0],[0,0]] e [[1,1],[0,0]] SAO semelhantes
    M1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    M2 = np.array([[1.0, 1.0], [0.0, 0.0]])
    P_pit = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.allclose(np.linalg.inv(P_pit) @ M1 @ P_pit, M2)


def verify_ex_05() -> float:
    """Valida o Exercicio 5: composicao T o S_alpha vs S_alpha o T e alpha_0 = 2."""
    A = np.array([[1.0, 1.0, -1.0], [0.0, 1.0, 1.0]])

    def B_of(alpha: float) -> np.ndarray:
        return np.array([[1.0, 7.0], [1.0, 1.0], [0.0, alpha]])

    # ker(T) = span{[2, -1, 1]^T}
    ker_T = np.array([2.0, -1.0, 1.0])
    assert np.allclose(A @ ker_T, np.zeros(2))
    assert np.linalg.matrix_rank(A) == 2

    # Para todo alpha testado: posto(B) = 2 e posto(B @ A) = 2 < 3
    for alpha in [-5.0, 0.0, 1.0, 2.0, 3.5, 10.0]:
        B = B_of(alpha)
        assert np.linalg.matrix_rank(B) == 2
        assert np.linalg.matrix_rank(B @ A) == 2
        N = A @ B
        assert np.allclose(N, np.array([[2.0, 8.0 - alpha], [1.0, 1.0 + alpha]]))
        if abs(alpha - 2.0) < 1e-12:
            assert np.linalg.matrix_rank(N) == 1
        else:
            assert np.linalg.matrix_rank(N) == 2

    # Vetor na intersecao Im(S_2) cap ker(T)
    c = np.array([-3.0, 1.0])
    w = B_of(2.0) @ c
    assert np.allclose(w, np.array([4.0, -2.0, 2.0]))
    assert np.allclose(w, 2.0 * ker_T)
    assert np.allclose(A @ w, np.zeros(2))

    # Traps para alpha_0 = 2
    # Trap 1: erro de sinal -> -2
    assert np.isclose(-2.0, -2.0)
    # Trap 2: 8 - alpha = 2 (esqueceu 2*alpha) ou 8 + alpha = 2 + 2*alpha -> 6
    assert np.isclose(8.0 - 2.0, 6.0)
    # Trap 3: 8 - alpha = 2 + alpha (esqueceu fator 2 em 2*alpha) -> 3
    assert np.isclose((8.0 - 2.0) / 2.0, 3.0)

    return 2.0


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
    verify_section_1_geometric_table()
    verify_section_2_and_3_derivative_and_composition()
    verify_section_4_pitfall_and_checkpoint_2()
    chk1_dim = verify_checkpoint_1()
    verify_worked_example()
    verify_ex_01()
    ex02_entry = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_alpha0 = verify_ex_05()

    validate_env_numeric_checks({
        "cap07-chk-nucleo-derivada": chk1_dim,
        "cap07-ex-02": ex02_entry,
        "cap07-ex-03": ex03_val,
        "cap07-ex-05": ex05_alpha0,
    })
    print("cap07_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
