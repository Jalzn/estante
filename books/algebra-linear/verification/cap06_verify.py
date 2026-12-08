from __future__ import annotations

import json
import os
import numpy as np
from scipy.linalg import null_space


def rref_with_transform(A: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Calcula R = RREF(A), a matriz invertivel E tal que E @ A = R e os indices das colunas pivo."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    aug = np.hstack([A.copy(), np.eye(m, dtype=float)])
    pivots: list[int] = []
    row = 0

    for col in range(n):
        if row >= m:
            break
        pivot_rel = int(np.argmax(np.abs(aug[row:, col])))
        pivot_row = row + pivot_rel
        if abs(aug[pivot_row, col]) <= tol:
            continue
        if pivot_row != row:
            aug[[row, pivot_row]] = aug[[pivot_row, row]]
        aug[row] = aug[row] / aug[row, col]
        for i in range(m):
            if i != row and abs(aug[i, col]) > tol:
                aug[i] = aug[i] - aug[i, col] * aug[row]
        pivots.append(col)
        row += 1

    R = aug[:, :n]
    E = aug[:, n:]
    R[np.abs(R) <= tol] = 0.0
    E[np.abs(E) <= tol] = 0.0
    return R, E, pivots


def verify_section_1_pitfall_and_checkpoint() -> None:
    """Valida o contraexemplo de C(R) != C(A) e o Checkpoint 1 (troca de linhas)."""
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    R, E, pivots = rref_with_transform(A)
    assert pivots == [0]
    assert np.allclose(E @ A, R)
    assert np.allclose(R, [[1.0, 2.0], [0.0, 0.0]])

    # C(A) = span{[1, 2]^T}, C(R) = span{[1, 0]^T}
    a1 = A[:, 0]
    r1 = R[:, 0]
    assert np.linalg.matrix_rank(np.column_stack([a1, r1])) == 2  # subespacos distintos

    # N(A^T) = span{[-2, 1]^T}, N(R^T) = span{[0, 1]^T}
    y_A = np.array([-2.0, 1.0])
    y_R = np.array([0.0, 1.0])
    assert np.allclose(A.T @ y_A, np.zeros(2))
    assert np.allclose(R.T @ y_R, np.zeros(2))
    assert not np.allclose(A.T @ y_R, np.zeros(2))

    # C(A^T) = C(R^T) e N(A) = N(R)
    s = np.array([-2.0, 1.0])
    assert np.allclose(A @ s, np.zeros(2))
    assert np.allclose(R @ s, np.zeros(2))

    # Checkpoint 1: permutar linhas muda C(A) e N(A^T), preserva C(A^T) e N(A)
    P12 = np.array([[0.0, 1.0], [1.0, 0.0]])
    PA = P12 @ A
    assert np.allclose(PA @ s, np.zeros(2))
    assert np.linalg.matrix_rank(np.column_stack([A[:, 0], PA[:, 0]])) == 2
    assert np.allclose(PA.T @ (P12 @ y_A), np.zeros(2))
    assert not np.allclose(PA.T @ y_A, np.zeros(2))


def verify_section_2_and_3_cr_and_checkpoint() -> float:
    """Valida extremos do Teorema Nucleo-Imagem, fatoracao A = C R0 e Checkpoint 2."""
    # Casos extremos: matriz nula e identidade
    Z = np.zeros((3, 4))
    assert np.linalg.matrix_rank(Z) == 0
    assert null_space(Z).shape[1] == 4
    assert null_space(Z.T).shape[1] == 3

    I4 = np.eye(4)
    assert np.linalg.matrix_rank(I4) == 4
    assert null_space(I4).shape[1] == 0

    # Fatoracao A = C R0 e soma de r=2 produtos externos de posto 1
    A = np.array([
        [1.0, 2.0, 1.0, 2.0],
        [2.0, 4.0, 1.0, 1.0],
        [3.0, 6.0, 2.0, 3.0],
    ])
    C = np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 2.0]])
    R0 = np.array([[1.0, 2.0, 0.0, -1.0], [0.0, 0.0, 1.0, 3.0]])
    assert np.allclose(C @ R0, A)
    rank1_sum = np.outer(C[:, 0], R0[0, :]) + np.outer(C[:, 1], R0[1, :])
    assert np.allclose(rank1_sum, A)
    assert np.linalg.matrix_rank(np.outer(C[:, 0], R0[0, :])) == 1
    assert np.linalg.matrix_rank(np.outer(C[:, 1], R0[1, :])) == 1

    # Checkpoint 2: A 5x3 com nul(A) = 1 -> r = 2 -> dim N(A^T) = 5 - 2 = 3
    m, n, nul_A = 5, 3, 1
    r = n - nul_A
    dim_N_AT = m - r
    assert r == 2
    assert dim_N_AT == 3
    # Verifica com matriz concreta 5x3 de posto 2
    B = np.array([
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 2.0],
        [2.0, -1.0, 1.0],
        [0.0, 0.0, 0.0],
    ])
    assert np.linalg.matrix_rank(B) == 2
    assert null_space(B).shape[1] == 1
    assert null_space(B.T).shape[1] == 3

    # Traps de cap06-chk-casos-posto: 1 (nul_A), 2 (r ou m-n), 4 (m - nul_A)
    assert nul_A == 1
    assert r == 2 and (m - n) == 2
    assert (m - nul_A) == 4

    return float(dim_N_AT)


def verify_worked_example() -> None:
    """Valida integralmente o Exemplo 6.1 (matriz 3x4 da malha de sensores)."""
    A = np.array([
        [1.0, 2.0, 1.0, 2.0],
        [2.0, 4.0, 1.0, 1.0],
        [3.0, 6.0, 2.0, 3.0],
    ])
    R_exp = np.array([
        [1.0, 2.0, 0.0, -1.0],
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    E_exp = np.array([
        [-1.0, 1.0, 0.0],
        [2.0, -1.0, 0.0],
        [-1.0, -1.0, 1.0],
    ])
    assert np.allclose(E_exp @ A, R_exp)
    assert np.linalg.matrix_rank(E_exp) == 3

    R_calc, E_calc, pivots = rref_with_transform(A)
    assert pivots == [0, 2]
    assert np.allclose(R_calc, R_exp)
    assert np.allclose(E_calc @ A, R_calc)

    # Bases dos 4 subespacos
    r1 = np.array([1.0, 2.0, 0.0, -1.0])
    r2 = np.array([0.0, 0.0, 1.0, 3.0])
    s1 = np.array([-2.0, 1.0, 0.0, 0.0])
    s2 = np.array([1.0, 0.0, -3.0, 1.0])
    a1 = A[:, 0]
    a3 = A[:, 2]
    y1 = np.array([-1.0, -1.0, 1.0])

    # Verifica anulamento e produtos escalares nulos
    for s in (s1, s2):
        assert np.allclose(A @ s, np.zeros(3))
        for rv in (r1, r2):
            assert abs(float(rv @ s)) < 1e-12
    for a_col in (a1, a3):
        assert abs(float(a_col @ y1)) < 1e-12
    assert np.allclose(A.T @ y1, np.zeros(4))

    # Dimensoes
    r = 2
    assert r + 2 == 4  # posto + nul = n
    assert r + 1 == 3  # posto + nul(A^T) = m

    # Decomposicao x = x_r + x_n e b = A x = A x_r
    x_r = r1 + r2
    x_n = s1
    x = x_r + x_n
    assert np.allclose(x_r, [1.0, 2.0, 1.0, 2.0])
    assert np.allclose(x, [-1.0, 3.0, 1.0, 2.0])
    b = A @ x
    assert np.allclose(b, [10.0, 13.0, 23.0])
    assert np.allclose(A @ x_r, b)
    assert abs(float(y1 @ b)) < 1e-12

    # Passo 4 (faded): b1 = [3, 9, 12]^T e b2 = [3, 9, 13]^T
    b1 = np.array([3.0, 9.0, 12.0])
    b2 = np.array([3.0, 9.0, 13.0])
    assert abs(float(y1 @ b2) - 1.0) < 1e-12  # falha detectada
    assert abs(float(y1 @ b1)) < 1e-12        # compativel
    assert np.allclose(6.0 * a1 - 3.0 * a3, b1)

    R0 = R_exp[:2, :]
    G = R0 @ R0.T
    assert np.allclose(G, [[6.0, -3.0], [-3.0, 10.0]])
    c = np.linalg.solve(G, np.array([6.0, -3.0]))
    assert np.allclose(c, [1.0, 0.0])
    x_r1 = R0.T @ c
    assert np.allclose(x_r1, r1)
    assert np.allclose(A @ x_r1, b1)


def verify_ex_01() -> None:
    """Valida o Exercicio 1 (matriz 2x3 de posto 1 e fatoracao CR)."""
    A = np.array([[2.0, -4.0, 6.0], [-1.0, 2.0, -3.0]])
    R, E, pivots = rref_with_transform(A)
    assert pivots == [0]
    assert np.allclose(R, [[1.0, -2.0, 3.0], [0.0, 0.0, 0.0]])

    C = np.array([[2.0], [-1.0]])
    R0 = np.array([[1.0, -2.0, 3.0]])
    assert np.allclose(C @ R0, A)

    r1 = np.array([1.0, -2.0, 3.0])
    s1 = np.array([2.0, 1.0, 0.0])
    s2 = np.array([-3.0, 0.0, 1.0])
    y1 = np.array([1.0, 2.0])
    assert np.allclose(A @ s1, np.zeros(2))
    assert np.allclose(A @ s2, np.zeros(2))
    assert abs(float(r1 @ s1)) < 1e-12 and abs(float(r1 @ s2)) < 1e-12
    assert np.allclose(A.T @ y1, np.zeros(3))
    assert abs(float(C[:, 0] @ y1)) < 1e-12


def verify_ex_02() -> float:
    """Valida o Exercicio 2 (malha 3x3 de posto 2, beta = 3 e solucao unica em C(A^T))."""
    A = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 5.0, 7.0],
        [1.0, 1.0, 2.0],
    ])
    R_exp = np.array([
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
    ])
    E_exp = np.array([
        [5.0, -2.0, 0.0],
        [-2.0, 1.0, 0.0],
        [-3.0, 1.0, 1.0],
    ])
    assert np.allclose(E_exp @ A, R_exp)
    R_calc, _, pivots = rref_with_transform(A)
    assert pivots == [0, 1]
    assert np.allclose(R_calc, R_exp)

    r1 = np.array([1.0, 0.0, 1.0])
    r2 = np.array([0.0, 1.0, 1.0])
    s1 = np.array([-1.0, -1.0, 1.0])
    y1 = np.array([-3.0, 1.0, 1.0])
    assert np.allclose(A @ s1, np.zeros(3))
    assert np.allclose(A.T @ y1, np.zeros(3))
    assert abs(float(r1 @ s1)) < 1e-12 and abs(float(r2 @ s1)) < 1e-12

    # Compatibilidade: -3(4) + 1(9) + beta = 0 -> beta = 3
    beta = 3.0
    b = np.array([4.0, 9.0, beta])
    assert abs(float(y1 @ b)) < 1e-12
    Eb = E_exp @ b
    assert np.allclose(Eb, [2.0, 1.0, 0.0])

    # Solucao unica em C(A^T)
    R0 = R_exp[:2, :]
    c = np.linalg.solve(R0 @ R0.T, Eb[:2])
    assert np.allclose(c, [1.0, 0.0])
    x_r = R0.T @ c
    assert np.allclose(x_r, [1.0, 0.0, 1.0])
    assert np.allclose(A @ x_r, b)
    assert abs(float(x_r @ s1)) < 1e-12

    # Traps: -3 (erro de sinal), 13 (b1 + b2), 5 (b2 - b1)
    assert abs(-beta - (-3.0)) < 1e-12
    assert abs((4.0 + 9.0) - 13.0) < 1e-12
    assert abs((9.0 - 4.0) - 5.0) < 1e-12

    return beta


def verify_ex_03() -> float:
    """Valida o Exercicio 3 (cadeia de variacao de posto e dim N(B^T) = 2)."""
    # (a) 6x4 posto 4
    A_col = np.vstack([np.eye(4), np.ones((2, 4))])
    assert np.linalg.matrix_rank(A_col) == 4
    assert null_space(A_col).shape[1] == 0
    assert null_space(A_col.T).shape[1] == 2

    # (b) 4x6 posto 4
    A_row = A_col.T
    assert np.linalg.matrix_rank(A_row) == 4
    assert null_space(A_row).shape[1] == 2
    assert null_space(A_row.T).shape[1] == 0

    # (c) adicionar linha dentro vs fora de C(A^T)
    Base = np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.linalg.matrix_rank(np.vstack([Base, [2.0, 4.0, -1.0]])) == 2
    assert np.linalg.matrix_rank(np.vstack([Base, [0.0, 1.0, 0.0]])) == 3

    # (d) B 5x7 com nul(B) = 4 -> r = 3 -> dim N(B^T) = 2
    m, n, nul_B = 5, 7, 4
    r = n - nul_B
    dim_N_BT = m - r
    assert r == 3 and dim_N_BT == 2

    # Traps: 4 (nul(B)), 3 (posto r), 1 (m - nul(B))
    assert nul_B == 4 and r == 3 and (m - nul_B) == 1
    return float(dim_N_BT)


def verify_ex_04() -> None:
    """Valida o Exercicio 4 (posto(AB), N(A^T A) = N(A) e contraexemplo posto(A^2))."""
    rng = np.random.default_rng(2026)
    for _ in range(10):
        A = rng.integers(-3, 4, size=(4, 3)).astype(float)
        B = rng.integers(-3, 4, size=(3, 5)).astype(float)
        rA = np.linalg.matrix_rank(A)
        rB = np.linalg.matrix_rank(B)
        rAB = np.linalg.matrix_rank(A @ B)
        assert rAB <= min(rA, rB)
        assert np.linalg.matrix_rank(A.T @ A) == rA

    # Exemplo concreto para (ii): matriz 3x4 de posto 2
    A_ex = np.array([
        [1.0, 2.0, 1.0, 2.0],
        [2.0, 4.0, 1.0, 1.0],
        [3.0, 6.0, 2.0, 3.0],
    ])
    assert np.linalg.matrix_rank(A_ex.T @ A_ex) == np.linalg.matrix_rank(A_ex) == 2

    # Contraexemplo para (iii): nilpotente 2x2
    N = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert np.linalg.matrix_rank(N) == 1
    assert np.linalg.matrix_rank(N @ N) == 0


def verify_ex_05() -> None:
    """Valida o Exercicio 5 (auditoria de M 3x3 com N(M) contido em C(M))."""
    M = np.array([
        [1.0, 2.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 2.0, 2.0],
    ])
    R, E, pivots = rref_with_transform(M)
    assert pivots == [0, 2]
    assert np.allclose(R, [[1.0, 2.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])

    # Passo 2 (falha): [1, 0, 0]^T nao pertence a C(M)
    y = np.array([1.0, 2.0, -1.0])
    assert np.allclose(M.T @ y, np.zeros(3))
    assert abs(float(y @ np.array([1.0, 0.0, 0.0])) - 1.0) < 1e-12

    # Passo 3 (falha): N(M) = span{[-2, 1, 0]^T} esta contido em C(M)
    s = np.array([-2.0, 1.0, 0.0])
    assert np.allclose(M @ s, np.zeros(3))
    assert np.allclose(-2.0 * M[:, 0] + 1.0 * M[:, 2], s)
    assert abs(float(y @ s)) < 1e-12

    # Item (c): decomposicao de v = [1, 7, 2]^T em C(M^T) + N(M)
    v = np.array([1.0, 7.0, 2.0])
    v_r = 3.0 * np.array([1.0, 2.0, 0.0]) + 2.0 * np.array([0.0, 0.0, 1.0])
    v_n = np.array([-2.0, 1.0, 0.0])
    assert np.allclose(v_r, [3.0, 6.0, 2.0])
    assert np.allclose(v_r + v_n, v)
    assert abs(float(v_r @ v_n)) < 1e-12
    assert np.allclose(M @ v, M @ v_r)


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
    verify_section_1_pitfall_and_checkpoint()
    chk2_dim = verify_section_2_and_3_cr_and_checkpoint()
    verify_worked_example()
    verify_ex_01()
    ex02_beta = verify_ex_02()
    ex03_dim = verify_ex_03()
    verify_ex_04()
    verify_ex_05()

    validate_env_numeric_checks({
        "cap06-chk-casos-posto": chk2_dim,
        "cap06-ex-02": ex02_beta,
        "cap06-ex-03": ex03_dim,
    })
    print("cap06_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
