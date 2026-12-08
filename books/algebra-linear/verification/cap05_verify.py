from __future__ import annotations

import json
import os
from fractions import Fraction
from typing import Dict, List, Tuple

import numpy as np


def rref_exact(mat: List[List[Fraction]]) -> Tuple[List[List[Fraction]], List[int]]:
    """Calcula a RREF em aritmética exata e retorna (R, indices_pivo)."""
    R = [row[:] for row in mat]
    m = len(R)
    n = len(R[0])
    pivots: List[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        sel = None
        for r in range(row, m):
            if R[r][col] != 0:
                sel = r
                break
        if sel is None:
            continue
        R[row], R[sel] = R[sel], R[row]
        piv = R[row][col]
        R[row] = [val / piv for val in R[row]]
        for r in range(m):
            if r != row and R[r][col] != 0:
                factor = R[r][col]
                R[r] = [R[r][c] - factor * R[row][c] for c in range(n)]
        pivots.append(col)
        row += 1
    return R, pivots


def rref_and_pivots(A: np.ndarray, tol: float = 1e-10) -> Tuple[np.ndarray, List[int]]:
    """Versão em ponto flutuante (idêntica ao codewalk cap05-code-coordenadas)."""
    R = A.astype(np.float64, copy=True)
    m, n = R.shape
    pivots: List[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        sel = row + int(np.argmax(np.abs(R[row:, col])))
        if abs(R[sel, col]) <= tol:
            continue
        R[[row, sel]] = R[[sel, row]]
        R[row] = R[row] / R[row, col]
        for r in range(m):
            if r != row:
                R[r] -= R[r, col] * R[row]
        pivots.append(col)
        row += 1
    return R, pivots


def nullspace_basis(R: np.ndarray, pivots: List[int]) -> np.ndarray:
    """Constrói a matriz cujas colunas são as soluções especiais de N(A)."""
    n = R.shape[1]
    free_cols = [j for j in range(n) if j not in pivots]
    basis = np.zeros((n, len(free_cols)), dtype=np.float64)
    for k, fcol in enumerate(free_cols):
        basis[fcol, k] = 1.0
        for r, pcol in enumerate(pivots):
            basis[pcol, k] = -R[r, fcol]
    return basis


def verify_prose_examples() -> None:
    """Valida os exemplos numéricos citados na prosa de cap05."""
    # Exemplo em P_2(R): p(t) = 3 - t + 2t^2 na base (1, t-1, (t-1)^2)
    # Matriz de mudança de (1, t-1, (t-1)^2) para (1, t, t^2)
    M_poly = np.array([[1.0, -1.0, 1.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]])
    p_mono = np.array([3.0, -1.0, 2.0])
    p_shift = np.linalg.solve(M_poly, p_mono)
    assert np.allclose(p_shift, np.array([4.0, 3.0, 2.0]), atol=1e-12)
    for t in (-2.0, 0.0, 1.0, 3.5):
        lhs = 3.0 - t + 2.0 * t**2
        rhs = 4.0 + 3.0 * (t - 1.0) + 2.0 * (t - 1.0) ** 2
        assert abs(lhs - rhs) < 1e-12

    # Soma direta R^{2x2} = S_2 (+) A_2
    rng = np.random.default_rng(42)
    M = rng.normal(size=(2, 2))
    S = 0.5 * (M + M.T)
    K = 0.5 * (M - M.T)
    assert np.allclose(S, S.T, atol=1e-12)
    assert np.allclose(K, -K.T, atol=1e-12)
    assert np.allclose(S + K, M, atol=1e-12)


def verify_we_malha_base() -> None:
    """Valida Exemplo 5.1 (bases de C(A), N(A), coordenadas e armadilha da RREF)."""
    A_frac = [
        [Fraction(1), Fraction(2), Fraction(1), Fraction(4)],
        [Fraction(2), Fraction(4), Fraction(1), Fraction(7)],
        [Fraction(1), Fraction(2), Fraction(3), Fraction(6)],
    ]
    R_exact, pivs = rref_exact(A_frac)
    assert pivs == [0, 2]
    assert R_exact == [
        [Fraction(1), Fraction(2), Fraction(0), Fraction(3)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(1)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
    ]

    A = np.array([[1.0, 2.0, 1.0, 4.0], [2.0, 4.0, 1.0, 7.0], [1.0, 2.0, 3.0, 6.0]])
    R, pivs_fp = rref_and_pivots(A)
    assert pivs_fp == [0, 2]

    # Base de C(A) pelas colunas pivô originais
    B_col = A[:, pivs_fp]
    assert np.linalg.matrix_rank(B_col) == 2
    # Plano 5x - 2y - z = 0 contém todas as colunas de A
    normal = np.array([5.0, -2.0, -1.0])
    assert np.allclose(normal @ A, np.zeros(4), atol=1e-12)
    # Armadilha: colunas pivô de R geram z = 0 e NÃO contêm a1 = [1, 2, 1]^T
    R_col = R[:, pivs_fp]
    assert np.allclose(R_col[2, :], 0.0, atol=1e-12)
    assert abs(A[2, 0] - 1.0) < 1e-12

    # Base de N(A)
    B_null = nullspace_basis(R, pivs_fp)
    expected_null = np.array([[-2.0, -3.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    assert np.allclose(B_null, expected_null, atol=1e-12)
    assert np.allclose(A @ B_null, np.zeros((3, 2)), atol=1e-12)
    assert np.linalg.matrix_rank(B_null) == 2

    # Relações de redundância: a2 = 2*a1 e a4 = 3*a1 + a3
    assert np.allclose(A[:, 1], 2.0 * A[:, 0], atol=1e-12)
    assert np.allclose(A[:, 3], 3.0 * A[:, 0] + A[:, 2], atol=1e-12)

    # Passo 3 (faded): coordenadas de v = [5, 7, 11]^T em B_{C(A)}
    v = np.array([5.0, 7.0, 11.0])
    coords, residuals, _, _ = np.linalg.lstsq(B_col, v, rcond=None)
    assert np.allclose(coords, np.array([2.0, 3.0]), atol=1e-12)
    assert np.allclose(B_col @ coords, v, atol=1e-12)
    assert residuals.size == 0 or float(residuals[0]) < 1e-24

    # Validação do bloco B3 do codewalk
    B3 = np.array([[1.0, 1.0, 0.0], [2.0, 1.0, 1.0], [1.0, 3.0, 1.0]])
    _, pivs_b3 = rref_and_pivots(B3)
    assert pivs_b3 == [0, 1, 2]
    w = np.array([1.0, 7.0, 3.0])
    c_b3 = np.linalg.solve(B3, w)
    assert np.allclose(c_b3, np.array([2.0, -1.0, 4.0]), atol=1e-12)
    assert np.allclose(B3 @ c_b3, w, atol=1e-12)


def verify_chk_grassmann() -> float:
    """Valida Checkpoint 2 (dimensão mínima de U ∩ W em R^5 com dim U = 3, dim W = 4)."""
    dim_V, dim_U, dim_W = 5, 3, 4
    min_inter = dim_U + dim_W - dim_V
    assert min_inter == 2
    # Exemplo concreto atingindo o mínimo: U = span{e1,e2,e3}, W = span{e2,e3,e4,e5}
    U = np.eye(5)[:, [0, 1, 2]]
    W = np.eye(5)[:, [1, 2, 3, 4]]
    assert np.linalg.matrix_rank(U) == 3
    assert np.linalg.matrix_rank(W) == 4
    assert np.linalg.matrix_rank(np.hstack([U, W])) == 5
    # Dimensão da interseção via núcleo de [U, -W]
    inter_dim = (U.shape[1] + W.shape[1]) - np.linalg.matrix_rank(np.hstack([U, -W]))
    assert inter_dim == 2
    # Conferir traps: 0 -> dim(U+W)=7 > 5, 1 -> dim(U+W)=6 > 5, 3 -> máximo quando U ⊆ W
    assert dim_U + dim_W - 0 > dim_V
    assert dim_U + dim_W - 1 > dim_V
    assert min(dim_U, dim_W) == 3
    return float(min_inter)


def verify_ex_01() -> float:
    """Valida Exercício 1 (base deslocada em P_2(R) e coordenadas de 2t^2 - 5t + 7)."""
    # Colunas da base (1, t-2, (t-2)^2) na base monomial (1, t, t^2)
    B = np.array(
        [
            [1.0, -2.0, 4.0],
            [0.0, 1.0, -4.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert np.linalg.matrix_rank(B) == 3
    p_mono = np.array([7.0, -5.0, 2.0])
    coords = np.linalg.solve(B, p_mono)
    assert np.allclose(coords, np.array([5.0, 3.0, 2.0]), atol=1e-12)

    # Via derivadas (Taylor em t = 2)
    def p(t: float) -> float:
        return 2.0 * t**2 - 5.0 * t + 7.0

    c0_taylor = p(2.0)
    c1_taylor = 4.0 * 2.0 - 5.0
    c2_taylor = 4.0 / 2.0
    assert abs(c0_taylor - 5.0) < 1e-12
    assert abs(c1_taylor - 3.0) < 1e-12
    assert abs(c2_taylor - 2.0) < 1e-12

    # Checagem ponto a ponto da identidade polinomial
    for t in (-3.0, 0.0, 2.0, 4.5):
        rhs = coords[0] + coords[1] * (t - 2.0) + coords[2] * (t - 2.0) ** 2
        assert abs(p(t) - rhs) < 1e-12

    # Traps: 7 (p(0)), 21 (erro de sinal em +4c2: 7 + 2*3 + 4*2), 25 (p(-2))
    assert abs(p(0.0) - 7.0) < 1e-12
    assert abs((7.0 + 2.0 * 3.0 + 4.0 * 2.0) - 21.0) < 1e-12
    assert abs(p(-2.0) - 25.0) < 1e-12
    return float(coords[0])


def verify_ex_02() -> float:
    """Valida Exercício 2 (parâmetro crítico k = -4, bases de C(A_{-4}) e N(A_{-4}))."""
    k_crit = -4.0
    A_crit = np.array(
        [
            [1.0, 2.0, 1.0],
            [2.0, 5.0, 1.0],
            [-1.0, 1.0, k_crit],
        ]
    )
    # Determinante simbólico: 1*(5k - 1) - 2*(2k + 1) + 1*(2 + 5) = k + 4
    for k_test in (-10.0, -4.0, 0.0, 3.0):
        A_test = np.array([[1.0, 2.0, 1.0], [2.0, 5.0, 1.0], [-1.0, 1.0, k_test]])
        assert abs(np.linalg.det(A_test) - (k_test + 4.0)) < 1e-12

    R_ex, pivs = rref_exact(
        [
            [Fraction(1), Fraction(2), Fraction(1)],
            [Fraction(2), Fraction(5), Fraction(1)],
            [Fraction(-1), Fraction(1), Fraction(-4)],
        ]
    )
    assert pivs == [0, 1]
    assert R_ex == [
        [Fraction(1), Fraction(0), Fraction(3)],
        [Fraction(0), Fraction(1), Fraction(-1)],
        [Fraction(0), Fraction(0), Fraction(0)],
    ]

    # Vetor gerador de N(A_{-4})
    s = np.array([-3.0, 1.0, 1.0])
    assert np.allclose(A_crit @ s, np.zeros(3), atol=1e-12)
    assert np.allclose(3.0 * A_crit[:, 0] - A_crit[:, 1], A_crit[:, 2], atol=1e-12)
    # Base de C(A_{-4}): colunas originais 0 e 1
    assert np.linalg.matrix_rank(A_crit[:, [0, 1]]) == 2
    return float(k_crit)


def verify_ex_03() -> float:
    """Valida Exercício 3 (interseção, soma, Grassmann e completamento em R^4)."""
    u1 = np.array([1.0, 1.0, 0.0, 0.0])
    u2 = np.array([0.0, 1.0, 1.0, 0.0])
    w1 = np.array([1.0, 0.0, -1.0, 0.0])
    w2 = np.array([0.0, 0.0, 1.0, 1.0])
    w3 = np.array([1.0, 0.0, 0.0, 1.0])

    # Redundância em W: w3 = w1 + w2
    assert np.allclose(w1 + w2, w3, atol=1e-12)
    U_mat = np.column_stack([u1, u2])
    W_mat = np.column_stack([w1, w2, w3])
    dim_U = int(np.linalg.matrix_rank(U_mat))
    dim_W = int(np.linalg.matrix_rank(W_mat))
    assert dim_U == 2 and dim_W == 2

    # Interseção U ∩ W = span{w1} = span{u1 - u2}
    assert np.allclose(u1 - u2, w1, atol=1e-12)
    sum_mat = np.column_stack([u1, u2, w1, w2])
    dim_sum = int(np.linalg.matrix_rank(sum_mat))
    dim_inter = dim_U + dim_W - dim_sum
    assert dim_inter == 1
    assert dim_sum == 3

    # Base de U + W = (u1, u2, w2) e completamento com e4
    e4 = np.array([0.0, 0.0, 0.0, 1.0])
    M = np.column_stack([u1, u2, w2, e4])
    assert abs(np.linalg.det(M) - 1.0) < 1e-12
    assert np.linalg.matrix_rank(M) == 4

    # Sanity check: hiperplano x1 - x2 + x3 - x4 = 0
    normal = np.array([1.0, -1.0, 1.0, -1.0])
    assert np.allclose(normal @ sum_mat, np.zeros(4), atol=1e-12)
    assert abs(float(normal @ e4) - (-1.0)) < 1e-12
    return float(dim_sum)


def verify_ex_04() -> None:
    """Valida Exercício 4 (complementos não únicos em R^2 e falha par a par com 3 subespaços)."""
    u = np.array([1.0, 0.0])
    w1 = np.array([0.0, 1.0])
    w2 = np.array([1.0, 1.0])

    # Ambos formam soma direta com U
    assert np.linalg.matrix_rank(np.column_stack([u, w1])) == 2
    assert np.linalg.matrix_rank(np.column_stack([u, w2])) == 2
    # Decomposição de v = [3, 2]^T nas duas somas diretas
    v = np.array([3.0, 2.0])
    c_w1 = np.linalg.solve(np.column_stack([u, w1]), v)
    c_w2 = np.linalg.solve(np.column_stack([u, w2]), v)
    assert np.allclose(c_w1, np.array([3.0, 2.0]), atol=1e-12)
    assert np.allclose(c_w2, np.array([1.0, 2.0]), atol=1e-12)

    # Parte (c): U1, U2, U3 em R^2 têm interseções triviais par a par, mas soma não é direta
    assert np.linalg.matrix_rank(np.column_stack([u, w1])) == 2
    assert np.linalg.matrix_rank(np.column_stack([u, w2])) == 2
    assert np.linalg.matrix_rank(np.column_stack([w1, w2])) == 2
    # Combinação não trivial dando zero
    assert np.allclose(u + w1 - w2, np.zeros(2), atol=1e-12)
    assert np.linalg.matrix_rank(np.column_stack([u, w1, w2])) == 2


def verify_ex_05() -> None:
    """Valida Exercício 5 (contraexemplo de (b) e preservação de coordenadas em (c))."""
    # (b) Contraexemplo: A = [[1, 0], [0, 0]] envia e1, e2 (LI) em [1, 0]^T e [0, 0]^T (LD)
    A_sing = np.array([[1.0, 0.0], [0.0, 0.0]])
    V_li = np.eye(2)
    assert np.linalg.matrix_rank(V_li) == 2
    AV = A_sing @ V_li
    assert np.linalg.matrix_rank(AV) == 1

    # (c) Sanity check: A invertível preserva base e coordenadas [Ax]_{AB} = [x]_B
    A_inv = np.array([[2.0, 1.0], [1.0, 1.0]])
    B = np.eye(2)
    AB = A_inv @ B
    assert np.linalg.matrix_rank(AB) == 2
    x = np.array([3.0, -2.0])
    coords_B = np.linalg.solve(B, x)
    coords_AB = np.linalg.solve(AB, A_inv @ x)
    assert np.allclose(coords_B, np.array([3.0, -2.0]), atol=1e-12)
    assert np.allclose(coords_AB, coords_B, atol=1e-12)


def validate_env_numeric_checks(computed_by_block_id: Dict[str, float]) -> None:
    """Confere numeric_check do YAML via ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed = json.loads(raw)
    if isinstance(parsed, dict):
        items = [
            {"blockId": k, **v} if isinstance(v, dict) else {"blockId": k, "expected": v}
            for k, v in parsed.items()
        ]
    else:
        items = parsed
    for item in items:
        bid = item.get("blockId") or item.get("id")
        if bid in computed_by_block_id:
            expected_yaml = float(item["expected"])
            assert abs(computed_by_block_id[bid] - expected_yaml) <= 1e-9, (
                f"Divergência em {bid}: script={computed_by_block_id[bid]}, yaml={expected_yaml}"
            )


def main() -> None:
    verify_prose_examples()
    verify_we_malha_base()
    chk_grassmann = verify_chk_grassmann()
    ex1 = verify_ex_01()
    ex2 = verify_ex_02()
    ex3 = verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    validate_env_numeric_checks(
        {
            "cap05-chk-grassmann-r5": chk_grassmann,
            "cap05-ex-01": ex1,
            "cap05-ex-02": ex2,
            "cap05-ex-03": ex3,
        }
    )
    print("cap05_verify: todos os testes passaram com sucesso.")


if __name__ == "__main__":
    main()
