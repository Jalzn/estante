from __future__ import annotations

import json
import math
import os
import numpy as np


def verify_section_1_and_lab() -> None:
    """Valida os exemplos da abertura, Seção 1 e presets do laboratório 2D."""
    # Matriz da malha de sensores (preset simetrico)
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    v1 = np.array([1.0, 1.0])
    v2 = np.array([1.0, -1.0])
    e1 = np.array([1.0, 0.0])

    assert np.allclose(A @ e1, np.array([2.0, 1.0]))
    assert np.allclose(A @ v1, 3.0 * v1)
    assert np.allclose(A @ v2, 1.0 * v2)
    assert np.isclose(np.trace(A), 4.0)
    assert np.isclose(np.linalg.det(A), 3.0)

    # Angulos de alinhamento 45 deg e 135 deg
    for deg, lam in [(45.0, 3.0), (135.0, 1.0)]:
        rad = math.radians(deg)
        x = np.array([math.cos(rad), math.sin(rad)])
        assert np.allclose(A @ x, lam * x)

    # Rotacao pura (90 graus): sem autovalores reais
    R90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    eig_r = np.linalg.eigvals(R90)
    assert all(abs(val.imag) > 0.5 for val in eig_r)

    # Cisalhamento defeituoso: m_a(1) = 2, m_g(1) = 1
    S = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.allclose(np.linalg.eigvals(S), np.array([1.0, 1.0]))
    assert np.linalg.matrix_rank(S - np.eye(2)) == 1
    assert 2 - np.linalg.matrix_rank(S - np.eye(2)) == 1


def verify_section_2_invariance_and_pitfall() -> None:
    """Valida invariancia sob semelhanca, traco/det e a armadilha de operacoes de linha."""
    rng = np.random.default_rng(2026)
    for _ in range(10):
        A = rng.normal(size=(4, 4))
        P = rng.normal(size=(4, 4)) + 4.0 * np.eye(4)
        B = np.linalg.inv(P) @ A @ P
        for lam in [-2.5, 0.0, 1.75]:
            assert np.isclose(
                np.linalg.det(A - lam * np.eye(4)),
                np.linalg.det(B - lam * np.eye(4)),
                atol=1e-9,
            )
        vals = np.linalg.eigvals(A)
        assert np.isclose(np.sum(vals), np.trace(A), atol=1e-10)
        assert np.isclose(np.prod(vals), np.linalg.det(A), atol=1e-10)

    # Armadilha: operacoes elementares de linha alteram autovalores
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    E = np.array([[1.0, 0.0], [-0.5, 1.0]])
    U = E @ A
    assert np.allclose(U, np.array([[2.0, 1.0], [0.0, 1.5]]))
    vals_A = sorted(np.linalg.eigvals(A).real)
    vals_U = sorted(np.linalg.eigvals(U).real)
    assert np.allclose(vals_A, [1.0, 3.0])
    assert np.allclose(vals_U, [1.5, 2.0])
    assert not np.allclose(vals_A, vals_U)


def verify_checkpoint_1() -> float:
    """Valida o Checkpoint 1: matriz 3x3 singular, tr=8, soma de linhas=5 -> autovalores 5, 3, 0."""
    # Constroi exemplo concreto com linha somando 5, tr = 8 e det = 0:
    # A = [[4, 1, 0], [1, 4, 0], [2.5, 2.5, 0]] -> linhas somam 5, tr = 8, det = 0
    A = np.array([
        [4.0, 1.0, 0.0],
        [1.0, 4.0, 0.0],
        [2.5, 2.5, 0.0],
    ])
    assert np.allclose(A @ np.ones(3), 5.0 * np.ones(3))
    assert np.isclose(np.trace(A), 8.0)
    assert np.isclose(np.linalg.det(A), 0.0)

    vals = sorted(np.linalg.eigvals(A).real, reverse=True)
    assert np.allclose(vals, [5.0, 3.0, 0.0])

    # Segundo maior autovalor
    second_largest = float(vals[1])
    assert np.isclose(second_largest, 3.0)

    # Conferencia de traps: 5 (maior), 8 (traco), 0 (menor)
    assert np.isclose(vals[0], 5.0)
    assert np.isclose(np.trace(A), 8.0)
    assert np.isclose(vals[2], 0.0)
    return second_largest


def verify_checkpoint_2() -> None:
    """Valida o Checkpoint 2: 4x4 com p(lam)=(lam-3)^3(lam+1) e posto(A-3I)=2."""
    # Exemplo concreto: bloco 2x2 de Jordan para 3, bloco 1x1 para 3, e -1
    A = np.array([
        [3.0, 1.0, 0.0, 0.0],
        [0.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, -1.0],
    ])
    assert np.linalg.matrix_rank(A - 3.0 * np.eye(4)) == 2
    mg_3 = 4 - np.linalg.matrix_rank(A - 3.0 * np.eye(4))
    mg_m1 = 4 - np.linalg.matrix_rank(A + 1.0 * np.eye(4))
    assert mg_3 == 2
    assert mg_m1 == 1
    assert mg_3 + mg_m1 == 3 < 4


def verify_worked_example() -> None:
    """Valida integralmente o Exemplo 9.1 e o codewalk em NumPy."""
    A = np.array([
        [3.0, 1.0, 1.0],
        [1.0, 3.0, 1.0],
        [1.0, 1.0, 3.0],
    ])
    assert np.isclose(np.trace(A), 9.0)
    assert np.isclose(np.linalg.det(A), 20.0)

    # Polinomio caracteristico p_A(lam) = (5 - lam)(2 - lam)^2
    for lam in [-3.0, 0.0, 1.5, 2.0, 4.0, 5.0]:
        expected_p = (5.0 - lam) * (2.0 - lam) ** 2
        assert np.isclose(np.linalg.det(A - lam * np.eye(3)), expected_p)

    # Autoespaco E_5
    v5 = np.array([1.0, 1.0, 1.0])
    assert np.allclose(A @ v5, 5.0 * v5)
    assert np.linalg.matrix_rank(A - 5.0 * np.eye(3)) == 2

    # Autoespaco E_2
    v2_a = np.array([-1.0, 1.0, 0.0])
    v2_b = np.array([-1.0, 0.0, 1.0])
    assert np.allclose(A @ v2_a, 2.0 * v2_a)
    assert np.allclose(A @ v2_b, 2.0 * v2_b)
    assert np.linalg.matrix_rank(A - 2.0 * np.eye(3)) == 1
    assert 3 - np.linalg.matrix_rank(A - 2.0 * np.eye(3)) == 2
    assert np.linalg.matrix_rank(np.column_stack([v5, v2_a, v2_b])) == 3

    # Codewalk: comparacao entre A (completa) e B (defeituosa)
    B = np.array([
        [5.0, 0.0, 0.0],
        [0.0, 2.0, 1.0],
        [0.0, 0.0, 2.0],
    ])
    for M, expected_rank in [(A, 3), (B, 2)]:
        vals, vecs = np.linalg.eig(M)
        assert abs(np.sum(vals) - np.trace(M)) < 1e-12
        assert abs(np.prod(vals) - np.linalg.det(M)) < 1e-12
        res = [
            float(np.linalg.norm(M @ vecs[:, j] - vals[j] * vecs[:, j]))
            for j in range(M.shape[0])
        ]
        assert max(res) < 1e-12
        assert int(np.linalg.matrix_rank(vecs, tol=1e-7)) == expected_rank


def verify_ex_01() -> float:
    """Valida o Exercicio 1: A = [[5, -2], [-2, 2]], autovalores 6 e 1."""
    A = np.array([[5.0, -2.0], [-2.0, 2.0]])
    assert np.isclose(np.trace(A), 7.0)
    assert np.isclose(np.linalg.det(A), 6.0)

    v6 = np.array([-2.0, 1.0])
    v1 = np.array([1.0, 2.0])
    assert np.allclose(A @ v6, 6.0 * v6)
    assert np.allclose(A @ v1, 1.0 * v1)
    assert np.isclose(float(v6 @ v1), 0.0)

    vals = sorted(np.linalg.eigvals(A).real, reverse=True)
    assert np.allclose(vals, [6.0, 1.0])

    # Traps: 1 (menor), 7 (traco), -6 (sinal trocado)
    assert np.isclose(vals[1], 1.0)
    assert np.isclose(np.trace(A), 7.0)
    assert np.isclose(-vals[0], -6.0)
    return float(vals[0])


def verify_ex_02() -> float:
    """Valida o Exercicio 2: familia M(alpha) e transicao de defeito em alpha_0 = 0."""
    def M_of(alpha: float) -> np.ndarray:
        return np.array([
            [1.0, alpha, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 4.0],
        ])

    for alpha in [-3.0, -0.5, 0.0, 1.0, 4.0]:
        M = M_of(alpha)
        for lam in [-1.0, 0.0, 1.0, 2.5, 4.0]:
            assert np.isclose(np.linalg.det(M - lam * np.eye(3)), (1.0 - lam) ** 2 * (4.0 - lam))
        rank_shift = int(np.linalg.matrix_rank(M - np.eye(3)))
        if abs(alpha) < 1e-12:
            assert rank_shift == 1
            assert 3 - rank_shift == 2
        else:
            assert rank_shift == 2
            assert 3 - rank_shift == 1

    # Bases para alpha_0 = 0
    M0 = M_of(0.0)
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    v4 = np.array([0.0, 1.0, 3.0])
    assert np.allclose(M0 @ e1, 1.0 * e1)
    assert np.allclose(M0 @ e2, 1.0 * e2)
    assert np.allclose(M0 @ v4, 4.0 * v4)
    assert np.linalg.matrix_rank(np.column_stack([e1, e2, v4])) == 3

    # Item (d): M(1) e invertivel -> RREF(M(1)) = I_3
    assert np.isclose(np.linalg.det(M_of(1.0)), 4.0)
    assert np.linalg.matrix_rank(M_of(1.0)) == 3

    # Traps: 1, 4, 3
    assert np.linalg.matrix_rank(M_of(1.0) - np.eye(3)) == 2
    assert np.linalg.matrix_rank(M_of(4.0) - np.eye(3)) == 2
    assert np.linalg.matrix_rank(M_of(3.0) - np.eye(3)) == 2
    return 0.0


def verify_ex_03() -> float:
    """Valida o Exercicio 3: matriz tridiagonal de segunda diferenca K (3x3)."""
    K = np.array([
        [2.0, -1.0, 0.0],
        [-1.0, 2.0, -1.0],
        [0.0, -1.0, 2.0],
    ])
    s2 = math.sqrt(2.0)
    lam1, lam2, lam3 = 2.0 - s2, 2.0, 2.0 + s2

    v1 = np.array([1.0, s2, 1.0])
    v2 = np.array([1.0, 0.0, -1.0])
    v3 = np.array([1.0, -s2, 1.0])

    assert np.allclose(K @ v1, lam1 * v1)
    assert np.allclose(K @ v2, lam2 * v2)
    assert np.allclose(K @ v3, lam3 * v3)

    tr_K = float(np.trace(K))
    det_K = float(np.linalg.det(K))
    assert np.isclose(tr_K, 6.0)
    assert np.isclose(lam1 + lam2 + lam3, tr_K)
    assert np.isclose(det_K, 4.0)
    assert np.isclose(lam1 * lam2 * lam3, det_K)

    # Polinomio p_K(lam) = (2 - lam)((2 - lam)^2 - 2)
    for lam in [-1.0, 0.0, 1.0, 2.0, 3.5]:
        t = 2.0 - lam
        assert np.isclose(np.linalg.det(K - lam * np.eye(3)), t * (t**2 - 2.0))

    # Traps: 8 (produto da diagonal), 6 (traco), 2
    assert np.isclose(float(np.prod(np.diag(K))), 8.0)
    assert np.isclose(tr_K, 6.0)
    assert np.isclose(lam2, 2.0)
    return det_K


def verify_ex_04() -> None:
    """Valida o Exercicio 4: transposta, inversa e nao suficiencia de p_A = p_B."""
    # (i) A = [[1, 1], [0, 2]]: mesmos autovalores, autovetores diferentes
    A = np.array([[1.0, 1.0], [0.0, 2.0]])
    for lam in [-2.0, 0.0, 1.0, 2.0, 5.0]:
        assert np.isclose(np.linalg.det(A - lam * np.eye(2)), np.linalg.det(A.T - lam * np.eye(2)))
    v_A = np.array([1.0, 0.0])
    v_AT = np.array([1.0, -1.0])
    assert np.allclose(A @ v_A, 1.0 * v_A)
    assert not np.allclose(A.T @ v_A, 1.0 * v_A)
    assert np.allclose(A.T @ v_AT, 1.0 * v_AT)

    # (ii) A^{-1} tem autovalor 1/lambda com o mesmo autovetor
    M = np.array([[2.0, 1.0], [1.0, 2.0]])
    M_inv = np.linalg.inv(M)
    v = np.array([1.0, 1.0])
    assert np.allclose(M @ v, 3.0 * v)
    assert np.allclose(M_inv @ v, (1.0 / 3.0) * v)

    # (iii) I_2 e cisalhamento: mesmo polinomio caracteristico, m_g diferente
    I2 = np.eye(2)
    Sh = np.array([[1.0, 1.0], [0.0, 1.0]])
    for lam in [-1.0, 0.0, 1.0, 3.0]:
        assert np.isclose(np.linalg.det(I2 - lam * np.eye(2)), np.linalg.det(Sh - lam * np.eye(2)))
    assert (2 - np.linalg.matrix_rank(I2 - np.eye(2))) == 2
    assert (2 - np.linalg.matrix_rank(Sh - np.eye(2))) == 1


def verify_ex_05() -> float:
    """Valida o Exercicio 5: q(A) e autovalores nao nulos de AB vs BA."""
    A = np.array([[1.0, 2.0], [0.0, 0.0]])
    B = np.array([[3.0, 1.0], [1.0, 0.0]])
    AB = A @ B
    BA = B @ A

    assert np.allclose(AB, np.array([[5.0, 1.0], [0.0, 0.0]]))
    assert np.allclose(BA, np.array([[3.0, 6.0], [1.0, 2.0]]))
    assert np.isclose(np.trace(AB), 5.0) and np.isclose(np.linalg.det(AB), 0.0)
    assert np.isclose(np.trace(BA), 5.0) and np.isclose(np.linalg.det(BA), 0.0)

    # Transferencia do autovetor via w = Bv
    v = np.array([1.0, 0.0])
    mu = 5.0
    assert np.allclose(AB @ v, mu * v)
    w = B @ v
    assert np.allclose(w, np.array([3.0, 1.0]))
    assert np.linalg.norm(w) > 0.0
    assert np.allclose(BA @ w, mu * w)

    # Polinomio q(x) = x^2 - 3x + 2
    q_AB = AB @ AB - 3.0 * AB + 2.0 * np.eye(2)
    assert np.allclose(q_AB, np.array([[12.0, 2.0], [0.0, 2.0]]))
    q_mu = mu**2 - 3.0 * mu + 2.0
    assert np.isclose(q_mu, 12.0)
    assert np.allclose(q_AB @ v, q_mu * v)

    # Traps: 5 (mu), 2 (q(0)), 10 (omitiu +2I)
    assert np.isclose(mu, 5.0)
    assert np.isclose(0.0**2 - 3.0 * 0.0 + 2.0, 2.0)
    assert np.isclose(mu**2 - 3.0 * mu, 10.0)
    return float(q_mu)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap09.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_and_lab()
    verify_section_2_invariance_and_pitfall()
    chk1_val = verify_checkpoint_1()
    verify_checkpoint_2()
    verify_worked_example()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap09-chk-traco-det-singular": chk1_val,
        "cap09-ex-01": ex01_val,
        "cap09-ex-02": ex02_val,
        "cap09-ex-03": ex03_val,
        "cap09-ex-05": ex05_val,
    })
    print("cap09_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
