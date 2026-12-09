from __future__ import annotations

import json
import math
import os
import numpy as np


def verify_section_1_projection_line() -> None:
    """Valida projecao sobre reta (13.1), invariancia por escala e melhor aproximacao."""
    a = np.array([1.0, 2.0, -1.0])
    b = np.array([3.0, 1.0, 4.0])

    x_hat = float((a @ b) / (a @ a))
    p = x_hat * a
    e = b - p
    assert abs(float(a @ e)) < 1e-14
    assert np.isclose(float(p @ p) + float(e @ e), float(b @ b))

    # Casos extremos: b = 3a e b perp a
    b_par = 3.0 * a
    assert np.isclose(float((a @ b_par) / (a @ a)), 3.0)
    b_orth = np.array([2.0, -1.0, 0.0])
    assert abs(float(a @ b_orth)) < 1e-14
    assert abs(float((a @ b_orth) / (a @ a))) < 1e-14

    # Invariancia de P sob escala a -> 2a
    P1 = np.outer(a, a) / float(a @ a)
    a2 = 2.0 * a
    P2 = np.outer(a2, a2) / float(a2 @ a2)
    assert np.allclose(P1, P2)

    # Melhor aproximacao: qualquer outro multiplo w = c*a tem erro maior
    for c in [-2.0, 0.0, x_hat - 0.5, x_hat + 0.5, 5.0]:
        w = c * a
        assert np.linalg.norm(b - w) ** 2 >= np.linalg.norm(b - p) ** 2 - 1e-12


def verify_section_2_normal_equations_and_projector() -> None:
    """Valida N(A^T A) = N(A), matriz de projecao P, P = Q Q^T e propriedades espectrais."""
    rng = np.random.default_rng(2026)

    # Caso geral de posto coluna completo (m=5, n=3)
    A = rng.normal(size=(5, 3))
    assert np.linalg.matrix_rank(A) == 3
    ATA = A.T @ A
    assert np.linalg.matrix_rank(ATA) == 3

    P = A @ np.linalg.inv(ATA) @ A.T
    assert np.allclose(P, P.T, atol=1e-12)
    assert np.allclose(P @ P, P, atol=1e-12)
    assert np.isclose(np.trace(P), 3.0, atol=1e-12)
    assert np.linalg.matrix_rank(P) == 3

    I_minus_P = np.eye(5) - P
    assert np.allclose(I_minus_P, I_minus_P.T, atol=1e-12)
    assert np.allclose(I_minus_P @ I_minus_P, I_minus_P, atol=1e-12)
    assert np.allclose(P @ I_minus_P, np.zeros((5, 5)), atol=1e-12)
    assert np.isclose(np.trace(I_minus_P), 2.0, atol=1e-12)

    # Caso ortonormal P = Q Q^T
    Q, _ = np.linalg.qr(A)
    assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-12)
    assert np.allclose(Q @ Q.T, P, atol=1e-12)

    # Caso posto incompleto: posto(A^T A) == posto(A)
    A_def = np.column_stack([A[:, 0], A[:, 1], 2.0 * A[:, 0] - 3.0 * A[:, 1]])
    assert np.linalg.matrix_rank(A_def) == 2
    assert np.linalg.matrix_rank(A_def.T @ A_def) == 2


def verify_checkpoint_1() -> float:
    """Valida Checkpoint 1: A 5x2 de posto completo -> tr(I_5 - P) = 3."""
    A = np.array([
        [1.0, 0.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [1.0, 3.0],
        [1.0, 4.0],
    ])
    assert np.linalg.matrix_rank(A) == 2
    P = A @ np.linalg.inv(A.T @ A) @ A.T
    I5_minus_P = np.eye(5) - P

    rank_P = int(np.linalg.matrix_rank(P))
    tr_P = float(np.trace(P))
    tr_comp = float(np.trace(I5_minus_P))
    eigs_comp = sorted(np.linalg.eigvalsh(I5_minus_P))

    assert rank_P == 2
    assert np.isclose(tr_P, 2.0)
    assert np.isclose(tr_comp, 3.0)
    assert np.allclose(eigs_comp, [0.0, 0.0, 1.0, 1.0, 1.0], atol=1e-12)

    # Conferencia de traps: 2 (tr(P)), 5 (tr(I_5)), 0 (falso cancelamento P = I_5)
    assert np.isclose(tr_P, 2.0)
    assert np.isclose(float(np.trace(np.eye(5))), 5.0)
    assert not np.allclose(P, np.eye(5))
    return tr_comp


def verify_worked_example() -> None:
    """Valida o Exemplo 13.1 (4 sensores) e o codewalk (incluindo matriz de Lauchli)."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    A = np.column_stack([np.ones_like(t), t])
    b = np.array([1.0, 2.0, 2.0, 5.0])

    ATA = A.T @ A
    ATb = A.T @ b
    assert np.allclose(ATA, np.array([[4.0, 6.0], [6.0, 14.0]]))
    assert np.isclose(np.linalg.det(ATA), 20.0)
    assert np.allclose(ATb, np.array([10.0, 21.0]))

    x_hat = np.linalg.solve(ATA, ATb)
    x_lstsq, *_ = np.linalg.lstsq(A, b, rcond=None)
    assert np.allclose(x_hat, np.array([0.7, 1.2]), atol=1e-14)
    assert np.allclose(x_hat, x_lstsq, atol=1e-14)

    p = A @ x_hat
    e = b - p
    assert np.allclose(p, np.array([0.7, 1.9, 3.1, 4.3]), atol=1e-14)
    assert np.allclose(e, np.array([0.3, 0.1, -1.1, 0.7]), atol=1e-14)
    assert np.allclose(A.T @ e, np.zeros(2), atol=1e-14)
    assert np.isclose(float(p @ p), 32.20, atol=1e-12)
    assert np.isclose(float(e @ e), 1.80, atol=1e-12)
    assert np.isclose(float(b @ b), 34.00, atol=1e-12)
    assert np.isclose(float(p @ p) + float(e @ e), float(b @ b), atol=1e-12)

    # Matriz de Lauchli (eps = 1e-8)
    eps = 1e-8
    A_eps = np.array([[1.0, 1.0], [eps, 0.0], [0.0, eps]])
    x_true = np.array([1.0, 2.0])
    b_eps = A_eps @ x_true
    ATA_eps = A_eps.T @ A_eps

    assert int(np.linalg.matrix_rank(A_eps)) == 2
    assert int(np.linalg.matrix_rank(ATA_eps)) == 1
    assert np.allclose(ATA_eps, np.ones((2, 2)))

    x_ls, *_ = np.linalg.lstsq(A_eps, b_eps, rcond=None)
    err_ls = float(np.linalg.norm(x_ls - x_true) / np.linalg.norm(x_true))
    assert err_ls < 1e-14

    failed = False
    try:
        np.linalg.solve(ATA_eps, A_eps.T @ b_eps)
    except np.linalg.LinAlgError:
        failed = True
    assert failed


def verify_checkpoint_2() -> None:
    """Valida Checkpoint 2: quadratura do condicionamento kappa(A^T A) = kappa(A)^2."""
    t = np.linspace(0.0, 1.0, 50)
    V = np.vander(t, N=7, increasing=True)
    k_V = float(np.linalg.cond(V))
    k_VTV = float(np.linalg.cond(V.T @ V))
    assert k_V > 1e4
    assert np.isclose(k_VTV, k_V ** 2, rtol=1e-2)


def verify_ex_01() -> float:
    """Valida Exercicio 1: projecao sobre reta a=[1,2,2], b=[4,2,5] -> ||e||_2 = 3."""
    a = np.array([1.0, 2.0, 2.0])
    b = np.array([4.0, 2.0, 5.0])

    assert np.isclose(float(a @ a), 9.0)
    assert np.isclose(float(a @ b), 18.0)

    x_hat = float((a @ b) / (a @ a))
    p = x_hat * a
    e = b - p
    P = np.outer(a, a) / float(a @ a)

    assert np.isclose(x_hat, 2.0)
    assert np.allclose(p, np.array([2.0, 4.0, 4.0]))
    assert np.allclose(e, np.array([2.0, -2.0, 1.0]))
    assert abs(float(a @ e)) < 1e-14
    assert np.allclose(P, np.array([[1, 2, 2], [2, 4, 4], [2, 4, 4]], dtype=float) / 9.0)
    assert np.isclose(np.trace(P), 1.0)
    assert np.allclose(P @ b, p)

    dist = float(np.linalg.norm(e))
    assert np.isclose(dist, 3.0)
    assert np.isclose(float(p @ p) + float(e @ e), 45.0)
    assert np.isclose(float(b @ b), 45.0)

    # Traps: 9 (||e||^2), 2 (x_hat), 6 (||p||_2)
    assert np.isclose(float(e @ e), 9.0)
    assert np.isclose(x_hat, 2.0)
    assert np.isclose(float(np.linalg.norm(p)), 6.0)
    return dist


def verify_ex_02() -> float:
    """Valida Exercicio 2: projecao sobre plano em R^3 -> ||e||_2^2 = 3."""
    A = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    b = np.array([3.0, 2.0, 2.0])

    ATA = A.T @ A
    assert np.allclose(ATA, np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert np.isclose(np.linalg.det(ATA), 3.0)

    ATb = A.T @ b
    assert np.allclose(ATb, np.array([5.0, 4.0]))

    x_hat = np.linalg.solve(ATA, ATb)
    assert np.allclose(x_hat, np.array([2.0, 1.0]))

    p = A @ x_hat
    e = b - p
    assert np.allclose(p, np.array([2.0, 3.0, 1.0]))
    assert np.allclose(e, np.array([1.0, -1.0, 1.0]))
    assert np.allclose(A.T @ e, np.zeros(2), atol=1e-14)

    P = A @ np.linalg.inv(ATA) @ A.T
    P_expected = np.array([[2, 1, -1], [1, 2, 1], [-1, 1, 2]], dtype=float) / 3.0
    assert np.allclose(P, P_expected)
    assert np.allclose(P, P.T)
    assert np.allclose(P @ P, P)
    assert np.isclose(np.trace(P), 2.0)
    assert np.allclose(P @ b, p)

    # Via alternativa pelo complemento ortogonal N(A^T) = span{[1, -1, 1]^T}
    n = np.array([1.0, -1.0, 1.0])
    assert np.allclose(A.T @ n, np.zeros(2))
    e_alt = (float(n @ b) / float(n @ n)) * n
    p_alt = b - e_alt
    P_alt = np.eye(3) - np.outer(n, n) / float(n @ n)
    assert np.allclose(e_alt, e)
    assert np.allclose(p_alt, p)
    assert np.allclose(P_alt, P)

    err_sq = float(e @ e)
    assert np.isclose(err_sq, 3.0)
    assert np.isclose(float(p @ p) + err_sq, 17.0)
    assert np.isclose(float(b @ b), 17.0)

    # Traps: sqrt(3), 14 (||p||^2), 17 (||b||^2)
    assert np.isclose(math.sqrt(3.0), float(np.linalg.norm(e)))
    assert np.isclose(float(p @ p), 14.0)
    assert np.isclose(float(b @ b), 17.0)
    return err_sq


def verify_ex_03() -> float:
    """Valida Exercicio 3: ajuste parabolico Vandermonde centrado e choque de outlier."""
    t = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    A = np.column_stack([np.ones_like(t), t, t ** 2])
    b = np.array([2.0, 3.0, 1.0, 1.0, 8.0])

    ATA = A.T @ A
    assert np.allclose(ATA, np.array([
        [5.0, 0.0, 10.0],
        [0.0, 10.0, 0.0],
        [10.0, 0.0, 34.0],
    ]))
    assert np.allclose(A.T @ b, np.array([15.0, 10.0, 44.0]))

    x_hat = np.linalg.solve(ATA, A.T @ b)
    assert np.allclose(x_hat, np.array([1.0, 1.0, 1.0]))

    p = A @ x_hat
    e = b - p
    assert np.allclose(p, np.array([3.0, 1.0, 1.0, 3.0, 7.0]))
    assert np.allclose(e, np.array([-1.0, 2.0, 0.0, -2.0, 1.0]))
    assert np.allclose(A.T @ e, np.zeros(3), atol=1e-14)
    assert np.isclose(float(e @ e), 10.0)

    # Choque de outlier em t = 2: Delta b = [0, 0, 0, 0, 7]^T
    delta_b = np.array([0.0, 0.0, 0.0, 0.0, 7.0])
    assert np.allclose(A.T @ delta_b, np.array([7.0, 14.0, 28.0]))
    delta_x = np.linalg.solve(ATA, A.T @ delta_b)
    assert np.allclose(delta_x, np.array([-0.6, 1.4, 1.0]))

    x_new = x_hat + delta_x
    b_new = b + delta_b
    x_new_direct = np.linalg.solve(ATA, A.T @ b_new)
    assert np.allclose(x_new, np.array([0.4, 2.4, 2.0]))
    assert np.allclose(x_new, x_new_direct)
    assert np.allclose(A.T @ b_new, np.array([22.0, 24.0, 72.0]))

    c2_new = float(x_new[2])
    assert np.isclose(c2_new, 2.0)

    # Traps: 1 (c2 original / delta_c2), 2.4 (c1_new), 0.4 (c0_new)
    assert np.isclose(float(x_hat[2]), 1.0)
    assert np.isclose(float(x_new[1]), 2.4)
    assert np.isclose(float(x_new[0]), 0.4)
    return c2_new


def verify_ex_04() -> None:
    """Valida Exercicio 4: projecao obliqua, caracterizacao de P e posto incompleto."""
    # (i) Projecao obliqua P = [[1, 1], [0, 0]]
    P_ob = np.array([[1.0, 1.0], [0.0, 0.0]])
    assert np.allclose(P_ob @ P_ob, P_ob)
    assert not np.allclose(P_ob, P_ob.T)
    b = np.array([0.0, 1.0])
    e = b - P_ob @ b
    assert np.isclose(float(np.array([1.0, 0.0]) @ e), -1.0)
    v = np.array([1.0, 1.0])
    assert np.linalg.norm(P_ob @ v) > np.linalg.norm(v)

    # (ii) Simetrica + idempotente -> projecao ortogonal e contracao ||Pb|| <= ||b||
    u = np.array([1.0, 2.0, -2.0]) / 3.0
    P_orth = np.outer(u, u)
    assert np.allclose(P_orth, P_orth.T)
    assert np.allclose(P_orth @ P_orth, P_orth)
    rng = np.random.default_rng(13)
    for _ in range(10):
        vec = rng.normal(size=3)
        proj = P_orth @ vec
        res = vec - proj
        assert abs(float(proj @ res)) < 1e-14
        assert np.linalg.norm(proj) <= np.linalg.norm(vec) + 1e-14

    # (iii) Posto incompleto: projecao unica, x_hat nao unico
    A = np.array([[1.0, 2.0], [0.0, 0.0]])
    b2 = np.array([2.0, 3.0])
    x1 = np.array([2.0, 0.0])
    x2 = np.array([0.0, 1.0])
    assert np.allclose(A @ x1, np.array([2.0, 0.0]))
    assert np.allclose(A @ x2, np.array([2.0, 0.0]))
    assert np.allclose(A.T @ (b2 - A @ x1), np.zeros(2))
    assert np.allclose(A.T @ (b2 - A @ x2), np.zeros(2))


def verify_ex_05() -> float:
    """Valida Exercicio 5: reflexao ortogonal H = I - 2P (refletor de Householder)."""
    u = np.array([1.0, 1.0, 1.0, 1.0])
    P = np.outer(u, u) / float(u @ u)
    H = np.eye(4) - 2.0 * P

    # (a) Simetria e ortogonalidade
    assert np.allclose(H, H.T)
    assert np.allclose(H.T @ H, np.eye(4))
    assert np.allclose(H @ H, np.eye(4))

    # (b) Espectro, traco e determinante (m = 4, k = 1)
    assert np.allclose(H @ u, -u)
    w_orth = np.array([1.0, -1.0, 0.0, 0.0])
    assert np.allclose(H @ w_orth, w_orth)
    assert np.isclose(np.trace(H), 4.0 - 2.0 * 1.0)
    assert np.isclose(np.linalg.det(H), -1.0)

    # (c) Aplicacao a b = [3, 1, 1, -1]^T
    b = np.array([3.0, 1.0, 1.0, -1.0])
    Pb = P @ b
    Hb = H @ b
    assert np.allclose(Pb, np.array([1.0, 1.0, 1.0, 1.0]))
    assert np.allclose(Hb, np.array([1.0, -1.0, -1.0, -3.0]))
    assert np.isclose(float(Hb @ Hb), float(b @ b))
    assert np.allclose(H @ Hb, b)

    coord_sum = float(np.sum(Hb))
    assert np.isclose(coord_sum, -4.0)

    # Traps: 4 (soma de b e Pb), 0 (soma de (I - P)b), 2 (tr(H))
    assert np.isclose(float(np.sum(b)), 4.0)
    assert np.isclose(float(np.sum((np.eye(4) - P) @ b)), 0.0)
    assert np.isclose(float(np.trace(H)), 2.0)
    return coord_sum


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap13.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_projection_line()
    verify_section_2_normal_equations_and_projector()
    chk1_val = verify_checkpoint_1()
    verify_worked_example()
    verify_checkpoint_2()
    ex01_val = verify_ex_01()
    ex02_val = verify_ex_02()
    ex03_val = verify_ex_03()
    verify_ex_04()
    ex05_val = verify_ex_05()

    validate_env_numeric_checks({
        "cap13-chk-propriedades-projecao": chk1_val,
        "cap13-ex-01": ex01_val,
        "cap13-ex-02": ex02_val,
        "cap13-ex-03": ex03_val,
        "cap13-ex-05": ex05_val,
    })
    print("cap13_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
