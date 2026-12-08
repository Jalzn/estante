from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.linalg import schur


def verify_section_1_rotation_and_conjugates() -> None:
    """Valida a Eq. (11.1), casos extremos de R_theta e pares conjugados (Eq. 11.2)."""
    for theta in [0.0, math.pi / 6, math.pi / 4, math.pi / 2, math.pi, 1.37]:
        R = np.array([
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)],
        ])
        eigs = np.linalg.eigvals(R)
        expected = np.array([complex(math.cos(theta), math.sin(theta)), complex(math.cos(theta), -math.sin(theta))])
        assert np.allclose(sorted(eigs, key=lambda z: (z.real, z.imag)), sorted(expected, key=lambda z: (z.real, z.imag)))
        assert np.isclose(np.trace(R), 2.0 * math.cos(theta))
        assert np.isclose(np.linalg.det(R), 1.0)

    # Caso theta = pi/2: R = [[0, -1], [1, 0]], autovalores +-i, autovetores [1, -+i]^T
    R90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    v_plus = np.array([1.0, -1.0j])
    v_minus = np.conj(v_plus)
    assert np.allclose(R90 @ v_plus, 1.0j * v_plus)
    assert np.allclose(R90 @ v_minus, -1.0j * v_minus)

    # Proposicao de pares conjugados em matriz real aleatoria 4x4 e matriz real 3x3 (autovalor real)
    rng = np.random.default_rng(11)
    A4 = rng.normal(size=(4, 4))
    vals, vecs = np.linalg.eig(A4)
    for idx, lam in enumerate(vals):
        v = vecs[:, idx]
        assert np.allclose(A4 @ v, lam * v)
        assert np.allclose(A4 @ np.conj(v), np.conj(lam) * np.conj(v))

    for _ in range(20):
        A3 = rng.normal(size=(3, 3))
        eigs3 = np.linalg.eigvals(A3)
        assert any(abs(z.imag) < 1e-10 for z in eigs3)


def verify_section_2_table_regimes() -> None:
    """Valida a Tabela de regimes espirais (r < 1, r = 1, r > 1) e a armadilha de sinal."""
    P = np.array([[2.0, 1.0], [1.0, 1.0]])
    P_inv = np.linalg.inv(P)
    phi = math.pi / 5
    R_minus = np.array([[math.cos(phi), math.sin(phi)], [-math.sin(phi), math.cos(phi)]])
    x0 = np.array([1.0, 0.5])

    # r < 1: converge para 0
    A_conv = P @ (0.7 * R_minus) @ P_inv
    assert np.isclose(np.linalg.det(A_conv), 0.7**2)
    assert np.linalg.norm(np.linalg.matrix_power(A_conv, 40) @ x0) < 1e-5

    # r = 1: limitada em elipse (nao converge nem diverge)
    A_orb = P @ (1.0 * R_minus) @ P_inv
    assert np.isclose(np.linalg.det(A_orb), 1.0)
    norms_orb = [np.linalg.norm(np.linalg.matrix_power(A_orb, k) @ x0) for k in range(1, 30)]
    assert min(norms_orb) > 0.2 and max(norms_orb) < 5.0

    # r > 1: diverge
    A_div = P @ (1.3 * R_minus) @ P_inv
    assert np.isclose(np.linalg.det(A_div), 1.3**2)
    assert np.linalg.norm(np.linalg.matrix_power(A_div, 30) @ x0) > 100.0

    # Pitfall: trocar colunas de P inverte o sinal de beta (vira r R_{+phi})
    P_swap = P[:, [1, 0]]
    C_swap = np.linalg.inv(P_swap) @ A_conv @ P_swap
    R_plus = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    assert np.allclose(C_swap, 0.7 * R_plus)


def verify_worked_example() -> None:
    """Valida integralmente o Exemplo 11.1 (A = [[0, 1], [-0.5, 1]], x0 = [16, 12]^T)."""
    A = np.array([[0.0, 1.0], [-0.5, 1.0]])
    lam = 0.5 + 0.5j
    v = np.array([2.0, 1.0 + 1.0j])
    assert np.allclose(A @ v, lam * v)

    u = v.real
    w = v.imag
    assert np.allclose(u, np.array([2.0, 1.0]))
    assert np.allclose(w, np.array([0.0, 1.0]))

    P = np.column_stack([u, w])
    P_inv = np.array([[1.0, 0.0], [-1.0, 2.0]]) / 2.0
    assert np.allclose(P @ P_inv, np.eye(2))

    C = P_inv @ A @ P
    expected_C = np.array([[0.5, 0.5], [-0.5, 0.5]])
    assert np.allclose(C, expected_C)

    r = math.sqrt(0.5**2 + 0.5**2)
    phi = math.pi / 4
    assert np.isclose(r, math.sqrt(2.0) / 2.0)
    R_minus = np.array([[math.cos(phi), math.sin(phi)], [-math.sin(phi), math.cos(phi)]])
    assert np.allclose(C, r * R_minus)

    x0 = np.array([16.0, 12.0])
    y0 = P_inv @ x0
    assert np.allclose(y0, np.array([8.0, 4.0]))

    # k = 2
    C2 = 0.5 * np.array([[0.0, 1.0], [-1.0, 0.0]])
    assert np.allclose(C @ C, C2)
    y2 = C2 @ y0
    assert np.allclose(y2, np.array([2.0, -4.0]))
    x2 = P @ y2
    assert np.allclose(x2, np.array([4.0, -2.0]))
    assert np.allclose(x2, np.linalg.matrix_power(A, 2) @ x0)

    # k = 8 (ciclo completo)
    C8 = (1.0 / 16.0) * np.eye(2)
    assert np.allclose(np.linalg.matrix_power(C, 8), C8)
    y8 = C8 @ y0
    assert np.allclose(y8, np.array([0.5, 0.25]))
    x8 = P @ y8
    assert np.allclose(x8, np.array([1.0, 0.75]))
    assert np.allclose(x8, np.linalg.matrix_power(A, 8) @ x0)
    assert np.allclose(x8, x0 / 16.0)


def verify_checkpoint_1() -> float:
    """Valida o Checkpoint 1: tr(A) = 1.2, det(A) = 0.64 -> r = 0.8."""
    tr_A = 1.2
    det_A = 0.64
    disc = tr_A**2 - 4.0 * det_A
    assert np.isclose(disc, -1.12)
    assert disc < 0.0
    r = math.sqrt(det_A)
    assert np.isclose(r, 0.8)
    # Matriz concreta com esse traco e determinante
    A = np.array([[0.0, 1.0], [-0.64, 1.2]])
    eigs = np.linalg.eigvals(A)
    assert np.allclose(np.abs(eigs), np.array([0.8, 0.8]))
    # Traps: 0.64 (= r^2), 0.6 (= alpha = tr/2)
    assert np.isclose(det_A, 0.64)
    assert np.isclose(tr_A / 2.0, 0.6)
    return r


def verify_section_3_and_checkpoint_2() -> None:
    """Valida blocos defeituosos, Eq. (11.4), Checkpoint 2 e codewalk."""
    # Eq. (11.4): J^k para varios lambda e k
    for lam in [1.0, 0.9, 0.5, -2.0]:
        J = np.array([[lam, 1.0], [0.0, lam]])
        assert np.linalg.matrix_rank(J - lam * np.eye(2)) == 1
        for k in range(1, 10):
            expected = np.array([[lam**k, k * (lam ** (k - 1))], [0.0, lam**k]])
            assert np.allclose(np.linalg.matrix_power(J, k), expected)

    # Checkpoint 2: lambda = 0.5, x0 = [0, 1]^T
    J05 = np.array([[0.5, 1.0], [0.0, 0.5]])
    x0 = np.array([0.0, 1.0])
    x1 = J05 @ x0
    x2 = (J05 @ J05) @ x0
    x3 = np.linalg.matrix_power(J05, 3) @ x0
    assert np.allclose(x1, np.array([1.0, 0.5]))
    assert np.allclose(x2, np.array([1.0, 0.25]))
    assert np.allclose(x3, np.array([0.75, 0.125]))
    assert np.isclose(np.linalg.norm(x1), math.sqrt(1.25))
    assert np.isclose(np.linalg.norm(x2), math.sqrt(1.0625))
    assert np.linalg.norm(x1) > 1.0 and np.linalg.norm(x2) > 1.0 and np.linalg.norm(x3) < 1.0

    # Codewalk: Schur real/complexo + transiente lambda = 0.9
    A = np.array([[0.0, 1.0], [-0.5, 1.0]])
    T_c, Q_c = schur(A, output="complex")
    T_r, Q_r = schur(A, output="real")
    assert np.allclose(Q_c @ T_c @ Q_c.conj().T, A)
    assert np.allclose(Q_c.conj().T @ Q_c, np.eye(2))
    assert np.allclose(Q_r @ T_r @ Q_r.T, A)
    eigs_c = np.diag(T_c)
    assert np.allclose(sorted(eigs_c, key=lambda z: z.imag), [0.5 - 0.5j, 0.5 + 0.5j])

    lam = 0.9
    J09 = np.array([[lam, 1.0], [0.0, lam]])
    norms = [np.linalg.norm(np.linalg.matrix_power(J09, k) @ x0) for k in range(41)]
    k_peak = int(np.argmax(norms))
    assert k_peak == 9
    assert np.isclose(norms[9], 3.8935243173153827, atol=1e-6)
    assert np.isclose(norms[40], 0.6570943038108225, atol=1e-6)

    # Grafico 11.1 (cap11-chart-transiente): serie defeituosa vs diagonal 0.9 I_2
    chart_ks = [0, 3, 6, 9, 12, 15, 20, 25, 30, 35, 40]
    expected_def = [1.0, 2.537, 3.583, 3.894, 3.776, 3.438, 2.704, 1.995, 1.414, 0.974, 0.657]
    expected_diag = [1.0, 0.729, 0.531, 0.387, 0.282, 0.206, 0.122, 0.072, 0.042, 0.025, 0.015]
    got_def = [round(float(norms[k]), 3) for k in chart_ks]
    got_diag = [round(float(lam**k), 3) for k in chart_ks]
    assert got_def == expected_def, f"Defective series mismatch: {got_def}"
    assert got_diag == expected_diag, f"Diagonal series mismatch: {got_diag}"


def verify_ex_01() -> float:
    """Valida o Exercicio 1: B = [[5, -4], [5, 1]], lambda = 3 +- 4i, r = 5."""
    B = np.array([[5.0, -4.0], [5.0, 1.0]])
    assert np.isclose(np.trace(B), 6.0)
    assert np.isclose(np.linalg.det(B), 25.0)
    v = np.array([2.0, 1.0 - 2.0j])
    lam = 3.0 + 4.0j
    assert np.allclose(B @ v, lam * v)
    assert np.allclose(B @ np.conj(v), np.conj(lam) * np.conj(v))
    r = abs(lam)
    assert np.isclose(r, 5.0)
    # Traps: det(B) = 25, |alpha|+|beta| = 7, alpha = 3
    assert np.isclose(r**2, 25.0)
    assert np.isclose(abs(lam.real) + abs(lam.imag), 7.0)
    assert np.isclose(lam.real, 3.0)
    return float(r)


def verify_ex_02() -> float:
    """Valida o Exercicio 2: M = [[4, -5], [2, -2]], M^6 [1, 0]^T = [-24, -16]^T."""
    M = np.array([[4.0, -5.0], [2.0, -2.0]])
    assert np.isclose(np.trace(M), 2.0)
    assert np.isclose(np.linalg.det(M), 2.0)
    lam = 1.0 + 1.0j
    v = np.array([1.0 + 2.0j, 1.0 + 1.0j])
    assert np.allclose(M @ v, lam * v)

    P = np.column_stack([v.real, v.imag])
    P_inv = np.array([[-1.0, 2.0], [1.0, -1.0]])
    assert np.allclose(P @ P_inv, np.eye(2))
    C = P_inv @ M @ P
    assert np.allclose(C, np.array([[1.0, 1.0], [-1.0, 1.0]]))

    C6 = np.array([[0.0, -8.0], [8.0, 0.0]])
    assert np.allclose(np.linalg.matrix_power(C, 6), C6)

    x0 = np.array([1.0, 0.0])
    y0 = P_inv @ x0
    assert np.allclose(y0, np.array([-1.0, 1.0]))
    y6 = C6 @ y0
    assert np.allclose(y6, np.array([-8.0, -8.0]))
    x6 = P @ y6
    assert np.allclose(x6, np.array([-24.0, -16.0]))
    assert np.allclose(x6, np.linalg.matrix_power(M, 6) @ x0)

    # Alternative approach: v_tilde = [3+i, 2]^T
    P_alt = np.array([[3.0, 1.0], [2.0, 0.0]])
    P_alt_inv = np.array([[0.0, 0.5], [1.0, -1.5]])
    assert np.allclose(P_alt @ P_alt_inv, np.eye(2))
    assert np.allclose(P_alt_inv @ M @ P_alt, C)
    assert np.allclose(P_alt @ C6 @ P_alt_inv @ x0, x6)

    # Sanity check powers
    M2 = M @ M
    M3 = M2 @ M
    M6 = M3 @ M3
    assert np.allclose(M2, np.array([[6.0, -10.0], [4.0, -6.0]]))
    assert np.allclose(M3, np.array([[4.0, -10.0], [4.0, -8.0]]))
    assert np.allclose(M6, np.array([[-24.0, 40.0], [-16.0, 24.0]]))

    # Traps: +24 (sinal invertido R_{+3pi/2}), -16 (2a coord), -8 (y6 sem multiplicar por P)
    C6_wrong_sign = np.array([[0.0, 8.0], [-8.0, 0.0]])
    assert np.isclose((P @ C6_wrong_sign @ y0)[0], 24.0)
    assert np.isclose(x6[1], -16.0)
    assert np.isclose(y6[0], -8.0)
    return float(x6[0])


def verify_ex_03() -> float:
    """Valida o Exercicio 3: pico transiente de J_rho com rho = 0.8 (max = 2.048 em k = 4, 5)."""
    rho = 0.8
    J = np.array([[rho, 1.0], [0.0, rho]])
    x0 = np.array([0.0, 1.0])
    assert np.linalg.matrix_rank(J - rho * np.eye(2)) == 1

    vals = [float((np.linalg.matrix_power(J, k) @ x0)[0]) for k in range(1, 30)]
    peak = max(vals)
    assert np.isclose(vals[2], 1.92)       # k = 3
    assert np.isclose(vals[3], 2.048)      # k = 4
    assert np.isclose(vals[4], 2.048)      # k = 5
    assert np.isclose(vals[5], 1.96608)    # k = 6
    assert np.isclose(peak, 2.048)

    # Traps: k*rho^k = 4*(0.8)^4 = 5*(0.8)^5 = 1.6384; k=3 -> 1.92; diagonal -> 0.8
    assert np.isclose(4.0 * (rho**4), 1.6384)
    assert np.isclose(5.0 * (rho**5), 1.6384)
    assert np.isclose(3.0 * (rho**2), 1.92)
    return peak


def verify_ex_04() -> None:
    """Valida o Exercicio 4: claim_eval sobre R^{3x3}, defeito com espectro real e Schur."""
    # (i) Toda matriz real 3x3 tem autovalor real
    rng = np.random.default_rng(114)
    for _ in range(25):
        A = rng.normal(size=(3, 3))
        eigs = np.linalg.eigvals(A)
        assert any(abs(z.imag) < 1e-10 for z in eigs)

    # (ii) Contraexemplo: [[0, 1], [0, 0]] tem espectro real {0, 0} mas m_g = 1 < 2
    N = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert np.allclose(np.linalg.eigvals(N), np.zeros(2))
    assert np.linalg.matrix_rank(N) == 1

    # (iii) Schur preserva traco e determinante inclusive para matrizes defeituosas
    A_def = np.array([[3.0, 1.0, 2.0], [0.0, 3.0, -1.0], [0.0, 0.0, -2.0]])
    S = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 2.0]])
    M = S @ A_def @ np.linalg.inv(S)
    T, Q = schur(M, output="complex")
    assert np.allclose(Q @ T @ Q.conj().T, M)
    assert np.isclose(np.trace(M), np.sum(np.diag(T)))
    assert np.isclose(np.linalg.det(M), np.prod(np.diag(T)))


def verify_ex_05() -> float:
    """Valida o Exercicio 5: familia A(gamma) nos regimes gamma < 0, = 0, > 0."""
    def A_of(gamma: float) -> np.ndarray:
        return np.array([
            [2.0, 1.0, 0.0],
            [-gamma, 2.0, 0.0],
            [0.0, 0.0, 2.0],
        ])

    # Regime gamma < 0 (ex.: gamma = -1): 3 autovalores reais distintos {1, 2, 3}
    eigs_neg = sorted(np.linalg.eigvals(A_of(-1.0)).real)
    assert np.allclose(eigs_neg, [1.0, 2.0, 3.0])

    # Regime gamma = 0: defeituosa (m_a(2) = 3, m_g(2) = 2) e A(0)^5 entrada (1,2) = 80
    A0 = A_of(0.0)
    assert np.linalg.matrix_rank(A0 - 2.0 * np.eye(3)) == 1
    A0_5 = np.linalg.matrix_power(A0, 5)
    assert np.allclose(A0_5, np.array([[32.0, 80.0, 0.0], [0.0, 32.0, 0.0], [0.0, 0.0, 32.0]]))
    # Conferir potencias intermediarias do sanity_check
    assert np.isclose(np.linalg.matrix_power(A0, 2)[0, 1], 4.0)
    assert np.isclose(np.linalg.matrix_power(A0, 3)[0, 1], 12.0)
    assert np.isclose(np.linalg.matrix_power(A0, 4)[0, 1], 32.0)

    # Regime gamma = 4: bloco B = [[2, 1], [-4, 2]], autovalores 2 +- 2i, r = 2*sqrt(2), phi = pi/4
    B = A_of(4.0)[:2, :2]
    v = np.array([1.0, 2.0j])
    assert np.allclose(B @ v, (2.0 + 2.0j) * v)
    P = np.diag([1.0, 2.0])
    C = np.linalg.inv(P) @ B @ P
    assert np.allclose(C, np.array([[2.0, 2.0], [-2.0, 2.0]]))
    r = 2.0 * math.sqrt(2.0)
    assert np.isclose(np.linalg.det(B), r**2)

    # Traps para entrada (1,2) de A(0)^5 (= 80)
    assert np.isclose(5.0 * (2.0**5), 160.0)
    assert np.isclose(2.0**5, 32.0)
    assert np.isclose(5.0 * (1.0**4), 5.0)
    return float(A0_5[0, 1])


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap11.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_rotation_and_conjugates()
    verify_section_2_table_regimes()
    verify_worked_example()
    chk1_r = verify_checkpoint_1()
    verify_section_3_and_checkpoint_2()
    ex01_r = verify_ex_01()
    ex02_coord = verify_ex_02()
    ex03_peak = verify_ex_03()
    verify_ex_04()
    ex05_entry = verify_ex_05()

    validate_env_numeric_checks({
        "cap11-chk-espiral": chk1_r,
        "cap11-ex-01": ex01_r,
        "cap11-ex-02": ex02_coord,
        "cap11-ex-03": ex03_peak,
        "cap11-ex-05": ex05_entry,
    })
    print("cap11_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
