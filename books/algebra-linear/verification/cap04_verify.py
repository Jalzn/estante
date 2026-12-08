from __future__ import annotations

import json
import os
import numpy as np


def rref(M: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, list[int]]:
    """Calcula a RREF com pivoteamento parcial e devolve (R, colunas_pivo)."""
    R = M.astype(float).copy()
    m, n = R.shape
    pivots: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        k = row + int(np.argmax(np.abs(R[row:, col])))
        if abs(R[k, col]) <= tol:
            continue
        R[[row, k]] = R[[k, row]]
        R[row] = R[row] / R[row, col]
        for i in range(m):
            if i != row:
                R[i] = R[i] - R[i, col] * R[row]
        pivots.append(col)
        row += 1
    R[np.abs(R) <= tol] = 0.0
    return R, pivots


def verify_section_1_and_2_counterexamples() -> None:
    """Valida os contraexemplos de axiomas, checkpoint 1 e casos extremos de subespaco."""
    # Contraexemplo M2: c (x, y) = (cx, 0)
    v = np.array([1.0, 2.0])
    scaled_m2 = np.array([1.0 * v[0], 0.0])
    assert not np.allclose(scaled_m2, v)

    # Contraexemplo M3: c (x, y) = (c^2 x, c^2 y)
    u = np.array([1.0, 0.0])
    lhs_m3 = ((1.0 + 1.0) ** 2) * u
    rhs_m3 = (1.0**2) * u + (1.0**2) * u
    assert np.allclose(lhs_m3, [4.0, 0.0])
    assert np.allclose(rhs_m3, [2.0, 0.0])
    assert not np.allclose(lhs_m3, rhs_m3)

    # Checkpoint 1: c odot (x, y) = (|c|x, |c|y) falha em M3 para a=-1, b=1, v=(1,0)
    def op_abs(c: float, vec: np.ndarray) -> np.ndarray:
        return abs(c) * vec

    lhs_chk1 = op_abs(-1.0 + 1.0, u)
    rhs_chk1 = op_abs(-1.0, u) + op_abs(1.0, u)
    assert np.allclose(lhs_chk1, [0.0, 0.0])
    assert np.allclose(rhs_chk1, [2.0, 0.0])
    assert not np.allclose(lhs_chk1, rhs_chk1)
    # Confirma M1, M2, M4 preservados para vetores arbitrarios
    w = np.array([3.0, -5.0])
    assert np.allclose(op_abs(-2.0 * 3.0, w), op_abs(-2.0, op_abs(3.0, w)))
    assert np.allclose(op_abs(1.0, w), w)
    assert np.allclose(op_abs(-4.0, u + w), op_abs(-4.0, u) + op_abs(-4.0, w))

    # Polinomios de grau exatamente 2 nao fecham na soma: (t^2 + t) + (-t^2 + 1) = t + 1
    p1 = np.array([0.0, 1.0, 1.0])   # 0 + t + t^2
    p2 = np.array([1.0, 0.0, -1.0])  # 1 - t^2
    s_p = p1 + p2
    assert np.allclose(s_p, [1.0, 1.0, 0.0])
    assert abs(s_p[2]) < 1e-12  # termo quadratico desaparece

    # Uniao dos eixos em R^2 falha na soma
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    e_sum = e1 + e2
    assert e_sum[0] != 0.0 and e_sum[1] != 0.0


def verify_worked_example() -> None:
    """Valida integralmente o Exemplo 4.1 (malha 3x4, RREF, N(A), C(A), b1 e b2)."""
    A = np.array([
        [1.0, 2.0, -1.0, 1.0],
        [2.0, 5.0, 1.0, 4.0],
        [-1.0, 1.0, 10.0, 5.0],
    ])
    R, pivs = rref(A)
    expected_R = np.array([
        [1.0, 0.0, -7.0, -3.0],
        [0.0, 1.0, 3.0, 2.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    assert pivs == [0, 1]
    assert np.allclose(R, expected_R)

    # Vetores especiais de N(A)
    s1 = np.array([7.0, -3.0, 1.0, 0.0])
    s2 = np.array([3.0, -2.0, 0.0, 1.0])
    assert np.allclose(A @ s1, np.zeros(3))
    assert np.allclose(A @ s2, np.zeros(3))

    # Restricao cartesiana 7*b1 - 3*b2 + b3 = 0 satisfeita por todas as colunas de A
    normal = np.array([7.0, -3.0, 1.0])
    assert np.allclose(normal @ A, np.zeros(4))

    # Teste de b1 = [2, 3, -5]^T em C(A) e solucao geral
    b1 = np.array([2.0, 3.0, -5.0])
    assert abs(float(normal @ b1)) < 1e-12
    R_b1, pivs_b1 = rref(np.column_stack([A, b1]))
    assert pivs_b1 == [0, 1]
    assert np.allclose(R_b1[:, -1], [4.0, -1.0, 0.0])

    xp = np.array([4.0, -1.0, 0.0, 0.0])
    assert np.allclose(A @ xp, b1)
    for s, t in [(1.0, 0.0), (0.0, 1.0), (2.0, -5.0), (-3.5, 4.25)]:
        assert np.allclose(A @ (xp + s * s1 + t * s2), b1)

    # Passo faded: b2 = [1, 2, 0]^T fora de C(A), ajuste b3 = -1
    b2 = np.array([1.0, 2.0, 0.0])
    assert abs(float(normal @ b2) - 1.0) < 1e-12
    _, pivs_b2 = rref(np.column_stack([A, b2]))
    assert 4 in pivs_b2  # sistema impossivel

    b2_adj = np.array([1.0, 2.0, -1.0])
    assert abs(float(normal @ b2_adj)) < 1e-12
    xp2 = np.array([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(A @ xp2, b2_adj)


def verify_checkpoint_compatibilidade() -> float:
    """Valida o checkpoint 2 (B 3x3 com L3 = 2*L1 + L2, k = 5) e seus traps."""
    B = np.array([
        [1.0, 2.0, 3.0],
        [0.0, 1.0, 2.0],
        [2.0, 5.0, 8.0],
    ])
    assert np.allclose(B[2], 2.0 * B[0] + B[1])

    b1_val, b2_val = 3.0, -1.0
    k_expected = 2.0 * b1_val + b2_val
    assert abs(k_expected - 5.0) < 1e-12

    b_vec = np.array([b1_val, b2_val, k_expected])
    _, pivs = rref(np.column_stack([B, b_vec]))
    assert 3 not in pivs
    assert np.allclose(5.0 * B[:, 0] - 1.0 * B[:, 1], b_vec)

    # Traps:
    # Trap 1: erro de sinal em b2 -> 2*3 + 1 = 7
    assert abs((2.0 * 3.0 + 1.0) - 7.0) < 1e-12
    # Trap 2: sinal invertido em k -> -5
    assert abs(-k_expected - (-5.0)) < 1e-12
    # Trap 3: L1 + L2 em vez de 2*L1 + L2 -> 3 + (-1) = 2? Nao: espera, conferir!
    # 1*b1 + b2 = 3 - 1 = 2; no trap usamos 1? Vamos ajustar trap 3!
    # Espera: 2*b1 + b2 com b1=3, b2=-1 -> se usar b1 + 2*b2 = 3 + 2*(-1) = 1!
    assert abs((1.0 * b1_val + 2.0 * b2_val) - 1.0) < 1e-12

    return k_expected


def verify_ex_01() -> None:
    """Valida os quatro subconjuntos do Exercicio 1."""
    # (a) W1: x - 3y + 2z = 0
    u1 = np.array([3.0, 1.0, 0.0])
    v1 = np.array([-2.0, 0.0, 1.0])
    n1 = np.array([1.0, -3.0, 2.0])
    assert abs(float(n1 @ u1)) < 1e-12
    assert abs(float(n1 @ v1)) < 1e-12
    assert abs(float(n1 @ (2.5 * u1 - 4.0 * v1))) < 1e-12

    # (b) W2: cone x^2 + y^2 = z^2 falha na soma
    u2 = np.array([1.0, 0.0, 1.0])
    v2 = np.array([0.0, 1.0, 1.0])
    assert abs(u2[0] ** 2 + u2[1] ** 2 - u2[2] ** 2) < 1e-12
    assert abs(v2[0] ** 2 + v2[1] ** 2 - v2[2] ** 2) < 1e-12
    s2 = u2 + v2
    assert abs((s2[0] ** 2 + s2[1] ** 2) - 2.0) < 1e-12
    assert abs(s2[2] ** 2 - 4.0) < 1e-12

    # (c) W3: p(1)=0 e p'(0)=0 em P3(R), coeficientes [a0, a1, a2, a3]
    p = np.array([-1.0, 0.0, 1.0, 0.0])  # t^2 - 1
    q = np.array([-1.0, 0.0, 0.0, 1.0])  # t^3 - 1
    r = 3.0 * p - 2.0 * q
    assert abs(np.sum(r)) < 1e-12  # r(1) = 0
    assert abs(r[1]) < 1e-12       # r'(0) = 0

    # (d) W4: p(0)=2 nao contem 0 e falha na soma
    assert 0.0 != 2.0 and (2.0 + 2.0) != 2.0


def verify_ex_02() -> float:
    """Valida o Exercicio 2 (malha 3x4, RREF, N(A), beta=6 e traps)."""
    A = np.array([
        [1.0, -1.0, 2.0, 3.0],
        [2.0, -2.0, 5.0, 8.0],
        [1.0, -1.0, 4.0, 7.0],
    ])
    R, pivs = rref(A)
    expected_R = np.array([
        [1.0, -1.0, 0.0, -1.0],
        [0.0, 0.0, 1.0, 2.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    assert pivs == [0, 2]
    assert np.allclose(R, expected_R)

    s1 = np.array([1.0, 1.0, 0.0, 0.0])
    s2 = np.array([1.0, 0.0, -2.0, 1.0])
    assert np.allclose(A @ s1, np.zeros(3))
    assert np.allclose(A @ s2, np.zeros(3))

    # Relacao de linhas: 3*L1 - 2*L2 + L3 = 0
    normal = np.array([3.0, -2.0, 1.0])
    assert np.allclose(normal @ A, np.zeros(4))

    beta = -(3.0 * 4.0 - 2.0 * 9.0)
    assert abs(beta - 6.0) < 1e-12

    b = np.array([4.0, 9.0, beta])
    R_aug, pivs_aug = rref(np.column_stack([A, b]))
    assert pivs_aug == [0, 2]
    assert np.allclose(R_aug[:, -1], [2.0, 1.0, 0.0])

    xp = np.array([2.0, 0.0, 1.0, 0.0])
    assert np.allclose(A @ xp, b)
    assert np.allclose(A @ (xp + 3.0 * s1 - 2.0 * s2), b)

    # Traps:
    assert abs(-beta - (-6.0)) < 1e-12                  # erro de sinal
    assert abs((4.0 + 1.0) - 5.0) < 1e-12               # subtrair 1*L2 em vez de 2*L2
    assert abs((2.0 * 1.0) - 2.0) < 1e-12               # esquecer de subtrair b1=4

    return float(beta)


def verify_ex_03() -> None:
    """Valida o Exercicio 3 (simetricas/antissimetricas, singulares, par/impar)."""
    # (a) e (d) Decomposicao A = S + K
    A = np.array([[2.0, 5.0], [-1.0, 4.0]])
    S = 0.5 * (A + A.T)
    K = 0.5 * (A - A.T)
    assert np.allclose(S, [[2.0, 2.0], [2.0, 4.0]])
    assert np.allclose(K, [[0.0, 3.0], [-3.0, 0.0]])
    assert np.allclose(S, S.T)
    assert np.allclose(K, -K.T)
    assert np.allclose(S + K, A)

    # (b) Soma de duas singulares pode ser invertivel
    M1 = np.diag([1.0, 0.0, 0.0])
    M2 = np.diag([0.0, 1.0, 1.0])
    assert abs(np.linalg.det(M1)) < 1e-12
    assert abs(np.linalg.det(M2)) < 1e-12
    assert np.allclose(M1 + M2, np.eye(3))
    assert abs(np.linalg.det(M1 + M2) - 1.0) < 1e-12

    # (c) e^t = cosh(t) + sinh(t) em [-1, 1]
    t = np.linspace(-1.0, 1.0, 41)
    f_even = 0.5 * (np.exp(t) + np.exp(-t))
    f_odd = 0.5 * (np.exp(t) - np.exp(-t))
    assert np.allclose(f_even, np.cosh(t))
    assert np.allclose(f_odd, np.sinh(t))
    assert np.allclose(f_even + f_odd, np.exp(t))
    assert np.allclose(f_even[::-1], f_even)
    assert np.allclose(f_odd[::-1], -f_odd)


def verify_ex_04() -> None:
    """Valida o Exercicio 4 (uniao de 3 subespacos em R^2 e espaco (0, +inf))."""
    # (a) Tres retas proprias em R^2 nao cobrem u + t*v para t=1,2,3
    # W1 = span(1,0), W2 = span(0,1), W3 = span(1,1)
    u = np.array([1.0, 0.0])   # em W1 \ (W2 U W3)
    v = np.array([1.0, 2.0])   # fora de W1
    in_union = []
    for t in [1.0, 2.0, 3.0]:
        w = u + t * v
        in_w1 = abs(w[1]) < 1e-12
        in_w2 = abs(w[0]) < 1e-12
        in_w3 = abs(w[0] - w[1]) < 1e-12
        in_union.append(in_w1 or in_w2 or in_w3)
    assert not all(in_union)

    # (b) Espaco vetorial V = (0, +inf) com x (+) y = x*y e c (.) x = x^c
    def add_v(x: float, y: float) -> float:
        return x * y

    def mul_v(c: float, x: float) -> float:
        return x**c

    x, y, z = 2.5, 4.0, 0.75
    a, b = -1.5, 3.2
    zero_v = 1.0
    assert abs(add_v(x, zero_v) - x) < 1e-12
    assert abs(add_v(x, 1.0 / x) - zero_v) < 1e-12
    assert abs(mul_v(0.0, x) - zero_v) < 1e-12
    assert abs(mul_v(-1.0, x) - 1.0 / x) < 1e-12
    assert abs(mul_v(a * b, x) - mul_v(a, mul_v(b, x))) < 1e-10
    assert abs(mul_v(1.0, x) - x) < 1e-12
    assert abs(mul_v(a + b, x) - add_v(mul_v(a, x), mul_v(b, x))) < 1e-10
    assert abs(mul_v(a, add_v(x, y)) - add_v(mul_v(a, x), mul_v(a, y))) < 1e-10
    assert abs(add_v(add_v(x, y), z) - add_v(x, add_v(y, z))) < 1e-12


def verify_ex_05() -> float:
    """Valida o Exercicio 5 (inclusoes AB, contraexemplo C(LU)!=C(U), gamma=5 e traps)."""
    # (b) Contraexemplo 2x2: C(LU) != C(U)
    L2 = np.array([[1.0, 0.0], [1.0, 1.0]])
    U2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    LU2 = L2 @ U2
    assert np.allclose(LU2, [[1.0, 0.0], [1.0, 0.0]])
    # [1, 0]^T esta em C(U2), mas nao em C(LU2)
    _, p_u = rref(np.column_stack([U2, [1.0, 0.0]]))
    _, p_lu = rref(np.column_stack([LU2, [1.0, 0.0]]))
    assert 2 not in p_u and 2 in p_lu

    # (c) A = LU (3x4)
    L = np.array([
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [-1.0, 3.0, 1.0],
    ])
    U = np.array([
        [1.0, -2.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, -3.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    A = L @ U
    expected_A = np.array([
        [1.0, -2.0, 0.0, 1.0],
        [2.0, -4.0, 1.0, -1.0],
        [-1.0, 2.0, 3.0, -10.0],
    ])
    assert np.allclose(A, expected_A)

    # Geradores de N(A) = N(U)
    s1 = np.array([2.0, 1.0, 0.0, 0.0])
    s2 = np.array([-1.0, 0.0, 3.0, 1.0])
    assert np.allclose(U @ s1, np.zeros(3))
    assert np.allclose(U @ s2, np.zeros(3))
    assert np.allclose(A @ s1, np.zeros(3))
    assert np.allclose(A @ s2, np.zeros(3))

    # Compatibilidade via Ly = b e y3 = 0
    y1 = 1.0
    y2 = 4.0 - 2.0 * y1
    gamma = -y1 + 3.0 * y2
    assert abs(y2 - 2.0) < 1e-12
    assert abs(gamma - 5.0) < 1e-12

    b = np.array([1.0, 4.0, gamma])
    y = np.linalg.solve(L, b)
    assert np.allclose(y, [1.0, 2.0, 0.0])

    xp = np.array([1.0, 0.0, 2.0, 0.0])
    assert np.allclose(U @ xp, y)
    assert np.allclose(A @ xp, b)

    # Traps:
    # Trap 1: impor b3 = 0 -> gamma = 0
    _, p_trap0 = rref(np.column_stack([A, [1.0, 4.0, 0.0]]))
    assert 4 in p_trap0
    # Trap 2: usar b2 = 4 em vez de y2 = 2 -> -1 + 3*4 = 11
    assert abs((-1.0 + 3.0 * 4.0) - 11.0) < 1e-12
    # Trap 3: sinal errado em -y1 -> +1 + 3*2 = 7
    assert abs((1.0 + 3.0 * 2.0) - 7.0) < 1e-12

    return float(gamma)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de cap04.yaml contra ESTANTE_NUMERIC_CHECKS_JSON (dict ou list)."""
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
    verify_section_1_and_2_counterexamples()
    verify_worked_example()
    chk_k = verify_checkpoint_compatibilidade()
    verify_ex_01()
    ex02_beta = verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    ex05_gamma = verify_ex_05()

    validate_env_numeric_checks({
        "cap04-chk-compatibilidade-parametro": chk_k,
        "cap04-ex-02": ex02_beta,
        "cap04-ex-05": ex05_gamma,
    })
    print("cap04_verify.py: todas as verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
