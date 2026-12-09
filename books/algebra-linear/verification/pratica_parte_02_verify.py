from __future__ import annotations

import json
import os
import numpy as np


def verify_ex_01() -> float:
    """Ex 1: subespaço W = {p in P_3 : p(1) = p(-1) = 0}, base B_W e coordenadas de r(t)."""
    # Sistema homogêneo para p(t) = a0 + a1 t + a2 t^2 + a3 t^3 em W:
    # p(1) = a0 + a1 + a2 + a3 = 0 e p(-1) = a0 - a1 + a2 - a3 = 0
    M = np.array([
        [1.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
    ])
    assert np.linalg.matrix_rank(M) == 2

    # Base B_W = (q1, q2) com q1(t) = t^2 - 1 e q2(t) = t^3 - t^2 - t + 1
    q1 = np.array([-1.0, 0.0, 1.0, 0.0])
    q2 = np.array([1.0, -1.0, -1.0, 1.0])
    B_W = np.column_stack([q1, q2])
    assert np.allclose(M @ B_W, np.zeros((2, 2)))
    assert np.linalg.matrix_rank(B_W) == 2

    # Polinômio r(t) = 2t^3 + 3t^2 - 2t - 3 em coordenadas (1, t, t^2, t^3)
    r = np.array([-3.0, -2.0, 3.0, 2.0])
    assert np.allclose(M @ r, np.zeros(2))  # r(1) = 0 e r(-1) = 0

    coords, residuals, _, _ = np.linalg.lstsq(B_W, r, rcond=None)
    assert np.allclose(coords, [5.0, 2.0])
    assert np.allclose(B_W @ coords, r)
    assert residuals.size == 0 or np.allclose(residuals, 0.0)

    c1, c2 = float(coords[0]), float(coords[1])
    assert abs(c1 - 5.0) < 1e-12
    assert abs(c2 - 2.0) < 1e-12

    # Conferência pontual em t = 2: r(2) = 16 + 12 - 4 - 3 = 21; 5(3) + 2(3) = 21
    r_at_2 = 2 * 8 + 3 * 4 - 2 * 2 - 3
    comb_at_2 = c1 * (4 - 1) + c2 * (8 - 4 - 2 + 1)
    assert r_at_2 == 21 and abs(comb_at_2 - 21.0) < 1e-12

    # Traps para c1 = 5:
    # Trap 1: 3 (ler diretamente o coeficiente de t^2 em r(t) sem descontar -c2)
    assert abs(r[2] - 3.0) < 1e-12
    # Trap 2: 1 (erro de sinal: c1 + c2 = 3 -> c1 = 1)
    assert abs((r[2] - c2) - 1.0) < 1e-12
    # Trap 3: 2 (informar c2 em vez de c1)
    assert abs(c2 - 2.0) < 1e-12
    # Trap 4: -3 (ler o termo constante de r(t))
    assert abs(r[0] - (-3.0)) < 1e-12

    return c1


def verify_ex_02() -> None:
    """Ex 2: matriz canônica de T: R^4 -> R^3, [A|I_3] -> [R|E], 4 subespaços e A = C R0."""
    A = np.array([
        [1.0, 2.0, -1.0, 3.0],
        [2.0, 4.0, -1.0, 5.0],
        [-1.0, -2.0, 2.0, -4.0],
    ])
    E = np.array([
        [-1.0, 1.0, 0.0],
        [-2.0, 1.0, 0.0],
        [3.0, -1.0, 1.0],
    ])
    R = np.array([
        [1.0, 2.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, -1.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    assert np.linalg.matrix_rank(E) == 3
    assert np.allclose(E @ A, R)

    # Quatro bases
    C = A[:, [0, 2]]  # colunas pivô 1 e 3 de A
    R0 = R[:2, :]     # linhas não nulas de R
    N_A = np.array([
        [-2.0, -2.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ])
    y1 = E[2, :]  # [3, -1, 1]

    assert np.linalg.matrix_rank(A) == 2
    assert np.linalg.matrix_rank(C) == 2
    assert np.linalg.matrix_rank(R0) == 2
    assert np.linalg.matrix_rank(N_A) == 2
    assert np.allclose(A @ N_A, np.zeros((3, 2)))
    assert np.allclose(R0 @ N_A, np.zeros((2, 2)))
    assert np.allclose(y1 @ A, np.zeros(4))
    assert np.allclose(y1 @ C, np.zeros(2))
    assert np.allclose(C @ R0, A)

    # Confere que colunas pivô de R não pertencem a C(A)
    assert abs(float(np.dot(y1, R[:, 0]))) > 1e-9  # 3 != 0
    assert abs(float(np.dot(y1, R[:, 2]))) > 1e-9  # -1 != 0


def verify_ex_03() -> float:
    """Ex 3: família paramétrica A(lambda) 3x4, queda de posto em lambda0 = 3 e mu = 7."""
    def A_of(lam: float) -> np.ndarray:
        return np.array([
            [1.0, 2.0, 1.0, 3.0],
            [2.0, 4.0, 3.0, 8.0],
            [1.0, 2.0, lam, 7.0],
        ])

    # Para lambda != 3: posto 3, nulidade 1, nulidade à esquerda 0
    s1 = np.array([-2.0, 1.0, 0.0, 0.0])
    for lam in [-2.0, 0.0, 1.0, 2.0, 5.0]:
        Al = A_of(lam)
        assert np.linalg.matrix_rank(Al) == 3
        assert np.allclose(Al @ s1, np.zeros(3))

    # Em lambda0 = 3: posto cai para 2
    lam0 = 3.0
    A3 = A_of(lam0)
    assert np.linalg.matrix_rank(A3) == 2

    # Base de N(A(3)): s1 = [-2, 1, 0, 0]^T e s2 = [-1, 0, -2, 1]^T
    s2 = np.array([-1.0, 0.0, -2.0, 1.0])
    N_A3 = np.column_stack([s1, s2])
    assert np.linalg.matrix_rank(N_A3) == 2
    assert np.allclose(A3 @ N_A3, np.zeros((3, 2)))

    # Gerador de N(A(3)^T): y = [3, -2, 1]^T (3 L1 - 2 L2 + L3 = 0)
    y = np.array([3.0, -2.0, 1.0])
    assert np.allclose(y @ A3, np.zeros(4))

    # Compatibilidade de b = [1, 5, mu]^T em C(A(3)) -> 3(1) - 2(5) + mu = 0 -> mu = 7
    mu = 7.0
    b = np.array([1.0, 5.0, mu])
    assert abs(float(np.dot(y, b))) < 1e-12
    assert np.linalg.matrix_rank(np.column_stack([A3, b])) == 2
    # Combinação explícita das colunas pivô 1 e 3: -2 a1 + 3 a3 = [1, 5, 7]^T
    assert np.allclose(-2.0 * A3[:, 0] + 3.0 * A3[:, 2], b)

    # Traps para mu = 7:
    # Trap 1: 3 (informar lambda0 = 3 em vez de mu)
    assert abs(lam0 - 3.0) < 1e-12
    # Trap 2: -7 (erro de sinal ao isolar mu)
    assert abs((-mu) - (-7.0)) < 1e-12
    # Trap 3: 9 (2*b2 - b1 = 9: erro de sinal em L1 em L3 + L1 - 2L2 = 0, ou L3 - L1 - 2(L2 - L1))
    assert abs((2.0 * b[1] - b[0]) - 9.0) < 1e-12
    # Trap 4: 11 (b1 + 2*b2 = 11: ignorar a eliminação prévia L2 <- L2 - 2L1, aplicando L3 - L1 - 2L2 = 0)
    assert abs((b[0] + 2.0 * b[1]) - 11.0) < 1e-12

    return mu


def verify_ex_04() -> None:
    """Ex 4: avaliação de 4 afirmações sobre subespaços, interseção, união e LI."""
    # (i) W1 <= W2 com dim W1 == dim W2 => W1 = W2 (verificado por projeção/base em R^3)
    B_plane = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    B_sub = np.array([[1.0, 1.0], [1.0, -1.0], [2.0, 0.0]])
    assert np.linalg.matrix_rank(B_plane) == 2
    assert np.linalg.matrix_rank(np.hstack([B_plane, B_sub])) == 2

    # (ii) Contraexemplo em R^2: eixos U = span(e1), W = span(e2) têm U cap W = {0}, mas e1+e2 fora de U cup W
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    s = e1 + e2
    assert s[0] != 0.0 and s[1] != 0.0

    # (iii) Contraexemplo para distributividade U cap (W1 + W2) = (U cap W1) + (U cap W2) em R^2
    # W1 = span(e1), W2 = span(e2), U = span([1, 1]^T)
    u = np.array([1.0, 1.0])
    # W1 + W2 = R^2 => U cap (W1 + W2) = U (dim 1)
    assert np.linalg.matrix_rank(np.column_stack([e1, e2])) == 2
    # U cap W1 = {0} e U cap W2 = {0} pois u e e1 (e u e e2) são LI
    assert np.linalg.matrix_rank(np.column_stack([u, e1])) == 2
    assert np.linalg.matrix_rank(np.column_stack([u, e2])) == 2

    # (iv) Contraexemplo mínimo em R^1: S1 = {1} LI, S2 = {2} LI, disjuntos, mas união é LD (2*1 - 1*2 = 0)
    U_r1 = np.array([[1.0, 2.0]])
    assert np.linalg.matrix_rank(U_r1[:, :1]) == 1
    assert np.linalg.matrix_rank(U_r1[:, 1:]) == 1
    assert np.linalg.matrix_rank(U_r1) == 1 < 2
    assert abs(float((U_r1 @ np.array([2.0, -1.0])).item())) < 1e-12


def verify_ex_05() -> float:
    """Ex 5: construção única de T: P_2 -> R^2 em base não canônica e avaliação T(3 + 4t - 2t^2)."""
    # Base B = (1, 1 + t, 1 + t + t^2) na canônica E_P = (1, t, t^2)
    P = np.array([
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
    ])
    P_inv = np.array([
        [1.0, -1.0, 0.0],
        [0.0, 1.0, -1.0],
        [0.0, 0.0, 1.0],
    ])
    assert np.allclose(P @ P_inv, np.eye(3))

    T_B = np.array([
        [1.0, 3.0, 2.0],
        [-1.0, 1.0, 4.0],
    ])
    T_E = T_B @ P_inv
    T_E_expected = np.array([
        [1.0, 2.0, -1.0],
        [-1.0, 2.0, 3.0],
    ])
    assert np.allclose(T_E, T_E_expected)
    assert np.linalg.matrix_rank(T_E) == 2

    # Núcleo ker(T) = span{4 - t + 2t^2}
    k_vec = np.array([4.0, -1.0, 2.0])
    assert np.allclose(T_E @ k_vec, np.zeros(2))

    # Avaliação em q(t) = 3 + 4t - 2t^2
    q_E = np.array([3.0, 4.0, -2.0])
    q_B = P_inv @ q_E
    assert np.allclose(q_B, [-1.0, 6.0, -2.0])
    y = T_E @ q_E
    assert np.allclose(y, [13.0, -1.0])
    assert np.allclose(T_B @ q_B, y)

    y1 = float(y[0])
    assert abs(y1 - 13.0) < 1e-12

    # Traps para y1 = 13:
    # Trap 1: 11 (aplicar [T]_{E2 <- B} diretamente sobre [q]_{E_P} sem mudar de base)
    assert abs(float((T_B @ q_E)[0]) - 11.0) < 1e-12
    # Trap 2: 7 (multiplicar por P em vez de P^{-1})
    assert abs(float((T_B @ P @ q_E)[0]) - 7.0) < 1e-12
    # Trap 3: 9 (erro de sinal na 3.ª coluna de T_E: +1 em vez de -1)
    assert abs((3.0 * 1.0 + 4.0 * 2.0 + (-2.0) * 1.0) - 9.0) < 1e-12
    # Trap 4: -1 (informar y2 em vez de y1)
    assert abs(float(y[1]) - (-1.0)) < 1e-12

    return y1


def verify_ex_06() -> None:
    """Ex 6: auditoria de solução com U = C(A), W = N(B) em R^4, interseção não trivial e posto(BA) = 1."""
    A = np.array([
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [1.0, -1.0],
    ])
    B = np.array([
        [1.0, -1.0, 1.0, 0.0],
        [0.0, 1.0, -1.0, 1.0],
    ])
    assert np.linalg.matrix_rank(A) == 2
    assert np.linalg.matrix_rank(B) == 2

    # Passo 1 (correto): base de W = N(B)
    w1 = np.array([0.0, 1.0, 1.0, 0.0])
    w2 = np.array([1.0, 1.0, 0.0, -1.0])
    W_basis = np.column_stack([w1, w2])
    assert np.linalg.matrix_rank(W_basis) == 2
    assert np.allclose(B @ W_basis, np.zeros((2, 2)))

    # Produto BA tem posto 1 (não 2!)
    BA = B @ A
    assert np.allclose(BA, [[0.0, 0.0], [2.0, -1.0]])
    assert np.linalg.matrix_rank(BA) == 1

    # Interseção U cap W gerada por A [1, 2]^T = [1, 3, 2, -1]^T
    z = A @ np.array([1.0, 2.0])
    assert np.allclose(z, [1.0, 3.0, 2.0, -1.0])
    assert np.allclose(B @ z, np.zeros(2))
    # z = 2 w1 + w2
    assert np.allclose(2.0 * w1 + w2, z)

    # Soma U + W tem dimensão 2 + 2 - 1 = 3 < 4
    UW = np.column_stack([A, W_basis])
    assert np.linalg.matrix_rank(UW) == 3
    # Base de U + W: (a1, a2, w1) tem posto 3
    assert np.linalg.matrix_rank(np.column_stack([A, w1])) == 3


def verify_ex_07() -> float:
    """Ex 7: família A(alpha) = P diag(1, 1, alpha) P^{-1}, projeção oblíqua, reflexão e A(2)^6 x."""
    P = np.array([
        [1.0, 1.0, 1.0],
        [1.0, 2.0, 1.0],
        [0.0, 1.0, 1.0],
    ])
    P_inv = np.array([
        [1.0, 0.0, -1.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 1.0],
    ])
    assert np.allclose(P @ P_inv, np.eye(3))

    def A_of(alpha: float) -> np.ndarray:
        return P @ np.diag([1.0, 1.0, alpha]) @ P_inv

    # (a) Projeção oblíqua alpha = 0
    A0 = A_of(0.0)
    assert np.allclose(A0, [[0.0, 1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, 1.0, 0.0]])
    assert np.allclose(A0 @ A0, A0)
    assert not np.allclose(A0, A0.T)  # oblíqua (não simétrica)
    assert np.linalg.matrix_rank(A0) == 2
    assert np.allclose(A0 @ P[:, 0], P[:, 0])
    assert np.allclose(A0 @ P[:, 1], P[:, 1])
    assert np.allclose(A0 @ P[:, 2], np.zeros(3))

    # (b) Reflexão oblíqua alpha = -1
    Am1 = A_of(-1.0)
    assert np.allclose(Am1, [[-1.0, 2.0, -2.0], [-2.0, 3.0, -2.0], [-2.0, 2.0, -1.0]])
    assert np.allclose(Am1 @ Am1, np.eye(3))
    assert np.linalg.matrix_rank(Am1) == 3
    assert abs(np.trace(Am1) - 1.0) < 1e-12

    # (c) Isomorfismo <=> alpha != 0
    for alpha in [-3.0, 0.5, 2.0]:
        assert np.linalg.matrix_rank(A_of(alpha)) == 3

    # (d) A(2)^6 x para x = [2, 1, 3]^T
    A2 = A_of(2.0)
    assert np.allclose(A2, [[2.0, -1.0, 1.0], [1.0, 0.0, 1.0], [1.0, -1.0, 2.0]])
    x = np.array([2.0, 1.0, 3.0])
    x_B = P_inv @ x
    assert np.allclose(x_B, [-1.0, -1.0, 4.0])
    y_via_B = P @ (np.diag([1.0, 1.0, 2.0 ** 6]) @ x_B)
    y_direct = np.linalg.matrix_power(A2, 6) @ x
    assert np.allclose(y_via_B, [254.0, 253.0, 255.0])
    assert np.allclose(y_via_B, y_direct)

    y1 = float(y_via_B[0])
    assert abs(y1 - 254.0) < 1e-12

    # Traps para (A(2)^6 x)_1 = 254:
    # Trap 1: 256 (descartar componentes de v1 e v2, ficando só com 4 * 2^6)
    assert abs((4.0 * 64.0) - 256.0) < 1e-12
    # Trap 2: 126 (usar 2^5 = 32 em vez de 2^6 = 64)
    assert abs(float((P @ (np.diag([1.0, 1.0, 32.0]) @ x_B))[0]) - 126.0) < 1e-12
    # Trap 3: -250 (trocar a ordem para P^{-1} D^6 P x)
    assert abs(float((P_inv @ (np.diag([1.0, 1.0, 64.0]) @ (P @ x)))[0]) - (-250.0)) < 1e-12
    # Trap 4: 64 (informar apenas 2^6 sem aplicar P e P^{-1} a x)
    assert abs((2.0 ** 6) - 64.0) < 1e-12

    return y1


def verify_ex_08() -> None:
    """Ex 8: avaliação de 4 afirmações sobre posto 1, injetividade em S o T, semelhança e posto(A+B)."""
    # (i) Matriz de posto 1 = u v^T
    u = np.array([2.0, -1.0, 3.0])
    v = np.array([1.0, -2.0, 4.0, 0.0])
    M1 = np.outer(u, v)
    assert np.linalg.matrix_rank(M1) == 1

    # (ii) Contraexemplo: S o T = I_1 injetiva, T injetiva, mas S não injetiva
    T_mat = np.array([[1.0], [0.0]])
    S_mat = np.array([[1.0, 0.0]])
    assert np.allclose(S_mat @ T_mat, np.eye(1))
    assert np.linalg.matrix_rank(T_mat) == 1
    assert np.allclose(S_mat @ np.array([0.0, 1.0]), np.zeros(1))

    # (iii) Contraexemplo: semelhantes com N(A) != N(B) e C(A) != C(B)
    A = np.array([[1.0, 0.0], [0.0, 0.0]])
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    B = np.linalg.inv(P) @ A @ P
    assert np.allclose(B, [[0.0, 0.0], [0.0, 1.0]])
    assert np.allclose(A @ np.array([0.0, 1.0]), np.zeros(2))
    assert not np.allclose(B @ np.array([0.0, 1.0]), np.zeros(2))

    # (iv) Subaditividade do posto: posto(A + B) <= posto(A) + posto(B)
    rng = np.random.default_rng(202)
    for _ in range(10):
        X = rng.standard_normal((5, 2)) @ rng.standard_normal((2, 4))
        Y = rng.standard_normal((5, 1)) @ rng.standard_normal((1, 4))
        assert np.linalg.matrix_rank(X + Y) <= np.linalg.matrix_rank(X) + np.linalg.matrix_rank(Y)


def verify_ex_09() -> None:
    """Ex 9: construção de A 3x4 com N(A) e C(A) prescritos, inviabilidade em R^3 e C(M) = N(M)."""
    # (a) N(A) = span{[1,-2,1,0]^T, [0,1,1,-1]^T}, C(A) = span{[1,1,2]^T, [1,-1,0]^T}
    N_target = np.array([
        [1.0, 0.0],
        [-2.0, 1.0],
        [1.0, 1.0],
        [0.0, -1.0],
    ])
    C_target = np.array([
        [1.0, 1.0],
        [1.0, -1.0],
        [2.0, 0.0],
    ])
    R0 = np.array([
        [2.0, 1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0, 1.0],
    ])
    assert np.allclose(R0 @ N_target, np.zeros((2, 2)))
    assert np.linalg.matrix_rank(R0) == 2

    A = C_target @ R0
    A_expected = np.array([
        [1.0, 1.0, 1.0, 2.0],
        [3.0, 1.0, -1.0, 0.0],
        [4.0, 2.0, 0.0, 2.0],
    ])
    assert np.allclose(A, A_expected)
    assert np.linalg.matrix_rank(A) == 2
    assert np.allclose(A @ N_target, np.zeros((3, 2)))
    assert np.linalg.matrix_rank(np.hstack([A, C_target])) == 2

    # (b) N(A^T) gerado por y = [1, 1, -1]^T
    y = np.array([1.0, 1.0, -1.0])
    assert np.allclose(y @ A, np.zeros(4))
    assert np.allclose(y @ C_target, np.zeros(2))

    # (c) Inviabilidade: produto escalar entre [1,1,0]^T e [1,0,1]^T vale 1 != 0
    assert abs(float(np.dot([1.0, 1.0, 0.0], [1.0, 0.0, 1.0])) - 1.0) < 1e-12

    # (d) Em 4x4, M = [[0, I2], [0, 0]] satisfaz C(M) = N(M) = span{e1, e2}
    M4 = np.block([
        [np.zeros((2, 2)), np.eye(2)],
        [np.zeros((2, 2)), np.zeros((2, 2))],
    ])
    assert np.linalg.matrix_rank(M4) == 2
    assert np.allclose(M4 @ M4, np.zeros((4, 4)))


def verify_ex_10() -> None:
    """Ex 10: diagnóstico de três demonstrações defeituosas (dim infinita, PAP^{-1}, preservação de LI)."""
    # Demo I: deslocamento T(p)(t) = t p(t) em polinômios (truncado em grau 4 para checar injetividade)
    # Em dimensão infinita, 1 não está na imagem (termo constante sempre 0)
    S_shift = np.zeros((5, 4))
    for j in range(4):
        S_shift[j + 1, j] = 1.0
    assert np.linalg.matrix_rank(S_shift) == 4  # injetiva em cada P_k -> P_{k+1}
    assert np.allclose(S_shift[0, :], np.zeros(4))  # 1 fora da imagem

    # Demo II: A = [[4, -2], [1, 1]], B' = ([2,1]^T, [1,1]^T)
    A = np.array([[4.0, -2.0], [1.0, 1.0]])
    P = np.array([[2.0, 1.0], [1.0, 1.0]])
    P_inv = np.array([[1.0, -1.0], [-1.0, 2.0]])
    assert np.allclose(P @ P_inv, np.eye(2))

    T_correct = P_inv @ A @ P
    T_wrong = P @ A @ P_inv
    assert np.allclose(T_correct, [[3.0, 0.0], [0.0, 2.0]])
    assert np.allclose(T_wrong, [[12.0, -15.0], [6.0, -7.0]])
    # Mesmo traço e posto!
    assert abs(np.trace(T_wrong) - np.trace(A)) < 1e-12
    assert np.linalg.matrix_rank(T_wrong) == np.linalg.matrix_rank(A) == 2
    # Mas ação em v1 = P e1 contradiz T_wrong e1
    assert np.allclose(A @ P[:, 0], 3.0 * P[:, 0])
    assert not np.allclose(T_wrong @ np.array([1.0, 0.0]), np.array([3.0, 0.0]))

    # Demo III: projeção T(x, y) = (x, 0) destrói LI
    Proj = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.linalg.matrix_rank(Proj @ np.eye(2)) == 1 < 2


def verify_ex_11() -> float:
    """Ex 11: operador de diferenças finitas Delta em P_3, base de Newton N e soma discreta q(4) = 44."""
    # Matriz de Delta na base canônica E = (1, t, t^2, t^3)
    M = np.array([
        [0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 2.0, 3.0],
        [0.0, 0.0, 0.0, 3.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    # Confirma ação em 1, t, t^2, t^3 por avaliação em t = 2
    for deg in range(4):
        for t in [-1.0, 0.0, 2.0, 3.0]:
            exact = (t + 1.0) ** deg - t ** deg
            col = M[:, deg]
            poly_val = sum(col[k] * (t ** k) for k in range(4))
            assert abs(exact - poly_val) < 1e-12

    # Cadeia de núcleos: dim ker(M^k) = k para k = 1, 2, 3, 4
    M2 = M @ M
    M3 = M2 @ M
    M4 = M3 @ M
    assert np.linalg.matrix_rank(M) == 3
    assert np.linalg.matrix_rank(M2) == 2
    assert np.linalg.matrix_rank(M3) == 1
    assert np.allclose(M4, np.zeros((4, 4)))

    # Base de Newton N = (1, t, t(t-1), t(t-1)(t-2))
    P = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, -1.0, 2.0],
        [0.0, 0.0, 1.0, -3.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    P_inv = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    assert np.allclose(P @ P_inv, np.eye(4))

    D_N = P_inv @ M @ P
    D_deriv = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 3.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    assert np.allclose(D_N, D_deriv)

    # (d) Resolver Delta q = 3t^2 - t + 2 com q(0) = 0
    f_E = np.array([2.0, -1.0, 3.0, 0.0])
    f_N = P_inv @ f_E
    assert np.allclose(f_N, [2.0, 2.0, 3.0, 0.0])

    q_N = np.array([0.0, f_N[0] / 1.0, f_N[1] / 2.0, f_N[2] / 3.0])
    assert np.allclose(q_N, [0.0, 2.0, 1.0, 1.0])
    assert np.allclose(D_N @ q_N, f_N)

    q_E = P @ q_N
    assert np.allclose(q_E, [0.0, 3.0, -2.0, 1.0])  # q(t) = t^3 - 2t^2 + 3t
    assert np.allclose(M @ q_E, f_E)

    # Avaliação em t = 4 e conferência pela soma telescópica sum_{k=0}^{3} f(k)
    q4 = float(sum(q_E[k] * (4.0 ** k) for k in range(4)))
    telescopic = sum(3 * k * k - k + 2 for k in range(4))
    assert abs(q4 - 44.0) < 1e-12
    assert telescopic == 44

    # Traps para q(4) = 44:
    # Trap 1: 64 (usar antiderivada contínua t^3 - t^2/2 + 2t em t = 4)
    q_cont_4 = 4.0 ** 3 - 0.5 * (4.0 ** 2) + 2.0 * 4.0
    assert abs(q_cont_4 - 64.0) < 1e-12
    # Trap 2: 46 (avaliar o próprio f(4) = 3(16) - 4 + 2 em vez de q(4))
    f4 = 3 * 16 - 4 + 2
    assert f4 == 46
    # Trap 3: 90 (somar até k = 4 em vez de k = 3)
    assert telescopic + f4 == 90
    # Trap 4: 26 (usar coeficientes de f_E diretamente na base N sem multiplicar por P^{-1})
    q_wrong_N = np.array([0.0, f_E[0] / 1.0, f_E[1] / 2.0, f_E[2] / 3.0])
    q_wrong_E = P @ q_wrong_N
    q_wrong_4 = float(sum(q_wrong_E[k] * (4.0 ** k) for k in range(4)))
    assert abs(q_wrong_4 - 26.0) < 1e-12

    return q4


def verify_ex_12() -> None:
    """Ex 12: operadores idempotentes (T^2 = T), posto = traço, soma A+B e não unicidade pela imagem."""
    # (i)-(ii) Exemplo concreto não simétrico 3x3 de posto 2 com A^2 = A
    P = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 1.0], [0.0, 1.0, 1.0]])
    P_inv = np.linalg.inv(P)
    A = P @ np.diag([1.0, 1.0, 0.0]) @ P_inv
    assert np.allclose(A @ A, A)
    assert np.linalg.matrix_rank(A) == 2
    assert abs(np.trace(A) - 2.0) < 1e-12

    # (iii) Duas idempotentes cuja soma é idempotente (AB + BA = 0 => AB = BA = 0 e Im(A+B) = Im(A) (+) Im(B))
    A1 = P @ np.diag([1.0, 0.0, 0.0]) @ P_inv
    B1 = P @ np.diag([0.0, 1.0, 0.0]) @ P_inv
    assert np.allclose(A1 @ B1, np.zeros((3, 3)))
    assert np.allclose(B1 @ A1, np.zeros((3, 3)))
    S1 = A1 + B1
    assert np.allclose(S1 @ S1, S1)
    assert np.allclose(S1 @ A1, A1)
    assert np.allclose(S1 @ B1, B1)
    assert np.linalg.matrix_rank(S1) == np.linalg.matrix_rank(A1) + np.linalg.matrix_rank(B1)
    assert abs(np.trace(S1) - np.linalg.matrix_rank(S1)) < 1e-12

    # (iv) Contraexemplo: mesmas imagens em R^2, operadores idempotentes distintos
    T1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    T2 = np.array([[1.0, 1.0], [0.0, 0.0]])
    assert np.allclose(T1 @ T1, T1) and np.allclose(T2 @ T2, T2)
    assert np.linalg.matrix_rank(np.hstack([T1, T2])) == 1  # mesma imagem span(e1)
    assert not np.allclose(T1, T2)


def verify_ex_13() -> float:
    """Ex 13: desigualdade de Sylvester e aplicação numérica com posto mínimo = 2."""
    # (a)-(c) Teste em matrizes aleatórias e exemplo concreto que atinge a cota inferior
    # Exemplo concreto: A 3x4 (posto 2) e B 4x3 (posto 3) -> cota = 2 + 3 - 4 = 1
    A_ex = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    B_ex = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    assert np.linalg.matrix_rank(A_ex) == 2
    assert np.linalg.matrix_rank(B_ex) == 3
    assert np.linalg.matrix_rank(A_ex @ B_ex) == 2 + 3 - 4 == 1

    # Caso da cascata: A 4x5 (posto 4) e B 5x4 (posto 3) -> min posto(AB) = 4 + 3 - 5 = 2
    p = 5
    rA, rB = 4, 3
    r_min = rA + rB - p
    assert r_min == 2

    # Realização explícita atingindo posto(AB) = 2 (N(A) = span(e5) contido em C(B) = span(e1, e2, e5))
    A_min = np.hstack([np.eye(4), np.zeros((4, 1))])
    B_min = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])
    assert np.linalg.matrix_rank(A_min) == 4
    assert np.linalg.matrix_rank(B_min) == 3
    assert np.linalg.matrix_rank(A_min @ B_min) == 2

    # Realização atingindo o limite superior min(4, 3) = 3 (N(A) cap C(B) = {0})
    B_max = np.vstack([np.eye(3, 4), np.zeros((2, 4))])
    assert np.linalg.matrix_rank(B_max) == 3
    assert np.linalg.matrix_rank(A_min @ B_max) == 3

    # Traps para r_min = 2:
    # Trap 1: 0 (supor que AB pode se anular mesmo com rA + rB = 7 > 5)
    assert 0 == 0
    # Trap 2: 1 (confundir dim N(A) = 1 com o posto mínimo de AB)
    assert (p - rA) == 1
    # Trap 3: 3 (informar o limite superior min(rA, rB) = 3)
    assert min(rA, rB) == 3
    # Trap 4: 4 (informar posto(A) = 4)
    assert rA == 4

    return float(r_min)


def verify_ex_14() -> None:
    """Ex 14: forma normal Q^{-1} A P = J_r, contraste com semelhança e espaço afim das inversas à direita."""
    # (b) A = [[0, 1], [0, 0]] equivalente a J_1, mas não semelhante a J_1
    A_nil = np.array([[0.0, 1.0], [0.0, 0.0]])
    J1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    Q = np.eye(2)
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(np.linalg.inv(Q) @ A_nil @ P, J1)
    assert abs(np.trace(A_nil) - 0.0) < 1e-12
    assert abs(np.trace(J1) - 1.0) < 1e-12
    assert np.allclose(A_nil @ A_nil, np.zeros((2, 2)))
    assert np.allclose(J1 @ J1, J1)

    # (c) Exemplo de inversa à esquerda (posto coluna completo) e via A^T A
    A_left = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    L_inv = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    L_star = np.linalg.inv(A_left.T @ A_left) @ A_left.T
    assert np.allclose(L_inv @ A_left, np.eye(2))
    assert np.allclose(L_star @ A_left, np.eye(2))

    # (d) A = [[1, 2, 1], [0, 1, -1]] (2x3, posto 2) e duas inversas à direita R1, R2
    A = np.array([
        [1.0, 2.0, 1.0],
        [0.0, 1.0, -1.0],
    ])
    assert np.linalg.matrix_rank(A) == 2
    n_vec = np.array([-3.0, 1.0, 1.0])
    assert np.allclose(A @ n_vec, np.zeros(2))

    R1 = np.array([
        [1.0, -2.0],
        [0.0, 1.0],
        [0.0, 0.0],
    ])
    R2 = np.array([
        [-2.0, -2.0],
        [1.0, 1.0],
        [1.0, 0.0],
    ])
    R_star = A.T @ np.linalg.inv(A @ A.T)
    assert np.allclose(A @ R1, np.eye(2))
    assert np.allclose(A @ R2, np.eye(2))
    assert np.allclose(A @ R_star, np.eye(2))
    assert np.allclose(A @ (R_star - R1), np.zeros((2, 2)))
    assert not np.allclose(R1, R2)

    # Espaço H = {H in R^{3x2} : A H = 0} tem base (H1, H2) de dimensão 2
    H1 = np.column_stack([n_vec, np.zeros(3)])
    H2 = np.column_stack([np.zeros(3), n_vec])
    assert np.allclose(A @ H1, np.zeros((2, 2)))
    assert np.allclose(A @ H2, np.zeros((2, 2)))
    assert np.allclose(R2 - R1, H1)
    # Qualquer combinação R1 + alpha H1 + beta H2 continua sendo inversa à direita
    for alpha, beta in [(-2.0, 3.0), (0.5, -1.5)]:
        assert np.allclose(A @ (R1 + alpha * H1 + beta * H2), np.eye(2))


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-02.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01_c1 = verify_ex_01()
    verify_ex_02()
    ex03_mu = verify_ex_03()
    verify_ex_04()
    ex05_y1 = verify_ex_05()
    verify_ex_06()
    ex07_y1 = verify_ex_07()
    verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    ex11_q4 = verify_ex_11()
    verify_ex_12()
    ex13_rmin = verify_ex_13()
    verify_ex_14()

    validate_env_numeric_checks({
        "pratica-parte-02-ex-01": ex01_c1,
        "pratica-parte-02-ex-03": ex03_mu,
        "pratica-parte-02-ex-05": ex05_y1,
        "pratica-parte-02-ex-07": ex07_y1,
        "pratica-parte-02-ex-11": ex11_q4,
        "pratica-parte-02-ex-13": ex13_rmin,
    })
    print("pratica_parte_02_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
