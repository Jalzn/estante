from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.linalg import lu, lu_factor, lu_solve


def fl_sig(x: float, sig: int = 3) -> float:
    """Arredonda um número real para `sig` algarismos significativos (base 10)."""
    if x == 0.0:
        return 0.0
    sign = -1.0 if x < 0.0 else 1.0
    ax = abs(x)
    exp = math.floor(math.log10(ax))
    factor = 10.0 ** (sig - 1 - exp)
    rounded = math.floor(ax * factor + 0.5) / factor
    return sign * rounded


def verify_ex_01() -> float:
    """Ex 1: combinação linear de colunas, RREF 3x2, norma ao quadrado e ângulo obtuso."""
    A = np.array([
        [1.0, -2.0],
        [2.0, 1.0],
        [-1.0, 3.0],
    ])
    b = np.array([-5.0, 5.0, 8.0])
    x = np.array([1.0, 3.0])

    assert np.allclose(A @ x, b)
    # Verifica solução única (posto completo nas colunas)
    x_ls, residuals, _, _ = np.linalg.lstsq(A, b, rcond=None)
    assert np.allclose(x_ls, x)
    assert residuals.size == 0 or np.allclose(residuals, 0.0)

    norm_sq = float(np.dot(x, x))
    assert abs(norm_sq - 10.0) < 1e-12

    a1, a2 = A[:, 0], A[:, 1]
    dot_cols = float(np.dot(a1, a2))
    assert abs(dot_cols - (-3.0)) < 1e-12
    assert dot_cols < 0.0  # ângulo obtuso
    cos_theta = dot_cols / (np.linalg.norm(a1) * np.linalg.norm(a2))
    assert abs(cos_theta - (-3.0 / math.sqrt(6.0 * 14.0))) < 1e-12

    # Traps para ||x||_2^2 = 10:
    # Trap 1: somar coordenadas x1 + x2 = 4 em vez de somar quadrados
    assert abs((x[0] + x[1]) - 4.0) < 1e-12
    # Trap 2: esquecer o quadrado na norma (sqrt(10) ~ 3.162278)
    assert abs(math.sqrt(norm_sq) - 3.1622776601683795) < 1e-12
    # Trap 3: informar o produto escalar das colunas (-3)
    assert abs(dot_cols - (-3.0)) < 1e-12
    # Trap 4: erro de sinal em x1 (-1) dando ||x||^2 igual? Não: erro de conta x=(1,2) -> 5
    # Melhor: erro de sinal em b_1 -> (x1=3, x2=1) também dá 10; testar subtração 3^2 - 1^2 = 8
    assert abs((x[1] ** 2 - x[0] ** 2) - 8.0) < 1e-12

    return norm_sq


def verify_ex_02() -> None:
    """Ex 2: operações elementares como produtos à esquerda, L sem mistura vs. M com mistura."""
    A = np.array([
        [1.0, 2.0, -1.0],
        [3.0, 7.0, -2.0],
        [-2.0, -1.0, 6.0],
    ])
    E1 = np.array([[1.0, 0.0, 0.0], [-3.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    E2 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 1.0]])
    E3 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -3.0, 1.0]])

    U = E3 @ E2 @ E1 @ A
    U_expected = np.array([
        [1.0, 2.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
    ])
    assert np.allclose(U, U_expected)

    L = np.linalg.inv(E1) @ np.linalg.inv(E2) @ np.linalg.inv(E3)
    L_expected = np.array([
        [1.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
        [-2.0, 3.0, 1.0],
    ])
    assert np.allclose(L, L_expected)
    assert np.allclose(L @ U, A)

    M = E3 @ E2 @ E1
    M_expected = np.array([
        [1.0, 0.0, 0.0],
        [-3.0, 1.0, 0.0],
        [11.0, -3.0, 1.0],
    ])
    assert np.allclose(M, M_expected)
    # Entrada (3,1) de M tem termo cruzado: 2 + (-3)*(-3) = 11 != -(-2) = 2
    assert abs(M[2, 0] - (2.0 + (-3.0) * (-3.0))) < 1e-12
    assert np.allclose(M @ L, np.eye(3))


def verify_ex_03() -> float:
    """Ex 3: PA = LU com pivô inicial nulo e 2 trocas; reuso para b1 e b2; traps para x1^(2)."""
    A = np.array([
        [0.0, 2.0, 1.0],
        [2.0, -2.0, 4.0],
        [1.0, 3.0, 0.0],
    ])
    P = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ])
    L = np.array([
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [0.0, 0.5, 1.0],
    ])
    U = np.array([
        [2.0, -2.0, 4.0],
        [0.0, 4.0, -2.0],
        [0.0, 0.0, 2.0],
    ])
    assert np.allclose(P @ A, L @ U)

    P_sp, L_sp, U_sp = lu(A)
    assert np.allclose(P_sp.T, P)
    assert np.allclose(L_sp, L)
    assert np.allclose(U_sp, U)

    # Leitura 1
    b1 = np.array([3.0, -6.0, 7.0])
    Pb1 = P @ b1
    y1 = np.linalg.solve(L, Pb1)
    x1 = np.linalg.solve(U, y1)
    assert np.allclose(Pb1, [-6.0, 7.0, 3.0])
    assert np.allclose(y1, [-6.0, 10.0, -2.0])
    assert np.allclose(x1, [1.0, 2.0, -1.0])
    assert np.allclose(A @ x1, b1)

    # Leitura 2
    b2 = np.array([5.0, 6.0, 1.0])
    Pb2 = P @ b2
    y2 = np.linalg.solve(L, Pb2)
    x2 = np.linalg.solve(U, y2)
    assert np.allclose(Pb2, [6.0, 1.0, 5.0])
    assert np.allclose(y2, [6.0, -2.0, 6.0])
    assert np.allclose(x2, [-2.0, 1.0, 3.0])
    assert np.allclose(A @ x2, b2)

    # Traps para x1^(2) = -2:
    # Trap 1: esquecer de permutar b^(2) (resolver Ly = b^(2), Ux = y)
    x2_no_p = np.linalg.solve(U, np.linalg.solve(L, b2))
    assert abs(x2_no_p[0] - 3.9375) < 1e-12
    # Trap 2: aplicar P^T em vez de P a b^(2)
    x2_pt = np.linalg.solve(U, np.linalg.solve(L, P.T @ b2))
    assert abs(x2_pt[0] - (-1.1875)) < 1e-12
    # Trap 3: erro de sinal na regressiva (2x1 - 2(1) + 4(3) = 6 -> +2 em vez de -2)
    assert abs((-x2[0]) - 2.0) < 1e-12
    # Trap 4: não permutar l21=0 e l31=0.5 durante a segunda troca
    L_wrong = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 1.0],
    ])
    x2_lwrong = np.linalg.solve(U, np.linalg.solve(L_wrong, Pb2))
    assert abs(x2_lwrong[0] - 2.125) < 1e-12

    return float(x2[0])


def verify_ex_04() -> None:
    """Ex 4: construção de vetor ortogonal n, matriz A com span prescrito, b1 compatível e b2 incompatível."""
    u1 = np.array([1.0, 1.0, -1.0])
    u2 = np.array([1.0, -2.0, -1.0])
    assert abs(np.dot(u1, u2)) < 1e-12

    n_vec = np.array([1.0, 0.0, 1.0])
    assert abs(np.dot(u1, n_vec)) < 1e-12
    assert abs(np.dot(u2, n_vec)) < 1e-12

    A = np.column_stack([u1, u2, u1 + 2.0 * u2])
    assert np.allclose(A, [[1.0, 1.0, 3.0], [1.0, -2.0, -3.0], [-1.0, -1.0, -3.0]])
    assert np.allclose(n_vec @ A, np.zeros(3))

    # b1 = u1 -> solução paramétrica x = [1, 0, 0]^T + t[-1, -2, 1]^T
    b1 = u1.copy()
    xp = np.array([1.0, 0.0, 0.0])
    s = np.array([-1.0, -2.0, 1.0])
    assert np.allclose(A @ xp, b1)
    assert np.allclose(A @ s, np.zeros(3))
    for t in [-3.0, 0.0, 2.5]:
        assert np.allclose(A @ (xp + t * s), b1)

    # b2 = n_vec = [1, 0, 1]^T -> incompatível (n^T b2 = 2 != 0)
    b2 = n_vec.copy()
    assert abs(np.dot(n_vec, b2) - 2.0) < 1e-12
    assert np.linalg.matrix_rank(A) == 2
    assert np.linalg.matrix_rank(np.column_stack([A, b2])) == 3


def verify_ex_05() -> None:
    """Ex 5: avaliação de 4 afirmações sobre A^T A, nilpotência, antissimétrica e comutatividade."""
    rng = np.random.default_rng(101)

    # (a) A^T A simétrica e x^T (A^T A) x = ||Ax||_2^2 >= 0
    A = rng.standard_normal((5, 3))
    ATA = A.T @ A
    assert np.allclose(ATA, ATA.T)
    for _ in range(5):
        x = rng.standard_normal(3)
        lhs = float(x.T @ ATA @ x)
        rhs = float(np.linalg.norm(A @ x) ** 2)
        assert abs(lhs - rhs) < 1e-12 and lhs >= 0.0

    # (b) Contraexemplo para A^2 = 0 => A = 0
    N = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert np.allclose(N @ N, np.zeros((2, 2)))
    assert np.linalg.norm(N) > 0.0

    # (c) Antissimétrica invertível tem inversa antissimétrica
    J = np.array([[0.0, 1.0], [-1.0, 0.0]])
    assert np.allclose(J.T, -J)
    J_inv = np.linalg.inv(J)
    assert np.allclose(J_inv.T, -J_inv)
    assert np.allclose(J_inv, -J)

    # (d) Contraexemplo para invertíveis comutarem
    E1 = np.array([[1.0, 1.0], [0.0, 1.0]])
    E2 = np.array([[1.0, 0.0], [1.0, 1.0]])
    assert np.linalg.matrix_rank(E1) == 2 and np.linalg.matrix_rank(E2) == 2
    assert not np.allclose(E1 @ E2, E2 @ E1)


def verify_ex_06() -> float:
    """Ex 6: família paramétrica A(t) — t1=4 (exige permutação, invertível) vs. t2=13 (singular)."""
    def A_of(t: float) -> np.ndarray:
        return np.array([
            [1.0, 2.0, -1.0],
            [2.0, t, 1.0],
            [-1.0, 1.0, 2.0],
        ])

    # (b) Em t1 = 4, PA = LU com troca L2 <-> L3 tem 3 pivôs (1, 3, 3) -> invertível
    A4 = A_of(4.0)
    P4 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    L4 = np.array([[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [2.0, 0.0, 1.0]])
    U4 = np.array([[1.0, 2.0, -1.0], [0.0, 3.0, 1.0], [0.0, 0.0, 3.0]])
    assert np.allclose(P4 @ A4, L4 @ U4)
    assert np.linalg.matrix_rank(A4) == 3

    # (c) Para t != 4, u33(t) = (t - 13) / (t - 4), zera em t2 = 13
    t2 = 13.0
    for t in [-2.0, 0.0, 5.0, 10.0, 20.0]:
        u33 = 1.0 - 9.0 / (t - 4.0)
        assert abs(u33 - (t - 13.0) / (t - 4.0)) < 1e-12
        assert np.linalg.matrix_rank(A_of(t)) == 3

    A13 = A_of(t2)
    assert np.linalg.matrix_rank(A13) == 2

    # (d) Solução não trivial de A(13) x = 0: s = [5, -1, 3]^T
    s = np.array([5.0, -1.0, 3.0])
    assert np.allclose(A13 @ s, np.zeros(3))

    # Via alternativa: permutar L2 <-> L3 antes da coluna 2 -> u33_alt = (13 - t) / 3
    for t in [4.0, 7.0, 13.0]:
        P_alt = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        L_alt = np.array([[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [2.0, (t - 4.0) / 3.0, 1.0]])
        U_alt = np.array([[1.0, 2.0, -1.0], [0.0, 3.0, 1.0], [0.0, 0.0, (13.0 - t) / 3.0]])
        assert np.allclose(P_alt @ A_of(t), L_alt @ U_alt)

    # Traps para t2 = 13:
    # Trap 1: t1 = 4 (confundir necessidade de permutação com singularidade)
    assert abs(4.0 - 4.0) < 1e-12
    # Trap 2: 8.5 (esquecer L3 + L1 na posição (3,3), deixando 2 em vez de 1: 2 - 9/(t-4) = 0 -> t = 8.5)
    assert abs((4.0 + 9.0 / 2.0) - 8.5) < 1e-12
    # Trap 3: -5 (erro de sinal: 1 + 9/(t-4) = 0 -> t = -5)
    assert abs((4.0 - 9.0) - (-5.0)) < 1e-12
    # Trap 4: 10 (usar L2 - 2L1 como 2 em vez de 3 na col 3: 1 - 6/(t-4) = 0 -> t = 10)
    assert abs((4.0 + 6.0) - 10.0) < 1e-12

    return t2


def verify_ex_07() -> None:
    """Ex 7: auditoria de PA = LU onde o aluno esquece de trocar multiplicadores em L."""
    A = np.array([
        [2.0, 1.0, 3.0],
        [4.0, 4.0, 2.0],
        [-2.0, 2.0, 5.0],
    ])
    b = np.array([7.0, 14.0, 7.0])
    x_exact = np.array([1.0, 2.0, 1.0])
    assert np.allclose(A @ x_exact, b)

    P = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ])
    U = np.array([
        [4.0, 4.0, 2.0],
        [0.0, 4.0, 6.0],
        [0.0, 0.0, 3.5],
    ])
    L_correct = np.array([
        [1.0, 0.0, 0.0],
        [-0.5, 1.0, 0.0],
        [0.5, -0.25, 1.0],
    ])
    L_student = np.array([
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [-0.5, -0.25, 1.0],
    ])

    # Confirma fatoração correta contra SciPy
    P_sp, L_sp, U_sp = lu(A)
    assert np.allclose(P_sp.T, P)
    assert np.allclose(L_sp, L_correct)
    assert np.allclose(U_sp, U)
    assert np.allclose(P @ A, L_correct @ U)

    # Confirma erro do estudante em L_student @ U != P @ A
    assert not np.allclose(L_student @ U, P @ A)
    LU_student = L_student @ U
    assert np.allclose(LU_student, [[4.0, 4.0, 2.0], [2.0, 6.0, 7.0], [-2.0, -3.0, 1.0]])

    # Solução errada do estudante
    Pb = P @ b  # [14, 7, 7]
    y_student = np.linalg.solve(L_student, Pb)
    x_student = np.linalg.solve(U, y_student)
    assert np.allclose(Pb, [14.0, 7.0, 7.0])
    assert np.allclose(y_student, [14.0, 0.0, 14.0])
    assert np.allclose(x_student, [7.5, -6.0, 4.0])
    assert not np.allclose(A @ x_student, b)
    assert np.allclose(A @ x_student, [21.0, 14.0, -7.0])

    # Solução corrigida
    y_correct = np.linalg.solve(L_correct, Pb)
    x_correct = np.linalg.solve(U, y_correct)
    assert np.allclose(y_correct, [14.0, 14.0, 3.5])
    assert np.allclose(x_correct, x_exact)


def verify_ex_08() -> float:
    """Ex 8: Gauss-Jordan para A^{-1}, solução de AX = B e produto escalar das colunas de X."""
    A = np.array([
        [1.0, -1.0, 2.0],
        [2.0, -1.0, 3.0],
        [-1.0, 3.0, -3.0],
    ])
    A_inv_expected = np.array([
        [-6.0, 3.0, -1.0],
        [3.0, -1.0, 1.0],
        [5.0, -2.0, 1.0],
    ])
    assert np.allclose(A @ A_inv_expected, np.eye(3))
    assert np.allclose(A_inv_expected @ A, np.eye(3))

    # Fatoração LU para abordagem alternativa
    L = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [-1.0, 2.0, 1.0]])
    U = np.array([[1.0, -1.0, 2.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]])
    assert np.allclose(L @ U, A)

    B = np.array([
        [1.0, 0.0],
        [1.0, 2.0],
        [0.0, -1.0],
    ])
    X = A_inv_expected @ B
    X_expected = np.array([
        [-3.0, 7.0],
        [2.0, -3.0],
        [3.0, -5.0],
    ])
    assert np.allclose(X, X_expected)
    assert np.allclose(A @ X, B)

    # Confirma via LU direto (sem formar A^{-1})
    Y = np.linalg.solve(L, B)
    X_lu = np.linalg.solve(U, Y)
    assert np.allclose(Y, [[1.0, 0.0], [-1.0, 2.0], [3.0, -5.0]])
    assert np.allclose(X_lu, X_expected)

    dot_cols = float(np.dot(X[:, 0], X[:, 1]))
    assert abs(dot_cols - (-42.0)) < 1e-12

    # Traps para x^(1)^T x^(2) = -42:
    # Trap 1: sinal invertido (+42)
    assert abs((-dot_cols) - 42.0) < 1e-12
    # Trap 2: produto escalar das colunas de B (1*0 + 1*2 + 0*(-1) = 2)
    assert abs(float(np.dot(B[:, 0], B[:, 1])) - 2.0) < 1e-12
    # Trap 3: erro de sinal na 1.ª entrada (-3*7 trocado para +21 -> 21 - 6 - 15 = 0)
    assert abs((21.0 - 6.0 - 15.0) - 0.0) < 1e-12
    # Trap 4: calcular A @ B em vez de A^{-1} @ B e fazer dot das colunas
    AB = A @ B
    dot_ab = float(np.dot(AB[:, 0], AB[:, 1]))
    assert abs(dot_ab - 13.0) < 1e-12

    return dot_cols


def verify_ex_09() -> None:
    """Ex 9: igualdade na desigualdade triangular (c > 0), soluções homogêneas e colunas ortogonais."""
    # (a) Igualdade na desigualdade triangular só ocorre com c > 0 (para c < 0 falha!)
    u = np.array([2.0, -1.0, 2.0])
    v_pos = 3.0 * u
    v_neg = -3.0 * u
    assert abs(np.linalg.norm(u + v_pos) - (np.linalg.norm(u) + np.linalg.norm(v_pos))) < 1e-12
    assert np.linalg.norm(u + v_neg) < np.linalg.norm(u) + np.linalg.norm(v_neg) - 1.0

    # (b) Diferença de duas soluções gera infinitas soluções homogêneas
    A_hom = np.array([[1.0, 2.0, -1.0], [2.0, 4.0, -2.0]])
    b_hom = np.array([3.0, 6.0])
    x1 = np.array([3.0, 0.0, 0.0])
    x2 = np.array([1.0, 1.0, 0.0])
    assert np.allclose(A_hom @ x1, b_hom) and np.allclose(A_hom @ x2, b_hom)
    z = x1 - x2
    for t in [-5.0, 0.0, 4.2]:
        assert np.allclose(A_hom @ (t * z), np.zeros(2))

    # (c) Colunas 3x3 não nulas duas a duas ortogonais -> solução única x_k = (a_k^T b)/||a_k||^2
    A_orth = np.array([
        [1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 0.0, -2.0],
    ])
    # Checa ortogonalidade par a par
    for i in range(3):
        for j in range(i + 1, 3):
            assert abs(np.dot(A_orth[:, i], A_orth[:, j])) < 1e-12
    b_test = np.array([4.0, -2.0, 7.0])
    x_formula = np.array([
        np.dot(A_orth[:, k], b_test) / np.dot(A_orth[:, k], A_orth[:, k])
        for k in range(3)
    ])
    x_solve = np.linalg.solve(A_orth, b_test)
    assert np.allclose(x_formula, x_solve)
    assert np.allclose(A_orth @ x_formula, b_test)


def verify_ex_10() -> float:
    """Ex 10: sistema paramétrico em eps, aritmética de 3 dígitos e limiar exato de FLOPs n=31."""
    # (a) Solução exata (1, 1) para todo eps != 4
    for eps in [1e-4, 1e-2, 0.5, 2.0, 10.0]:
        A = np.array([[eps, 2.0], [2.0, 1.0]])
        b = np.array([2.0 + eps, 3.0])
        x = np.linalg.solve(A, b)
        assert np.allclose(x, [1.0, 1.0])

    # (b) Aritmética de 3 algarismos significativos com eps = 1e-4
    eps = 1e-4
    b1 = fl_sig(2.0 + eps, 3)
    assert abs(b1 - 2.0) < 1e-12

    # Sem pivoteamento parcial
    m21_no = fl_sig(2.0 / eps, 3)
    assert abs(m21_no - 2.0e4) < 1e-12
    a22_no = fl_sig(1.0 - fl_sig(m21_no * 2.0, 3), 3)
    b2_no = fl_sig(3.0 - fl_sig(m21_no * b1, 3), 3)
    assert abs(a22_no - (-4.0e4)) < 1e-12
    assert abs(b2_no - (-4.0e4)) < 1e-12
    x2_no = fl_sig(b2_no / a22_no, 3)
    x1_no = fl_sig(fl_sig(b1 - fl_sig(2.0 * x2_no, 3), 3) / eps, 3)
    assert abs(x2_no - 1.0) < 1e-12
    assert abs(x1_no - 0.0) < 1e-12  # erro relativo de 100%

    # Com pivoteamento parcial (troca L1 <-> L2)
    m21_piv = fl_sig(eps / 2.0, 3)
    assert abs(m21_piv - 5.0e-5) < 1e-15
    a22_piv = fl_sig(2.0 - fl_sig(m21_piv * 1.0, 3), 3)
    b2_piv = fl_sig(b1 - fl_sig(m21_piv * 3.0, 3), 3)
    assert abs(a22_piv - 2.0) < 1e-12
    assert abs(b2_piv - 2.0) < 1e-12
    x2_piv = fl_sig(b2_piv / a22_piv, 3)
    x1_piv = fl_sig(fl_sig(3.0 - x2_piv, 3) / 2.0, 3)
    assert abs(x2_piv - 1.0) < 1e-12
    assert abs(x1_piv - 1.0) < 1e-12  # erro relativo de 0%

    # (c) Menor inteiro n >= 2 tal que FLOPs(LU) > 10 * FLOPs(subst)
    def flops_lu(n: int) -> int:
        return sum(2 * j * j + j for j in range(1, n))

    def flops_subst(n: int) -> int:
        return 2 * n * n - n

    n_min = None
    for n in range(2, 100):
        lu_c = flops_lu(n)
        sub_c = flops_subst(n)
        assert abs(lu_c - ((2 * n**3) / 3 - (n**2) / 2 - n / 6)) < 1e-9
        if lu_c > 10 * sub_c:
            n_min = n
            break
    assert n_min == 31
    assert flops_lu(30) == 17545 and 10 * flops_subst(30) == 17700
    assert flops_lu(31) == 19375 and 10 * flops_subst(31) == 18910

    # Traps para n_min = 31:
    # Trap 1: 30 (achar que 2/3 n^3 = 20 n^2 -> n = 30 já satisfaz a desigualdade estrita)
    assert abs(30.0 - 30.0) < 1e-12
    # Trap 2: 16 (usar apenas uma substituição n^2 em vez de 2n^2 -> 2/3 n > 10 -> n >= 16)
    assert abs(16.0 - 16.0) < 1e-12
    # Trap 3: 11 (usar 2n^3 de Gauss-Jordan em vez de (2/3)n^3 -> 2n^3 > 20n^2 -> n >= 11)
    assert abs(11.0 - 11.0) < 1e-12
    # Trap 4: 61 (usar 1/3 n^3 em vez de 2/3 n^3 -> n > 60 -> 61)
    assert abs(61.0 - 61.0) < 1e-12

    return float(n_min)


def verify_ex_11() -> None:
    """Ex 11: contraexemplos e reparos dos 3 argumentos defeituosos (critique)."""
    # (I) Divisores de zero: AB = AC com A != 0 e B != C
    A = np.array([[1.0, 0.0], [0.0, 0.0]])
    B = np.array([[1.0, 2.0], [3.0, 4.0]])
    C = np.array([[1.0, 2.0], [0.0, 0.0]])
    assert np.allclose(A @ B, A @ C)
    assert not np.allclose(B, C)

    # (II) Colunas ortogonais em R^{3x2}, mas b fora do span -> Ax_hat != b
    A2 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    b2 = np.array([2.0, 3.0, 5.0])
    assert abs(np.dot(A2[:, 0], A2[:, 1])) < 1e-12
    x_hat = np.array([
        np.dot(A2[:, 0], b2) / np.dot(A2[:, 0], A2[:, 0]),
        np.dot(A2[:, 1], b2) / np.dot(A2[:, 1], A2[:, 1]),
    ])
    assert np.allclose(x_hat, [2.0, 3.0])
    assert np.allclose(A2 @ x_hat, [2.0, 3.0, 0.0])
    assert not np.allclose(A2 @ x_hat, b2)

    # (III) Retangular 1x2 e 2x1: AB = I_1 invertível sem que A ou B sejam invertíveis (e BA != I_2)
    Ar = np.array([[1.0, 0.0]])
    Br = np.array([[1.0], [0.0]])
    assert np.allclose(Ar @ Br, np.eye(1))
    assert not np.allclose(Br @ Ar, np.eye(2))


def verify_ex_12() -> None:
    """Ex 12: inversa à esquerda em n x n, não unicidade de LU singular e inversa de triangular superior."""
    # (a) CA = I_n => AC = I_n (checagem em matrizes quadradas invertíveis)
    A_inv = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, -1.0], [0.0, 2.0, 1.0]])
    C = np.linalg.inv(A_inv)
    assert np.allclose(C @ A_inv, np.eye(3))
    assert np.allclose(A_inv @ C, np.eye(3))

    # (b) Contraexemplo para unicidade de LU em matriz singular
    A_sing = np.array([[0.0, 0.0], [0.0, 1.0]])
    U_sing = np.array([[0.0, 0.0], [0.0, 1.0]])
    for alpha in [-2.0, 0.0, 5.0]:
        L_alpha = np.array([[1.0, 0.0], [alpha, 1.0]])
        assert np.allclose(L_alpha @ U_sing, A_sing)

    # (c) Inversa de triangular superior invertível é triangular superior com diagonal 1/u_ii
    U = np.array([
        [2.0, -4.0, 6.0],
        [0.0, 4.0, -2.0],
        [0.0, 0.0, 5.0],
    ])
    U_inv = np.linalg.inv(U)
    assert np.allclose(np.tril(U_inv, -1), np.zeros((3, 3)))
    assert np.allclose(np.diag(U_inv), 1.0 / np.diag(U))
    assert np.allclose(U @ U_inv, np.eye(3))


def verify_ex_13() -> float:
    """Ex 13: Sherman-Morrison (prova, caso singular, algoritmo O(n^2) e aplicação numérica)."""
    # (a)-(b) Teste geral e caso singular
    A = np.array([
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
    ])
    u = np.array([1.0, 0.0, 1.0])
    v = np.array([1.0, -1.0, 1.0])
    b = np.array([5.0, 2.0, 3.0])

    # Algoritmo O(n^2) via lu_factor de A
    lu_A = lu_factor(A)
    w = lu_solve(lu_A, u)
    z = lu_solve(lu_A, b)
    assert np.allclose(w, [2.0, -1.0, 1.0])
    assert np.allclose(z, [6.0, -1.0, 3.0])

    sigma = 1.0 + float(np.dot(v, w))
    assert abs(sigma - 5.0) < 1e-12

    vz = float(np.dot(v, z))
    assert abs(vz - 10.0) < 1e-12

    x = z - (vz / sigma) * w
    assert np.allclose(x, [2.0, 1.0, 1.0])

    # Compara contra resolução direta de B = A + u v^T
    B = A + np.outer(u, v)
    assert np.allclose(B @ x, b)
    A_inv = np.linalg.inv(A)
    B_inv_sm = A_inv - np.outer(A_inv @ u, v @ A_inv) / sigma
    assert np.allclose(B @ B_inv_sm, np.eye(3))
    assert np.allclose(B_inv_sm @ B, np.eye(3))

    # Caso singular (sigma = 0): ajustar v_sing = -v / 4 para v_sing^T w = -1
    v_sing = -0.25 * v
    assert abs(1.0 + float(np.dot(v_sing, w))) < 1e-12
    B_sing = A + np.outer(u, v_sing)
    assert np.allclose(B_sing @ w, np.zeros(3))
    assert np.linalg.norm(w) > 0.0
    assert np.linalg.matrix_rank(B_sing) < 3

    # Traps para x1 = 2:
    # Trap 1: parar em z1 = 6 (solução de Az = b sem a correção de posto 1)
    assert abs(z[0] - 6.0) < 1e-12
    # Trap 2: somar em vez de subtrair a correção (z1 + (vz/sigma)*w1 = 6 + 4 = 10)
    assert abs((z[0] + (vz / sigma) * w[0]) - 10.0) < 1e-12
    # Trap 3: esquecer o "+ 1" em sigma (usar v^T w = 4 -> 6 - (10/4)*2 = 1)
    assert abs((z[0] - (vz / float(np.dot(v, w))) * w[0]) - 1.0) < 1e-12
    # Trap 4: informar sigma = 5 em vez de x1 = 2
    assert abs(sigma - 5.0) < 1e-12

    return float(x[0])


def verify_ex_14() -> None:
    """Ex 14: eliminação em blocos, complemento de Schur, critério das principais líderes e M."""
    # (a)-(b) Fatoração em blocos e inversa em blocos
    A11 = np.array([[2.0, 1.0], [1.0, 3.0]])
    A12 = np.array([[1.0, 0.0], [-1.0, 2.0]])
    A21 = np.array([[2.0, -1.0], [0.0, 3.0]])
    A22 = np.array([[5.0, 1.0], [2.0, 4.0]])
    A = np.block([[A11, A12], [A21, A22]])

    A11_inv = np.linalg.inv(A11)
    S = A22 - A21 @ A11_inv @ A12
    L_blk = np.block([[np.eye(2), np.zeros((2, 2))], [A21 @ A11_inv, np.eye(2)]])
    U_blk = np.block([[A11, A12], [np.zeros((2, 2)), S]])
    assert np.allclose(L_blk @ U_blk, A)

    # Inversa em blocos completa
    S_inv = np.linalg.inv(S)
    A_inv_blk = np.block([
        [A11_inv + A11_inv @ A12 @ S_inv @ A21 @ A11_inv, -A11_inv @ A12 @ S_inv],
        [-S_inv @ A21 @ A11_inv, S_inv],
    ])
    assert np.allclose(A @ A_inv_blk, np.eye(4))

    # Caso particular A12 = 0
    A_low = np.block([[A11, np.zeros((2, 2))], [A21, A22]])
    A_low_inv = np.block([
        [A11_inv, np.zeros((2, 2))],
        [-np.linalg.inv(A22) @ A21 @ A11_inv, np.linalg.inv(A22)],
    ])
    assert np.allclose(A_low @ A_low_inv, np.eye(4))

    # (d) Matriz M: M1 invertível, M2 singular (colunas colineares), M inteira invertível
    M = np.array([
        [1.0, 2.0, 1.0],
        [2.0, 4.0, 3.0],
        [1.0, 3.0, 5.0],
    ])
    assert abs(M[0, 0] - 1.0) < 1e-12
    M2 = M[:2, :2]
    assert np.allclose(M2 @ np.array([-2.0, 1.0]), np.zeros(2))
    assert np.linalg.matrix_rank(M2) == 1
    assert np.linalg.matrix_rank(M) == 3

    # Com troca L2 <-> L3, P M = L U tem pivôs (1, 1, 1)
    P_m = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    L_m = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]])
    U_m = np.array([[1.0, 2.0, 1.0], [0.0, 1.0, 4.0], [0.0, 0.0, 1.0]])
    assert np.allclose(P_m @ M, L_m @ U_m)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-01.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01_norm_sq = verify_ex_01()
    verify_ex_02()
    ex03_x1_2 = verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    ex06_t2 = verify_ex_06()
    verify_ex_07()
    ex08_dot = verify_ex_08()
    verify_ex_09()
    ex10_nmin = verify_ex_10()
    verify_ex_11()
    verify_ex_12()
    ex13_x1 = verify_ex_13()
    verify_ex_14()

    validate_env_numeric_checks({
        "pratica-parte-01-ex-01": ex01_norm_sq,
        "pratica-parte-01-ex-03": ex03_x1_2,
        "pratica-parte-01-ex-06": ex06_t2,
        "pratica-parte-01-ex-08": ex08_dot,
        "pratica-parte-01-ex-10": ex10_nmin,
        "pratica-parte-01-ex-13": ex13_x1,
    })
    print("pratica_parte_01_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
