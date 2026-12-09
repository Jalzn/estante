from __future__ import annotations

import json
import math
import os
import numpy as np
from scipy.linalg import lu, schur


def verify_ex_01() -> float:
    """Ex 1: determinante via PA = LU, traço, espectro e autoespaços de A 3x3."""
    A = np.array([
        [0.0, 4.0, 2.0],
        [2.0, 3.0, 1.0],
        [2.0, -1.0, 5.0],
    ])
    # Fatoração manual PA = LU com s = 1 troca (L1 <-> L2)
    P = np.array([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    L = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, -1.0, 1.0],
    ])
    U = np.array([
        [2.0, 3.0, 1.0],
        [0.0, 4.0, 2.0],
        [0.0, 0.0, 6.0],
    ])
    assert np.allclose(P @ A, L @ U)
    det_lu = -float(np.prod(np.diag(U)))
    assert abs(det_lu - (-48.0)) < 1e-12
    assert abs(np.linalg.det(A) - det_lu) < 1e-12

    # Conferência com scipy.linalg.lu
    P_sp, L_sp, U_sp = lu(A)
    assert np.allclose(P_sp @ L_sp @ U_sp, A)

    # Soma de cada linha = 6 -> v1 = [1, 1, 1]^T com lambda1 = 6
    v1 = np.array([1.0, 1.0, 1.0])
    assert np.allclose(A @ v1, 6.0 * v1)

    # Traço = 8, det = -48 -> lambda2 + lambda3 = 2, lambda2 * lambda3 = -8
    tr_A = float(np.trace(A))
    assert abs(tr_A - 8.0) < 1e-12
    # Raízes de lambda^2 - 2 lambda - 8 = (lambda - 4)(lambda + 2) = 0
    lams = sorted([6.0, 4.0, -2.0])
    eigvals = sorted(np.linalg.eigvals(A).real.tolist())
    assert np.allclose(eigvals, lams)

    v2 = np.array([3.0, 4.0, -2.0])
    v3 = np.array([-3.0, 1.0, 1.0])
    assert np.allclose(A @ v2, 4.0 * v2)
    assert np.allclose(A @ v3, -2.0 * v3)
    assert np.linalg.matrix_rank(np.column_stack([v1, v2, v3])) == 3

    # Conferência alternativa: expansão direta de det(A - lambda I)
    for x in [-3.0, 0.0, 1.0, 5.0]:
        p_direct = float(np.linalg.det(A - x * np.eye(3)))
        p_factored = (6.0 - x) * (4.0 - x) * (-2.0 - x)
        assert abs(p_direct - p_factored) < 1e-10

    lam_min = -2.0
    # Traps para lam_min = -2:
    # Trap 1: -4 (trocar os sinais das raízes de lambda^2 - 2 lambda - 8)
    assert abs(-4.0 - (-4.0)) < 1e-12
    # Trap 2: 4 (informar o autovalor intermediário)
    assert abs(4.0 - 4.0) < 1e-12
    # Trap 3: 2 (esquecer o sinal negativo ou informar a soma lambda2 + lambda3)
    assert abs((tr_A - 6.0) - 2.0) < 1e-12
    # Trap 4: -8 (informar o produto lambda2 * lambda3 = det(A)/6)
    assert abs((det_lu / 6.0) - (-8.0)) < 1e-12

    return lam_min


def verify_ex_02() -> None:
    """Ex 2: diagonalização 2x2, contraste entre dinâmica discreta (estável) e EDO (instável)."""
    A = np.array([
        [1.8, -2.0],
        [1.0, -1.2],
    ])
    assert abs(np.trace(A) - 0.6) < 1e-12
    assert abs(np.linalg.det(A) - (-0.16)) < 1e-12

    P = np.array([
        [2.0, 1.0],
        [1.0, 1.0],
    ])
    P_inv = np.array([
        [1.0, -1.0],
        [-1.0, 2.0],
    ])
    D = np.diag([0.8, -0.2])
    assert np.allclose(P @ P_inv, np.eye(2))
    assert np.allclose(P @ D @ P_inv, A)

    # Condição inicial x0 = [5, 3]^T = 2 v1 + 1 v2
    x0 = np.array([5.0, 3.0])
    c = P_inv @ x0
    assert np.allclose(c, [2.0, 1.0])

    # Dinâmica discreta x_k = A^k x0 -> 0 (rho(A) = 0.8 < 1)
    for k in [0, 1, 2, 3, 10]:
        xk_iter = np.linalg.matrix_power(A, k) @ x0
        xk_spec = 2.0 * (0.8 ** k) * P[:, 0] + 1.0 * ((-0.2) ** k) * P[:, 1]
        assert np.allclose(xk_iter, xk_spec, atol=1e-12)
    x2 = np.array([2.0 * 0.64 * 2.0 + 0.04, 2.0 * 0.64 + 0.04])
    assert np.allclose(A @ A @ x0, x2)
    assert np.allclose(x2, [2.6, 1.32])
    assert np.linalg.norm(np.linalg.matrix_power(A, 60) @ x0) < 1e-5

    # EDO u'(t) = A u(t): u(t) = 2 e^{0.8 t} [2, 1]^T + e^{-0.2 t} [1, 1]^T
    for t in [0.0, 0.5, 2.0]:
        u_t = 2.0 * math.exp(0.8 * t) * P[:, 0] + math.exp(-0.2 * t) * P[:, 1]
        du_t = 2.0 * 0.8 * math.exp(0.8 * t) * P[:, 0] - 0.2 * math.exp(-0.2 * t) * P[:, 1]
        assert np.allclose(du_t, A @ u_t, atol=1e-12)

    # Subespaço de condições iniciais que convergem a 0 na EDO: E_{-0.2} = span{[1, 1]^T}
    u0_stable = np.array([3.0, 3.0])
    c_stable = P_inv @ u0_stable
    assert abs(c_stable[0]) < 1e-12 and abs(c_stable[1] - 3.0) < 1e-12


def verify_ex_03() -> float:
    """Ex 3: bifurcação espectral da família B(mu) = [[1, -1], [mu, 3]]."""
    def B_of(mu: float) -> np.ndarray:
        return np.array([
            [1.0, -1.0],
            [mu, 3.0],
        ])

    # det(B(mu)) = 3 + mu; tr = 4; Delta = 4(1 - mu)
    for mu in [-5.0, -3.0, 0.0, 1.0, 5.0, 13.0]:
        B = B_of(mu)
        assert abs(np.trace(B) - 4.0) < 1e-12
        assert abs(np.linalg.det(B) - (3.0 + mu)) < 1e-12

    # Singular e diagonalizável em mu0 = -3 (autovalores 4 e 0)
    B_sing = B_of(-3.0)
    assert abs(np.linalg.det(B_sing)) < 1e-12
    assert np.allclose(sorted(np.linalg.eigvals(B_sing).real), [0.0, 4.0])

    # Invertível e defeituosa em mu = 1 (lambda = 2, ma = 2, mg = 1)
    B1 = B_of(1.0)
    assert abs(np.linalg.det(B1) - 4.0) < 1e-12
    N = B1 - 2.0 * np.eye(2)
    assert np.linalg.matrix_rank(N) == 1
    assert np.allclose(N @ N, np.zeros((2, 2)))
    for k in range(1, 8):
        Bk_formula = (2.0 ** k) * np.eye(2) + k * (2.0 ** (k - 1)) * N
        assert np.allclose(np.linalg.matrix_power(B1, k), Bk_formula)

    # Complexa em mu = 13: lambda = 2 +- 2 sqrt(3) i, r = 4, phi = pi/3
    B13 = B_of(13.0)
    vals13 = np.linalg.eigvals(B13)
    expected_lams = [2.0 + 2.0j * math.sqrt(3.0), 2.0 - 2.0j * math.sqrt(3.0)]
    assert np.allclose(sorted(vals13, key=lambda z: -z.imag), expected_lams)
    r = float(abs(vals13[0]))
    assert abs(r - 4.0) < 1e-12
    assert abs(r - math.sqrt(np.linalg.det(B13))) < 1e-12
    phi = math.atan2(2.0 * math.sqrt(3.0), 2.0)
    assert abs(phi - math.pi / 3.0) < 1e-12

    # Traps para r = 4:
    # Trap 1: 16 (det(B(13)) = r^2 sem extrair raiz)
    assert abs(np.linalg.det(B13) - 16.0) < 1e-12
    # Trap 2: 2 (parte real alpha = tr/2)
    assert abs((np.trace(B13) / 2.0) - 2.0) < 1e-12
    # Trap 3: 1 (valor crítico mu_crit = 1 da bifurcação)
    assert abs(1.0 - 1.0) < 1e-12
    # Trap 4: 12 (beta^2 = 12)
    assert abs((2.0 * math.sqrt(3.0)) ** 2 - 12.0) < 1e-12

    return r


def verify_ex_04() -> None:
    """Ex 4: claim_eval sobre A^3 = A, A^2 = I_n e produto AB de diagonalizáveis."""
    # (i) A^3 = A -> espectro em {-1, 0, 1} e det in {-1, 0, 1}
    A_cube = np.array([
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 2.0],
        [0.0, 0.0, 0.0],
    ])
    assert np.allclose(A_cube @ A_cube @ A_cube, A_cube)
    vals = np.linalg.eigvals(A_cube)
    for v in vals:
        assert min(abs(v - (-1.0)), abs(v), abs(v - 1.0)) < 1e-12
    assert abs(np.linalg.det(A_cube)) < 1e-12

    # (ii) A^2 = I_n -> decomposição x = u + w em E_1 + E_{-1}, logo diagonalizável
    A_inv = np.array([
        [3.0, -4.0],
        [2.0, -3.0],
    ])
    assert np.allclose(A_inv @ A_inv, np.eye(2))
    for x in [np.array([1.0, 0.0]), np.array([2.0, 5.0]), np.array([-3.0, 7.0])]:
        u = 0.5 * (x + A_inv @ x)
        w = 0.5 * (x - A_inv @ x)
        assert np.allclose(u + w, x)
        assert np.allclose(A_inv @ u, u)
        assert np.allclose(A_inv @ w, -w)
    vals_inv, vecs_inv = np.linalg.eig(A_inv)
    assert np.linalg.matrix_rank(vecs_inv) == 2
    assert np.allclose(sorted(vals_inv.real), [-1.0, 1.0])

    # (iii) Falsa: A e B diagonalizáveis, mas AB defeituosa
    A_d = np.array([[1.0, 1.0], [0.0, -1.0]])
    B_d = np.array([[1.0, 0.0], [0.0, -1.0]])
    assert len(set(np.round(np.linalg.eigvals(A_d).real, 8))) == 2
    assert np.allclose(B_d, np.diag(np.diag(B_d)))
    AB = A_d @ B_d
    assert np.allclose(AB, np.array([[1.0, -1.0], [0.0, 1.0]]))
    assert np.linalg.matrix_rank(AB - np.eye(2)) == 1  # mg(1) = 1 < 2 = ma(1)


def verify_ex_05() -> float:
    """Ex 5: reconstrução única de A 3x3 a partir de E_3, v3 e det(A) = -9, mais A^3 e1."""
    P = np.array([
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ])
    assert abs(np.linalg.det(P) - 2.0) < 1e-12
    P_inv = 0.5 * np.array([
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0],
    ])
    assert np.allclose(P @ P_inv, np.eye(3))

    # det(A) = 3 * 3 * lam3 = -9 -> lam3 = -1
    D = np.diag([3.0, 3.0, -1.0])
    A = P @ D @ P_inv
    A_expected = np.array([
        [1.0, 2.0, -2.0],
        [0.0, 3.0, 0.0],
        [-2.0, 2.0, 1.0],
    ])
    assert np.allclose(A, A_expected)
    assert abs(np.linalg.det(A) - (-9.0)) < 1e-12
    assert abs(np.trace(A) - 5.0) < 1e-12

    # Conferência alternativa via atualização de posto 1: A = 3 I_3 - 4 v3 r3^T
    v3 = P[:, 2:3]
    r3 = P_inv[2:3, :]
    assert np.allclose(3.0 * np.eye(3) - 4.0 * (v3 @ r3), A)

    # A^3 e1 = [13, 0, -14]^T
    e1 = np.array([1.0, 0.0, 0.0])
    a3_e1 = np.linalg.matrix_power(A, 3) @ e1
    a3_e1_spec = P @ (np.diag([27.0, 27.0, -1.0]) @ (P_inv @ e1))
    assert np.allclose(a3_e1, [13.0, 0.0, -14.0])
    assert np.allclose(a3_e1_spec, a3_e1)

    ans = float(a3_e1[0])
    assert abs(ans - 13.0) < 1e-12

    # Traps para 13:
    # Trap 1: 14 (erro de sinal em (-1)^3 -> (27 + 1)/2 = 14)
    assert abs((27.0 + 1.0) / 2.0 - 14.0) < 1e-12
    # Trap 2: -14 (informar a 3.ª coordenada de A^3 e1)
    assert abs(a3_e1[2] - (-14.0)) < 1e-12
    # Trap 3: 26 (esquecer o fator 1/2 de P^{-1})
    assert abs((27.0 - 1.0) - 26.0) < 1e-12
    # Trap 4: 1 (elevar a entrada a_11 = 1 ao cubo)
    assert abs((A[0, 0] ** 3) - 1.0) < 1e-12

    return ans


def verify_ex_06() -> None:
    """Ex 6: auditoria de três argumentos falhos (troca de linhas, det(A+B), Markov não regular)."""
    # Argumento A: A = [[0, 6], [1, 1]], troca -> U = [[1, 1], [0, 6]]
    A = np.array([[0.0, 6.0], [1.0, 1.0]])
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    U = P @ A
    assert np.allclose(U, np.array([[1.0, 1.0], [0.0, 6.0]]))
    assert abs(np.linalg.det(A) - (-6.0)) < 1e-12
    assert abs(np.linalg.det(U) - 6.0) < 1e-12
    assert np.allclose(sorted(np.linalg.eigvals(A).real), [-2.0, 3.0])
    assert np.allclose(sorted(np.linalg.eigvals(U).real), [1.0, 6.0])
    # Semelhança P^{-1} A P preserva autovalores:
    assert np.allclose(sorted(np.linalg.eigvals(P @ A @ P).real), [-2.0, 3.0])

    # Argumento B: det(A) > 0 e det(B) > 0 não implica det(A + B) > 0
    A_b = np.eye(2)
    B_b = np.array([[-1.0, 1.0], [0.0, -1.0]])
    assert abs(np.linalg.det(A_b) - 1.0) < 1e-12
    assert abs(np.linalg.det(B_b) - 1.0) < 1e-12
    assert abs(np.linalg.det(A_b + B_b)) < 1e-12
    # Também com A = I_2, B = -I_2:
    assert abs(np.linalg.det(-np.eye(2)) - 1.0) < 1e-12
    assert abs(np.linalg.det(np.eye(2) + (-np.eye(2)))) < 1e-12

    # Argumento C: matrizes estocásticas não regulares falham em unicidade ou convergência
    M_id = np.eye(2)
    assert np.allclose(M_id.sum(axis=0), [1.0, 1.0])
    assert np.linalg.matrix_rank(M_id - np.eye(2)) == 0  # dim E_1 = 2 (infinitos estados estacionários)

    M_flip = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(M_flip.sum(axis=0), [1.0, 1.0])
    assert np.allclose(sorted(np.linalg.eigvals(M_flip).real), [-1.0, 1.0])
    x0 = np.array([1.0, 0.0])
    assert np.allclose(M_flip @ x0, [0.0, 1.0])
    assert np.allclose(M_flip @ M_flip @ x0, [1.0, 0.0])


def verify_ex_07() -> float:
    """Ex 7: forma real 2x2 de A = [[3, -7], [1, -1]], área orientada de A^4 e A^8 x0."""
    A = np.array([
        [3.0, -7.0],
        [1.0, -1.0],
    ])
    assert abs(np.trace(A) - 2.0) < 1e-12
    assert abs(np.linalg.det(A) - 4.0) < 1e-12

    # Autovalores: 1 +- i sqrt(3) = 2 e^{+- i pi/3}
    lam = 1.0 + 1j * math.sqrt(3.0)
    v = np.array([2.0 + 1j * math.sqrt(3.0), 1.0 + 0.0j])
    assert np.allclose(A @ v, lam * v)

    P = np.array([
        [2.0, math.sqrt(3.0)],
        [1.0, 0.0],
    ])
    P_inv = np.array([
        [0.0, 1.0],
        [1.0 / math.sqrt(3.0), -2.0 / math.sqrt(3.0)],
    ])
    C = np.array([
        [1.0, math.sqrt(3.0)],
        [-math.sqrt(3.0), 1.0],
    ])
    assert abs(np.linalg.det(P) - (-math.sqrt(3.0))) < 1e-12
    assert np.allclose(P @ P_inv, np.eye(2))
    assert np.allclose(P_inv @ A @ P, C)

    # C = 2 R_{-pi/3}
    phi = math.pi / 3.0
    R_minus = np.array([
        [math.cos(phi), math.sin(phi)],
        [-math.sin(phi), math.cos(phi)],
    ])
    assert np.allclose(C, 2.0 * R_minus)

    # C^6 = 64 I_2 -> A^6 = 64 I_2
    assert np.allclose(np.linalg.matrix_power(C, 6), 64.0 * np.eye(2))
    assert np.allclose(np.linalg.matrix_power(A, 6), 64.0 * np.eye(2))

    # A^8 x0 para x0 = [1, 1]^T
    x0 = np.array([1.0, 1.0])
    C8 = 128.0 * np.array([
        [-1.0, math.sqrt(3.0)],
        [-math.sqrt(3.0), -1.0],
    ])
    assert np.allclose(np.linalg.matrix_power(C, 8), C8)
    x8_real = P @ (C8 @ (P_inv @ x0))
    x8_direct = np.linalg.matrix_power(A, 8) @ x0
    x8_alt = 64.0 * (A @ (A @ x0))
    assert np.allclose(x8_real, [-768.0, -256.0])
    assert np.allclose(x8_direct, x8_real)
    assert np.allclose(x8_alt, x8_real)

    # Área orientada sob A^4: det(A^4) = 4^4 = 256
    assert abs(np.linalg.det(np.linalg.matrix_power(A, 4)) - 256.0) < 1e-10

    ans = float(x8_real[0])
    assert abs(ans - (-768.0)) < 1e-10

    # Traps para -768:
    # Trap 1: 512 (inverter sinal de rotação usando R_{+8 pi/3} em vez de R_{-8 pi/3})
    C8_wrong_sign = 128.0 * np.array([
        [-1.0, -math.sqrt(3.0)],
        [math.sqrt(3.0), -1.0],
    ])
    x8_wrong_rot = P @ (C8_wrong_sign @ (P_inv @ x0))
    assert np.allclose(x8_wrong_rot, [512.0, 0.0])
    # Trap 2: 768 (errar sinal de C^6 = +64 I_2 como -64 I_2)
    assert abs((-x8_real[0]) - 768.0) < 1e-10
    # Trap 3: -256 (informar a 2.ª coordenada de A^8 x0, ou y8_1 sem aplicar P)
    assert abs(x8_real[1] - (-256.0)) < 1e-10
    assert abs((C8 @ (P_inv @ x0))[0] - (-256.0)) < 1e-10
    # Trap 4: 256 (informar det(A^4) = 256 em vez da 1.ª coordenada de A^8 x0)
    assert abs(np.linalg.det(np.linalg.matrix_power(A, 4)) - 256.0) < 1e-10

    return ans


def verify_ex_08() -> None:
    """Ex 8: claim_eval sobre rho(A)=1, semelhança com 2A e tr(A^k) = sum lambda_i^k via Schur."""
    # (i) Falsa: J = [[1, 1], [0, 1]] tem rho = 1 mas J^k cresce linearmente
    J = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert abs(max(abs(np.linalg.eigvals(J))) - 1.0) < 1e-12
    for k in [1, 5, 50]:
        Jk = np.linalg.matrix_power(J, k)
        assert abs(Jk[0, 1] - float(k)) < 1e-12

    # (ii) Verdadeira: nenhuma invertível é semelhante a 2A, mas singular não nula pode ser (todo n >= 2)
    A_nil = np.array([[0.0, 1.0], [0.0, 0.0]])
    P_scale = np.array([[1.0, 0.0], [0.0, 2.0]])
    assert np.allclose(np.linalg.inv(P_scale) @ A_nil @ P_scale, 2.0 * A_nil)
    assert abs(np.linalg.det(A_nil)) < 1e-12
    for n in [3, 4]:
        A_n = np.zeros((n, n))
        A_n[:2, :2] = A_nil
        P_n = np.eye(n)
        P_n[:2, :2] = P_scale
        assert np.linalg.norm(A_n) > 0.0 and abs(np.linalg.det(A_n)) < 1e-12
        assert np.allclose(np.linalg.inv(P_n) @ A_n @ P_n, 2.0 * A_n)

    # (iii) Verdadeira: via Schur A = Q T Q^*, tr(A^k) = sum lambda_i^k mesmo se defeituosa
    A_def = np.array([
        [2.0, 1.0, 3.0],
        [0.0, 2.0, -1.0],
        [0.0, 0.0, -1.0],
    ])
    T, Q = schur(A_def, output="complex")
    assert np.allclose(Q @ T @ Q.conj().T, A_def)
    assert np.allclose(Q.conj().T @ Q, np.eye(3))
    diag_T = np.diag(T)
    for k in [1, 2, 3, 5]:
        Ak = np.linalg.matrix_power(A_def, k)
        Tk = np.linalg.matrix_power(T, k)
        assert np.allclose(Q @ Tk @ Q.conj().T, Ak)
        assert abs(np.trace(Ak) - np.sum(diag_T ** k)) < 1e-10


def verify_ex_09() -> None:
    """Ex 9: construções 3x3 (defeituosa não triangular, impossibilidade sem raiz real, Markov complexa)."""
    # (a) A1 = P J P^{-1} não triangular com autovalores 2 (ma=1) e -1 (ma=2, mg=1)
    J = np.array([
        [2.0, 0.0, 0.0],
        [0.0, -1.0, 1.0],
        [0.0, 0.0, -1.0],
    ])
    P = np.array([
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ])
    P_inv = np.array([
        [1.0, 1.0, -1.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 1.0],
    ])
    assert np.allclose(P @ P_inv, np.eye(3))
    A1 = P @ J @ P_inv
    assert np.allclose(A1, np.array([
        [2.0, 3.0, -3.0],
        [0.0, -2.0, 1.0],
        [0.0, -1.0, 0.0],
    ]))
    # Confere não triangularidade (entradas não nulas acima e abaixo da diagonal)
    assert abs(A1[0, 1]) > 0.0 and abs(A1[2, 1]) > 0.0
    assert abs(np.trace(A1) - 0.0) < 1e-12
    assert abs(np.linalg.det(A1) - 2.0) < 1e-12
    assert np.linalg.matrix_rank(A1 + np.eye(3)) == 2  # mg(-1) = 1 < 2 = ma(-1)

    # (b) Impossível: qualquer matriz real 3x3 tem ao menos 1 autovalor real
    rng = np.random.default_rng(42)
    for _ in range(20):
        R = rng.normal(size=(3, 3))
        vals = np.linalg.eigvals(R)
        assert any(abs(v.imag) < 1e-10 for v in vals)

    # (c) A3 estocástica por colunas com espectro {1, e^{+- i 2pi/3}} (oscila com período 3)
    A3 = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    assert np.all(A3 >= 0.0)
    assert np.allclose(A3.sum(axis=0), [1.0, 1.0, 1.0])
    vals3 = np.linalg.eigvals(A3)
    real_count = sum(1 for z in vals3 if abs(z.imag) < 1e-10)
    assert real_count == 1
    assert np.allclose(np.linalg.matrix_power(A3, 3), np.eye(3))

    # Via alternativa regular: B3 = 0.5 I_3 + 0.5 A3 (autovalores 1 e 0.25 +- i sqrt(3)/4, |lam| = 0.5)
    B3 = 0.5 * np.eye(3) + 0.5 * A3
    assert np.all(B3 >= 0.0)
    assert np.all(B3 @ B3 > 0.0)  # regular com m = 2
    assert np.allclose(B3.sum(axis=0), [1.0, 1.0, 1.0])
    vals_b3 = sorted(np.linalg.eigvals(B3), key=lambda z: -abs(z))
    assert abs(vals_b3[0] - 1.0) < 1e-12
    assert abs(abs(vals_b3[1]) - 0.5) < 1e-12
    assert abs(abs(vals_b3[2]) - 0.5) < 1e-12
    x0 = np.array([1.0, 0.0, 0.0])
    assert np.allclose(np.linalg.matrix_power(B3, 40) @ x0, [1.0 / 3.0] * 3, atol=1e-10)


def verify_ex_10() -> None:
    """Ex 10: caça à falha em 3 demonstrações (blocos AD-BC, polinômio A^2-3A+2I=0, contração imediata)."""
    # Prova 1: contraexemplo com B != C onde A é invertível mas AC != CA -> det(M) != det(AD - CB)
    A = np.array([[1.0, 0.0], [0.0, 2.0]])
    B = np.array([[1.0, 1.0], [1.0, 0.0]])
    C = np.array([[0.0, 1.0], [1.0, 0.0]])
    D = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert not np.allclose(B, C)
    assert not np.allclose(A @ C, C @ A)
    M = np.block([[A, B], [C, D]])
    det_M = float(np.linalg.det(M))
    det_wrong_cb = float(np.linalg.det(A @ D - C @ B))
    det_schur = float(np.linalg.det(A) * np.linalg.det(D - C @ np.linalg.inv(A) @ B))
    assert abs(det_M - (-1.0)) < 1e-12
    assert abs(det_wrong_cb - 0.0) < 1e-12
    assert abs(det_schur - det_M) < 1e-12

    # Conferência do common_pitfall: sob AC = CA com B != C, vale det(M) = det(AD - CB) != det(AD - BC)
    A_c = np.diag([1.0, 2.0])
    C_c = np.diag([3.0, 1.0])
    B_c = np.array([[0.0, 1.0], [1.0, 0.0]])
    D_c = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.allclose(A_c @ C_c, C_c @ A_c)
    assert not np.allclose(B_c @ C_c, C_c @ B_c)
    M_c = np.block([[A_c, B_c], [C_c, D_c]])
    det_Mc = float(np.linalg.det(M_c))
    det_ad_cb = float(np.linalg.det(A_c @ D_c - C_c @ B_c))
    det_ad_bc = float(np.linalg.det(A_c @ D_c - B_c @ C_c))
    assert abs(det_Mc - 0.0) < 1e-12
    assert abs(det_ad_cb - 0.0) < 1e-12
    assert abs(det_ad_bc - 2.0) < 1e-12

    # Prova 2: A^2 - 3A + 2I = 0 em R^3 com raiz repetida (não tem 3 autovalores distintos, mas diagonaliza!)
    A_p2 = np.array([
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 2.0],
        [0.0, 0.0, 2.0],
    ])
    assert np.allclose(A_p2 @ A_p2 - 3.0 * A_p2 + 2.0 * np.eye(3), np.zeros((3, 3)))
    for x in [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 1.0]), np.array([3.0, -2.0, 5.0])]:
        u = 2.0 * x - A_p2 @ x
        w = A_p2 @ x - x
        assert np.allclose(u + w, x)
        assert np.allclose(A_p2 @ u, 1.0 * u)
        assert np.allclose(A_p2 @ w, 2.0 * w)

    # Prova 3: rho(A) = 0.6 < 1 NÃO implica ||Ax||_2 <= 0.6 ||x||_2 (nem para defeituosa nem para diagonalizável!)
    J_def = np.array([[0.6, 1.0], [0.0, 0.6]])
    x0 = np.array([0.0, 1.0])
    assert abs(np.linalg.norm(J_def @ x0) - math.sqrt(1.36)) < 1e-12
    assert np.linalg.norm(J_def @ x0) > 1.0

    A_diag = np.array([[0.6, 2.0], [0.0, 0.4]])
    assert len(set(np.round(np.linalg.eigvals(A_diag).real, 8))) == 2  # diagonalizável!
    assert abs(np.linalg.norm(A_diag @ x0) - math.sqrt(4.16)) < 1e-12
    assert np.linalg.norm(A_diag @ x0) > 2.0


def verify_ex_11() -> float:
    """Ex 11: recorrência y_{k+2} = a y_{k+1} - (1/4) y_k e matriz companheira M(a)."""
    def M_of(a: float) -> np.ndarray:
        return np.array([
            [0.0, 1.0],
            [-0.25, a],
        ])

    # det(M(a)) = 1/4 para todo a; Delta = a^2 - 1
    for a in [0.0, 0.5, 1.0, 1.1, 1.25, 2.0]:
        assert abs(np.linalg.det(M_of(a)) - 0.25) < 1e-12
        assert abs(np.trace(M_of(a)) - a) < 1e-12

    # (b) Caso crítico a = 1: defeituosa em lambda = 1/2
    M1 = M_of(1.0)
    assert np.linalg.matrix_rank(M1 - 0.5 * np.eye(2)) == 1
    P1 = np.array([[2.0, 0.0], [1.0, 2.0]])
    J1 = np.array([[0.5, 1.0], [0.0, 0.5]])
    assert np.allclose(np.linalg.inv(P1) @ M1 @ P1, J1)
    # Solução fechada para y0 = 0, y1 = 1: y_k = k / 2^{k-1}
    x = np.array([0.0, 1.0])
    for k in range(0, 10):
        yk_formula = k * (0.5 ** (k - 1)) if k >= 1 else 0.0
        assert abs(x[0] - yk_formula) < 1e-12
        x = M1 @ x

    # (c) Caso oscilatório a = 0.5: lambda = 0.25 +- i sqrt(3)/4 = 0.5 e^{+- i pi/3}
    M_osc = M_of(0.5)
    vals_osc = np.linalg.eigvals(M_osc)
    assert all(abs(abs(z) - 0.5) < 1e-12 for z in vals_osc)
    assert np.allclose(np.linalg.matrix_power(M_osc, 6), (1.0 / 64.0) * np.eye(2))

    # (d) Caso marginal a = 5/4 = 1.25: autovalores 1 e 1/4, x0 = [2, 5]^T -> y_inf = 6
    M_marg = M_of(1.25)
    P_m = np.array([[1.0, 4.0], [1.0, 1.0]])
    D_m = np.diag([1.0, 0.25])
    assert np.allclose(P_m @ D_m @ np.linalg.inv(P_m), M_marg)
    x0 = np.array([2.0, 5.0])
    c = np.linalg.solve(P_m, x0)
    assert np.allclose(c, [6.0, -1.0])
    for k in range(0, 12):
        xk = np.linalg.matrix_power(M_marg, k) @ x0
        yk_exact = 6.0 - 4.0 * (0.25 ** k)
        assert abs(xk[0] - yk_exact) < 1e-12
    x_lim = np.linalg.matrix_power(M_marg, 30) @ x0
    assert np.allclose(x_lim, [6.0, 6.0], atol=1e-12)

    y_inf = 6.0
    # Traps para y_inf = 6:
    # Trap 1: -1 (coeficiente c2 do modo decrescente)
    assert abs(c[1] - (-1.0)) < 1e-12
    # Trap 2: 5 (supor que o limite coincide com y1 = 5)
    assert abs(x0[1] - 5.0) < 1e-12
    # Trap 3: 2 (supor que o limite coincide com y0 = 2)
    assert abs(x0[0] - 2.0) < 1e-12
    # Trap 4: 1.25 (informar o parâmetro crítico a = 5/4)
    assert abs(1.25 - 1.25) < 1e-12

    return y_inf


def verify_ex_12() -> None:
    """Ex 12: diagonalização simultânea com espectro simples, obstrução degenerada e comutante 2x2."""
    # (c) Par que comuta em R^{3x3} com A diagonalizável (ma(1)=2) e B defeituosa
    A_deg = np.diag([1.0, 1.0, 5.0])
    B_def = np.array([
        [2.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
    ])
    assert np.allclose(A_deg @ B_def, B_def @ A_deg)
    assert np.linalg.matrix_rank(B_def - 2.0 * np.eye(3)) == 2  # mg(2) = 1 < 2 = ma(2)

    # (d) A = [[5, -6], [2, -2]], autovalores 2 e 1, base P = [[2, 3], [1, 2]]
    A = np.array([
        [5.0, -6.0],
        [2.0, -2.0],
    ])
    P = np.array([
        [2.0, 3.0],
        [1.0, 2.0],
    ])
    P_inv = np.array([
        [2.0, -3.0],
        [-1.0, 2.0],
    ])
    assert abs(np.linalg.det(P) - 1.0) < 1e-12
    assert np.allclose(P @ P_inv, np.eye(2))
    assert np.allclose(P_inv @ A @ P, np.diag([2.0, 1.0]))

    # B compartilhando P com autovalores mu1 = 3 e mu2 = 0 -> B = 3(A - I_2)
    B = P @ np.diag([3.0, 0.0]) @ P_inv
    B_expected = np.array([
        [12.0, -18.0],
        [6.0, -9.0],
    ])
    assert np.allclose(B, B_expected)
    assert np.allclose(B, 3.0 * A - 3.0 * np.eye(2))
    assert np.allclose(A @ B, B @ A)
    assert np.allclose(P_inv @ B @ P, np.diag([3.0, 0.0]))

    # Teste do comutante geral c0 I + c1 A
    for c0, c1 in [(-2.0, 5.0), (0.5, -1.5), (4.0, 0.0)]:
        M = c0 * np.eye(2) + c1 * A
        assert np.allclose(A @ M, M @ A)
        D_M = P_inv @ M @ P
        assert np.allclose(D_M, np.diag([c0 + 2.0 * c1, c0 + c1]))


def verify_ex_13() -> float:
    """Ex 13: Cayley-Hamilton via Schur, inversa polinomial e A^4 de uma defeituosa 3x3."""
    # (b) Verificação do passo indutivo de M_k = (T - lam_k I)...(T - lam_1 I) em T triangular
    rng = np.random.default_rng(7)
    R = rng.normal(size=(4, 4))
    T, Q = schur(R, output="complex")
    lams = np.diag(T)
    M_k = np.eye(4, dtype=complex)
    for k in range(4):
        M_k = (T - lams[k] * np.eye(4)) @ M_k
        # Primeiras k+1 colunas de M_k devem ser nulas
        assert np.allclose(M_k[:, : k + 1], np.zeros((4, k + 1)), atol=1e-11)
    assert np.allclose(Q @ M_k @ Q.conj().T, np.zeros((4, 4)), atol=1e-11)

    # (d) Matriz defeituosa A = [[2, 1, 0], [0, 2, 1], [0, 0, -1]]
    A = np.array([
        [2.0, 1.0, 0.0],
        [0.0, 2.0, 1.0],
        [0.0, 0.0, -1.0],
    ])
    # Defeituosa em lambda = 2 (ma = 2, mg = 1)
    assert np.linalg.matrix_rank(A - 2.0 * np.eye(3)) == 2
    assert abs(np.linalg.det(A) - (-4.0)) < 1e-12
    assert abs(np.trace(A) - 3.0) < 1e-12

    # p_A(lambda) = (2 - lambda)^2 (-1 - lambda) = -lambda^3 + 3 lambda^2 - 4
    A2 = A @ A
    A3 = A2 @ A
    A4 = A3 @ A
    assert np.allclose(-A3 + 3.0 * A2 - 4.0 * np.eye(3), np.zeros((3, 3)))

    # Inversa polinomial: A^{-1} = (1/4)(3A - A^2)
    A_inv_ch = 0.25 * (3.0 * A - A2)
    A_inv_expected = np.array([
        [0.5, -0.25, -0.25],
        [0.0, 0.5, 0.5],
        [0.0, 0.0, -1.0],
    ])
    assert np.allclose(A_inv_ch, A_inv_expected)
    assert np.allclose(A @ A_inv_ch, np.eye(3))

    # A^4 = 9 A^2 - 4 A - 12 I_3 (e via alternativa: divisão euclidiana lambda^4 = (-lambda - 3) p_A(lambda) + r(lambda))
    for x in [-2.0, 0.0, 1.0, 3.5, 5.0]:
        p_x = -(x ** 3) + 3.0 * (x ** 2) - 4.0
        q_x = -x - 3.0
        r_x = 9.0 * (x ** 2) - 4.0 * x - 12.0
        assert abs((x ** 4) - (q_x * p_x + r_x)) < 1e-12
    A4_ch = 9.0 * A2 - 4.0 * A - 12.0 * np.eye(3)
    assert np.allclose(A4_ch, A4)
    assert np.allclose(A2 @ A2, A4)
    assert np.allclose(A4, np.array([
        [16.0, 32.0, 9.0],
        [0.0, 16.0, 5.0],
        [0.0, 0.0, 1.0],
    ]))

    ans = float(A4[0, 2])
    assert abs(ans - 9.0) < 1e-12

    # Traps para (A^4)_{13} = 9:
    # Trap 1: 0 (supor que a_{13} = 0 se preserva nas potências)
    assert abs(A[0, 2] - 0.0) < 1e-12
    # Trap 2: 5 (informar a entrada (A^4)_{23} = 5)
    assert abs(A4[1, 2] - 5.0) < 1e-12
    # Trap 3: 32 (informar a entrada (A^4)_{12} = 32)
    assert abs(A4[0, 1] - 32.0) < 1e-12
    # Trap 4: 16 (informar (A^4)_{11} = 16)
    assert abs(A4[0, 0] - 16.0) < 1e-12

    return ans


def verify_ex_14() -> None:
    """Ex 14: sensibilidade O(sqrt(eps)) de bloco defeituoso vs O(eps) simples e Markov regularizada."""
    # (a) J_eps = [[lam0, 1], [eps, lam0]]
    lam0 = 3.0
    for eps in [1e-4, 1e-8, 1e-12, 1e-16]:
        J_eps = np.array([[lam0, 1.0], [eps, lam0]])
        vals = sorted(np.linalg.eigvals(J_eps).real)
        expected = [lam0 - math.sqrt(eps), lam0 + math.sqrt(eps)]
        assert np.allclose(vals, expected, atol=1e-14)
        # Autovetores unitários e colapso de det(P_eps) = -2 sqrt(eps) / (1 + eps)
        v_plus = np.array([1.0, math.sqrt(eps)]) / math.sqrt(1.0 + eps)
        v_minus = np.array([1.0, -math.sqrt(eps)]) / math.sqrt(1.0 + eps)
        assert np.allclose(J_eps @ v_plus, (lam0 + math.sqrt(eps)) * v_plus)
        assert np.allclose(J_eps @ v_minus, (lam0 - math.sqrt(eps)) * v_minus)
        P_eps = np.column_stack([v_plus, v_minus])
        det_P = float(np.linalg.det(P_eps))
        assert abs(det_P - (-2.0 * math.sqrt(eps) / (1.0 + eps))) < 1e-14

    # Para eps < 0: par complexo conjugado lam0 +- i sqrt(|eps|)
    for eps in [-1e-4, -1e-8]:
        J_neg = np.array([[lam0, 1.0], [eps, lam0]])
        vals_neg = sorted(np.linalg.eigvals(J_neg), key=lambda z: -z.imag)
        assert np.allclose(vals_neg, [lam0 + 1j * math.sqrt(-eps), lam0 - 1j * math.sqrt(-eps)])

    # (b) Autovalores simples: D_eps = [[2, 1], [eps, 1]] -> sensibilidade linear O(|eps|)
    for eps in [-0.1, -1e-6, 1e-6, 0.1]:
        D_eps = np.array([[2.0, 1.0], [eps, 1.0]])
        vals = sorted(np.linalg.eigvals(D_eps).real)
        lam_plus = 0.5 * (3.0 + math.sqrt(1.0 + 4.0 * eps))
        lam_minus = 0.5 * (3.0 - math.sqrt(1.0 + 4.0 * eps))
        assert np.allclose(vals, [lam_minus, lam_plus])
        # Identidade algébrica: lam_plus - 2 = 2 eps / (sqrt(1 + 4 eps) + 1)
        assert abs((lam_plus - 2.0) - (2.0 * eps / (math.sqrt(1.0 + 4.0 * eps) + 1.0))) < 1e-14
        assert abs(lam_plus - 2.0) <= 2.0 * abs(eps) + 1e-15

    # (c) Cadeia de Markov não regular M0 e regularização M_alpha = (1 - alpha) M0 + (alpha/3) 1 1^T
    M0 = np.array([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    v1 = np.array([1.0, 1.0, 1.0])
    v2 = np.array([1.0, 1.0, -2.0])
    v3 = np.array([1.0, -1.0, 0.0])
    P_m = np.column_stack([v1, v2, v3])
    assert abs(np.linalg.det(P_m) - (-6.0)) < 1e-12
    assert np.allclose(M0 @ v1, v1)
    assert np.allclose(M0 @ v2, v2)
    assert np.allclose(M0 @ v3, -v3)

    ones_mat = np.ones((3, 3))
    for alpha in [0.1, 0.15, 0.5, 0.8]:
        M_a = (1.0 - alpha) * M0 + (alpha / 3.0) * ones_mat
        assert np.all(M_a > 0.0)
        assert np.allclose(M_a.sum(axis=0), [1.0, 1.0, 1.0])
        assert np.allclose(M_a @ v1, 1.0 * v1)
        assert np.allclose(M_a @ v2, (1.0 - alpha) * v2)
        assert np.allclose(M_a @ v3, -(1.0 - alpha) * v3)
        assert abs(np.linalg.det(M_a) - (-((1.0 - alpha) ** 2))) < 1e-12
        assert abs(np.trace(M_a) - 1.0) < 1e-12
        # Convergência para [1/3, 1/3, 1/3]^T independente de x0
        x0 = np.array([1.0, 0.0, 0.0])
        if alpha >= 0.15:
            x_k = np.linalg.matrix_power(M_a, 160) @ x0
            assert np.allclose(x_k, [1.0 / 3.0] * 3, atol=1e-10)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-03.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01_lam_min = verify_ex_01()
    verify_ex_02()
    ex03_r = verify_ex_03()
    verify_ex_04()
    ex05_coord = verify_ex_05()
    verify_ex_06()
    ex07_coord = verify_ex_07()
    verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    ex11_yinf = verify_ex_11()
    verify_ex_12()
    ex13_entry = verify_ex_13()
    verify_ex_14()

    validate_env_numeric_checks({
        "pratica-parte-03-ex-01": ex01_lam_min,
        "pratica-parte-03-ex-03": ex03_r,
        "pratica-parte-03-ex-05": ex05_coord,
        "pratica-parte-03-ex-07": ex07_coord,
        "pratica-parte-03-ex-11": ex11_yinf,
        "pratica-parte-03-ex-13": ex13_entry,
    })
    print("pratica_parte_03_verify.py: todas as 14 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
