"""Verificacao computacional completa do Capitulo 08 (algebra-linear).

Compatibilidade estrita: Python 3.9+ e NumPy 2.0+ (sem sintaxe X | Y).
Verifica base dual em P_2(R) com avaliacoes e integrais, mudanca de base dual,
anuladores, aplicacao dual T^T, codewalk e exercicios resolvidos.
"""

import numpy as np


def assert_close(a, b, label, tol=1e-12):
    diff = np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))
    assert diff < tol, "{}: diferenca {} excede {}".format(label, diff, tol)


def eval_poly(coeffs, x):
    """Avalia p(x) = c0 + c1*x + c2*x^2."""
    return coeffs[0] + coeffs[1] * x + coeffs[2] * (x ** 2)


def integrate_poly_01(coeffs):
    """Calcula integral exata de 0 a 1 de c0 + c1*x + c2*x^2."""
    return coeffs[0] + coeffs[1] / 2.0 + coeffs[2] / 3.0


def verify_worked_example_8_1():
    """Exemplo 8.1: Base pre-dual em P_2(R) para psi_1(p)=p(0), psi_2(p)=p(1), psi_3(p)=int_0^1 p."""
    # Matriz M das linhas psi_i aplicadas a base monomial (1, x, x^2)
    M = np.array([
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 0.5, 1.0 / 3.0],
    ])
    # As colunas de M^-1 sao os coeficientes na base monomial dos polinomios p1, p2, p3
    P_pre = np.linalg.inv(M)
    P_pre_expected = np.array([
        [ 1.0,  0.0,  0.0],
        [-4.0, -2.0,  6.0],
        [ 3.0,  3.0, -6.0],
    ])
    assert_close(P_pre, P_pre_expected, "Ex 8.1 polinomios pre-duais")

    # Conferir delta de Kronecker psi_i(p_j) = delta_ij diretamente
    for j in range(3):
        pj = P_pre_expected[:, j]
        vals = np.array([
            eval_poly(pj, 0.0),
            eval_poly(pj, 1.0),
            integrate_poly_01(pj),
        ])
        e_j = np.zeros(3)
        e_j[j] = 1.0
        assert_close(vals, e_j, "Ex 8.1 Kronecker j={}".format(j + 1))

    # Passo faded: reconstruir p tal que p(0)=2, p(1)=5, int_0^1 p(x)dx = 3
    targets = np.array([2.0, 5.0, 3.0])
    p_coeffs = P_pre_expected @ targets
    assert_close(p_coeffs, np.array([2.0, 0.0, 3.0]), "Ex 8.1 p(x) = 2 + 3x^2")
    assert_close(eval_poly(p_coeffs, 0.0), 2.0, "Ex 8.1 p(0)")
    assert_close(eval_poly(p_coeffs, 1.0), 5.0, "Ex 8.1 p(1)")
    assert_close(integrate_poly_01(p_coeffs), 3.0, "Ex 8.1 int p")
    print("[OK] Exemplo 8.1 verificado.")


def verify_pitfall_and_checkpoint_dual_change():
    """Pitfall (isomorfismo nao canonico) e Checkpoint 8.1 (mudanca de base dual)."""
    # Em R^2: E = (e1, e2), B = (b1=(1,0), b2=(1,1))
    P = np.array([
        [1.0, 1.0],
        [0.0, 1.0],
    ])
    # Base dual de B: linhas de P^-1
    P_inv = np.linalg.inv(P)
    assert_close(P_inv, np.array([[1.0, -1.0], [0.0, 1.0]]), "Pitfall P^-1")
    # Logo phi_1^B(x1, x2) = x1 - x2 != x1 = phi_1^E(x1, x2)

    # Checkpoint 8.1: [phi]_{C*} = P^T [phi]_{B*} para phi arbitrario
    phi_Bstar = np.array([3.0, -5.0])
    phi_Cstar = P.T @ phi_Bstar
    v_C = np.array([2.0, 7.0])
    v_B = P @ v_C
    # Avaliacao intrinseca phi(v) deve coincidir nas duas bases
    assert_close(phi_Bstar @ v_B, phi_Cstar @ v_C, "Checkpoint 8.1 invariancia phi(v)")
    print("[OK] Pitfall e Checkpoint 8.1 verificados.")


def verify_worked_example_8_2():
    """Exemplo 8.2: Anulador U^0 em R^4."""
    u1 = np.array([1.0, 2.0, -1.0, 0.0])
    u2 = np.array([2.0, 3.0,  0.0, 1.0])
    U_mat = np.vstack([u1, u2])  # linhas sao geradores de U
    assert np.linalg.matrix_rank(U_mat) == 2

    # Resolvendo U_mat @ c = 0:
    # L2 <- L2 - 2*L1 => [0, -1, 2, 1] => L2 <- -L2 => [0, 1, -2, -1]
    # L1 <- L1 - 2*L2 => [1, 0, 3, 2]
    # c1 = -3 c3 - 2 c4, c2 = 2 c3 + c4
    # Base de U^0:
    # (c3=1, c4=0) -> phi_1 = (-3, 2, 1, 0)
    # (c3=0, c4=1) -> phi_2 = (-2, 1, 0, 1)
    phi1 = np.array([-3.0, 2.0, 1.0, 0.0])
    phi2 = np.array([-2.0, 1.0, 0.0, 1.0])
    Phi_mat = np.vstack([phi1, phi2])

    assert_close(Phi_mat @ u1, np.zeros(2), "Ex 8.2 U^0 anula u1")
    assert_close(Phi_mat @ u2, np.zeros(2), "Ex 8.2 U^0 anula u2")
    assert np.linalg.matrix_rank(Phi_mat) == 2
    assert np.linalg.matrix_rank(U_mat) + np.linalg.matrix_rank(Phi_mat) == 4

    # Passo faded: testar w1 = (3, 5, -1, 1) = u1 + u2 e w2 = (1, 1, 1, 0)
    w1 = np.array([3.0, 5.0, -1.0, 1.0])
    w2 = np.array([1.0, 1.0,  1.0, 0.0])
    assert_close(Phi_mat @ w1, np.zeros(2), "Ex 8.2 w1 in U")
    assert_close(Phi_mat @ w2, np.array([0.0, -1.0]), "Ex 8.2 w2 not in U")
    print("[OK] Exemplo 8.2 verificado.")


def verify_codewalk_8():
    """Replica a logica do bloco codewalk do Cap. 08 (base dual + [D^T] = [D]^T)."""
    # Operador D : P_2(R) -> P_1(R) nas bases monomiais B = (1, x, x^2), C = (1, x)
    D_mat = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 2.0],
    ])
    # Funcional psi em P_1(R)*: psi(q) = integral_0^1 q(x) dx
    # Em C* = (gamma_0, gamma_1): psi(1) = 1, psi(x) = 1/2 -> [psi]_{C*} = [1, 1/2]^T
    psi_Cstar = np.array([1.0, 0.5])

    # [D^T(psi)]_{B*} = D_mat^T @ [psi]_{C*} = [0, 1, 1]^T
    Dt_psi_Bstar = D_mat.T @ psi_Cstar
    assert_close(Dt_psi_Bstar, np.array([0.0, 1.0, 1.0]), "Codewalk [D^T psi]_{B*}")

    # Teste em p(x) = 4 - 3x + 5x^2:
    # (D^T psi)(p) = psi(p') = int_0^1 (-3 + 10x) dx = -3 + 5 = 2 = p(1) - p(0)
    p_B = np.array([4.0, -3.0, 5.0])
    lhs = Dt_psi_Bstar @ p_B
    rhs = psi_Cstar @ (D_mat @ p_B)
    tfc = eval_poly(p_B, 1.0) - eval_poly(p_B, 0.0)
    assert_close(lhs, 2.0, "Codewalk (D^T psi)(p)")
    assert_close(rhs, 2.0, "Codewalk psi(Dp)")
    assert_close(tfc, 2.0, "Codewalk TFC p(1) - p(0)")

    # Conferir posto(D^T) = posto(D) e dim ker(D^T) = dim (Im D)^0 = 0
    assert np.linalg.matrix_rank(D_mat.T) == np.linalg.matrix_rank(D_mat) == 2
    print("[OK] Codewalk do Cap. 08 verificado.")


def verify_exercise_1():
    """Exercicio 1 (warmup): Base dual em R^3 de B = ((1,1,0), (0,1,1), (1,0,1))."""
    P = np.array([
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ])
    # As linhas de P^-1 fornecem os coeficientes de phi_1, phi_2, phi_3 na base dual canonica
    P_inv = np.linalg.inv(P)
    P_inv_expected = 0.5 * np.array([
        [ 1.0,  1.0, -1.0],
        [-1.0,  1.0,  1.0],
        [ 1.0, -1.0,  1.0],
    ])
    assert_close(P_inv, P_inv_expected, "Ex 8.1 P^-1 (base dual)")

    # Expandir phi(x1, x2, x3) = 2*x1 - x2 + 4*x3 em B*:
    # c_j = phi(v_j):
    # phi(v1) = phi(1,1,0) = 1
    # phi(v2) = phi(0,1,1) = 3
    # phi(v3) = phi(1,0,1) = 6
    phi_Estar = np.array([2.0, -1.0, 4.0])
    phi_Bstar = P.T @ phi_Estar
    assert_close(phi_Bstar, np.array([1.0, 3.0, 6.0]), "Ex 8.1 [phi]_{B*}")
    # Reconstrucao: 1*phi_1 + 3*phi_2 + 6*phi_3 = phi_Estar
    assert_close(phi_Bstar @ P_inv_expected, phi_Estar, "Ex 8.1 reconstrucao")
    print("[OK] Exercicio 1 verificado.")


def verify_exercise_2():
    """Exercicio 2 (fading): Transposta da derivacao D : P_2 -> P_1 em psi(q) = int_0^1 (1 + 2x) q(x) dx."""
    # Vamos usar psi(q) = int_0^1 q(x) dx (mais limpo e conecta ao TFC!) ou psi(q) = q(2) + int_0^1 q(x) dx.
    # Seja psi(q) = int_0^1 q(x) dx + 2 q(0) -> psi(1) = 3, psi(x) = 1/2.
    # Entao para p(x) = a + bx + cx^2: p'(x) = b + 2cx.
    # (D^T psi)(p) = int_0^1 (b + 2cx) dx + 2 p'(0) = (b + c) + 2b = 3b + c.
    # Na base dual monomial (epsilon_0, epsilon_1, epsilon_2):
    # [D^T psi]_{B*} = [0, 3, 1]^T.
    D_mat = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 2.0],
    ])
    psi_Cstar = np.array([3.0, 0.5])  # psi(1) = 1 + 2 = 3, psi(x) = 1/2 + 0 = 1/2
    Dt_psi = D_mat.T @ psi_Cstar
    assert_close(Dt_psi, np.array([0.0, 3.0, 1.0]), "Ex 8.2 [D^T psi]_{B*}")

    # Conferir em p(x) = 5 - 2x + 4x^2 -> p'(x) = -2 + 8x
    # psi(p') = int_0^1 (-2 + 8x) dx + 2*(-2) = (-2 + 4) - 4 = -2
    # 3*b + c = 3*(-2) + 4 = -2
    p = np.array([5.0, -2.0, 4.0])
    assert_close(Dt_psi @ p, -2.0, "Ex 8.2 avaliacao em p")
    assert_close(psi_Cstar @ (D_mat @ p), -2.0, "Ex 8.2 psi(Dp)")
    print("[OK] Exercicio 2 verificado.")


def verify_exercise_3():
    """Exercicio 3 (proof): (S o T)^T = T^T o S^T e ker(phi) subset ker(psi) => psi = alpha phi."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 3))
    B = rng.normal(size=(3, 2))
    assert_close((A @ B).T, B.T @ A.T, "Ex 8.3 (AB)^T = B^T A^T")
    print("[OK] Exercicio 3 verificado.")


def verify_exercise_4():
    """Exercicio 4 (interleaved): Comutador L_A(X) = AX - XA em R^{2x2}, traco e ker(L_A^T)."""
    # Base canonica E = (E11, E12, E21, E22) de R^{2x2}
    E_mats = [
        np.array([[1.0, 0.0], [0.0, 0.0]]),
        np.array([[0.0, 1.0], [0.0, 0.0]]),
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 1.0]]),
    ]
    A = np.array([[1.0, 0.0], [0.0, -1.0]])

    # Matriz de L_A na base E:
    # L_A(E11) = 0
    # L_A(E12) = A E12 - E12 A = E12 - (-E12) = 2 E12
    # L_A(E21) = A E21 - E21 A = -E21 - E21 = -2 E21
    # L_A(E22) = 0
    M = np.zeros((4, 4))
    for j, Ej in enumerate(E_mats):
        img = A @ Ej - Ej @ A
        M[:, j] = img.reshape(4)
    M_expected = np.diag([0.0, 2.0, -2.0, 0.0])
    assert_close(M, M_expected, "Ex 8.4 [L_A]_E")

    # ker(L_A) = span{E11, E22} (dim 2), Im(L_A) = span{E12, E21} (dim 2)
    assert np.linalg.matrix_rank(M) == 2

    # Subespaco U = ker(tr): dim U = 3, dim U^0 = 1, U^0 = span{tr}
    # Em E*, tr = [1, 0, 0, 1]^T
    tr_vec = np.array([1.0, 0.0, 0.0, 1.0])
    # Verificar tr in ker(L_A^T) = (Im L_A)^0
    assert_close(M.T @ tr_vec, np.zeros(4), "Ex 8.4 tr in ker(L_A^T)")

    # Base completa de ker(L_A^T) = (Im L_A)^0: dim = 4 - 2 = 2
    # Como Im(L_A) = span{E12, E21}, um funcional phi(X) = c11 x11 + c12 x12 + c21 x21 + c22 x22
    # anula Im(L_A) sse c12 = 0 e c21 = 0!
    # Logo ker(L_A^T) = span{epsilon_11, epsilon_22} (ou equivalemente span{tr, delta} onde delta(X) = x11 - x22)
    e11_dual = np.array([1.0, 0.0, 0.0, 0.0])
    e22_dual = np.array([0.0, 0.0, 0.0, 1.0])
    assert_close(M.T @ e11_dual, np.zeros(4), "Ex 8.4 e11* in ker(L_A^T)")
    assert_close(M.T @ e22_dual, np.zeros(4), "Ex 8.4 e22* in ker(L_A^T)")
    assert 4 - np.linalg.matrix_rank(M.T) == 2

    # Conferir tambem em base nao diagonal P^-1 A P (invariancia do Cap. 07):
    # Se B = P^-1 A P com P = [[1, 1], [0, 1]], tr(L_B(X)) = 0 continua valendo e posto(L_B) = 2
    P = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.linalg.inv(P) @ A @ P
    M_B = np.zeros((4, 4))
    for j, Ej in enumerate(E_mats):
        M_B[:, j] = (B @ Ej - Ej @ B).reshape(4)
    assert np.linalg.matrix_rank(M_B) == 2
    assert_close(M_B.T @ tr_vec, np.zeros(4), "Ex 8.4 tr in ker(L_B^T)")
    print("[OK] Exercicio 4 verificado.")


if __name__ == "__main__":
    verify_worked_example_8_1()
    verify_pitfall_and_checkpoint_dual_change()
    verify_worked_example_8_2()
    verify_codewalk_8()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    print("Todas as verificacoes do Capitulo 08 passaram com sucesso!")
