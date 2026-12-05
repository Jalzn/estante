"""Verificacao computacional completa do Capitulo 07 (algebra-linear).

Compatibilidade estrita: Python 3.9+ e NumPy 2.0+ (sem sintaxe X | Y).
Verifica exemplos trabalhados, checkpoints, codewalk e exercicios resolvidos.
"""

from fractions import Fraction
import numpy as np


def assert_close(a, b, label, tol=1e-12):
    diff = np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))
    assert diff < tol, "{}: diferenca {} excede {}".format(label, diff, tol)


def verify_worked_example_7_1():
    """Exemplo 7.1: Derivacao D : P_2(R) -> P_1(R) em bases monomial e deslocada."""
    # Base monomial B = (1, x, x^2), C = (1, x)
    # D(1) = 0, D(x) = 1, D(x^2) = 2x
    D_mono = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 2.0],
    ])

    # Nova base B' = (1, x - 1, (x - 1)^2) expressa na base monomial B:
    # 1 = 1, x - 1 = -1 + x, (x - 1)^2 = 1 - 2x + x^2
    P_B = np.array([
        [1.0, -1.0, 1.0],
        [0.0,  1.0, -2.0],
        [0.0,  0.0,  1.0],
    ])
    # Nova base C' = (1, 1 + x) expressa na base monomial C:
    # 1 = 1, 1 + x = 1 + x
    Q_C = np.array([
        [1.0, 1.0],
        [0.0, 1.0],
    ])

    # D na base B' -> C':
    # D(1) = 0 = 0*(1) + 0*(1+x)
    # D(x - 1) = 1 = 1*(1) + 0*(1+x)
    # D((x - 1)^2) = 2(x - 1) = -2 + 2x = -4*(1) + 2*(1 + x)
    D_shifted_expected = np.array([
        [0.0, 1.0, -4.0],
        [0.0, 0.0,  2.0],
    ])
    D_shifted = np.linalg.inv(Q_C) @ D_mono @ P_B
    assert_close(D_shifted, D_shifted_expected, "Ex 7.1 [D]_{C'<-B'}")

    # Testar em p(x) = 3 - 2x + 5x^2
    # p'(x) = -2 + 10x
    p_B = np.array([3.0, -2.0, 5.0])
    dp_C = D_mono @ p_B
    assert_close(dp_C, np.array([-2.0, 10.0]), "Ex 7.1 [Dp]_C")

    # Coordenadas de p em B': p(x) = 3 - 2(1 + (x-1)) + 5(1 + (x-1))^2
    # = 3 - 2 - 2(x-1) + 5(1 + 2(x-1) + (x-1)^2)
    # = 6 + 8(x-1) + 5(x-1)^2
    p_Bp = np.linalg.solve(P_B, p_B)
    assert_close(p_Bp, np.array([6.0, 8.0, 5.0]), "Ex 7.1 [p]_{B'}")

    # [Dp]_{C'} = [D]_{C'<-B'} [p]_{B'} = [8 - 20, 10]^T = [-12, 10]^T
    # Verificacao: -12*(1) + 10*(1 + x) = -2 + 10x = p'(x)
    dp_Cp = D_shifted @ p_Bp
    assert_close(dp_Cp, np.array([-12.0, 10.0]), "Ex 7.1 [Dp]_{C'}")
    assert_close(Q_C @ dp_Cp, dp_C, "Ex 7.1 reconstrucao em C")
    print("[OK] Exemplo 7.1 verificado.")


def verify_worked_example_7_2():
    """Exemplo 7.2: Alinhado exatamente com a animacao Manim mudanca-de-base.mp4."""
    b1 = np.array([2.0, 1.0])
    b2 = np.array([-1.0, 1.0])
    P = np.column_stack([b1, b2])  # [[2, -1], [1, 1]]
    P_inv_expected = np.array([[1.0, 1.0], [-1.0, 2.0]]) / 3.0
    P_inv = np.linalg.inv(P)
    assert_close(P_inv, P_inv_expected, "Ex 7.2 P^-1")

    v_E = np.array([1.0, 2.0])
    v_B = P_inv @ v_E
    assert_close(v_B, np.array([1.0, 1.0]), "Ex 7.2 [v]_B")
    assert_close(P @ v_B, v_E, "Ex 7.2 P [v]_B = v_E")

    A = np.array([
        [0.0, 2.0],
        [1.0, -1.0],
    ])
    T_B = P_inv @ A @ P
    T_B_expected = np.array([
        [1.0, 0.0],
        [0.0, -2.0],
    ])
    assert_close(T_B, T_B_expected, "Ex 7.2 P^-1 A P")

    # Conferencia de traco e posto
    assert_close(np.trace(A), np.trace(T_B), "Ex 7.2 invariancia do traco")
    assert np.trace(A) == -1.0
    assert np.linalg.matrix_rank(A) == np.linalg.matrix_rank(T_B) == 2

    # Acao de T(v) nos dois sistemas
    Tv_E = A @ v_E
    Tv_B = T_B @ v_B
    assert_close(Tv_E, np.array([4.0, -1.0]), "Ex 7.2 T(v) em E")
    assert_close(Tv_B, np.array([1.0, -2.0]), "Ex 7.2 [T(v)]_B")
    assert_close(P @ Tv_B, Tv_E, "Ex 7.2 comutatividade")

    # Passo faded: T^5(v)
    T5v_B = np.array([1.0 ** 5, (-2.0) ** 5])  # [1, -32]
    T5v_E_via_B = P @ T5v_B
    T5v_E_direct = np.linalg.matrix_power(A, 5) @ v_E
    assert_close(T5v_E_via_B, np.array([34.0, -31.0]), "Ex 7.2 T^5(v) via B")
    assert_close(T5v_E_via_B, T5v_E_direct, "Ex 7.2 T^5(v) direto")
    print("[OK] Exemplo 7.2 verificado.")


def verify_interactive_lab_values():
    """Confere valores do widget change-of-basis-lab mencionados no predict_prompt."""
    A = np.array([[1.4, 0.6], [0.0, 0.8]])
    bases = {
        "padrao": np.column_stack([[1.6, 0.8], [-0.8, 1.4]]),
        "rotacionada": np.column_stack([[1.2, 0.9], [-0.9, 1.2]]),
        "cisalhada": np.column_stack([[1.5, 0.0], [1.1, 1.2]]),
        "quase_colinear": np.column_stack([[1.6, 0.8], [1.5, 0.95]]),
    }
    v = np.array([1.4, 1.8])
    norm_padrao = None
    for name, P in bases.items():
        T_B = np.linalg.inv(P) @ A @ P
        assert_close(np.trace(T_B), 2.2, "Lab traco {}".format(name))
        assert np.linalg.matrix_rank(T_B) == 2
        v_B = np.linalg.solve(P, v)
        if name == "padrao":
            norm_padrao = float(np.linalg.norm(v_B))
            assert_close(v_B, np.array([85.0 / 72.0, 11.0 / 18.0]), "Lab v_B padrao")
        if name == "quase_colinear":
            assert_close(v_B, np.array([-4.28125, 5.5]), "Lab v_B quase colinear")
            assert np.linalg.norm(v_B) > 5.0 * norm_padrao, "Base quase colinear deve amplificar coordenadas"
            assert np.linalg.cond(P) > 19.0, "Base quase colinear deve ter cond(P) alto"
    print("[OK] Valores do laboratorio interativo verificados.")


def verify_checkpoint_invariants():
    """Checkpoint 7.2: I_2 e S = [[1, 1], [0, 1]] tem mesmo posto e traco, mas nao sao semelhantes."""
    I2 = np.eye(2)
    S = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.linalg.matrix_rank(I2) == np.linalg.matrix_rank(S) == 2
    assert np.trace(I2) == np.trace(S) == 2.0
    # Para qualquer P invertivel, P^-1 I_2 P = I_2 != S
    # Alem disso, dim ker(I_2 - 1*I_2) = 2, mas dim ker(S - 1*I_2) = 1
    assert 2 - np.linalg.matrix_rank(I2 - I2) == 2
    assert 2 - np.linalg.matrix_rank(S - I2) == 1
    print("[OK] Checkpoint 7.2 verificado.")


def verify_codewalk_7():
    """Replica exatamente a logica do bloco codewalk do Cap. 07."""
    A = np.array([[0.0, 2.0], [1.0, -1.0]])
    P = np.array([[2.0, -1.0], [1.0, 1.0]])
    P_inv = np.linalg.inv(P)
    T_B = P_inv @ A @ P

    v = np.array([1.0, 2.0])
    v_B = P_inv @ v
    tv_via_E = P_inv @ (A @ v)
    tv_via_B = T_B @ v_B
    assert_close(tv_via_E, tv_via_B, "Codewalk comutatividade")

    A5_v = np.linalg.matrix_power(A, 5) @ v
    A5_v_diag = P @ (np.linalg.matrix_power(T_B, 5) @ v_B)
    assert_close(A5_v, A5_v_diag, "Codewalk potencia 5")

    assert_close(np.trace(A), np.trace(T_B), "Codewalk traco")
    assert np.linalg.matrix_rank(A) == np.linalg.matrix_rank(T_B)
    for lam in [1.0, -2.0, 0.0]:
        null_A = A.shape[0] - np.linalg.matrix_rank(A - lam * np.eye(2))
        null_TB = T_B.shape[0] - np.linalg.matrix_rank(T_B - lam * np.eye(2))
        assert null_A == null_TB
    print("[OK] Codewalk do Cap. 07 verificado.")


def verify_exercise_1():
    """Exercicio 1 (warmup): T : R^2 -> R^3 em bases nao canonicas."""
    # T(x, y) = (x + 2y, 3x - y, 2x + y)
    # B = (b1=(1,1), b2=(1,-1)), C = (c1=(1,0,0), c2=(1,1,0), c3=(1,1,1))
    M_std = np.array([
        [1.0,  2.0],
        [3.0, -1.0],
        [2.0,  1.0],
    ])
    P_B = np.array([
        [1.0,  1.0],
        [1.0, -1.0],
    ])
    Q_C = np.array([
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
    ])
    # T(b1) = T(1,1) = (3, 2, 3) = 1*c1 - 1*c2 + 3*c3
    # T(b2) = T(1,-1) = (-1, 4, 1) = -5*c1 + 3*c2 + 1*c3
    T_CB_expected = np.array([
        [ 1.0, -5.0],
        [-1.0,  3.0],
        [ 3.0,  1.0],
    ])
    T_CB = np.linalg.inv(Q_C) @ M_std @ P_B
    assert_close(T_CB, T_CB_expected, "Ex 7.1 [T]_{C<-B}")

    # Testar em v = (4, 2) = 3*b1 + 1*b2 -> [v]_B = [3, 1]^T
    v = np.array([4.0, 2.0])
    v_B = np.linalg.solve(P_B, v)
    assert_close(v_B, np.array([3.0, 1.0]), "Ex 7.1 [v]_B")
    Tv_C = T_CB @ v_B
    assert_close(Tv_C, np.array([-2.0, 0.0, 10.0]), "Ex 7.1 [T(v)]_C")
    assert_close(Q_C @ Tv_C, M_std @ v, "Ex 7.1 reconstrucao T(v)")
    assert_close(M_std @ v, np.array([8.0, 10.0, 10.0]), "Ex 7.1 T(v) canonica")
    print("[OK] Exercicio 1 verificado.")


def verify_exercise_2():
    """Exercicio 2 (fading): Mudanca de base em P_2(R) para T(p)(x) = p(x) + x p'(x)."""
    # Base canonica E = (1, x, x^2):
    # T(1) = 1, T(x) = x + x(1) = 2x, T(x^2) = x^2 + x(2x) = 3x^2
    T_E = np.diag([1.0, 2.0, 3.0])

    # Base de Taylor em x0 = 2: B = (1, x-2, (x-2)^2)
    # 1 = 1
    # x - 2 = -2 + x
    # (x - 2)^2 = 4 - 4x + x^2
    P = np.array([
        [1.0, -2.0,  4.0],
        [0.0,  1.0, -4.0],
        [0.0,  0.0,  1.0],
    ])
    # P^-1 expressa (1, x, x^2) em B:
    # 1 = 1
    # x = 2 + (x-2)
    # x^2 = (2 + (x-2))^2 = 4 + 4(x-2) + (x-2)^2
    P_inv_expected = np.array([
        [1.0, 2.0, 4.0],
        [0.0, 1.0, 4.0],
        [0.0, 0.0, 1.0],
    ])
    P_inv = np.linalg.inv(P)
    assert_close(P_inv, P_inv_expected, "Ex 7.2 P^-1")

    # T_B = P^-1 T_E P
    # Checagem direta:
    # T(1) = 1
    # T(x-2) = (x-2) + x(1) = (x-2) + (2 + (x-2)) = 2 + 2(x-2)
    # T((x-2)^2) = (x-2)^2 + x * 2(x-2) = (x-2)^2 + (2 + (x-2))*2(x-2) = 4(x-2) + 3(x-2)^2
    T_B_expected = np.array([
        [1.0, 2.0, 0.0],
        [0.0, 2.0, 4.0],
        [0.0, 0.0, 3.0],
    ])
    T_B = P_inv @ T_E @ P
    assert_close(T_B, T_B_expected, "Ex 7.2 [T]_B")
    assert_close(np.trace(T_B), np.trace(T_E), "Ex 7.2 traco")
    assert np.trace(T_B) == 6.0

    # Acao em p(x) = x^2 -> [p]_B = [4, 4, 1]^T
    # [T(p)]_B = T_B [4, 4, 1]^T = [12, 12, 3]^T = 3 * [4, 4, 1]^T (pois T(x^2) = 3x^2)
    p_B = np.array([4.0, 4.0, 1.0])
    assert_close(T_B @ p_B, np.array([12.0, 12.0, 3.0]), "Ex 7.2 acao em x^2")
    print("[OK] Exercicio 2 verificado.")


def verify_exercise_3():
    """Exercicio 3 (proof): tr(AB - BA) = 0 e tr(P) = posto(P) para projetores."""
    rng = np.random.default_rng(42)
    for n in [2, 3, 4]:
        A = rng.normal(size=(n, n))
        B = rng.normal(size=(n, n))
        assert_close(np.trace(A @ B - B @ A), 0.0, "Ex 7.3 tr(AB - BA) = 0")
    # Projetor obliquo de posto 2 em R^3
    U = np.array([
        [1.0, 2.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
    ])
    D = np.diag([1.0, 1.0, 0.0])
    Proj = U @ D @ np.linalg.inv(U)
    assert_close(Proj @ Proj, Proj, "Ex 7.3 Proj^2 = Proj")
    assert_close(np.trace(Proj), np.linalg.matrix_rank(Proj), "Ex 7.3 tr(Proj) = posto(Proj)")
    print("[OK] Exercicio 3 verificado.")


def verify_exercise_4():
    """Exercicio 4 (interleaved): Base adaptada a Im(T) (+) ker(T) = R^3."""
    # Base adaptada B = (b1, b2, b3) com Im(A) = span{b1, b2} e ker(A) = span{b3}:
    b1 = np.array([1.0, 0.0, 1.0])
    b2 = np.array([0.0, 1.0, 1.0])
    b3 = np.array([1.0, 1.0, 0.0])
    P = np.column_stack([b1, b2, b3])
    assert_close(np.linalg.det(P), -2.0, "Ex 7.4 det(P) = -2")

    T_B_expected = np.array([
        [2.0, 2.0, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    P_inv_expected = 0.5 * np.array([
        [ 1.0, -1.0,  1.0],
        [-1.0,  1.0,  1.0],
        [ 1.0,  1.0, -1.0],
    ])
    assert_close(np.linalg.inv(P), P_inv_expected, "Ex 7.4 P^-1")

    A = P @ T_B_expected @ np.linalg.inv(P)
    A_clean = np.array([
        [ 0.0, 0.0, 2.0],
        [-2.0, 2.0, 2.0],
        [-2.0, 2.0, 4.0],
    ])
    assert_close(A, A_clean, "Ex 7.4 A")

    # Checar ker(A) = span{(1, 1, 0)}
    assert_close(A_clean @ b3, np.zeros(3), "Ex 7.4 A b3 = 0")
    # Checar Im(A) = span{col2, col3} = span{(0, 2, 2), (2, 2, 4)} = span{(1, 0, 1), (0, 1, 1)}
    # De fato: col2 = 2*b2, col3 = 2*b1 + 2*b2!
    assert_close(A_clean[:, 1], 2.0 * b2, "Ex 7.4 col2 = 2 b2")
    assert_close(A_clean[:, 2], 2.0 * b1 + 2.0 * b2, "Ex 7.4 col3 = 2 b1 + 2 b2")
    assert_close(A_clean[:, 0], -2.0 * b2, "Ex 7.4 col1 = -2 b2")

    # Conferir [T]_B = P^-1 A P
    T_B = np.linalg.inv(P) @ A_clean @ P
    assert_close(T_B, T_B_expected, "Ex 7.4 [T]_B")

    # Conferir invariantes: posto = 2, nulidade = 1, traco = 6
    assert np.linalg.matrix_rank(A_clean) == np.linalg.matrix_rank(T_B) == 2
    assert (3 - np.linalg.matrix_rank(A_clean)) == (3 - np.linalg.matrix_rank(T_B)) == 1
    assert_close(np.trace(A_clean), 6.0, "Ex 7.4 tr(A)")
    assert_close(np.trace(T_B), 6.0, "Ex 7.4 tr([T]_B)")

    # Conferir fatoracao PA = LU com pivoteamento parcial (linha 1 <-> linha 2 ou linha 3)
    # Na col 1: |a11|=0, |a21|=2, |a31|=2 -> troca L1 <-> L2
    P_perm = np.array([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    L = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ])
    # Vamos conferir: P_perm @ A_clean = [[-2, 2, 2], [0, 0, 2], [-2, 2, 4]]
    # L3 <- L3 - 1*L1 => [0, 0, 2]. Agora na col 2 todos sao zero abaixo de L1, entao pivô vai para col 3!
    # Em PA = LU para singular: col 2 nao tem pivô, mas se mantivermos L2 com [0, 0, 2] e L3 <- L3 - L2 => [0, 0, 0]!
    U = np.array([
        [-2.0, 2.0, 2.0],
        [ 0.0, 0.0, 2.0],
        [ 0.0, 0.0, 0.0],
    ])
    assert_close(P_perm @ A_clean, L @ U, "Ex 7.4 P_perm A = L U")
    print("[OK] Exercicio 4 verificado.")


if __name__ == "__main__":
    verify_worked_example_7_1()
    verify_worked_example_7_2()
    verify_interactive_lab_values()
    verify_checkpoint_invariants()
    verify_codewalk_7()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    print("Todas as verificacoes do Capitulo 07 passaram com sucesso!")
