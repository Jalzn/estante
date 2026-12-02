"""Verificacao computacional completa do Capitulo 02
(Matrizes como transformacoes lineares, posto, determinante e normas matriciais).

Executa assercoes sobre:
- Armadilha de nao comutatividade (rotacao 90 graus vs. cisalhamento)
- Exemplo 2.1 (espaco-coluna, espaco-nulo e Posto-Nulidade em camada de gargalo 2x3)
- Laboratorio interativo linear-transform-lab (matriz padrao e caso degenerado)
- Exemplo 2.2 (produto interno de Frobenius, traco ciclico e submultiplicatividade)
- Checkpoint de invariancia ortogonal e traco
- Trecho de codewalk executavel (cap02-code-posto-det-ortogonal)
- Exercicios 1 a 5
"""

import math
import numpy as np


def verify_pitfall_noncommutativity() -> None:
    """Confirma que rotacao 90 graus e cisalhamento horizontal nao comutam."""
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    S = np.array([[1.0, 2.0], [0.0, 1.0]])
    RS = R @ S
    SR = S @ R
    assert np.allclose(RS, np.array([[0.0, -1.0], [1.0, 2.0]]), atol=1e-12)
    assert np.allclose(SR, np.array([[2.0, -1.0], [1.0, 0.0]]), atol=1e-12)
    assert not np.allclose(RS, SR)

    # Divisores de zero: A B = 0 com A != 0 e B != 0
    A_nil = np.array([[1.0, 0.0], [0.0, 0.0]])
    B_nil = np.array([[0.0, 0.0], [0.0, 1.0]])
    assert np.allclose(A_nil @ B_nil, np.zeros((2, 2)), atol=1e-12)
    print("[OK] Armadilha: RS != SR e divisores de zero verificados.")


def verify_worked_example_2_1() -> None:
    """Exemplo 2.1: imagem, nucleo e Posto-Nulidade em A (2x3)."""
    A = np.array([[1.0, 2.0, -1.0], [2.0, 4.0, 1.0]])
    rank = int(np.linalg.matrix_rank(A))
    assert rank == 2

    # Base do espaco-nulo: n = [-2, 1, 0]^T
    n = np.array([-2.0, 1.0, 0.0])
    assert np.allclose(A @ n, np.zeros(2), atol=1e-12)

    # Posto + nulidade = d = 3
    nullity = A.shape[1] - rank
    assert nullity == 1
    assert rank + nullity == 3

    # Verifica que colunas 1 e 3 sao LI (determinante != 0)
    sub = A[:, [0, 2]]
    assert math.isclose(float(np.linalg.det(sub)), 3.0, rel_tol=1e-12)
    print(f"[OK] Exemplo 2.1: rank={rank}, nullity={nullity}, det(A[:,[0,2]])=3.0")


def verify_interactive_lab_default() -> None:
    """Confere metricas da matriz inicial e caso colinear do linear-transform-lab."""
    A = np.array([[1.6, 0.8], [0.4, 1.2]])
    x = np.array([1.0, 0.8])
    det_A = float(np.linalg.det(A))
    Ax = A @ x
    assert math.isclose(det_A, 1.6, rel_tol=1e-12)
    assert np.allclose(Ax, np.array([2.24, 1.36]), atol=1e-12)
    assert int(np.linalg.matrix_rank(A)) == 2

    # Caso degenerado: a2 = 0.5 * a1 -> (0.8, 0.2)
    A_deg = np.array([[1.6, 0.8], [0.4, 0.2]])
    assert math.isclose(float(np.linalg.det(A_deg)), 0.0, abs_tol=1e-12)
    assert int(np.linalg.matrix_rank(A_deg)) == 1
    n_deg = np.array([1.0, -2.0])
    assert np.allclose(A_deg @ n_deg, np.zeros(2), atol=1e-12)
    print(f"[OK] Lab linear-transform-lab: det={det_A:.2f}, Ax={Ax}, degenerado det=0")


def verify_worked_example_2_2() -> None:
    """Exemplo 2.2: Frobenius, traco ciclico e submultiplicatividade (igualdade vs. estrita)."""
    A = np.diag([3.0, 1.0])
    Q = np.array([[0.0, -1.0], [1.0, 0.0]])
    B = np.diag([1.0, 2.0])

    # Produto interno de Frobenius e norma de Frobenius
    frob_inner = float(np.trace(A.T @ B))
    assert math.isclose(frob_inner, 5.0, rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(A, ord="fro")), math.sqrt(10.0), rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(B, ord="fro")), math.sqrt(5.0), rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(Q, ord="fro")), math.sqrt(2.0), rel_tol=1e-12)

    # Propriedade ciclica do traco em produto nao comutativo
    M1 = A @ Q
    M2 = Q @ A
    assert not np.allclose(M1, M2)
    assert math.isclose(float(np.trace(M1)), float(np.trace(M2)), abs_tol=1e-12)
    assert math.isclose(float(np.trace(M1)), 0.0, abs_tol=1e-12)

    # Submultiplicatividade: desigualdade estrita em AB vs. igualdade em AQB
    nA = float(np.linalg.norm(A, ord=2))
    nB = float(np.linalg.norm(B, ord=2))
    nQ = float(np.linalg.norm(Q, ord=2))
    nAB = float(np.linalg.norm(A @ B, ord=2))
    nAQB = float(np.linalg.norm(A @ Q @ B, ord=2))

    assert math.isclose(nA, 3.0, rel_tol=1e-12)
    assert math.isclose(nB, 2.0, rel_tol=1e-12)
    assert math.isclose(nQ, 1.0, rel_tol=1e-12)
    assert math.isclose(nAB, 3.0, rel_tol=1e-12)
    assert nAB < nA * nB
    assert math.isclose(nAQB, 6.0, rel_tol=1e-12)
    assert math.isclose(nAQB, nA * nQ * nB, rel_tol=1e-12)
    print(f"[OK] Exemplo 2.2: <A,B>_F={frob_inner:.1f}, ||AB||_2={nAB:.1f} < 6.0 = ||AQB||_2")


def verify_codewalk() -> None:
    """Executa exatamente a logica do bloco codewalk cap02-code-posto-det-ortogonal."""
    A = np.array([[1.6, 0.8], [0.4, 1.2]])
    x = np.array([1.0, 0.8])

    # Visao por colunas vs. visao por linhas
    ax_col = x[0] * A[:, 0] + x[1] * A[:, 1]
    ax_row = np.array([np.dot(A[0], x), np.dot(A[1], x)])
    assert np.allclose(ax_col, A @ x)
    assert np.allclose(ax_row, A @ x)

    # Posto, determinante e ortogonalidade (rotacao por theta)
    theta = np.pi / 3.0
    Q = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    assert np.allclose(Q.T @ Q, np.eye(2), atol=1e-12)
    assert np.isclose(abs(np.linalg.det(Q)), 1.0)
    assert np.isclose(np.linalg.norm(Q @ x), np.linalg.norm(x))

    # Produto interno de Frobenius, traco ciclico e submultiplicatividade
    B = np.array([[2.0, -1.0], [0.5, 1.5]])
    frob_inner = np.trace(A.T @ B)
    assert np.isclose(frob_inner, np.sum(A * B))
    assert np.isclose(np.trace(A @ B), np.trace(B @ A))

    norm_AB = np.linalg.norm(A @ B, ord=2)
    bound_AB = np.linalg.norm(A, ord=2) * np.linalg.norm(B, ord=2)
    assert norm_AB <= bound_AB + 1e-12
    print(f"[OK] Codewalk cap02: det(A)={np.linalg.det(A):.2f}, ||AB||_2={norm_AB:.4f} <= {bound_AB:.4f}")


def verify_exercise_1() -> None:
    """Exercicio 1 (warmup): visao por colunas/linhas, determinante e inversa."""
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    B = np.array([[2.0, -4.0], [-1.0, 2.0]])
    x = np.array([3.0, -2.0])

    assert np.allclose(A @ x, np.array([4.0, -3.0]), atol=1e-12)
    assert math.isclose(float(np.linalg.det(A)), 5.0, rel_tol=1e-12)
    A_inv = np.array([[3.0, -1.0], [-1.0, 2.0]]) / 5.0
    assert np.allclose(A @ A_inv, np.eye(2), atol=1e-12)

    assert math.isclose(float(np.linalg.det(B)), 0.0, abs_tol=1e-12)
    assert int(np.linalg.matrix_rank(B)) == 1
    assert np.allclose(B @ np.array([2.0, 1.0]), np.zeros(2), atol=1e-12)
    print("[OK] Exercicio 1 verificado.")


def verify_exercise_2() -> None:
    """Exercicio 2 (fading): escalonamento, posto e base do nucleo em matriz 3x4."""
    A = np.array([
        [1.0, -2.0, 1.0, 3.0],
        [2.0, -4.0, 3.0, 8.0],
        [-1.0, 2.0, 0.0, -1.0],
    ])
    assert int(np.linalg.matrix_rank(A)) == 2

    # Forma escalonada reduzida:
    # R1: [1, -2, 0, 1], R2: [0, 0, 1, 2], R3: [0, 0, 0, 0]
    # Variaveis livres: x2 = s, x4 = t => x1 = 2s - t, x3 = -2t
    n1 = np.array([2.0, 1.0, 0.0, 0.0])
    n2 = np.array([-1.0, 0.0, -2.0, 1.0])
    assert np.allclose(A @ n1, np.zeros(3), atol=1e-12)
    assert np.allclose(A @ n2, np.zeros(3), atol=1e-12)
    assert int(np.linalg.matrix_rank(np.column_stack([n1, n2]))) == 2
    print("[OK] Exercicio 2 verificado (rank=2, nullity=2).")


def verify_exercise_3() -> None:
    """Exercicio 3 (application): gargalo linear e cota submultiplicativa em composicao."""
    # W1: R^3 -> R^2 (projecao nos 2 primeiros eixos escalada), W2: R^2 -> R^3
    W1 = np.array([[1.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
    theta = math.pi / 4.0
    c, s = math.cos(theta), math.sin(theta)
    Q3 = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    W2 = np.array([[2.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    W_eq = Q3 @ W2 @ W1

    assert int(np.linalg.matrix_rank(W_eq)) == 2
    assert math.isclose(float(np.linalg.det(W_eq)), 0.0, abs_tol=1e-12)
    assert np.allclose(W_eq @ np.array([0.0, 0.0, 1.0]), np.zeros(3), atol=1e-12)

    # Normas espectrais exatas
    assert math.isclose(float(np.linalg.norm(Q3, ord=2)), 1.0, rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(W2, ord=2)), 2.0, rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(W1, ord=2)), 1.5, rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(W_eq, ord=2)), 3.0, rel_tol=1e-12)

    # Cota para ||x||_2 = 4: ||W_eq x||_2 <= 1 * 2 * 1.5 * 4 = 12
    x_worst = np.array([4.0, 0.0, 0.0])
    assert math.isclose(float(np.linalg.norm(W_eq @ x_worst, ord=2)), 12.0, rel_tol=1e-12)
    print("[OK] Exercicio 3 verificado: rank(W_eq)=2, ||W_eq||_2=3.0, max ||y||_2=12.0.")


def verify_exercise_4() -> None:
    """Exercicio 4 (proof): validacao numerica de invariancia Frobenius e cota de posto."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 5))
    B = rng.normal(size=(4, 5))
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))

    inner_orig = float(np.trace(A.T @ B))
    inner_rot = float(np.trace((Q @ A).T @ (Q @ B)))
    assert math.isclose(inner_orig, inner_rot, rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(Q @ A, ord="fro")), float(np.linalg.norm(A, ord="fro")), rel_tol=1e-12)

    # Cota de posto para produto
    M = rng.normal(size=(5, 2)) @ rng.normal(size=(2, 4))  # rank <= 2
    N = rng.normal(size=(4, 3)) @ rng.normal(size=(3, 6))  # rank <= 3
    assert int(np.linalg.matrix_rank(M @ N)) <= min(int(np.linalg.matrix_rank(M)), int(np.linalg.matrix_rank(N)))
    print("[OK] Exercicio 4 verificado.")


def verify_exercise_5() -> None:
    """Exercicio 5 (interleaved cap01 + cap02): projetor ortogonal P = u u^T."""
    u = np.array([0.6, 0.8])
    assert math.isclose(float(np.linalg.norm(u, ord=2)), 1.0, rel_tol=1e-12)
    P = np.outer(u, u)
    expected_P = np.array([[0.36, 0.48], [0.48, 0.64]])
    assert np.allclose(P, expected_P, atol=1e-12)

    # Idempotencia, posto, nucleo, determinante
    assert np.allclose(P @ P, P, atol=1e-12)
    assert int(np.linalg.matrix_rank(P)) == 1
    assert math.isclose(float(np.linalg.det(P)), 0.0, abs_tol=1e-12)
    v_ker = np.array([-0.8, 0.6])
    assert np.allclose(P @ v_ker, np.zeros(2), atol=1e-12)

    # Normas Frobenius e espectral
    assert math.isclose(float(np.linalg.norm(P, ord="fro")), 1.0, rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(P, ord=2)), 1.0, rel_tol=1e-12)

    # Teste em x = [5, 0]^T: Px = [1.8, 2.4]^T, ||Px||_2 = 3.0 <= 5.0
    x = np.array([5.0, 0.0])
    Px = P @ x
    assert np.allclose(Px, np.array([1.8, 2.4]), atol=1e-12)
    assert math.isclose(float(np.linalg.norm(Px, ord=2)), 3.0, rel_tol=1e-12)
    assert math.isclose(float(np.dot(Px, x - Px)), 0.0, abs_tol=1e-12)
    print("[OK] Exercicio 5 verificado: P^2=P, rank=1, ||P||_F=||P||_2=1.0.")


if __name__ == "__main__":
    verify_pitfall_noncommutativity()
    verify_worked_example_2_1()
    verify_interactive_lab_default()
    verify_worked_example_2_2()
    verify_codewalk()
    verify_exercise_1()
    verify_exercise_2()
    verify_exercise_3()
    verify_exercise_4()
    verify_exercise_5()
    print("Todas as verificacoes do Capitulo 02 passaram com sucesso.")
