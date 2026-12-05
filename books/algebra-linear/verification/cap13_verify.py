"""Verificacao computacional de todos os exemplos, tabelas, checkpoints, codewalk e exercicios do cap13.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def axler_find_eigenpair(A, v0):
    """Encontra um par (autovalor, autovetor) sobre C via dependencia linear de (v0, Av0, ..., A^n v0).

    Implementacao construtiva da demonstracao de Axler sem determinantes.
    """
    A = np.asarray(A, dtype=complex)
    v = np.asarray(v0, dtype=complex)
    n = A.shape[0]

    # Constroi a orbita (v, Av, ..., A^k v) ate atingir dependencia linear
    cols = [v]
    for k in range(1, n + 1):
        v_next = A @ cols[-1]
        M = np.column_stack(cols)
        # Resolve min ||M c - v_next||_2; se residuo ~ 0, v_next esta no span anterior
        c, _, _, _ = np.linalg.lstsq(M, v_next, rcond=None)
        if np.linalg.norm(M @ c - v_next) < 1e-10:
            # Polinomio monico: A^k v - sum_{j=0}^{k-1} c_j A^j v = 0
            # np.roots espera coeficientes em potencias decrescentes
            poly_desc = np.concatenate(([1.0], -c[::-1]))
            roots = np.roots(poly_desc)
            # Aplica os fatores (A - lambda_j I) ate o ultimo vetor nao nulo antes de zerar
            w = v.copy()
            for idx, lam in enumerate(roots):
                w_next = (A - lam * np.eye(n, dtype=complex)) @ w
                if np.linalg.norm(w_next) < 1e-9:
                    return lam, w / np.linalg.norm(w)
                w = w_next
            raise RuntimeError("Fatoracao nao produziu autovetor.")
        cols.append(v_next)
    raise RuntimeError("Orbita nao se tornou linearmente dependente.")


def verify_worked_example_13_1():
    """Exemplo 13.1: Derivacao em P_3(R) e matriz 3x3 com subespaco invariante e defeito."""
    # Matriz da derivacao D na base canonica (1, t, t^2, t^3)
    D = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    eigs_D = np.linalg.eigvals(D)
    assert np.allclose(eigs_D, np.zeros(4))
    assert np.linalg.matrix_rank(D) == 3  # dim ker(D) = 4 - 3 = 1

    # Parte B: matriz 3x3
    A = np.array(
        [
            [3.0, 1.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, -2.0],
        ]
    )
    # Invariancia de U = span(e1, e2): terceira entrada de A e1 e A e2 e zero
    assert np.isclose((A @ np.array([1.0, 0.0, 0.0]))[2], 0.0)
    assert np.isclose((A @ np.array([0.0, 1.0, 0.0]))[2], 0.0)
    # Autovalores e multiplicidades geometricas
    assert np.linalg.matrix_rank(A - 3.0 * np.eye(3)) == 2  # mg(3) = 1
    assert np.linalg.matrix_rank(A + 2.0 * np.eye(3)) == 2  # mg(-2) = 1
    assert np.allclose(A @ np.array([1.0, 0.0, 0.0]), 3.0 * np.array([1.0, 0.0, 0.0]))
    assert np.allclose(A @ np.array([0.0, 0.0, 1.0]), -2.0 * np.array([0.0, 0.0, 1.0]))
    print("[OK] verify_worked_example_13_1")


def verify_worked_example_13_2():
    """Exemplo 13.2: Metodo de Axler construtivo em A = [[1, -1], [1, 1]]."""
    A = np.array([[1.0, -1.0], [1.0, 1.0]], dtype=complex)
    v = np.array([1.0, 0.0], dtype=complex)
    Av = A @ v
    A2v = A @ Av
    assert np.allclose(Av, np.array([1.0, 1.0]))
    assert np.allclose(A2v, np.array([0.0, 2.0]))
    assert np.allclose(A2v - 2.0 * Av + 2.0 * v, np.zeros(2))

    lam1 = 1.0 + 1.0j
    lam2 = 1.0 - 1.0j
    w = (A - lam2 * np.eye(2)) @ v
    assert np.allclose(w, np.array([1.0j, 1.0]))
    assert np.allclose(A @ w, lam1 * w)

    lam_found, vec_found = axler_find_eigenpair(A, v)
    assert np.allclose(A @ vec_found, lam_found * vec_found)
    print("[OK] verify_worked_example_13_2")


def verify_three_regimes_r2_and_animation():
    """Os 3 casos canonicos em R^2 (harmonizados com a animacao Manim)."""
    # Caso 1: Diagonalizavel A1 = P diag(2, 0.5) P^{-1}
    P = np.array([[2.0, -1.0], [1.0, 1.0]])
    A1 = P @ np.diag([2.0, 0.5]) @ np.linalg.inv(P)
    assert np.allclose(A1, np.array([[1.5, 1.0], [0.5, 1.0]]))

    v1 = np.array([2.0, 1.0])
    v2 = np.array([-1.0, 1.0])
    assert np.allclose(A1 @ v1, 2.0 * v1)
    assert np.allclose(A1 @ v2, 0.5 * v2)

    # Vetor w = (0, 1)^T = (1/3) v1 + (2/3) v2
    w = np.array([0.0, 1.0])
    assert np.allclose((1.0 / 3.0) * v1 + (2.0 / 3.0) * v2, w)
    A1_w = A1 @ w
    assert np.allclose(A1_w, np.array([1.0, 1.0]))
    # Convergencia direcional para E(2)
    w10 = np.linalg.matrix_power(A1, 10) @ w
    w10_unit = w10 / np.linalg.norm(w10)
    v1_unit = v1 / np.linalg.norm(v1)
    assert np.linalg.norm(w10_unit - v1_unit) < 1e-5

    # Caso 2: Rotacao pura R_theta (theta = pi/3 e pi/2)
    for theta in (math.pi / 3.0, math.pi / 2.0):
        R = np.array(
            [
                [math.cos(theta), -math.sin(theta)],
                [math.sin(theta), math.cos(theta)],
            ],
            dtype=complex,
        )
        vp = np.array([1.0, -1.0j])
        vm = np.array([1.0, 1.0j])
        assert np.allclose(R @ vp, np.exp(1.0j * theta) * vp)
        assert np.allclose(R @ vm, np.exp(-1.0j * theta) * vm)

    # Caso especial theta = pi: R_pi = -I_2
    R_pi = np.array([[-1.0, 0.0], [0.0, -1.0]])
    assert np.allclose(R_pi, -np.eye(2))

    # Caso 3: Cisalhamento horizontal S_k
    S1 = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.allclose(np.linalg.eigvals(S1), np.array([1.0, 1.0]))
    assert np.linalg.matrix_rank(S1 - np.eye(2)) == 1  # mg(1) = 1 < 2
    assert np.allclose(S1 @ np.array([1.0, 0.0]), np.array([1.0, 0.0]))
    print("[OK] verify_three_regimes_r2_and_animation")


def verify_pitfall_gaussian_elimination():
    """Armadilha 13.1: Eliminacao gaussiana nao preserva autovalores."""
    A = np.array([[1.0, 2.0], [2.0, 1.0]])
    E = np.array([[1.0, 0.0], [-2.0, 1.0]])
    U = E @ A
    assert np.allclose(U, np.array([[1.0, 2.0], [0.0, -3.0]]))
    assert np.allclose(sorted(np.linalg.eigvals(A)), [-1.0, 3.0])
    assert np.allclose(sorted(np.linalg.eigvals(U)), [-3.0, 1.0])
    print("[OK] verify_pitfall_gaussian_elimination")


def verify_exercises_cap13():
    """Exercicios 1 a 4 do cap13."""
    # Exercicio 1: espectro, autoespacos e multiplicidades geometricas
    A1 = np.array([[4.0, 1.0], [2.0, 3.0]])
    assert np.allclose(A1 @ np.array([1.0, 1.0]), 5.0 * np.array([1.0, 1.0]))
    assert np.allclose(A1 @ np.array([1.0, -2.0]), 2.0 * np.array([1.0, -2.0]))
    assert np.isclose(np.trace(A1), 7.0)
    assert np.isclose(np.linalg.det(A1), 10.0)

    B1 = np.array(
        [
            [2.0, 1.0, 4.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    assert np.linalg.matrix_rank(B1 - 2.0 * np.eye(3)) == 2  # mg(2) = 1
    assert np.linalg.matrix_rank(B1 + 1.0 * np.eye(3)) == 2  # mg(-1) = 1
    assert np.allclose(B1 @ np.array([1.0, 0.0, 0.0]), 2.0 * np.array([1.0, 0.0, 0.0]))
    assert np.allclose(
        B1 @ np.array([-4.0, 0.0, 3.0]), -1.0 * np.array([-4.0, 0.0, 3.0])
    )

    # Exercicio 2 (fading): Metodo de Axler construtivo em 3x3
    A2 = np.array(
        [
            [1.0, 2.0, 0.0],
            [0.0, 3.0, 0.0],
            [1.0, -1.0, 2.0],
        ]
    )
    v = np.array([1.0, 0.0, 0.0])
    Av = A2 @ v
    A2v = A2 @ Av
    assert np.allclose(Av, np.array([1.0, 0.0, 1.0]))
    assert np.allclose(A2v, np.array([1.0, 0.0, 3.0]))
    assert np.allclose(A2v - 3.0 * Av + 2.0 * v, np.zeros(3))

    w1 = (A2 - np.eye(3)) @ v
    w2 = (A2 - 2.0 * np.eye(3)) @ v
    assert np.allclose(w1, np.array([0.0, 0.0, 1.0]))
    assert np.allclose(A2 @ w1, 2.0 * w1)
    assert np.allclose(w2, np.array([-1.0, 0.0, 1.0]))
    assert np.allclose(A2 @ w2, 1.0 * w2)

    # Exercicio 3 (prova): checagem numerica de sanidade (projetor, involucao, inversa)
    P_proj = np.array([[1.0, 2.0], [0.0, 0.0]])
    assert np.allclose(P_proj @ P_proj, P_proj)
    assert np.allclose(sorted(np.linalg.eigvals(P_proj)), [0.0, 1.0])

    J_inv = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(J_inv @ J_inv, np.eye(2))
    assert np.allclose(sorted(np.linalg.eigvals(J_inv)), [-1.0, 1.0])

    T_inv = np.array([[4.0, 1.0], [2.0, 3.0]])
    assert np.allclose(sorted(np.linalg.eigvals(np.linalg.inv(T_inv))), [0.2, 0.5])

    # Exercicio 4 (intercalado cap07 + cap12 + cap13): rotacao + eixo real conjugados
    B4 = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 3.0],
        ]
    )
    P4 = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    A4 = P4 @ B4 @ np.linalg.inv(P4)
    A4_exp = np.array(
        [
            [0.0, -1.0, 3.0],
            [1.0, 0.0, -1.0],
            [0.0, 0.0, 3.0],
        ]
    )
    assert np.allclose(A4, A4_exp)
    assert np.isclose(np.linalg.det(A4), 3.0)
    assert np.isclose(np.trace(A4), 3.0)

    v_real = np.array([1.0, 0.0, 1.0])
    assert np.allclose(A4 @ v_real, 3.0 * v_real)

    # Plano U = span(e1, e2) e A4-invariante com restricao R_{pi/2}
    assert np.allclose(A4[:, :2], np.array([[0.0, -1.0], [1.0, 0.0], [0.0, 0.0]]))
    vc_plus = np.array([1.0, -1.0j, 0.0])
    vc_minus = np.array([1.0, 1.0j, 0.0])
    assert np.allclose(A4 @ vc_plus, 1.0j * vc_plus)
    assert np.allclose(A4 @ vc_minus, -1.0j * vc_minus)
    print("[OK] verify_exercises_cap13")


if __name__ == "__main__":
    verify_worked_example_13_1()
    verify_worked_example_13_2()
    verify_three_regimes_r2_and_animation()
    verify_pitfall_gaussian_elimination()
    verify_exercises_cap13()
    print("ALL CAP13 VERIFICATIONS PASSED")
