"""Verificacao computacional de todos os exemplos, checkpoints e exercicios do cap23.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
"""

import math
import numpy as np


def verify_ex_23_1_grafo_halter():
    """Exemplo 23.1: Grafo haltere de 6 vertices (dois K_3 unidos pela ponte {3, 4})."""
    # Arestas (0-indexed): {0,1}, {0,2}, {1,2}, {2,3}, {3,4}, {3,5}, {4,5}
    edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)]
    n = 6
    m = len(edges)
    B = np.zeros((m, n), dtype=float)
    A = np.zeros((n, n), dtype=float)
    for k, (i, j) in enumerate(edges):
        B[k, i] = 1.0
        B[k, j] = -1.0
        A[i, j] = 1.0
        A[j, i] = 1.0
    D = np.diag(A.sum(axis=1))
    L = D - A
    assert np.allclose(L, B.T @ B, atol=1e-14)

    eigvals, eigvecs = np.linalg.eigh(L)
    # Autovalores exatos pela simetria:
    # 0, (5 - sqrt(17))/2, 3, 3, 3, (5 + sqrt(17))/2
    lam2_exact = 0.5 * (5.0 - math.sqrt(17.0))
    lam6_exact = 0.5 * (5.0 + math.sqrt(17.0))
    expected = np.sort([0.0, lam2_exact, 3.0, 3.0, 3.0, lam6_exact])
    assert np.allclose(eigvals, expected, atol=1e-12)

    # Vetor de Fiedler v2 (escolhemos sinal positivo na segunda comunidade {4,5,6})
    v2 = eigvecs[:, 1]
    if v2[3] < 0:
        v2 = -v2
    # Relacao exata: (a, a, b, -b, -a, -a) com a/b = 2 / (2 - lam2) = (sqrt(17) + 1) / 4?
    # Conferindo equacao (1 - lam2)*a - b = 0? No vertice 0: grau 2, vizinhos 1(a) e 2(b) -> 2a - a - b = a - b = lam2 * a => b = (1 - lam2) a!
    # E no vertice 2: grau 3, vizinhos 0(a), 1(a), 3(-b) -> 3b - 2a + b = 4b - 2a = lam2 * b => (4 - lam2) b = 2a
    # Produto: (1 - lam2)(4 - lam2) = 2 => lam2^2 - 5 lam2 + 2 = 0 => lam2 = (5 - sqrt(17))/2!
    ratio_b_over_a = 1.0 - lam2_exact  # (sqrt(17) - 3) / 2
    assert math.isclose(v2[2] / v2[0], ratio_b_over_a, rel_tol=1e-10)
    assert np.all(v2[:3] < 0) and np.all(v2[3:] > 0)

    # Verifica quociente de Rayleigh
    rayleigh = float((v2 @ L @ v2) / (v2 @ v2))
    assert math.isclose(rayleigh, lam2_exact, rel_tol=1e-12)

    # Checkpoint 1: removendo a ponte {2, 3}
    L_disc = L.copy()
    L_disc[2, 2] -= 1.0
    L_disc[3, 3] -= 1.0
    L_disc[2, 3] = 0.0
    L_disc[3, 2] = 0.0
    eigs_disc = np.linalg.eigvalsh(L_disc)
    assert np.allclose(eigs_disc, np.array([0.0, 0.0, 3.0, 3.0, 3.0, 3.0]), atol=1e-12)

    return {
        "eigvals": eigvals,
        "lam2": lam2_exact,
        "lam6": lam6_exact,
        "v2": v2,
        "ratio_b_over_a": ratio_b_over_a,
    }


def verify_ex_23_2_kronecker_grade():
    """Exemplo 23.2: Laplaciano da grade 2 x 3 via soma de Kronecker L_{P2} (+) L_{P3}."""
    L_P2 = np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=float)
    L_P3 = np.array(
        [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]], dtype=float
    )
    eigs_P2 = np.linalg.eigvalsh(L_P2)  # [0, 2]
    eigs_P3 = np.linalg.eigvalsh(L_P3)  # [0, 1, 3]
    assert np.allclose(eigs_P2, np.array([0.0, 2.0]), atol=1e-14)
    assert np.allclose(eigs_P3, np.array([0.0, 1.0, 3.0]), atol=1e-14)

    L_grid = np.kron(L_P2, np.eye(3)) + np.kron(np.eye(2), L_P3)
    eigs_grid = np.linalg.eigvalsh(L_grid)
    expected = np.sort([a + b for a in [0.0, 2.0] for b in [0.0, 1.0, 3.0]])
    # [0, 1, 2, 3, 3, 5]
    assert np.allclose(eigs_grid, expected, atol=1e-13)
    assert np.allclose(expected, np.array([0.0, 1.0, 2.0, 3.0, 3.0, 5.0]), atol=1e-14)

    # Verifica tambem espectro do produto de Kronecker L_P2 (x) L_P3
    eigs_prod = np.sort(np.linalg.eigvalsh(np.kron(L_P2, L_P3)))
    expected_prod = np.sort([a * b for a in [0.0, 2.0] for b in [0.0, 1.0, 3.0]])
    assert np.allclose(eigs_prod, expected_prod, atol=1e-13)
    return {"eigs_grid": eigs_grid}


def verify_exercises_cap23():
    """Verifica todos os exercicios do cap23."""
    # Exercicio 1 (warmup): Ciclo C_4
    A_c4 = np.array(
        [
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    L_c4 = 2.0 * np.eye(4) - A_c4
    B_c4 = np.array(
        [
            [1.0, -1.0, 0.0, 0.0],
            [0.0, 1.0, -1.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [-1.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    assert np.allclose(L_c4, B_c4.T @ B_c4, atol=1e-14)
    eigs_c4 = np.linalg.eigvalsh(L_c4)
    assert np.allclose(eigs_c4, np.array([0.0, 2.0, 2.0, 4.0]), atol=1e-13)
    x_test = np.array([1.0, 3.0, 2.0, 0.0], dtype=float)
    q_form = float(x_test @ L_c4 @ x_test)
    q_sum = (1 - 3) ** 2 + (3 - 2) ** 2 + (2 - 0) ** 2 + (0 - 1) ** 2
    assert math.isclose(q_form, float(q_sum), rel_tol=1e-14)
    assert math.isclose(q_form, 10.0, rel_tol=1e-14)

    # Exercicio 2 (fading): Equacao de Sylvester A X + X B = C via Kronecker
    A = np.array([[2.0, 1.0], [0.0, 3.0]], dtype=float)
    B = np.array([[1.0, 0.0], [1.0, 4.0]], dtype=float)
    C = np.array([[4.0, 2.0], [6.0, 14.0]], dtype=float)
    # Sistema: (I_2 (x) A + B^T (x) I_2) vec(X) = vec(C), usando ordem column-major ('F')
    M = np.kron(np.eye(2), A) + np.kron(B.T, np.eye(2))
    vec_C = C.reshape(-1, order="F")
    vec_X = np.linalg.solve(M, vec_C)
    X = vec_X.reshape((2, 2), order="F")
    assert np.allclose(X, np.array([[1.0, 0.0], [1.0, 2.0]], dtype=float), atol=1e-13)
    assert np.allclose(A @ X + X @ B, C, atol=1e-13)
    # Verifica identidade vec(AXB) = (B^T (x) A) vec(X)
    lhs = (A @ X @ B).reshape(-1, order="F")
    rhs = np.kron(B.T, A) @ vec_X
    assert np.allclose(lhs, rhs, atol=1e-13)
    # Verifica autovalores de M: somas {2,3} + {1,4} = {3, 4, 6, 7}
    eigs_M = np.sort(np.linalg.eigvals(M).real)
    assert np.allclose(eigs_M, np.array([3.0, 4.0, 6.0, 7.0]), atol=1e-12)

    # Exercicio 4 (interleaved): Difusao do calor dx/dt = -L x no grafo caminho P_3
    L_P3 = np.array(
        [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]], dtype=float
    )
    x0 = np.array([4.0, 1.0, 1.0], dtype=float)
    # Media = 2.0 -> x(inf) = [2, 2, 2]^T
    # Decomposicao nos autovetores ortonormais de L_P3:
    # v1 = [1,1,1]/sqrt(3) (l1=0), v2 = [1,0,-1]/sqrt(2) (l2=1), v3 = [1,-2,1]/sqrt(6) (l3=3)
    v1 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    v2 = np.array([1.0, 0.0, -1.0]) / math.sqrt(2.0)
    v3 = np.array([1.0, -2.0, 1.0]) / math.sqrt(6.0)
    c1, c2, c3 = float(x0 @ v1), float(x0 @ v2), float(x0 @ v3)
    t = 2.0
    xt = c1 * v1 + c2 * math.exp(-1.0 * t) * v2 + c3 * math.exp(-3.0 * t) * v3
    # Conservacao da soma
    assert math.isclose(float(xt.sum()), float(x0.sum()), rel_tol=1e-13)
    # Distancia a media <= e^{-lam2 * t} ||x0 - x_bar||_2
    x_bar = np.full(3, 2.0)
    assert float(np.linalg.norm(xt - x_bar, 2)) <= math.exp(-1.0 * t) * float(np.linalg.norm(x0 - x_bar, 2)) + 1e-14

    return {"X_sylvester": X, "xt_heat": xt}


def main():
    ex1 = verify_ex_23_1_grafo_halter()
    ex2 = verify_ex_23_2_kronecker_grade()
    ex_res = verify_exercises_cap23()

    print("Ex 23.1 eigvals:", np.round(ex1["eigvals"], 6))
    print("Ex 23.1 v2:", np.round(ex1["v2"], 5), "b/a =", f"{ex1['ratio_b_over_a']:.6f}")
    print("Ex 23.2 grid eigvals:", ex2["eigs_grid"])
    print("Ex 23 Ex2 Sylvester X =\n", np.round(ex_res["X_sylvester"], 6))
    print("Ex 23 Ex4 heat x(2) =", np.round(ex_res["xt_heat"], 6))
    print("CAP23_VERIFY_OK")


if __name__ == "__main__":
    main()
