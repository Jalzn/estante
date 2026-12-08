"""Verificacao computacional do Capitulo 12: Geometria dos MLPs ReLU.

Valida numericamente:
- Exemplo trabalhado 12.1 (particao exata em R^2, colapso afim e padrao impossivel);
- Teorema de Zaslavsky (recorrencia e contagem exata em 1 camada oculta);
- Tabela comparativa de orcamento fixo N = 24 neuronios (rasa vs. profunda, Montufar et al.);
- Bloco codewalk executavel (colapso afim local e amostragem em grade 2D: profundidade 1 vs. 2);
- Checkpoint de 10 retas em R^2 e checkpoint de vieses nulos (arranjo central);
- Exercicios 12.1 a 12.5.
"""

from __future__ import annotations

import math
import numpy as np


def zaslavsky(m: int, d: int) -> int:
    """Numero maximo de regioes de m hiperplanos em posicao geral em R^d."""
    return sum(math.comb(m, j) for j in range(min(m, d) + 1))


def central_regions(m: int, d: int) -> int:
    """Numero maximo de regioes de m hiperplanos pela origem em posicao geral em R^d."""
    if m == 0:
        return 1
    return 2 * sum(math.comb(m - 1, j) for j in range(min(m - 1, d - 1) + 1))


def montufar_lower_bound(d: int, widths) -> int:
    """Limitante inferior de Montufar et al. (2014) para larguras m_l >= d."""
    prod = 1
    for m_l in widths[:-1]:
        assert m_l >= d, "Cada camada oculta deve satisfazer m_l >= d"
        prod *= (m_l // d) ** d
    return prod * zaslavsky(widths[-1], d)


def verify_worked_example_1() -> None:
    """Exemplo 6.1: MLP ReLU 1 camada (d=2, m=3) com colapso afim e padrao impossivel."""
    W1 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b1 = np.array([0.0, 0.0, -1.0])
    W2 = np.array([[2.0, -1.0, 3.0]])
    b2 = np.array([1.0])

    def mlp(x: np.ndarray) -> float:
        h = np.maximum(0.0, W1 @ x + b1)
        return float((W2 @ h + b2)[0])

    # Ponto 1: x = [0.4, 0.8] -> padrao (1, 1, 1)
    x1 = np.array([0.4, 0.8])
    z1 = W1 @ x1 + b1
    assert np.allclose(z1, [0.4, 0.8, 0.2])
    a1 = (z1 > 0.0).astype(float)
    assert np.array_equal(a1, [1.0, 1.0, 1.0])
    D1 = np.diag(a1)
    A1 = W2 @ D1 @ W1
    c1 = W2 @ D1 @ b1 + b2
    assert np.allclose(A1, [[5.0, 2.0]])
    assert np.allclose(c1, [-2.0])
    y1_direct = mlp(x1)
    y1_affine = float((A1 @ x1 + c1)[0])
    assert abs(y1_direct - 1.6) < 1e-12
    assert abs(y1_direct - y1_affine) < 1e-12

    # Ponto 2 (passo faded): x' = [0.2, 0.3] -> padrao (1, 1, 0)
    x2 = np.array([0.2, 0.3])
    z2 = W1 @ x2 + b1
    assert np.allclose(z2, [0.2, 0.3, -0.5])
    a2 = (z2 > 0.0).astype(float)
    assert np.array_equal(a2, [1.0, 1.0, 0.0])
    D2 = np.diag(a2)
    A2 = W2 @ D2 @ W1
    c2 = W2 @ D2 @ b1 + b2
    assert np.allclose(A2, [[2.0, -1.0]])
    assert np.allclose(c2, [1.0])
    y2_direct = mlp(x2)
    y2_affine = float((A2 @ x2 + c2)[0])
    assert abs(y2_direct - 1.1) < 1e-12
    assert abs(y2_direct - y2_affine) < 1e-12

    # Verificacao de todas as regioes existentes na grade [-2, 2]^2
    grid_1d = np.linspace(-2.0, 2.0, 201)
    gx, gy = np.meshgrid(grid_1d, grid_1d)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    Z = pts @ W1.T + b1
    # Excluir pontos exatamente sobre hiperplanos
    mask_interior = np.all(np.abs(Z) > 1e-9, axis=1)
    patterns = (Z[mask_interior] > 0.0).astype(int)
    unique_patterns = set(map(tuple, patterns))
    assert len(unique_patterns) == 7 == zaslavsky(3, 2)
    assert (0, 0, 1) not in unique_patterns


def verify_zaslavsky_recurrence_and_checkpoints() -> None:
    """Valida a recorrencia de Zaslavsky e os numeros dos checkpoints."""
    for d in range(1, 7):
        assert zaslavsky(0, d) == 1
        for m in range(1, 12):
            if d == 1:
                assert zaslavsky(m, 1) == m + 1
            else:
                assert zaslavsky(m, d) == zaslavsky(m - 1, d) + zaslavsky(m - 1, d - 1)
            if m <= d:
                assert zaslavsky(m, d) == 2 ** m

    # Checkpoint 1: m=10, d=2
    assert zaslavsky(10, 2) == 56
    assert abs(56 / 1024 - 0.0546875) < 1e-12

    # Checkpoint 2: m=6, d=2 sem vieses (central) vs com vieses
    assert zaslavsky(6, 2) == 22
    assert central_regions(6, 2) == 12


def verify_table_budget_24() -> None:
    """Tabela comparativa: N = 24 neuronios ocultos em R^2 (d = 2)."""
    r_shallow = zaslavsky(24, 2)
    assert r_shallow == 301

    lb_l2 = montufar_lower_bound(2, [12, 12])
    lb_l3 = montufar_lower_bound(2, [8, 8, 8])
    lb_l4 = montufar_lower_bound(2, [6, 6, 6, 6])
    lb_l6 = montufar_lower_bound(2, [4, 4, 4, 4, 4, 4])

    assert lb_l2 == 2844
    assert lb_l3 == 9472
    assert lb_l4 == 16038
    assert lb_l6 == 11264

    assert abs(lb_l2 / r_shallow - 9.448504983388704) < 1e-9
    assert abs(lb_l3 / r_shallow - 31.46843853820598) < 1e-9
    assert abs(lb_l4 / r_shallow - 53.282392026578074) < 1e-9
    assert abs(lb_l6 / r_shallow - 37.421926910299) < 1e-9


def verify_codewalk_regions_2d() -> None:
    """Valida a contagem empirica em grade 2D do bloco codewalk executavel."""
    rng = np.random.default_rng(7)
    xs = np.linspace(-2.0, 2.0, 250)
    gx, gy = np.meshgrid(xs, xs)
    X = np.stack([gx.ravel(), gy.ravel()], axis=1)

    def forward_patterns(X_in: np.ndarray, weights, biases):
        H = X_in
        patterns = []
        for W, b in zip(weights, biases):
            Z = H @ W.T + b
            mask = (Z > 0.0).astype(np.uint8)
            patterns.append(mask)
            H = mask * Z
        return H, np.concatenate(patterns, axis=1)

    def local_affine_map(x: np.ndarray, weights, biases):
        h = x
        A = np.eye(x.shape[0])
        c = np.zeros(x.shape[0])
        for W, b in zip(weights, biases):
            z = W @ h + b
            D = np.diag((z > 0.0).astype(float))
            A = D @ W @ A
            c = D @ (W @ c + b)
            h = np.maximum(0.0, z)
        return A, c

    def count_regions(weights, biases) -> int:
        _, full_pattern = forward_patterns(X, weights, biases)
        return int(np.unique(full_pattern, axis=0).shape[0])

    # Rede rasa: L=1, m=8 (total 8 neuronios ocultos)
    W_shallow = [rng.normal(0.0, 1.0, size=(8, 2))]
    b_shallow = [rng.uniform(-0.8, 0.8, size=(8,))]
    reg_shallow = count_regions(W_shallow, b_shallow)

    # Rede profunda: L=2, m1=4, m2=4 (total 8 neuronios ocultos)
    W_deep = [
        rng.normal(0.0, 1.0, size=(4, 2)),
        rng.normal(0.0, 1.0, size=(4, 4)),
    ]
    b_deep = [
        rng.uniform(-0.8, 0.8, size=(4,)),
        rng.uniform(-0.4, 0.4, size=(4,)),
    ]
    reg_deep = count_regions(W_deep, b_deep)

    teto_zaslavsky = zaslavsky(8, 2)
    lb_montufar = montufar_lower_bound(2, [4, 4])

    assert teto_zaslavsky == 37
    assert lb_montufar == 44
    assert reg_shallow == 20
    assert reg_deep == 16
    assert 1 <= reg_shallow <= teto_zaslavsky
    assert reg_deep >= 1

    x0 = np.array([0.4, -0.3])
    h_direct, _ = forward_patterns(x0[None, :], W_deep, b_deep)
    A_loc, c_loc = local_affine_map(x0, W_deep, b_deep)
    assert np.allclose(h_direct[0], A_loc @ x0 + c_loc)
    print(
        f"[codewalk cap12] seed=7: rasa (1x8) = {reg_shallow} / teto {teto_zaslavsky}; "
        f"profunda (2x4) = {reg_deep} (LB Montufar = {lb_montufar})"
    )


def verify_ex_01() -> None:
    """Exercicio 6.1 (warmup): contagem direta de Zaslavsky."""
    assert zaslavsky(5, 2) == 16
    assert zaslavsky(5, 3) == 26
    assert zaslavsky(3, 5) == 8


def verify_ex_02() -> None:
    """Exercicio 6.2 (fading): colapso afim em 2 camadas ocultas (d=1, m1=2, m2=2)."""
    # Camada 1: z1 = [x - 0.25, -x + 0.75]
    W1 = np.array([[1.0], [-1.0]])
    b1 = np.array([-0.25, 0.75])
    # Camada 2: z2 = [[2, -1], [-1, 2]] h1 + [-0.5, -0.2]
    W2 = np.array([[2.0, -1.0], [-1.0, 2.0]])
    b2 = np.array([-0.5, -0.2])
    # Saida: y = [1.0, -2.0] h2 + 0.5
    W3 = np.array([[1.0, -2.0]])
    b3 = np.array([0.5])

    def mlp(x_val: float) -> float:
        x = np.array([x_val])
        h1 = np.maximum(0.0, W1 @ x + b1)
        h2 = np.maximum(0.0, W2 @ h1 + b2)
        return float((W3 @ h2 + b3)[0])

    # x = 0.2
    x_a = np.array([0.2])
    z1_a = W1 @ x_a + b1  # [-0.05, 0.55] -> a1 = (0, 1)
    assert np.allclose(z1_a, [-0.05, 0.55])
    h1_a = np.maximum(0.0, z1_a)
    z2_a = W2 @ h1_a + b2  # [-1.05, 0.90] -> a2 = (0, 1)
    assert np.allclose(z2_a, [-1.05, 0.90])
    D1_a = np.diag([0.0, 1.0])
    D2_a = np.diag([0.0, 1.0])
    A_a = W3 @ D2_a @ W2 @ D1_a @ W1
    c_a = W3 @ D2_a @ (W2 @ D1_a @ b1 + b2) + b3
    assert np.allclose(A_a, [[4.0]])
    assert np.allclose(c_a, [-2.1])
    assert abs(mlp(0.2) - (4.0 * 0.2 - 2.1)) < 1e-12
    assert abs(mlp(0.2) - (-1.3)) < 1e-12

    # x = 0.7 (passo completado pelo leitor)
    x_b = np.array([0.7])
    z1_b = W1 @ x_b + b1  # [0.45, 0.05] -> a1 = (1, 1)
    assert np.allclose(z1_b, [0.45, 0.05])
    h1_b = np.maximum(0.0, z1_b)
    z2_b = W2 @ h1_b + b2  # [0.90 - 0.05 - 0.50, -0.45 + 0.10 - 0.20] = [0.35, -0.55] -> a2 = (1, 0)
    assert np.allclose(z2_b, [0.35, -0.55])
    D1_b = np.diag([1.0, 1.0])
    D2_b = np.diag([1.0, 0.0])
    A_b = W3 @ D2_b @ W2 @ D1_b @ W1
    c_b = W3 @ D2_b @ (W2 @ D1_b @ b1 + b2) + b3
    # W2 @ W1 = [[2+1], [-1-2]] = [[3], [-3]] -> W3 D2 W2 W1 = 1*3 = 3
    # W2 @ b1 + b2 = [[-0.5 - 0.75 - 0.5], [0.25 + 1.5 - 0.2]] = [-1.75, 1.55]
    # c_b = 1*(-1.75) + 0.5 = -1.25
    assert np.allclose(A_b, [[3.0]])
    assert np.allclose(c_b, [-1.25])
    assert abs(mlp(0.7) - (3.0 * 0.7 - 1.25)) < 1e-12
    assert abs(mlp(0.7) - 0.85) < 1e-12

    # Continuidade na fronteira x = 0.25 (onde z1_1 = 0, valor exato -1.1)
    assert abs(mlp(0.25) - (-1.1)) < 1e-12
    eps = 1e-8
    assert abs(mlp(0.25 - eps) - mlp(0.25 + eps)) < 1e-6


def verify_ex_03() -> None:
    """Exercicio 6.3 (application): N = 32 neuronios ocultos em R^4 (d = 4)."""
    r_l1 = zaslavsky(32, 4)
    lb_l2 = montufar_lower_bound(4, [16, 16])
    lb_l4 = montufar_lower_bound(4, [8, 8, 8, 8])
    lb_l8 = montufar_lower_bound(4, [4] * 8)

    assert r_l1 == 41449
    assert lb_l2 == 644352
    assert lb_l4 == 667648
    assert lb_l8 == 16
    print(f"[ex 6.3] d=4, N=32: L1={r_l1}, L2={lb_l2}, L4={lb_l4}, L8={lb_l8}")


def verify_ex_04() -> None:
    """Exercicio 6.4 (proof): arranjo central C(m, d) = 2 * sum_{j=0}^{d-1} C(m-1, j)."""
    for d in range(1, 6):
        assert central_regions(1, d) == 2
        for m in range(2, 10):
            if d == 1:
                assert central_regions(m, 1) == 2
            else:
                assert central_regions(m, d) == central_regions(m - 1, d) + central_regions(
                    m - 1, d - 1
                )

    assert central_regions(3, 3) == 8
    assert central_regions(4, 3) == 14

    # Checagem empirica em R^3 com 4 planos pela origem em posicao geral
    # (os 3 planos coordenados + x1 + x2 + x3 = 0: apenas (+,+,+,-) e (-,-,-,+) sao vazios -> 14)
    W = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    rng = np.random.default_rng(42)
    pts = rng.normal(0.0, 1.0, size=(50000, 3))
    signs = (pts @ W.T > 0.0).astype(np.uint8)
    assert np.unique(signs, axis=0).shape[0] == 14


def verify_ex_05() -> None:
    """Exercicio 6.5 (interleaved): convexidade com w^(2) >= 0 e constante de Lipschitz."""
    rng = np.random.default_rng(123)
    W1 = rng.normal(0.0, 1.0, size=(6, 3))
    b1 = rng.normal(0.0, 0.5, size=(6,))
    w2_pos = np.abs(rng.normal(0.0, 1.0, size=(6,)))

    def f_hat(x: np.ndarray, w2: np.ndarray) -> float:
        return float(w2 @ np.maximum(0.0, W1 @ x + b1))

    # 1. Convexidade quando w2 >= 0
    for _ in range(200):
        u = rng.normal(0.0, 2.0, size=(3,))
        v = rng.normal(0.0, 2.0, size=(3,))
        lam = float(rng.uniform(0.0, 1.0))
        lhs = f_hat(lam * u + (1.0 - lam) * v, w2_pos)
        rhs = lam * f_hat(u, w2_pos) + (1.0 - lam) * f_hat(v, w2_pos)
        assert lhs <= rhs + 1e-12

    # 2. Cota de Lipschitz: ||w2||_2 * ||W1||_2
    w2_mix = rng.normal(0.0, 1.0, size=(6,))
    lip_bound = float(np.linalg.norm(w2_mix, 2) * np.linalg.norm(W1, 2))
    for _ in range(500):
        u = rng.normal(0.0, 2.0, size=(3,))
        v = rng.normal(0.0, 2.0, size=(3,))
        dist = float(np.linalg.norm(u - v, 2))
        if dist > 1e-12:
            ratio = abs(f_hat(u, w2_mix) - f_hat(v, w2_mix)) / dist
            assert ratio <= lip_bound + 1e-12


if __name__ == "__main__":
    verify_worked_example_1()
    verify_zaslavsky_recurrence_and_checkpoints()
    verify_table_budget_24()
    verify_codewalk_regions_2d()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("cap12_verify.py: TODAS AS ASSERCOES PASSARAM COM SUCESSO.")
