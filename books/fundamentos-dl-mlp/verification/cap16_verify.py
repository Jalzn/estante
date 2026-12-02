"""Verificacao computacional do Capitulo 16.

Valida todos os calculos numericos de propagacao de variancias, exemplos
trabalhados (Glorot vs. He em 20 camadas ReLU), isometria dinamica,
codewalk executavel e solucoes dos exercicios do cap16.yaml.
"""

import math
import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def verify_worked_example_10_1() -> None:
    """Exemplo 10.1: Glorot vs. He vs. fixa (sigma=0.25) em L=20 camadas ReLU, m=48."""
    L = 20
    m = 48

    # Glorot: sigma^2 = 1/m -> ganho por camada ReLU = (1/2) * m * (1/m) = 1/2
    gain_glorot = 0.5 * m * (1.0 / m)
    m2_glorot_20 = gain_glorot ** L
    assert abs(m2_glorot_20 - 2.0 ** (-20)) < 1e-15
    assert abs(m2_glorot_20 - 9.5367431640625e-7) < 1e-15
    assert abs(math.log10(m2_glorot_20) - (-6.020599913279624)) < 1e-12

    # He: sigma^2 = 2/m -> ganho = 1
    gain_he = 0.5 * m * (2.0 / m)
    m2_he_20 = gain_he ** L
    assert abs(m2_he_20 - 1.0) < 1e-15

    # Fixa sigma = 0.25 com m = 48 -> ganho = 0.5 * 48 * 0.0625 = 1.5
    gain_fixed_48 = 0.5 * m * (0.25 ** 2)
    m2_fixed_48_20 = gain_fixed_48 ** L
    assert abs(gain_fixed_48 - 1.5) < 1e-15
    assert abs(m2_fixed_48_20 - 3325.256730079651) < 1e-9
    assert abs(math.log10(m2_fixed_48_20) - 3.521825181113625) < 1e-12

    # Fixa sigma = 0.25 com m = 256 -> ganho = 0.5 * 256 * 0.0625 = 8.0
    gain_fixed_256 = 0.5 * 256 * (0.25 ** 2)
    m2_fixed_256_20 = gain_fixed_256 ** L
    assert abs(gain_fixed_256 - 8.0) < 1e-15
    assert abs(m2_fixed_256_20 - 8.0 ** 20) < 1.0
    assert abs(m2_fixed_256_20 - 1.152921504606847e18) / 1.152921504606847e18 < 1e-12

    print(
        f"[OK] Ex 10.1: Glorot(20)={m2_glorot_20:.2e}, He(20)={m2_he_20:.1f}, "
        f"Fixa48(20)={m2_fixed_48_20:.2f}, Fixa256(20)={m2_fixed_256_20:.2e}"
    )


def verify_codewalk_init_simulation() -> None:
    """Simula MLP ReLU de L=20 camadas sob Fixa, Glorot, He e Ortogonal."""
    rng = np.random.default_rng(10)
    L, m, B = 20, 128, 64
    X = rng.normal(0.0, 1.0, size=(B, m))
    G_top = rng.normal(0.0, 1.0, size=(B, m))

    def run_scheme(scheme: str, seed: int = 10):
        r = np.random.default_rng(seed)
        weights = []
        for _ in range(L):
            if scheme == "fixed":
                W = r.normal(0.0, 0.25, size=(m, m))
            elif scheme == "glorot":
                W = r.normal(0.0, math.sqrt(1.0 / m), size=(m, m))
            elif scheme == "he":
                W = r.normal(0.0, math.sqrt(2.0 / m), size=(m, m))
            elif scheme == "orthogonal_he":
                G = r.normal(0.0, 1.0, size=(m, m))
                Q, R = np.linalg.qr(G)
                Q *= np.sign(np.diag(R))
                W = math.sqrt(2.0) * Q
            else:
                raise ValueError(scheme)
            weights.append(W)

        H = X.copy()
        masks = []
        act_m2 = [float(np.mean(H ** 2))]
        for W in weights:
            Z = np.einsum("bi,oi->bo", H, W)
            masks.append((Z > 0.0).astype(float))
            H = relu(Z)
            act_m2.append(float(np.mean(H ** 2)))

        G_h = G_top.copy()
        grad_m2 = [float(np.mean(G_h ** 2))]
        for W, mask in zip(reversed(weights), reversed(masks)):
            G_z = G_h * mask
            G_h = np.einsum("bo,oi->bi", G_z, W)
            grad_m2.append(float(np.mean(G_h ** 2)))
        grad_m2.reverse()
        return act_m2, grad_m2

    act_fix, grad_fix = run_scheme("fixed")
    act_glo, grad_glo = run_scheme("glorot")
    act_he, grad_he = run_scheme("he")
    act_ort, grad_ort = run_scheme("orthogonal_he")

    # Verificacoes qualitativas e de ordem de grandeza
    # Fixa (m=128, sigma=0.25 -> ganho = 0.5 * 128 * 0.0625 = 4 -> 4^20 ~ 1.1e12)
    assert act_fix[-1] > 1e9 and grad_fix[0] > 1e9
    # Glorot em 20 camadas ReLU -> ~2^-20 ~ 1e-6
    assert 1e-8 < act_glo[-1] < 1e-4 and 1e-8 < grad_glo[0] < 1e-4
    # He e Ortogonal*sqrt(2) -> ordem O(1)
    assert 0.1 < act_he[-1] < 10.0 and 0.1 < grad_he[0] < 10.0
    assert 0.1 < act_ort[-1] < 10.0 and 0.1 < grad_ort[0] < 10.0

    # Verifica condicionamento de produto de L=20 matrizes lineares: Ortogonal vs Gaussiana
    J_gauss = np.eye(m)
    J_ortho = np.eye(m)
    r2 = np.random.default_rng(77)
    for _ in range(L):
        Wg = r2.normal(0.0, math.sqrt(1.0 / m), size=(m, m))
        Q, R = np.linalg.qr(Wg)
        Q *= np.sign(np.diag(R))
        J_gauss = np.einsum("ij,jk->ik", Wg, J_gauss)
        J_ortho = np.einsum("ij,jk->ik", Q, J_ortho)

    s_g = np.linalg.svd(J_gauss, compute_uv=False)
    s_o = np.linalg.svd(J_ortho, compute_uv=False)
    kappa_g = float(s_g[0] / s_g[-1])
    kappa_o = float(s_o[0] / s_o[-1])
    assert abs(kappa_o - 1.0) < 1e-10
    assert kappa_g > 1e3

    print(
        f"[OK] Codewalk cap16: Fixa={act_fix[-1]:.2e}, Glorot={act_glo[-1]:.2e}, "
        f"He={act_he[-1]:.3f}, Ortogonal={act_ort[-1]:.3f}; "
        f"kappa_lin(Gauss)={kappa_g:.1e}, kappa_lin(Ortho)={kappa_o:.6f}"
    )


def verify_ex_01() -> None:
    """Exercicio 1 (warmup): camada (512 -> 128), Glorot e He (Normal e Uniforme)."""
    m_in, m_out = 512, 128
    # Glorot
    var_g = 2.0 / (m_in + m_out)  # 2 / 640 = 1/320 = 0.003125
    std_g = math.sqrt(var_g)
    a_g = math.sqrt(6.0 / (m_in + m_out))
    # He fan-in e fan-out
    var_he_in = 2.0 / m_in  # 1/256 = 0.00390625
    std_he_in = math.sqrt(var_he_in)  # 1/16 = 0.0625
    a_he_in = math.sqrt(6.0 / m_in)
    var_he_out = 2.0 / m_out  # 1/64 = 0.015625
    std_he_out = math.sqrt(var_he_out)  # 1/8 = 0.125
    a_he_out = math.sqrt(6.0 / m_out)

    # Ganho de segundo momento em 1 camada ReLU sob Glorot: (1/2) * m_in * var_g
    gain_g_fwd = 0.5 * m_in * var_g  # 0.5 * 512 / 320 = 0.8
    gain_g_bwd = 0.5 * m_out * var_g  # 0.5 * 128 / 320 = 0.2

    assert abs(var_g - 0.003125) < 1e-12
    assert abs(std_g - 0.05590169943749474) < 1e-12
    assert abs(a_g - 0.09682458365518543) < 1e-12
    assert abs(std_he_in - 0.0625) < 1e-12
    assert abs(a_he_in - 0.10825317547305482) < 1e-12
    assert abs(std_he_out - 0.125) < 1e-12
    assert abs(a_he_out - 0.21650635094610965) < 1e-12
    assert abs(gain_g_fwd - 0.8) < 1e-12
    assert abs(gain_g_bwd - 0.2) < 1e-12

    print(
        f"[OK] Ex 1: std_g={std_g:.4f}, a_g={a_g:.4f}, std_he_in={std_he_in:.4f}, "
        f"a_he_in={a_he_in:.4f}, std_he_out={std_he_out:.4f}, a_he_out={a_he_out:.4f}"
    )


def verify_ex_02() -> None:
    """Exercicio 2 (fading): rede gargalo (1024 -> 64 -> 1024) ReLU com He fan-in."""
    m0, m1, m2 = 1024, 64, 1024
    # He fan-in: sigma1^2 = 2/m0, sigma2^2 = 2/m1
    s1_sq = 2.0 / m0
    s2_sq = 2.0 / m1

    # Forward: camada 1 -> (1/2)*m0*s1_sq = 1; camada 2 -> (1/2)*m1*s2_sq = 1
    fwd_1 = 0.5 * m0 * s1_sq
    fwd_2 = 0.5 * m1 * s2_sq
    assert abs(fwd_1 - 1.0) < 1e-15 and abs(fwd_2 - 1.0) < 1e-15

    # Backward:
    # Da camada 2 para h^(1): fator m2 * s2_sq = 1024 * (2/64) = 32; apos ReLU^(1) (fator 1/2): 16!
    bwd_2_to_z1 = 0.5 * m2 * s2_sq  # 16.0
    # Da camada 1 para h^(0): fator m1 * s1_sq = 64 * (2/1024) = 1/8; com ReLU^(0) se houvesse (ou sem ReLU na entrada):
    # Vamos analisar a razao entre Var(g_h^(0)) e Var(g_z^(2)) (2 camadas afins + 1 ReLU interna):
    # Var(g_h^(1)) = m2 * s2_sq * Var(g_z^(2)) = 32 * v
    # Var(g_z^(1)) = (1/2) * Var(g_h^(1)) = 16 * v
    # Var(g_h^(0)) = m1 * s1_sq * Var(g_z^(1)) = (1/8) * 16 * v = 2 * v (ou com 1/2 na camada 2, telescópica para m2/m0 = 1!)
    # Mais limpo: considerar 2 camadas ocultas ReLU (m0=1024 -> m1=64 -> m2=1024) recebendo g_h^(2) de variancia 1:
    # Var(g_z^(2)) = (1/2) * 1 = 1/2
    # Var(g_h^(1)) = m2 * (2/m1) * (1/2) = m2/m1 = 16
    # Var(g_z^(1)) = (1/2) * 16 = 8
    # Var(g_h^(0)) = m1 * (2/m0) * 8 = (m1/m0) * (m2/m1) = m2/m0 = 1!
    var_gz2 = 0.5
    var_gh1 = m2 * s2_sq * var_gz2
    var_gz1 = 0.5 * var_gh1
    var_gh0 = m1 * s1_sq * var_gz1
    assert abs(var_gh1 - 16.0) < 1e-15
    assert abs(var_gz1 - 8.0) < 1e-15
    assert abs(var_gh0 - 1.0) < 1e-15

    # Conferencia por Monte Carlo (media de 200 redes)
    rng = np.random.default_rng(123)
    gh1_vars, gh0_vars = [], []
    for _ in range(200):
        W1 = rng.normal(0.0, math.sqrt(s1_sq), size=(m1, m0))
        W2 = rng.normal(0.0, math.sqrt(s2_sq), size=(m2, m1))
        X = rng.normal(0.0, 1.0, size=(16, m0))
        Z1 = np.einsum("bi,oi->bo", X, W1)
        H1 = relu(Z1)
        Z2 = np.einsum("bi,oi->bo", H1, W2)
        G_h2 = rng.normal(0.0, 1.0, size=(16, m2))
        G_z2 = G_h2 * (Z2 > 0.0)
        G_h1 = np.einsum("bo,oi->bi", G_z2, W2)
        G_z1 = G_h1 * (Z1 > 0.0)
        G_h0 = np.einsum("bo,oi->bi", G_z1, W1)
        gh1_vars.append(float(np.mean(G_h1 ** 2)))
        gh0_vars.append(float(np.mean(G_h0 ** 2)))

    assert abs(np.mean(gh1_vars) - 16.0) / 16.0 < 0.08
    assert abs(np.mean(gh0_vars) - 1.0) < 0.08

    print(
        f"[OK] Ex 2: teorico Var(g_h1)={var_gh1:.1f}, Var(g_h0)={var_gh0:.1f}; "
        f"MC={np.mean(gh1_vars):.2f}, {np.mean(gh0_vars):.3f}"
    )


def verify_ex_03() -> None:
    """Exercicio 3 (diagnosis): simetria constante e Glorot em L=16 ReLU."""
    # Parte (a): inicializacao constante W = 0.1 -> linhas identicas apos passo de GD
    B, d, m = 4, 3, 5
    rng = np.random.default_rng(3)
    X = rng.normal(size=(B, d))
    y = rng.normal(size=(B, 1))
    W1 = np.full((m, d), 0.1)
    b1 = np.zeros(m)
    W2 = np.full((1, m), 0.1)
    b2 = np.zeros(1)

    Z1 = X @ W1.T + b1
    H1 = relu(Z1)
    Z2 = H1 @ W2.T + b2
    G_Z2 = (Z2 - y) / B
    G_H1 = G_Z2 @ W2
    G_Z1 = G_H1 * (Z1 > 0.0)
    grad_W1 = G_Z1.T @ X
    # Todas as m linhas de grad_W1 sao identicas
    for i in range(1, m):
        assert np.allclose(grad_W1[i], grad_W1[0], atol=1e-15)

    # Parte (b): Glorot em L=16 camadas ReLU -> 2^-16
    decay_16 = 2.0 ** (-16)
    assert abs(decay_16 - 1.52587890625e-5) < 1e-15

    print(
        f"[OK] Ex 3: simetria exata confirmada (m={m} linhas identicas); 2^-16={decay_16:.2e}"
    )


def verify_ex_04() -> None:
    """Exercicio 4 (proof): Leaky ReLU fator 2 / ((1 + alpha^2) * m_in)."""
    rng = np.random.default_rng(104)
    z = rng.normal(0.0, 2.0, size=500_000)  # Var(z) = 4.0
    v = 4.0
    for alpha in [0.0, 0.01, 0.1, 0.2, 0.5, 1.0]:
        h = np.where(z > 0.0, z, alpha * z)
        hp = np.where(z > 0.0, 1.0, alpha)
        emp_m2 = float(np.mean(h ** 2))
        theo_m2 = 0.5 * (1.0 + alpha ** 2) * v
        emp_hp2 = float(np.mean(hp ** 2))
        theo_hp2 = 0.5 * (1.0 + alpha ** 2)
        assert abs(emp_m2 - theo_m2) / theo_m2 < 0.01
        assert abs(emp_hp2 - theo_hp2) / theo_hp2 < 0.01

    # Caso numerico alpha = 0.2, m_in = 256
    alpha = 0.2
    m_in = 256
    sigma_sq = 2.0 / ((1.0 + alpha ** 2) * m_in)
    sigma = math.sqrt(sigma_sq)
    assert abs(sigma_sq - 2.0 / (1.04 * 256.0)) < 1e-15
    assert abs(sigma - math.sqrt(2.0 / (1.04 * 256.0))) < 1e-15
    assert abs(sigma - 0.08667190566019205) < 1e-12

    print(f"[OK] Ex 4: Leaky ReLU verificado; alpha=0.2, m=256 -> sigma={sigma:.6f}")


def verify_ex_05() -> None:
    """Exercicio 5 (interleaved): Cov(z) = W W^T, E[||z||^2] = ||W||_F^2 = sum sigma_i^2."""
    m = 2
    # Exemplo exato com ||W||_F^2 = m = 2: sigma_1 = 1.4, sigma_2 = 0.2 -> 1.96 + 0.04 = 2.00
    s_bad = np.array([1.4, 0.2])
    assert abs(np.sum(s_bad ** 2) - m) < 1e-14
    W_bad = np.diag(s_bad)
    kappa_bad = float(s_bad[0] / s_bad[-1])
    assert abs(kappa_bad - 7.0) < 1e-14

    # Matriz ortogonal com todos sigma_i = 1
    W_ortho = np.eye(m)

    rng = np.random.default_rng(55)
    X = rng.normal(0.0, 1.0, size=(200_000, m))
    Z_bad = np.einsum("bi,oi->bo", X, W_bad)
    cov_emp = np.einsum("bi,bj->ij", Z_bad, Z_bad) / X.shape[0]
    assert np.allclose(cov_emp, W_bad @ W_bad.T, atol=0.02)
    assert abs(float(np.mean(np.sum(Z_bad ** 2, axis=1))) - m) < 0.02

    # Em L=10 camadas lineares: kappa(W^10) = 7^10 = 282_475_249
    ratio_10 = kappa_bad ** 10
    assert int(round(ratio_10)) == 282_475_249

    print(
        f"[OK] Ex 5: s={s_bad.tolist()}, kappa={kappa_bad:.1f}, kappa^10={int(round(ratio_10))}, "
        f"||W_ortho||_F^2={np.sum(W_ortho**2):.1f}"
    )


if __name__ == "__main__":
    verify_worked_example_10_1()
    verify_codewalk_init_simulation()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("Todas as verificacoes do cap16 passaram com sucesso!")
