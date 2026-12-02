"""Verificacao computacional do Capitulo 09.

Valida todos os calculos numericos dos exemplos trabalhados, do codewalk
executavel (retropropagacao matricial em minilote + diferencas finitas)
e das solucoes dos exercicios do cap09.yaml.
"""

import math
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def silu(z: np.ndarray) -> np.ndarray:
    return z * sigmoid(z)


def silu_grad(z: np.ndarray) -> np.ndarray:
    s = sigmoid(z)
    return s * (1.0 + z * (1.0 - s))


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def softmax_cross_entropy(logits: np.ndarray, targets_onehot: np.ndarray):
    B = logits.shape[0]
    probs = softmax(logits)
    loss = -float(np.sum(targets_onehot * np.log(probs + 1e-15)) / B)
    grad_logits = (probs - targets_onehot) / B
    return loss, probs, grad_logits


def verify_worked_example_9_1() -> None:
    """Exemplo 9.1: f(x1, x2) = ln(x1) + x1 * x2 - sin(x2) em (2, 5)."""
    x1, x2 = 2.0, 5.0
    v1 = x1
    v2 = x2
    v3 = math.log(v1)
    v4 = v1 * v2
    v5 = math.sin(v2)
    v6 = v3 + v4
    v7 = v6 - v5

    # Modo reverso (VJP)
    v7_bar = 1.0
    v6_bar = v7_bar * 1.0
    v5_bar = v7_bar * (-1.0)
    v3_bar = v6_bar * 1.0
    v4_bar = v6_bar * 1.0

    # Ramificacao (fan-out) em v1 e v2 -> soma de adjuntos
    v1_bar = v3_bar * (1.0 / v1) + v4_bar * v2
    v2_bar = v4_bar * v1 + v5_bar * math.cos(v2)

    # Conferencia por diferencas finitas centradas
    def f(a: float, b: float) -> float:
        return math.log(a) + a * b - math.sin(b)

    eps = 1e-6
    df_dx1_num = (f(x1 + eps, x2) - f(x1 - eps, x2)) / (2.0 * eps)
    df_dx2_num = (f(x1, x2 + eps) - f(x1, x2 - eps)) / (2.0 * eps)

    assert abs(v7 - 11.652071455223084) < 1e-12
    assert abs(v1_bar - 5.5) < 1e-12
    assert abs(v2_bar - (2.0 - math.cos(5.0))) < 1e-12
    assert abs(v2_bar - 1.7163378145367738) < 1e-12
    assert abs(v1_bar - df_dx1_num) < 1e-9
    assert abs(v2_bar - df_dx2_num) < 1e-9

    # Conferencia por modo direto (JVP) nas duas direcoes canonicas
    # Direcao e1 = (1, 0)
    dv1, dv2 = 1.0, 0.0
    dv3 = (1.0 / v1) * dv1
    dv4 = v2 * dv1 + v1 * dv2
    dv5 = math.cos(v2) * dv2
    dv7_e1 = dv3 + dv4 - dv5
    assert abs(dv7_e1 - v1_bar) < 1e-12

    # Direcao e2 = (0, 1)
    dv1, dv2 = 0.0, 1.0
    dv3 = (1.0 / v1) * dv1
    dv4 = v2 * dv1 + v1 * dv2
    dv5 = math.cos(v2) * dv2
    dv7_e2 = dv3 + dv4 - dv5
    assert abs(dv7_e2 - v2_bar) < 1e-12

    print(
        f"[OK] Ex 9.1: f(2,5)={v7:.6f}, df/dx1={v1_bar:.6f}, df/dx2={v2_bar:.6f}"
    )


def verify_worked_example_9_2() -> None:
    """Exemplo 9.2: forward e backward em minilote (B=2) em MLP (2, 2, 1) ReLU + MSE."""
    X = np.array([[1.0, 2.0], [2.0, -1.0]])  # (2, 2)
    Y = np.array([[2.0], [0.0]])  # (2, 1)

    W1 = np.array([[1.0, -1.0], [0.5, 1.0]])  # (2, 2)
    b1 = np.array([0.0, 0.0])  # (2,)
    W2 = np.array([[2.0, -1.0]])  # (1, 2)
    b2 = np.array([0.5])  # (1,)

    # Forward
    Z1 = X @ W1.T + b1  # [[ -1.0, 2.5 ], [ 3.0, 0.0 ]] -> evitar z=0 exatamente!
    # Vamos ajustar b1 = [0.0, 0.5] para nenhum z cair em 0 (sem ambiguidade de subgradiente!)
    b1 = np.array([0.0, 0.5])
    Z1 = X @ W1.T + b1  # [[-1.0, 3.0], [3.0, 0.5]]
    H1 = relu(Z1)  # [[0.0, 3.0], [3.0, 0.5]]
    Z2 = H1 @ W2.T + b2  # [[-2.5], [6.0]]
    B = X.shape[0]
    loss = 0.5 * float(np.sum((Z2 - Y) ** 2)) / B

    assert np.allclose(Z1, np.array([[-1.0, 3.0], [3.0, 0.5]]))
    assert np.allclose(H1, np.array([[0.0, 3.0], [3.0, 0.5]]))
    assert np.allclose(Z2, np.array([[-2.5], [6.0]]))
    # (Z2 - Y) = [[-4.5], [6.0]] -> sum sq = 20.25 + 36 = 56.25 -> /4 = 14.0625
    assert abs(loss - 14.0625) < 1e-12

    # Backward
    G_Z2 = (Z2 - Y) / B  # [[-2.25], [3.0]]
    grad_W2 = G_Z2.T @ H1  # [[9.0, -5.25]]
    grad_b2 = G_Z2.T @ np.ones(B)  # [0.75]
    G_H1 = G_Z2 @ W2  # [[-4.5, 2.25], [6.0, -3.0]]

    G_Z1 = G_H1 * (Z1 > 0.0).astype(float)  # [[0.0, 2.25], [6.0, -3.0]]
    grad_W1 = G_Z1.T @ X  # [[12.0, -6.0], [-3.75, 7.5]]
    grad_b1 = G_Z1.T @ np.ones(B)  # [6.0, -0.75]

    assert np.allclose(G_Z2, np.array([[-2.25], [3.0]]))
    assert np.allclose(grad_W2, np.array([[9.0, -5.25]]))
    assert np.allclose(grad_b2, np.array([0.75]))
    assert np.allclose(G_H1, np.array([[-4.5, 2.25], [6.0, -3.0]]))
    assert np.allclose(G_Z1, np.array([[0.0, 2.25], [6.0, -3.0]]))
    assert np.allclose(grad_W1, np.array([[12.0, -6.0], [-3.75, 7.5]]))
    assert np.allclose(grad_b1, np.array([6.0, -0.75]))

    # Verificacao por diferencas finitas centradas
    def eval_loss(w1, bb1, w2, bb2) -> float:
        h1 = relu(X @ w1.T + bb1)
        z2 = h1 @ w2.T + bb2
        return 0.5 * float(np.sum((z2 - Y) ** 2)) / B

    eps = 1e-6
    params = [W1, b1, W2, b2]
    grads = [grad_W1, grad_b1, grad_W2, grad_b2]
    for idx, (P, G) in enumerate(zip(params, grads)):
        num_G = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        while not it.finished:
            mi = it.multi_index
            orig = P[mi]
            P[mi] = orig + eps
            lp = eval_loss(W1, b1, W2, b2)
            P[mi] = orig - eps
            lm = eval_loss(W1, b1, W2, b2)
            P[mi] = orig
            num_G[mi] = (lp - lm) / (2.0 * eps)
            it.iternext()
        assert np.allclose(G, num_G, atol=1e-9, rtol=1e-9), f"Param {idx} mismatch"

    print(
        f"[OK] Ex 9.2: loss={loss:.4f}, grad_W1={grad_W1.tolist()}, grad_b1={grad_b1.tolist()}"
    )


def verify_codewalk_micro_mlp_backward() -> None:
    """Verifica o codewalk executavel do cap09 (2 camadas ReLU + softmax CE vs FD)."""
    rng = np.random.default_rng(9)
    B, d, m1, K = 4, 3, 5, 3
    X = rng.normal(size=(B, d))
    y_idx = np.array([0, 2, 1, 2])
    Y = np.eye(K)[y_idx]

    W1 = rng.normal(0.0, 0.7, size=(m1, d))
    b1 = np.full(m1, 0.1)
    W2 = rng.normal(0.0, 0.7, size=(K, m1))
    b2 = np.zeros(K)

    # Garante afastamento da quebra z=0 da ReLU para validacao por FD
    Z1 = X @ W1.T + b1
    assert float(np.min(np.abs(Z1))) > 0.01

    H1 = relu(Z1)
    Z2 = H1 @ W2.T + b2
    loss, probs, G_Z2 = softmax_cross_entropy(Z2, Y)

    grad_W2 = G_Z2.T @ H1
    grad_b2 = np.sum(G_Z2, axis=0)
    G_H1 = G_Z2 @ W2
    G_Z1 = G_H1 * (Z1 > 0.0).astype(float)
    grad_W1 = G_Z1.T @ X
    grad_b1 = np.sum(G_Z1, axis=0)

    def eval_loss() -> float:
        h1 = relu(X @ W1.T + b1)
        z2 = h1 @ W2.T + b2
        val, _, _ = softmax_cross_entropy(z2, Y)
        return val

    eps = 1e-6
    max_rel_err = 0.0
    for P, G in [(W1, grad_W1), (b1, grad_b1), (W2, grad_W2), (b2, grad_b2)]:
        num_G = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        while not it.finished:
            mi = it.multi_index
            orig = P[mi]
            P[mi] = orig + eps
            lp = eval_loss()
            P[mi] = orig - eps
            lm = eval_loss()
            P[mi] = orig
            num_G[mi] = (lp - lm) / (2.0 * eps)
            it.iternext()
        rel_err = float(
            np.linalg.norm(G - num_G)
            / max(1.0, np.linalg.norm(G) + np.linalg.norm(num_G))
        )
        max_rel_err = max(max_rel_err, rel_err)

    assert max_rel_err < 1e-9, f"Erro relativo alto: {max_rel_err}"
    print(f"[OK] Codewalk cap09: loss={loss:.6f}, max_rel_err={max_rel_err:.2e}")


def verify_ex_01() -> None:
    """Exercicio 1: shapes e multiplicacoes-somas (MACs) em MLP (784, 256, 10), B=32."""
    B, d, m1, K = 32, 784, 256, 10
    fwd_1 = B * d * m1
    fwd_2 = B * m1 * K
    fwd_total = fwd_1 + fwd_2

    # Backward:
    # Camada 2: grad_W2 (B*m1*K) + G_H1 (B*m1*K)
    bwd_2 = 2 * B * m1 * K
    # Camada 1: grad_W1 (B*d*m1); G_X nao precisa para atualizar pesos, mas se computado soma mais B*d*m1
    bwd_1_weights_only = B * d * m1
    bwd_1_with_input = 2 * B * d * m1

    ratio_weights_only = (bwd_2 + bwd_1_weights_only) / fwd_total
    ratio_with_input = (bwd_2 + bwd_1_with_input) / fwd_total

    assert fwd_1 == 6_422_528
    assert fwd_2 == 81_920
    assert fwd_total == 6_504_448
    assert bwd_2 == 163_840
    assert bwd_1_weights_only == 6_422_528
    assert bwd_2 + bwd_1_weights_only == 6_586_368
    assert bwd_2 + bwd_1_with_input == 13_008_896
    assert abs(ratio_with_input - 2.0) < 1e-12
    assert abs(ratio_weights_only - 1.0125944584382872) < 1e-9

    print(
        f"[OK] Ex 1: fwd={fwd_total}, bwd(so pesos)={bwd_2 + bwd_1_weights_only} "
        f"(razao {ratio_weights_only:.4f}), bwd(com G_X)={bwd_2 + bwd_1_with_input} (razao {ratio_with_input:.1f})"
    )


def verify_ex_02() -> None:
    """Exercicio 2 (fading): peso compartilhado f(w, x) = sigma(w * sigma(w * x)) em w=1, x=0.5."""
    w, x = 1.0, 0.5
    s1 = float(sigmoid(np.array(w * x)))
    z2 = w * s1
    s2 = float(sigmoid(np.array(z2)))

    # Ramo 1 (uso de w em z2 = w * s1): df/dz2 * s1
    # Ramo 2 (uso de w em z1 = w * x): df/dz2 * w * s1*(1 - s1) * x
    df_dz2 = s2 * (1.0 - s2)
    ramo_externo = df_dz2 * s1
    ramo_interno = df_dz2 * w * (s1 * (1.0 - s1)) * x
    df_dw = ramo_externo + ramo_interno

    eps = 1e-6
    def f(ww: float) -> float:
        a = 1.0 / (1.0 + math.exp(-ww * x))
        return 1.0 / (1.0 + math.exp(-ww * a))

    num_df_dw = (f(w + eps) - f(w - eps)) / (2.0 * eps)
    assert abs(df_dw - num_df_dw) < 1e-9

    print(
        f"[OK] Ex 2: s1={s1:.6f}, s2={s2:.6f}, df/dz2={df_dz2:.6f}, "
        f"ramo_ext={ramo_externo:.6f}, ramo_int={ramo_interno:.6f}, df/dw={df_dw:.6f}"
    )


def verify_ex_03() -> None:
    """Exercicio 3 (engineering): camada SiLU + MSE + regularizacao L2."""
    rng = np.random.default_rng(42)
    B, d, m = 5, 4, 3
    lam = 0.2
    X = rng.normal(size=(B, d))
    Y = rng.normal(size=(B, m))
    W = rng.normal(0.0, 0.5, size=(m, d))
    b = rng.normal(0.0, 0.1, size=(m,))

    def forward_loss(W_cur, b_cur):
        Z = X @ W_cur.T + b_cur
        H = silu(Z)
        mse = 0.5 * float(np.sum((H - Y) ** 2)) / B
        reg = 0.5 * lam * float(np.sum(W_cur ** 2))
        return mse + reg, Z, H

    loss, Z, H = forward_loss(W, b)
    G_H = (H - Y) / B
    G_Z = G_H * silu_grad(Z)
    grad_W = G_Z.T @ X + lam * W
    grad_b = np.sum(G_Z, axis=0)

    eps = 1e-6
    for P, G in [(W, grad_W), (b, grad_b)]:
        num_G = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        while not it.finished:
            mi = it.multi_index
            orig = P[mi]
            P[mi] = orig + eps
            lp, _, _ = forward_loss(W, b)
            P[mi] = orig - eps
            lm, _, _ = forward_loss(W, b)
            P[mi] = orig
            num_G[mi] = (lp - lm) / (2.0 * eps)
            it.iternext()
        err = float(np.max(np.abs(G - num_G)))
        assert err < 1e-9, f"Erro maximo FD excedido: {err}"

    print(f"[OK] Ex 3: SiLU + MSE + L2 verificado (loss={loss:.6f})")


def verify_ex_04() -> None:
    """Exercicio 4 (proof): Jacobiana da softmax, invariancia a deslocamento e VJP com CE."""
    z = np.array([1.2, -0.4, 0.7, -1.1])
    y = np.array([0.0, 0.0, 1.0, 0.0])

    def sm(v: np.ndarray) -> np.ndarray:
        e = np.exp(v - np.max(v))
        return e / np.sum(e)

    p = sm(z)
    J = np.diag(p) - np.outer(p, p)

    # Invariancia a deslocamento: J @ 1 = 0 e softmax(z + c) == softmax(z)
    assert np.allclose(J @ np.ones_like(z), 0.0, atol=1e-14)
    assert np.allclose(sm(z + 7.5), p, atol=1e-14)

    # VJP com entropia cruzada: grad_p = -y / p
    grad_p = -y / p
    grad_z_vjp = J.T @ grad_p
    assert np.allclose(grad_z_vjp, p - y, atol=1e-14)

    # Conferencia por diferencas finitas
    eps = 1e-7
    num_grad = np.zeros_like(z)
    for i in range(len(z)):
        zp = z.copy()
        zm = z.copy()
        zp[i] += eps
        zm[i] -= eps
        lp = -float(np.sum(y * np.log(sm(zp))))
        lm = -float(np.sum(y * np.log(sm(zm))))
        num_grad[i] = (lp - lm) / (2.0 * eps)
    assert np.allclose(grad_z_vjp, num_grad, atol=1e-9)

    print("[OK] Ex 4: Jacobiana da softmax, invariancia e VJP p - y verificados")


def verify_ex_05() -> None:
    """Exercicio 5 (interleaved): posto do gradiente em minilote e produto de Jacobianas."""
    rng = np.random.default_rng(2026)
    m_in, m_out = 8, 6
    for B in [1, 3, 10]:
        H = rng.normal(size=(B, m_in))
        G_Z = rng.normal(size=(B, m_out))
        grad_W = G_Z.T @ H
        rank = int(np.linalg.matrix_rank(grad_W))
        expected_max_rank = min(B, m_in, m_out)
        assert rank == expected_max_rank

    # Verifica que grad_x = J_f(x)^T g_y para MLP 2 camadas
    d, m1, K = 3, 4, 2
    x = rng.normal(size=(d,))
    W1 = rng.normal(size=(m1, d))
    b1 = np.full(m1, 0.2)
    W2 = rng.normal(size=(K, m1))
    b2 = np.zeros(K)
    g_y = rng.normal(size=(K,))

    z1 = W1 @ x + b1
    D1 = np.diag((z1 > 0.0).astype(float))
    J_f = W2 @ D1 @ W1  # (K, d)

    # Via backprop
    g_h1 = W2.T @ g_y
    g_z1 = D1 @ g_h1
    g_x = W1.T @ g_z1
    assert np.allclose(g_x, J_f.T @ g_y, atol=1e-14)

    print("[OK] Ex 5: cota de posto min(B, m_{l-1}, m_l) e grad_x = J_f^T g_y verificados")


if __name__ == "__main__":
    verify_worked_example_9_1()
    verify_worked_example_9_2()
    verify_codewalk_micro_mlp_backward()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("Todas as verificacoes do cap09 passaram com sucesso!")
