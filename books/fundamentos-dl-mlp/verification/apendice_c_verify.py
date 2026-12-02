"""Verificacao computacional independente do Apendice C (micro_mlp).

Valida:
1. Diferencas finitas centradas para cada camada (Linear, ReLU, GELU,
   LayerNorm, PreNormResidualBlock) e para redes compostas com
   softmax_cross_entropy e mse_loss (erro relativo < 1e-7).
2. Invariancia afim positiva e ortogonalidade do VJP da LayerNorm.
3. Desacoplamento do weight decay no AdamW (somente pesos 2D).
4. Convergencia nos dois experimentos canonicos:
   - XOR (acuracia 100% e perda < 0.02);
   - Regressao y = sin(2*pi*x) com MLP residual pre-norma + AdamW +
     warmup/cosseno (MSE de treino e teste < 0.005).
"""

import math
from typing import Callable, List, Optional, Sequence, Tuple
import numpy as np


# ============================================================================
# Motor de referencia micro_mlp (Python 3.9+ e NumPy puro)
# ============================================================================


class Linear:
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        init: str = "he",
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng(0)
        if init == "he":
            scale = math.sqrt(2.0 / float(in_dim))
        elif init == "glorot":
            scale = math.sqrt(2.0 / float(in_dim + out_dim))
        else:
            raise ValueError("Esquema de inicializacao desconhecido: " + init)
        self.W = rng.normal(0.0, scale, size=(out_dim, in_dim))
        self.b = np.zeros(out_dim, dtype=float)
        self.grad_W = np.zeros_like(self.W)
        self.grad_b = np.zeros_like(self.b)
        self._cache_h = np.empty((0, in_dim), dtype=float)

    def forward(self, H: np.ndarray) -> np.ndarray:
        self._cache_h = H
        return np.einsum("bi,oi->bo", H, self.W) + self.b

    def backward(self, G_Z: np.ndarray) -> np.ndarray:
        self.grad_W = np.einsum("bo,bi->oi", G_Z, self._cache_h)
        self.grad_b = np.sum(G_Z, axis=0)
        return np.einsum("bo,oi->bi", G_Z, self.W)

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.W, self.grad_W), (self.b, self.grad_b)]


class ReLU:
    def __init__(self) -> None:
        self._mask = np.empty(0, dtype=float)

    def forward(self, Z: np.ndarray) -> np.ndarray:
        self._mask = (Z > 0.0).astype(float)
        return np.maximum(0.0, Z)

    def backward(self, G_H: np.ndarray) -> np.ndarray:
        return G_H * self._mask

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return []


class GELU:
    """Aproximacao tanh padrao de Hendrycks & Gimpel (2016) com derivada exata."""

    _SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
    _COEFF = 0.044715

    def __init__(self) -> None:
        self._cache_z = np.empty(0, dtype=float)
        self._cache_tanh = np.empty(0, dtype=float)

    def forward(self, Z: np.ndarray) -> np.ndarray:
        u = self._SQRT_2_OVER_PI * (Z + self._COEFF * (Z ** 3))
        t = np.tanh(u)
        self._cache_z = Z
        self._cache_tanh = t
        return 0.5 * Z * (1.0 + t)

    def backward(self, G_H: np.ndarray) -> np.ndarray:
        Z = self._cache_z
        t = self._cache_tanh
        sech2 = 1.0 - t * t
        du_dz = self._SQRT_2_OVER_PI * (1.0 + 3.0 * self._COEFF * (Z ** 2))
        dgelu = 0.5 * (1.0 + t) + 0.5 * Z * sech2 * du_dz
        return G_H * dgelu

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return []


class LayerNorm:
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        self.gamma = np.ones(dim, dtype=float)
        self.beta = np.zeros(dim, dtype=float)
        self.eps = eps
        self.grad_gamma = np.zeros_like(self.gamma)
        self.grad_beta = np.zeros_like(self.beta)
        self._z_hat = np.empty((0, dim), dtype=float)
        self._inv_std = np.empty((0, 1), dtype=float)

    def forward(self, Z: np.ndarray) -> np.ndarray:
        mean = np.mean(Z, axis=-1, keepdims=True)
        var = np.mean((Z - mean) ** 2, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        z_hat = (Z - mean) * inv_std
        self._z_hat = z_hat
        self._inv_std = inv_std
        return self.gamma * z_hat + self.beta

    def backward(self, G_Y: np.ndarray) -> np.ndarray:
        self.grad_gamma = np.sum(G_Y * self._z_hat, axis=0)
        self.grad_beta = np.sum(G_Y, axis=0)
        g_tilde = G_Y * self.gamma
        mean_g = np.mean(g_tilde, axis=-1, keepdims=True)
        mean_g_zhat = np.mean(g_tilde * self._z_hat, axis=-1, keepdims=True)
        return self._inv_std * (g_tilde - mean_g - self._z_hat * mean_g_zhat)

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.gamma, self.grad_gamma), (self.beta, self.grad_beta)]


class PreNormResidualBlock:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_blocks: int,
        activation: str = "gelu",
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.norm = LayerNorm(dim)
        self.fc1 = Linear(dim, hidden_dim, init="he", rng=rng)
        self.act = GELU() if activation == "gelu" else ReLU()
        self.fc2 = Linear(hidden_dim, dim, init="glorot", rng=rng)
        self.alpha = 1.0 / math.sqrt(float(num_blocks))

    def forward(self, H: np.ndarray) -> np.ndarray:
        U = self.norm.forward(H)
        F_out = self.fc2.forward(self.act.forward(self.fc1.forward(U)))
        return H + self.alpha * F_out

    def backward(self, G_out: np.ndarray) -> np.ndarray:
        G_f = self.alpha * G_out
        G_u = self.fc1.backward(self.act.backward(self.fc2.backward(G_f)))
        G_norm = self.norm.backward(G_u)
        return G_out + G_norm

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return (
            self.norm.params_and_grads()
            + self.fc1.params_and_grads()
            + self.fc2.params_and_grads()
        )


class Sequential:
    def __init__(self, layers: Sequence[object]) -> None:
        self.layers = list(layers)

    def forward(self, X: np.ndarray) -> np.ndarray:
        H = X
        for layer in self.layers:
            H = layer.forward(H)  # type: ignore[attr-defined]
        return H

    def backward(self, G_out: np.ndarray) -> np.ndarray:
        G = G_out
        for layer in reversed(self.layers):
            G = layer.backward(G)  # type: ignore[attr-defined]
        return G

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        for layer in self.layers:
            pairs.extend(layer.params_and_grads())  # type: ignore[attr-defined]
        return pairs


def softmax_cross_entropy(
    logits: np.ndarray, targets: np.ndarray
) -> Tuple[float, np.ndarray]:
    B = logits.shape[0]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
    loss = float(-np.mean(np.log(probs[np.arange(B), targets] + 1e-15)))
    grad = probs.copy()
    grad[np.arange(B), targets] -= 1.0
    grad /= float(B)
    return loss, grad


def mse_loss(preds: np.ndarray, targets: np.ndarray) -> Tuple[float, np.ndarray]:
    diff = preds - targets
    loss = float(np.mean(diff * diff))
    grad = (2.0 / float(preds.size)) * diff
    return loss, grad


def warmup_cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    lr_max: float,
    lr_min: float = 0.0,
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return lr_max * (float(step) / float(warmup_steps))
    denom = float(max(1, total_steps - warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / denom)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


class AdamW:
    def __init__(
        self,
        weight_decay: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m: List[np.ndarray] = []
        self.v: List[np.ndarray] = []
        self.t = 0

    def step(
        self, params_and_grads: Sequence[Tuple[np.ndarray, np.ndarray]], lr: float
    ) -> None:
        if not self.m:
            self.m = [np.zeros_like(p) for p, _ in params_and_grads]
            self.v = [np.zeros_like(p) for p, _ in params_and_grads]
        self.t += 1
        b1_corr = 1.0 - (self.beta1 ** self.t)
        b2_corr = 1.0 - (self.beta2 ** self.t)
        for i, (p, g) in enumerate(params_and_grads):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / b1_corr
            v_hat = self.v[i] / b2_corr
            if self.weight_decay > 0.0 and p.ndim >= 2:
                p *= 1.0 - lr * self.weight_decay
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ============================================================================
# Utilitario de diferencas finitas centradas
# ============================================================================


def relative_grad_error(
    arr: np.ndarray,
    analytic_grad: np.ndarray,
    loss_fn: Callable[[], float],
    eps: float = 1e-6,
) -> float:
    num_grad = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = float(arr[idx])
        arr[idx] = orig + eps
        loss_p = loss_fn()
        arr[idx] = orig - eps
        loss_m = loss_fn()
        arr[idx] = orig
        num_grad[idx] = (loss_p - loss_m) / (2.0 * eps)
        it.iternext()
    denom = max(
        1.0,
        float(np.linalg.norm(analytic_grad) + np.linalg.norm(num_grad)),
    )
    return float(np.linalg.norm(analytic_grad - num_grad) / denom)


# ============================================================================
# Testes de verificacao
# ============================================================================


def verify_individual_layers() -> None:
    rng = np.random.default_rng(42)

    # 1. Linear
    X = rng.normal(size=(4, 5))
    W_probe = rng.normal(size=(4, 3))
    lin = Linear(5, 3, init="glorot", rng=rng)
    Y = lin.forward(X)
    G_X = lin.backward(W_probe)
    err_x = relative_grad_error(X, G_X, lambda: float(np.sum(lin.forward(X) * W_probe)))
    err_w = relative_grad_error(
        lin.W, lin.grad_W, lambda: float(np.sum(lin.forward(X) * W_probe))
    )
    err_b = relative_grad_error(
        lin.b, lin.grad_b, lambda: float(np.sum(lin.forward(X) * W_probe))
    )
    assert max(err_x, err_w, err_b) < 1e-8

    # 2. ReLU (evitando entradas proximas de 0)
    Z_relu = rng.normal(size=(4, 6))
    Z_relu += np.where(Z_relu >= 0.0, 0.3, -0.3)
    probe_relu = rng.normal(size=(4, 6))
    relu = ReLU()
    _ = relu.forward(Z_relu)
    G_relu = relu.backward(probe_relu)
    err_relu = relative_grad_error(
        Z_relu, G_relu, lambda: float(np.sum(relu.forward(Z_relu) * probe_relu))
    )
    assert err_relu < 1e-8

    # 3. GELU
    Z_gelu = rng.normal(size=(4, 6))
    probe_gelu = rng.normal(size=(4, 6))
    gelu = GELU()
    _ = gelu.forward(Z_gelu)
    G_gelu = gelu.backward(probe_gelu)
    err_gelu = relative_grad_error(
        Z_gelu, G_gelu, lambda: float(np.sum(gelu.forward(Z_gelu) * probe_gelu))
    )
    assert err_gelu < 1e-8

    # 4. LayerNorm
    Z_ln = rng.normal(loc=2.0, scale=1.5, size=(4, 6))
    probe_ln = rng.normal(size=(4, 6))
    ln = LayerNorm(6, eps=1e-5)
    ln.gamma = rng.normal(loc=1.0, scale=0.3, size=(6,))
    ln.beta = rng.normal(loc=0.0, scale=0.2, size=(6,))
    _ = ln.forward(Z_ln)
    G_ln = ln.backward(probe_ln)
    err_ln_z = relative_grad_error(
        Z_ln, G_ln, lambda: float(np.sum(ln.forward(Z_ln) * probe_ln))
    )
    err_ln_g = relative_grad_error(
        ln.gamma, ln.grad_gamma, lambda: float(np.sum(ln.forward(Z_ln) * probe_ln))
    )
    err_ln_b = relative_grad_error(
        ln.beta, ln.grad_beta, lambda: float(np.sum(ln.forward(Z_ln) * probe_ln))
    )
    assert max(err_ln_z, err_ln_g, err_ln_b) < 1e-8

    # 5. PreNormResidualBlock (GELU)
    H_res = rng.normal(size=(3, 5))
    probe_res = rng.normal(size=(3, 5))
    blk = PreNormResidualBlock(5, 8, num_blocks=4, activation="gelu", rng=rng)
    blk.norm.gamma = rng.normal(loc=1.0, scale=0.25, size=(5,))
    blk.norm.beta = rng.normal(loc=0.0, scale=0.25, size=(5,))
    _ = blk.forward(H_res)
    G_res = blk.backward(probe_res)
    err_res_h = relative_grad_error(
        H_res, G_res, lambda: float(np.sum(blk.forward(H_res) * probe_res))
    )
    max_blk_param = max(
        relative_grad_error(
            p, g, lambda: float(np.sum(blk.forward(H_res) * probe_res))
        )
        for p, g in blk.params_and_grads()
    )
    assert max(err_res_h, max_blk_param) < 1e-8

    print(
        "Camadas individuais OK (max erro relativo = %.2e)"
        % max(
            err_x,
            err_w,
            err_b,
            err_relu,
            err_gelu,
            err_ln_z,
            err_ln_g,
            err_ln_b,
            err_res_h,
            max_blk_param,
        )
    )


def verify_full_network_gradcheck() -> None:
    rng = np.random.default_rng(2026)
    X = rng.normal(size=(4, 3))
    y_cls = np.array([0, 2, 1, 2])
    y_reg = rng.normal(size=(4, 3))

    net = Sequential(
        [
            Linear(3, 6, init="he", rng=rng),
            ReLU(),
            PreNormResidualBlock(6, 8, num_blocks=2, activation="gelu", rng=rng),
            LayerNorm(6),
            Linear(6, 3, init="glorot", rng=rng),
        ]
    )
    # Deslocar vieses iniciais para evitar z = 0 na ReLU durante diferencas finitas
    net.layers[0].b[:] = 0.25  # type: ignore[attr-defined]
    net.layers[3].gamma[:] = rng.normal(1.0, 0.2, size=(6,))  # type: ignore[attr-defined]

    # Softmax cross-entropy
    logits = net.forward(X)
    assert float(np.min(np.abs(net.layers[0].forward(X)))) > 1e-2  # type: ignore[attr-defined]
    _, g_logits = softmax_cross_entropy(logits, y_cls)
    g_x = net.backward(g_logits)
    errs_ce = [
        relative_grad_error(
            X, g_x, lambda: softmax_cross_entropy(net.forward(X), y_cls)[0]
        )
    ]
    for p, g in net.params_and_grads():
        errs_ce.append(
            relative_grad_error(
                p, g, lambda: softmax_cross_entropy(net.forward(X), y_cls)[0]
            )
        )
    max_ce = max(errs_ce)
    assert max_ce < 1e-7

    # MSE loss
    preds = net.forward(X)
    _, g_preds = mse_loss(preds, y_reg)
    g_x_mse = net.backward(g_preds)
    errs_mse = [
        relative_grad_error(
            X, g_x_mse, lambda: mse_loss(net.forward(X), y_reg)[0]
        )
    ]
    for p, g in net.params_and_grads():
        errs_mse.append(
            relative_grad_error(
                p, g, lambda: mse_loss(net.forward(X), y_reg)[0]
            )
        )
    max_mse = max(errs_mse)
    assert max_mse < 1e-7

    print(
        "Gradcheck rede completa OK (CE max=%.2e, MSE max=%.2e)"
        % (max_ce, max_mse)
    )


def verify_layernorm_invariance_and_orthogonality() -> None:
    rng = np.random.default_rng(11)
    Z = rng.normal(loc=3.0, scale=2.5, size=(5, 8))
    ln = LayerNorm(8, eps=1e-12)
    ln.gamma = rng.normal(1.0, 0.2, size=(8,))
    ln.beta = rng.normal(0.0, 0.2, size=(8,))

    Y_orig = ln.forward(Z)
    Y_scaled_shifted = ln.forward(4.5 * Z - 7.25)
    inv_err = float(np.max(np.abs(Y_orig - Y_scaled_shifted)))
    assert inv_err < 1e-9

    # Ortogonalidade do gradiente da LayerNorm: <g_z, 1> = 0 e <g_z, z_hat> = 0
    _ = ln.forward(Z)
    dY = rng.normal(size=(5, 8))
    dZ = ln.backward(dY)
    orth_1 = float(np.max(np.abs(np.sum(dZ, axis=-1))))
    orth_zhat = float(np.max(np.abs(np.sum(dZ * ln._z_hat, axis=-1))))
    assert orth_1 < 1e-12 and orth_zhat < 1e-12
    print(
        "LayerNorm invariancia (%.2e) e ortogonalidade (%.2e, %.2e) OK"
        % (inv_err, orth_1, orth_zhat)
    )


def verify_adamw_decoupled_decay() -> None:
    W = np.array([[2.0, -4.0], [1.0, 3.0]])
    b = np.array([5.0, -2.0])
    opt = AdamW(weight_decay=0.2)
    opt.step([(W, np.zeros_like(W)), (b, np.zeros_like(b))], lr=0.1)
    expected_W = (1.0 - 0.1 * 0.2) * np.array([[2.0, -4.0], [1.0, 3.0]])
    expected_b = np.array([5.0, -2.0])
    assert np.allclose(W, expected_W, atol=1e-12)
    assert np.allclose(b, expected_b, atol=1e-12)
    print("AdamW weight decay desacoplado apenas em pesos 2D OK")


def run_canonical_experiments() -> Tuple[float, float, float, float]:
    # Experimento 1: XOR
    rng_xor = np.random.default_rng(7)
    X_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor = np.array([0, 1, 1, 0])

    xor_net = Sequential(
        [
            Linear(2, 16, init="he", rng=rng_xor),
            ReLU(),
            Linear(16, 2, init="glorot", rng=rng_xor),
        ]
    )
    opt_xor = AdamW(weight_decay=1e-3)
    xor_loss = 1.0
    for step in range(1, 301):
        lr_t = warmup_cosine_lr(step, 300, 20, lr_max=0.05, lr_min=0.002)
        logits = xor_net.forward(X_xor)
        xor_loss, g_logits = softmax_cross_entropy(logits, y_xor)
        xor_net.backward(g_logits)
        opt_xor.step(xor_net.params_and_grads(), lr_t)

    xor_preds = np.argmax(xor_net.forward(X_xor), axis=1)
    xor_acc = float(np.mean(xor_preds == y_xor))
    assert xor_acc == 1.0 and xor_loss < 0.02

    # Experimento 2: Regressao y = sin(2*pi*x) com MLP residual pre-norma
    rng_sin = np.random.default_rng(42)
    X_train = np.linspace(-1.0, 1.0, 80).reshape(-1, 1)
    y_train = np.sin(2.0 * math.pi * X_train)
    X_test = np.linspace(-0.97, 0.97, 200).reshape(-1, 1)
    y_test = np.sin(2.0 * math.pi * X_test)

    sin_net = Sequential(
        [
            Linear(1, 32, init="he", rng=rng_sin),
            PreNormResidualBlock(32, 32, num_blocks=2, activation="gelu", rng=rng_sin),
            PreNormResidualBlock(32, 32, num_blocks=2, activation="gelu", rng=rng_sin),
            LayerNorm(32),
            Linear(32, 1, init="glorot", rng=rng_sin),
        ]
    )
    opt_sin = AdamW(weight_decay=1e-4)
    total_steps = 600
    for step in range(1, total_steps + 1):
        lr_t = warmup_cosine_lr(step, total_steps, 40, lr_max=0.03, lr_min=1e-4)
        preds = sin_net.forward(X_train)
        _, g_preds = mse_loss(preds, y_train)
        sin_net.backward(g_preds)
        opt_sin.step(sin_net.params_and_grads(), lr_t)

    train_mse, _ = mse_loss(sin_net.forward(X_train), y_train)
    test_mse, _ = mse_loss(sin_net.forward(X_test), y_test)
    assert train_mse < 0.005 and test_mse < 0.005

    print(
        "Experimentos canonicos OK | XOR: acc=%.1f%%, loss=%.6f | sin(2*pi*x): train_mse=%.6f, test_mse=%.6f"
        % (100.0 * xor_acc, xor_loss, train_mse, test_mse)
    )
    return xor_acc, xor_loss, train_mse, test_mse


if __name__ == "__main__":
    verify_individual_layers()
    verify_full_network_gradcheck()
    verify_layernorm_invariance_and_orthogonality()
    verify_adamw_decoupled_decay()
    run_canonical_experiments()
    print("TODOS OS TESTES DO APENDICE C PASSARAM.")
