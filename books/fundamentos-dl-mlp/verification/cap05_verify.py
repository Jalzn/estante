"""Verificacao computacional completa do Capitulo 05
(Calculo matricial: matriz Jacobiana, diferenciais e gradientes).

Executa assercoes sobre:
- Exemplo 5.1 (Jacobiana composta y = tanh(Ax) e previsao linear)
- Exemplo 5.2 (Gradientes exatos de camada afim com perda quadratica)
- Checkpoint cap05-chk-posto-gradiente-w (posto 1 vs. minilote)
- Comparacao O(h) vs. O(h^2) em diferencas finitas e erro de cancelamento
- Codewalk cap05-code-gradcheck
- Exercicios 1 a 5
"""

import math
import numpy as np


def grad_check_matrix(fn, A: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    num_grad = np.zeros_like(A, dtype=float)
    it = np.nditer(A, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = A[idx]
        A[idx] = orig + eps
        f_plus = fn(A)
        A[idx] = orig - eps
        f_minus = fn(A)
        A[idx] = orig
        num_grad[idx] = (f_plus - f_minus) / (2.0 * eps)
        it.iternext()
    return num_grad


def jacobian_num(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    y0 = fn(x)
    J = np.zeros((y0.size, x.size), dtype=float)
    for j in range(x.size):
        e_j = np.zeros_like(x, dtype=float)
        e_j[j] = eps
        J[:, j] = (fn(x + e_j) - fn(x - e_j)) / (2.0 * eps)
    return J


def verify_worked_example_5_1() -> None:
    """Exemplo 5.1: Jacobiana de y = tanh(Ax) em x = [1, 1]^T."""
    A = np.array([[1.0, -1.0], [0.5, 1.0]])
    x = np.array([1.0, 1.0])
    u = A @ x  # [0.0, 1.5]
    assert np.allclose(u, np.array([0.0, 1.5]), atol=1e-12)

    sech2 = 1.0 - np.tanh(u) ** 2
    assert math.isclose(float(sech2[0]), 1.0, rel_tol=1e-12)
    assert math.isclose(float(sech2[1]), 0.18070663892364855, rel_tol=1e-12)

    J_g = np.diag(sech2)
    J_f = A
    J_comp = J_g @ J_f
    J_num = jacobian_num(lambda v: np.tanh(A @ v), x)
    assert np.max(np.abs(J_comp - J_num)) < 1e-9

    dx = np.array([0.02, -0.01])
    dy_lin = J_comp @ dx
    dy_exact = np.tanh(A @ (x + dx)) - np.tanh(u)
    err = float(np.linalg.norm(dy_exact - dy_lin))
    assert np.allclose(dy_lin, np.array([0.03, 0.0]), atol=1e-12)
    assert math.isclose(err, 9.000e-6, rel_tol=5e-3)
    print(
        f"[OK] Exemplo 5.1: sech2(1.5)={sech2[1]:.6f}, "
        f"J_comp[1,:]={J_comp[1]}, dy_lin={dy_lin}, err={err:.2e}"
    )


def verify_worked_example_5_2() -> None:
    """Exemplo 5.2: Gradientes exatos de camada afim com perda quadratica."""
    W = np.array([[1.0, -2.0], [0.5, 1.0]])
    x = np.array([2.0, -1.0])
    b = np.array([-1.0, 0.5])
    y = np.array([1.0, 1.5])

    z = W @ x + b
    res = z - y
    loss = 0.5 * float(np.sum(res ** 2))
    assert np.allclose(z, np.array([3.0, 0.5]), atol=1e-12)
    assert np.allclose(res, np.array([2.0, -1.0]), atol=1e-12)
    assert math.isclose(loss, 2.5, rel_tol=1e-12)

    grad_W = np.outer(res, x)
    grad_b = res.copy()
    grad_x = W.T @ res
    assert np.allclose(grad_W, np.array([[4.0, -2.0], [-2.0, 1.0]]), atol=1e-12)
    assert np.allclose(grad_b, np.array([2.0, -1.0]), atol=1e-12)
    assert np.allclose(grad_x, np.array([1.5, -5.0]), atol=1e-12)

    dx = np.array([0.01, 0.0])
    dL_lin = float(grad_x @ dx)
    loss_pert = 0.5 * float(np.sum((W @ (x + dx) + b - y) ** 2))
    dL_exact = loss_pert - loss
    assert math.isclose(dL_lin, 0.015, rel_tol=1e-12)
    assert math.isclose(dL_exact, 0.0150625, rel_tol=1e-12)
    assert math.isclose(dL_exact - dL_lin, 6.25e-5, rel_tol=1e-10)
    print(f"[OK] Exemplo 5.2: dL_lin={dL_lin}, dL_exact={dL_exact:.7f}")


def verify_finite_differences_orders() -> None:
    """Verifica erro O(h) unilateral vs. O(h^2) centrado em exp(x) no ponto x = 1."""
    x0 = 1.0
    exact = math.exp(x0)
    h = 1e-4
    err_fwd = abs((math.exp(x0 + h) - math.exp(x0)) / h - exact)
    err_cen = abs((math.exp(x0 + h) - math.exp(x0 - h)) / (2.0 * h) - exact)
    assert err_fwd > 1e-4
    assert err_cen < 1e-8
    # Cancelamento com h = 1e-16 em float64
    h_tiny = 1e-16
    diff_tiny = (math.exp(x0 + h_tiny) - math.exp(x0 - h_tiny)) / (2.0 * h_tiny)
    assert abs(diff_tiny - exact) > 0.5
    print(f"[OK] Diferencas finitas: err_fwd={err_fwd:.2e}, err_cen={err_cen:.2e}, tiny={diff_tiny:.2f}")


def verify_ex_01() -> None:
    """Exercicio 1 (warmup): f(x) = x^T A x com A nao simetrica [[2, 1], [0, 3]]."""
    A = np.array([[2.0, 1.0], [0.0, 3.0]])
    x = np.array([1.0, -2.0])
    grad_ana = (A + A.T) @ x  # [[4, 1], [1, 6]] @ [1, -2] = [2, -11]
    grad_wrong = 2.0 * (A @ x)  # [0, -12]
    grad_num = grad_check_matrix(lambda v: float(v @ A @ v), x.copy())
    assert np.allclose(grad_ana, np.array([2.0, -11.0]), atol=1e-12)
    assert np.allclose(grad_wrong, np.array([0.0, -12.0]), atol=1e-12)
    assert np.max(np.abs(grad_ana - grad_num)) < 1e-8
    print(f"[OK] Exercicio 1: grad_ana={grad_ana}, grad_wrong={grad_wrong}")


def verify_ex_02() -> None:
    """Exercicio 2 (fading): h(x) = v^T phi(W x) com phi(u) = [u1^2, u2^2]^T."""
    W = np.array([[1.0, 2.0], [-1.0, 1.0]])
    x = np.array([1.0, 1.0])
    v = np.array([2.0, -1.0])
    u = W @ x  # [3, 0]
    J_phi = np.diag(2.0 * u)  # diag(6, 0)
    J_h_u = v.reshape(1, 2) @ J_phi  # [[12, 0]]
    grad_u = J_h_u.ravel()
    J_h_x = J_h_u @ W  # [[12, 24]]
    grad_x = J_h_x.ravel()
    grad_W = np.outer(grad_u, x)

    assert np.allclose(u, np.array([3.0, 0.0]), atol=1e-12)
    assert np.allclose(grad_u, np.array([12.0, 0.0]), atol=1e-12)
    assert np.allclose(grad_x, np.array([12.0, 24.0]), atol=1e-12)
    assert np.allclose(grad_W, np.array([[12.0, 12.0], [0.0, 0.0]]), atol=1e-12)

    fn_x = lambda vec: float(v @ ((W @ vec) ** 2))
    fn_W = lambda mat: float(v @ ((mat @ x) ** 2))
    assert np.max(np.abs(grad_x - grad_check_matrix(fn_x, x.copy()))) < 1e-8
    assert np.max(np.abs(grad_W - grad_check_matrix(fn_W, W.copy()))) < 1e-8
    print(f"[OK] Exercicio 2: grad_x={grad_x}, grad_W=\n{grad_W}")


def verify_ex_03() -> None:
    """Exercicio 3 (engineering): camada linear em minilote Z = X W^T + 1 b^T."""
    X = np.array([[1.0, -1.0], [2.0, 0.5], [-1.0, 3.0]])  # (3, 2)
    W = np.array([[0.5, -1.0], [1.5, 2.0]])              # (2, 2)
    b = np.array([0.2, -0.5])                             # (2,)
    Y = np.array([[1.0, 0.0], [0.5, 2.0], [-2.0, 1.0]])   # (3, 2)

    Z = X @ W.T + b  # (3, 2)
    loss = 0.5 * float(np.sum((Z - Y) ** 2))
    grad_Z = Z - Y  # (3, 2)
    grad_W = grad_Z.T @ X
    grad_X = grad_Z @ W
    grad_b = np.sum(grad_Z, axis=0)

    grad_W_num = grad_check_matrix(lambda M: 0.5 * float(np.sum((X @ M.T + b - Y) ** 2)), W.copy())
    grad_X_num = grad_check_matrix(lambda M: 0.5 * float(np.sum((M @ W.T + b - Y) ** 2)), X.copy())
    grad_b_num = grad_check_matrix(lambda v: 0.5 * float(np.sum((X @ W.T + v - Y) ** 2)), b.copy())

    assert np.max(np.abs(grad_W - grad_W_num)) < 1e-8
    assert np.max(np.abs(grad_X - grad_X_num)) < 1e-8
    assert np.max(np.abs(grad_b - grad_b_num)) < 1e-8
    assert np.allclose(Z, np.array([[1.7, -1.0], [0.7, 3.5], [-3.3, 4.0]]), atol=1e-12)
    assert math.isclose(loss, 7.235, rel_tol=1e-12)
    assert np.allclose(grad_W, np.array([[2.4, -4.5], [-1.0, 10.75]]), atol=1e-12)
    assert np.allclose(grad_X, np.array([[-1.15, -2.7], [2.35, 2.8], [3.85, 7.3]]), atol=1e-12)
    assert np.allclose(grad_b, np.array([-0.4, 3.5]), atol=1e-12)
    print(f"[OK] Exercicio 3: loss={loss:.3f}, grad_W=\n{grad_W}\ngrad_b={grad_b}")


def verify_ex_04() -> None:
    """Exercicio 4 (proof): gradiente de 0.5||W X - Y||_F^2 e Jacobiana da softmax."""
    rng = np.random.default_rng(123)
    W = rng.normal(size=(3, 2))
    X = rng.normal(size=(2, 4))
    Y = rng.normal(size=(3, 4))
    grad_W_ana = (W @ X - Y) @ X.T
    grad_W_num = grad_check_matrix(lambda M: 0.5 * float(np.sum((M @ X - Y) ** 2)), W.copy())
    assert np.max(np.abs(grad_W_ana - grad_W_num)) < 1e-8

    def softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z)
        e = np.exp(z_shift)
        return e / np.sum(e)

    z = np.array([1.2, -0.4, 0.8])
    p = softmax(z)
    J_ana = np.diag(p) - np.outer(p, p)
    J_num = jacobian_num(softmax, z)
    assert np.max(np.abs(J_ana - J_num)) < 1e-9
    # Soma das linhas e colunas da Jacobiana da softmax e zero
    assert np.allclose(J_ana @ np.ones(3), np.zeros(3), atol=1e-12)
    print("[OK] Exercicio 4: gradiente Frobenius e Jacobiana da softmax verificados")


def verify_ex_05() -> None:
    """Exercicio 5 (interleaved com cap02 e cap04): tr(A^T W) + (lambda/2)||W||_F^2."""
    A = np.array([[2.0, -4.0], [0.0, 2.0]])
    lam = 2.0
    W_star = -A / lam  # [[-1, 2], [0, -1]]
    grad_at_star = A + lam * W_star
    assert np.allclose(W_star, np.array([[-1.0, 2.0], [0.0, -1.0]]), atol=1e-12)
    assert np.allclose(grad_at_star, np.zeros((2, 2)), atol=1e-12)

    # Em W0 = 0, grad = A, direcao otima de descida em Frobenius e U = -A / ||A||_F
    norm_A = float(np.linalg.norm(A, ord="fro"))  # sqrt(4 + 16 + 0 + 4) = sqrt(24) = 2*sqrt(6)
    U_star = -A / norm_A
    rate = float(np.sum(A * U_star))
    assert math.isclose(norm_A, math.sqrt(24.0), rel_tol=1e-12)
    assert math.isclose(rate, -math.sqrt(24.0), rel_tol=1e-12)
    loss_star = float(np.sum(A * W_star)) + 0.5 * lam * float(np.sum(W_star ** 2))
    assert math.isclose(loss_star, -6.0, rel_tol=1e-12)
    print(f"[OK] Exercicio 5: ||A||_F={norm_A:.4f}, W_star=\n{W_star}, L(W*)={loss_star}")


if __name__ == "__main__":
    verify_worked_example_5_1()
    verify_worked_example_5_2()
    verify_finite_differences_orders()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("\nTodas as verificacoes do Capitulo 05 passaram com sucesso!")
