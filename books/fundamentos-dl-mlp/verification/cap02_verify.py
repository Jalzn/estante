"""Verificacao computacional completa do Capitulo 02 (cap02.yaml).

Valida via assercoes explicitas:
- Identidades de derivadas matriciais (forma linear, quadratica geral e camada afim)
  contra diferencas finitas centradas;
- Regra da cadeia multivariada no layout numerador;
- Exemplo 2.1 (cap02-ex-trab-camada-afim) e Exemplo 2.2 (cap02-ex-trab-nao-convexa-pl);
- Lema da Descida e taxa de convergencia PL em funcao nao convexa;
- Todos os calculos numericos e identidades dos Exercicios 1 a 5 (cap02-ex-01 a cap02-ex-05).

Compatibilidade: Python 3.9+ e NumPy 2.0+ (sem union types X | Y).
"""

import math
import numpy as np


def finite_diff_grad(fn, x, eps=1e-6):
    """Gradiente numerico por diferencas finitas centradas para vetor ou matriz."""
    arr = np.array(x, dtype=float, copy=True)
    grad = np.zeros_like(arr, dtype=float)
    it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = arr[idx]
        arr[idx] = orig + eps
        f_plus = float(fn(arr))
        arr[idx] = orig - eps
        f_minus = float(fn(arr))
        arr[idx] = orig
        grad[idx] = (f_plus - f_minus) / (2.0 * eps)
        it.iternext()
    return grad


def finite_diff_jacobian(fn, x, eps=1e-6):
    """Jacobiana numerica (m x d) no layout numerador por diferencas finitas centradas."""
    x = np.asarray(x, dtype=float)
    y0 = np.asarray(fn(x), dtype=float)
    J = np.zeros((y0.size, x.size), dtype=float)
    for j in range(x.size):
        e_j = np.zeros_like(x, dtype=float)
        e_j[j] = eps
        J[:, j] = (np.asarray(fn(x + e_j)) - np.asarray(fn(x - e_j))) / (2.0 * eps)
    return J


def verify_matrix_calculus_identities():
    """Valida identidades gerais da Secao 2 e Secao 3 via diferencas finitas."""
    rng = np.random.default_rng(42)

    # 1) Forma linear a^T x
    a = rng.normal(size=4)
    x = rng.normal(size=4)
    grad_lin_num = finite_diff_grad(lambda v: float(np.dot(a, v)), x)
    assert np.allclose(grad_lin_num, a, atol=1e-8)

    # 2) Forma quadratica geral (A nao simetrica): grad = (A + A^T) x
    A = rng.normal(size=(4, 4))
    grad_quad_ana = (A + A.T) @ x
    grad_quad_num = finite_diff_grad(lambda v: float(v @ A @ v), x)
    assert np.allclose(grad_quad_num, grad_quad_ana, atol=1e-8)

    # 3) Regra da cadeia multivariada: J_{g o f}(x) = J_g(f(x)) J_f(x)
    W = rng.normal(size=(3, 4))
    b = rng.normal(size=3)
    C = rng.normal(size=(2, 3))
    f_fn = lambda v: W @ v + b
    g_fn = lambda u: C @ np.tanh(u)
    u = f_fn(x)
    J_f = W
    J_g = C @ np.diag(1.0 - np.tanh(u) ** 2)
    J_comp_ana = J_g @ J_f
    J_comp_num = finite_diff_jacobian(lambda v: g_fn(f_fn(v)), x)
    assert J_comp_ana.shape == (2, 4)
    assert np.allclose(J_comp_ana, J_comp_num, atol=1e-8)

    # 4) Gradientes de camada afim z = W x + b para perda arbitraria L(z) = sum(sin(z)^2)
    loss_z = lambda z: float(np.sum(np.sin(z) ** 2))
    grad_z_fn = lambda z: 2.0 * np.sin(z) * np.cos(z)
    z = W @ x + b
    gz = grad_z_fn(z)
    grad_W_ana = np.outer(gz, x)
    grad_x_ana = W.T @ gz
    grad_b_ana = gz.copy()
    assert np.allclose(finite_diff_grad(lambda M: loss_z(M @ x + b), W), grad_W_ana, atol=1e-8)
    assert np.allclose(finite_diff_grad(lambda v: loss_z(W @ v + b), x), grad_x_ana, atol=1e-8)
    assert np.allclose(finite_diff_grad(lambda c: loss_z(W @ x + c), b), grad_b_ana, atol=1e-8)


def verify_worked_example_1():
    """Valida todos os numeros do Exemplo 2.1 (cap02-ex-trab-camada-afim)."""
    W = np.array([[1.0, -2.0], [0.5, 1.0]])
    x = np.array([2.0, -1.0])
    b = np.array([-1.0, 0.5])
    y = np.array([1.0, 1.5])

    z = W @ x + b
    assert np.allclose(z, np.array([3.0, 0.5]), atol=1e-12)

    res = z - y
    assert np.allclose(res, np.array([2.0, -1.0]), atol=1e-12)

    loss = 0.5 * float(np.dot(res, res))
    assert math.isclose(loss, 2.5, abs_tol=1e-12)

    grad_z = res
    grad_W = np.outer(grad_z, x)
    grad_b = grad_z.copy()
    grad_x = W.T @ grad_z

    assert np.allclose(grad_W, np.array([[4.0, -2.0], [-2.0, 1.0]]), atol=1e-12)
    assert np.allclose(grad_b, np.array([2.0, -1.0]), atol=1e-12)
    assert np.allclose(grad_x, np.array([1.5, -5.0]), atol=1e-12)

    # Checagem por diferencas finitas
    loss_fn_W = lambda M: 0.5 * float(np.sum((M @ x + b - y) ** 2))
    loss_fn_x = lambda v: 0.5 * float(np.sum((W @ v + b - y) ** 2))
    assert np.allclose(finite_diff_grad(loss_fn_W, W), grad_W, atol=1e-8)
    assert np.allclose(finite_diff_grad(loss_fn_x, x), grad_x, atol=1e-8)

    # Teste da variacao linear vs exata para dx = [0.01, 0]^T
    dx = np.array([0.01, 0.0])
    dL_lin = float(np.dot(grad_x, dx))
    dL_exact = loss_fn_x(x + dx) - loss
    assert math.isclose(dL_lin, 0.015, abs_tol=1e-12)
    assert math.isclose(dL_exact, 0.0150625, abs_tol=1e-12)
    assert math.isclose(dL_exact - dL_lin, 6.25e-5, abs_tol=1e-12)

    # Checkpoint 1: posto de grad_W para exemplo unico e igual a 1
    assert np.linalg.matrix_rank(grad_W) == 1


def verify_worked_example_2():
    """Valida Exemplo 2.2: f(x) = x^2 + 2*sin^2(x), nao convexa, L=6 e PL com mu=0.5."""
    f = lambda x: x ** 2 + 2.0 * (np.sin(x) ** 2)
    fp = lambda x: 2.0 * x + 2.0 * np.sin(2.0 * x)
    fpp = lambda x: 2.0 + 4.0 * np.cos(2.0 * x)

    # Checagem de derivadas via diferencas finitas
    x_chk = 1.2345
    eps = 1e-6
    assert math.isclose((f(x_chk + eps) - f(x_chk - eps)) / (2.0 * eps), fp(x_chk), abs_tol=1e-8)
    assert math.isclose((fp(x_chk + eps) - fp(x_chk - eps)) / (2.0 * eps), fpp(x_chk), abs_tol=1e-8)

    # Nao convexidade em x0 = pi/2 e suavidade L = 6
    x0 = math.pi / 2.0
    assert math.isclose(fpp(x0), -2.0, abs_tol=1e-12)
    assert math.isclose(fpp(0.0), 6.0, abs_tol=1e-12)

    # Malha fina para confirmar max |f''| = 6 e min (f')^2 / (2f) ~= 0.5052 > 0.5
    xs = np.concatenate([
        np.linspace(1e-7, 10.0, 500000),
        np.linspace(10.0, 200.0, 200000),
    ])
    max_curv = float(np.max(np.abs(fpp(xs))))
    assert math.isclose(max_curv, 6.0, abs_tol=1e-6)

    ratios = (fp(xs) ** 2) / (2.0 * f(xs))
    idx_min = int(np.argmin(ratios))
    mu_star = float(ratios[idx_min])
    x_min_ratio = float(xs[idx_min])
    assert math.isclose(mu_star, 0.5051589, abs_tol=1e-4)
    assert math.isclose(x_min_ratio, 2.1647, abs_tol=1e-3)
    assert mu_star > 0.5

    # Passo de GD a partir de x0 = pi/2 com eta = 1/L = 1/6
    L = 6.0
    mu = 0.5
    eta = 1.0 / L
    f0 = f(x0)
    fp0 = fp(x0)
    assert math.isclose(f0, (math.pi ** 2) / 4.0 + 2.0, abs_tol=1e-12)
    assert math.isclose(f0, 4.4674011, abs_tol=1e-5)
    assert math.isclose(fp0, math.pi, abs_tol=1e-12)

    x1 = x0 - eta * fp0
    f1 = f(x1)
    assert math.isclose(x1, math.pi / 3.0, abs_tol=1e-12)
    assert math.isclose(f1, (math.pi ** 2) / 9.0 + 1.5, abs_tol=1e-12)
    assert math.isclose(f1, 2.5966227, abs_tol=1e-5)

    descent_bound = f0 - (fp0 ** 2) / (2.0 * L)
    pl_bound = (1.0 - mu / L) * f0
    assert math.isclose(descent_bound, 3.6449340, abs_tol=1e-5)
    assert math.isclose(pl_bound, 4.0951177, abs_tol=1e-5)
    assert f1 <= descent_bound
    assert f1 <= pl_bound

    # Verifica taxa PL ao longo de 20 passos de GD
    xt = x0
    for t in range(21):
        assert f(xt) <= ((1.0 - mu / L) ** t) * f0 + 1e-12
        xt = xt - eta * fp(xt)


def verify_ex_01():
    """Valida Exercicio 1 (cap02-ex-01)."""
    A = np.array([[4.0, 1.0], [1.0, 2.0]])
    b = np.array([5.0, 3.0])
    f = lambda x: 0.5 * float(x @ A @ x) - float(np.dot(b, x)) + 3.0

    x_star = np.linalg.solve(A, b)
    assert np.allclose(x_star, np.array([1.0, 1.0]), atol=1e-12)
    assert math.isclose(f(x_star), -1.0, abs_tol=1e-12)

    # Gradiente nulo em x_star e checagem por diferencas finitas em ponto generico
    assert np.allclose(A @ x_star - b, np.zeros(2), atol=1e-12)
    x_p = np.array([2.3, -1.7])
    assert np.allclose(finite_diff_grad(f, x_p), A @ x_p - b, atol=1e-8)

    # Autovalores da Hessiana
    eigvals = np.sort(np.linalg.eigvalsh(A))
    assert np.allclose(eigvals, np.array([3.0 - math.sqrt(2.0), 3.0 + math.sqrt(2.0)]), atol=1e-12)
    assert np.all(eigvals > 0.0)


def verify_ex_02():
    """Valida Exercicio 2 (cap02-ex-02)."""
    W = np.array([[1.0, 2.0], [-1.0, 1.0]])
    x = np.array([1.0, 1.0])
    v = np.array([2.0, -1.0])

    u = W @ x
    a = u ** 2
    assert np.allclose(u, np.array([3.0, 0.0]), atol=1e-12)
    assert np.allclose(a, np.array([9.0, 0.0]), atol=1e-12)

    J_phi = np.diag(2.0 * u)
    J_u = v @ J_phi  # (1, 2) como vetor 1D
    grad_u = J_u.copy()
    grad_x = (J_u @ W).ravel()
    grad_W = np.outer(grad_u, x)

    assert np.allclose(grad_u, np.array([12.0, 0.0]), atol=1e-12)
    assert np.allclose(grad_x, np.array([12.0, 24.0]), atol=1e-12)
    assert np.allclose(grad_W, np.array([[12.0, 12.0], [0.0, 0.0]]), atol=1e-12)

    # Validacao independente por diferencas finitas
    h_x = lambda vec: float(np.dot(v, (W @ vec) ** 2))
    h_W = lambda mat: float(np.dot(v, (mat @ x) ** 2))
    assert np.allclose(finite_diff_grad(h_x, x), grad_x, atol=1e-7)
    assert np.allclose(finite_diff_grad(h_W, W), grad_W, atol=1e-7)


def verify_ex_03():
    """Valida Exercicio 3 (cap02-ex-03): perda logistica regularizada e limiar 2/L."""
    a = np.array([2.0, -1.0])
    y = 1.0
    lam = 0.75
    L = 0.25 * float(np.dot(a, a)) + lam
    assert math.isclose(L, 2.0, abs_tol=1e-12)

    def loss(w):
        m = y * float(np.dot(a, w))
        return float(np.logaddexp(0.0, -m) + 0.5 * lam * np.dot(w, w))

    def grad(w):
        m = y * float(np.dot(a, w))
        sig_neg = 1.0 / (1.0 + math.exp(m))
        return -y * sig_neg * a + lam * w

    def hess(w):
        m = y * float(np.dot(a, w))
        p = 1.0 / (1.0 + math.exp(-m))
        return (p * (1.0 - p)) * np.outer(a, a) + lam * np.eye(w.size)

    w_test = np.array([0.5, -0.5])
    assert np.allclose(finite_diff_grad(loss, w_test), grad(w_test), atol=1e-8)

    H_num = finite_diff_jacobian(grad, w_test)
    H_ana = hess(w_test)
    err_fro = float(np.linalg.norm(H_num - H_ana, ord="fro"))
    assert err_fro < 1e-7
    assert math.isclose(err_fro, 1.9258e-11, rel_tol=0.1)

    # Cota L = 2.0 e atingida exatamente em w = 0
    ev0 = np.sort(np.linalg.eigvalsh(hess(np.zeros(2))))
    assert np.allclose(ev0, np.array([0.75, 2.0]), atol=1e-12)

    # Trajetorias de 15 passos a partir de w0 = 0
    def run_gd(mult):
        w = np.zeros(2, dtype=float)
        eta = mult / L
        hist = [loss(w)]
        for _ in range(15):
            w = w - eta * grad(w)
            hist.append(loss(w))
        return hist

    h1 = run_gd(1.0)
    h19 = run_gd(1.9)
    h3 = run_gd(3.0)

    assert math.isclose(h1[0], math.log(2.0), abs_tol=1e-12)
    assert math.isclose(h1[1], 0.369117, abs_tol=1e-5)
    assert math.isclose(h1[-1], 0.367178, abs_tol=1e-5)
    assert math.isclose(h19[1], 0.511986, abs_tol=1e-5)
    assert math.isclose(h19[-1], 0.367178, abs_tol=1e-5)
    assert math.isclose(h3[1], 1.077933, abs_tol=1e-5)
    assert math.isclose(h3[-1], 1.739687, abs_tol=1e-5)
    assert h1[1] < h1[0] and h19[1] < h19[0] and h3[1] > h3[0]


def verify_ex_04():
    """Valida Exercicio 4 (cap02-ex-04): contraexemplo g(x1, x2) = 0.5*(x1 + sin(x2))^2."""
    g = lambda x: 0.5 * ((x[0] + math.sin(x[1])) ** 2)
    grad_g = lambda x: (x[0] + math.sin(x[1])) * np.array([1.0, math.cos(x[1])])

    def hess_g(x):
        r = x[0] + math.sin(x[1])
        c = math.cos(x[1])
        s = math.sin(x[1])
        return np.array([[1.0, c], [c, c * c - r * s]])

    # Verifica gradiente, Hessiana e desigualdade PL com mu = 1 em 200 pontos aleatorios
    rng = np.random.default_rng(7)
    for pt in rng.uniform(-5.0, 5.0, size=(200, 2)):
        assert np.allclose(finite_diff_grad(g, pt), grad_g(pt), atol=1e-7)
        assert np.allclose(finite_diff_jacobian(grad_g, pt), hess_g(pt), atol=1e-6)
        lhs = 0.5 * float(np.dot(grad_g(pt), grad_g(pt)))
        rhs = 1.0 * g(pt)
        assert lhs >= rhs - 1e-12

    # Nao convexidade no ponto medio m = (0, pi/2) entre (0, 0) e (0, pi)
    p = np.array([0.0, 0.0])
    q = np.array([0.0, math.pi])
    m = 0.5 * (p + q)
    assert math.isclose(g(p), 0.0, abs_tol=1e-12)
    assert math.isclose(g(q), 0.0, abs_tol=1e-12)
    assert math.isclose(g(m), 0.5, abs_tol=1e-12)
    assert np.allclose(hess_g(m), np.diag([1.0, -1.0]), atol=1e-12)


def verify_ex_05():
    """Valida Exercicio 5 (cap02-ex-05): espectro de H, kappa(H) e passos de GD."""
    H = np.array([[11.0, 9.0], [9.0, 11.0]])
    eigvals, eigvecs = np.linalg.eigh(H)
    assert np.allclose(eigvals, np.array([2.0, 20.0]), atol=1e-12)

    L = float(eigvals[-1])
    mu = float(eigvals[0])
    kappa = L / mu
    assert math.isclose(kappa, 10.0, abs_tol=1e-12)

    # Verifica que q1 e q2 sao autovetores unitarios de H
    q1 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    q2 = np.array([1.0, -1.0]) / math.sqrt(2.0)
    assert np.allclose(H @ q1, 20.0 * q1, atol=1e-12)
    assert np.allclose(H @ q2, 2.0 * q2, atol=1e-12)

    # Numero de iteracoes T para fator 1e-6 com kappa=10 e kappa=1000
    T_10_real = math.log(1e6) / (-math.log(1.0 - 1.0 / 10.0))
    T_1000_real = math.log(1e6) / (-math.log(1.0 - 1.0 / 1000.0))
    assert math.isclose(T_10_real, 131.13, abs_tol=1e-2)
    assert math.ceil(T_10_real) == 132
    assert math.isclose(T_1000_real, 13808.6, abs_tol=0.1)
    assert math.ceil(T_1000_real) == 13809

    # Passo exato a partir de x0 = [1, -1]^T com eta = 1/L = 1/20
    x0 = np.array([1.0, -1.0])
    eta = 1.0 / L
    f = lambda x: 0.5 * float(x @ H @ x)
    x1 = x0 - eta * (H @ x0)
    assert np.allclose(x1, np.array([0.9, -0.9]), atol=1e-12)
    assert math.isclose(f(x0), 2.0, abs_tol=1e-12)
    assert math.isclose(f(x1), 1.62, abs_tol=1e-12)
    assert math.isclose(f(x1) / f(x0), 0.81, abs_tol=1e-12)
    assert f(x1) / f(x0) < 1.0 - 1.0 / kappa


def main():
    verify_matrix_calculus_identities()
    verify_worked_example_1()
    verify_worked_example_2()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("cap02_verify.py: ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
