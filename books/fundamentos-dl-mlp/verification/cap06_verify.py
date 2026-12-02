"""Verificacao computacional completa do Capitulo 06
(Hessiana, expansao de Taylor, convexidade, L-suavidade e PL).

Executa assercoes sobre:
- Laboratorio interativo cap06-lab-taylor-hessiana (pontos e autovalores de nonconvex)
- Exemplo 6.1 (classificacao de pontos criticos de f(x, y) = x^3 - 3x + y^2)
- Checkpoint cap06-chk-passo-2-sobre-l (limiar eta = 2/L em f(x) = 2x^2)
- Exemplo 6.2 (funcao nao convexa L-suave que satisfaz PL: f(x) = x^2 + 2 sin^2(x))
- Checkpoint cap06-chk-pl-vs-convexidade (f(x) = x^4)
- Codewalk cap06-code-taylor-pl (erro O(||delta||^3) e trajetoria PL)
- Exercicios 1 a 5
"""

import math
import numpy as np


def verify_lab_taylor_hessian() -> None:
    """Confere autovalores da superficie nao convexa do lab nos presets."""
    def hess_nonconvex(x: float, y: float) -> np.ndarray:
        cx, sx = math.cos(1.5 * x), math.sin(1.5 * x)
        cy, sy = math.cos(1.5 * y), math.sin(1.5 * y)
        hxx = 0.7 - 1.35 * cx * cy
        hyy = 0.7 - 1.35 * cx * cy
        hxy = 1.35 * sx * sy
        return np.array([[hxx, hxy], [hxy, hyy]])

    # Perto de minimo (1.25, 0.0) -> H > 0
    ev_min = np.linalg.eigvalsh(hess_nonconvex(1.25, 0.0))
    assert ev_min[0] > 0.0 and ev_min[1] > 0.0
    # Perto de sela (1.05, 1.05) -> lambda_min < 0 < lambda_max
    ev_sad = np.linalg.eigvalsh(hess_nonconvex(1.05, 1.05))
    assert ev_sad[0] < 0.0 < ev_sad[1]
    # Ponto inicial (0.8, 0.6) -> curvatura mista
    ev_init = np.linalg.eigvalsh(hess_nonconvex(0.8, 0.6))
    assert ev_init[0] < 0.0 < ev_init[1]
    print(f"[OK] Lab taylor-hessian: min={ev_min}, sela={ev_sad}, init={ev_init}")


def verify_worked_example_6_1() -> None:
    """Exemplo 6.1: f(x, y) = x^3 - 3x + y^2 em P1=(1, 0) e P2=(-1, 0)."""
    def f(x: float, y: float) -> float:
        return x ** 3 - 3.0 * x + y ** 2

    def grad(x: float, y: float) -> np.ndarray:
        return np.array([3.0 * x ** 2 - 3.0, 2.0 * y])

    def hess(x: float, y: float) -> np.ndarray:
        return np.array([[6.0 * x, 0.0], [0.0, 2.0]])

    assert np.allclose(grad(1.0, 0.0), [0.0, 0.0], atol=1e-12)
    assert np.allclose(grad(-1.0, 0.0), [0.0, 0.0], atol=1e-12)
    assert math.isclose(f(1.0, 0.0), -2.0, rel_tol=1e-12)
    assert math.isclose(f(-1.0, 0.0), 2.0, rel_tol=1e-12)

    ev1 = np.linalg.eigvalsh(hess(1.0, 0.0))
    ev2 = np.linalg.eigvalsh(hess(-1.0, 0.0))
    assert np.allclose(ev1, [2.0, 6.0], atol=1e-12)
    assert np.allclose(ev2, [-6.0, 2.0], atol=1e-12)

    # Aproximacao quadratica q2 em torno de P2 = (-1, 0)
    dx, dy = 0.05, -0.04
    q2 = 2.0 - 3.0 * dx ** 2 + dy ** 2
    f_exact = f(-1.0 + dx, dy)
    assert math.isclose(f_exact - q2, dx ** 3, abs_tol=1e-15)
    print(f"[OK] Exemplo 6.1: P1 ev={ev1}, P2 ev={ev2}, resto={f_exact - q2:.2e}")


def verify_checkpoint_passo_2_sobre_l() -> None:
    """Checkpoint 1: f(x) = 0.5*L*x^2 com L = 4, x0 = 1."""
    L = 4.0
    for eta, expected_factor in [(1.0 / L, 0.0), (2.0 / L, -1.0), (2.5 / L, -1.5)]:
        x1 = 1.0 - eta * (L * 1.0)
        assert math.isclose(x1, expected_factor, rel_tol=1e-12)
    print("[OK] Checkpoint 2/L: fatores 0, -1, -1.5 verificados")


def verify_worked_example_6_2() -> None:
    """Exemplo 6.2: f(x) = x^2 + 2 sin^2(x) nao convexa, L=6, mu=0.5."""
    def f(x: float) -> float:
        return x ** 2 + 2.0 * math.sin(x) ** 2

    def fp(x: float) -> float:
        return 2.0 * x + 2.0 * math.sin(2.0 * x)

    def fpp(x: float) -> float:
        return 2.0 + 4.0 * math.cos(2.0 * x)

    x0 = math.pi / 2.0
    assert math.isclose(fpp(x0), -2.0, rel_tol=1e-12)
    assert math.isclose(fpp(0.0), 6.0, rel_tol=1e-12)

    # Verifica PL em malha fina
    xs = np.linspace(1e-4, 20.0, 200000)
    ratios = ((2.0 * xs + 2.0 * np.sin(2.0 * xs)) ** 2) / (2.0 * (xs ** 2 + 2.0 * np.sin(xs) ** 2))
    idx_min = int(np.argmin(ratios))
    mu_min = float(ratios[idx_min])
    x_min = float(xs[idx_min])
    assert mu_min > 0.505
    assert math.isclose(mu_min, 0.5052, abs_tol=2e-4)
    assert math.isclose(x_min, 2.1647, abs_tol=2e-3)

    L = 6.0
    mu = 0.5
    eta = 1.0 / L
    f0 = f(x0)
    fp0 = fp(x0)
    x1 = x0 - eta * fp0
    f1 = f(x1)
    bound_descent = f0 - (fp0 ** 2) / (2.0 * L)
    bound_pl = (1.0 - mu / L) * f0

    assert math.isclose(f0, math.pi ** 2 / 4.0 + 2.0, rel_tol=1e-12)
    assert math.isclose(fp0, math.pi, rel_tol=1e-12)
    assert math.isclose(x1, math.pi / 3.0, rel_tol=1e-12)
    assert math.isclose(f1, math.pi ** 2 / 9.0 + 1.5, rel_tol=1e-12)
    assert math.isclose(f0, 4.4674011002723395, rel_tol=1e-12)
    assert math.isclose(f1, 2.596622711232151, rel_tol=1e-12)
    assert math.isclose(bound_descent, 3.6449340668482264, rel_tol=1e-12)
    assert math.isclose(bound_pl, 4.095117675249645, rel_tol=1e-12)
    assert f1 <= bound_descent <= bound_pl
    print(
        f"[OK] Exemplo 6.2: mu_star={mu_min:.4f} em x={x_min:.4f}, "
        f"f0={f0:.4f}, f1={f1:.4f}, desc={bound_descent:.4f}, pl={bound_pl:.4f}"
    )


def verify_codewalk_cap06() -> None:
    """Valida a logica do codewalk cap06-code-taylor-pl."""
    def f_2d(p: np.ndarray) -> float:
        x, y = float(p[0]), float(p[1])
        return 0.35 * (x ** 2 + y ** 2) + 0.6 * math.cos(1.5 * x) * math.cos(1.5 * y)

    def grad_2d(p: np.ndarray) -> np.ndarray:
        x, y = float(p[0]), float(p[1])
        return np.array([
            0.7 * x - 0.9 * math.sin(1.5 * x) * math.cos(1.5 * y),
            0.7 * y - 0.9 * math.cos(1.5 * x) * math.sin(1.5 * y),
        ])

    def hess_2d(p: np.ndarray) -> np.ndarray:
        x, y = float(p[0]), float(p[1])
        hxx = 0.7 - 1.35 * math.cos(1.5 * x) * math.cos(1.5 * y)
        hxy = 1.35 * math.sin(1.5 * x) * math.sin(1.5 * y)
        return np.array([[hxx, hxy], [hxy, hxx]])

    p0 = np.array([0.8, 0.6])
    d = np.array([0.6, -0.8])
    f0 = f_2d(p0)
    g0 = grad_2d(p0)
    H0 = hess_2d(p0)

    e1_big = abs(f_2d(p0 + 0.1 * d) - (f0 + 0.1 * float(g0 @ d)))
    e1_sml = abs(f_2d(p0 + 0.01 * d) - (f0 + 0.01 * float(g0 @ d)))
    e2_big = abs(f_2d(p0 + 0.1 * d) - (f0 + 0.1 * float(g0 @ d) + 0.5 * (0.1 ** 2) * float(d @ H0 @ d)))
    e2_sml = abs(f_2d(p0 + 0.01 * d) - (f0 + 0.01 * float(g0 @ d) + 0.5 * (0.01 ** 2) * float(d @ H0 @ d)))

    assert 80.0 < e1_big / e1_sml < 120.0   # ~ 10^2
    assert 800.0 < e2_big / e2_sml < 1200.0 # ~ 10^3
    print(f"[OK] Codewalk cap06: ratio1={e1_big/e1_sml:.1f}, ratio2={e2_big/e2_sml:.1f}")


def verify_ex_01() -> None:
    """Exercicio 1 (warmup): f(x) = 0.5 x^T A x - b^T x + 3."""
    A = np.array([[4.0, 1.0], [1.0, 2.0]])
    b = np.array([5.0, 3.0])
    x_star = np.linalg.solve(A, b)
    f_star = 0.5 * float(x_star @ A @ x_star) - float(b @ x_star) + 3.0
    eigvals = np.linalg.eigvalsh(A)
    assert np.allclose(x_star, [1.0, 1.0], atol=1e-12)
    assert math.isclose(f_star, -1.0, rel_tol=1e-12)
    assert np.allclose(eigvals, [3.0 - math.sqrt(2.0), 3.0 + math.sqrt(2.0)], atol=1e-12)
    print(f"[OK] Exercicio 1: x*={x_star}, f*={f_star}, eigvals={eigvals}")


def verify_ex_02() -> None:
    """Exercicio 2 (fading): f(w) = ln(1 + e^{-2w}) + 0.5 w^2."""
    def f(w: float) -> float:
        return math.log1p(math.exp(-2.0 * w)) + 0.5 * w ** 2

    def sig(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-z))

    def fp(w: float) -> float:
        return -2.0 * sig(-2.0 * w) + w

    def fpp(w: float) -> float:
        s = sig(2.0 * w)
        return 4.0 * s * (1.0 - s) + 1.0

    # Maximo de f''(w) em w = 0: 4*(1/4) + 1 = 2 => L = 2
    assert math.isclose(fpp(0.0), 2.0, rel_tol=1e-12)
    L = 2.0
    eta = 1.0 / L  # 0.5
    w0 = 0.0
    f0 = f(w0)  # ln(2)
    fp0 = fp(w0)  # -1.0
    w1 = w0 - eta * fp0  # 0.5
    f1 = f(w1)  # ln(1 + e^{-1}) + 0.125
    bound = f0 - (fp0 ** 2) / (2.0 * L)  # ln(2) - 0.25

    assert math.isclose(f0, math.log(2.0), rel_tol=1e-12)
    assert math.isclose(fp0, -1.0, rel_tol=1e-12)
    assert math.isclose(w1, 0.5, rel_tol=1e-12)
    assert math.isclose(f1, 0.43826168751822286, rel_tol=1e-12)
    assert math.isclose(bound, 0.4431471805599453, rel_tol=1e-12)
    assert f1 <= bound
    print(f"[OK] Exercicio 2: f0={f0:.4f}, w1={w1}, f1={f1:.4f}, bound={bound:.4f}")


def verify_ex_03() -> None:
    """Exercicio 3 (application): perda logistica regularizada multivariada e passos GD."""
    a = np.array([2.0, -1.0])
    y = 1.0
    lam = 0.75

    def sig(s: float) -> float:
        return 1.0 / (1.0 + math.exp(-s))

    def f(w: np.ndarray) -> float:
        s = y * float(a @ w)
        return math.log1p(math.exp(-s)) + 0.5 * lam * float(w @ w)

    def grad(w: np.ndarray) -> np.ndarray:
        s = y * float(a @ w)
        return -y * sig(-s) * a + lam * w

    def hess(w: np.ndarray) -> np.ndarray:
        s = y * float(a @ w)
        p = sig(s)
        return p * (1.0 - p) * np.outer(a, a) + lam * np.eye(2)

    L = 0.25 * float(a @ a) + lam  # 5/4 + 3/4 = 2.0
    assert math.isclose(L, 2.0, rel_tol=1e-12)
    ev0 = np.linalg.eigvalsh(hess(np.zeros(2)))
    assert np.allclose(ev0, [0.75, 2.0], atol=1e-12)

    results = {}
    for label, eta in [("1/L", 1.0 / L), ("1.9/L", 1.9 / L), ("3/L", 3.0 / L)]:
        w = np.zeros(2)
        vals = [f(w)]
        for _ in range(15):
            w = w - eta * grad(w)
            vals.append(f(w))
        results[label] = vals

    assert math.isclose(results["1/L"][1], 0.3691165813453729, rel_tol=1e-10)
    assert math.isclose(results["1/L"][15], 0.3671779336146285, rel_tol=1e-10)
    assert math.isclose(results["1.9/L"][1], 0.5119863404749387, rel_tol=1e-10)
    assert math.isclose(results["1.9/L"][15], 0.3671779337012142, rel_tol=1e-10)
    assert math.isclose(results["3/L"][1], 1.077932964372425, rel_tol=1e-10)
    assert math.isclose(results["3/L"][15], 1.7396871545052524, rel_tol=1e-10)
    print(
        f"[OK] Exercicio 3: 1/L->({results['1/L'][1]:.4f}, {results['1/L'][15]:.4f}), "
        f"1.9/L->({results['1.9/L'][1]:.4f}, {results['1.9/L'][15]:.4f}), "
        f"3/L->({results['3/L'][1]:.4f}, {results['3/L'][15]:.4f})"
    )


def verify_ex_04() -> None:
    """Exercicio 4 (proof): g(x1, x2) = 0.5 * (x1 + sin(x2))^2 satisfaz PL(1) e nao e convexa."""
    def g(x1: float, x2: float) -> float:
        return 0.5 * (x1 + math.sin(x2)) ** 2

    rng = np.random.default_rng(99)
    for _ in range(1000):
        x1, x2 = rng.uniform(-5.0, 5.0, size=2)
        r = x1 + math.sin(x2)
        grad = np.array([r, r * math.cos(x2)])
        lhs = 0.5 * float(grad @ grad)
        rhs = 1.0 * g(x1, x2)
        assert lhs >= rhs - 1e-12

    # Nao convexidade em (0, 0), (0, pi) e ponto medio (0, pi/2)
    assert math.isclose(g(0.0, 0.0), 0.0, abs_tol=1e-12)
    assert math.isclose(g(0.0, math.pi), 0.0, abs_tol=1e-12)
    assert math.isclose(g(0.0, math.pi / 2.0), 0.5, rel_tol=1e-12)
    # Hessiana em (0, pi/2) = diag(1, -1)
    H_mid = np.array([[1.0, 0.0], [0.0, -1.0]])
    assert np.allclose(np.linalg.eigvalsh(H_mid), [-1.0, 1.0], atol=1e-12)
    print("[OK] Exercicio 4: PL(mu=1) e nao convexidade de g(x1, x2) verificadas")


def verify_ex_05() -> None:
    """Exercicio 5 (interleaved com cap03): quadratica com H = Q diag(10, 1) Q^T."""
    theta = math.pi / 6.0
    Q = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    H = Q @ np.diag([10.0, 1.0]) @ Q.T
    q1, q2 = Q[:, 0], Q[:, 1]

    x = q1 + q2
    f0 = 0.5 * float(x @ H @ x)  # 0.5 * (10 + 1) = 5.5
    assert math.isclose(f0, 5.5, rel_tol=1e-12)

    eta = 0.1  # 1/L
    # Passo 1: c1 zera, c2 vira 0.9
    x1 = x - eta * (H @ x)
    assert math.isclose(float(q1 @ x1), 0.0, abs_tol=1e-12)
    assert math.isclose(float(q2 @ x1), 0.9, rel_tol=1e-12)
    f1 = 0.5 * float(x1 @ H @ x1)  # 0.5 * 0.81 = 0.405
    assert math.isclose(f1, 0.405, rel_tol=1e-12)

    # Quantos passos t >= 1 para f(x_t) <= 1e-3 * f0?
    # Para t >= 1, f(x_t) = 0.5 * 0.81^t <= 0.0055 => 0.81^t <= 0.011
    t_exact = math.ceil(math.log(0.011) / math.log(0.81))  # ceil(21.39...) = 22
    assert t_exact == 22
    # Cota teorica PL: 0.9^t <= 1e-3 => t >= ceil(ln(1e-3)/ln(0.9)) = 66
    t_pl = math.ceil(math.log(1e-3) / math.log(0.9))
    assert t_pl == 66

    # Simula diretamente
    xt = x.copy()
    for t in range(1, t_exact + 1):
        xt = xt - eta * (H @ xt)
        ft = 0.5 * float(xt @ H @ xt)
        assert math.isclose(ft, 0.5 * (0.81 ** t), rel_tol=1e-12)
    assert ft <= 1e-3 * f0
    assert 0.5 * (0.81 ** (t_exact - 1)) > 1e-3 * f0
    print(f"[OK] Exercicio 5: f0={f0}, f1={f1:.3f}, t_exato={t_exact}, t_pl={t_pl}")


if __name__ == "__main__":
    verify_lab_taylor_hessian()
    verify_worked_example_6_1()
    verify_checkpoint_passo_2_sobre_l()
    verify_worked_example_6_2()
    verify_codewalk_cap06()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("\nTodas as verificacoes do Capitulo 06 passaram com sucesso!")
