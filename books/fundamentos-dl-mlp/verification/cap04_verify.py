"""Verificacao computacional completa do Capitulo 04
(Derivadas, derivadas parciais, gradiente e regra da cadeia).

Executa assercoes sobre:
- Tabela de derivadas elementares e funcoes canonicas de IA (sigmoide, softplus, tanh)
- Exemplo 4.1 (regra da cadeia na perda logistica univariada)
- Animacao Manim cap04-anim-gradiente-curvas (curvas de nivel, gradiente, D_u f e 4 passos de GD)
- Checkpoint cap04-chk-norma-descida (norma l2 vs. l_infinito)
- Exemplo 4.2 (regra da cadeia multivariada com multiplos caminhos)
- Checkpoint cap04-chk-ramificacao (derivada parcial vs. derivada total)
- Codewalk cap04-code-gradiente-direcional
- Exercicios 1 a 5
"""

import math
import numpy as np


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def verify_derivatives_table() -> None:
    """Verifica numericamente as derivadas de sigmoid, softplus e tanh."""
    eps = 1e-6
    for z in (-2.0, -0.5, 0.0, 0.7, 2.5):
        # sigmoid'(z) = sigmoid(z)*(1 - sigmoid(z))
        sig_num = (sigmoid(z + eps) - sigmoid(z - eps)) / (2.0 * eps)
        sig_ana = sigmoid(z) * (1.0 - sigmoid(z))
        assert math.isclose(sig_num, sig_ana, rel_tol=1e-8, abs_tol=1e-9)

        # softplus'(z) = d/dz ln(1 + e^z) = sigmoid(z)
        sp_num = (math.log1p(math.exp(z + eps)) - math.log1p(math.exp(z - eps))) / (2.0 * eps)
        sp_ana = sigmoid(z)
        assert math.isclose(sp_num, sp_ana, rel_tol=1e-8, abs_tol=1e-9)

        # tanh'(z) = 1 - tanh(z)^2
        th_num = (math.tanh(z + eps) - math.tanh(z - eps)) / (2.0 * eps)
        th_ana = 1.0 - math.tanh(z) ** 2
        assert math.isclose(th_num, th_ana, rel_tol=1e-8, abs_tol=1e-9)
    print("[OK] Tabela de derivadas (sigmoide, softplus, tanh)")


def verify_worked_example_4_1() -> None:
    """Exemplo 4.1: f(w) = ln(1 + exp(-2w + 1)) em w0 = 0.5 e passo h = 0.05."""
    def f(w: float) -> float:
        return math.log1p(math.exp(-2.0 * w + 1.0))

    def f_prime(w: float) -> float:
        return -2.0 * sigmoid(-2.0 * w + 1.0)

    w0 = 0.5
    h = 0.05
    f0 = f(w0)
    fp0 = f_prime(w0)
    assert math.isclose(f0, math.log(2.0), rel_tol=1e-12)
    assert math.isclose(fp0, -1.0, rel_tol=1e-12)

    f_lin = f0 + fp0 * h
    f_exact = f(w0 + h)
    err = abs(f_exact - f_lin)
    assert math.isclose(f0, 0.6931471805599453, rel_tol=1e-12)
    assert math.isclose(f_lin, 0.6431471805599453, rel_tol=1e-12)
    assert math.isclose(f_exact, 0.6443966600735709, rel_tol=1e-12)
    assert math.isclose(err, 0.0012494795136256, rel_tol=1e-9)
    print(f"[OK] Exemplo 4.1: f0={f0:.6f}, f_lin={f_lin:.6f}, f_exact={f_exact:.6f}, err={err:.6f}")


def verify_manim_animation_numbers() -> None:
    """Verifica todos os numeros dos 3 marcos da animacao cap04-anim-gradiente-curvas."""
    def f(p: np.ndarray) -> float:
        return float(0.5 * p[0] ** 2 + 1.5 * p[1] ** 2)

    def grad_f(p: np.ndarray) -> np.ndarray:
        return np.array([p[0], 3.0 * p[1]], dtype=float)

    x0 = np.array([1.6, 0.8])
    f0 = f(x0)
    g0 = grad_f(x0)
    g0_norm = float(np.linalg.norm(g0))
    assert math.isclose(f0, 2.24, rel_tol=1e-12)
    assert np.allclose(g0, np.array([1.6, 2.4]), atol=1e-12)
    assert math.isclose(g0_norm, math.sqrt(8.32), rel_tol=1e-12)
    assert round(g0_norm, 2) == 2.88

    # Direcao tangente ortogonal ao gradiente
    t_vec = np.array([-2.4, 1.6])
    t_unit = t_vec / np.linalg.norm(t_vec)
    assert math.isclose(float(g0 @ t_unit), 0.0, abs_tol=1e-12)

    # 4 passos de GD com eta = 0.25
    eta = 0.25
    x = x0.copy()
    for _ in range(4):
        x = x - eta * grad_f(x)
    f4 = f(x)
    assert np.allclose(x, np.array([1.6 * (0.75 ** 4), 0.8 * (0.25 ** 4)]), atol=1e-12)
    assert math.isclose(f4, 0.1281591796875, rel_tol=1e-12)
    assert round(f4, 2) == 0.13
    print(f"[OK] Animacao cap04: f(x0)={f0:.2f}, ||grad||={g0_norm:.4f}, x4={x}, f(x4)={f4:.5f}")


def verify_checkpoint_norma_descida() -> None:
    """Checkpoint 1: direcao de descida para grad = [3, -4] em l2 vs. l_infinito."""
    g = np.array([3.0, -4.0])
    # l2
    u_l2 = -g / np.linalg.norm(g)
    rate_l2 = float(g @ u_l2)
    assert np.allclose(u_l2, np.array([-0.6, 0.8]), atol=1e-12)
    assert math.isclose(rate_l2, -5.0, rel_tol=1e-12)
    # l_infinito
    u_linf = -np.sign(g)
    rate_linf = float(g @ u_linf)
    assert np.allclose(u_linf, np.array([-1.0, 1.0]), atol=1e-12)
    assert math.isclose(rate_linf, -7.0, rel_tol=1e-12)
    print(f"[OK] Checkpoint norma: l2 rate={rate_l2}, l_inf rate={rate_linf}")


def verify_worked_example_4_2() -> None:
    """Exemplo 4.2: z(u, v) = u^2 * v + ln(v), u(t) = 2t + 1, v(t) = e^t em t = 0."""
    def z_of_t(t: float) -> float:
        u = 2.0 * t + 1.0
        v = math.exp(t)
        return u ** 2 * v + math.log(v)

    t0 = 0.0
    u0 = 1.0
    v0 = 1.0
    dz_du = 2.0 * u0 * v0  # 2
    dz_dv = u0 ** 2 + 1.0 / v0  # 2
    du_dt = 2.0
    dv_dt = math.exp(t0)  # 1
    dz_dt_chain = dz_du * du_dt + dz_dv * dv_dt  # 4 + 2 = 6

    # Conferencia por substituicao direta: z(t) = (2t + 1)^2 * e^t + t
    # z'(t) = 4(2t+1)e^t + (2t+1)^2 e^t + 1 => z'(0) = 4 + 1 + 1 = 6
    eps = 1e-6
    dz_dt_num = (z_of_t(t0 + eps) - z_of_t(t0 - eps)) / (2.0 * eps)
    assert math.isclose(dz_dt_chain, 6.0, rel_tol=1e-12)
    assert math.isclose(dz_dt_num, 6.0, rel_tol=1e-8)
    print(f"[OK] Exemplo 4.2: dz/dt(0) = {dz_dt_chain}")


def verify_checkpoint_ramificacao() -> None:
    """Checkpoint 2: f(x, y) = x^2*y + 3y, h(t) = f(t, t^2) em t = 2."""
    x, y = 2.0, 4.0
    df_dx = 2.0 * x * y  # 16
    df_dy = x ** 2 + 3.0  # 7
    dx_dt = 1.0
    dy_dt = 2.0 * x  # 4
    dh_dt = df_dx * dx_dt + df_dy * dy_dt  # 16 + 28 = 44
    # Direto: h(t) = t^4 + 3t^2 => h'(t) = 4t^3 + 6t => h'(2) = 32 + 12 = 44
    assert math.isclose(df_dx, 16.0, rel_tol=1e-12)
    assert math.isclose(dh_dt, 44.0, rel_tol=1e-12)
    print(f"[OK] Checkpoint ramificacao: df/dx={df_dx}, dh/dt={dh_dt}")


def verify_codewalk_cap04() -> None:
    """Valida a logica do codewalk cap04-code-gradiente-direcional."""
    def f(x: np.ndarray) -> float:
        return float(0.5 * x[0] ** 2 + 1.5 * x[1] ** 2)

    def grad_f(x: np.ndarray) -> np.ndarray:
        return np.array([x[0], 3.0 * x[1]], dtype=float)

    x0 = np.array([1.6, 0.8])
    g0 = grad_f(x0)
    angles = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    eps = 1e-6
    rates_ana = []
    rates_num = []
    for theta in angles:
        u = np.array([np.cos(theta), np.sin(theta)])
        rates_ana.append(float(g0 @ u))
        rates_num.append((f(x0 + eps * u) - f(x0 - eps * u)) / (2.0 * eps))
    assert np.max(np.abs(np.array(rates_ana) - np.array(rates_num))) < 1e-8
    assert math.isclose(max(rates_ana), float(np.linalg.norm(g0)), rel_tol=1e-3)
    print("[OK] Codewalk cap04 verificado")


def verify_ex_01() -> None:
    """Exercicio 1 (warmup): derivada da sigmoide, softplus e aprox linear de sigma(0.2)."""
    z0 = 0.0
    h = 0.2
    sig0 = sigmoid(z0)
    sig_p0 = sig0 * (1.0 - sig0)
    assert math.isclose(sig0, 0.5, rel_tol=1e-12)
    assert math.isclose(sig_p0, 0.25, rel_tol=1e-12)
    lin = sig0 + sig_p0 * h
    exact = sigmoid(h)
    err = abs(exact - lin)
    assert math.isclose(lin, 0.55, rel_tol=1e-12)
    assert math.isclose(exact, 0.549833997312478, rel_tol=1e-12)
    assert math.isclose(err, 0.000166002687522, rel_tol=1e-8)
    print(f"[OK] Exercicio 1: sigma_lin(0.2)={lin:.6f}, sigma(0.2)={exact:.6f}, err={err:.6f}")


def verify_ex_02() -> None:
    """Exercicio 2 (fading): f(x, y) = x^2*y - y^3 em (2, 1)."""
    x, y = 2.0, 1.0
    g = np.array([2.0 * x * y, x ** 2 - 3.0 * y ** 2])  # [4, 1]
    u = np.array([0.6, 0.8])
    du = float(g @ u)  # 2.4 + 0.8 = 3.2
    u_desc = -g / np.linalg.norm(g)
    g_norm = float(np.linalg.norm(g))  # sqrt(17)
    t = np.array([-1.0, 4.0])
    assert np.allclose(g, np.array([4.0, 1.0]), atol=1e-12)
    assert math.isclose(du, 3.2, rel_tol=1e-12)
    assert math.isclose(g_norm, math.sqrt(17.0), rel_tol=1e-12)
    assert math.isclose(float(g @ t), 0.0, abs_tol=1e-12)
    assert math.isclose(float(g @ u_desc), -math.sqrt(17.0), rel_tol=1e-12)
    print(f"[OK] Exercicio 2: grad={g}, D_u={du:.2f}, ||grad||={g_norm:.4f}")


def verify_ex_03() -> None:
    """Exercicio 3 (application): h(x) = x + tanh(w*x), ell = 0.5*(h(x) - y)^2 em x=1, w=0, y=2."""
    def ell(w: float, x: float, y: float) -> float:
        h = x + math.tanh(w * x)
        return 0.5 * (h - y) ** 2

    x, w, y = 1.0, 0.0, 2.0
    h = x + math.tanh(w * x)  # 1
    r = h - y  # -1
    sech2 = 1.0 - math.tanh(w * x) ** 2  # 1
    dell_dw = r * sech2 * x  # -1
    dell_dx = r * (1.0 + sech2 * w)  # -1 * (1 + 0) = -1

    eps = 1e-6
    dell_dw_num = (ell(w + eps, x, y) - ell(w - eps, x, y)) / (2.0 * eps)
    dell_dx_num = (ell(w, x + eps, y) - ell(w, x - eps, y)) / (2.0 * eps)
    assert math.isclose(dell_dw, -1.0, rel_tol=1e-12)
    assert math.isclose(dell_dx, -1.0, rel_tol=1e-12)
    assert math.isclose(dell_dw, dell_dw_num, abs_tol=1e-9)
    assert math.isclose(dell_dx, dell_dx_num, abs_tol=1e-9)

    # Ponto adicional com w = 1 para confirmar o termo 1 + w*sech^2(w*x)
    w2 = 1.0
    h2 = x + math.tanh(w2 * x)
    r2 = h2 - y
    sech2_2 = 1.0 - math.tanh(w2 * x) ** 2
    dell_dx_2 = r2 * (1.0 + sech2_2 * w2)
    dell_dx_2_num = (ell(w2, x + eps, y) - ell(w2, x - eps, y)) / (2.0 * eps)
    assert math.isclose(dell_dx_2, dell_dx_2_num, abs_tol=1e-8)
    print(f"[OK] Exercicio 3: d_ell/dw={dell_dw}, d_ell/dx={dell_dx}, w=1 d_ell/dx={dell_dx_2:.6f}")


def verify_ex_04() -> None:
    """Exercicio 4 (proof): descida mais ingreme em norma l_inf e norma l_1."""
    rng = np.random.default_rng(42)
    g = np.array([2.5, -4.0, 1.5, -0.5])

    # l_infinito: min_{||u||_inf <= 1} g^T u = -||g||_1
    u_inf_opt = -np.sign(g)
    val_inf = float(g @ u_inf_opt)
    assert math.isclose(val_inf, -float(np.linalg.norm(g, ord=1)), rel_tol=1e-12)
    for _ in range(1000):
        u_rand = rng.uniform(-1.0, 1.0, size=g.shape)
        assert float(g @ u_rand) >= val_inf - 1e-12

    # l_1: min_{||u||_1 <= 1} g^T u = -||g||_inf
    k = int(np.argmax(np.abs(g)))
    u_l1_opt = np.zeros_like(g)
    u_l1_opt[k] = -np.sign(g[k])
    val_l1 = float(g @ u_l1_opt)
    assert math.isclose(val_l1, -float(np.linalg.norm(g, ord=np.inf)), rel_tol=1e-12)
    for _ in range(1000):
        u_rand = rng.normal(size=g.shape)
        u_rand = u_rand / np.linalg.norm(u_rand, ord=1)
        assert float(g @ u_rand) >= val_l1 - 1e-12
    print(f"[OK] Exercicio 4: min l_inf={val_inf}, min l_1={val_l1}")


def verify_ex_05() -> None:
    """Exercicio 5 (interleaved com cap01): gradiente projetado sobre subespaco a^T u = 0."""
    g = np.array([3.0, 4.0, 0.0])
    a = np.array([1.0, 1.0, 0.0])
    # Projecao ortogonal de g sobre a^perp: g_perp = g - ((a^T g)/(a^T a)) * a
    g_perp = g - (float(a @ g) / float(a @ a)) * a  # [-0.5, 0.5, 0]
    assert np.allclose(g_perp, np.array([-0.5, 0.5, 0.0]), atol=1e-12)
    assert math.isclose(float(a @ g_perp), 0.0, abs_tol=1e-12)

    norm_gp = float(np.linalg.norm(g_perp))  # sqrt(0.5) = 1/sqrt(2)
    u_star = g_perp / norm_gp  # [-1/sqrt(2), 1/sqrt(2), 0]
    rate_star = float(g @ u_star)
    assert math.isclose(norm_gp, 1.0 / math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(rate_star, 1.0 / math.sqrt(2.0), rel_tol=1e-12)

    # Verifica otimalidade sobre 1000 direcoes unitarias factiveis
    rng = np.random.default_rng(7)
    for _ in range(1000):
        v = rng.normal(size=3)
        v = v - (float(a @ v) / float(a @ a)) * a
        v = v / np.linalg.norm(v)
        assert float(g @ v) <= rate_star + 1e-12
    print(f"[OK] Exercicio 5: g_perp={g_perp}, rate_star={rate_star:.6f}")


if __name__ == "__main__":
    verify_derivatives_table()
    verify_worked_example_4_1()
    verify_manim_animation_numbers()
    verify_checkpoint_norma_descida()
    verify_worked_example_4_2()
    verify_checkpoint_ramificacao()
    verify_codewalk_cap04()
    verify_ex_01()
    verify_ex_02()
    verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    print("\nTodas as verificacoes do Capitulo 04 passaram com sucesso!")
