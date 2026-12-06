"""Verificação computacional do Capítulo 03 (cap03).

Valida todos os cálculos numéricos de:
- Animação solow-convergencia (parâmetros de referência);
- Exemplo trabalhado 3.1 (estado estacionário, efeito de nível e velocidade de convergência);
- Checkpoint 3.1 (dinâmica da taxa de crescimento na transição);
- Exemplo trabalhado 3.2 (contabilidade do crescimento e resíduo de Solow);
- Exercícios 3.1 a 3.5 (soluções completas, incluindo prova numérica da Regra de Ouro).

Compatível com Python 3.9.6 e NumPy 2.0.2 (sem pytest e sem sintaxe 3.10+).
"""

import math
import numpy as np


def anim_solow_reference():
    """Confere os pontos-chave exibidos na animação solow-convergencia."""
    alpha = 0.5
    A = 2.0
    delta_plus_n = 0.30

    # Regime inicial: s = 0.30 -> k* = 4.0, y* = 4.0
    s1 = 0.30
    k_star_1 = (s1 * A / delta_plus_n) ** (1.0 / (1.0 - alpha))
    y_star_1 = A * (k_star_1 ** alpha)
    assert math.isclose(k_star_1, 4.0, rel_tol=1e-12)
    assert math.isclose(y_star_1, 4.0, rel_tol=1e-12)

    # Salto de poupança: s = 0.45 -> k* = 9.0, y* = 6.0
    s2 = 0.45
    k_star_2 = (s2 * A / delta_plus_n) ** (1.0 / (1.0 - alpha))
    y_star_2 = A * (k_star_2 ** alpha)
    assert math.isclose(k_star_2, 9.0, rel_tol=1e-12)
    assert math.isclose(y_star_2, 6.0, rel_tol=1e-12)


def ex_3_1():
    """Exemplo 3.1: Estado estacionário, efeito de nível e velocidade de convergência."""
    alpha = 1.0 / 3.0
    A = 1.0
    s = 0.24
    delta = 0.05
    n = 0.01
    eff_dep = delta + n  # 0.06

    # (a) Estado estacionário inicial
    ratio = (s * A) / eff_dep  # 0.24 / 0.06 = 4.0
    k_star = ratio ** (1.0 / (1.0 - alpha))  # 4^(3/2) = 8.0
    y_star = A * (k_star ** alpha)           # 8^(1/3) = 2.0
    c_star = (1.0 - s) * y_star              # 0.76 * 2.0 = 1.52
    assert math.isclose(ratio, 4.0, rel_tol=1e-12)
    assert math.isclose(k_star, 8.0, rel_tol=1e-12)
    assert math.isclose(y_star, 2.0, rel_tol=1e-12)
    assert math.isclose(c_star, 1.52, rel_tol=1e-12)

    # (b) Salto permanente da taxa de poupança para s' = 0.36 (+50% relativo)
    s_new = 0.36
    ratio_new = (s_new * A) / eff_dep  # 6.0
    k_star_new = ratio_new ** 1.5      # 6^(3/2) = 6 * sqrt(6) ≈ 14.696938
    y_star_new = A * (k_star_new ** alpha)  # sqrt(6) ≈ 2.449490
    c_star_new = (1.0 - s_new) * y_star_new  # 0.64 * sqrt(6) ≈ 1.567673
    pct_y_gain = (y_star_new / y_star - 1.0) * 100.0  # +22.47%
    assert math.isclose(k_star_new, 6.0 * math.sqrt(6.0), rel_tol=1e-12)
    assert math.isclose(y_star_new, math.sqrt(6.0), rel_tol=1e-12)
    assert math.isclose(round(k_star_new, 2), 14.70, abs_tol=1e-9)
    assert math.isclose(round(y_star_new, 2), 2.45, abs_tol=1e-9)
    assert math.isclose(round(c_star_new, 2), 1.57, abs_tol=1e-9)
    assert math.isclose(round(pct_y_gain, 2), 22.47, abs_tol=1e-9)

    # (c) Velocidade de convergência local (com g_A = 0.02 em seguida, e g_A = 0)
    lam_no_tech = (1.0 - alpha) * eff_dep  # (2/3) * 0.06 = 0.04 (4.0% a.a.)
    half_life_no_tech = math.log(2.0) / lam_no_tech  # ≈ 17.33 anos
    assert math.isclose(lam_no_tech, 0.04, rel_tol=1e-12)
    assert math.isclose(round(half_life_no_tech, 2), 17.33, abs_tol=1e-9)

    # Taxa instantânea de crescimento do produto per capita logo após o salto s -> s'
    # Em t=0+, k = k_star = 8.0, logo k_dot / k = s' A k^(alpha-1) - (delta + n)
    # Como A k_star^(alpha-1) = (delta + n)/s, temos g_k(0+) = (s'/s - 1)*(delta+n)
    g_k_impact = (s_new / s - 1.0) * eff_dep  # 0.5 * 0.06 = 0.03 (3.0% a.a.)
    g_y_impact = alpha * g_k_impact           # 0.01 (1.0% a.a.)
    assert math.isclose(g_k_impact, 0.03, rel_tol=1e-12)
    assert math.isclose(g_y_impact, 0.01, rel_tol=1e-12)


def chk_3_1():
    """Checkpoint 3.1: Efeito de nível vs. taxa de crescimento permanente (queda de s de 25% para 16%)."""
    alpha = 1.0 / 3.0
    s_old, s_new = 0.25, 0.16
    eff_dep = 0.06
    k_old = (s_old / eff_dep) ** (1.0 / (1.0 - alpha))
    y_old = k_old ** alpha
    k_new = (s_new / eff_dep) ** (1.0 / (1.0 - alpha))
    y_new = k_new ** alpha

    # Queda de nível exatamente -20% (y_new / y_old = sqrt(16/25) = 0.80)
    assert math.isclose(y_new / y_old, 0.80, rel_tol=1e-12)
    # Impacto instantâneo em t = 0+
    g_k_0 = (s_new / s_old - 1.0) * eff_dep  # -0.36 * 0.06 = -0.0216 (-2.16% a.a.)
    g_y_0 = alpha * g_k_0                     # -0.0072 (-0.72% a.a.)
    assert math.isclose(g_k_0, -0.0216, rel_tol=1e-12)
    assert math.isclose(g_y_0, -0.0072, rel_tol=1e-12)

    # Simulação numérica confirma g_y(0+) = -0.72% e g_y(t -> inf) -> 0
    k = k_old
    dt = 0.05
    g_y_series = []
    for _ in range(2500):  # 125 anos
        g_k = s_new * (k ** (alpha - 1.0)) - eff_dep
        g_y_series.append(alpha * g_k)
        k = k + dt * (s_new * (k ** alpha) - eff_dep * k)
    assert math.isclose(g_y_series[0], -0.0072, rel_tol=1e-12)
    assert abs(g_y_series[-1]) < 0.0001
    assert math.isclose(k, k_new, rel_tol=1e-2)


def ex_3_2():
    """Exemplo 3.2: Contabilidade do crescimento e resíduo de Solow (PTF)."""
    alpha = 0.35
    one_minus_alpha = 1.0 - alpha  # 0.65

    # Economia Alfa (crescimento extensivo via capital): g_Y = 6.0%, g_K = 10.0%, g_L = 2.0%
    g_Y_a, g_K_a, g_L_a = 6.0, 10.0, 2.0
    contrib_K_a = alpha * g_K_a              # 3.50 p.p.
    contrib_L_a = one_minus_alpha * g_L_a    # 1.30 p.p.
    g_A_a = g_Y_a - contrib_K_a - contrib_L_a  # 1.20 p.p.
    share_A_a = (g_A_a / g_Y_a) * 100.0      # 20.0%
    assert math.isclose(contrib_K_a, 3.50, rel_tol=1e-12)
    assert math.isclose(contrib_L_a, 1.30, rel_tol=1e-12)
    assert math.isclose(g_A_a, 1.20, rel_tol=1e-12)
    assert math.isclose(share_A_a, 20.0, rel_tol=1e-12)

    # Economia Beta (crescimento intensivo via PTF — passo faded):
    # g_Y = 5.0%, g_K = 4.0%, g_L = 1.0%
    g_Y_b, g_K_b, g_L_b = 5.0, 4.0, 1.0
    contrib_K_b = alpha * g_K_b              # 1.40 p.p.
    contrib_L_b = one_minus_alpha * g_L_b    # 0.65 p.p.
    g_A_b = g_Y_b - contrib_K_b - contrib_L_b  # 2.95 p.p.
    share_A_b = (g_A_b / g_Y_b) * 100.0      # 59.0%
    assert math.isclose(contrib_K_b, 1.40, rel_tol=1e-12)
    assert math.isclose(contrib_L_b, 0.65, rel_tol=1e-12)
    assert math.isclose(g_A_b, 2.95, rel_tol=1e-12)
    assert math.isclose(share_A_b, 59.0, rel_tol=1e-12)


def ex_3_exercise_1():
    """Exercício 3.1 (warmup): Estado estacionário e efeito de dobrar a poupança."""
    alpha = 0.5
    A = 1.5
    delta = 0.08
    n = 0.02
    eff_dep = delta + n  # 0.10

    s1 = 0.20
    k1 = (s1 * A / eff_dep) ** (1.0 / (1.0 - alpha))  # (0.30/0.10)^2 = 9.0
    y1 = A * math.sqrt(k1)                            # 1.5 * 3 = 4.5
    c1 = (1.0 - s1) * y1                              # 0.80 * 4.5 = 3.60
    assert math.isclose(k1, 9.0, rel_tol=1e-12)
    assert math.isclose(y1, 4.5, rel_tol=1e-12)
    assert math.isclose(c1, 3.60, rel_tol=1e-12)

    s2 = 0.40
    k2 = (s2 * A / eff_dep) ** 2.0                    # (0.60/0.10)^2 = 36.0
    y2 = A * math.sqrt(k2)                            # 1.5 * 6 = 9.0
    c2 = (1.0 - s2) * y2                              # 0.60 * 9.0 = 5.40
    assert math.isclose(k2, 36.0, rel_tol=1e-12)
    assert math.isclose(y2, 9.0, rel_tol=1e-12)
    assert math.isclose(c2, 5.40, rel_tol=1e-12)
    # Razões: k quadruplica (4x), y dobra (2x), c cresce 50% (1.5x)
    assert math.isclose(k2 / k1, 4.0, rel_tol=1e-12)
    assert math.isclose(y2 / y1, 2.0, rel_tol=1e-12)
    assert math.isclose(c2 / c1, 1.5, rel_tol=1e-12)


def ex_3_exercise_2():
    """Exercício 3.2 (fading): Velocidade de convergência condicional e meia-vida."""
    alpha = 0.30
    delta = 0.05
    n = 0.01
    g_A = 0.02
    lam = (1.0 - alpha) * (delta + n + g_A)  # 0.70 * 0.08 = 0.056 (5.6% a.a.)
    half_life = math.log(2.0) / lam          # ≈ 12.38 anos
    assert math.isclose(lam, 0.056, rel_tol=1e-12)
    assert math.isclose(round(half_life, 2), 12.38, abs_tol=1e-9)

    # Com capital humano ampliando alpha_eff para 0.65 (Romer/Mankiw-Romer-Weil)
    alpha_h = 0.65
    lam_h = (1.0 - alpha_h) * (delta + n + g_A)  # 0.35 * 0.08 = 0.028 (2.8% a.a.)
    half_life_h = math.log(2.0) / lam_h          # ≈ 24.76 anos
    assert math.isclose(lam_h, 0.028, rel_tol=1e-12)
    assert math.isclose(round(half_life_h, 2), 24.76, abs_tol=1e-9)
    assert math.isclose(half_life_h / half_life, 2.0, rel_tol=1e-12)


def ex_3_exercise_3():
    """Exercício 3.3 (application): Contabilidade do crescimento em dois países."""
    alpha = 0.40
    # País X: g_Y = 4.8%, g_K = 7.0%, g_L = 1.5%
    g_A_x = 4.8 - alpha * 7.0 - (1.0 - alpha) * 1.5  # 4.8 - 2.8 - 0.9 = 1.1%
    # País Z: g_Y = 4.2%, g_K = 3.5%, g_L = 0.5%
    g_A_z = 4.2 - alpha * 3.5 - (1.0 - alpha) * 0.5  # 4.2 - 1.4 - 0.3 = 2.5%
    assert math.isclose(g_A_x, 1.1, rel_tol=1e-12)
    assert math.isclose(g_A_z, 2.5, rel_tol=1e-12)

    # Crescimento por trabalhador: g_y = g_Y - g_L
    g_y_x = 4.8 - 1.5  # 3.3%
    g_y_z = 4.2 - 0.5  # 3.7%
    # Decomposição per capita: g_y = g_A + alpha * g_k, onde g_k = g_K - g_L
    assert math.isclose(g_A_x + alpha * (7.0 - 1.5), g_y_x, rel_tol=1e-12)
    assert math.isclose(g_A_z + alpha * (3.5 - 0.5), g_y_z, rel_tol=1e-12)


def ex_3_exercise_4():
    """Exercício 3.4 (proof): Verificação numérica da Regra de Ouro s_ouro = alpha."""
    alpha = 0.35
    A = 2.0
    eff = 0.08  # delta + n + g_A
    s_grid = np.linspace(0.05, 0.85, 8001)
    k_grid = (s_grid * A / eff) ** (1.0 / (1.0 - alpha))
    c_grid = (1.0 - s_grid) * A * (k_grid ** alpha)

    idx_max = int(np.argmax(c_grid))
    s_max = float(s_grid[idx_max])
    assert math.isclose(s_max, alpha, abs_tol=1e-4)

    # Confirma ineficiência dinâmica para s = 0.50 > alpha = 0.35:
    # f'(k*) = alpha * eff / s < eff
    s_high = 0.50
    k_high = (s_high * A / eff) ** (1.0 / (1.0 - alpha))
    mpk_high = alpha * A * (k_high ** (alpha - 1.0))
    assert math.isclose(mpk_high, alpha * eff / s_high, rel_tol=1e-12)
    assert mpk_high < eff  # 0.056 < 0.08 -> dinamicamente ineficiente


def ex_3_exercise_5():
    """Exercício 3.5 (interleaved cap01 + cap03): Das contas nacionais ao resíduo de Solow e Regra de Ouro."""
    # Ano 0: Y_0 = 1000, I_0 = 250, K_0 = 2500, L_0 = 100, Depreciação D_0 = 150
    # Ano 1: Y_1 = 1045, L_1 = 102, e alpha = 1/3 (ou alpha = 0.30 para conta limpa)
    alpha = 0.30
    Y_0, I_0, K_0, L_0, D_0 = 1000.0, 250.0, 2500.0, 100.0, 150.0
    Y_1, L_1 = 1045.0, 102.0

    # Taxa de poupança/investimento (economia fechada sem governo: S = I)
    s = I_0 / Y_0          # 0.25 (25.0%)
    delta = D_0 / K_0      # 0.06 (6.0%)
    # Estoque de capital no ano 1: K_1 = K_0 + I_0 - D_0 = 2600
    K_1 = K_0 + I_0 - D_0  # 2600.0
    g_K = (K_1 - K_0) / K_0  # 100 / 2500 = 0.04 (4.0%)
    g_L = (L_1 - L_0) / L_0  # 2 / 100 = 0.02 (2.0%)
    g_Y = (Y_1 - Y_0) / Y_0  # 45 / 1000 = 0.045 (4.5%)

    g_A = g_Y - alpha * g_K - (1.0 - alpha) * g_L  # 0.045 - 0.012 - 0.014 = 0.019 (1.9%)
    assert math.isclose(s, 0.25, rel_tol=1e-12)
    assert math.isclose(delta, 0.06, rel_tol=1e-12)
    assert math.isclose(K_1, 2600.0, rel_tol=1e-12)
    assert math.isclose(g_K, 0.04, rel_tol=1e-12)
    assert math.isclose(g_L, 0.02, rel_tol=1e-12)
    assert math.isclose(g_Y, 0.045, rel_tol=1e-12)
    assert math.isclose(g_A, 0.019, rel_tol=1e-12)
    # Como s = 0.25 < alpha = 0.30, economia está abaixo da Regra de Ouro (eficiente dinamicamente)
    assert s < alpha


if __name__ == "__main__":
    anim_solow_reference()
    ex_3_1()
    chk_3_1()
    ex_3_2()
    ex_3_exercise_1()
    ex_3_exercise_2()
    ex_3_exercise_3()
    ex_3_exercise_4()
    ex_3_exercise_5()
    print("cap03_verify.py: todos os testes passaram com sucesso!")
