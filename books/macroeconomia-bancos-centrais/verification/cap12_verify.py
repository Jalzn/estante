"""Verificação computacional dos cálculos do Capítulo 12 (cap12).

Compatível com Python 3.9.6 + NumPy 2.0.2 (sem sintaxe X | Y e sem pytest).
Valida:
- Equação exata de transição da dívida pública e solução fechada.
- Exemplo 12.1 (os 3 cenários da animação Manim dinamica-divida-r-g).
- Simulador interativo public-debt-r-minus-g-lab (estado padrão e presets).
- Checkpoint 12.1 (erro da aproximação linear vs. exata e estado estacionário sob r < g).
- Exemplo 12.2 (custo de adiar ajuste fiscal por 5 anos + restrição intertemporal ROIG).
- Exercícios 12.1 a 12.5.
"""

from typing import List, Tuple
import numpy as np


def debt_step(b_prev: float, r: float, g: float, s: float) -> float:
    """Um passo exato da equação de transição b_t = ((1+r)/(1+g))*b_{t-1} - s."""
    return ((1.0 + r) / (1.0 + g)) * b_prev - s


def simulate_debt(b0: float, r: float, g: float, s: float, periods: int) -> np.ndarray:
    """Simula a trajetória b_0, b_1, ..., b_T em unidades percentuais ou decimais consistentes."""
    series = np.empty(periods + 1, dtype=float)
    series[0] = b0
    for t in range(periods):
        series[t + 1] = debt_step(series[t], r, g, s)
    return series


def stabilizing_primary_surplus(b0: float, r: float, g: float) -> float:
    """Superávit primário estabilizador s* = ((r - g)/(1 + g)) * b0."""
    return ((r - g) / (1.0 + g)) * b0


def closed_form_debt(b0: float, r: float, g: float, s: float, t: int) -> float:
    """Solução fechada da equação a diferenças linear sob r, g, s constantes."""
    if abs(r - g) < 1e-12:
        return b0 - s * t
    lam = (1.0 + r) / (1.0 + g)
    b_bar = ((1.0 + g) / (r - g)) * s
    return b_bar + (lam ** t) * (b0 - b_bar)


def ex_12_1() -> None:
    """Exemplo 12.1 e animação dinamica-divida-r-g: 3 cenários em 20 anos a partir de b0 = 80%."""
    b0 = 80.0

    # Cenário A: r < g (r = 2,0%, g = 3,5%, s = 0%)
    r_a, g_a, s_a = 0.02, 0.035, 0.0
    traj_a = simulate_debt(b0, r_a, g_a, s_a, 20)
    lam_a = (1.0 + r_a) / (1.0 + g_a)
    b20_a_closed = closed_form_debt(b0, r_a, g_a, s_a, 20)
    assert np.isclose(traj_a[20], b20_a_closed, atol=1e-10)
    assert np.isclose(lam_a, 0.9855072463768116, atol=1e-10)
    assert np.isclose(traj_a[20], 59.74291738, atol=1e-4)
    assert round(traj_a[20], 1) == 59.7

    # Cenário B: espiral sob r > g (r = 5,5%, g = 2,0%, s = 0,5%)
    r_b, g_b, s_b = 0.055, 0.02, 0.5
    traj_b = simulate_debt(b0, r_b, g_b, s_b, 20)
    lam_b = (1.0 + r_b) / (1.0 + g_b)
    b_bar_b = ((1.0 + g_b) / (r_b - g_b)) * s_b
    b20_b_closed = closed_form_debt(b0, r_b, g_b, s_b, 20)
    assert np.isclose(traj_b[20], b20_b_closed, atol=1e-10)
    assert np.isclose(lam_b, 1.0343137254901962, atol=1e-10)
    assert np.isclose(b_bar_b, 14.571428571428571, atol=1e-6)
    # Ultrapassa 130% exatamente em t = 17
    assert traj_b[16] < 130.0 < traj_b[17]
    assert np.isclose(traj_b[16], 126.8260020, atol=1e-4)
    assert np.isclose(traj_b[17], 130.6778746, atol=1e-4)
    assert np.isclose(traj_b[20], 143.0448220, atol=1e-4)
    assert round(traj_b[20], 1) == 143.0

    # Cenário C: ajuste para s* no Cenário B
    s_star_b = stabilizing_primary_surplus(b0, r_b, g_b)
    delta_s = s_star_b - s_b
    traj_c = simulate_debt(b0, r_b, g_b, s_star_b, 20)
    assert np.isclose(s_star_b, 2.7450980392156863, atol=1e-10)
    assert round(s_star_b, 2) == 2.75
    assert np.isclose(delta_s, 2.2450980392156863, atol=1e-10)
    assert round(delta_s, 2) == 2.25
    assert np.allclose(traj_c, b0, atol=1e-10)

    print(
        "[ex_12_1] OK | Cenário A b20={:.2f}% | Cenário B b17={:.2f}%, b20={:.2f}% | "
        "s*={:.2f}% (ajuste +{:.2f} p.p.)".format(
            traj_a[20], traj_b[17], traj_b[20], s_star_b, delta_s
        )
    )


def verify_lab_defaults() -> None:
    """Confere valores do estado padrão do widget public-debt-r-minus-g-lab."""
    b0, r, g, s = 80.0, 0.045, 0.02, 1.0
    traj = simulate_debt(b0, r, g, s, 30)
    s_star = stabilizing_primary_surplus(b0, r, g)
    assert np.isclose(s_star, 1.9607843137, atol=1e-6)
    assert np.isclose(traj[30], 121.8530996, atol=1e-4)

    # Preset Zona do Euro pré-2020: b0=90, r=0.5%, g=2.0%, s=-0.8%
    b_bar_euro = ((1.0 + 0.02) / (0.005 - 0.02)) * (-0.8)
    traj_euro = simulate_debt(90.0, 0.005, 0.02, -0.8, 30)
    assert np.isclose(b_bar_euro, 54.4, atol=1e-6)
    assert np.isclose(traj_euro[30], 77.2258363, atol=1e-4)

    print(
        "[lab_defaults] OK | Padrão s*={:.2f}%, b30={:.2f}% | "
        "Euro b_bar={:.1f}%, b30={:.2f}%".format(
            s_star, traj[30], b_bar_euro, traj_euro[30]
        )
    )


def chk_12_1() -> None:
    """Checkpoint 12.1: aproximação linear vs. exata e estado estacionário sob r < g."""
    # Parte 1: erro de aproximação em economia emergente com g = 5%, r = 8%, b0 = 80%
    b0, r, g = 80.0, 0.08, 0.05
    s_exact = stabilizing_primary_surplus(b0, r, g)
    s_approx = (r - g) * b0
    diff_pp = s_approx - s_exact
    assert np.isclose(s_exact, 2.2857142857, atol=1e-6)
    assert np.isclose(s_approx, 2.40, atol=1e-10)
    assert np.isclose(diff_pp, 0.1142857143, atol=1e-6)

    # Parte 2: r = 2%, g = 4%, déficit primário constante de 1% (s = -1,0%)
    b_bar = ((1.0 + 0.04) / (0.02 - 0.04)) * (-1.0)
    assert np.isclose(b_bar, 52.0, atol=1e-10)
    traj = simulate_debt(80.0, 0.02, 0.04, -1.0, 100)
    assert traj[100] < 60.0 and traj[100] > 52.0
    print(
        "[chk_12_1] OK | s*_exato={:.2f}% vs s*_aprox={:.2f}% (dif {:.2f} p.p.) | b_bar={:.1f}%".format(
            s_exact, s_approx, diff_pp, b_bar
        )
    )


def ex_12_2() -> None:
    """Exemplo 12.2: Custo de adiar o ajuste fiscal em 5 anos + verificação pela ROIG."""
    b0 = 80.0
    r, g = 0.05, 0.02
    lam = (1.0 + r) / (1.0 + g)
    disc = 1.0 / lam  # (1+g)/(1+r)

    # Estratégia 1: ajuste imediato em t = 1..infinito
    s_star_0 = stabilizing_primary_surplus(b0, r, g)
    assert np.isclose(s_star_0, 2.3529411765, atol=1e-6)
    # Valor presente dos superávits perpétuos s_star_0
    pv_1 = s_star_0 * (disc / (1.0 - disc))
    assert np.isclose(pv_1, b0, atol=1e-10)

    # Estratégia 2: déficit primário s = -1,0% nos anos 1..5, depois estabiliza b_5 para sempre
    s_wait = -1.0
    traj_wait = simulate_debt(b0, r, g, s_wait, 5)
    b5 = traj_wait[5]
    s_star_5 = stabilizing_primary_surplus(b5, r, g)
    assert np.isclose(b5, 97.78029878, atol=1e-5)
    assert np.isclose(s_star_5, 2.87589114, atol=1e-5)
    extra_effort = s_star_5 - s_star_0
    assert np.isclose(extra_effort, 0.52294996, atol=1e-5)

    # Verificação exata pela Restrição Orçamentária Intertemporal (ROIG):
    # PV = sum_{t=1}^5 disc^t * (-1.0) + sum_{t=6}^inf disc^t * s_star_5
    pv_deficit = sum((disc ** t) * s_wait for t in range(1, 6))
    pv_surplus = (disc ** 5) * s_star_5 * (disc / (1.0 - disc))
    pv_deficit_closed = -34.0 * (1.0 - (34.0 / 35.0) ** 5)
    assert np.isclose(pv_deficit, pv_deficit_closed, atol=1e-12)
    assert np.isclose(pv_deficit, -4.587409347, atol=1e-6)
    assert round(pv_deficit, 3) == -4.587
    assert np.isclose(pv_surplus, 84.587409347, atol=1e-6)
    assert round(pv_surplus, 3) == 84.587
    pv_2 = pv_deficit + pv_surplus
    assert np.isclose(pv_2, b0, atol=1e-10)

    print(
        "[ex_12_2] OK | s*_0={:.2f}% | b5={:.2f}% | s*_5={:.2f}% (+{:.2f} p.p.) | "
        "ROIG PV1={:.4f}, PV2={:.4f} (PV_def={:.3f}, PV_sup={:.3f})".format(
            s_star_0, b5, s_star_5, extra_effort, pv_1, pv_2, pv_deficit, pv_surplus
        )
    )


def ex_12_ex1() -> None:
    """Exercício 1 (warmup): Fisher exata, b_1, Delta b_1 e s*."""
    b0 = 70.0
    i_nom = 0.09
    pi = 0.04
    g = 0.025
    s = 0.5

    r_exact = (1.0 + i_nom) / (1.0 + pi) - 1.0
    assert np.isclose(r_exact, 0.04807692307692313, atol=1e-10)
    b1 = debt_step(b0, r_exact, g, s)
    delta_b1 = b1 - b0
    s_star = stabilizing_primary_surplus(b0, r_exact, g)

    # Conferência direta pela forma nominal: (1+i)/((1+pi)(1+g)) * b0 - s
    b1_direct = ((1.0 + i_nom) / ((1.0 + pi) * (1.0 + g))) * b0 - s
    assert np.isclose(b1, b1_direct, atol=1e-12)
    assert np.isclose(b1, 71.07598499, atol=1e-5)
    assert np.isclose(delta_b1, 1.07598499, atol=1e-5)
    assert np.isclose(s_star, 1.57598499, atol=1e-5)

    print(
        "[ex_12_ex1] OK | r={:.4f}% | b1={:.2f}% | db1=+{:.2f} p.p. | s*={:.2f}%".format(
            r_exact * 100, b1, delta_b1, s_star
        )
    )


def ex_12_ex2() -> None:
    """Exercício 2 (fading): Convergência sob r < g com déficit primário permanente."""
    b0 = 60.0
    r = 0.015
    g = 0.030
    s = -1.2
    lam = (1.0 + r) / (1.0 + g)
    b_bar = ((1.0 + g) / (r - g)) * s
    b10 = closed_form_debt(b0, r, g, s, 10)
    traj = simulate_debt(b0, r, g, s, 10)
    assert np.isclose(b10, traj[10], atol=1e-10)
    assert np.isclose(lam, 0.9854368932, atol=1e-8)
    assert np.isclose(b_bar, 82.4, atol=1e-10)
    assert np.isclose(b10, 63.05644940, atol=1e-5)
    print(
        "[ex_12_ex2] OK | lam={:.6f} | b_bar={:.1f}% | b10={:.2f}%".format(
            lam, b_bar, b10
        )
    )


def ex_12_ex3() -> None:
    """Exercício 3 (application): Prêmio de risco soberano endógeno r(b) = 0,03 + 0,05 b^2."""
    g = 0.02
    s_max = 0.04  # 4,0% do PIB em decimais

    def r_of_b(b_dec: float) -> float:
        return 0.03 + 0.05 * (b_dec ** 2)

    def s_star_of_b(b_dec: float) -> float:
        return ((r_of_b(b_dec) - g) / (1.0 + g)) * b_dec

    vals: List[Tuple[float, float, float]] = []
    for b_dec in (0.60, 0.90, 1.10):
        r_val = r_of_b(b_dec)
        s_val = s_star_of_b(b_dec)
        vals.append((b_dec * 100.0, r_val * 100.0, s_val * 100.0))

    assert np.isclose(vals[0][1], 4.80, atol=1e-6)
    assert np.isclose(vals[0][2], 1.64705882, atol=1e-5)
    assert np.isclose(vals[1][1], 7.05, atol=1e-6)
    assert np.isclose(vals[1][2], 4.45588235, atol=1e-5)
    assert np.isclose(vals[2][1], 9.05, atol=1e-6)
    assert np.isclose(vals[2][2], 7.60294118, atol=1e-5)

    # Limite fiscal exato onde s*(b_crit) = 0.04:
    # (0.01 + 0.05 b^2) * b / 1.02 = 0.04  =>  0.05 b^3 + 0.01 b - 0.0408 = 0
    roots = np.roots([0.05, 0.0, 0.01, -0.0408])
    real_roots = [float(np.real(rt)) for rt in roots if abs(np.imag(rt)) < 1e-10 and np.real(rt) > 0]
    assert len(real_roots) == 1
    b_crit = real_roots[0]
    assert np.isclose(s_star_of_b(b_crit), s_max, atol=1e-10)
    assert np.isclose(b_crit * 100.0, 86.327283, atol=1e-4)

    print(
        "[ex_12_ex3] OK | b=60%: r={:.2f}%, s*={:.2f}% | b=90%: r={:.2f}%, s*={:.2f}% | "
        "b=110%: r={:.2f}%, s*={:.2f}% | b_crit={:.2f}%".format(
            vals[0][1], vals[0][2], vals[1][1], vals[1][2], vals[2][1], vals[2][2], b_crit * 100.0
        )
    )


def ex_12_ex4() -> None:
    """Exercício 4 (proof): Verificação numérica da identidade exata e limite contínuo."""
    # Identidade algébrica exata para quaisquer i, pi, g, b_prev, s
    i_nom, pi, g, b_prev, s = 0.14, 0.08, 0.03, 75.0, 1.0
    r_exact = (1.0 + i_nom) / (1.0 + pi) - 1.0
    lhs = debt_step(b_prev, r_exact, g, s) - b_prev
    rhs = ((i_nom - pi - g - pi * g) / ((1.0 + pi) * (1.0 + g))) * b_prev - s
    assert np.isclose(lhs, rhs, atol=1e-12)

    # Erro da aproximação (i - pi - g) b - s sob inflação alta (pi = 8%)
    approx = (i_nom - pi - g) * b_prev - s
    err_pp = approx - lhs
    assert np.isclose(lhs, 0.8608414239, atol=1e-6)
    assert np.isclose(approx, 1.25, atol=1e-10)
    assert np.isclose(err_pp, 0.3891585761, atol=1e-6)

    # Limite contínuo: subdividir 1 ano em N passos dt = 1/N
    r_c, g_c, s_c, b0_c = 0.05, 0.02, 1.0, 80.0
    # Solução analítica de db/dt = (r - g)b - s em t = 10 anos
    b10_cont = (s_c / (r_c - g_c)) + (b0_c - s_c / (r_c - g_c)) * np.exp((r_c - g_c) * 10.0)
    # Aproximação discreta com N = 1000 subperíodos por ano
    n_sub = 1000
    dt = 1.0 / n_sub
    b_num = b0_c
    for _ in range(10 * n_sub):
        b_num = ((1.0 + r_c * dt) / (1.0 + g_c * dt)) * b_num - s_c * dt
    assert np.isclose(b_num, b10_cont, atol=1e-3)

    print(
        "[ex_12_ex4] OK | Exato db={:.4f} p.p. vs Aprox={:.4f} p.p. (erro {:.4f}) | "
        "Contínuo b(10)={:.4f}% vs N=1000: {:.4f}%".format(
            lhs, approx, err_pp, b10_cont, b_num
        )
    )


def ex_12_ex5() -> None:
    """Exercício 5 (interleaved com cap01 e cap10): Choque monetário de 2 anos sobre a dívida."""
    b0 = 85.0
    s = 1.0
    r_norm, g_norm = 0.03, 0.025
    r_shock, g_shock = 0.06, 0.005

    s_star_before = stabilizing_primary_surplus(b0, r_norm, g_norm)
    b1 = debt_step(b0, r_shock, g_shock, s)
    b2 = debt_step(b1, r_shock, g_shock, s)
    s_star_after = stabilizing_primary_surplus(b2, r_norm, g_norm)

    assert np.isclose(s_star_before, 0.4146341463, atol=1e-6)
    assert np.isclose(b1, 88.65174129, atol=1e-5)
    assert np.isclose(b2, 92.50333011, atol=1e-5)
    assert np.isclose(s_star_after, 0.4512357566, atol=1e-6)
    delta_s_star = s_star_after - s_star_before
    assert np.isclose(delta_s_star, 0.0366016103, atol=1e-6)

    # Verificação da identidade contábil de cap01 (economia fechada):
    # S_priv - I = D_gov = (G - T) + juros_reais = -s + r*b
    # No ano 1 (juro real sobre b0 no regime de choque, em % do PIB aproximadamente):
    # Usando o conceito contábil direto: se s = +1,0% e juros reais = 5,1% do PIB (6% * 85%),
    # déficit operacional = 4,1% do PIB => S_priv - I = +4,1% do PIB.
    op_deficit_y1 = r_shock * b0 - s
    assert np.isclose(op_deficit_y1, 4.10, atol=1e-10)

    print(
        "[ex_12_ex5] OK | b1={:.2f}%, b2={:.2f}% | s*_antes={:.2f}%, s*_depois={:.2f}% "
        "(+{:.3f} p.p.) | déficit operacional ano 1={:.2f}% PIB".format(
            b1, b2, s_star_before, s_star_after, delta_s_star, op_deficit_y1
        )
    )


if __name__ == "__main__":
    ex_12_1()
    verify_lab_defaults()
    chk_12_1()
    ex_12_2()
    ex_12_ex1()
    ex_12_ex2()
    ex_12_ex3()
    ex_12_ex4()
    ex_12_ex5()
    print("Todas as verificações do Capítulo 12 passaram com sucesso.")
