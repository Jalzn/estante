"""Verificacao computacional dos exemplos, series e exercicios do Capitulo 09.

Capitulo 09: O "Milagre Economico", o AI-5 e o debate Langoni vs. Fishlow sobre desigualdade.
Compativel com Python 3.9+ e NumPy 2.0+.
"""

from typing import Dict, List
import math
import numpy as np


# Serie historica consolidada IBGE/IPEADATA: crescimento real do PIB (%), 1964-1974
PIB_YEARS: List[int] = list(range(1964, 1975))
PIB_GROWTH_PCT: List[float] = [
    3.4,   # 1964
    2.4,   # 1965
    6.7,   # 1966
    4.2,   # 1967
    9.8,   # 1968 (Inicio do Milagre / AI-5)
    9.5,   # 1969
    10.4,  # 1970
    11.3,  # 1971
    11.9,  # 1972
    14.0,  # 1973 (1.o Choque do Petroleo)
    8.2,   # 1974
]


def two_group_gini(p_unskilled: float, omega: float) -> float:
    """Coeficiente de Gini exato em uma economia com dois grupos salariais.

    p_unskilled: fracao populacional nao qualificada (0 < p < 1)
    omega = w_S / w_U >= 1: premio salarial dos trabalhadores qualificados
    G = p - s_U = p * (1 - p) * (omega - 1) / (p + (1 - p) * omega)
    """
    assert 0.0 < p_unskilled < 1.0
    assert omega >= 1.0
    s_u = p_unskilled / (p_unskilled + (1.0 - p_unskilled) * omega)
    gini = p_unskilled - s_u
    gini_closed = (
        p_unskilled * (1.0 - p_unskilled) * (omega - 1.0)
        / (p_unskilled + (1.0 - p_unskilled) * omega)
    )
    assert math.isclose(gini, gini_closed, abs_tol=1e-12)
    return gini


def unskilled_income_share(p_unskilled: float, omega: float) -> float:
    """Fatia da renda total recebida pelo grupo nao qualificado."""
    return p_unskilled / (p_unskilled + (1.0 - p_unskilled) * omega)


def verify_chart_milagre() -> Dict[str, float]:
    """Verifica as estatisticas resumidas da serie do grafico 1964-1974."""
    assert len(PIB_YEARS) == len(PIB_GROWTH_PCT) == 11

    paeg_rates = np.array(PIB_GROWTH_PCT[:4]) / 100.0       # 1964-1967
    milagre_rates = np.array(PIB_GROWTH_PCT[4:10]) / 100.0  # 1968-1973

    paeg_geom_avg = float(np.prod(1.0 + paeg_rates) ** (1.0 / len(paeg_rates)) - 1.0)
    milagre_cum_factor = float(np.prod(1.0 + milagre_rates))
    milagre_geom_avg = float(milagre_cum_factor ** (1.0 / len(milagre_rates)) - 1.0)
    milagre_arith_avg = float(np.mean(milagre_rates))

    assert math.isclose(paeg_geom_avg * 100.0, 4.162922991058604, abs_tol=1e-6)
    assert math.isclose(milagre_cum_factor, 1.8845845867672997, abs_tol=1e-6)
    assert math.isclose(milagre_geom_avg * 100.0, 11.139713389911021, abs_tol=1e-6)
    assert math.isclose(milagre_arith_avg * 100.0, 11.15, abs_tol=1e-6)

    return {
        "paeg_geom_avg_pct": round(paeg_geom_avg * 100.0, 2),
        "milagre_cum_pct": round((milagre_cum_factor - 1.0) * 100.0, 2),
        "milagre_geom_avg_pct": round(milagre_geom_avg * 100.0, 2),
        "milagre_arith_avg_pct": round(milagre_arith_avg * 100.0, 2),
    }


def ex_9_1() -> Dict[str, float]:
    """Exemplo 9.1: Premio salarial, fatia de renda e Gini em dois cenarios (Langoni vs. Fishlow).

    Economia sintetica com p = 0.80 (80% nao qualificados) e 1 - p = 0.20 (20% qualificados).
    Estado inicial (1960 ilustrativo): w_U = 100, w_S = 400 -> omega_0 = 4.0.
    Cenario A (Langoni - demanda por qualificados): w_U = 100, w_S = 600 -> omega_A = 6.0.
    Cenario B (Fishlow - arrocho na base + ganho moderado no topo): w_U = 80, w_S = 480 -> omega_B = 6.0.
    """
    p = 0.80
    omega_0 = 400.0 / 100.0
    s_u_0 = unskilled_income_share(p, omega_0)
    g_0 = two_group_gini(p, omega_0)

    # Cenario A: w_S sobe 50%, w_U constante
    omega_a = 600.0 / 100.0
    s_u_a = unskilled_income_share(p, omega_a)
    g_a = two_group_gini(p, omega_a)

    # Cenario B: w_U cai 20% (100 -> 80) e w_S sobe 20% (400 -> 480)
    omega_b = 480.0 / 80.0
    s_u_b = unskilled_income_share(p, omega_b)
    g_b = two_group_gini(p, omega_b)

    # Renda media agregada nos tres casos
    y_bar_0 = p * 100.0 + (1.0 - p) * 400.0
    y_bar_a = p * 100.0 + (1.0 - p) * 600.0
    y_bar_b = p * 80.0 + (1.0 - p) * 480.0

    assert math.isclose(s_u_0, 0.50, abs_tol=1e-9)
    assert math.isclose(g_0, 0.30, abs_tol=1e-9)
    assert math.isclose(omega_a, 6.0, abs_tol=1e-9)
    assert math.isclose(s_u_a, 0.40, abs_tol=1e-9)
    assert math.isclose(g_a, 0.40, abs_tol=1e-9)
    assert math.isclose(omega_b, 6.0, abs_tol=1e-9)
    assert math.isclose(g_b, g_a, abs_tol=1e-9)
    assert math.isclose(y_bar_0, 160.0, abs_tol=1e-9)
    assert math.isclose(y_bar_a, 200.0, abs_tol=1e-9)
    assert math.isclose(y_bar_b, 160.0, abs_tol=1e-9)

    return {
        "s_u_0_pct": round(s_u_0 * 100.0, 2),
        "g_0": round(g_0, 3),
        "s_u_a_pct": round(s_u_a * 100.0, 2),
        "g_a": round(g_a, 3),
        "g_b": round(g_b, 3),
        "y_bar_0": round(y_bar_0, 2),
        "y_bar_a": round(y_bar_a, 2),
        "y_bar_b": round(y_bar_b, 2),
    }


def ex_9_2_warmup() -> Dict[str, float]:
    """Exercicio 1 (warmup): Taxa media geometrica e crescimento acumulado do Milagre (1968-1973)."""
    res = verify_chart_milagre()
    milagre_rates = np.array(PIB_GROWTH_PCT[4:10]) / 100.0
    g = float(np.prod(1.0 + milagre_rates) ** (1.0 / len(milagre_rates)) - 1.0)
    years_to_double = math.log(2.0) / math.log(1.0 + g)
    assert math.isclose(years_to_double, 6.562781125252018, abs_tol=1e-6)
    return {
        "milagre_cum_pct": res["milagre_cum_pct"],
        "milagre_geom_avg_pct": res["milagre_geom_avg_pct"],
        "years_to_double": round(years_to_double, 2),
    }


def ex_9_3_fading() -> Dict[str, float]:
    """Exercicio 2 (fading): Decomposicao entre efeito composicao (p) e efeito premio (omega).

    Estado 1960 sintetico: p_0 = 0.85, omega_0 = 5.0 -> s_U0 = 0.53125, G_0 = 0.31875.
    Estado 1970 sintetico: p_1 = 0.80, omega_1 = 7.0 -> s_U1 = 0.36364, G_1 = 0.43636.
    Contrafactual (apenas efeito composicao, mudando p de 0.85 para 0.80 com omega_0 = 5.0):
      G_cf = two_group_gini(0.80, 5.0) = 0.35556.
    Efeito composicao = G_cf - G_0 = +0.03681.
    Efeito premio = G_1 - G_cf = +0.08081.
    Total = +0.11761.
    """
    p0, omega0 = 0.85, 5.0
    p1, omega1 = 0.80, 7.0

    s_u0 = unskilled_income_share(p0, omega0)
    g0 = two_group_gini(p0, omega0)

    s_u1 = unskilled_income_share(p1, omega1)
    g1 = two_group_gini(p1, omega1)

    g_cf = two_group_gini(p1, omega0)
    comp_effect = g_cf - g0
    prem_effect = g1 - g_cf
    total_change = g1 - g0

    assert math.isclose(s_u0, 0.53125, abs_tol=1e-6)
    assert math.isclose(g0, 0.31875, abs_tol=1e-6)
    assert math.isclose(s_u1, 0.80 / 2.20, abs_tol=1e-6)
    assert math.isclose(g1, 0.80 - (0.80 / 2.20), abs_tol=1e-6)
    assert math.isclose(g_cf, 0.80 - (0.80 / 1.80), abs_tol=1e-6)
    assert math.isclose(comp_effect + prem_effect, total_change, abs_tol=1e-12)

    return {
        "g0": round(g0, 4),
        "g_cf": round(g_cf, 4),
        "g1": round(g1, 4),
        "comp_effect": round(comp_effect, 4),
        "prem_effect": round(prem_effect, 4),
        "total_change": round(total_change, 4),
    }


def ex_9_5_interleaved() -> Dict[str, float]:
    """Exercicio 5 (interleaved com cap08): Arrocho salarial do PAEG + expansao de salarios gerenciais.

    Economia sintetica com p = 0.80. Inicialmente w_U0 = 100, w_S0 = 400 (omega_0 = 4.0, G_0 = 0.300).
    Na base (nao qualificados), aplica-se a formula do PAEG com theta = 0, pi_e = 10%, pi = 45%:
      w_U1 = 100 * (1 + 0.05) / (1 + 0.225) = 105 / 1.225 = 85.7143 (-14.29%).
    No topo (qualificados/gerenciais), a escassez de mao de obra eleva o salario real em 20%:
      w_S1 = 400 * 1.20 = 480.0.
    Novo premio salarial: omega_1 = 480 / 85.7142857 = 5.60.
    Novo Gini: G_1 = two_group_gini(0.80, 5.60) = 0.383333... (+0.0833).
    """
    p = 0.80
    w_u0 = 100.0
    w_s0 = 400.0
    omega_0 = w_s0 / w_u0
    g_0 = two_group_gini(p, omega_0)

    # Formula PAEG (cap08) na base
    w_u1 = w_u0 * (1.0 + 0.5 * 0.10) / (1.0 + 0.5 * 0.45)
    w_s1 = w_s0 * 1.20
    omega_1 = w_s1 / w_u1
    g_1 = two_group_gini(p, omega_1)

    # Contrafactual: apenas alta de w_S sem arrocho na base (w_U = 100, w_S = 480 -> omega = 4.8)
    g_no_squeeze = two_group_gini(p, 480.0 / 100.0)

    assert math.isclose(w_u1, 105.0 / 1.225, abs_tol=1e-6)
    assert math.isclose(omega_1, 5.60, abs_tol=1e-6)
    assert math.isclose(g_1, 0.3833333333333333, abs_tol=1e-6)
    assert math.isclose(g_no_squeeze, 0.34545454545454546, abs_tol=1e-6)

    return {
        "w_u1": round(w_u1, 2),
        "w_s1": round(w_s1, 2),
        "omega_1": round(omega_1, 2),
        "g_0": round(g_0, 4),
        "g_no_squeeze": round(g_no_squeeze, 4),
        "g_1": round(g_1, 4),
        "delta_g_total": round(g_1 - g_0, 4),
        "delta_g_squeeze": round(g_1 - g_no_squeeze, 4),
    }


def main() -> None:
    rc = verify_chart_milagre()
    r1 = ex_9_1()
    r2 = ex_9_2_warmup()
    r3 = ex_9_3_fading()
    r5 = ex_9_5_interleaved()

    print("cap09_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO")
    print("  chart_milagre:", rc)
    print("  ex_9_1:", r1)
    print("  ex_9_2_warmup:", r2)
    print("  ex_9_3_fading:", r3)
    print("  ex_9_5_interleaved:", r5)


if __name__ == "__main__":
    main()
