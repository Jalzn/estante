#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 19 (china-moderna)."""

from __future__ import annotations

import math


def discrete_gini(pop_shares: list[float], income_shares: list[float]) -> float:
    """Calcula o coeficiente de Gini discreto pela regra dos trapézios na Curva de Lorenz (Eq. 19.1).

    G = 1 - sum_i (p_i - p_{i-1}) * (L_i + L_{i-1})
    """
    assert len(pop_shares) == len(income_shares) and len(pop_shares) >= 1
    assert abs(sum(pop_shares) - 1.0) < 1e-12
    assert abs(sum(income_shares) - 1.0) < 1e-12

    # Verifica ordenação não decrescente de renda relativa por estrato
    rel_incomes = [w / dp for dp, w in zip(pop_shares, income_shares)]
    assert all(rel_incomes[i] <= rel_incomes[i + 1] + 1e-12 for i in range(len(rel_incomes) - 1))

    cum_l = 0.0
    twice_area = 0.0
    for dp, dw in zip(pop_shares, income_shares):
        next_l = cum_l + dw
        twice_area += dp * (cum_l + next_l)
        cum_l = next_l

    return 1.0 - twice_area


def gini_between_groups(u: float, ratio: float) -> float:
    """Componente entre grupos (urbano-rural) do Gini em economia dual (Eq. 19.2).

    G_entre(u, R) = u * (1 - u) * (R - 1) / (1 + u * (R - 1))
    """
    assert 0.0 <= u <= 1.0
    assert ratio >= 1.0
    return (u * (1.0 - u) * (ratio - 1.0)) / (1.0 + u * (ratio - 1.0))


def kuznets_peak(ratio: float) -> tuple[float, float]:
    """Pico analítico de Kuznets do Gini entre grupos: u* = 1 / (sqrt(R) + 1), G* = (sqrt(R) - 1)/(sqrt(R) + 1)."""
    assert ratio > 1.0
    sq = math.sqrt(ratio)
    u_star = 1.0 / (sq + 1.0)
    g_star = (sq - 1.0) / (sq + 1.0)
    return u_star, g_star


def ex_gini_decomposicao() -> None:
    """Valida o Exemplo 19.1 (sintético/ilustrativo): Gini discreto em 3 estratos e transferência fiscal."""
    dp = [0.50, 0.40, 0.10]

    # Passo 1 — Distribuição de mercado calibrada ao perfil de 2015 (Piketty, Yang & Zucman, 2019)
    w_market = [0.15, 0.44, 0.41]
    g_market = discrete_gini(dp, w_market)
    # 0,50*0,15 + 0,40*(0,15+0,59) + 0,10*(0,59+1,00) = 0,075 + 0,296 + 0,159 = 0,530 -> G = 0,470
    assert abs(g_market - 0.470) < 1e-12

    # Passo 2 — Transferência fiscal progressiva equilibrada de 4,0% da renda nacional (Topo 10% -> Base 50%)
    w_post = [0.19, 0.44, 0.37]
    g_post = discrete_gini(dp, w_post)
    # 0,50*0,19 + 0,40*(0,19+0,63) + 0,10*(0,63+1,00) = 0,095 + 0,328 + 0,163 = 0,586 -> G' = 0,414
    assert abs(g_post - 0.414) < 1e-12

    delta_g = g_post - g_market  # -0,056 (-5,6 pontos de Gini)
    rel_drop_pct = ((g_market - g_post) / g_market) * 100.0  # 11,9149%
    assert abs(delta_g - (-0.056)) < 1e-12
    assert abs(rel_drop_pct - 11.914893617021276) < 1e-9

    # Passo 3 (faded) — Razão entre renda média do Topo 10% e da Base 50%
    ratio_before = (0.41 / 0.10) / (0.15 / 0.50)  # 41/3 ≈ 13,67x
    ratio_after = (0.37 / 0.10) / (0.19 / 0.50)   # 185/19 ≈ 9,74x
    assert abs(ratio_before - (41.0 / 3.0)) < 1e-12
    assert abs(ratio_before - 13.666666666666666) < 1e-9
    assert abs(ratio_after - (185.0 / 19.0)) < 1e-12
    assert abs(ratio_after - 9.736842105263158) < 1e-9


def ex_19_01() -> None:
    """Valida o Exercício 1 (warmup): Gini discreto estilizado de 1978 vs. 2015."""
    dp = [0.50, 0.40, 0.10]
    w_1978 = [0.27, 0.46, 0.27]
    g_1978 = discrete_gini(dp, w_1978)
    # 0,50*0,27 + 0,40*(0,27+0,73) + 0,10*(0,73+1,00) = 0,135 + 0,400 + 0,173 = 0,708 -> G = 0,292
    assert abs(g_1978 - 0.292) < 1e-12

    jump = 0.470 - g_1978  # +0,178 (+17,8 pontos de Gini)
    assert abs(jump - 0.178) < 1e-12

    ratio_1978 = (0.27 / 0.10) / (0.27 / 0.50)  # 5,00x
    assert abs(ratio_1978 - 5.0) < 1e-12


def ex_19_02() -> None:
    """Valida o Exercício 2 (fading): efeito Kuznets na componente urbano-rural com R = 3,0."""
    r = 3.0
    g_20 = gini_between_groups(0.20, r)  # 0,32 / 1,40 = 8/35 ≈ 0,2286
    g_50 = gini_between_groups(0.50, r)  # 0,50 / 2,00 = 0,2500
    g_70 = gini_between_groups(0.70, r)  # 0,42 / 2,40 = 0,1750

    assert abs(g_20 - (8.0 / 35.0)) < 1e-12
    assert abs(g_20 - 0.22857142857142856) < 1e-9
    assert abs(g_50 - 0.25) < 1e-12
    assert abs(g_70 - 0.175) < 1e-12

    # Confirma formato em U invertido (sobe de 20% para 50% e cai de 50% para 70%)
    assert g_50 > g_20 and g_50 > g_70
    assert abs((g_50 - g_20) - 0.021428571428571436) < 1e-9
    assert abs((g_70 - g_50) - (-0.075)) < 1e-12


def ex_19_04() -> None:
    """Valida o Exercício 4 (proof): derivação do ponto de máximo de Kuznets u* = 1 / (sqrt(R) + 1)."""
    for ratio, expected_u, expected_g in [
        (3.0, 1.0 / (math.sqrt(3.0) + 1.0), 2.0 - math.sqrt(3.0)),
        (2.7, 1.0 / (math.sqrt(2.7) + 1.0), (math.sqrt(2.7) - 1.0) / (math.sqrt(2.7) + 1.0)),
    ]:
        u_star, g_star = kuznets_peak(ratio)
        assert abs(u_star - expected_u) < 1e-12
        assert abs(g_star - expected_g) < 1e-12
        assert abs(gini_between_groups(u_star, ratio) - g_star) < 1e-12

        # Verificação numérica de que u_star é máximo estrito na vizinhança
        eps = 1e-4
        assert gini_between_groups(u_star - eps, ratio) < g_star
        assert gini_between_groups(u_star + eps, ratio) < g_star

    # Valores numéricos exatos reportados no texto
    u3, g3 = kuznets_peak(3.0)
    assert abs(u3 * 100.0 - 36.60254037844386) < 1e-9
    assert abs(g3 - 0.2679491924311227) < 1e-9

    u27, g27 = kuznets_peak(2.7)
    assert abs(u27 * 100.0 - 37.833392500911664) < 1e-9
    assert abs(g27 - 0.2433321499817667) < 1e-9


def chart_desigualdade_pyz() -> None:
    """Valida a série do gráfico cap19-chart-desigualdade-pyz e as razões Top 10% / Base 50%."""
    years = ["1978", "1990", "2000", "2008", "2015"]
    top10 = [27.0, 31.0, 38.5, 41.0, 41.0]
    bot50 = [27.0, 22.5, 16.5, 15.0, 15.0]
    assert len(years) == len(top10) == len(bot50)

    # Variações acumuladas 1978 -> 2015
    assert abs((top10[-1] - top10[0]) - 14.0) < 1e-12
    assert abs((bot50[-1] - bot50[0]) - (-12.0)) < 1e-12

    # Razão entre renda média do Topo 10% e da Base 50%: (top10 / 0.10) / (bot50 / 0.50) = 5 * (top10 / bot50)
    ratios = [(t / 0.10) / (b / 0.50) for t, b in zip(top10, bot50)]
    assert abs(ratios[0] - 5.0) < 1e-12                       # 1978: 5,00x
    assert abs(ratios[-1] - (41.0 / 3.0)) < 1e-12             # 2015: 13,6667x (~13,67x)
    assert abs(round(ratios[-1], 2) - 13.67) < 1e-9
    assert all(ratios[i] <= ratios[i + 1] + 1e-12 for i in range(len(ratios) - 1))


def main() -> None:
    ex_gini_decomposicao()
    ex_19_01()
    ex_19_02()
    ex_19_04()
    chart_desigualdade_pyz()
    print("OK: todas as verificacoes numericas do cap19 passaram com sucesso.")


if __name__ == "__main__":
    main()
