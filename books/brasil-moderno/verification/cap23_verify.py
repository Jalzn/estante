#!/usr/bin/env python3
"""Verificacao computacional dos modelos, graficos, exemplos e exercicios do Capitulo 23.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - chart_prodes: Serie oficial INPE/PRODES (2004, 2012, 2021, 2023, 2024) e matriz eletrica EPE/BEN
  - ex_23_1: Exemplo 23.1 — Reducao acumulada PRODES + projecao de renda per capita 2025-2050 (Cenario 1 vs. Cenario 3)
  - ex_23_2: Exercicio 1 (warmup) — Matriz eletrica renovavel vs. energetica total e variacoes PRODES
  - ex_23_3: Exercicio 2 (fading) — PTF minima g_A* para crescer 2,5% per capita sob contracao demografica
  - ex_23_5: Exercicio 5 (interleaved) — Convergencia de renda per capita e dinamica da DBGG ate 2050 (Cenario 1 vs. Cenario 3)
"""

from typing import Dict, List
import numpy as np


PRODES_YEARS = ["2004", "2012", "2021", "2023", "2024"]
PRODES_KM2 = np.array([27772.0, 4571.0, 13038.0, 9064.0, 6518.0], dtype=float)


def solow_growth(g_a: float, g_k: float, g_l: float, alpha: float = 0.40) -> float:
    """Contabilidade do crescimento: g_Y = g_A + alpha * g_K + (1 - alpha) * g_L."""
    return float(g_a + alpha * g_k + (1.0 - alpha) * g_l)


def per_capita_growth_exact(g_y: float, n_pop: float) -> float:
    """Taxa exata de crescimento per capita: (1 + g_Y) / (1 + n) - 1."""
    return float((1.0 + g_y) / (1.0 + n_pop) - 1.0)


def simulate_debt_path(
    b0: float,
    r: float,
    g: float,
    s: float,
    years: int,
) -> List[float]:
    """Simula b_t = ((1 + r) / (1 + g)) * b_{t-1} - s (em % do PIB)."""
    path = [float(b0)]
    factor = (1.0 + r) / (1.0 + g)
    for _ in range(years):
        path.append(float(factor * path[-1] - s))
    return path


def chart_prodes() -> Dict[str, float]:
    """Valida a serie PRODES/INPE usada em cap23-chart-desmatamento-prodes e os dados EPE/BEN 2024."""
    assert len(PRODES_YEARS) == len(PRODES_KM2) == 5
    d_2004, d_2012, d_2021, d_2023, d_2024 = PRODES_KM2

    drop_2004_2012 = (d_2012 / d_2004 - 1.0) * 100.0
    rebound_2012_2021 = (d_2021 / d_2012 - 1.0) * 100.0
    drop_2021_2024 = (d_2024 / d_2021 - 1.0) * 100.0
    drop_2023_2024 = (d_2024 / d_2023 - 1.0) * 100.0
    drop_2004_2024 = (d_2024 / d_2004 - 1.0) * 100.0

    # Matriz eletrica e energetica (EPE/BEN 2024, ano-base 2023)
    elec_ren = 87.9
    elec_nonren = 100.0 - elec_ren
    energy_ren = 49.1
    energy_nonren = 100.0 - energy_ren

    assert np.isclose(drop_2004_2012, -83.54097652311681)
    assert np.isclose(rebound_2012_2021, 185.23299059286808)
    assert np.isclose(drop_2021_2024, -50.00766988801963)
    assert np.isclose(drop_2023_2024, -28.0891438658429)
    assert np.isclose(drop_2004_2024, -76.5303183062077)
    assert np.isclose(elec_nonren, 12.1)
    assert np.isclose(energy_nonren, 50.9)

    return {
        "drop_2004_2012_pct": drop_2004_2012,
        "rebound_2012_2021_pct": rebound_2012_2021,
        "drop_2021_2024_pct": drop_2021_2024,
        "drop_2023_2024_pct": drop_2023_2024,
        "drop_2004_2024_pct": drop_2004_2024,
        "elec_nonren_pct": elec_nonren,
        "energy_nonren_pct": energy_nonren,
    }


def ex_23_1() -> Dict[str, float]:
    """Exemplo 23.1: Reducao PRODES + projecao de renda per capita 2025-2050 (25 anos)."""
    p = chart_prodes()

    alpha = 0.40
    n_pop = 0.002  # 0,2% a.a. medio em 2025-2050 (pico populacional ~2041)
    horizon = 25

    # Cenario 1 (Estagnacao inercial): g_A = 0,2%, g_K = 1,5%, g_L = 0,0%
    g_y_c1 = solow_growth(g_a=0.002, g_k=0.015, g_l=0.000, alpha=alpha)  # 0,8%
    g_pc_c1_exact = per_capita_growth_exact(g_y_c1, n_pop)               # 0,5988%
    factor_c1 = float((1.0 + g_pc_c1_exact) ** horizon)
    gain_c1_pct = (factor_c1 - 1.0) * 100.0

    # Passo faded — Cenario 3 (Reformismo produtivo + powershoring): g_A = 1,4%, g_K = 4,0%, g_L = 0,5%
    g_y_c3 = solow_growth(g_a=0.014, g_k=0.040, g_l=0.005, alpha=alpha)  # 3,3%
    g_pc_c3_exact = per_capita_growth_exact(g_y_c3, n_pop)               # 3,0938%
    factor_c3 = float((1.0 + g_pc_c3_exact) ** horizon)
    gain_c3_pct = (factor_c3 - 1.0) * 100.0

    ratio_2050 = factor_c3 / factor_c1
    ratio_gain_pct = (ratio_2050 - 1.0) * 100.0

    assert np.isclose(g_y_c1, 0.008)
    assert np.isclose(g_pc_c1_exact, 0.005988023952095823)
    assert np.isclose(factor_c1, 1.1609680403701759)
    assert np.isclose(g_y_c3, 0.033)
    assert np.isclose(g_pc_c3_exact, 0.03093812375249514)
    assert np.isclose(factor_c3, 2.141977969311605)
    assert np.isclose(ratio_2050, 1.8449930530634013)

    return {
        "drop_2004_2012_pct": p["drop_2004_2012_pct"],
        "drop_2021_2024_pct": p["drop_2021_2024_pct"],
        "drop_2004_2024_pct": p["drop_2004_2024_pct"],
        "g_y_c1_pct": g_y_c1 * 100.0,
        "g_pc_c1_pct": g_pc_c1_exact * 100.0,
        "factor_c1": factor_c1,
        "gain_c1_pct": gain_c1_pct,
        "g_y_c3_pct": g_y_c3 * 100.0,
        "g_pc_c3_pct": g_pc_c3_exact * 100.0,
        "factor_c3": factor_c3,
        "gain_c3_pct": gain_c3_pct,
        "ratio_2050": ratio_2050,
        "ratio_gain_pct": ratio_gain_pct,
    }


def ex_23_2() -> Dict[str, float]:
    """Exercicio 1 (warmup): Matriz eletrica vs. energetica e variacoes PRODES."""
    p = chart_prodes()
    # Diferenca absoluta em pontos percentuais entre matriz eletrica renovavel (87,9%) e matriz energetica total (49,1%)
    gap_ren_pp = 87.9 - 49.1
    # Reducao absoluta em km2 de 2021 a 2024 e de 2004 a 2024
    abs_drop_2021_2024 = 13038.0 - 6518.0
    abs_drop_2004_2024 = 27772.0 - 6518.0

    assert np.isclose(gap_ren_pp, 38.8)
    assert np.isclose(abs_drop_2021_2024, 6520.0)
    assert np.isclose(abs_drop_2004_2024, 21254.0)

    return {
        "gap_ren_pp": gap_ren_pp,
        "elec_nonren_pct": p["elec_nonren_pct"],
        "abs_drop_2021_2024": abs_drop_2021_2024,
        "drop_2021_2024_pct": p["drop_2021_2024_pct"],
        "drop_2023_2024_pct": p["drop_2023_2024_pct"],
        "abs_drop_2004_2024": abs_drop_2004_2024,
        "drop_2004_2024_pct": p["drop_2004_2024_pct"],
    }


def ex_23_3() -> Dict[str, float]:
    """Exercicio 2 (fading): PTF minima g_A* sob contracao da forca de trabalho."""
    # Meta: crescimento per capita g_pc = 2,5% a.a. com n = 0,0% (populacao estagnada apos 2041)
    # Logo g_Y_target = 2,5% a.a.
    # Dados: alpha = 0,40, g_K = 2,5%, g_L = -0,3% (envelhecimento reduzindo populacao em idade ativa)
    alpha = 0.40
    g_y_target = 0.025
    g_k = 0.025
    g_l = -0.003

    contrib_k = alpha * g_k                  # +1,00%
    contrib_l = (1.0 - alpha) * g_l          # -0,18%
    g_a_star = g_y_target - contrib_k - contrib_l  # 1,68%
    doubling_years = float(np.log(2.0) / np.log(1.0 + g_y_target))

    assert np.isclose(contrib_k, 0.010)
    assert np.isclose(contrib_l, -0.0018)
    assert np.isclose(g_a_star, 0.0168)
    assert np.isclose(solow_growth(g_a_star, g_k, g_l, alpha), g_y_target)
    assert np.isclose(doubling_years, 28.0710345283795)

    return {
        "contrib_k_pct": contrib_k * 100.0,
        "contrib_l_pct": contrib_l * 100.0,
        "g_a_star_pct": g_a_star * 100.0,
        "doubling_years": doubling_years,
    }


def ex_23_5() -> Dict[str, float]:
    """Exercicio 5 (interleaved): Integracao PTF + DBGG em 10 anos (2025-2035), Cenario 1 vs. Cenario 3."""
    b0 = 76.1  # DBGG 2024 (% PIB)
    horizon = 10

    # Cenario 1 (Estagnacao inercial): g_Y = 0,8%, r = 6,5%, s = 0,0%
    g_c1 = 0.008
    r_c1 = 0.065
    s_c1 = 0.0
    s_star_c1 = ((r_c1 - g_c1) / (1.0 + g_c1)) * b0
    path_c1 = simulate_debt_path(b0, r_c1, g_c1, s_c1, years=horizon)

    # Cenario 3 (Reformismo produtivo + powershoring): g_Y = 3,3%, r = 4,5%, s = 1,2%
    g_c3 = 0.033
    r_c3 = 0.045
    s_c3 = 1.2
    s_star_c3 = ((r_c3 - g_c3) / (1.0 + g_c3)) * b0
    path_c3 = simulate_debt_path(b0, r_c3, g_c3, s_c3, years=horizon)

    assert np.isclose(s_star_c1, 4.30327380952381)
    assert np.isclose(path_c1[10], 131.90929931294784)
    assert np.isclose(s_star_c3, 0.8840271055179088)
    assert np.isclose(path_c3[10], 72.76987423604969)

    return {
        "s_star_c1": s_star_c1,
        "b10_c1": path_c1[10],
        "s_star_c3": s_star_c3,
        "b10_c3": path_c3[10],
        "gap_b10_pp": path_c1[10] - path_c3[10],
    }


def main() -> None:
    p = chart_prodes()
    e1 = ex_23_1()
    e2 = ex_23_2()
    e3 = ex_23_3()
    e5 = ex_23_5()

    print("=== VERIFICACAO CAPITULO 23: OK ===")
    print(f"[PRODES/EPE] 2004->2012={p['drop_2004_2012_pct']:.2f}%, 2012->2021={p['rebound_2012_2021_pct']:+.2f}%, "
          f"2021->2024={p['drop_2021_2024_pct']:.2f}%, 2023->2024={p['drop_2023_2024_pct']:.2f}%, "
          f"2004->2024={p['drop_2004_2024_pct']:.2f}%")
    print(f"[ex_23_1] C1: gY={e1['g_y_c1_pct']:.2f}%, gpc={e1['g_pc_c1_pct']:.2f}%, x25={e1['factor_c1']:.3f} (+{e1['gain_c1_pct']:.1f}%) | "
          f"C3: gY={e1['g_y_c3_pct']:.2f}%, gpc={e1['g_pc_c3_pct']:.2f}%, x25={e1['factor_c3']:.3f} (+{e1['gain_c3_pct']:.1f}%) | "
          f"razao C3/C1={e1['ratio_2050']:.3f} (+{e1['ratio_gain_pct']:.1f}%)")
    print(f"[ex_23_2] Gap eletrica vs energetica={e2['gap_ren_pp']:.1f}pp | PRODES abs 2021->24=-{e2['abs_drop_2021_2024']:.0f} km2, "
          f"2004->24=-{e2['abs_drop_2004_2024']:.0f} km2")
    print(f"[ex_23_3] gK_contrib={e3['contrib_k_pct']:+.2f}%, gL_contrib={e3['contrib_l_pct']:+.2f}%, "
          f"gA*={e3['g_a_star_pct']:.2f}%, dobra em {e3['doubling_years']:.1f} anos")
    print(f"[ex_23_5] 10 anos DBGG (b0=76,1%): C1 s*={e5['s_star_c1']:.2f}%, b10={e5['b10_c1']:.2f}% | "
          f"C3 s*={e5['s_star_c3']:.2f}%, b10={e5['b10_c3']:.2f}% (gap={e5['gap_b10_pp']:.2f}pp)")


if __name__ == "__main__":
    main()
