#!/usr/bin/env python3
"""Verificacao computacional dos modelos, exemplos e exercicios do Capitulo 15.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - ex_15_1: Exemplo 15.1 — Dinamica da divida publica (cenario base b0=76% vs. Tripe Consistente b0=58%)
  - ex_15_2: Exercicio 1 (warmup) — Superavit estabilizador s* (b0=60%, r=5%, g=2,5%) e deficit de -1%
  - ex_15_3: Exercicio 2 (fading) — Choque recessivo sobre b0=65% (expansao vs. recessao em 2 anos)
  - ex_15_4: Exercicio 4 (proof) — Solucao fechada da equacao a diferencas b_t e estado estacionario
"""

from typing import Dict, List
import numpy as np


def simulate_debt_path(
    b0: float,
    r: float,
    g: float,
    s: float,
    years: int,
) -> List[float]:
    """Simula a trajetoria exata b_t = ((1 + r) / (1 + g)) * b_{t-1} - s.

    Parametros:
      b0: razao divida/PIB inicial em pontos percentuais (ex.: 76.0)
      r: taxa real de juros em decimal (ex.: 0.065)
      g: taxa real de crescimento do PIB em decimal (ex.: 0.022)
      s: resultado primario em % do PIB (ex.: 0.5 para superavit de 0,5% do PIB)
      years: horizonte em anos
    """
    path = [float(b0)]
    factor = (1.0 + r) / (1.0 + g)
    for _ in range(years):
        b_next = factor * path[-1] - s
        path.append(float(b_next))
    return path


def ex_15_1() -> Dict[str, float]:
    """Exemplo 15.1: Cenario base do lab (b0=76%) e passo faded Tripe Consistente (b0=58%)."""
    # 1. Cenario base (identico aos props iniciais de brazil-fiscal-debt-lab)
    b0 = 76.0
    r = 0.065
    g = 0.022
    s = 0.5

    snowball_factor = (r - g) / (1.0 + g)
    s_star = snowball_factor * b0
    delta_b1 = s_star - s
    b1 = b0 + delta_b1
    path_base = simulate_debt_path(b0=b0, r=r, g=g, s=s, years=15)

    # Verifica identidade algebrica exata entre forma de diferenca e forma multiplicativa
    assert np.isclose(b1, path_base[1])
    assert np.isclose(snowball_factor, 0.043 / 1.022)
    assert np.isclose(s_star, 3.197651663405088)
    assert np.isclose(delta_b1, 2.697651663405088)
    assert np.isclose(b1, 78.69765166340509)
    assert np.isclose(path_base[5], 90.67204642195193)
    assert np.isclose(path_base[10], 108.7015700607846)
    assert np.isclose(path_base[15], 130.85687909503594)

    # 2. Passo faded: Preset Tripe Consistente (1999-2008)
    b0_tripe = 58.0
    r_tripe = 0.075
    g_tripe = 0.038
    s_tripe = 3.2

    snowball_tripe = (r_tripe - g_tripe) / (1.0 + g_tripe)
    s_star_tripe = snowball_tripe * b0_tripe
    delta_b1_tripe = s_star_tripe - s_tripe
    b1_tripe = b0_tripe + delta_b1_tripe
    path_tripe = simulate_debt_path(b0=b0_tripe, r=r_tripe, g=g_tripe, s=s_tripe, years=15)

    assert np.isclose(b1_tripe, path_tripe[1])
    assert np.isclose(snowball_tripe, 0.037 / 1.038)
    assert np.isclose(s_star_tripe, 2.0674373795761075)
    assert np.isclose(delta_b1_tripe, -1.1325626204238924)
    assert np.isclose(b1_tripe, 56.86743737957611)
    assert np.isclose(path_tripe[5], 51.918830964808905)
    assert np.isclose(path_tripe[10], 44.673760242922526)

    return {
        "snowball_base_pct": snowball_factor * 100.0,
        "s_star_base": s_star,
        "delta_b1_base": delta_b1,
        "b1_base": b1,
        "b5_base": path_base[5],
        "b10_base": path_base[10],
        "b15_base": path_base[15],
        "snowball_tripe_pct": snowball_tripe * 100.0,
        "s_star_tripe": s_star_tripe,
        "delta_b1_tripe": delta_b1_tripe,
        "b1_tripe": b1_tripe,
        "b5_tripe": path_tripe[5],
        "b10_tripe": path_tripe[10],
    }


def ex_15_2() -> Dict[str, float]:
    """Exercicio 1 (warmup): Superavit estabilizador s* para b0=60%, r=5%, g=2,5% e deficit s=-1%."""
    b0 = 60.0
    r = 0.05
    g = 0.025
    s_deficit = -1.0

    snowball = (r - g) / (1.0 + g)
    s_star = snowball * b0
    delta_b1 = s_star - s_deficit
    b1 = b0 + delta_b1

    assert np.isclose(snowball, 0.025 / 1.025)
    assert np.isclose(s_star, 1.4634146341463414)
    assert np.isclose(delta_b1, 2.4634146341463414)
    assert np.isclose(b1, 62.46341463414634)
    assert np.isclose(b1, simulate_debt_path(b0, r, g, s_deficit, 1)[1])

    return {
        "snowball_pct": snowball * 100.0,
        "s_star": s_star,
        "delta_b1": delta_b1,
        "b1": b1,
    }


def ex_15_3() -> Dict[str, float]:
    """Exercicio 2 (fading): Expansao vs. Recessao com b0=65% e r=6% em 2 anos."""
    b0 = 65.0
    r = 0.06

    # Cenario A (expansao): g = +3,0%, s = +2,0%
    g_a = 0.03
    s_a = 2.0
    s_star_a = ((r - g_a) / (1.0 + g_a)) * b0
    path_a = simulate_debt_path(b0, r, g_a, s_a, 2)
    delta_b1_a = path_a[1] - b0
    delta_2y_a = path_a[2] - b0

    # Cenario B (recessao, inspirado no preset Crise Fiscal): g = -1,5%, s = -2,2%
    g_b = -0.015
    s_b = -2.2
    s_star_b = ((r - g_b) / (1.0 + g_b)) * b0
    path_b = simulate_debt_path(b0, r, g_b, s_b, 2)
    delta_b1_b = path_b[1] - b0
    delta_2y_b = path_b[2] - b0

    gap_2y = path_b[2] - path_a[2]

    assert np.isclose(s_star_a, (0.03 / 1.03) * 65.0)
    assert np.isclose(delta_b1_a, s_star_a - s_a)
    assert np.isclose(path_a[1], 64.89320388349515)
    assert np.isclose(path_a[2], 64.78329720049016)

    assert np.isclose(s_star_b, (0.075 / 0.985) * 65.0)
    assert np.isclose(delta_b1_b, s_star_b - s_b)
    assert np.isclose(path_b[1], 72.1492385786802)
    assert np.isclose(path_b[2], 79.8428354247726)
    assert np.isclose(gap_2y, path_b[2] - path_a[2])

    return {
        "s_star_a": s_star_a,
        "delta_b1_a": delta_b1_a,
        "b1_a": path_a[1],
        "b2_a": path_a[2],
        "delta_2y_a": delta_2y_a,
        "s_star_b": s_star_b,
        "delta_b1_b": delta_b1_b,
        "b1_b": path_b[1],
        "b2_b": path_b[2],
        "delta_2y_b": delta_2y_b,
        "gap_2y": gap_2y,
    }


def ex_15_4() -> Dict[str, float]:
    """Exercicio 4 (proof): Solucao fechada de b_t = alpha * b_{t-1} - s e estado estacionario."""
    # Verifica a solucao fechada:
    # b_t = alpha^t * (b0 - b_bar) + b_bar, onde alpha = (1+r)/(1+g) e b_bar = s / (alpha - 1) = s * (1+g)/(r-g)
    # Caso 1: r > g (alpha > 1) -> b_bar e ponto fixo instavel (b0 < b_bar cai; b0 > b_bar explode)
    r1, g1, s1 = 0.06, 0.02, 3.0
    alpha1 = (1.0 + r1) / (1.0 + g1)
    b_bar1 = s1 * (1.0 + g1) / (r1 - g1)  # 3 * 1.02 / 0.04 = 76.5%
    assert np.isclose(b_bar1, 76.5)

    # Teste numerico de convergencia/divergencia em t=10 para b0 = 80 > b_bar1 e b0 = 70 < b_bar1
    for b0_test in (70.0, 76.5, 80.0):
        path = simulate_debt_path(b0_test, r1, g1, s1, 10)
        closed_10 = (alpha1 ** 10) * (b0_test - b_bar1) + b_bar1
        assert np.isclose(path[10], closed_10)

    # Caso 2: r < g (0 < alpha < 1) -> b_bar e estavel globalmente mesmo com deficit primario (s < 0)!
    # Exemplo: r = 2%, g = 4%, s = -1,0% (deficit de 1% do PIB) -> b_bar = (-1.0) * 1.04 / (-0.02) = 52.0%
    r2, g2, s2 = 0.02, 0.04, -1.0
    alpha2 = (1.0 + r2) / (1.0 + g2)
    b_bar2 = s2 * (1.0 + g2) / (r2 - g2)
    assert alpha2 < 1.0
    assert np.isclose(b_bar2, 52.0)

    path_conv = simulate_debt_path(76.0, r2, g2, s2, 50)
    closed_50 = (alpha2 ** 50) * (76.0 - b_bar2) + b_bar2
    assert np.isclose(path_conv[50], closed_50)
    assert abs(path_conv[50] - b_bar2) < abs(76.0 - b_bar2)

    return {
        "alpha1": alpha1,
        "b_bar1_unstable": b_bar1,
        "b10_from_80": (alpha1 ** 10) * (80.0 - b_bar1) + b_bar1,
        "b10_from_70": (alpha1 ** 10) * (70.0 - b_bar1) + b_bar1,
        "alpha2": alpha2,
        "b_bar2_stable": b_bar2,
        "b50_from_76": path_conv[50],
    }


def main() -> None:
    results = {
        "ex_15_1": ex_15_1(),
        "ex_15_2": ex_15_2(),
        "ex_15_3": ex_15_3(),
        "ex_15_4": ex_15_4(),
    }
    for name, payload in results.items():
        print(f"[OK] {name}:")
        for key, val in payload.items():
            print(f"     {key} = {val:.6f}")


if __name__ == "__main__":
    main()
