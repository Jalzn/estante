"""Verificacao computacional dos exemplos e exercicios do Capitulo 07.

Capitulo 07: Estrangulamento externo, aceleracao inflacionaria, Reformas de Base
e a ruptura de 1964.
Compativel com Python 3.9+ e NumPy 2.0+.
"""

from typing import Dict, List, Tuple
import math
import numpy as np


def inflation_tax(pi: float, m_gdp: float) -> float:
    """Calcula a receita do imposto inflacionario (% do PIB) no modelo discreto.

    tau_inf = (pi / (1 + pi)) * m_gdp
    onde pi e a taxa de inflacao anual (em decimal) e m_gdp e a base monetaria/PIB (%).
    """
    return (pi / (1.0 + pi)) * m_gdp


def required_inflation(target_tax: float, m_gdp: float) -> float:
    """Resolve (pi / (1 + pi)) * m_gdp = target_tax para pi (em decimal)."""
    ratio = target_tax / m_gdp
    assert 0.0 <= ratio < 1.0, "Receita alvo excede a base monetaria real disponivel."
    return ratio / (1.0 - ratio)


def ex_7_1() -> Dict[str, float]:
    """Exemplo 7.1: Encolhimento da base monetaria, salto inflacionario e restricao externa."""
    # Parte monetaria
    pi_1 = 0.35
    m_1 = 14.0  # % do PIB
    tau_1 = inflation_tax(pi_1, m_1)

    target_d = 3.6  # % do PIB de deficit financiado por emissao
    m_2 = 8.0       # % do PIB apos fuga da moeda
    pi_2 = required_inflation(target_d, m_2)
    tau_2_check = inflation_tax(pi_2, m_2)

    # Parte externa
    exports_usd_bi = 1.40
    debt_service_usd_bi = 0.56
    debt_service_ratio_pct = (debt_service_usd_bi / exports_usd_bi) * 100.0
    remaining_for_imports = exports_usd_bi - debt_service_usd_bi

    assert math.isclose(tau_1, 3.6296296296296298, abs_tol=1e-6)
    assert math.isclose(pi_2, 0.8181818181818182, abs_tol=1e-6)
    assert math.isclose(tau_2_check, target_d, abs_tol=1e-9)
    assert math.isclose(debt_service_ratio_pct, 40.0, abs_tol=1e-9)
    assert math.isclose(remaining_for_imports, 0.84, abs_tol=1e-9)

    return {
        "tau_1_pct_gdp": round(tau_1, 2),
        "pi_2_pct": round(pi_2 * 100.0, 2),
        "debt_service_ratio_pct": round(debt_service_ratio_pct, 2),
        "remaining_for_imports_usd_bi": round(remaining_for_imports, 2),
    }


def ex_7_2_warmup() -> Dict[str, float]:
    """Exercicio 1 (warmup): Comparacao da receita do imposto inflacionario em dois patamares."""
    tau_a = inflation_tax(0.50, 11.0)
    tau_b = inflation_tax(0.90, 7.5)
    diff_pp = tau_b - tau_a

    assert math.isclose(tau_a, 3.6666666666666665, abs_tol=1e-6)
    assert math.isclose(tau_b, 3.5526315789473686, abs_tol=1e-6)
    assert math.isclose(diff_pp, -0.114035087719298, abs_tol=1e-6)

    return {
        "tau_a_pct_gdp": round(tau_a, 2),
        "tau_b_pct_gdp": round(tau_b, 2),
        "diff_pp": round(diff_pp, 2),
    }


def ex_7_3_fading() -> Dict[str, object]:
    """Exercicio 2 (fading): Curva de Laffer do imposto inflacionario com m(pi) = m0 * exp(-alpha * pi)."""
    m0 = 16.0
    alpha = 0.8
    pi_values = [0.20, 0.50, 1.00, 1.50]

    points: List[Tuple[float, float, float]] = []
    for pi in pi_values:
        m_val = float(m0 * np.exp(-alpha * pi))
        tau_val = inflation_tax(pi, m_val)
        points.append((round(pi * 100.0, 1), round(m_val, 2), round(tau_val, 2)))

    # Verificacao do maximo teorico de tau(pi) = (pi/(1+pi)) * m0 * exp(-alpha*pi)
    # Derivada zero: 1 / (pi * (1 + pi)) = alpha => alpha * pi^2 + alpha * pi - 1 = 0
    pi_star = (-alpha + math.sqrt(alpha * alpha + 4.0 * alpha)) / (2.0 * alpha)
    m_star = float(m0 * np.exp(-alpha * pi_star))
    tau_star = inflation_tax(pi_star, m_star)

    # Conferencia dos valores nos 4 pontos discretos
    assert math.isclose(points[0][1], 13.63, abs_tol=0.01)
    assert math.isclose(points[0][2], 2.27, abs_tol=0.01)
    assert math.isclose(points[1][1], 10.73, abs_tol=0.01)
    assert math.isclose(points[1][2], 3.58, abs_tol=0.01)
    assert math.isclose(points[2][1], 7.19, abs_tol=0.01)
    assert math.isclose(points[2][2], 3.59, abs_tol=0.01)
    assert math.isclose(points[3][1], 4.82, abs_tol=0.01)
    assert math.isclose(points[3][2], 2.89, abs_tol=0.01)

    # Conferencia do maximo analitico
    assert math.isclose(pi_star, 0.724744871391589, abs_tol=1e-6)
    assert math.isclose(m_star, 8.960202481619296, abs_tol=1e-6)
    assert math.isclose(tau_star, 3.765113845472277, abs_tol=1e-6)

    # Checagem numerica em grade fina com NumPy
    grid = np.linspace(0.01, 2.5, 25000)
    tau_grid = (grid / (1.0 + grid)) * m0 * np.exp(-alpha * grid)
    idx_max = int(np.argmax(tau_grid))
    assert math.isclose(float(grid[idx_max]), pi_star, abs_tol=1e-3)
    assert math.isclose(float(tau_grid[idx_max]), tau_star, abs_tol=1e-4)

    return {
        "points": points,
        "pi_star_pct": round(pi_star * 100.0, 2),
        "m_star_pct_gdp": round(m_star, 2),
        "tau_star_pct_gdp": round(tau_star, 2),
    }


def main() -> None:
    r1 = ex_7_1()
    r2 = ex_7_2_warmup()
    r3 = ex_7_3_fading()

    print("cap07_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO")
    print("  ex_7_1:", r1)
    print("  ex_7_2_warmup:", r2)
    print("  ex_7_3_fading:", r3)


if __name__ == "__main__":
    main()
