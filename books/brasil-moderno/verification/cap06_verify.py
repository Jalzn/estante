"""Verificacao computacional dos exemplos e exercicios do Capitulo 06.

Capitulo 06: Democracia de 1945-1964, Plano de Metas de JK e o tripe industrial.
Compativel com Python 3.9+ e NumPy 2.0+.
"""

from typing import Dict
import math
import numpy as np


def ex_6_1() -> Dict[str, float]:
    """Exemplo 6.1: Decomposicao do financiamento do investimento e hiato externo."""
    i_gdp = 19.0
    t_gdp = 16.0
    g_gdp = 18.5
    x_gdp = 6.5
    m_gdp = 8.5
    rl_ext_gdp = 0.8
    ide_gdp = 1.6

    s_gov = t_gdp - g_gdp
    trade_deficit = m_gdp - x_gdp
    s_ext = trade_deficit + rl_ext_gdp
    s_priv = i_gdp - s_gov - s_ext
    # Com variacao de reservas delta_R = 0:
    # delta_R = (X - M - RL_ext) + IDE + delta_D_ext = -S_ext + IDE + delta_D_ext = 0
    delta_d_ext = s_ext - ide_gdp

    assert math.isclose(s_gov, -2.5, abs_tol=1e-9)
    assert math.isclose(trade_deficit, 2.0, abs_tol=1e-9)
    assert math.isclose(s_ext, 2.8, abs_tol=1e-9)
    assert math.isclose(s_priv, 18.7, abs_tol=1e-9)
    assert math.isclose(s_priv + s_gov + s_ext, i_gdp, abs_tol=1e-9)
    assert math.isclose(delta_d_ext, 1.2, abs_tol=1e-9)
    assert math.isclose((x_gdp - m_gdp - rl_ext_gdp) + ide_gdp + delta_d_ext, 0.0, abs_tol=1e-9)

    return {
        "s_gov": s_gov,
        "s_ext": s_ext,
        "s_priv": s_priv,
        "delta_d_ext": delta_d_ext,
    }


def ex_6_2_warmup() -> Dict[str, float]:
    """Exercicio 1 (warmup): Decomposicao alternativa do financiamento do investimento."""
    i_gdp = 17.5
    t_gdp = 15.0
    g_gdp = 16.8
    x_gdp = 7.2
    m_gdp = 8.4
    rl_ext_gdp = 0.6

    s_gov = t_gdp - g_gdp
    s_ext = (m_gdp - x_gdp) + rl_ext_gdp
    s_priv = i_gdp - s_gov - s_ext

    assert math.isclose(s_gov, -1.8, abs_tol=1e-9)
    assert math.isclose(s_ext, 1.8, abs_tol=1e-9)
    assert math.isclose(s_priv, 17.5, abs_tol=1e-9)
    assert math.isclose(s_priv + s_gov + s_ext, i_gdp, abs_tol=1e-9)

    return {
        "s_gov": s_gov,
        "s_ext": s_ext,
        "s_priv": s_priv,
    }


def ex_6_3_fading() -> Dict[str, float]:
    """Exercicio 2 (fading): Custo relativo sob Instrucao 113 vs. leilao da Instrucao 70."""
    machine_usd = 100000.0
    rate_auction = 120.0   # Cr$/US$ em leilao de categoria intermediaria/geral
    rate_official = 50.0   # Cr$/US$ equivalente para registro sem cobertura cambial

    cost_domestic_firm = machine_usd * rate_auction
    cost_foreign_firm = machine_usd * rate_official
    absolute_diff = cost_domestic_firm - cost_foreign_firm
    discount_pct = (1.0 - cost_foreign_firm / cost_domestic_firm) * 100.0
    premium_ratio = cost_domestic_firm / cost_foreign_firm

    assert math.isclose(cost_domestic_firm, 12000000.0, abs_tol=1e-6)
    assert math.isclose(cost_foreign_firm, 5000000.0, abs_tol=1e-6)
    assert math.isclose(absolute_diff, 7000000.0, abs_tol=1e-6)
    assert math.isclose(discount_pct, 58.333333333333336, abs_tol=1e-6)
    assert math.isclose(premium_ratio, 2.4, abs_tol=1e-9)

    return {
        "cost_domestic_firm": cost_domestic_firm,
        "cost_foreign_firm": cost_foreign_firm,
        "absolute_diff": absolute_diff,
        "discount_pct": round(discount_pct, 2),
        "premium_ratio": premium_ratio,
    }


def ex_6_4_application() -> Dict[str, float]:
    """Exercicio 3 (application): Choque externo de 20% nas exportacoes com importacoes rigidas."""
    x_initial = 6.5
    shock_pct = 0.20
    x_new = x_initial * (1.0 - shock_pct)
    m_gdp = 8.5
    rl_ext_gdp = 0.8
    ide_gdp = 1.6
    d_ext_initial = 1.2

    s_ext_new = (m_gdp - x_new) + rl_ext_gdp
    d_ext_needed = s_ext_new - ide_gdp
    additional_gap = d_ext_needed - d_ext_initial
    # Se nao houver novo credito alem de 1.2% do PIB, variacao de reservas:
    delta_r_no_extra_debt = (x_new - m_gdp - rl_ext_gdp) + ide_gdp + d_ext_initial

    assert math.isclose(x_new, 5.2, abs_tol=1e-9)
    assert math.isclose(s_ext_new, 4.1, abs_tol=1e-9)
    assert math.isclose(d_ext_needed, 2.5, abs_tol=1e-9)
    assert math.isclose(additional_gap, 1.3, abs_tol=1e-9)
    assert math.isclose(delta_r_no_extra_debt, -1.3, abs_tol=1e-9)

    return {
        "x_new": x_new,
        "s_ext_new": s_ext_new,
        "d_ext_needed": d_ext_needed,
        "additional_gap": additional_gap,
        "delta_r_no_extra_debt": delta_r_no_extra_debt,
    }


def verify_jk_growth_sanity() -> float:
    """Checagem auxiliar de crescimento composto para 5 anos a 8,1% ao ano."""
    annual_rate = 0.081
    years = 5
    cumulative_factor = float(np.power(1.0 + annual_rate, years))
    cumulative_pct = (cumulative_factor - 1.0) * 100.0
    assert 47.0 < cumulative_pct < 48.0
    return round(cumulative_pct, 2)


def main() -> None:
    r1 = ex_6_1()
    r2 = ex_6_2_warmup()
    r3 = ex_6_3_fading()
    r4 = ex_6_4_application()
    cum_5y = verify_jk_growth_sanity()

    print("cap06_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO")
    print("  ex_6_1:", r1)
    print("  ex_6_2_warmup:", r2)
    print("  ex_6_3_fading:", r3)
    print("  ex_6_4_application:", r4)
    print("  crescimento composto 5 anos a 8,1% a.a. (%):", cum_5y)


if __name__ == "__main__":
    main()
