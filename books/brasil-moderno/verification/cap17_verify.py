#!/usr/bin/env python3
"""Verificacao computacional dos modelos, exemplos e exercicios do Capitulo 17.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - ex_17_1: Exemplo 17.1 — Subsidio crediticio implicito do Tesouro ao BNDES (Selic vs. TJLP)
  - ex_17_2: Exercicio 1 (warmup) — Subsidio implicito anual em R$ bilhoes e % do PIB
  - ex_17_3: Exercicio 2 (fading) — Represamento de precos administrados e repique no IPCA
  - ex_17_4: Exercicio 3 (application) — Desoneracao tributaria e propensao a investir
  - ex_17_5: Exercicio 5 (interleaved) — Salto da DBGG de 51,5% (2013) para 57,2% (2014)
"""

from typing import Dict
import numpy as np


def bndes_implicit_subsidy(
    selic_pct: float,
    tjlp_pct: float,
    stock_brl_bi: float,
    gdp_brl_bi: float,
) -> Dict[str, float]:
    """Calcula subsidio implicito = (Selic - TJLP) * E em R$ bilhoes e % do PIB."""
    spread_pp = selic_pct - tjlp_pct
    subsidy_brl_bi = (spread_pp / 100.0) * stock_brl_bi
    stock_pct_gdp = (stock_brl_bi / gdp_brl_bi) * 100.0
    subsidy_pct_gdp = (subsidy_brl_bi / gdp_brl_bi) * 100.0
    return {
        "spread_pp": float(spread_pp),
        "subsidy_brl_bi": float(subsidy_brl_bi),
        "stock_pct_gdp": float(stock_pct_gdp),
        "subsidy_pct_gdp": float(subsidy_pct_gdp),
    }


def ex_17_1() -> Dict[str, float]:
    """Exemplo 17.1: Subsidio implicito do Tesouro ao BNDES sob dois patamares da Selic."""
    e_stock = 400.0   # R$ 400 bilhoes
    gdp = 5000.0      # R$ 5.000 bilhoes (E = 8,0% do PIB)

    # Cenario 1: juros mais baixos (Selic 8,5%, TJLP 5,0%)
    low = bndes_implicit_subsidy(8.5, 5.0, e_stock, gdp)
    assert np.isclose(low["stock_pct_gdp"], 8.0)
    assert np.isclose(low["spread_pp"], 3.5)
    assert np.isclose(low["subsidy_brl_bi"], 14.0)
    assert np.isclose(low["subsidy_pct_gdp"], 0.28)

    # Cenario 2: juros elevados (Selic 13,5%, TJLP 6,0%)
    high = bndes_implicit_subsidy(13.5, 6.0, e_stock, gdp)
    assert np.isclose(high["spread_pp"], 7.5)
    assert np.isclose(high["subsidy_brl_bi"], 30.0)
    assert np.isclose(high["subsidy_pct_gdp"], 0.60)

    # Passo faded: custo acumulado em 5 anos sob o diferencial alto (7,5 p.p.)
    cum_5y_brl_bi = 5.0 * high["subsidy_brl_bi"]
    cum_5y_pct_gdp = 5.0 * high["subsidy_pct_gdp"]
    assert np.isclose(cum_5y_brl_bi, 150.0)
    assert np.isclose(cum_5y_pct_gdp, 3.0)

    return {
        "spread_low_pp": low["spread_pp"],
        "subsidy_low_bi": low["subsidy_brl_bi"],
        "subsidy_low_pct_gdp": low["subsidy_pct_gdp"],
        "spread_high_pp": high["spread_pp"],
        "subsidy_high_bi": high["subsidy_brl_bi"],
        "subsidy_high_pct_gdp": high["subsidy_pct_gdp"],
        "cum_5y_bi": cum_5y_brl_bi,
        "cum_5y_pct_gdp": cum_5y_pct_gdp,
    }


def ex_17_2() -> Dict[str, float]:
    """Exercicio 1 (warmup): Subsidio implicito para Selic=11,0%, TJLP=5,0%, E=R$ 450 bi, PIB=R$ 5.500 bi."""
    res = bndes_implicit_subsidy(11.0, 5.0, 450.0, 5500.0)
    # Se a TJLP fosse elevada em 2,0 p.p. (para 7,0%), quanto cairia o subsidio?
    res_adj = bndes_implicit_subsidy(11.0, 7.0, 450.0, 5500.0)
    savings_bi = res["subsidy_brl_bi"] - res_adj["subsidy_brl_bi"]
    savings_pct_gdp = res["subsidy_pct_gdp"] - res_adj["subsidy_pct_gdp"]

    assert np.isclose(res["spread_pp"], 6.0)
    assert np.isclose(res["subsidy_brl_bi"], 27.0)
    assert np.isclose(res["stock_pct_gdp"], 8.181818181818182)
    assert np.isclose(res["subsidy_pct_gdp"], 0.4909090909090909)
    assert np.isclose(savings_bi, 9.0)
    assert np.isclose(savings_pct_gdp, 0.16363636363636364)

    return {
        "subsidy_bi": res["subsidy_brl_bi"],
        "stock_pct_gdp": res["stock_pct_gdp"],
        "subsidy_pct_gdp": res["subsidy_pct_gdp"],
        "savings_bi": savings_bi,
        "savings_pct_gdp": savings_pct_gdp,
    }


def ex_17_3() -> Dict[str, float]:
    """Exercicio 2 (fading): Represamento de precos administrados (peso 25%) e realinhamento no ano 2."""
    w_adm = 0.25
    w_free = 0.75

    # Ano 1: livres sobem 7,2%, administrados ficam congelados em 0,0%
    pi_free_1 = 0.072
    pi_adm_1 = 0.000
    ipca_1 = w_free * pi_free_1 + w_adm * pi_adm_1
    assert np.isclose(ipca_1, 0.054)  # 5,40% (abaixo de um teto de 6,5%!)

    # Defasagem real acumulada nos administrados em relacao aos livres: 7,2%
    # Ano 2: inflacao corrente de 6,0% nos livres; administrados recompoem a defasagem de 7,2%
    # composta com os 6,0% do ano 2: (1,072 * 1,060) - 1 = 13,632%
    pi_free_2 = 0.060
    pi_adm_2 = (1.0 + pi_free_1) * (1.0 + pi_free_2) - 1.0
    ipca_2 = w_free * pi_free_2 + w_adm * pi_adm_2

    # Inflacao acumulada nos dois anos com represamento vs. sem represamento (7,2% no ano 1 e 6,0% no ano 2)
    cum_with_freeze = (1.0 + ipca_1) * (1.0 + ipca_2) - 1.0
    cum_no_freeze = (1.0 + pi_free_1) * (1.0 + pi_free_2) - 1.0

    assert np.isclose(pi_adm_2, 0.13632)
    assert np.isclose(ipca_2, 0.07908)
    assert np.isclose(cum_with_freeze, 0.13735032)
    assert np.isclose(cum_no_freeze, 0.13632)

    return {
        "ipca_1_pct": ipca_1 * 100.0,
        "pi_adm_2_pct": pi_adm_2 * 100.0,
        "ipca_2_pct": ipca_2 * 100.0,
        "cum_with_freeze_pct": cum_with_freeze * 100.0,
        "cum_no_freeze_pct": cum_no_freeze * 100.0,
    }


def ex_17_4() -> Dict[str, float]:
    """Exercicio 3 (application): Desoneracao de 0,5% do PIB com dois regimes de propensao a investir."""
    tax_cut = 0.50          # 0,50% do PIB
    # Cenario esperado: 80% vira investimento adicional com multiplicador de 1,4 sobre o PIB
    prop_high = 0.80
    mult = 1.40
    tau = 0.32              # retorno tributario marginal de 32% sobre o PIB adicional

    dy_high = tax_cut * prop_high * mult
    net_fiscal_high = -tax_cut + tau * dy_high

    # Cenario observado em alta incerteza: apenas 20% vira investimento (80% recompoe margem/caixa)
    prop_low = 0.20
    dy_low = tax_cut * prop_low * mult
    net_fiscal_low = -tax_cut + tau * dy_low

    assert np.isclose(dy_high, 0.56)
    assert np.isclose(net_fiscal_high, -0.3208)
    assert np.isclose(dy_low, 0.14)
    assert np.isclose(net_fiscal_low, -0.4552)

    return {
        "dy_high_pct_gdp": dy_high,
        "net_fiscal_high_pct_gdp": net_fiscal_high,
        "dy_low_pct_gdp": dy_low,
        "net_fiscal_low_pct_gdp": net_fiscal_low,
    }


def ex_17_5() -> Dict[str, float]:
    """Exercicio 5 (interleaved): Dinamica da DBGG em 2014 (51,5% -> 57,2%, BCB)."""
    dbgg_2013 = 51.5
    dbgg_2014 = 57.2
    observed_jump = dbgg_2014 - dbgg_2013
    g_2014 = 0.005  # PIB +0,5% em 2014 (IBGE)
    r_2014 = 0.050  # juro real ilustrativo de 5,0%
    s_2014 = -0.60  # deficit primario ilustrativo de -0,6% do PIB

    snowball_2014 = ((r_2014 - g_2014) / (1.0 + g_2014)) * dbgg_2013
    delta_b_formula = snowball_2014 - s_2014
    # A diferenca (ajuste patrimonial/emissoes ao BNDES) explica o restante do salto observado!
    stock_flow_adj = observed_jump - delta_b_formula

    assert np.isclose(observed_jump, 5.7)
    assert np.isclose(snowball_2014, 2.3059701492537314)
    assert np.isclose(delta_b_formula, 2.9059701492537314)
    assert np.isclose(stock_flow_adj, 2.7940298507462686)

    return {
        "observed_jump_pp": observed_jump,
        "snowball_2014_pp": snowball_2014,
        "delta_b_formula_pp": delta_b_formula,
        "stock_flow_adj_pp": stock_flow_adj,
    }


def main() -> None:
    results = {
        "ex_17_1": ex_17_1(),
        "ex_17_2": ex_17_2(),
        "ex_17_3": ex_17_3(),
        "ex_17_4": ex_17_4(),
        "ex_17_5": ex_17_5(),
    }
    for name, payload in results.items():
        print(f"[OK] {name}:")
        for key, val in payload.items():
            print(f"     {key} = {val:.6f}")


if __name__ == "__main__":
    main()
