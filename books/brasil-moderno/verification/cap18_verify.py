#!/usr/bin/env python3
"""Verificacao computacional dos modelos, graficos, exemplos e exercicios do Capitulo 18.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - chart_pib_dbgg: Series oficiais do PIB real (2011-2024, IBGE) e DBGG (2013-2024, BCB)
  - ex_18_1: Exemplo 18.1 — Queda acumulada 2015-2016, decomposicao da DBGG e tempo de recuperacao
  - ex_18_2: Exercicio 1 (warmup) — Variacoes acumuladas do PIB em 2011-2014, 2015-2016 e 2017-2019
  - ex_18_3: Exercicio 2 (fading) — Compressao das despesas discricionarias sob a EC 95/2016
  - ex_18_4: Exercicio 3 (application) — Transicao TJLP -> TLP e economia de subsidio implicito
"""

from typing import Dict, List
import numpy as np


def compound_growth(rates_pct: List[float]) -> float:
    """Retorna crescimento acumulado em % a partir de uma lista de taxas anuais em %."""
    factor = 1.0
    for rate in rates_pct:
        factor *= 1.0 + rate / 100.0
    return float((factor - 1.0) * 100.0)


def chart_pib_dbgg() -> Dict[str, float]:
    """Valida as series oficiais do grafico cap18-chart-pib-dbgg e da tabela DBGG."""
    pib_labels: List[str] = [
        "2011", "2012", "2013", "2014", "2015", "2016", "2017",
        "2018", "2019", "2020", "2021", "2022", "2023", "2024",
    ]
    pib_values: List[float] = [
        4.0, 1.9, 3.0, 0.5, -3.5, -3.3, 1.3,
        1.8, 1.2, -3.3, 4.6, 3.0, 3.2, 3.4,
    ]
    dbgg_2013_2024: List[float] = [
        51.5, 57.2, 65.5, 69.5, 74.0, 76.7,
        75.8, 87.6, 80.3, 73.5, 74.3, 76.1,
    ]
    assert len(pib_labels) == len(pib_values) == 14
    assert len(dbgg_2013_2024) == 12
    assert dbgg_2013_2024[0] == 51.5
    assert dbgg_2013_2024[3] == 69.5
    assert dbgg_2013_2024[5] == 76.7
    assert max(dbgg_2013_2024) == 87.6

    jump_2013_2016 = 69.5 - 51.5
    jump_2013_2018 = 76.7 - 51.5
    assert np.isclose(jump_2013_2016, 18.0)
    assert np.isclose(jump_2013_2018, 25.2)

    return {
        "dbgg_jump_2013_2016_pp": jump_2013_2016,
        "dbgg_jump_2013_2018_pp": jump_2013_2018,
        "dbgg_peak_2020_pct": max(dbgg_2013_2024),
    }


def ex_18_1() -> Dict[str, float]:
    """Exemplo 18.1: Queda do PIB 2015-2016, salto da DBGG (cap15) e tempo de recuperacao."""
    # Passo 1: contracao acumulada do PIB real em 2015 (-3,5%) e 2016 (-3,3%)
    recession_pct = compound_growth([-3.5, -3.3])
    recession_factor = 0.965 * 0.967
    assert np.isclose(recession_factor, 0.933155)
    assert np.isclose(recession_pct, -6.6845)

    # Passo 2: decomposicao estilizada do salto da DBGG de 2013 (51,5%) a 2016 via eq. de cap15
    # Parametros: b_2013 = 51,5%, r = 5,5% a.a., g_t oficiais (+0,5%, -3,5%, -3,3%),
    # deficits primarios ilustrativos s_t = (-0,6%, -1,9%, -2,5% do PIB)
    b = 51.5
    r = 0.055
    years_params = [
        (0.005, -0.6),
        (-0.035, -1.9),
        (-0.033, -2.5),
    ]
    total_snowball = 0.0
    total_primary = 0.0
    path = [b]
    for g_t, s_t in years_params:
        snowball_t = ((r - g_t) / (1.0 + g_t)) * b
        total_snowball += snowball_t
        total_primary += -s_t
        b = b + snowball_t - s_t
        path.append(b)

    total_jump_sim = path[-1] - path[0]
    assert np.isclose(path[1], 54.66218905472637)
    assert np.isclose(path[2], 61.66021704946894)
    assert np.isclose(path[3], 69.77148809098541)
    assert np.isclose(total_snowball, 13.271488090985408)
    assert np.isclose(total_primary, 5.0)
    assert np.isclose(total_jump_sim, 18.271488090985408)

    # Passo 3 (faded): quantos anos a +1,5% a.a. para voltar ao PIB de 2014?
    years_to_recover = float(np.log(1.0 / recession_factor) / np.log(1.015))
    recovery_2017_2019_pct = compound_growth([1.3, 1.8, 1.2])
    level_2019_vs_2014_pct = (recession_factor * (1.0 + recovery_2017_2019_pct / 100.0) - 1.0) * 100.0

    assert np.isclose(years_to_recover, 4.646770221270352)
    assert np.isclose(recovery_2017_2019_pct, 4.3608808)
    assert np.isclose(level_2019_vs_2014_pct, -2.6151222770760096)

    return {
        "recession_2015_2016_pct": recession_pct,
        "b_2014_sim": path[1],
        "b_2015_sim": path[2],
        "b_2016_sim": path[3],
        "total_snowball_pp": total_snowball,
        "total_primary_pp": total_primary,
        "total_jump_sim_pp": total_jump_sim,
        "years_to_recover_at_1_5pct": years_to_recover,
        "recovery_2017_2019_pct": recovery_2017_2019_pct,
        "level_2019_vs_2014_pct": level_2019_vs_2014_pct,
    }


def ex_18_2() -> Dict[str, float]:
    """Exercicio 1 (warmup): Crescimento composto em 2011-2014, 2015-2016 e 2017-2019."""
    g_2011_2014 = compound_growth([4.0, 1.9, 3.0, 0.5])
    g_2015_2016 = compound_growth([-3.5, -3.3])
    g_2017_2019 = compound_growth([1.3, 1.8, 1.2])
    level_2019_vs_2014 = ((1.0 + g_2015_2016 / 100.0) * (1.0 + g_2017_2019 / 100.0) - 1.0) * 100.0

    assert np.isclose(g_2011_2014, 9.7010564)
    assert np.isclose(g_2015_2016, -6.6845)
    assert np.isclose(g_2017_2019, 4.3608808)
    assert np.isclose(level_2019_vs_2014, -2.6151222770760096)

    return {
        "g_2011_2014_pct": g_2011_2014,
        "g_2015_2016_pct": g_2015_2016,
        "g_2017_2019_pct": g_2017_2019,
        "level_2019_vs_2014_pct": level_2019_vs_2014,
    }


def ex_18_3() -> Dict[str, float]:
    """Exercicio 2 (fading): Compressao de despesas discricionarias sob teto real zero (EC 95)."""
    g_cap = 100.0
    o_0 = 85.0
    d_0 = g_cap - o_0
    r_obrig = 0.03  # despesas obrigatorias crescem 3,0% ao ano acima da inflacao

    o_1 = o_0 * (1.0 + r_obrig) ** 1
    d_1 = g_cap - o_1
    o_3 = o_0 * (1.0 + r_obrig) ** 3
    d_3 = g_cap - o_3
    o_5 = o_0 * (1.0 + r_obrig) ** 5
    d_5 = g_cap - o_5
    drop_d_5_pct = (d_5 / d_0 - 1.0) * 100.0

    # Ano t* em que D_t zera completamente (O_t = 100)
    t_zero = float(np.log(g_cap / o_0) / np.log(1.0 + r_obrig))

    assert np.isclose(o_1, 87.55)
    assert np.isclose(d_1, 12.45)
    assert np.isclose(o_3, 92.881795)
    assert np.isclose(d_3, 7.118205)
    assert np.isclose(o_5, 98.5382963155)
    assert np.isclose(d_5, 1.4617036845)
    assert np.isclose(drop_d_5_pct, -90.25530877)
    assert np.isclose(t_zero, 5.498156798429307)

    return {
        "o_1": o_1,
        "d_1": d_1,
        "o_3": o_3,
        "d_3": d_3,
        "o_5": o_5,
        "d_5": d_5,
        "drop_d_5_pct": drop_d_5_pct,
        "t_zero_years": t_zero,
    }


def ex_18_4() -> Dict[str, float]:
    """Exercicio 3 (application): Transicao TJLP -> TLP e reducao do subsidio implicito."""
    # Antes da TLP: E = 8,0% do PIB, diferencial Selic - TJLP = 7,0 p.p.
    sub_before_pct_gdp = 0.07 * 8.0
    # Apos transicao gradual: estoque legado subsidiado cai para E = 2,0% do PIB com diferencial de 1,0 p.p.
    sub_after_pct_gdp = 0.01 * 2.0
    annual_saving_pct_gdp = sub_before_pct_gdp - sub_after_pct_gdp

    assert np.isclose(sub_before_pct_gdp, 0.56)
    assert np.isclose(sub_after_pct_gdp, 0.02)
    assert np.isclose(annual_saving_pct_gdp, 0.54)

    return {
        "sub_before_pct_gdp": sub_before_pct_gdp,
        "sub_after_pct_gdp": sub_after_pct_gdp,
        "annual_saving_pct_gdp": annual_saving_pct_gdp,
    }


def main() -> None:
    results = {
        "chart_pib_dbgg": chart_pib_dbgg(),
        "ex_18_1": ex_18_1(),
        "ex_18_2": ex_18_2(),
        "ex_18_3": ex_18_3(),
        "ex_18_4": ex_18_4(),
    }
    for name, payload in results.items():
        print(f"[OK] {name}:")
        for key, val in payload.items():
            print(f"     {key} = {val:.6f}")


if __name__ == "__main__":
    main()
