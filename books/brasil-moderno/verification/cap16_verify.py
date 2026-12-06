#!/usr/bin/env python3
"""Verificacao computacional dos modelos, graficos, exemplos e exercicios do Capitulo 16.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - chart_gini: Serie oficial da PNAD Continua (2012-2024, IBGE) e PNAD antiga (2003-2014, IPEA/IBGE)
  - ex_16_1: Exemplo 16.1 — Termos de troca e Renda Interna Bruta ajustada (boom e reversao)
  - ex_16_2: Exercicio 1 (warmup) — Variacoes do coeficiente de Gini (PNAD e PNAD Continua)
  - ex_16_3: Exercicio 2 (fading) — Decomposicao de Solow e desaceleracao demografica
  - ex_16_4: Exercicio 3 (application) — Choque assimetrico de termos de troca e risco fiscal
"""

from typing import Dict, List
import numpy as np


def terms_of_trade_rib(
    y_real: float,
    x_real: float,
    px: float,
    pm: float,
) -> Dict[str, float]:
    """Calcula termos de troca (TT = px / pm), efeito termos de troca e Renda Interna Bruta."""
    tt = px / pm
    tot_effect = x_real * (tt - 1.0)
    y_rib = y_real + tot_effect
    return {
        "tt": float(tt),
        "tot_effect": float(tot_effect),
        "y_rib": float(y_rib),
    }


def solow_tfp(g_y: float, g_k: float, g_l: float, alpha: float = 0.40) -> float:
    """Retorna g_A = g_Y - alpha * g_K - (1 - alpha) * g_L (em pontos percentuais ou decimais)."""
    return float(g_y - alpha * g_k - (1.0 - alpha) * g_l)


def chart_gini() -> Dict[str, float]:
    """Valida a serie oficial do grafico cap16-chart-gini-brasil e estatisticas da PNAD."""
    # Antiga PNAD (IPEA/IBGE)
    gini_pnad_2003 = 0.583
    gini_pnad_2014 = 0.518
    diff_pnad = gini_pnad_2014 - gini_pnad_2003
    pct_pnad = (gini_pnad_2014 / gini_pnad_2003 - 1.0) * 100.0

    # PNAD Continua (IBGE) — serie do grafico cap16-chart-gini-brasil
    labels: List[str] = ["2012", "2015", "2018", "2019", "2020", "2021", "2022", "2023", "2024"]
    values: List[float] = [0.540, 0.524, 0.545, 0.544, 0.524, 0.544, 0.518, 0.517, 0.504]
    assert len(labels) == len(values) == 9
    assert min(values) == 0.504
    assert max(values) == 0.545

    diff_pnadc = values[-1] - values[0]
    pct_pnadc = (values[-1] / values[0] - 1.0) * 100.0
    jump_2020_2021 = values[5] - values[4]

    assert np.isclose(diff_pnad, -0.065)
    assert np.isclose(pct_pnad, -11.149228130360205)
    assert np.isclose(diff_pnadc, -0.036)
    assert np.isclose(pct_pnadc, -6.666666666666667)
    assert np.isclose(jump_2020_2021, 0.020)

    return {
        "diff_pnad_2003_2014": diff_pnad,
        "pct_pnad_2003_2014": pct_pnad,
        "diff_pnadc_2012_2024": diff_pnadc,
        "pct_pnadc_2012_2024": pct_pnadc,
        "jump_2020_2021": jump_2020_2021,
    }


def ex_16_1() -> Dict[str, float]:
    """Exemplo 16.1: Boom dos termos de troca e reversao (passo faded)."""
    # Periodo base t=0
    y0 = 100.0
    x0 = 15.0
    base = terms_of_trade_rib(y_real=y0, x_real=x0, px=1.00, pm=1.00)
    assert np.isclose(base["y_rib"], 100.0)
    assert np.isclose(base["tot_effect"], 0.0)

    # Periodo de boom t=1: Y1 = 104, X1 = 16, PX = 1,40, PM = 1,12
    boom = terms_of_trade_rib(y_real=104.0, x_real=16.0, px=1.40, pm=1.12)
    y_growth_boom = (104.0 / y0 - 1.0) * 100.0
    rib_growth_boom = (boom["y_rib"] / base["y_rib"] - 1.0) * 100.0

    assert np.isclose(boom["tt"], 1.25)
    assert np.isclose(boom["tot_effect"], 4.0)
    assert np.isclose(boom["y_rib"], 108.0)
    assert np.isclose(y_growth_boom, 4.0)
    assert np.isclose(rib_growth_boom, 8.0)

    # Passo faded (reversao t=2): Y2 = 105, X2 = 16, PX = 1,12, PM = 1,12 -> TT = 1,00
    rev = terms_of_trade_rib(y_real=105.0, x_real=16.0, px=1.12, pm=1.12)
    y_growth_rev = (105.0 / 104.0 - 1.0) * 100.0
    rib_growth_rev = (rev["y_rib"] / boom["y_rib"] - 1.0) * 100.0

    assert np.isclose(rev["tt"], 1.0)
    assert np.isclose(rev["tot_effect"], 0.0)
    assert np.isclose(rev["y_rib"], 105.0)
    assert np.isclose(y_growth_rev, 0.9615384615384616)
    assert np.isclose(rib_growth_rev, -2.7777777777777777)

    return {
        "tt_boom": boom["tt"],
        "tot_effect_boom": boom["tot_effect"],
        "y_rib_boom": boom["y_rib"],
        "y_growth_boom_pct": y_growth_boom,
        "rib_growth_boom_pct": rib_growth_boom,
        "tt_rev": rev["tt"],
        "y_rib_rev": rev["y_rib"],
        "y_growth_rev_pct": y_growth_rev,
        "rib_growth_rev_pct": rib_growth_rev,
    }


def ex_16_2() -> Dict[str, float]:
    """Exercicio 1 (warmup): Variacoes do Gini na PNAD e na PNAD Continua."""
    return chart_gini()


def ex_16_3() -> Dict[str, float]:
    """Exercicio 2 (fading): Contabilidade de Solow com bonus demografico vs. envelhecimento."""
    alpha = 0.40
    # Periodo A (expansao com bonus demografico): gY = 4,0%, gK = 4,5%, gL = 3,0%
    g_y_a = 4.0
    g_k_a = 4.5
    g_l_a = 3.0
    contrib_k_a = alpha * g_k_a
    contrib_l_a = (1.0 - alpha) * g_l_a
    g_a_a = solow_tfp(g_y_a, g_k_a, g_l_a, alpha=alpha)
    share_a_pct = (g_a_a / g_y_a) * 100.0

    assert np.isclose(contrib_k_a, 1.8)
    assert np.isclose(contrib_l_a, 1.8)
    assert np.isclose(g_a_a, 0.4)
    assert np.isclose(share_a_pct, 10.0)

    # Periodo B (desaceleracao demografica): gK = 2,5%, gL = 0,8%, mesma gA = 0,40%
    g_k_b = 2.5
    g_l_b = 0.8
    g_y_b = g_a_a + alpha * g_k_b + (1.0 - alpha) * g_l_b
    # Qual gA seria necessario para sustentar gY = 3,0% no periodo B?
    g_a_req = solow_tfp(3.0, g_k_b, g_l_b, alpha=alpha)

    assert np.isclose(g_y_b, 1.88)
    assert np.isclose(g_a_req, 1.52)

    return {
        "contrib_k_a": contrib_k_a,
        "contrib_l_a": contrib_l_a,
        "g_a_a": g_a_a,
        "share_a_pct": share_a_pct,
        "g_y_b": g_y_b,
        "g_a_required_for_3pct": g_a_req,
    }


def ex_16_4() -> Dict[str, float]:
    """Exercicio 3 (application): Choque assimetrico de termos de troca (PX +35%, PM +8%, X/Y = 14%)."""
    y0 = 100.0
    x0 = 14.0
    # Periodo t: PIB real cresce +3,0% (Y1 = 103), X1 = 14,42 (mantendo X/Y = 14%), PX = 1,35, PM = 1,08
    y1 = 103.0
    x1 = 0.14 * y1
    res = terms_of_trade_rib(y_real=y1, x_real=x1, px=1.35, pm=1.08)
    rib_growth_pct = (res["y_rib"] / y0 - 1.0) * 100.0
    tot_share_gdp_pct = (res["tot_effect"] / y1) * 100.0
    # Se carga tributaria marginal sobre renda interna for 32%, receita extraordinaria em % do PIB:
    extra_rev_pct_gdp = 0.32 * tot_share_gdp_pct

    assert np.isclose(res["tt"], 1.25)
    assert np.isclose(x1, 14.42)
    assert np.isclose(res["tot_effect"], 3.605)
    assert np.isclose(res["y_rib"], 106.605)
    assert np.isclose(rib_growth_pct, 6.605)
    assert np.isclose(tot_share_gdp_pct, 3.5)
    assert np.isclose(extra_rev_pct_gdp, 1.12)

    return {
        "tt": res["tt"],
        "x1": x1,
        "tot_effect": res["tot_effect"],
        "y_rib": res["y_rib"],
        "rib_growth_pct": rib_growth_pct,
        "tot_share_gdp_pct": tot_share_gdp_pct,
        "extra_rev_pct_gdp": extra_rev_pct_gdp,
    }


def main() -> None:
    results = {
        "chart_gini": chart_gini(),
        "ex_16_1": ex_16_1(),
        "ex_16_2": ex_16_2(),
        "ex_16_3": ex_16_3(),
        "ex_16_4": ex_16_4(),
    }
    for name, payload in results.items():
        print(f"[OK] {name}:")
        for key, val in payload.items():
            print(f"     {key} = {val:.6f}")


if __name__ == "__main__":
    main()
