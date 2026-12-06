"""Verificacao computacional dos exemplos e exercicios do Capitulo 10.

Capitulo 10: O II PND: "marcha forcada", choques do petroleo e substituicao de insumos basicos.
Compativel com Python 3.9+ e NumPy 2.0+.
"""

from typing import Dict, List
import math
import numpy as np


def next_external_debt(d_prev: float, i_star: float, tb: float) -> float:
    """Dinamica da divida externa liquida: D_t = (1 + i*) * D_{t-1} - TB_t.

    d_prev: divida externa liquida no periodo t-1 (US$ bilhoes)
    i_star: taxa nominal efetiva de juros externos (em decimal)
    tb: saldo comercial e de servicos nao fatores (US$ bilhoes; negativo = deficit)
    """
    return (1.0 + i_star) * d_prev - tb


def ex_10_1() -> Dict[str, float]:
    """Exemplo 10.1: Dinamica da divida externa sob reciclagem de petrodolares e choque de juros.

    Cenario sintetico calibrado a 1974-1979 (em US$ bilhoes):
      - D_0 = 12.0
      - Anos 1 a 3 (juros externos baixos, i* = 8.0%):
        TB_1 = -4.5, TB_2 = -3.0, TB_3 = -1.5
      - Ano 4 (passo faded): balanca comercial ja equilibrada (TB_4 = 0.0),
        mas choque de juros externos eleva i* de 8.0% para 16.0%.
    """
    d0 = 12.0
    i_low = 0.08
    i_high = 0.16

    d1 = next_external_debt(d0, i_low, -4.5)
    d2 = next_external_debt(d1, i_low, -3.0)
    d3 = next_external_debt(d2, i_low, -1.5)

    # Passo 3 (faded): ano 4 com TB_4 = 0 e choque de juros para 16%
    interest_y4_low = i_low * d3
    interest_y4_high = i_high * d3
    d4_high = next_external_debt(d3, i_high, 0.0)
    extra_interest = interest_y4_high - interest_y4_low

    assert math.isclose(d1, 17.46, abs_tol=1e-6)
    assert math.isclose(d2, 21.8568, abs_tol=1e-6)
    assert math.isclose(d3, 25.105344, abs_tol=1e-6)
    assert math.isclose(interest_y4_low, 2.00842752, abs_tol=1e-6)
    assert math.isclose(interest_y4_high, 4.01685504, abs_tol=1e-6)
    assert math.isclose(d4_high, 29.12219904, abs_tol=1e-6)

    return {
        "d1": round(d1, 2),
        "d2": round(d2, 2),
        "d3": round(d3, 2),
        "interest_y4_low": round(interest_y4_low, 2),
        "interest_y4_high": round(interest_y4_high, 2),
        "extra_interest": round(extra_interest, 2),
        "d4_high": round(d4_high, 2),
    }


def ex_10_2_warmup() -> Dict[str, float]:
    """Exercicio 1 (warmup): Dois periodos de evolucao da divida externa liquida."""
    d0 = 20.0
    i_star = 0.10
    d1 = next_external_debt(d0, i_star, -2.0)
    d2 = next_external_debt(d1, i_star, 1.0)
    delta_2 = d2 - d1

    assert math.isclose(d1, 24.0, abs_tol=1e-9)
    assert math.isclose(d2, 25.4, abs_tol=1e-9)
    assert math.isclose(delta_2, 1.4, abs_tol=1e-9)

    return {
        "d1": round(d1, 2),
        "d2": round(d2, 2),
        "delta_2": round(delta_2, 2),
    }


def ex_10_3_fading() -> Dict[str, float]:
    """Exercicio 2 (fading): Superavit comercial estabilizador antes e depois do choque de juros.

    Divida inicial D_{t-1} = US$ 40.0 bi; exportacoes X = US$ 15.0 bi.
    - Caso base (i* = 8.0%): TB*_base = 3.20 bi (21.33% das exportacoes).
    - Caso choque (i* = 16.0%): TB*_choque = 6.40 bi (42.67% das exportacoes).
    """
    d_prev = 40.0
    exports = 15.0
    tb_star_base = 0.08 * d_prev
    tb_star_shock = 0.16 * d_prev
    share_base_pct = (tb_star_base / exports) * 100.0
    share_shock_pct = (tb_star_shock / exports) * 100.0

    assert math.isclose(tb_star_base, 3.20, abs_tol=1e-9)
    assert math.isclose(tb_star_shock, 6.40, abs_tol=1e-9)
    assert math.isclose(share_base_pct, 21.333333333333332, abs_tol=1e-6)
    assert math.isclose(share_shock_pct, 42.666666666666664, abs_tol=1e-6)

    return {
        "tb_star_base": round(tb_star_base, 2),
        "share_base_pct": round(share_base_pct, 2),
        "tb_star_shock": round(tb_star_shock, 2),
        "share_shock_pct": round(share_shock_pct, 2),
    }


def ex_10_4_proof() -> Dict[str, float]:
    """Exercicio 3 (proof): Estabilizacao da razao divida externa / exportacoes (d_t = D_t / X_t).

    Dividindo D_t = (1 + i*) D_{t-1} - TB_t por X_t = (1 + g_X) X_{t-1}:
      d_t = ((1 + i*) / (1 + g_X)) * d_{t-1} - tb_t
    onde tb_t = TB_t / X_t.
    Logo d_t <= d_{t-1} <=> tb_t >= ((i* - g_X) / (1 + g_X)) * d_{t-1}.

    Avaliacao numerica: d_{t-1} = 2.5, i* = 15.0%, g_X = 5.0%.
    """
    d_ratio_prev = 2.5
    i_star = 0.15
    g_x = 0.05

    tb_ratio_star = ((i_star - g_x) / (1.0 + g_x)) * d_ratio_prev
    # Verificacao direta com valores concretos (X_{t-1} = 10.0, D_{t-1} = 25.0)
    x_prev = 10.0
    d_prev = d_ratio_prev * x_prev
    x_curr = x_prev * (1.0 + g_x)
    tb_curr = tb_ratio_star * x_curr
    d_curr = next_external_debt(d_prev, i_star, tb_curr)
    d_ratio_curr = d_curr / x_curr

    # Caso alternativo favoravel (1974-1978): i* = 8.0%, g_X = 12.0% -> tb_ratio_star < 0!
    tb_ratio_favorable = ((0.08 - 0.12) / 1.12) * d_ratio_prev

    assert math.isclose(tb_ratio_star, 0.25 / 1.05, abs_tol=1e-9)
    assert math.isclose(tb_ratio_star * 100.0, 23.80952380952381, abs_tol=1e-6)
    assert math.isclose(d_ratio_curr, d_ratio_prev, abs_tol=1e-9)
    assert math.isclose(tb_ratio_favorable * 100.0, -8.928571428571429, abs_tol=1e-6)

    # Checagem via vetorizacao NumPy de 3 taxas de juros
    rates = np.array([0.08, 0.12, 0.15])
    req = ((rates - g_x) / (1.0 + g_x)) * d_ratio_prev
    assert np.all(np.diff(req) > 0)

    return {
        "tb_ratio_star_pct": round(tb_ratio_star * 100.0, 2),
        "tb_ratio_favorable_pct": round(tb_ratio_favorable * 100.0, 2),
    }


def main() -> None:
    r1 = ex_10_1()
    r2 = ex_10_2_warmup()
    r3 = ex_10_3_fading()
    r4 = ex_10_4_proof()

    print("cap10_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO")
    print("  ex_10_1:", r1)
    print("  ex_10_2_warmup:", r2)
    print("  ex_10_3_fading:", r3)
    print("  ex_10_4_proof:", r4)


if __name__ == "__main__":
    main()
