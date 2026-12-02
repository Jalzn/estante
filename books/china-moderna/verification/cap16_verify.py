#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 16 (china-moderna)."""

from __future__ import annotations


def solow_growth(g_a: float, alpha: float, g_k: float, g_l: float) -> float:
    """Decomposição de crescimento (Eq. 16.2): g_Y = g_A + alpha*g_K + (1 - alpha)*g_L."""
    return g_a + alpha * g_k + (1.0 - alpha) * g_l


def debt_step(b_prev: float, r: float, g: float, d: float) -> tuple[float, float, float]:
    """Passo anual da dinâmica da dívida ampliada (Eq. 16.3).

    Parâmetros:
      b_prev: dívida/PIB no fim do período t-1 (em % do PIB, ex.: 115.0)
      r: taxa de juros real efetiva (decimal, ex.: 0.025 para 2,5%)
      g: taxa de crescimento real do PIB (decimal, ex.: 0.03675 para 3,675%)
      d: déficit primário ampliado (em % do PIB, ex.: 6.0)

    Retorna:
      (snowball_pp, delta_b_pp, b_next)
    """
    snowball_pp = ((r - g) / (1.0 + g)) * b_prev
    delta_b_pp = snowball_pp + d
    b_next = b_prev + delta_b_pp
    return snowball_pp, delta_b_pp, b_next


def stabilizing_primary_deficit(b_prev: float, r: float, g: float) -> float:
    """Déficit primário ampliado d* (% do PIB) que zera Δb_t = 0: d* = ((g - r)/(1 + g)) * b_{t-1}."""
    return ((g - r) / (1.0 + g)) * b_prev


def ex_dinamica_divida_rebalanceamento() -> None:
    """Valida o Exemplo 16.1 (modelo ilustrativo/calibrado): Cenário A vs. Cenário B em 5 anos."""
    b0 = 115.0
    alpha = 0.45
    g_l = -0.005  # -0,5% a.a.
    r = 0.025  # 2,5% a.a.

    # Cenário A: continuidade via investimento (g_K = 7,0%, g_A = 0,8%, d = 6,0% do PIB)
    g_y_a = solow_growth(g_a=0.008, alpha=alpha, g_k=0.070, g_l=g_l)
    assert abs(g_y_a - 0.03675) < 1e-12  # 3,675% a.a.

    b_a = b0
    snow_a1, db_a1, b_a1 = debt_step(b_a, r=r, g=g_y_a, d=6.0)
    assert abs(snow_a1 - (-1.3033518205932001)) < 1e-9
    assert abs(db_a1 - 4.6966481794068) < 1e-9
    assert abs(b_a1 - 119.6966481794068) < 1e-9

    b_a = b0
    for _ in range(5):
        _, _, b_a = debt_step(b_a, r=r, g=g_y_a, d=6.0)
    # Em 5 anos: b_5,A ≈ 137,96% do PIB (+22,96 p.p.)
    assert abs(b_a - 137.956945199290) < 1e-9
    assert abs((b_a - b0) - 22.956945199290) < 1e-9

    # Cenário B: rebalanceamento com maior PTF e disciplina fiscal (g_K = 4,5%, g_A = 2,2%, d = 1,8% do PIB)
    g_y_b = solow_growth(g_a=0.022, alpha=alpha, g_k=0.045, g_l=g_l)
    assert abs(g_y_b - 0.0395) < 1e-12  # 3,95% a.a.
    assert g_y_b > g_y_a  # Cresce mais mesmo com menor acumulação de capital

    snow_b1, db_b1, b_b1 = debt_step(b0, r=r, g=g_y_b, d=1.8)
    assert abs(snow_b1 - (-1.6041366041366042)) < 1e-9
    assert abs(db_b1 - 0.1958633958633958) < 1e-9
    assert abs(b_b1 - 115.1958633958634) < 1e-9

    b_b = b0
    for _ in range(5):
        _, _, b_b = debt_step(b_b, r=r, g=g_y_b, d=1.8)
    # Em 5 anos: b_5,B ≈ 115,95% do PIB (+0,95 p.p.)
    assert abs(b_b - 115.952374417513) < 1e-9
    assert abs((b_b - b0) - 0.952374417513) < 1e-9

    # Diferença acumulada entre Cenário A e Cenário B após 5 anos ≈ 22,00 p.p.
    diff_5y = b_a - b_b
    assert abs(diff_5y - 22.004570781777) < 1e-9

    # Passo 3 (faded): déficit primário estabilizador d* no Cenário B (ano 1)
    d_star_b = stabilizing_primary_deficit(b0, r=r, g=g_y_b)
    assert abs(d_star_b - 1.6041366041366042) < 1e-9
    _, db_check, _ = debt_step(b0, r=r, g=g_y_b, d=d_star_b)
    assert abs(db_check) < 1e-12

    # Teste de choque deflacionário no Cenário B: r sobe de 2,5% para 4,5% (mantendo g_B = 3,95% e d = 1,8%)
    snow_defl, db_defl, b_defl1 = debt_step(b0, r=0.045, g=g_y_b, d=1.8)
    assert snow_defl > 0.0  # Inversão de sinal: efeito bola de neve passa a ser positivo!
    assert abs(snow_defl - 0.6084656084656085) < 1e-9
    assert abs(db_defl - 2.4084656084656084) < 1e-9
    assert abs(b_defl1 - 117.4084656084656) < 1e-9


def ex_16_01() -> None:
    """Valida o Exercício 1 (warmup): decomposição percentual do PIB (ilustrativo)."""
    # Economia X (perfil chinês estilizado): C/Y = 38%, I/Y = 43%, G/Y = 16% -> NX/Y = +3%
    c_x, i_x, g_x = 38.0, 43.0, 16.0
    nx_x = 100.0 - (c_x + i_x + g_x)
    assert abs(nx_x - 3.0) < 1e-12
    assert abs((c_x + i_x + g_x + nx_x) - 100.0) < 1e-12

    # Economia Y (perfil avançado estilizado): C/Y = 62%, I/Y = 22%, G/Y = 18% -> NX/Y = -2%
    c_y, i_y, g_y = 62.0, 22.0, 18.0
    nx_y = 100.0 - (c_y + i_y + g_y)
    assert abs(nx_y - (-2.0)) < 1e-12
    assert abs((c_y + i_y + g_y + nx_y) - 100.0) < 1e-12

    # Diferenças estruturais: hiato de consumo = 24 p.p.; hiato de investimento = 21 p.p.
    assert abs((c_y - c_x) - 24.0) < 1e-12
    assert abs((i_x - i_y) - 21.0) < 1e-12


def ex_16_02() -> None:
    """Valida o Exercício 2 (fading): estagnação por balanço patrimonial com r > g."""
    b0 = 120.0
    r = 0.040  # 4,0% a.a. (pressionado por deflação)
    g = 0.020  # 2,0% a.a.
    d = 3.0    # 3,0% do PIB

    snow, db, b1 = debt_step(b0, r=r, g=g, d=d)
    # snowball = ((0,04 - 0,02) / 1,02) * 120 = 2,4 / 1,02 ≈ +2,3529 p.p.
    assert abs(snow - (2.4 / 1.02)) < 1e-12
    assert abs(snow - 2.3529411764705883) < 1e-9
    assert abs(db - 5.352941176470588) < 1e-9
    assert abs(b1 - 125.35294117647058) < 1e-9

    # Déficit (na prática superávit) primário estabilizador d* = ((g - r)/(1 + g)) * b0 ≈ -2,35% do PIB
    d_star = stabilizing_primary_deficit(b0, r=r, g=g)
    assert abs(d_star - (-2.3529411764705883)) < 1e-9
    # Ajuste fiscal total necessário em relação a d = 3,0%: 3,0 - (-2,35) = 5,35 p.p. do PIB
    fiscal_effort = d - d_star
    assert abs(fiscal_effort - 5.352941176470588) < 1e-9


def ex_16_04() -> None:
    """Valida a verificação numérica do Exercício 4 (proof): derivação da Eq. (16.3) e choque deflacionário."""
    # Verificação exata da equivalência entre forma em nível B_t/Y_t e Eq. (16.3)
    y_prev = 100.0
    b_prev_ratio = 1.20  # 120% do PIB
    B_prev = b_prev_ratio * y_prev  # 120.0
    g = 0.030  # 3,0%
    y_t = (1.0 + g) * y_prev  # 103.0
    d_ratio = 0.020  # 2,0% do PIB
    D_t = d_ratio * y_t  # 2.06

    # Caso 1: r1 = 2,0% (r < g)
    r1 = 0.020
    B_t1 = (1.0 + r1) * B_prev + D_t
    b_t1_exact = (B_t1 / y_t) * 100.0
    snow1, db1, b_t1_eq = debt_step(120.0, r=r1, g=g, d=2.0)
    assert abs(b_t1_exact - b_t1_eq) < 1e-12
    assert abs(snow1 - (-1.1650485436893203)) < 1e-9
    assert abs(db1 - 0.8349514563106797) < 1e-9

    # Caso 2: choque deflacionário eleva r em +2,0 p.p., para r2 = 4,0% (r > g)
    r2 = 0.040
    B_t2 = (1.0 + r2) * B_prev + D_t
    b_t2_exact = (B_t2 / y_t) * 100.0
    snow2, db2, b_t2_eq = debt_step(120.0, r=r2, g=g, d=2.0)
    assert abs(b_t2_exact - b_t2_eq) < 1e-12
    assert abs(snow2 - 1.1650485436893203) < 1e-9
    assert abs(db2 - 3.1650485436893203) < 1e-9

    # Impacto puro do choque deflacionário de +2,0 p.p. sobre Δb_t:
    # (Δr / (1 + g)) * b_prev = (0,02 / 1,03) * 120 ≈ +2,3301 p.p. do PIB
    delta_impact = db2 - db1
    expected_impact = (0.020 / (1.0 + g)) * 120.0
    assert abs(delta_impact - expected_impact) < 1e-12
    assert abs(delta_impact - 2.3300970873786406) < 1e-9


def chart_estrutura_pib() -> None:
    """Valida os dados e a consistência estrutural do gráfico cap16-chart-estrutura-pib."""
    economies = ["China", "EUA", "Alemanha", "Japão", "Brasil"]
    consumption_gdp = [39.4, 68.0, 52.0, 55.5, 65.1]  # C/Y (% do PIB, referência 2019)
    investment_gdp = [42.7, 21.7, 22.3, 25.5, 15.5]   # I/Y (% do PIB, referência 2019)

    assert len(economies) == len(consumption_gdp) == len(investment_gdp) == 5

    # Consistência com a identidade Y = C + I + G + NX: C/Y + I/Y < 100% em todas as economias
    for econ, c_share, i_share in zip(economies, consumption_gdp, investment_gdp):
        assert 0.0 < c_share < 100.0, f"C/Y fora de faixa em {econ}"
        assert 0.0 < i_share < 100.0, f"I/Y fora de faixa em {econ}"
        assert c_share + i_share < 100.0, f"C/Y + I/Y excede 100% em {econ}"

    # Consistência com a Tabela cap16-tab-estrutura-demanda e a marca de referência de 40%:
    # China: C/Y abaixo de 40% e I/Y na faixa 41%–46% (única economia com I/Y > C/Y)
    c_cn, i_cn = consumption_gdp[0], investment_gdp[0]
    assert 35.0 <= c_cn < 40.0
    assert 41.0 <= i_cn <= 46.0
    assert i_cn > c_cn
    assert abs((i_cn - c_cn) - 3.3) < 1e-9

    # Demais economias: C/Y > 50% > 40% e I/Y < 30% < 40%, logo C/Y > I/Y em todas
    inverted = [econ for econ, c, i in zip(economies, consumption_gdp, investment_gdp) if i > c]
    assert inverted == ["China"]
    for econ, c_share, i_share in zip(economies[1:], consumption_gdp[1:], investment_gdp[1:]):
        assert c_share > 50.0, f"Esperado C/Y > 50% em {econ}"
        assert i_share < 30.0, f"Esperado I/Y < 30% em {econ}"
        assert c_share > i_share, f"Esperado C/Y > I/Y em {econ}"

    # Hiatos China vs. EUA e China vs. Brasil
    assert abs((consumption_gdp[1] - c_cn) - 28.6) < 1e-9
    assert abs((i_cn - investment_gdp[1]) - 21.0) < 1e-9
    assert abs((consumption_gdp[4] - c_cn) - 25.7) < 1e-9
    assert abs((i_cn - investment_gdp[4]) - 27.2) < 1e-9


def main() -> None:
    chart_estrutura_pib()
    ex_dinamica_divida_rebalanceamento()
    ex_16_01()
    ex_16_02()
    ex_16_04()
    print("OK: todas as verificacoes numericas do cap16 passaram com sucesso.")


if __name__ == "__main__":
    main()
