from __future__ import annotations

import json
import math
import os


def gdp_deflator(y_nom: float, y_real: float) -> float:
    """Deflator do PIB: (Y_nom / Y) * 100."""
    return (y_nom / y_real) * 100.0


def compound_inflation_pct(rates_pct: list[float]) -> float:
    """Inflação acumulada em % pelo produtório (1 + pi_t) - 1."""
    factor = 1.0
    for r in rates_pct:
        factor *= 1.0 + r / 100.0
    return (factor - 1.0) * 100.0


def fisher_real_pct(nominal_pct: float, inflation_pct: float) -> float:
    """Equação exata de Fisher: r = ((1 + i) / (1 + pi) - 1) * 100."""
    return ((1.0 + nominal_pct / 100.0) / (1.0 + inflation_pct / 100.0) - 1.0) * 100.0


def unemployment_rate(unemployed: float, labor_force: float) -> float:
    """Taxa de desemprego u = (U / L) * 100."""
    return (unemployed / labor_force) * 100.0


def participation_rate(labor_force: float, working_age_pop: float) -> float:
    """Taxa de participação (L / PIA) * 100."""
    return (labor_force / working_age_pop) * 100.0


def output_gap(real_gdp: float, potential_gdp: float) -> float:
    """Hiato do produto y_tilde = ((Y - Y*) / Y*) * 100."""
    return ((real_gdp - potential_gdp) / potential_gdp) * 100.0


def phillips_inflation(
    pi_expected: float,
    alpha: float,
    u_actual: float,
    u_natural: float,
    supply_shock: float = 0.0,
) -> float:
    """Curva de Phillips com expectativas: pi = pi^e - alpha * (u - u*) + v."""
    return pi_expected - alpha * (u_actual - u_natural) + supply_shock


def phillips_required_unemployment(
    pi_target: float,
    pi_expected: float,
    alpha: float,
    u_natural: float,
    supply_shock: float = 0.0,
) -> float:
    """Resolve u na Curva de Phillips para atingir pi_target."""
    return u_natural + (pi_expected + supply_shock - pi_target) / alpha


def verify_ex_01() -> float:
    """Ex. 1: PIB nominal, PIB real, deflator, crescimento real exato e erro ao usar IPCA."""
    # Ano 1 (ano-base): 100 pacotes de energia a R$ 40 + 80 lotes de transporte a R$ 50
    y1_nom = 100.0 * 40.0 + 80.0 * 50.0
    y1_real = y1_nom
    assert abs(y1_nom - 8000.0) < 1e-12
    assert abs(gdp_deflator(y1_nom, y1_real) - 100.0) < 1e-12

    # Ano 2: 105 pacotes de energia a R$ 48 + 84 lotes de transporte a R$ 55
    y2_nom = 105.0 * 48.0 + 84.0 * 55.0
    y2_real = 105.0 * 40.0 + 84.0 * 50.0
    assert abs(y2_nom - 9660.0) < 1e-12
    assert abs(y2_real - 8400.0) < 1e-12

    g_nom_pct = ((y2_nom - y1_nom) / y1_nom) * 100.0
    g_real_pct = ((y2_real - y1_real) / y1_real) * 100.0
    deflator_2 = gdp_deflator(y2_nom, y2_real)
    pi_def_pct = deflator_2 - 100.0

    assert abs(g_nom_pct - 20.75) < 1e-12
    assert abs(g_real_pct - 5.0) < 1e-12
    assert abs(deflator_2 - 115.0) < 1e-12
    assert abs(pi_def_pct - 15.0) < 1e-12

    # Via alternativa: crescimento proporcional das quantidades e razão de fatores
    assert abs((105.0 / 100.0) - 1.05) < 1e-12
    assert abs((84.0 / 80.0) - 1.05) < 1e-12
    g_real_alt = ((1.0 + g_nom_pct / 100.0) / (1.0 + pi_def_pct / 100.0) - 1.0) * 100.0
    assert abs(g_real_alt - g_real_pct) < 1e-12

    # Prova real multiplicativa
    assert abs((1.0 + g_real_pct / 100.0) * (1.0 + pi_def_pct / 100.0) - (1.0 + g_nom_pct / 100.0)) < 1e-12

    # Item (c): erro de deflacionar pelo IPCA de 18,0% (inflado por combustíveis importados)
    ipca_pct = 18.0
    y2_wrong_ipca = y2_nom / (1.0 + ipca_pct / 100.0)
    g_wrong_ipca = ((y2_wrong_ipca - y1_real) / y1_real) * 100.0
    assert abs(round(y2_wrong_ipca, 2) - 8186.44) < 1e-12
    assert abs(round(g_wrong_ipca, 2) - 2.33) < 1e-12

    # Traps para g_real_pct = 5,0%:
    assert abs(g_nom_pct - 20.75) < 1e-12  # taxa nominal
    assert abs((g_nom_pct - pi_def_pct) - 5.75) < 1e-12  # subtração linear (termo cruzado +0,75 p.p.)
    assert abs(round(g_wrong_ipca, 2) - 2.33) < 1e-12  # deflacionou pelo IPCA em vez do deflator
    assert abs(pi_def_pct - 15.0) < 1e-12  # informou a alta do deflator em vez do crescimento real

    return g_real_pct


def verify_ex_02() -> float:
    """Ex. 2: cesta de Laspeyres ponderada, encadeamento semestral do IPCA e cobertura vs. deflator."""
    weights = [0.30, 0.45, 0.25]
    sem1_groups = [10.0, 4.0, 8.0]
    assert abs(sum(weights) - 1.0) < 1e-12

    pi_sem1 = sum(w * g for w, g in zip(weights, sem1_groups))
    assert abs(pi_sem1 - 6.8) < 1e-12
    index_sem1 = 100.0 * (1.0 + pi_sem1 / 100.0)
    assert abs(index_sem1 - 106.8) < 1e-12

    pi_sem2 = 5.0
    pi_year = compound_inflation_pct([pi_sem1, pi_sem2])
    assert abs(pi_year - 12.14) < 1e-12
    index_sem2 = 100.0 * (1.0 + pi_year / 100.0)
    assert abs(index_sem2 - 112.14) < 1e-12

    # Diferença em relação à soma linear
    linear_sum = pi_sem1 + pi_sem2
    assert abs(linear_sum - 11.8) < 1e-12
    assert abs((pi_year - linear_sum) - 0.34) < 1e-12

    # Traps para pi_year = 12,14%:
    # Trap 1: soma linear 6,8 + 5,0 = 11,80%
    assert abs(linear_sum - 11.8) < 1e-12
    # Trap 2: média simples não ponderada no 1.º semestre ((10 + 4 + 8)/3 = 7,3333%) composta com 5% -> 12,70%
    unweighted_sem1 = sum(sem1_groups) / len(sem1_groups)
    trap_unweighted = compound_inflation_pct([unweighted_sem1, pi_sem2])
    assert abs(trap_unweighted - 12.7) < 1e-12
    # Trap 3: fator bruto 1,1214 em vez de taxa em %
    assert abs((1.0 + pi_year / 100.0) - 1.1214) < 1e-12
    # Trap 4: parar no 1.º semestre (6,8%)
    assert abs(pi_sem1 - 6.8) < 1e-12

    return pi_year


def verify_ex_03() -> float:
    """Ex. 3: deflação do PIB nominal, hiato do produto, taxa de participação e desemprego após desalento."""
    y_star, y_nom, deflator = 1250.0, 1320.0, 110.0
    y_obs = (y_nom / deflator) * 100.0
    assert abs(y_obs - 1200.0) < 1e-12
    gap_wrong_nom = output_gap(y_nom, y_star)
    assert abs(gap_wrong_nom - 5.6) < 1e-12
    gap = output_gap(y_obs, y_star)
    assert abs(gap - (-4.0)) < 1e-12

    pia = 100.0
    e0, u0 = 60.0, 4.0
    l0 = e0 + u0
    assert abs(l0 - 64.0) < 1e-12
    assert abs(participation_rate(l0, pia) - 64.0) < 1e-12
    assert abs(unemployment_rate(u0, l0) - 6.25) < 1e-12

    # Recessão elimina 6 milhões de vagas: 2 milhões buscam emprego e 4 milhões viram desalentados
    e1 = e0 - 6.0
    u1 = u0 + 2.0
    l1 = e1 + u1
    assert abs(e1 - 54.0) < 1e-12
    assert abs(u1 - 6.0) < 1e-12
    assert abs(l1 - 60.0) < 1e-12
    assert abs(participation_rate(l1, pia) - 60.0) < 1e-12

    rate1 = unemployment_rate(u1, l1)
    assert abs(rate1 - 10.0) < 1e-12

    # Comparação contrafactual sem desalento (todos os 6 mi demitidos permanecem buscando emprego)
    rate_no_discouraged = unemployment_rate(u0 + 6.0, l0)
    assert abs(rate_no_discouraged - 15.625) < 1e-12

    # Traps para u1 = 10,0%:
    assert abs(unemployment_rate(u1, l0) - 9.375) < 1e-12  # manteve L0 = 64 mi
    assert abs(rate_no_discouraged - 15.625) < 1e-12  # incluiu desalentados em U1
    assert abs(unemployment_rate(u1, pia) - 6.0) < 1e-12  # dividiu pela PIA (100 mi)
    assert abs(round(unemployment_rate(2.0, l1), 2) - 3.33) < 1e-12  # esqueceu os 4 mi iniciais

    return rate1


def verify_ex_04() -> float:
    """Ex. 4: equação de Fisher ex-ante vs. ex-post e redistribuição nos quatro balanços."""
    principal = 10000.0
    i_pct = 32.0
    pi_e_pct = 10.0
    pi_realized_pct = 25.0

    r_ex_ante = fisher_real_pct(i_pct, pi_e_pct)
    r_ex_post = fisher_real_pct(i_pct, pi_realized_pct)
    assert abs(r_ex_ante - 20.0) < 1e-12
    assert abs(r_ex_post - 5.6) < 1e-12

    # Aproximação linear e erro em p.p.
    r_approx = i_pct - pi_realized_pct
    assert abs(r_approx - 7.0) < 1e-12
    assert abs((r_approx - r_ex_post) - 1.4) < 1e-12

    # Via alternativa: r = (i - pi) / (1 + pi) e poder de compra do resgate
    r_alt = ((i_pct - pi_realized_pct) / (100.0 + pi_realized_pct)) * 100.0
    assert abs(r_alt - r_ex_post) < 1e-12

    nominal_payout = principal * (1.0 + i_pct / 100.0)
    real_expected_payout = nominal_payout / (1.0 + pi_e_pct / 100.0)
    real_actual_payout = nominal_payout / (1.0 + pi_realized_pct / 100.0)
    real_transfer = real_expected_payout - real_actual_payout
    assert abs(nominal_payout - 13200.0) < 1e-9
    assert abs(real_expected_payout - 12000.0) < 1e-9
    assert abs(real_actual_payout - 10560.0) < 1e-9
    assert abs(real_transfer - 1440.0) < 1e-9
    assert abs(((real_actual_payout / principal) - 1.0) * 100.0 - r_ex_post) < 1e-9

    # Traps para r_ex_post = 5,6%:
    assert abs(r_approx - 7.0) < 1e-12  # aproximação linear i - pi
    assert abs(r_ex_ante - 20.0) < 1e-12  # usou pi^e (ex-ante) em vez de pi realizada
    trap_div_i = ((i_pct - pi_realized_pct) / (100.0 + i_pct)) * 100.0
    assert abs(round(trap_div_i, 2) - 5.3) < 1e-12  # dividiu por (1 + i)
    assert abs((r_approx - r_ex_post) - 1.4) < 1e-12  # informou o erro em p.p.

    return r_ex_post


def verify_ex_05() -> None:
    """Ex. 5: estática comparativa em Y = C + I + G + X - M e falácia de composição."""
    # (a) Carro usado por R$ 60.000 + comissão de R$ 3.000
    delta_c_a = 3000.0
    delta_y_a = delta_c_a
    assert abs(delta_y_a - 3000.0) < 1e-12

    # (b) Governo importa R$ 500 mi em vacinas
    delta_g_b, delta_m_b = 500.0, 500.0
    delta_y_b = delta_g_b - delta_m_b
    assert abs(delta_y_b - 0.0) < 1e-12

    # (c) Montadora estrangeira em território brasileiro exporta R$ 400 mi
    delta_x_c = 400.0
    delta_y_c = delta_x_c
    assert abs(delta_y_c - 400.0) < 1e-12

    # (d) Corte simultâneo de R$ 50 bi no consumo das famílias (ceteris paribus)
    delta_c_d = -50.0
    delta_y_d = delta_c_d
    assert abs(delta_y_d - (-50.0)) < 1e-12


def verify_ex_06() -> float:
    """Ex. 6: cadeia de variação na Curva de Phillips, salário real e desancoragem."""
    u_star = 5.5
    alpha = 0.5
    pi_star = 3.0
    wage_nom_pct = 3.0

    # (a) Aquecimento leva u1 = 3,5% com v1 = 0
    pi_1 = phillips_inflation(pi_star, alpha, 3.5, u_star, 0.0)
    assert abs(pi_1 - 4.0) < 1e-12
    real_wage_change = fisher_real_pct(wage_nom_pct, pi_1)
    assert abs(round(real_wage_change, 2) - (-0.96)) < 1e-12
    assert real_wage_change < 0.0

    # (b) Ano 2 com u2 = u* = 5,5% e choque de custos v2 = +1,5 p.p.
    v_2 = 1.5
    pi_2_anchored = phillips_inflation(pi_star, alpha, u_star, u_star, v_2)
    pi_2_unanchored = phillips_inflation(pi_1, alpha, u_star, u_star, v_2)
    assert abs(pi_2_anchored - 4.5) < 1e-12
    assert abs(pi_2_unanchored - 5.5) < 1e-12

    # (c) Taxa de desemprego u2 para segurar pi_2 = 3,0% sob expectativas desancoradas (4,0%)
    u_2_unanchored = phillips_required_unemployment(pi_star, pi_1, alpha, u_star, v_2)
    assert abs(u_2_unanchored - 10.5) < 1e-12
    # Prova real
    assert abs(phillips_inflation(pi_1, alpha, u_2_unanchored, u_star, v_2) - pi_star) < 1e-12

    # (d) Regime ancorado e custo adicional da desancoragem
    u_2_anchored = phillips_required_unemployment(pi_star, pi_star, alpha, u_star, v_2)
    assert abs(u_2_anchored - 8.5) < 1e-12
    assert abs((u_2_unanchored - u_2_anchored) - 2.0) < 1e-12

    # Via alternativa: decomposição por fonte de excesso de desemprego cíclico
    du_shock = v_2 / alpha
    du_deanchor = (pi_1 - pi_star) / alpha
    assert abs(du_shock - 3.0) < 1e-12
    assert abs(du_deanchor - 2.0) < 1e-12
    assert abs((u_star + du_shock + du_deanchor) - u_2_unanchored) < 1e-12

    # Traps para u2 = 10,5%:
    assert abs(u_2_anchored - 8.5) < 1e-12  # usou expectativas ancoradas (3,0%)
    assert abs((u_2_unanchored - u_star) - 5.0) < 1e-12  # esqueceu de somar u* = 5,5%
    assert abs((u_star + (pi_1 + v_2 - pi_star)) - 8.0) < 1e-12  # não dividiu por alpha = 0,5
    assert abs(phillips_required_unemployment(pi_star, pi_1, alpha, u_star, -v_2) - 4.5) < 1e-12  # inverteu sinal de v2

    return u_2_unanchored


def verify_ex_07() -> None:
    """Ex. 7: avaliação de tese sobre desinflação (9% -> 3%) e IPCA vs. deflator do PIB."""
    # Nível de preços após 9% no Ano 1 e 3% no Ano 2 (base 100 no Ano 0)
    p1 = 100.0 * 1.09
    p2 = p1 * 1.03
    assert abs(p1 - 109.0) < 1e-12
    assert abs(p2 - 112.27) < 1e-12
    assert p2 > p1  # preços continuaram subindo (desinflação, não deflação)

    # Caso 1: deflator acompanha o IPCA (3,0%) -> PIB real cresce +2,91%
    g_real_case1 = fisher_real_pct(6.0, 3.0)
    assert abs(round(g_real_case1, 2) - 2.91) < 1e-12

    # Caso 2: deflator sobe 8,0% (alta de commodities exportadas fora do IPCA) -> recessão real de -1,85%
    g_real_case2 = fisher_real_pct(6.0, 8.0)
    assert abs(round(g_real_case2, 2) - (-1.85)) < 1e-12
    assert g_real_case2 < 0.0


def verify_ex_08() -> None:
    """Ex. 8: construção de economia com PIB nominal >= +10%, PIB real em queda e u caindo >= 1 p.p. com Delta E = 0."""
    # Bens: 100 un. de A a R$ 10 e 100 un. de B a R$ 10 no Ano 1 (base)
    y1_nom = 100.0 * 10.0 + 100.0 * 10.0
    y1_real = y1_nom
    y_star = y1_real
    # Ano 2: 95 un. de A a R$ 12 e 95 un. de B a R$ 12
    y2_nom = 95.0 * 12.0 + 95.0 * 12.0
    y2_real = 95.0 * 10.0 + 95.0 * 10.0
    g_nom = ((y2_nom - y1_nom) / y1_nom) * 100.0
    g_real = ((y2_real - y1_real) / y1_real) * 100.0
    gap2 = output_gap(y2_real, y_star)
    deflator_2 = gdp_deflator(y2_nom, y2_real)

    assert abs(y1_nom - 2000.0) < 1e-12
    assert abs(y2_nom - 2280.0) < 1e-12
    assert abs(y2_real - 1900.0) < 1e-12
    assert abs(g_nom - 14.0) < 1e-12 and g_nom >= 10.0
    assert abs(g_real - (-5.0)) < 1e-12 and g_real < 0.0
    assert abs(gap2 - (-5.0)) < 1e-12 and gap2 < 0.0
    assert abs(deflator_2 - 120.0) < 1e-12

    # Trabalho (PIA = 50 milhões): E constante em 27 mi; 1 mi de desocupados vira desalentado
    pia = 50.0
    e1, u1 = 27.0, 3.0
    l1 = e1 + u1
    e2, u2 = 27.0, 2.0
    l2 = e2 + u2
    rate1 = unemployment_rate(u1, l1)
    rate2 = unemployment_rate(u2, l2)
    drop_pp = rate1 - rate2

    assert abs(rate1 - 10.0) < 1e-12
    assert abs(round(rate2, 2) - 6.90) < 1e-12
    assert abs(round(drop_pp, 2) - 3.10) < 1e-12 and drop_pp >= 1.0
    assert abs(e2 - e1) < 1e-12
    assert abs(participation_rate(l1, pia) - 60.0) < 1e-12
    assert abs(participation_rate(l2, pia) - 58.0) < 1e-12


def verify_ex_09() -> None:
    """Ex. 9: auditoria das 4 falhas de um relatório macroeconômico anual."""
    # Falha 1: dupla contagem na cadeia do aço (150 -> 320 -> 500)
    va_min = 150.0
    va_sid = 320.0 - 150.0
    va_mont = 500.0 - 320.0
    gdp_chain = va_min + va_sid + va_mont
    gross_sum = 150.0 + 320.0 + 500.0
    assert abs(va_sid - 170.0) < 1e-12
    assert abs(va_mont - 180.0) < 1e-12
    assert abs(gdp_chain - 500.0) < 1e-12
    assert abs(gross_sum - 970.0) < 1e-12
    assert abs((gross_sum - gdp_chain) - 470.0) < 1e-12

    # Falha 2: composição trimestral (3%, 3%, 4%, 4%)
    quarters = [3.0, 3.0, 4.0, 4.0]
    pi_linear = sum(quarters)
    pi_exact = compound_inflation_pct(quarters)
    assert abs(pi_linear - 14.0) < 1e-12
    assert abs(round(pi_exact, 2) - 14.75) < 1e-12
    assert abs(round(pi_exact - pi_linear, 2) - 0.75) < 1e-12

    # Falha 3: equação de Fisher para i = 25,0%
    r_claimed = 25.0 - 14.0
    r_exact_on_exact_pi = fisher_real_pct(25.0, pi_exact)
    r_exact_on_linear_pi = fisher_real_pct(25.0, 14.0)
    assert abs(r_claimed - 11.0) < 1e-12
    assert abs(round(r_exact_on_exact_pi, 2) - 8.94) < 1e-12
    assert abs(round(r_exact_on_linear_pi, 2) - 9.65) < 1e-12
    assert abs(round(r_claimed - r_exact_on_exact_pi, 2) - 2.06) < 1e-12

    # Falha 4: desalento com ocupação estagnada (E = 45 mi; L cai de 50 para 48 mi)
    e0, l0 = 45.0, 50.0
    e1, l1 = 45.0, 48.0
    u0, u1 = l0 - e0, l1 - e1
    assert abs(u0 - 5.0) < 1e-12 and abs(u1 - 3.0) < 1e-12
    assert abs(unemployment_rate(u0, l0) - 10.0) < 1e-12
    assert abs(unemployment_rate(u1, l1) - 6.25) < 1e-12
    assert abs((e1 - e0) - 0.0) < 1e-12


def verify_ex_10() -> None:
    """Ex. 10: verificação numérica de debt deflation na avaliação da tese sobre deflação."""
    # Com i = 0% e deflação de -3,0%, o juro real sobe para +3,09%
    r_zero_i = fisher_real_pct(0.0, -3.0)
    assert abs(round(r_zero_i, 2) - 3.09) < 1e-12

    # Dívida prefixada a i = 4,0% sob pi = -3,0% -> r = +7,22%
    r_debt = fisher_real_pct(4.0, -3.0)
    assert abs(round(r_debt, 2) - 7.22) < 1e-12

    # Comparação com meta positiva de 2,5% e i = 0% -> r = -2,44%
    r_pos_target = fisher_real_pct(0.0, 2.5)
    assert abs(round(r_pos_target, 2) - (-2.44)) < 1e-12
    assert abs(round(r_zero_i - r_pos_target, 2) - 5.53) < 1e-12


def verify_ex_11() -> None:
    """Ex. 11: dois cenários distintos com mesma inflação de 5,0% e desinflação em 1 vs. 2 anos."""
    u_star = 6.0
    alpha = 0.5
    pi_e1 = 3.0
    pi_target = 3.0
    pi_obs = 5.0

    # (a) Cenário A: choque de demanda positivo (v1 = 0) gerando pi1 = 5,0%
    u1_a = phillips_required_unemployment(pi_obs, pi_e1, alpha, u_star, 0.0)
    assert abs(u1_a - 2.0) < 1e-12
    assert u1_a < u_star
    real_wage_a = fisher_real_pct(3.0, pi_obs)
    assert abs(round(real_wage_a, 2) - (-1.90)) < 1e-12

    # (b) Cenário B: estagflação (u1 = 8,0% > u*, v1 = +3,0 p.p.) gerando pi1 = 5,0%
    u1_b = 8.0
    v1_b = (pi_obs - pi_e1) + alpha * (u1_b - u_star)
    assert abs(v1_b - 3.0) < 1e-12
    assert abs(phillips_inflation(pi_e1, alpha, u1_b, u_star, v1_b) - pi_obs) < 1e-12

    # (c) Desinflação em 1 ano sob expectativas desancoradas (pi_2^e = 5,0%, v2 = 0)
    u2_shock = phillips_required_unemployment(pi_target, pi_obs, alpha, u_star, 0.0)
    assert abs(u2_shock - 10.0) < 1e-12
    excess_1yr = u2_shock - u_star
    assert abs(excess_1yr - 4.0) < 1e-12

    # Via alternativa: desinflação gradual em 2 anos (5% -> 4% -> 3%)
    u2_grad = phillips_required_unemployment(4.0, 5.0, alpha, u_star, 0.0)
    u3_grad = phillips_required_unemployment(3.0, 4.0, alpha, u_star, 0.0)
    assert abs(u2_grad - 8.0) < 1e-12
    assert abs(u3_grad - 8.0) < 1e-12
    excess_2yr = (u2_grad - u_star) + (u3_grad - u_star)
    assert abs(excess_2yr - excess_1yr) < 1e-12


def verify_ex_12() -> None:
    """Ex. 12 (Síntese integradora): dossiê completo 2023-2024 integrando cap00 a cap03."""
    # Produto e Deflator
    y_nom_23, y_star_23, def_23 = 2000.0, 2000.0, 100.0
    y_nom_24, y_star_24, def_24 = 2077.6, 2000.0, 106.0

    y_real_23 = (y_nom_23 / def_23) * 100.0
    y_real_24 = (y_nom_24 / def_24) * 100.0
    assert abs(y_real_23 - 2000.0) < 1e-12
    assert abs(y_real_24 - 1960.0) < 1e-12

    g_nom_24 = ((y_nom_24 - y_nom_23) / y_nom_23) * 100.0
    g_real_24 = ((y_real_24 - y_real_23) / y_real_23) * 100.0
    gap_24 = output_gap(y_real_24, y_star_24)
    assert abs(g_nom_24 - 3.88) < 1e-12
    assert abs(g_real_24 - (-2.0)) < 1e-12
    assert abs(gap_24 - (-2.0)) < 1e-12

    # IPCA trimestral 2024: 2,0%, 3,0%, 2,0%, 1,5%
    ipca_q = [2.0, 3.0, 2.0, 1.5]
    ipca_linear = sum(ipca_q)
    ipca_exact = compound_inflation_pct(ipca_q)
    assert abs(ipca_linear - 8.5) < 1e-12
    assert abs(round(ipca_exact, 2) - 8.77) < 1e-12
    assert abs(round(ipca_exact - ipca_linear, 2) - 0.27) < 1e-12

    # Juros e salários reais (título prefixado i = 12,0%, pi^e = 4,0%, reajuste salarial nominal = 5,0%)
    i_nom = 12.0
    pi_e_24 = 4.0
    wage_nom_24 = 5.0
    r_ex_ante = fisher_real_pct(i_nom, pi_e_24)
    r_ex_post = fisher_real_pct(i_nom, ipca_exact)
    r_approx = i_nom - ipca_exact
    real_wage_24 = fisher_real_pct(wage_nom_24, ipca_exact)

    assert abs(round(r_ex_ante, 2) - 7.69) < 1e-12
    assert abs(round(r_ex_post, 2) - 2.97) < 1e-12
    assert abs(round(r_approx, 2) - 3.23) < 1e-12
    assert abs(round(r_approx - r_ex_post, 2) - 0.26) < 1e-12
    assert abs(round(real_wage_24, 2) - (-3.46)) < 1e-12

    # Mercado de trabalho (PIA = 100 mi)
    pia = 100.0
    e_23, u_23 = 76.0, 4.0
    l_23 = e_23 + u_23
    e_24, u_24 = 69.0, 6.0
    l_24 = e_24 + u_24

    assert abs(l_23 - 80.0) < 1e-12
    assert abs(l_24 - 75.0) < 1e-12
    assert abs(participation_rate(l_23, pia) - 80.0) < 1e-12
    assert abs(participation_rate(l_24, pia) - 75.0) < 1e-12
    assert abs(unemployment_rate(u_23, l_23) - 5.0) < 1e-12
    assert abs(unemployment_rate(u_24, l_24) - 8.0) < 1e-12

    discouraged = l_23 - l_24
    assert abs(discouraged - 5.0) < 1e-12
    u_if_no_discouraged = unemployment_rate(u_24 + discouraged, l_23)
    assert abs(u_if_no_discouraged - 13.75) < 1e-12

    # Curva de Phillips em 2024: u* = 5,0%, alpha = 0,5, pi^e = 4,0%, u = 8,0%
    u_star = 5.0
    alpha = 0.5
    v_24 = ipca_exact - (pi_e_24 - alpha * (8.0 - u_star))
    assert abs(round(v_24, 2) - 6.27) < 1e-12
    assert abs(phillips_inflation(pi_e_24, alpha, 8.0, u_star, v_24) - ipca_exact) < 1e-12
    assert v_24 > 0.0 and gap_24 < 0.0


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-01.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed = json.loads(raw)
    checked = 0
    if isinstance(parsed, dict):
        for bid, entry in parsed.items():
            if bid in computed_by_block_id:
                expected = float(entry["expected"])
                tol = max(1e-6, float(entry.get("tol_abs", 1e-6)))
                got = computed_by_block_id[bid]
                assert math.isclose(got, expected, abs_tol=1e-6), (
                    f"{bid}: expected {expected}, got {got} (tol_abs={tol})"
                )
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                tol = max(1e-6, float(item.get("tol_abs", 1e-6)))
                got = computed_by_block_id[bid]
                assert math.isclose(got, expected, abs_tol=1e-6), (
                    f"{bid}: expected {expected}, got {got} (tol_abs={tol})"
                )
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    ex01_g_real = verify_ex_01()
    ex02_pi_year = verify_ex_02()
    ex03_u1 = verify_ex_03()
    ex04_r_ex_post = verify_ex_04()
    verify_ex_05()
    ex06_u2 = verify_ex_06()
    verify_ex_07()
    verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    verify_ex_11()
    verify_ex_12()

    validate_env_numeric_checks({
        "pratica-parte-01-ex-01": ex01_g_real,
        "pratica-parte-01-ex-02": ex02_pi_year,
        "pratica-parte-01-ex-03": ex03_u1,
        "pratica-parte-01-ex-04": ex04_r_ex_post,
        "pratica-parte-01-ex-06": ex06_u2,
    })
    print("pratica_parte_01_verify.py: todas as 12 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
