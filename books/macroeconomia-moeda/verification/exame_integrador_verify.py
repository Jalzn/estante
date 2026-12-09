from __future__ import annotations

import json
import math
import os


def fisher_exact_pct(i_pct: float, pi_pct: float) -> float:
    """Equação exata de Fisher (2.2) em %: r = ((1 + i)/(1 + pi) - 1) * 100."""
    return (((1.0 + i_pct / 100.0) / (1.0 + pi_pct / 100.0)) - 1.0) * 100.0


def phillips_curve(pi_e: float, u: float, u_star: float, alpha: float, supply_shock: float = 0.0) -> float:
    """Curva de Phillips com expectativas (3.3): pi = pi^e - alpha*(u - u*) + v."""
    return pi_e - alpha * (u - u_star) + supply_shock


def taylor_rule(
    r_star: float,
    pi_star: float,
    pi_t: float,
    output_gap: float,
    phi_pi: float = 1.5,
    phi_y: float = 0.5,
) -> float:
    """Regra de Taylor (7.1): i_t = r* + pi* + phi_pi*(pi_t - pi*) + phi_y*y_gap (em %)."""
    return r_star + pi_star + phi_pi * (pi_t - pi_star) + phi_y * output_gap


def zero_coupon_price(face_value: float, rate_pct: float, years: int) -> float:
    """Equação (6.1): preço de título prefixado zero-cupom P = F / (1 + i)^n."""
    return face_value / ((1.0 + rate_pct / 100.0) ** years)


def urv_average_wage(w_peak: float, monthly_pi_pct: float, n_months: int) -> float:
    """Equação (8.1): média real salarial no ciclo de n meses sob inflação mensal constante."""
    factor = 1.0 + monthly_pi_pct / 100.0
    return sum(w_peak / (factor ** k) for k in range(n_months)) / n_months


def annualized_inflation_pct(monthly_pi_pct: float, months: int = 12) -> float:
    """Equação (2.1): inflação acumulada/anualizada em %."""
    return (((1.0 + monthly_pi_pct / 100.0) ** months) - 1.0) * 100.0


def primary_stabilizing_pct(b_prev_pct: float, r_pct: float, g_pct: float) -> float:
    """Equação (11.2): s* = ((r - g)/(1 + g)) * b_{t-1} (em % do PIB)."""
    r = r_pct / 100.0
    g = g_pct / 100.0
    return ((r - g) / (1.0 + g)) * b_prev_pct


def real_exchange_rate(nominal_e: float, p_foreign: float, p_domestic: float) -> float:
    """Equação (12.1): epsilon = E * (P* / P)."""
    return nominal_e * (p_foreign / p_domestic)


def uip_spot_exchange(expected_e: float, i_dom_pct: float, i_for_pct: float, risk_pct: float) -> float:
    """Equação (12.2) resolvida para E: E = E^e / (1 + i - i* - rho)."""
    diff = (i_dom_pct - i_for_pct - risk_pct) / 100.0
    return expected_e / (1.0 + diff)


def terms_of_trade(p_x: float, p_m: float) -> float:
    """Equação (14.1): ToT = (P_X / P_M) * 100."""
    return (p_x / p_m) * 100.0


def verify_ex_01() -> float:
    """Ex. 1: Criação bancária de crédito, PIB real/deflator, Fisher exata e alavancagem pós-calote."""
    # Balanço inicial: Res 60, Tít 140, Emp 600 -> Ativo 800; Dep 720, PL 80
    res_0, bonds_0, loans_0, dep_0, eq_0 = 60.0, 140.0, 600.0, 720.0, 80.0
    assets_0 = res_0 + bonds_0 + loans_0
    assert abs(assets_0 - 800.0) < 1e-12
    assert abs(assets_0 - (dep_0 + eq_0)) < 1e-12
    l_0 = assets_0 / eq_0
    assert abs(l_0 - 10.0) < 1e-12

    # (a) Novos empréstimos de R$ 200 bi -> Emp 800, Ativo 1000, Dep 920, PL 80
    new_loans = 200.0
    loans_1 = loans_0 + new_loans
    assets_1 = assets_0 + new_loans
    dep_1 = dep_0 + new_loans
    l_1 = assets_1 / eq_0
    assert abs(loans_1 - 800.0) < 1e-12
    assert abs(assets_1 - 1000.0) < 1e-12
    assert abs(dep_1 - 920.0) < 1e-12
    assert abs(l_1 - 12.5) < 1e-12

    # (b) PIB nominal 2000 -> 2266 (+13,30%), deflator 100 -> 110 (+10,0%)
    y_nom_0, y_nom_1, defl_1 = 2000.0, 2266.0, 110.0
    y_real_1 = (y_nom_1 / defl_1) * 100.0
    g_nom = ((y_nom_1 / y_nom_0) - 1.0) * 100.0
    g_real = ((y_real_1 / y_nom_0) - 1.0) * 100.0
    r_loan = fisher_exact_pct(15.0, 10.0)
    assert abs(y_real_1 - 2060.0) < 1e-12
    assert abs(round(g_nom, 2) - 13.30) < 1e-12
    assert abs(round(g_real, 2) - 3.00) < 1e-12
    assert abs(round(r_loan, 2) - 4.55) < 1e-12

    # (c) Calote de 5,0% da carteira de empréstimos (R$ 800 bi) -> perda de R$ 40 bi
    loss = 0.05 * loans_1
    assets_2 = assets_1 - loss
    eq_2 = eq_0 - loss
    l_2 = assets_2 / eq_2
    assert abs(loss - 40.0) < 1e-12
    assert abs(assets_2 - 960.0) < 1e-12
    assert abs(eq_2 - 40.0) < 1e-12
    assert abs(l_2 - 24.0) < 1e-12

    # Sanity check: razão de capital cai de 8,0% para 4,17% (= 1/24)
    assert abs(round((eq_2 / assets_2) * 100.0, 2) - 4.17) < 1e-12

    # Traps para L_2 = 24,0:
    assert abs((assets_1 / eq_2) - 25.0) < 1e-12  # não abateu perda do Ativo
    assert abs(l_1 - 12.5) < 1e-12  # alavancagem antes do calote
    assert abs(round((assets_1 - 0.05 * assets_1) / (eq_0 - 0.05 * assets_1), 2) - 31.67) < 1e-12  # 5% sobre Ativo total
    assert abs((dep_1 / eq_2) - 23.0) < 1e-12  # Passivo/PL em vez de Ativo/PL
    assert abs(round((assets_1 - 0.05 * loans_0) / (eq_0 - 0.05 * loans_0), 2) - 19.40) < 1e-12  # 5% só sobre carteira antiga

    return round(l_2, 2)


def verify_ex_02() -> None:
    """Ex. 2: Verificação dos dados oficiais de M2/M1 no Brasil (dez. 2024, cap04-chart-composicao-m1)."""
    # Papel-moeda 0,31 tri; Depósitos à vista 0,37 tri; Poupança 1,04 tri; Depósitos a prazo/títulos 4,95 tri
    c_pub, d_vista, poup, d_prazo = 0.31, 0.37, 1.04, 4.95
    m1 = c_pub + d_vista
    m2 = m1 + poup + d_prazo
    share_c_pub_m2 = (c_pub / m2) * 100.0
    share_bank_m2 = ((m2 - c_pub) / m2) * 100.0
    assert abs(round(m1, 2) - 0.68) < 1e-12
    assert abs(round(m2, 2) - 6.67) < 1e-12
    assert abs(round(share_c_pub_m2, 2) - 4.65) < 1e-12
    assert abs(round(share_bank_m2, 2) - 95.35) < 1e-12


def verify_ex_03() -> float:
    """Ex. 3: Curva de Phillips -> Regra de Taylor -> Paridade descoberta de juros (E_2 = R$ 5,50)."""
    pi_e, pi_star, r_star, alpha, u_star = 3.0, 3.0, 4.0, 0.5, 6.0
    i_star, rho, e_exp = 4.25, 2.00, 5.72

    # (a) Choque positivo de demanda: u_1 = 4,0%, v_1 = 0, y_gap = +2,0%
    pi_1 = phillips_curve(pi_e, 4.0, u_star, alpha, 0.0)
    i_1 = taylor_rule(r_star, pi_star, pi_1, 2.0, phi_pi=1.5, phi_y=0.5)
    e_1 = uip_spot_exchange(e_exp, i_1, i_star, rho)
    assert abs(pi_1 - 4.0) < 1e-12
    assert abs(i_1 - 9.50) < 1e-12
    assert abs(round(e_1, 2) - 5.54) < 1e-12

    # (b) Choque adverso de oferta: u_2 = 7,0%, v_2 = +3,0 p.p., y_gap = -1,0%, pi^e = 3,0%
    pi_2 = phillips_curve(pi_e, 7.0, u_star, alpha, 3.0)
    i_2 = taylor_rule(r_star, pi_star, pi_2, -1.0, phi_pi=1.5, phi_y=0.5)
    r_2 = fisher_exact_pct(i_2, pi_2)
    assert abs(pi_2 - 5.50) < 1e-12
    assert abs(i_2 - 10.25) < 1e-12
    assert abs(round(r_2, 2) - 4.50) < 1e-12

    # (c) Paridade de juros com i_2 = 10,25%, i* = 4,25%, rho = 2,00%, E^e = 5,72
    diff_2 = i_2 - i_star - rho
    e_2 = uip_spot_exchange(e_exp, i_2, i_star, rho)
    assert abs(diff_2 - 4.00) < 1e-12
    assert abs(e_2 - 5.50) < 1e-12

    # (d) Desancoragem: se pi^e salta para 5,0% sob o mesmo choque de oferta
    pi_2_unanch = phillips_curve(5.0, 7.0, u_star, alpha, 3.0)
    i_2_unanch = taylor_rule(r_star, pi_star, pi_2_unanch, -1.0, phi_pi=1.5, phi_y=0.5)
    assert abs(pi_2_unanch - 7.50) < 1e-12
    assert abs(i_2_unanch - 13.25) < 1e-12

    # Sanity check: (E^e - E_2)/E_2 = (5,72 - 5,50)/5,50 = 4,00% = i_2 - i* - rho
    assert abs(((e_exp - e_2) / e_2) * 100.0 - 4.00) < 1e-12

    # Traps para E_2 = 5,50:
    assert abs(round(e_exp * (1.0 + diff_2 / 100.0), 2) - 5.95) < 1e-12  # multiplicou em vez de dividir
    assert abs(round(uip_spot_exchange(e_exp, i_2, i_star, 0.0), 2) - 5.40) < 1e-12  # omitiu prêmio de risco rho
    i_2_no_gap = taylor_rule(r_star, pi_star, pi_2, 0.0, phi_pi=1.5, phi_y=0.5)
    assert abs(round(uip_spot_exchange(e_exp, i_2_no_gap, i_star, rho), 2) - 5.47) < 1e-12  # omitiu hiato negativo
    assert abs(round(e_1, 2) - 5.54) < 1e-12  # usou i_1 do item (a)
    assert abs(round(uip_spot_exchange(e_exp, i_2, 0.0, 0.0), 2) - 5.19) < 1e-12  # omitiu i* e rho

    return round(e_2, 2)


def verify_ex_04() -> None:
    """Ex. 4: Auditoria de boletim fiscal (PIB real vs. nominal, desalento e multiplicador)."""
    # PIB nominal sobe de 1000 para 1120 (+12%), deflator sobe de 100 para 110 (+10%) -> PIB real = 1018,18 (+1,82%)
    y_real_1 = (1120.0 / 110.0) * 100.0
    g_real = ((y_real_1 / 1000.0) - 1.0) * 100.0
    assert abs(round(y_real_1, 2) - 1018.18) < 1e-12
    assert abs(round(g_real, 2) - 1.82) < 1e-12

    # Desemprego aparente cai quando 2 milhões viram desalentados:
    # Inicial: E = 90 mi, U = 10 mi (L = 100 mi -> u = 10,0%).
    # 2 mi desistem de procurar: E = 90 mi, U = 8 mi (L = 98 mi -> u = 8,16%), mas emprego E não subiu!
    u_0 = (10.0 / 100.0) * 100.0
    u_1 = (8.0 / 98.0) * 100.0
    assert abs(u_0 - 10.0) < 1e-12
    assert abs(round(u_1, 2) - 8.16) < 1e-12

    # Multiplicador simples k = 1 / (1 - c(1 - t)) com c = 0,75, t = 0,20 -> k = 2,50
    # vs. pleno emprego com BC reativo (k_efetivo ~ 0,50, cap10-chart-multiplicador-regimes)
    k_simple = 1.0 / (1.0 - 0.75 * (1.0 - 0.20))
    assert abs(k_simple - 2.50) < 1e-12


def verify_ex_05() -> None:
    """Ex. 5: Choque de juros em títulos de 10 anos (SVB/cap06) e separação liquidez vs. aperto monetário."""
    # Ilustração de título de 10 anos quando taxa sobe de 1,5% para 4,5% -> queda de 25,27%
    p_before = zero_coupon_price(100.0, 1.5, 10)
    p_after = zero_coupon_price(100.0, 4.5, 10)
    drop_pct = ((p_after / p_before) - 1.0) * 100.0
    assert abs(round(p_before, 2) - 86.17) < 1e-12
    assert abs(round(p_after, 2) - 64.39) < 1e-12
    assert abs(round(drop_pct, 2) - (-25.27)) < 1e-12

    # Fed Funds 2021 (0,08%) -> 2023 (5,02%): alta de +4,94 p.p. (cap09-chart-fed-zlb)
    assert abs(round(5.02 - 0.08, 2) - 4.94) < 1e-12


def verify_ex_06() -> float:
    """Ex. 6: Regra de Taylor + Fisher + Dinâmica da Dívida Pública (r < g -> r > g)."""
    b_0 = 70.0
    pi_star = 3.0

    # (a) Regime benigno: r* = 2,5%, pi = 3,0%, y_gap = 0,0%, g = 3,5%
    i_0 = taylor_rule(2.5, pi_star, 3.0, 0.0, phi_pi=1.5, phi_y=0.5)
    r_0 = fisher_exact_pct(i_0, 3.0)
    s_0_star = primary_stabilizing_pct(b_0, r_0, 3.5)
    assert abs(i_0 - 5.50) < 1e-12
    assert abs(round(r_0, 2) - 2.43) < 1e-12
    assert abs(round(s_0_star, 2) - (-0.73)) < 1e-12

    # (b) Choque inflacionário e fiscal: r* = 4,0%, pi = 7,0%, y_gap = 0,0%, g = 1,5%
    i_1 = taylor_rule(4.0, pi_star, 7.0, 0.0, phi_pi=1.5, phi_y=0.5)
    r_1 = fisher_exact_pct(i_1, 7.0)
    s_1_star = primary_stabilizing_pct(b_0, r_1, 1.5)
    swing = s_1_star - s_0_star
    assert abs(i_1 - 13.00) < 1e-12
    assert abs(round(r_1, 2) - 5.61) < 1e-12
    assert abs(round(s_1_star, 2) - 2.83) < 1e-12
    assert abs(round(swing, 2) - 3.56) < 1e-12

    # (c) Mantendo déficit primário s_1 = -1,00% do PIB
    b_1 = b_0 + s_1_star - (-1.00)
    assert abs(round(b_1, 2) - 73.83) < 1e-12

    # Sanity check via fatores compostos diretos: ((1,13 / (1,07 * 1,015)) - 1) * 70
    s_1_alt = ((1.13 / (1.07 * 1.015)) - 1.0) * b_0
    assert abs(s_1_alt - s_1_star) < 1e-12

    # Checagem de arredondamento intermediário de 2 casas (r_1 = 5,61%) dentro da tolerância +/- 0,015:
    s_1_from_rounded = primary_stabilizing_pct(b_0, round(r_1, 2), 1.5)
    assert abs(s_1_from_rounded - round(s_1_star, 2)) < 0.015

    # Traps para s_1* = 2,83% do PIB:
    assert abs(round(primary_stabilizing_pct(b_0, i_1 - 7.0, 1.5), 2) - 3.10) < 1e-12  # Fisher linear r = 6%
    assert abs(round(((r_1 - 1.5) / 100.0) * b_0, 2) - 2.88) < 1e-12  # omitiu (1 + g)
    i_old_rstar = taylor_rule(2.5, pi_star, 7.0, 0.0, phi_pi=1.5, phi_y=0.5)
    r_old_rstar = fisher_exact_pct(i_old_rstar, 7.0)
    assert abs(round(primary_stabilizing_pct(b_0, r_old_rstar, 1.5), 2) - 1.87) < 1e-12  # esqueceu alta de r*
    assert abs(round(primary_stabilizing_pct(b_0, i_1, 1.5), 2) - 7.93) < 1e-12  # usou taxa nominal i_1
    assert abs(round(s_0_star, 2) - (-0.73)) < 1e-12  # informou s_0* do item (a)

    return round(s_1_star, 2)


def verify_ex_07() -> float:
    """Ex. 7: Alavancagem L=25 (Minsky), choque de juros 2,5% -> 5,0% em títulos de 10 anos e insolvência."""
    assets, eq = 250.0, 10.0
    res, bonds, mortgages = 20.0, 100.0, 130.0
    assert abs((res + bonds + mortgages) - assets) < 1e-12
    leverage = assets / eq
    assert abs(leverage - 25.0) < 1e-12

    # (a) Título zero-cupom de 10 anos: taxa sobe de 2,5% para 5,0%
    p_0 = zero_coupon_price(100.0, 2.5, 10)
    p_1 = zero_coupon_price(100.0, 5.0, 10)
    drop_abs_pct = ((1.0 - (p_1 / p_0)) * 100.0)
    bond_loss_bi = bonds * (drop_abs_pct / 100.0)
    eq_after_rates = eq - bond_loss_bi
    assert abs(round(p_0, 2) - 78.12) < 1e-12
    assert abs(round(p_1, 2) - 61.39) < 1e-12
    assert abs(round(drop_abs_pct, 2) - 21.41) < 1e-12
    assert abs(round(bond_loss_bi, 2) - 21.41) < 1e-12
    assert abs(round(eq_after_rates, 2) - (-11.41)) < 1e-12

    # (b) Limiar de insolvência 1/L = 4,00%; cenário alternativo de calote 6% sobre 130 bi + fire sale 3 bi
    insolvency_threshold_pct = (1.0 / leverage) * 100.0
    alt_loss = 0.06 * mortgages + 3.0
    eq_after_alt = eq - alt_loss
    assert abs(insolvency_threshold_pct - 4.00) < 1e-12
    assert abs(round(alt_loss, 2) - 10.80) < 1e-12
    assert abs(round(eq_after_alt, 2) - (-0.80)) < 1e-12

    # Sanity check: (1,025 / 1,05)^10 = 0,785861 -> queda de 21,41%
    assert abs(round((1.0 - (1.025 / 1.05) ** 10) * 100.0, 2) - 21.41) < 1e-12

    # Checagem de arredondamento intermediário de 2 casas (P_0 = 78,12; P_1 = 61,39) dentro de +/- 0,03:
    drop_from_rounded = (1.0 - round(p_1, 2) / round(p_0, 2)) * 100.0
    assert abs(drop_from_rounded - round(drop_abs_pct, 2)) < 0.03

    # Traps para 21,41%:
    assert abs(10.0 * (5.0 - 2.5) - 25.0) < 1e-12  # aproximação linear 10 * 2,5 p.p.
    assert abs(round(((p_0 / p_1) - 1.0) * 100.0, 2) - 27.25) < 1e-12  # dividiu pelo preço final P_1
    assert abs(round(p_0 - p_1, 2) - 16.73) < 1e-12  # diferença de pontos de face sem dividir por P_0
    assert abs(insolvency_threshold_pct - 4.0) < 1e-12  # informou 1/L do item (b)
    assert abs(5.0 - 2.5 - 2.5) < 1e-12  # informou variação da taxa em p.p.

    return round(drop_abs_pct, 2)


def verify_ex_08() -> None:
    """Ex. 8: Auditoria de plano de estabilização defeituoso (30%/mês, pico vs. média, âncora cambial)."""
    pi_m = 30.0
    pi_ann = annualized_inflation_pct(pi_m, 12)
    assert abs(round(pi_ann) - 2230) < 1e-12

    # Salário trimestral (n=3) sob 30%/mês com pico 1690 -> média real = 1330, choque do pico = +27,07%
    w_bar = urv_average_wage(1690.0, pi_m, 3)
    peak_shock = ((1690.0 / w_bar) - 1.0) * 100.0
    assert abs(w_bar - 1330.0) < 1e-12
    assert abs(round(peak_shock, 2) - 27.07) < 1e-12

    # Apreciação real com câmbio fixo E = 1,00 quando P dobra (100 -> 200) e P* sobe 5% (100 -> 105)
    eps_1 = real_exchange_rate(1.00, 105.0, 200.0)
    assert abs(round(eps_1, 3) - 0.525) < 1e-12


def verify_ex_09() -> None:
    """Ex. 9: Verificação dos dados empíricos de ZLB/QE e reversão pós-2020 (cap09 e cap11)."""
    # EUA: Fed Funds 0,13% (2015) vs 5,14% (2024); CPI 0,1% (2015) vs 8,0% (2022) e 2,9% (2024)
    r_us_2015 = fisher_exact_pct(0.13, 0.1)
    r_us_2022 = fisher_exact_pct(1.68, 8.0)
    r_us_2024 = fisher_exact_pct(5.14, 2.9)
    assert abs(round(r_us_2015, 2) - 0.03) < 1e-12
    assert abs(round(r_us_2022, 2) - (-5.85)) < 1e-12
    assert abs(round(r_us_2024, 2) - 2.18) < 1e-12

    # Dívida 100% do PIB com g = 2,0%: sob r = 0,0%, s* = -1,96%; sob r = 4,0%, s* = +1,96% (guinada de 3,92 p.p.)
    s_low = primary_stabilizing_pct(100.0, 0.0, 2.0)
    s_high = primary_stabilizing_pct(100.0, 4.0, 2.0)
    assert abs(round(s_low, 2) - (-1.96)) < 1e-12
    assert abs(round(s_high, 2) - 1.96) < 1e-12
    assert abs(round(s_high - s_low, 2) - 3.92) < 1e-12


def verify_ex_10() -> float:
    """Ex. 10: Termos de troca, Trilema da Economia Aberta e câmbio real (epsilon_1 = 5,60)."""
    e_0, p_0, p_star_0 = 5.00, 100.0, 100.0
    eps_0 = real_exchange_rate(e_0, p_star_0, p_0)
    assert abs(eps_0 - 5.00) < 1e-12

    # (a) Termos de troca: P_X cai 20% (80) e P_M sobe 5% (105)
    tot_1 = terms_of_trade(80.0, 105.0)
    tot_drop = ((tot_1 / 100.0) - 1.0) * 100.0
    assert abs(round(tot_1, 2) - 76.19) < 1e-12
    assert abs(round(tot_drop, 2) - (-23.81)) < 1e-12

    # (b) Sob câmbio fixo + livre mobilidade: i* sobe de 3,0% para 5,0% (+2,0 p.p.) e rho sobe de 2,0% para 3,5%
    i_peg_0 = 3.0 + 2.0
    i_peg_1 = 5.0 + 3.5
    assert abs(i_peg_0 - 5.0) < 1e-12
    assert abs(i_peg_1 - 8.5) < 1e-12
    assert abs((i_peg_1 - i_peg_0) - 3.5) < 1e-12

    # (c) Sob câmbio flutuante: E deprecia 25% (5,00 -> 6,25), P sobe 15% (115), P* sobe 3% (103)
    e_1, p_1, p_star_1 = 6.25, 115.0, 103.0
    eps_1 = real_exchange_rate(e_1, p_star_1, p_1)
    real_dep_pct = ((eps_1 / eps_0) - 1.0) * 100.0
    assert abs(round(eps_1, 2) - 5.60) < 1e-12
    assert abs(round(real_dep_pct, 2) - 11.96) < 1e-12

    # Sanity check: (1,25 * 1,03 / 1,15) - 1 = +11,96%
    assert abs(round(((1.25 * 1.03 / 1.15) - 1.0) * 100.0, 2) - 11.96) < 1e-12

    # (d) Reservas Brasil (cap14-chart-reservas-brasil): US$ 37,8 bi (2002) -> US$ 329,7 bi (2024) = 8,72x
    assert abs(round(329.7 / 37.8, 2) - 8.72) < 1e-12

    # Traps para epsilon_1 = 5,60:
    assert abs(e_1 - 6.25) < 1e-12  # informou câmbio nominal E_1
    assert abs(round(e_1 * (p_1 / p_star_1), 2) - 6.98) < 1e-12  # inverteu razão para P/P*
    assert abs(round(e_1 * (100.0 / p_1), 2) - 5.43) < 1e-12  # omitiu inflação externa P*
    assert abs(round(e_0 * (1.0 + 0.25 + 0.03 - 0.15), 2) - 5.65) < 1e-12  # aproximação linear
    assert abs(round(tot_1, 2) - 76.19) < 1e-12  # informou ToT_1 do item (a)

    return round(eps_1, 2)


def verify_ex_11() -> None:
    """Ex. 11: Dados empíricos da síntese brasileira 1980–2024 (cap01, cap08, cap14)."""
    # PIB per capita PPC (cap01-chart-pib-comparado, mil US$ constantes):
    # Brasil: 13,3 (1980) -> 19,1 (2023): +43,6%
    # Coreia do Sul: 6,2 (1980) -> 54,0 (2023): 8,71x
    # China: 0,8 (1980) -> 22,7 (2023): 28,38x
    assert abs(round(((19.1 / 13.3) - 1.0) * 100.0, 1) - 43.6) < 1e-12
    assert abs(round(54.0 / 6.2, 2) - 8.71) < 1e-12
    assert abs(round(22.7 / 0.8, 1) - 28.4) < 1e-12

    # Plano Real (cap08-chart-plano-real): IPCA mensal 47,43% (jun/94) -> 1,86% (ago/94) -> 0,47% (dez/96)
    assert abs(round(annualized_inflation_pct(47.43, 12)) - 10445) < 1e-12
    # Reservas Brasil (cap14-chart-reservas-brasil): 44,6 bi (1998) -> 352,0 bi (2011) -> 329,7 bi (2024)
    assert abs(round(352.0 / 44.6, 2) - 7.89) < 1e-12


def verify_ex_12() -> None:
    """Ex. 12: Auditoria soberano-bancária Zona do Euro vs. emissor soberano (cap04, cap06, cap11, cap14)."""
    # DBGG Brasil 2024: 76,5% do PIB (cap11-chart-divida-brasil)
    # Ilustração de spread soberano: se prêmio de risco salta +5,0 p.p. elevando r de 2,0% para 7,0%
    # sob g = -1,0% e b = 120% do PIB (caso de crise periférica europeia), s* sobe de 3,64% para 9,70% do PIB!
    s_before = primary_stabilizing_pct(120.0, 2.0, -1.0)
    s_after = primary_stabilizing_pct(120.0, 7.0, -1.0)
    assert abs(round(s_before, 2) - 3.64) < 1e-12
    assert abs(round(s_after, 2) - 9.70) < 1e-12
    assert abs(round(s_after - s_before, 2) - 6.06) < 1e-12


def verify_ex_13() -> float:
    """Ex. 13: Estabilização integrada (URV, Olivera-Tanzi e dinâmica da dívida pública -> b_1 = 72,71%)."""
    pi_m_pre = 30.0
    t_leg = 20.0
    g_pre = 18.0
    b_0 = 72.0

    # (a) Pré-reforma: inflação anualizada, Olivera-Tanzi (atraso 2 meses) e déficit primário
    pi_ann_pre = annualized_inflation_pct(pi_m_pre, 12)
    t_pre = t_leg / ((1.0 + pi_m_pre / 100.0) ** 2)
    s_pre = t_pre - g_pre
    assert abs(round(pi_ann_pre) - 2230) < 1e-12
    assert abs(round(t_pre, 2) - 11.83) < 1e-12
    assert abs(round(s_pre, 2) - (-6.17)) < 1e-12

    # (b) Conversão salarial neutra em URV: w_pico = 1690, n = 3, pi_m = 30%
    w_peak = 1690.0
    steps = [w_peak / (1.30 ** k) for k in range(3)]
    assert abs(steps[0] - 1690.0) < 1e-12
    assert abs(steps[1] - 1300.0) < 1e-12
    assert abs(steps[2] - 1000.0) < 1e-12
    w_bar = urv_average_wage(w_peak, pi_m_pre, 3)
    assert abs(w_bar - 1330.0) < 1e-12

    # (c) Pós-reforma: inflação cai para 0,5%/mês (atraso 2 meses), gasto cai para 17,0% do PIB
    pi_m_post = 0.5
    pi_ann_post = annualized_inflation_pct(pi_m_post, 12)
    t_post = t_leg / ((1.0 + pi_m_post / 100.0) ** 2)
    olivera_gain = t_post - t_pre
    g_post = 17.0
    s_post = t_post - g_post
    assert abs(round(pi_ann_post, 2) - 6.17) < 1e-12
    assert abs(round(t_post, 2) - 19.80) < 1e-12
    assert abs(round(olivera_gain, 2) - 7.97) < 1e-12
    assert abs(round(s_post, 2) - 2.80) < 1e-12

    # Dinâmica da dívida no 1.º ano pós-estabilização: r = 7,5%, g = 2,5%, b_0 = 72,0%
    r_post, g_real_post = 7.5, 2.5
    s_star = primary_stabilizing_pct(b_0, r_post, g_real_post)
    delta_b = s_star - s_post
    b_1 = b_0 + delta_b
    assert abs(round(s_star, 2) - 3.51) < 1e-12
    assert abs(round(delta_b, 2) - 0.71) < 1e-12
    assert abs(round(b_1, 2) - 72.71) < 1e-12

    # Sanity check: se o juro real recuar depois para r = 4,5% mantendo g = 2,5%, s* cai para 1,40% < 2,80%!
    s_star_normal = primary_stabilizing_pct(b_0, 4.5, 2.5)
    assert abs(round(s_star_normal, 2) - 1.40) < 1e-12
    assert s_star_normal < s_post

    # Checagem de arredondamento intermediário de 2 casas:
    b_1_from_rounded = b_0 + round(s_star, 2) - round(s_post, 2)
    assert abs(b_1_from_rounded - round(b_1, 2)) < 0.03

    # Traps para b_1 = 72,71% do PIB:
    assert abs(round(b_0 + s_star - (20.0 - 17.0), 2) - 72.51) < 1e-12  # ignorou Olivera-Tanzi residual de 0,5%/mês
    assert abs(round(b_0 + ((r_post - g_real_post) / 100.0) * b_0 - s_post, 2) - 72.80) < 1e-12  # omitiu (1 + g)
    assert abs(round(b_0 + s_star - (t_post - 18.0), 2) - 73.71) < 1e-12  # omitiu corte de gasto de 1 p.p.
    assert abs(round(b_0 + s_star - s_pre, 2) - 81.68) < 1e-12  # usou s_pre = -6,17% sem ganho de arrecadação
    assert abs(round(b_0 + s_star + s_post, 2) - 78.31) < 1e-12  # somou s_post em vez de subtrair
    assert abs(round(b_0 - delta_b, 2) - 71.29) < 1e-12  # inverteu sinal de delta_b

    return round(b_1, 2)


def verify_ex_14() -> None:
    """Ex. 14: Deflação de dívida (1929, Eq. 13.1) vs. juro real negativo (2021-2022, cap09)."""
    # Em 1929-1933, se P cai 25% (100 -> 75), D_real = D / P sobe +33,33% sem nenhum novo empréstimo!
    d_real_ratio = 100.0 / 75.0
    assert abs(round((d_real_ratio - 1.0) * 100.0, 2) - 33.33) < 1e-12

    # Em 2021-2022 nos EUA (cap09-chart-fed-zlb): CPI 4,7% e 8,0% com Fed Funds 0,08% e 1,68%
    assert abs(round(fisher_exact_pct(0.08, 4.7), 2) - (-4.41)) < 1e-12
    assert abs(round(fisher_exact_pct(1.68, 8.0), 2) - (-5.85)) < 1e-12


def verify_ex_15() -> None:
    """Ex. 15: Síntese final no Painel Integrado (cap15) — choque de oferta + credibilidade."""
    # Cenário ilustrativo calibrado: b_0 = 80% do PIB, g = 1,5%, r_high_cred = 5,0%, r_low_cred = 8,0%
    s_high_cred = primary_stabilizing_pct(80.0, 5.0, 1.5)
    s_low_cred = primary_stabilizing_pct(80.0, 8.0, 1.5)
    extra_fiscal_cost = s_low_cred - s_high_cred
    assert abs(round(s_high_cred, 2) - 2.76) < 1e-12
    assert abs(round(s_low_cred, 2) - 5.12) < 1e-12
    assert abs(round(extra_fiscal_cost, 2) - 2.36) < 1e-12


def _assert_disjoint_intervals(bid: str, entry: dict) -> None:
    """Garante disjunção estrita (zero sobreposição/tangência) entre expected e traps."""
    exp = float(entry["expected"])
    exp_tol = float(entry.get("tol_abs", 1e-6))
    intervals: list[tuple[str, float, float]] = [("expected", exp - exp_tol, exp + exp_tol)]
    for idx, trap in enumerate(entry.get("traps", []) or []):
        tv = float(trap["value"])
        tt = float(trap.get("tol_abs", 1e-6))
        intervals.append((f"trap[{idx}]={tv}", tv - tt, tv + tt))
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            n1, lo1, hi1 = intervals[i]
            n2, lo2, hi2 = intervals[j]
            gap = max(lo1, lo2) - min(hi1, hi2)
            assert gap > 1e-9, (
                f"{bid}: intervalos nao disjuntos entre {n1} [{lo1:.4f}, {hi1:.4f}] "
                f"e {n2} [{lo2:.4f}, {hi2:.4f}] (gap={gap:.6f})"
            )


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de exame-integrador.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
                _assert_disjoint_intervals(bid, entry)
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
                _assert_disjoint_intervals(bid, item)
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    ex01_l2 = verify_ex_01()
    verify_ex_02()
    ex03_e2 = verify_ex_03()
    verify_ex_04()
    verify_ex_05()
    ex06_s1 = verify_ex_06()
    ex07_drop = verify_ex_07()
    verify_ex_08()
    verify_ex_09()
    ex10_eps1 = verify_ex_10()
    verify_ex_11()
    verify_ex_12()
    ex13_b1 = verify_ex_13()
    verify_ex_14()
    verify_ex_15()

    validate_env_numeric_checks({
        "exame-integrador-ex-01": ex01_l2,
        "exame-integrador-ex-03": ex03_e2,
        "exame-integrador-ex-06": ex06_s1,
        "exame-integrador-ex-07": ex07_drop,
        "exame-integrador-ex-10": ex10_eps1,
        "exame-integrador-ex-13": ex13_b1,
    })
    print("exame_integrador_verify.py: todas as 15 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
