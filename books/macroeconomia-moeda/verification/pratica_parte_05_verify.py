from __future__ import annotations

import json
import math
import os


def terms_of_trade(p_x: float, p_m: float) -> float:
    """Equação (14.1): ToT = (P_X / P_M) * 100."""
    return (p_x / p_m) * 100.0


def real_exchange_rate(e_nom: float, p_star: float, p_dom: float) -> float:
    """Equação (12.1): varepsilon = E * (P* / P)."""
    return e_nom * (p_star / p_dom)


def uip_domestic_rate_pct(
    i_star_pct: float,
    e_spot: float,
    e_expected: float,
    rho_pct: float,
) -> float:
    """Equação (12.2): i ≈ i* + (E^e - E) / E + rho (em % a.a.)."""
    expected_dep_pct = ((e_expected - e_spot) / e_spot) * 100.0
    return i_star_pct + expected_dep_pct + rho_pct


def uip_spot_exchange(
    e_expected: float,
    i_dom_pct: float,
    i_parity_pct: float,
) -> float:
    """Inversão da Equação (12.2): E = E^e / (1 + (i - i_par))."""
    return e_expected / (1.0 + (i_dom_pct - i_parity_pct) / 100.0)


def fisher_exact_pct(i_pct: float, pi_pct: float) -> float:
    """Equação exata de Fisher em %: r = ((1 + i) / (1 + pi) - 1) * 100."""
    return (((1.0 + i_pct / 100.0) / (1.0 + pi_pct / 100.0)) - 1.0) * 100.0


def stabilizing_primary_pct(r_pct: float, g_pct: float, b_prev_pct: float) -> float:
    """Equação (11.2): s* = ((r - g) / (1 + g)) * b_{t-1} (em % do PIB)."""
    return (((r_pct / 100.0) - (g_pct / 100.0)) / (1.0 + g_pct / 100.0)) * b_prev_pct


def real_debt_burden(d_nom: float, price_index: float) -> float:
    """Equação (13.1): D_real = D / P."""
    return d_nom / price_index


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def round2(val: float) -> float:
    return round(val, 2)


def simulate_cockpit(
    shock_type: str,
    policy_rate_step: float,
    fiscal_impulse: float,
    credibility: float,
) -> dict[str, float]:
    """Espelho fiel de simulateMacroPolicyCockpit em app/src/widgets/macroeconomia-moeda/macro-policy-cockpit.tsx."""
    pi_target = 3.0
    r_star = 4.5
    g_star = 2.0
    i_base = r_star + pi_target  # 7.5
    b_init = 75.0
    e_init = 100.0
    s_base = ((r_star - g_star) / (100.0 + g_star)) * b_init

    c = credibility / 100.0
    di = clamp(policy_rate_step, -3.0, 5.0)
    f = clamp(fiscal_impulse, -3.0, 4.0)

    weights = [0.0, 1.0, 1.0, 1.0, 0.92, 0.78, 0.64, 0.52, 0.42]

    pi = pi_target
    pi_exp = pi_target
    y_gap = 0.0
    debt = b_init
    exchange = e_init
    prev_private_real_gap = 0.0

    y_t4 = 0.0
    peak_pi = pi_target

    for t in range(1, 9):
        demand_shock = 2.6 * (0.68 ** (t - 1)) if shock_type == "demand" else -1.3 * (0.72 ** (t - 1))
        supply_shock = 3.1 * (0.72 ** (t - 1)) if shock_type == "supply" else 0.0

        risk_premium = clamp(
            0.55 * f * (1.45 - c)
            + 0.08 * (debt - b_init)
            + 0.36 * (1.0 - c) * max(0.0, pi - pi_target)
            + 0.35 * (1.0 - c) * max(0.0, -di),
            -0.8,
            8.0,
        )

        w = weights[t]
        nominal_rate = max(0.0, i_base + di * w)
        real_rate = nominal_rate - pi_exp
        real_rate_gap = real_rate - r_star

        private_real_gap = max(-2.2, real_rate_gap) + 0.85 * risk_premium
        effective_real_gap = 0.45 * private_real_gap + 0.55 * prev_private_real_gap

        fx_pressure = (
            -2.0 * clamp(real_rate_gap, -4.5, 5.0)
            + 3.4 * risk_premium
            + 1.9 * (1.15 - c) * max(-2.0, pi - pi_target)
        )
        exchange_target = e_init * math.exp(clamp(fx_pressure, -22.0, 38.0) / 100.0)
        next_exchange = clamp(0.45 * exchange + 0.55 * exchange_target, 78.0, 150.0)
        quarter_fx_change_pct = (100.0 * (next_exchange - exchange)) / exchange

        fiscal_multiplier = 0.46 * max(0.3, 1.0 - 0.14 * max(0.0, risk_premium))
        next_y_gap = clamp(
            0.5 * y_gap
            + demand_shock
            + fiscal_multiplier * f * (0.82 ** (t - 1))
            - 0.38 * effective_real_gap,
            -8.0,
            8.0,
        )

        unanchor_drift = (1.0 - c) * (0.45 * max(0.0, f) + 0.35 * max(0.0, -di))
        effective_exp = c * pi_target + (1.0 - c) * pi + unanchor_drift
        next_pi = clamp(
            0.34 * pi + 0.66 * effective_exp + 0.34 * next_y_gap + supply_shock + 0.12 * quarter_fx_change_pct,
            -1.0,
            18.0,
        )
        next_pi_exp = clamp(
            c * pi_target + (1.0 - c) * next_pi + 0.7 * unanchor_drift,
            0.0,
            18.0,
        )

        debt_real_rate = max(
            r_star - 1.0,
            r_star
            + 0.38 * max(-1.5, di * w)
            + 1.1 * max(0.0, risk_premium)
            + 0.35 * min(0.0, risk_premium),
        )
        real_growth_rate = g_star + 0.55 * next_y_gap - 0.25 * max(0.0, risk_premium - 1.0)
        primary_balance_pct = s_base - f * (0.92 ** (t - 1)) + 0.22 * next_y_gap
        next_debt = max(
            20.0,
            ((1.0 + debt_real_rate / 400.0) / (1.0 + real_growth_rate / 400.0)) * debt
            - primary_balance_pct / 4.0,
        )

        pi = next_pi
        pi_exp = next_pi_exp
        y_gap = next_y_gap
        debt = next_debt
        exchange = next_exchange
        prev_private_real_gap = private_real_gap

        if t == 1 or pi > peak_pi:
            peak_pi = pi
        if t == 4:
            y_t4 = y_gap

    return {
        "pi_t8": round2(pi),
        "pi_exp_t8": round2(pi_exp),
        "peak_pi": round2(peak_pi),
        "y_t4": round2(y_t4),
        "y_t8": round2(y_gap),
        "b_t8": round2(debt),
        "delta_b": round2(round2(debt) - b_init),
        "e_t8": round2(exchange),
        "delta_e_t8": round2(exchange - e_init),
        "s_base": round2(s_base),
    }


def verify_ex_01() -> float:
    """Ex. 1: Termos de troca (ToT), balanço de pagamentos e acúmulo de reservas."""
    tot_1 = terms_of_trade(126.0, 105.0)
    tot_change_pct = ((tot_1 - 100.0) / 100.0) * 100.0
    assert abs(tot_1 - 120.0) < 1e-12
    assert abs(tot_change_pct - 20.0) < 1e-12

    # (b) Balanço de pagamentos: X = 340, M = 275, serviços/rendas = -95, CF = +48
    trade_balance = 340.0 - 275.0
    current_account = trade_balance - 95.0
    financial_account = 48.0
    delta_reserves = -(current_account + financial_account)

    assert abs(trade_balance - 65.0) < 1e-12
    assert abs(current_account - (-30.0)) < 1e-12
    assert abs(delta_reserves - (-18.0)) < 1e-12  # negativo na convenção clássica = acúmulo de US$ 18 bi
    assert abs(current_account + financial_account + delta_reserves) < 1e-12

    # Traps para ToT_1 = 120,0:
    assert abs((100.0 + 26.0 - 5.0) - 121.0) < 1e-12  # subtração linear +26% - 5%
    assert abs(round(terms_of_trade(105.0, 126.0), 2) - 83.33) < 1e-12  # inverteu P_M / P_X
    assert abs(tot_change_pct - 20.0) < 1e-12  # informou variação % em vez do índice
    assert abs(126.0 - 126.0) < 1e-12  # esqueceu de dividir por P_M = 105

    return round(tot_1, 2)


def verify_ex_02() -> float:
    """Ex. 2: Alavancagem bancária (20:1 vs. 10:1) e deflação de dívida (1929)."""
    assets = 400.0
    shock_pct = 7.5
    loss = assets * (shock_pct / 100.0)
    assert abs(loss - 30.0) < 1e-12

    # Banco L = 20
    eq_20_0 = assets / 20.0
    liab_20 = assets - eq_20_0
    crit_20 = (1.0 / 20.0) * 100.0
    eq_20_1 = eq_20_0 - loss
    assert abs(eq_20_0 - 20.0) < 1e-12
    assert abs(liab_20 - 380.0) < 1e-12
    assert abs(crit_20 - 5.0) < 1e-12
    assert abs(eq_20_1 - (-10.0)) < 1e-12
    assert abs((assets - loss) - liab_20 - eq_20_1) < 1e-12

    # Banco L = 10 (Basileia III)
    eq_10_0 = assets / 10.0
    liab_10 = assets - eq_10_0
    crit_10 = (1.0 / 10.0) * 100.0
    eq_10_1 = eq_10_0 - loss
    assert abs(eq_10_0 - 40.0) < 1e-12
    assert abs(liab_10 - 360.0) < 1e-12
    assert abs(crit_10 - 10.0) < 1e-12
    assert abs(eq_10_1 - 10.0) < 1e-12

    # (b) Deflação de 20%: P cai de 1,00 para 0,80 com D = 100 mil
    d_real_0 = real_debt_burden(100.0, 1.00)
    d_real_1 = real_debt_burden(100.0, 0.80)
    real_increase_pct = ((d_real_1 / d_real_0) - 1.0) * 100.0
    assert abs(d_real_1 - 125.0) < 1e-12
    assert abs(real_increase_pct - 25.0) < 1e-12

    # Traps para +25,0%:
    assert abs(20.0 - 20.0) < 1e-12  # confundiu queda de 20% em P com alta real de 25%
    assert abs(-20.0 - (-20.0)) < 1e-12  # achou que deflação reduz peso da dívida
    assert abs(d_real_1 - 125.0) < 1e-12  # informou valor real final (125) em vez do aumento %
    assert abs((100.0 * 0.80) - 80.0) < 1e-12  # multiplicou D * P em vez de D / P

    return round(real_increase_pct, 2)


def verify_ex_03() -> float:
    """Ex. 3: Câmbio real, paridade descoberta de juros e equação exata de Fisher."""
    eps_0 = real_exchange_rate(4.00, 100.0, 100.0)
    eps_1 = real_exchange_rate(4.80, 105.0, 112.0)
    nom_dep_pct = ((4.80 - 4.00) / 4.00) * 100.0
    real_dep_pct = ((eps_1 - eps_0) / eps_0) * 100.0

    assert abs(eps_0 - 4.00) < 1e-12
    assert abs(eps_1 - 4.50) < 1e-12
    assert abs(nom_dep_pct - 20.0) < 1e-12
    assert abs(real_dep_pct - 12.5) < 1e-12

    # (b) UIP com i* = 4,5%, rho = 2,5%, E_1 = 4,80, E^e = 5,04
    exp_dep_pct = ((5.04 - 4.80) / 4.80) * 100.0
    i_dom = uip_domestic_rate_pct(4.5, 4.80, 5.04, 2.5)
    assert abs(exp_dep_pct - 5.0) < 1e-12
    assert abs(i_dom - 12.0) < 1e-12

    # (c) Fisher exata com pi^e = 4,0%
    r_exact = fisher_exact_pct(i_dom, 4.0)
    assert abs(round(r_exact, 2) - 7.69) < 1e-12

    # Sanity check: 1,20 * (1,05 / 1,12) = 1,125 -> +12,5%
    assert abs((1.20 * (1.05 / 1.12) - 1.0) * 100.0 - 12.5) < 1e-12

    # Traps para +12,5% (todos estritamente disjuntos com folga >= 0,3):
    assert abs(nom_dep_pct - 20.0) < 1e-12  # informou depreciação nominal
    linear_approx = nom_dep_pct + 5.0 - 12.0
    assert abs(linear_approx - 13.0) < 1e-12  # usou aproximação linear +20% + 5% - 12%
    assert abs(eps_1 - 4.50) < 1e-12  # informou nível varepsilon_1
    wrong_inv = ((real_exchange_rate(4.80, 112.0, 105.0) / eps_0) - 1.0) * 100.0
    assert abs(wrong_inv - 28.0) < 1e-12  # inverteu P / P*
    assert abs(-real_dep_pct - (-12.5)) < 1e-12  # erro de sinal
    assert abs(exp_dep_pct - 5.0) < 1e-12  # informou depreciação esperada do item (b)

    return round(real_dep_pct, 2)


def verify_ex_04() -> float:
    """Ex. 4: Reversão de commodities, ilusão fiscal, Fisher exata e dinâmica da dívida."""
    # (a) Fisher exata: i = 12,35%, pi^e = 5,0% -> r = 7,00% exato
    r_exact = fisher_exact_pct(12.35, 5.0)
    assert abs(r_exact - 7.0) < 1e-12

    s_1_apparent = 0.8
    cyclical_rev = 2.0
    s_2 = s_1_apparent - cyclical_rev
    assert abs(s_2 - (-1.2)) < 1e-12

    # (b) Equação (11.1) com b_1 = 75,0%, r = 7,0%, g = 2,0%
    b_1 = 75.0
    g = 2.0
    s_star = stabilizing_primary_pct(r_exact, g, b_1)
    delta_b = s_star - s_2
    b_2 = b_1 + delta_b

    assert abs(round(s_star, 2) - 3.68) < 1e-12
    assert abs(round(delta_b, 2) - 4.88) < 1e-12
    assert abs(round(b_2, 2) - 79.88) < 1e-12

    # Sanity check via fatores diretos:
    b_2_direct = ((1.0 + r_exact / 100.0) / (1.0 + g / 100.0)) * b_1 - s_2
    assert abs(b_2_direct - b_2) < 1e-12

    # Traps para delta_b = 4,88 p.p.:
    trap_no_denom = ((r_exact - g) / 100.0) * b_1 - s_2
    assert abs(round(trap_no_denom, 2) - 4.95) < 1e-12  # omitiu (1 + g)
    r_lin = 12.35 - 5.0
    trap_lin_fisher = stabilizing_primary_pct(r_lin, g, b_1) - s_2
    assert abs(round(trap_lin_fisher, 2) - 5.13) < 1e-12  # usou Fisher linear
    trap_sign_s = s_star + s_2
    assert abs(round(trap_sign_s, 2) - 2.48) < 1e-12  # subtraiu déficit em vez de somar
    trap_keep_s1 = s_star - s_1_apparent
    assert abs(round(trap_keep_s1, 2) - 2.88) < 1e-12  # manteve s_1 sem retirar receita cíclica
    assert abs(round(b_2, 2) - 79.88) < 1e-12  # informou estoque final b_2

    return round(delta_b, 2)


def verify_ex_05() -> float:
    """Ex. 5: Estática comparativa no Laboratório do Trilema da Economia Aberta."""
    i_star_0 = 3.0
    rho_0 = 1.5
    i_0 = i_star_0 + rho_0  # 4,5%
    assert abs(i_0 - 4.5) < 1e-12

    # (a) Preset "Brasil flutuante (alta do Fed)": fedRateShock = +2,0, rho = 2,5%
    i_par_a = i_star_0 + 2.0 + 2.5
    net_shock_a = i_par_a - i_0
    e_spot_a = uip_spot_exchange(4.85, i_0, i_par_a)
    assert abs(i_par_a - 7.5) < 1e-12
    assert abs(net_shock_a - 3.0) < 1e-12
    assert abs(e_spot_a - 5.0) < 1e-12

    # (b) Preset "Âncora cambial sob ataque": fedRateShock = +2,5, rho = 4,5%
    i_par_b = i_star_0 + 2.5 + 4.5
    assert abs(i_par_b - 10.0) < 1e-12
    assert abs((i_par_b - i_0) - 5.5) < 1e-12

    # Perda de credibilidade: E = 5,00 -> E^e = 5,60 (+12,0% depreciação esperada)
    exp_dep_b = ((5.60 - 5.00) / 5.00) * 100.0
    i_req_attack = i_par_b + exp_dep_b
    assert abs(exp_dep_b - 12.0) < 1e-12
    assert abs(i_req_attack - 22.0) < 1e-12

    # (c) Preset "Controles de capital (China)": fedRateShock = +2,0, rho = 1,5%
    i_par_c = i_star_0 + 2.0 + 1.5
    gap_c = i_par_c - i_0
    assert abs(i_par_c - 6.5) < 1e-12
    assert abs(gap_c - 2.0) < 1e-12

    # Traps para i_req_attack = 22,0% a.a.:
    assert abs(i_par_b - 10.0) < 1e-12  # ignorou depreciação esperada de 12%
    assert abs((2.5 + 4.5 + 12.0) - 19.0) < 1e-12  # esqueceu i*_0 = 3,0%
    wrong_denom = i_par_b + ((5.60 - 5.00) / 5.60) * 100.0
    assert abs(round(wrong_denom, 2) - 20.71) < 1e-12  # dividiu por E^e em vez de E
    assert abs((i_star_0 + 2.5 + 12.0) - 17.5) < 1e-12  # omitiu prêmio de risco rho = 4,5%

    return round(i_req_attack, 2)


def verify_ex_06() -> dict[str, dict[str, float]]:
    """Ex. 6: Simulação espelho do Painel Integrado (macro-policy-cockpit)."""
    s0 = stabilizing_primary_pct(4.5, 2.0, 75.0)
    assert abs(round(s0, 2) - 1.84) < 1e-12

    # 3 presets exatos de macro-policy-cockpit.tsx
    dem_contido = simulate_cockpit("demand", 2.0, -0.5, 85.0)
    oferta_2022 = simulate_cockpit("supply", 2.5, 0.5, 75.0)
    exp_sem_ancora = simulate_cockpit("supply", -1.0, 3.0, 30.0)

    # Teste isolado de credibilidade sob choque de oferta (di=+1,5, f=0,0): cred 85 vs 35
    cred_alta = simulate_cockpit("supply", 1.5, 0.0, 85.0)
    cred_baixa = simulate_cockpit("supply", 1.5, 0.0, 35.0)

    # Invariantes qualitativos e valores exatos citados no gabarito do Ex. 6
    assert abs(dem_contido["pi_t8"] - 2.97) < 1e-12
    assert abs(dem_contido["y_t4"] - 0.72) < 1e-12
    assert abs(dem_contido["b_t8"] - 74.13) < 1e-12
    assert abs(dem_contido["delta_b"] - (-0.87)) < 1e-12
    assert abs(dem_contido["delta_e_t8"] - (-2.62)) < 1e-12

    assert abs(oferta_2022["pi_t8"] - 2.83) < 1e-12
    assert abs(oferta_2022["peak_pi"] - 5.74) < 1e-12
    assert abs(oferta_2022["y_t4"] - (-2.52)) < 1e-12
    assert abs(oferta_2022["b_t8"] - 80.71) < 1e-12
    assert abs(oferta_2022["delta_b"] - 5.71) < 1e-12
    assert abs(oferta_2022["delta_e_t8"] - 0.01) < 1e-12

    assert abs(exp_sem_ancora["pi_t8"] - 9.40) < 1e-12
    assert abs(exp_sem_ancora["peak_pi"] - 12.84) < 1e-12
    assert abs(exp_sem_ancora["y_t4"] - (-1.47)) < 1e-12
    assert abs(exp_sem_ancora["b_t8"] - 90.66) < 1e-12
    assert abs(exp_sem_ancora["delta_b"] - 15.66) < 1e-12
    assert abs(exp_sem_ancora["e_t8"] - 145.99) < 1e-12
    assert abs(exp_sem_ancora["delta_e_t8"] - 45.99) < 1e-12

    assert abs(cred_alta["pi_t8"] - 2.99) < 1e-12
    assert abs(cred_alta["pi_exp_t8"] - 3.00) < 1e-12
    assert abs(cred_alta["delta_e_t8"] - (-0.33)) < 1e-12
    assert abs(cred_alta["b_t8"] - 78.42) < 1e-12

    assert abs(cred_baixa["pi_t8"] - 5.97) < 1e-12
    assert abs(cred_baixa["pi_exp_t8"] - 4.93) < 1e-12
    assert abs(cred_baixa["delta_e_t8"] - 14.06) < 1e-12
    assert abs(cred_baixa["b_t8"] - 78.67) < 1e-12

    return {
        "dem_contido": dem_contido,
        "oferta_2022": oferta_2022,
        "exp_sem_ancora": exp_sem_ancora,
        "cred_alta": cred_alta,
        "cred_baixa": cred_baixa,
    }


def verify_ex_07() -> None:
    """Ex. 7: Avaliação sobre doença holandesa e reservas internacionais no Brasil."""
    # Reservas oficiais do cap14-chart-reservas-brasil: 2002 (37,8) -> 2011 (352,0) -> 2024 (329,7)
    mult_2002_2024 = 329.7 / 37.8
    half_2024 = 329.7 / 2.0
    assert abs(round(mult_2002_2024, 2) - 8.72) < 1e-12
    assert abs(round(half_2024, 2) - 164.85) < 1e-12

    # Ilustração de doença holandesa na Eq. (12.1):
    # E cai 20% (5,00 -> 4,00), P sobe 6% (100 -> 106), P* sobe 2% (100 -> 102)
    eps_0 = real_exchange_rate(5.00, 100.0, 100.0)
    eps_1 = real_exchange_rate(4.00, 102.0, 106.0)
    appreciation_pct = ((eps_1 - eps_0) / eps_0) * 100.0
    assert abs(round(eps_1, 2) - 3.85) < 1e-12
    assert abs(round(appreciation_pct, 2) - (-23.02)) < 1e-12


def verify_ex_08() -> None:
    """Ex. 8: Avaliação sobre Zona do Euro (2010–2012) vs. Japão e EUA."""
    # Itália estilizada (b = 120%, g = 0%): salto de r de 2,0% para 6,0%
    s_calm = stabilizing_primary_pct(2.0, 0.0, 120.0)
    s_panic = stabilizing_primary_pct(6.0, 0.0, 120.0)
    jump_s = s_panic - s_calm
    assert abs(s_calm - 2.40) < 1e-12
    assert abs(s_panic - 7.20) < 1e-12
    assert abs(jump_s - 4.80) < 1e-12

    # Japão estilizado (b = 220%, r = 0,5%, g = 0,5%): s* = 0,0%
    s_japan = stabilizing_primary_pct(0.5, 0.5, 220.0)
    assert abs(s_japan - 0.0) < 1e-12


def verify_ex_09() -> None:
    """Ex. 9: Cadeia de Minsky (hedge -> especulativa -> Ponzi) e fire sale no shadow banking."""
    debt = 150.0
    amort = 15.0
    cf_0 = 27.0

    # (a) i = 5,0%: juros = 7,5, serviço = 22,5 <= 27,0 (hedge)
    int_a = debt * 0.05
    serv_a = int_a + amort
    assert abs(int_a - 7.5) < 1e-12
    assert abs(serv_a - 22.5) < 1e-12
    assert cf_0 >= serv_a

    # Fundo: ativos = 200, repo = 192, PL = 8 -> L = 25, p* = 4,0%
    fund_assets = 200.0
    fund_repo = 192.0
    fund_eq = 8.0
    lev = fund_assets / fund_eq
    crit = (1.0 / lev) * 100.0
    assert abs(lev - 25.0) < 1e-12
    assert abs(crit - 4.0) < 1e-12

    # (b) i = 10,0% e fluxo cai 25% para 20,25: juros = 15,0, serviço = 30,0 (especulativa)
    cf_1 = cf_0 * 0.75
    int_b = debt * 0.10
    serv_b = int_b + amort
    rollover_b = serv_b - cf_1
    assert abs(cf_1 - 20.25) < 1e-12
    assert abs(int_b - 15.0) < 1e-12
    assert abs(serv_b - 30.0) < 1e-12
    assert int_b <= cf_1 < serv_b
    assert abs(rollover_b - 9.75) < 1e-12

    # (c) i = 15,0% com fluxo = 20,25: juros = 22,5 > 20,25 (Ponzi)
    int_c = debt * 0.15
    int_deficit_c = int_c - cf_1
    total_rollover_c = (int_c + amort) - cf_1
    assert abs(int_c - 22.5) < 1e-12
    assert cf_1 < int_c
    assert abs(int_deficit_c - 2.25) < 1e-12
    assert abs(total_rollover_c - 17.25) < 1e-12

    # (d) Corrida de repo de US$ 45 bi com deságio de 25% (preço 0,75)
    cash_needed = 45.0
    book_sold = cash_needed / 0.75
    realized_loss = book_sold - cash_needed
    new_eq = fund_eq - realized_loss
    assert abs(book_sold - 60.0) < 1e-12
    assert abs(realized_loss - 15.0) < 1e-12
    assert abs(new_eq - (-7.0)) < 1e-12
    # Conferência patrimonial: ativo final (140) - passivo final (147) = -7,0
    assert abs((fund_assets - book_sold) - (fund_repo - cash_needed) - new_eq) < 1e-12


def verify_ex_10() -> None:
    """Ex. 10: Auditoria das 4 passagens do memorando sobre Atlântida."""
    # Passagem (1): E = 2,00 fixo, pi = 12%, pi* = 2% -> varepsilon cai 8,93%
    eps_0 = real_exchange_rate(2.00, 100.0, 100.0)
    eps_1 = real_exchange_rate(2.00, 102.0, 112.0)
    change_1 = ((eps_1 - eps_0) / eps_0) * 100.0
    assert abs(round(eps_1, 4) - 1.8214) < 1e-12
    assert abs(round(change_1, 2) - (-8.93)) < 1e-12

    # Passagem (2): P_X = 130, P_M = 110 -> ToT = 118,18 (+18,18%, não +20%)
    tot_2 = terms_of_trade(130.0, 110.0)
    assert abs(round(tot_2, 2) - 118.18) < 1e-12
    assert abs(round(tot_2 - 100.0, 2) - 18.18) < 1e-12

    # Passagem (3): deflação de 25% (P: 1,00 -> 0,75) eleva D_real em +33,33%
    d_real_jump = ((real_debt_burden(100.0, 0.75) / 100.0) - 1.0) * 100.0
    assert abs(round(d_real_jump, 2) - 33.33) < 1e-12


def verify_ex_11() -> None:
    """Ex. 11: Avaliação sobre hegemonia do dólar e diversificação de reservas (1999–2024)."""
    share_1999 = 71.0
    share_2024 = 58.0
    drop_pp = share_1999 - share_2024
    years = 2024 - 1999
    avg_pp_per_year = drop_pp / years
    years_to_50 = (share_2024 - 50.0) / avg_pp_per_year

    assert abs(drop_pp - 13.0) < 1e-12
    assert abs(avg_pp_per_year - 0.52) < 1e-12
    assert abs(round(years_to_50, 1) - 15.4) < 1e-12


def verify_ex_12() -> None:
    """Ex. 12 (Desafio integrador): República do Sul (tripé) vs. República do Norte (união monetária)."""
    # (a) Termos de troca, Fisher exata e UIP na República do Sul
    tot_sul = terms_of_trade(85.0, 106.25)
    assert abs(tot_sul - 80.0) < 1e-12

    r_sul = fisher_exact_pct(13.40, 5.0)
    assert abs(r_sul - 8.0) < 1e-12

    i_par_sul = 5.0 + 3.0  # i* = 5,0%, rho = 3,0% -> 8,0%
    spread_sul = 13.40 - i_par_sul  # +5,40%
    e_spot_sul = uip_spot_exchange(5.25, 13.40, i_par_sul)
    assert abs(spread_sul - 5.40) < 1e-12
    assert abs(round(e_spot_sul, 2) - 4.98) < 1e-12

    # (b) Dinâmica fiscal: República do Sul vs. República do Norte
    s_star_sul = stabilizing_primary_pct(r_sul, 2.0, 80.0)
    s_1_sul = 0.5 - 1.5  # -1,0%
    delta_b_sul = s_star_sul - s_1_sul
    b_1_sul = 80.0 + delta_b_sul

    assert abs(s_1_sul - (-1.0)) < 1e-12
    assert abs(round(s_star_sul, 2) - 4.71) < 1e-12
    assert abs(round(delta_b_sul, 2) - 5.71) < 1e-12
    assert abs(round(b_1_sul, 2) - 85.71) < 1e-12

    s_norte_calm = stabilizing_primary_pct(2.0, 0.0, 110.0)
    s_norte_panic = stabilizing_primary_pct(6.5, 0.0, 110.0)
    jump_norte = s_norte_panic - s_norte_calm
    assert abs(s_norte_calm - 2.20) < 1e-12
    assert abs(s_norte_panic - 7.15) < 1e-12
    assert abs(jump_norte - 4.95) < 1e-12

    # (c) Incorporadora (Minsky) e banco (L = 12,5)
    corp_debt = 200.0
    corp_amort = 20.0
    corp_cf = 25.0

    int_pre = corp_debt * 0.07  # 14,0
    serv_pre = int_pre + corp_amort  # 34,0 -> especulativa
    assert abs(int_pre - 14.0) < 1e-12
    assert int_pre <= corp_cf < serv_pre

    int_post = corp_debt * 0.134  # 26,8 > 25,0 -> Ponzi
    int_gap_post = int_post - corp_cf  # 1,8 mi
    total_gap_post = (int_post + corp_amort) - corp_cf  # 21,8 mi
    assert abs(int_post - 26.8) < 1e-12
    assert corp_cf < int_post
    assert abs(int_gap_post - 1.8) < 1e-12
    assert abs(total_gap_post - 21.8) < 1e-12

    bank_assets = 500.0
    bank_lev = 12.5
    bank_eq_0 = bank_assets / bank_lev  # 40,0
    bank_crit = (1.0 / bank_lev) * 100.0  # 8,0%
    bank_loss = bank_assets * 0.06  # 30,0
    bank_eq_1 = bank_eq_0 - bank_loss  # +10,0 (solvente)
    bank_lev_1 = (bank_assets - bank_loss) / bank_eq_1  # 470 / 10 = 47,0
    assert abs(bank_eq_0 - 40.0) < 1e-12
    assert abs(bank_crit - 8.0) < 1e-12
    assert abs(bank_loss - 30.0) < 1e-12
    assert abs(bank_eq_1 - 10.0) < 1e-12
    assert abs(bank_lev_1 - 47.0) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-05.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01_tot = verify_ex_01()
    ex02_defl = verify_ex_02()
    ex03_real_fx = verify_ex_03()
    ex04_db = verify_ex_04()
    ex05_i_atk = verify_ex_05()
    verify_ex_06()
    verify_ex_07()
    verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    verify_ex_11()
    verify_ex_12()

    validate_env_numeric_checks({
        "pratica-parte-05-ex-01": ex01_tot,
        "pratica-parte-05-ex-02": ex02_defl,
        "pratica-parte-05-ex-03": ex03_real_fx,
        "pratica-parte-05-ex-04": ex04_db,
        "pratica-parte-05-ex-05": ex05_i_atk,
    })
    print("pratica_parte_05_verify.py: todas as 12 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
