from __future__ import annotations

import json
import math
import os


def primary_balance(t_rev: float, g_exp: float) -> float:
    """Equação (10.1): resultado primário S_prim = T - G."""
    return t_rev - g_exp


def nominal_balance(s_prim: float, interest: float) -> float:
    """Equação (10.1): resultado nominal S_nom = S_prim - J."""
    return s_prim - interest


def multiplier_closed(c: float, t: float) -> float:
    """Equação (10.3): multiplicador keynesiano simples k = 1 / [1 - c(1 - t)]."""
    return 1.0 / (1.0 - c * (1.0 - t))


def multiplier_open(c: float, t: float, m: float) -> float:
    """Multiplicador em economia aberta: k_aberta = 1 / [1 - c(1 - t) + m]."""
    return 1.0 / (1.0 - c * (1.0 - t) + m)


def stabilizing_primary(b_prev_pct: float, r_pct: float, g_pct: float) -> float:
    """Equação (11.2): resultado primário estabilizador s* = ((r - g)/(1 + g)) * b_{t-1}."""
    r = r_pct / 100.0
    g = g_pct / 100.0
    return ((r - g) / (1.0 + g)) * b_prev_pct


def step_debt_gdp(
    b_prev_pct: float, r_pct: float, g_pct: float, primary_pct: float
) -> float:
    """Equação (11.1): b_t = b_{t-1} + ((r - g)/(1 + g)) * b_{t-1} - s_t."""
    delta_b = stabilizing_primary(b_prev_pct, r_pct, g_pct) - primary_pct
    return b_prev_pct + delta_b


def debt_decomposition_year1(
    b0_pct: float, r_pct: float, g_pct: float, s_pct: float
) -> tuple[float, float, float, float]:
    """Decomposição exata da variação anual no Ano 1 (alinhada ao debt-dynamics-lab)."""
    interest_eff = (r_pct / (100.0 + g_pct)) * b0_pct
    growth_eff = (-g_pct / (100.0 + g_pct)) * b0_pct
    primary_eff = -s_pct
    net_delta = interest_eff + growth_eff + primary_eff
    return interest_eff, growth_eff, primary_eff, net_delta


def fisher_exact_pct(i_pct: float, pi_pct: float) -> float:
    """Equação exata de Fisher em %: r = ((1 + i)/(1 + pi) - 1) * 100."""
    return (((1.0 + i_pct / 100.0) / (1.0 + pi_pct / 100.0)) - 1.0) * 100.0


def taylor_rule(
    r_star: float,
    pi_star: float,
    pi_t: float,
    y_gap: float = 0.0,
    phi_pi: float = 1.5,
    phi_y: float = 0.5,
) -> float:
    """Equação (7.1): Regra de Taylor em %."""
    return r_star + pi_star + phi_pi * (pi_t - pi_star) + phi_y * y_gap


def verify_ex_01() -> float:
    """Ex. 1: Resultado primário vs. nominal, saldos setoriais e b_1."""
    y1 = 4000.0
    t_rev, g_exp, j_int = 840.0, 800.0, 260.0
    b0, r_pct, g_pct = 70.0, 5.5, 2.5

    s_prim = primary_balance(t_rev, g_exp)
    s_nom = nominal_balance(s_prim, j_int)
    s1_pct = (s_prim / y1) * 100.0
    s_nom_pct = (s_nom / y1) * 100.0

    assert abs(s_prim - 40.0) < 1e-12
    assert abs(s_nom - (-220.0)) < 1e-12
    assert abs(s1_pct - 1.0) < 1e-12
    assert abs(s_nom_pct - (-5.5)) < 1e-12

    # Saldos setoriais com juros (X - M = 0): (S_priv - I) + (T - G - J) = 0
    # => S_priv - I = -S_nom = -(T - G - J) = +220 bi
    priv_balance = -s_nom
    assert abs(priv_balance - 220.0) < 1e-12
    assert abs(priv_balance + (t_rev - g_exp - j_int)) < 1e-12

    s_star = stabilizing_primary(b0, r_pct, g_pct)
    b1 = step_debt_gdp(b0, r_pct, g_pct, s1_pct)
    delta_b1 = b1 - b0

    assert abs(round(s_star, 2) - 2.05) < 1e-12
    assert abs(round(delta_b1, 2) - 1.05) < 1e-12
    assert abs(round(b1, 2) - 71.05) < 1e-12

    # Sanity check pela forma direta ((1 + r)/(1 + g)) * b0 - s1
    b1_alt = ((1.0 + r_pct / 100.0) / (1.0 + g_pct / 100.0)) * b0 - s1_pct
    assert abs(b1_alt - b1) < 1e-12

    # Armadilhas (traps) para b1 = 71,05%:
    trap_no_denom = b0 + (r_pct - g_pct) / 100.0 * b0 - s1_pct  # 71,10
    trap_wrong_sign_s = b0 + s_star + s1_pct  # 73,05
    trap_used_nominal = step_debt_gdp(b0, r_pct, g_pct, s_nom_pct)  # 77,55
    trap_forgot_s = b0 + s_star  # 72,05
    trap_only_delta = delta_b1  # 1,05

    assert abs(round(trap_no_denom, 2) - 71.10) < 1e-12
    assert abs(round(trap_wrong_sign_s, 2) - 73.05) < 1e-12
    assert abs(round(trap_used_nominal, 2) - 77.55) < 1e-12
    assert abs(round(trap_forgot_s, 2) - 72.05) < 1e-12
    assert abs(round(trap_only_delta, 2) - 1.05) < 1e-12

    return round(b1, 2)


def verify_ex_02() -> float:
    """Ex. 2: Multiplicador keynesiano simples em recessão vs. crowding out em pleno emprego."""
    c, t = 0.60, 0.25
    delta_g = 55.0
    delta_i = -33.0

    k = multiplier_closed(c, t)
    assert abs(k - (20.0 / 11.0)) < 1e-12
    assert abs(round(k, 2) - 1.82) < 1e-12

    # (a) Recessão sob juros fixos
    dy_rec = k * delta_g
    dt_rec = t * dy_rec
    ds_prim_rec = dt_rec - delta_g
    assert abs(dy_rec - 100.0) < 1e-12
    assert abs(dt_rec - 25.0) < 1e-12
    assert abs(ds_prim_rec - (-30.0)) < 1e-12

    # (b) Pleno emprego com crowding out (Delta I = -33 bi)
    delta_a = delta_g + delta_i
    dy_full = k * delta_a
    k_eff = dy_full / delta_g
    dt_full = t * dy_full
    ds_prim_full = dt_full - delta_g
    assert abs(delta_a - 22.0) < 1e-12
    assert abs(dy_full - 40.0) < 1e-12
    assert abs(round(k_eff, 2) - 0.73) < 1e-12
    assert abs(dt_full - 10.0) < 1e-12
    assert abs(ds_prim_full - (-45.0)) < 1e-12

    # Sanity check: razão dos impulsos líquidos = razão dos ganhos de PIB (22 / 55 = 40 / 100 = 0,40)
    assert abs((delta_a / delta_g) - (dy_full / dy_rec)) < 1e-12

    # Armadilhas (traps) para dy_full = 40 R$ bi:
    trap_no_crowding = dy_rec  # 100
    trap_only_net_impulse = delta_a  # 22
    trap_no_tax_k = (1.0 / (1.0 - c)) * delta_a  # 55
    trap_added_di = k * (delta_g - delta_i)  # 160
    trap_k_eff = round(k_eff, 2)  # 0.73

    assert abs(trap_no_crowding - 100.0) < 1e-12
    assert abs(trap_only_net_impulse - 22.0) < 1e-12
    assert abs(trap_no_tax_k - 55.0) < 1e-12
    assert abs(trap_added_di - 160.0) < 1e-12
    assert abs(trap_k_eff - 0.73) < 1e-12

    return round(dy_full, 2)


def verify_ex_03() -> float:
    """Ex. 3: Superávit primário estabilizador s* sob r > g, r = g e r < g."""
    b0 = 84.0
    g_pct = 2.0

    # (a) r = 6,5%
    s_star_a = stabilizing_primary(b0, 6.5, g_pct)
    assert abs(round(s_star_a, 2) - 3.71) < 1e-12

    # (b) r = g = 2,0% e r = 0,5%
    s_star_eq = stabilizing_primary(b0, 2.0, g_pct)
    s_star_lt = stabilizing_primary(b0, 0.5, g_pct)
    assert abs(s_star_eq - 0.0) < 1e-12
    assert abs(round(s_star_lt, 2) - (-1.24)) < 1e-12

    # (c) Com s1 = +1,20% no cenário (a)
    s1 = 1.20
    fiscal_gap = s1 - s_star_a
    b1 = step_debt_gdp(b0, 6.5, g_pct, s1)
    delta_b1 = b1 - b0
    assert abs(round(fiscal_gap, 2) - (-2.51)) < 1e-12
    assert abs(round(delta_b1, 2) - 2.51) < 1e-12
    assert abs(round(b1, 2) - 86.51) < 1e-12

    # Sanity check: (1,065/1,02) * 84 - s_star_a = 84,00
    assert abs(((1.065 / 1.02) * b0 - s_star_a) - b0) < 1e-12
    assert abs(((1.005 / 1.02) * b0 - s_star_lt) - b0) < 1e-12

    # Armadilhas (traps) para s_star_a = 3,71%:
    trap_no_denom = (0.065 - 0.020) * b0  # 3,78
    trap_div_r = ((0.065 - 0.020) / 1.065) * b0  # 3,55
    trap_sign = -s_star_a  # -3,71
    trap_spread_only = 6.5 - 2.0  # 4,50
    trap_regime_b = s_star_lt  # -1,24

    assert abs(round(trap_no_denom, 2) - 3.78) < 1e-12
    assert abs(round(trap_div_r, 2) - 3.55) < 1e-12
    assert abs(round(trap_sign, 2) - (-3.71)) < 1e-12
    assert abs(trap_spread_only - 4.50) < 1e-12
    assert abs(round(trap_regime_b, 2) - (-1.24)) < 1e-12

    return round(s_star_a, 2)


def verify_ex_04() -> float:
    """Ex. 4: Trajetória da dívida/PIB em 2 anos sob r > g vs. r < g + conta de juros em reais."""
    b0 = 80.0
    y0 = 5000.0

    # Regime A: r = 6,0%, g = 2,0%, s = 0,0%
    b1_a = step_debt_gdp(b0, 6.0, 2.0, 0.0)
    b2_a = step_debt_gdp(b1_a, 6.0, 2.0, 0.0)
    db1_a = b1_a - b0
    db2_a = b2_a - b1_a
    assert abs(round(db1_a, 2) - 3.14) < 1e-12
    assert abs(round(b1_a, 2) - 83.14) < 1e-12
    assert abs(round(db2_a, 2) - 3.26) < 1e-12
    assert abs(round(b2_a, 2) - 86.40) < 1e-12
    assert db2_a > db1_a

    # Confere consistência se o aluno arredondar b1_a para 83,14 antes do 2.º passo
    b2_a_from_rounded = step_debt_gdp(83.14, 6.0, 2.0, 0.0)
    assert abs(round(b2_a_from_rounded, 2) - 86.40) < 1e-12

    # Via alternativa fechada: b_2 = ((1+r)/(1+g))^2 * b_0
    b2_a_closed = ((1.06 / 1.02) ** 2) * b0
    assert abs(b2_a_closed - b2_a) < 1e-12

    # Regime B: r = 0,5%, g = 2,5%, s = 0,0% (verifica se arredondamento intermediário bate!)
    b1_b = step_debt_gdp(b0, 0.5, 2.5, 0.0)
    b2_b = step_debt_gdp(b1_b, 0.5, 2.5, 0.0)
    db1_b = b1_b - b0
    db2_b = b2_b - b1_b
    assert abs(round(db1_b, 2) - (-1.56)) < 1e-12
    assert abs(round(b1_b, 2) - 78.44) < 1e-12
    assert abs(round(db2_b, 2) - (-1.53)) < 1e-12
    assert abs(round(b2_b, 2) - 76.91) < 1e-12
    # Checar consistência a partir de b1_b arredondado (78,44):
    b2_b_from_rounded = step_debt_gdp(78.44, 0.5, 2.5, 0.0)
    assert abs(round(b2_b_from_rounded, 2) - 76.91) < 1e-12

    # Via alternativa fechada no Regime B
    b2_b_closed = ((1.005 / 1.025) ** 2) * b0
    assert abs(b2_b_closed - b2_b) < 1e-12

    # Diferença final entre Regime A e Regime B (exata e arredondada coincidem!)
    gap_ab = b2_a - b2_b
    assert abs(round(gap_ab, 2) - 9.49) < 1e-12
    assert abs(round(b2_a, 2) - round(b2_b, 2) - 9.49) < 1e-12

    # (c) Contabilidade em reais no Ano 1 do Regime A (pi = 0 -> i = r = 6,0%)
    debt0_brl = (b0 / 100.0) * y0
    interest1_brl = 0.06 * debt0_brl
    s_nom1_brl = nominal_balance(0.0, interest1_brl)
    debt1_brl = debt0_brl + interest1_brl
    y1_brl = y0 * 1.02
    ratio_brl = (debt1_brl / y1_brl) * 100.0
    assert abs(debt0_brl - 4000.0) < 1e-12
    assert abs(interest1_brl - 240.0) < 1e-12
    assert abs(s_nom1_brl - (-240.0)) < 1e-12
    assert abs(debt1_brl - 4240.0) < 1e-12
    assert abs(y1_brl - 5100.0) < 1e-12
    assert abs(ratio_brl - b1_a) < 1e-12

    # Armadilhas (traps) para a distância acumulada gap_ab = b2_a - b2_b = 9,49 p.p.:
    trap_linear_with_denom = (b0 + 2.0 * db1_a) - (b0 + 2.0 * db1_b)  # 9,40
    trap_linear_no_denom = (b0 + 2.0 * 0.04 * b0) - (b0 + 2.0 * (-0.02) * b0)  # 9,60
    trap_compound_no_denom = b0 * ((1.04) ** 2) - b0 * ((0.98) ** 2)  # 9,70
    trap_only_year1_gap = b1_a - b1_b  # 4,70
    trap_only_b2_a = b2_a  # 86,40

    assert abs(round(trap_linear_with_denom, 2) - 9.40) < 1e-12
    assert abs(round(trap_linear_no_denom, 2) - 9.60) < 1e-12
    assert abs(round(trap_compound_no_denom, 2) - 9.70) < 1e-12
    assert abs(round(trap_only_year1_gap, 2) - 4.70) < 1e-12
    assert abs(round(trap_only_b2_a, 2) - 86.40) < 1e-12

    return round(gap_ab, 2)


def verify_ex_05() -> float:
    """Ex. 5: Estática comparativa no cap11-lab-divida (3 cenários PT-BR + corte pró-cíclico)."""
    # (a) Cenário "Brasil juro real alto": b0=75, r=6,0, g=2,0, s=+0,5
    s_star_br = stabilizing_primary(75.0, 6.0, 2.0)
    int_br, gro_br, pri_br, net_br = debt_decomposition_year1(75.0, 6.0, 2.0, 0.5)
    b1_br = step_debt_gdp(75.0, 6.0, 2.0, 0.5)
    assert abs(round(s_star_br, 2) - 2.94) < 1e-12
    assert abs(round(int_br, 2) - 4.41) < 1e-12
    assert abs(round(gro_br, 2) - (-1.47)) < 1e-12
    assert abs(pri_br - (-0.50)) < 1e-12
    assert abs(round(net_br, 2) - 2.44) < 1e-12
    assert abs(round(b1_br, 2) - 77.44) < 1e-12

    # (b) Cenário "EUA r < g (2015)": b0=100, r=1,0, g=2,5, s=-1,0
    s_star_us = stabilizing_primary(100.0, 1.0, 2.5)
    int_us, gro_us, pri_us, net_us = debt_decomposition_year1(100.0, 1.0, 2.5, -1.0)
    b1_us = step_debt_gdp(100.0, 1.0, 2.5, -1.0)
    assert abs(round(s_star_us, 2) - (-1.46)) < 1e-12
    assert abs(round(int_us, 2) - 0.98) < 1e-12
    assert abs(round(gro_us, 2) - (-2.44)) < 1e-12
    assert abs(pri_us - 1.00) < 1e-12
    assert abs(round(net_us, 2) - (-0.46)) < 1e-12
    assert abs(round(b1_us, 2) - 99.54) < 1e-12

    # (c) Cenário "Ajuste fiscal gradual": b0=75, r=5,0, g=2,5, s=+2,0
    s_star_aj = stabilizing_primary(75.0, 5.0, 2.5)
    int_aj, gro_aj, pri_aj, net_aj = debt_decomposition_year1(75.0, 5.0, 2.5, 2.0)
    gap_aj = 2.0 - s_star_aj
    b1_aj = step_debt_gdp(75.0, 5.0, 2.5, 2.0)
    assert abs(round(s_star_aj, 2) - 1.83) < 1e-12
    assert abs(round(int_aj, 2) - 3.66) < 1e-12
    assert abs(round(gro_aj, 2) - (-1.83)) < 1e-12
    assert abs(pri_aj - (-2.00)) < 1e-12
    assert abs(round(int_aj + gro_aj, 2) - 1.83) < 1e-12
    assert abs(round(gap_aj, 2) - 0.17) < 1e-12
    assert abs(round(net_aj, 2) - (-0.17)) < 1e-12
    assert abs(round(b1_aj, 2) - 74.83) < 1e-12

    # (d) Ajuste mal composto derruba g de 2,5% para 0,5% (b0=75, r=5,0, s=+2,0)
    s_star_bad = stabilizing_primary(75.0, 5.0, 0.5)
    b1_bad = step_debt_gdp(75.0, 5.0, 0.5, 2.0)
    net_bad = b1_bad - 75.0
    assert abs(round(s_star_bad, 2) - 3.36) < 1e-12
    assert abs(round(net_bad, 2) - 1.36) < 1e-12
    assert abs(round(b1_bad, 2) - 76.36) < 1e-12

    # Armadilhas (traps) para s_star_aj = 1,83%:
    trap_no_denom = (0.05 - 0.025) * 75.0  # 1,88
    trap_br = s_star_br  # 2,94
    trap_div_r = ((0.05 - 0.025) / 1.05) * 75.0  # 1,79
    trap_gap = gap_aj  # 0,17
    trap_us = s_star_us  # -1,46

    assert abs(round(trap_no_denom, 2) - 1.88) < 1e-12
    assert abs(round(trap_br, 2) - 2.94) < 1e-12
    assert abs(round(trap_div_r, 2) - 1.79) < 1e-12
    assert abs(round(trap_gap, 2) - 0.17) < 1e-12
    assert abs(round(trap_us, 2) - (-1.46)) < 1e-12

    return round(s_star_aj, 2)


def verify_ex_06() -> None:
    """Ex. 6: Estabilizadores automáticos (t=0 vs t=0,25) diante de choque privado e efeito em b_1."""
    y0 = 2000.0
    b0 = 60.0
    r_pct = 4.0
    c = 0.80
    delta_i = -24.0

    # Sistema 1: t = 0
    k1 = multiplier_closed(c, 0.0)
    dy1 = k1 * delta_i
    y1_sys1 = y0 + dy1
    g1_pct = (dy1 / y0) * 100.0
    s1_sys1_pct = 0.0
    b1_sys1 = step_debt_gdp(b0, r_pct, g1_pct, s1_sys1_pct)
    assert abs(k1 - 5.0) < 1e-12
    assert abs(dy1 - (-120.0)) < 1e-12
    assert abs(y1_sys1 - 1880.0) < 1e-12
    assert abs(g1_pct - (-6.0)) < 1e-12
    assert abs(round(b1_sys1 - b0, 2) - 6.38) < 1e-12
    assert abs(round(b1_sys1, 2) - 66.38) < 1e-12

    # Sistema 2: t = 0,25
    k2 = multiplier_closed(c, 0.25)
    dy2 = k2 * delta_i
    y1_sys2 = y0 + dy2
    g2_pct = (dy2 / y0) * 100.0
    dt2 = 0.25 * dy2
    s1_sys2_pct = (dt2 / y1_sys2) * 100.0
    snowball_sys2 = stabilizing_primary(b0, r_pct, g2_pct)
    b1_sys2 = step_debt_gdp(b0, r_pct, g2_pct, s1_sys2_pct)
    assert abs(k2 - 2.5) < 1e-12
    assert abs(dy2 - (-60.0)) < 1e-12
    assert abs(y1_sys2 - 1940.0) < 1e-12
    assert abs(g2_pct - (-3.0)) < 1e-12
    assert abs(dt2 - (-15.0)) < 1e-12
    assert abs(round(s1_sys2_pct, 2) - (-0.77)) < 1e-12
    assert abs(round(snowball_sys2, 2) - 4.33) < 1e-12
    assert abs(round(b1_sys2 - b0, 2) - 5.10) < 1e-12
    assert abs(round(b1_sys2, 2) - 65.10) < 1e-12

    # Surpresa: Sistema 2 tem dívida/PIB MENOR apesar do déficit primário automático!
    diff_b = b1_sys1 - b1_sys2
    assert abs(round(diff_b, 2) - 1.28) < 1e-12
    assert b1_sys2 < b1_sys1

    # Sanity check em reais: B_1 / Y_1
    b0_brl = 0.60 * y0
    b1_brl_sys1 = b0_brl * 1.04
    b1_brl_sys2 = b0_brl * 1.04 + 15.0
    assert abs((b1_brl_sys1 / y1_sys1) * 100.0 - b1_sys1) < 1e-12
    assert abs((b1_brl_sys2 / y1_sys2) * 100.0 - b1_sys2) < 1e-12


def verify_ex_07() -> None:
    """Ex. 7 (claim_eval): contraexemplos numéricos para superávit/déficit vs. trajetória de b_t."""
    # Caso 1 (r > g): superávit +0,5% mas dívida sobe (+2,44 p.p.)
    s_star_1 = stabilizing_primary(75.0, 6.0, 2.0)
    b1_1 = step_debt_gdp(75.0, 6.0, 2.0, 0.5)
    assert abs(round(s_star_1, 2) - 2.94) < 1e-12
    assert abs(round(b1_1 - 75.0, 2) - 2.44) < 1e-12

    # Caso 2 (r < g): déficit -1,0% mas dívida cai (-0,46 p.p.)
    s_star_2 = stabilizing_primary(100.0, 1.0, 2.5)
    b1_2 = step_debt_gdp(100.0, 1.0, 2.5, -1.0)
    assert abs(round(s_star_2, 2) - (-1.46)) < 1e-12
    assert abs(round(b1_2 - 100.0, 2) - (-0.46)) < 1e-12

    # Caso 3 (limite sob r < g): déficit -3,0% excede |s*| = 1,46% e dívida sobe (+1,54 p.p.)
    b1_3 = step_debt_gdp(100.0, 1.0, 2.5, -3.0)
    assert abs(round(b1_3 - 100.0, 2) - 1.54) < 1e-12

    # Caso 4 (caso especial r = g): s* = 0
    assert abs(stabilizing_primary(80.0, 2.0, 2.0) - 0.0) < 1e-12


def verify_ex_08() -> None:
    """Ex. 8 (claim_eval): corte de investimento em recessão vs. ajuste em pleno emprego."""
    y0 = 1000.0
    b0 = 80.0
    r_pct = 4.0
    c, t = 0.80, 0.25
    k = multiplier_closed(c, t)
    assert abs(k - 2.5) < 1e-12

    # Cenário base em recessão (g = 0%, s = 0%)
    b1_base = step_debt_gdp(b0, r_pct, 0.0, 0.0)
    assert abs(round(b1_base, 2) - 83.20) < 1e-12

    # Corte pró-cíclico em recessão: Delta G = -20 bi (2% de Y0)
    dg = -20.0
    dy = k * dg
    y1 = y0 + dy
    g_cut = (dy / y0) * 100.0
    dt = t * dy
    ds_prim = dt - dg  # melhora líquida = +7,5 bi
    s1_cut_pct = (ds_prim / y1) * 100.0
    b1_cut = step_debt_gdp(b0, r_pct, g_cut, s1_cut_pct)
    assert abs(dy - (-50.0)) < 1e-12
    assert abs(y1 - 950.0) < 1e-12
    assert abs(g_cut - (-5.0)) < 1e-12
    assert abs(dt - (-12.5)) < 1e-12
    assert abs(ds_prim - 7.5) < 1e-12
    assert abs(round(s1_cut_pct, 2) - 0.79) < 1e-12
    assert abs(round(b1_cut, 2) - 86.79) < 1e-12
    assert abs(round(b1_cut - b1_base, 2) - 3.59) < 1e-12

    # Sanity check em reais: B1 = 800*1,04 - 7,5 = 824,5; 824,5 / 950 = 86,7895%
    assert abs(((800.0 * 1.04 - 7.5) / 950.0) * 100.0 - b1_cut) < 1e-12

    # Contraste em pleno emprego (k_ef = 0,40 -> dy = -8 bi, g = 2,0% -> 1,2%, r cai de 5,0% para 4,0%)
    # Mostra melhora simultânea de s1 e queda de r
    dy_full = 0.40 * dg  # -8 bi
    dt_full = t * dy_full  # -2 bi
    ds_prim_full = dt_full - dg  # +18 bi (90% do corte vira primário!)
    assert abs(ds_prim_full - 18.0) < 1e-12


def verify_ex_09() -> None:
    """Ex. 9 (construct): pacote fiscal temporário na recessão + consolidação pós-recessão."""
    y0 = 2500.0
    c, t = 0.80, 0.25
    k = multiplier_closed(c, t)
    assert abs(k - 2.5) < 1e-12

    # (a) Fase 1: meta Delta Y = +100 bi (4,0% de Y0)
    target_dy = 100.0
    delta_g = target_dy / k
    delta_t = t * target_dy
    delta_s_prim = delta_t - delta_g
    assert abs(delta_g - 40.0) < 1e-12
    assert abs((delta_g / y0) * 100.0 - 1.60) < 1e-12
    assert abs(delta_t - 25.0) < 1e-12
    assert abs(delta_s_prim - (-15.0)) < 1e-12
    assert abs((delta_s_prim / y0) * 100.0 - (-0.60)) < 1e-12

    # (b) Fase 2: b2 = 78,0%, r = 5,0%, g = 2,5%
    b2 = 78.0
    s_star = stabilizing_primary(b2, 5.0, 2.5)
    s_target = s_star + 1.0
    b3 = step_debt_gdp(b2, 5.0, 2.5, s_target)
    assert abs(round(s_star, 2) - 1.90) < 1e-12
    assert abs(round(s_target, 2) - 2.90) < 1e-12
    assert abs(b3 - 77.0) < 1e-12
    # Também confere com s_target arredondado para 2,90%:
    assert abs(round(step_debt_gdp(b2, 5.0, 2.5, 2.90), 2) - 77.00) < 1e-12


def verify_ex_10() -> None:
    """Ex. 10 (critique): auditoria das 4 passagens do memorando sobre Alvorada."""
    y = 3000.0
    t_rev, g_exp, j_int = 630.0, 600.0, 210.0
    inv = 480.0

    # Passagem (1) — CORRETA: saldos setoriais com juros (X - M = 0) usam S_nom
    s_prim = primary_balance(t_rev, g_exp)
    s_nom = nominal_balance(s_prim, j_int)
    s_priv_true = inv - s_nom  # 480 + 180 = 660 bi (memorando correto!)
    s_priv_wrong_omitting_j = inv - s_prim  # 480 - 30 = 450 bi (armadilha se omitir J)
    assert abs(s_prim - 30.0) < 1e-12
    assert abs(s_nom - (-180.0)) < 1e-12
    assert abs(s_priv_true - 660.0) < 1e-12
    assert abs((s_priv_true - inv) + (t_rev - g_exp - j_int)) < 1e-12
    assert abs(s_priv_wrong_omitting_j - 450.0) < 1e-12

    # Passagem (2): multiplicador fechado (2,5 -> 75 bi) vs aberto (5/3 -> 50 bi) vs crowding out
    c, t_rate, m = 0.75, 0.20, 0.20
    dg = 30.0
    k_closed = multiplier_closed(c, t_rate)
    k_open = multiplier_open(c, t_rate, m)
    assert abs(k_closed - 2.5) < 1e-12
    assert abs(k_closed * dg - 75.0) < 1e-12
    assert abs(k_open - (5.0 / 3.0)) < 1e-12
    assert abs(k_open * dg - 50.0) < 1e-12
    # Exemplo ilustrativo de crowding out em pleno emprego (Delta I = -18 bi)
    dy_crowd = k_open * (dg - 18.0)
    assert abs(dy_crowd - 20.0) < 1e-12
    assert abs(round(dy_crowd / dg, 2) - 0.67) < 1e-12

    # Passagem (3): taxa nominal sem Fisher e sem (1+g) vs cálculo exato
    b0 = 80.0
    i_pct, pi_pct, g_pct = 10.0, 4.0, 2.0
    s1_pct = (s_prim / y) * 100.0
    assert abs(s1_pct - 1.0) < 1e-12

    s_star_wrong = ((i_pct - g_pct) / 100.0) * b0  # 6,40%
    delta_b_wrong = s_star_wrong - s1_pct  # +5,40 p.p.
    assert abs(s_star_wrong - 6.40) < 1e-12
    assert abs(delta_b_wrong - 5.40) < 1e-12

    r_exact = fisher_exact_pct(i_pct, pi_pct)
    s_star_true = stabilizing_primary(b0, r_exact, g_pct)
    b1_true = step_debt_gdp(b0, r_exact, g_pct, s1_pct)
    assert abs(round(r_exact, 2) - 5.77) < 1e-12
    assert abs(round(s_star_true, 2) - 2.96) < 1e-12
    assert abs(round(b1_true - b0, 2) - 1.96) < 1e-12
    assert abs(round(b1_true, 2) - 81.96) < 1e-12

    # Sanity check nominal direto na Passagem (3)
    b1_nom = (1.10 / (1.02 * 1.04)) * b0 - s1_pct
    assert abs(b1_nom - b1_true) < 1e-12


def verify_ex_11() -> None:
    """Ex. 11 (synthesis): coordenação fiscal-monetária, prêmio de risco e dominância fiscal."""
    y0 = 4000.0
    b0 = 85.0
    c, t = 0.80, 0.25
    k = multiplier_closed(c, t)
    dg = 80.0
    di = -60.0

    # (a) Regime 1: dominância monetária com âncora fiscal (r*=3,5, pi*=3,0, pi1=4,5, y_gap=+1,0, g=2,5)
    i1 = taylor_rule(3.5, 3.0, 4.5, y_gap=1.0, phi_pi=1.5, phi_y=0.5)
    r1 = fisher_exact_pct(i1, 4.5)
    s_star_1 = stabilizing_primary(b0, r1, 2.5)
    assert abs(i1 - 9.25) < 1e-12
    assert abs(round(r1, 2) - 4.55) < 1e-12
    assert abs(round(s_star_1, 2) - 1.70) < 1e-12

    # Crowding out no Regime 1
    dy = k * (dg + di)
    k_eff = dy / dg
    dt = t * dy
    ds_prim = dt - dg
    ds_prim_pct = (ds_prim / y0) * 100.0
    assert abs(dy - 50.0) < 1e-12
    assert abs(k_eff - 0.625) < 1e-12
    assert abs(dt - 12.5) < 1e-12
    assert abs(ds_prim - (-67.5)) < 1e-12
    assert abs(round(ds_prim_pct, 2) - (-1.69)) < 1e-12

    # (b) Regime 2: prêmio de risco (+3,0 p.p. em r) e desaceleração (g cai para 1,0%)
    r2 = r1 + 3.0
    s_star_2 = stabilizing_primary(b0, r2, 1.0)
    jump_s = s_star_2 - s_star_1
    assert abs(round(r2, 2) - 7.55) < 1e-12
    assert abs(round(s_star_2, 2) - 5.51) < 1e-12
    assert abs(round(jump_s, 2) - 3.81) < 1e-12

    # Via alternativa: decomposição sequencial do salto de +3,81 p.p.
    s_star_mid = stabilizing_primary(b0, r2, 2.5)  # só o prêmio de risco (+3,0 p.p. em r)
    eff_risk = s_star_mid - s_star_1
    eff_growth = s_star_2 - s_star_mid
    share_risk = (eff_risk / jump_s) * 100.0
    share_growth = (eff_growth / jump_s) * 100.0
    assert abs(round(s_star_mid, 2) - 4.18) < 1e-12
    assert abs(round(eff_risk, 2) - 2.49) < 1e-12
    assert abs(round(eff_growth, 2) - 1.32) < 1e-12
    assert abs((eff_risk + eff_growth) - jump_s) < 1e-12
    assert abs(round(share_risk, 1) - 65.3) < 1e-12
    assert abs(round(share_growth, 1) - 34.7) < 1e-12


def verify_ex_12() -> None:
    """Ex. 12 (Desafio integrador): dossiê fiscal em três fases (bonança, recessão e pleno emprego)."""
    y1 = 5000.0
    c, t = 0.80, 0.25
    k = multiplier_closed(c, t)
    assert abs(k - 2.5) < 1e-12

    # Fase 1: b0 = 61,50%, r1 = 4,5%, g1 = 2,5%, T1 = 1115 bi, G1 = 980 bi, J1 = 235 bi
    b0 = 61.50
    s_prim_1 = primary_balance(1115.0, 980.0)
    s_nom_1 = nominal_balance(s_prim_1, 235.0)
    s1_pct = (s_prim_1 / y1) * 100.0
    s_nom_1_pct = (s_nom_1 / y1) * 100.0
    s_star_1 = stabilizing_primary(b0, 4.5, 2.5)
    b1 = step_debt_gdp(b0, 4.5, 2.5, s1_pct)
    assert abs(s_prim_1 - 135.0) < 1e-12
    assert abs(s_nom_1 - (-100.0)) < 1e-12
    assert abs(s1_pct - 2.70) < 1e-12
    assert abs(s_nom_1_pct - (-2.00)) < 1e-12
    assert abs(s_star_1 - 1.20) < 1e-12
    assert abs((b1 - b0) - (-1.50)) < 1e-12
    assert abs(b1 - 60.00) < 1e-12

    # Fase 2: recessão aguda com juros baixos (b1 = 60,00%, r2 = 1,2%, g2 = -4,0%, s2 = -6,75%)
    # Pacote temporário Delta G = 120 bi sob juros fixos
    dg2 = 120.0
    dy2 = k * dg2
    dt2 = t * dy2
    ds_prim_2_pkg = dt2 - dg2
    snowball_2 = stabilizing_primary(b1, 1.2, -4.0)
    b2 = step_debt_gdp(b1, 1.2, -4.0, -6.75)
    assert abs(dy2 - 300.0) < 1e-12
    assert abs(dt2 - 75.0) < 1e-12
    assert abs(ds_prim_2_pkg - (-45.0)) < 1e-12
    assert abs(snowball_2 - 3.25) < 1e-12
    assert abs((b2 - b1) - 10.00) < 1e-12
    assert abs(b2 - 70.00) < 1e-12

    # Fase 3: pleno emprego, gasto permanente (Delta G = 80 bi, Delta I = -64 bi),
    # i3 = 12,5%, pi3 = 5,0%, g3 = 2,0%, s3 = -1,00%
    dg3 = 80.0
    di3 = -64.0
    dy3 = k * (dg3 + di3)
    k_eff_3 = dy3 / dg3
    dt3 = t * dy3
    ds_prim_3_pkg = dt3 - dg3
    assert abs(dy3 - 40.0) < 1e-12
    assert abs(k_eff_3 - 0.50) < 1e-12
    assert abs(dt3 - 10.0) < 1e-12
    assert abs(ds_prim_3_pkg - (-70.0)) < 1e-12

    r3 = fisher_exact_pct(12.5, 5.0)
    s_star_3 = stabilizing_primary(b2, r3, 2.0)
    b3 = step_debt_gdp(b2, r3, 2.0, -1.0)
    delta_b3 = b3 - b2
    assert abs(round(r3, 2) - 7.14) < 1e-12
    assert abs(round(s_star_3, 2) - 3.53) < 1e-12
    assert abs(round(delta_b3, 2) - 4.53) < 1e-12
    assert abs(round(b3, 2) - 74.53) < 1e-12

    # Via alternativa direta em fatores nominais na Fase 3
    b3_nom = (1.125 / (1.02 * 1.05)) * b2 - (-1.0)
    assert abs(b3_nom - b3) < 1e-12
    assert abs(round(b3_nom, 2) - 74.53) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-04.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01_b1 = verify_ex_01()
    ex02_dy = verify_ex_02()
    ex03_s_star = verify_ex_03()
    ex04_gap = verify_ex_04()
    ex05_s_star = verify_ex_05()
    verify_ex_06()
    verify_ex_07()
    verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    verify_ex_11()
    verify_ex_12()

    validate_env_numeric_checks({
        "pratica-parte-04-ex-01": ex01_b1,
        "pratica-parte-04-ex-02": ex02_dy,
        "pratica-parte-04-ex-03": ex03_s_star,
        "pratica-parte-04-ex-04": ex04_gap,
        "pratica-parte-04-ex-05": ex05_s_star,
    })
    print("pratica_parte_04_verify.py: todas as 12 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
