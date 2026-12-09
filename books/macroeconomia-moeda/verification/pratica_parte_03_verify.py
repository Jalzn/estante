from __future__ import annotations

import json
import math
import os


def taylor_rule(
    r_star: float,
    pi_star: float,
    pi_t: float,
    output_gap: float,
    phi_pi: float = 1.5,
    phi_y: float = 0.5,
) -> float:
    """Regra de Taylor (Equação 7.1): i_t = r* + pi* + phi_pi*(pi_t - pi*) + phi_y*y_gap (em %)."""
    return r_star + pi_star + phi_pi * (pi_t - pi_star) + phi_y * output_gap


def taylor_rule_original(
    r_star: float,
    pi_star: float,
    pi_t: float,
    output_gap: float,
    phi_pi: float = 1.5,
    phi_y: float = 0.5,
) -> float:
    """Forma original de Taylor (1993): i_t = r* + pi_t + (phi_pi - 1)*(pi_t - pi*) + phi_y*y_gap (em %)."""
    return r_star + pi_t + (phi_pi - 1.0) * (pi_t - pi_star) + phi_y * output_gap


def fisher_exact_pct(i_pct: float, pi_pct: float) -> float:
    """Equação exata de Fisher em %: r = ((1 + i) / (1 + pi) - 1) * 100."""
    return (((1.0 + i_pct / 100.0) / (1.0 + pi_pct / 100.0)) - 1.0) * 100.0


def annualized_inflation_pct(monthly_pi_pct: float, months: int = 12) -> float:
    """Inflação acumulada/anualizada em %: ((1 + pi_m)^months - 1) * 100."""
    return (((1.0 + monthly_pi_pct / 100.0) ** months) - 1.0) * 100.0


def olivera_tanzi_preserved_pct(monthly_pi_pct: float, lag_months: int) -> float:
    """Fração real preservada da receita tributária com atraso de lag_months (em %)."""
    return (1.0 / ((1.0 + monthly_pi_pct / 100.0) ** lag_months)) * 100.0


def urv_average_wage(w_peak: float, monthly_pi_pct: float, n_months: int) -> float:
    """Equação (8.1): média real salarial no ciclo de n meses sob inflação mensal constante."""
    factor = 1.0 + monthly_pi_pct / 100.0
    total = sum(w_peak / (factor ** k) for k in range(n_months))
    return total / n_months


def zero_coupon_price(face_value: float, rate_pct: float, years: int) -> float:
    """Equação (6.1): preço de título prefixado zero-cupom P = F / (1 + i)^n."""
    return face_value / ((1.0 + rate_pct / 100.0) ** years)


def verify_ex_01() -> float:
    """Ex. 1: Regra de Taylor + Fisher exata com phi_pi = 1,5 vs. phi_pi = 0,75."""
    r_star, pi_star, pi_t, y_gap = 3.0, 2.5, 6.5, 1.0

    # (a) Princípio de Taylor respeitado (phi_pi = 1,5)
    i_a = taylor_rule(r_star, pi_star, pi_t, y_gap, phi_pi=1.5, phi_y=0.5)
    i_a_orig = taylor_rule_original(r_star, pi_star, pi_t, y_gap, phi_pi=1.5, phi_y=0.5)
    r_a = fisher_exact_pct(i_a, pi_t)

    assert abs(i_a - 12.0) < 1e-12
    assert abs(i_a_orig - i_a) < 1e-12
    assert abs(round(r_a, 2) - 5.16) < 1e-12
    assert r_a > r_star  # contracionista

    # (b) Resposta tímida violando o Princípio de Taylor (phi_pi = 0,75)
    i_b = taylor_rule(r_star, pi_star, pi_t, y_gap, phi_pi=0.75, phi_y=0.5)
    i_b_orig = taylor_rule_original(r_star, pi_star, pi_t, y_gap, phi_pi=0.75, phi_y=0.5)
    r_b = fisher_exact_pct(i_b, pi_t)

    assert abs(i_b - 9.0) < 1e-12
    assert abs(i_b_orig - i_b) < 1e-12
    assert abs(round(r_b, 2) - 2.35) < 1e-12
    assert r_b < r_star  # expansionista apesar de i = 9,00%

    # Diferenças frente a r* = 3,00%
    assert abs(round(r_a - r_star, 2) - 2.16) < 1e-12
    assert abs(round(r_b - r_star, 2) - (-0.65)) < 1e-12

    # Sanity check: recomposição (1 + r_a)*(1 + pi_t) = 1 + i_a
    assert abs((1.0 + r_a / 100.0) * (1.0 + pi_t / 100.0) - (1.0 + i_a / 100.0)) < 1e-12

    # Traps para r_a = 5,16%:
    assert abs((i_a - pi_t) - 5.50) < 1e-12  # aproximação linear i - pi
    assert abs(i_a - 12.0) < 1e-12  # informou taxa nominal i_t
    assert abs(round(r_b, 2) - 2.35) < 1e-12  # informou r_t do item (b)
    i_no_gap = taylor_rule(r_star, pi_star, pi_t, 0.0, phi_pi=1.5, phi_y=0.5)
    assert abs(round(fisher_exact_pct(i_no_gap, pi_t), 2) - 4.69) < 1e-12  # omitiu hiato
    assert abs(round(fisher_exact_pct(i_a, pi_star), 2) - 9.27) < 1e-12  # descontou pela meta

    return round(r_a, 2)


def verify_ex_02() -> float:
    """Ex. 2: Hiperinflação mensal (60%/mês), critério de Cagan e efeito Olivera-Tanzi."""
    pi_m = 60.0
    factor_6 = (1.0 + pi_m / 100.0) ** 6
    factor_12 = (1.0 + pi_m / 100.0) ** 12
    pi_12 = annualized_inflation_pct(pi_m, 12)

    assert abs(round(factor_6, 2) - 16.78) < 1e-12
    assert abs(round(factor_12, 2) - 281.47) < 1e-12
    assert abs(round(pi_12) - 28047) < 1e-12
    assert pi_m > 50.0  # acima do corte de Cagan

    # (b) Olivera-Tanzi com atraso de 2 meses
    factor_2 = (1.0 + pi_m / 100.0) ** 2
    preserved = olivera_tanzi_preserved_pct(pi_m, 2)
    loss = 100.0 - preserved
    assert abs(factor_2 - 2.56) < 1e-12
    assert abs(round(preserved, 2) - 39.06) < 1e-12
    assert abs(round(loss, 2) - 60.94) < 1e-12

    # Sanity check: (1,60)^6 * (1,60)^6 = (1,60)^12 e comparação com corte de Cagan (50%/mês -> 12875%)
    assert abs(factor_6 * factor_6 - factor_12) < 1e-9
    cagan_12 = annualized_inflation_pct(50.0, 12)
    assert abs(round(cagan_12) - 12875) < 1e-12
    assert pi_12 > cagan_12

    # Traps para pi_12 = 28047%:
    assert abs(12.0 * pi_m - 720.0) < 1e-12  # soma linear 12 * 60%
    assert abs(round(factor_12, 2) - 281.47) < 1e-12  # fator multiplicativo bruto
    assert abs(round(factor_12 - 1.0, 2) - 280.47) < 1e-12  # taxa em forma decimal
    assert abs(round(factor_12 * 100.0) - 28147) < 1e-12  # esqueceu de subtrair 1 antes de *100

    return float(round(pi_12))


def verify_ex_03() -> float:
    """Ex. 3: Regra de Taylor no ZLB com deflação (-2,0%) e piso negativo (-0,5%)."""
    r_star, pi_star, pi_t, y_gap = 1.5, 2.0, -2.0, -4.0

    # (a) Prescrição nominal da Regra de Taylor
    i_taylor = taylor_rule(r_star, pi_star, pi_t, y_gap, phi_pi=1.5, phi_y=0.5)
    r_taylor = fisher_exact_pct(i_taylor, pi_t)
    assert abs(i_taylor - (-4.50)) < 1e-12
    assert abs(round(r_taylor, 2) - (-2.55)) < 1e-12

    # (b) Piso nominal i_min = 0,0%
    r_zlb_0 = fisher_exact_pct(0.0, pi_t)
    gap_to_neutral = r_zlb_0 - r_star
    assert abs(round(r_zlb_0, 2) - 2.04) < 1e-12
    assert abs(round(gap_to_neutral, 2) - 0.54) < 1e-12
    assert r_zlb_0 > r_star  # política apertada em plena recessão

    # (c) Piso levemente negativo i_min = -0,5%
    r_zlb_neg = fisher_exact_pct(-0.5, pi_t)
    assert abs(round(r_zlb_neg, 2) - 1.53) < 1e-12
    assert r_zlb_neg > r_star  # ainda acima do neutro

    # Sanity check: (1 + r_zlb_0)*(1 + pi_t) = 1
    assert abs((1.0 + r_zlb_0 / 100.0) * (1.0 + pi_t / 100.0) - 1.0) < 1e-12

    # Traps para r_zlb_0 = 2,04%:
    assert abs(-2.0 - (-2.0)) < 1e-12  # erro de sinal (-2,0%)
    assert abs((0.0 - pi_t) - 2.0) < 1e-12  # aproximação linear i - pi = 2,00%
    assert abs(round(r_zlb_neg, 2) - 1.53) < 1e-12  # resultado do item (c)
    assert abs(i_taylor - (-4.5)) < 1e-12  # taxa nominal de Taylor do item (a)
    assert abs(round(gap_to_neutral, 2) - 0.54) < 1e-12  # desvio frente a r*

    return round(r_zlb_0, 2)


def verify_ex_04() -> float:
    """Ex. 4: Conversão salarial média em URV (n=4, pi=25%, w_pico=1600) vs. pico."""
    w_peak = 1600.0
    pi_m = 25.0
    n_months = 4

    steps = [w_peak / ((1.0 + pi_m / 100.0) ** k) for k in range(n_months)]
    assert abs(steps[0] - 1600.0) < 1e-12
    assert abs(steps[1] - 1280.0) < 1e-12
    assert abs(steps[2] - 1024.0) < 1e-12
    assert abs(steps[3] - 819.2) < 1e-12
    assert abs(sum(steps) - 4723.2) < 1e-12

    w_bar = urv_average_wage(w_peak, pi_m, n_months)
    assert abs(w_bar - 1180.8) < 1e-12
    share_of_peak = (w_bar / w_peak) * 100.0
    assert abs(share_of_peak - 73.8) < 1e-12

    # (b) Choque percentual de converter pelo pico
    peak_shock_pct = ((w_peak / w_bar) - 1.0) * 100.0
    assert abs(round(peak_shock_pct, 2) - 35.50) < 1e-12

    # Sanity check: soma geométrica fechada com q = 0,8
    q = 1.0 / 1.25
    w_bar_geo = (w_peak / n_months) * ((1.0 - q ** n_months) / (1.0 - q))
    assert abs(w_bar_geo - w_bar) < 1e-12

    # Traps para w_bar = 1180,80 URV:
    assert abs((steps[0] + steps[-1]) / 2.0 - 1209.6) < 1e-12  # média apenas de pico e piso
    w_wrong_k = sum(w_peak / (1.25 ** k) for k in range(1, 5)) / 4.0
    assert abs(round(w_wrong_k, 2) - 944.64) < 1e-12  # usou k=1..4 em vez de k=0..3
    w_linear_drop = sum([1600.0, 1200.0, 800.0, 400.0]) / 4.0
    assert abs(w_linear_drop - 1000.0) < 1e-12  # subtração linear de 25% por mês
    assert abs(round(peak_shock_pct, 2) - 35.50) < 1e-12  # informou o choque % do item (b)

    return round(w_bar, 2)


def verify_ex_05() -> float:
    """Ex. 5: Cadeia no laboratório Taylor (equilíbrio, choque aquecido, atraso phi_pi=0,5, ZLB)."""
    r_star, pi_star = 4.0, 3.0

    # (a) Equilíbrio inicial
    i_0 = taylor_rule(r_star, pi_star, 3.0, 0.0, phi_pi=1.5, phi_y=0.5)
    r_0 = fisher_exact_pct(i_0, 3.0)
    assert abs(i_0 - 7.0) < 1e-12
    assert abs(round(r_0, 2) - 3.88) < 1e-12

    # (b) Choque aquecido: pi = 5,0%, y_gap = +2,0%, phi_pi = 1,5
    i_1 = taylor_rule(r_star, pi_star, 5.0, 2.0, phi_pi=1.5, phi_y=0.5)
    r_1 = fisher_exact_pct(i_1, 5.0)
    assert abs(i_1 - 11.0) < 1e-12
    assert abs(round(r_1, 2) - 5.71) < 1e-12

    # (c) Atraso monetário: mesma inflação e hiato, mas phi_pi = 0,5
    i_2 = taylor_rule(r_star, pi_star, 5.0, 2.0, phi_pi=0.5, phi_y=0.5)
    r_2 = fisher_exact_pct(i_2, 5.0)
    assert abs(i_2 - 9.0) < 1e-12
    assert abs(round(r_2, 2) - 3.81) < 1e-12
    assert r_2 < r_star  # postura expansionista!

    # Diferença de juro real exato entre (b) e (c)
    diff_r = r_1 - r_2
    assert abs(round(diff_r, 2) - 1.90) < 1e-12
    assert abs(round(r_1, 2) - round(r_2, 2) - 1.90) < 1e-12

    # Via alternativa direta: Delta r = Delta i / (1 + pi_1)
    diff_r_alt = ((i_1 - i_2) / (1.0 + 5.0 / 100.0))
    assert abs(diff_r_alt - diff_r) < 1e-12

    # (d) Recessão profunda com choque estrutural: r* = 1,0%, pi = 0,0%, y_gap = -5,0%, phi_pi = 1,5
    i_3 = taylor_rule(1.0, pi_star, 0.0, -5.0, phi_pi=1.5, phi_y=0.5)
    assert abs(i_3 - (-3.00)) < 1e-12

    # Traps para diff_r = 1,90 p.p.:
    assert abs((i_1 - i_2) - 2.0) < 1e-12  # diferença nominal sem dividir por 1,05
    assert abs(round(r_1, 2) - 5.71) < 1e-12  # informou apenas r_1
    assert abs(round(r_2, 2) - 3.81) < 1e-12  # informou apenas r_2
    assert abs(round(r_2 - r_1, 2) - (-1.90)) < 1e-12  # sinal invertido

    return round(diff_r, 2)


def verify_ex_06() -> None:
    """Ex. 6: Verificação de parâmetros ilustrativos da cadeia entre três regimes monetários."""
    # (a) Alta da taxa básica de 8% para 10% (+2,0 p.p.) sob expectativas ancoradas em 3,0%
    r_before = fisher_exact_pct(8.0, 3.0)
    r_after = fisher_exact_pct(10.0, 3.0)
    assert abs(round(r_before, 2) - 4.85) < 1e-12
    assert abs(round(r_after, 2) - 6.80) < 1e-12
    assert abs(round(r_after - r_before, 2) - 1.94) < 1e-12

    # (c) No ZLB, título de 10 anos caindo de 4,0% para 3,0% sobe de 67,56 para 74,41 (+10,14%)
    p_4 = zero_coupon_price(100.0, 4.0, 10)
    p_3 = zero_coupon_price(100.0, 3.0, 10)
    gain_pct = ((p_3 / p_4) - 1.0) * 100.0
    assert abs(round(p_4, 2) - 67.56) < 1e-12
    assert abs(round(p_3, 2) - 74.41) < 1e-12
    assert abs(round(gain_pct, 2) - 10.14) < 1e-12


def verify_ex_07() -> None:
    """Ex. 7: Verificação dos dados empíricos citados na avaliação sobre QE e defasagens (cap09-chart-fed-zlb)."""
    # Médias oficiais do gráfico cap09-chart-fed-zlb: 2010, 2012, 2015, 2021, 2022, 2023, 2024
    cpi_post_2008 = [1.6, 2.1, 0.1]
    avg_cpi_zlb = sum(cpi_post_2008) / len(cpi_post_2008)
    assert abs(round(avg_cpi_zlb, 2) - 1.27) < 1e-12

    # Juro real ex-post nos EUA em 2021 (0,08% vs 4,7%) e 2022 (1,68% vs 8,0%)
    r_2021 = fisher_exact_pct(0.08, 4.7)
    r_2022 = fisher_exact_pct(1.68, 8.0)
    assert abs(round(r_2021, 2) - (-4.41)) < 1e-12
    assert abs(round(r_2022, 2) - (-5.85)) < 1e-12

    # Balanço do Fed: 0,89 tri (2007) -> 4,50 tri (2014): multiplicou-se por ~5,06x
    assert abs(round(4.50 / 0.89, 2) - 5.06) < 1e-12


def verify_ex_08() -> None:
    """Ex. 8: Verificação quantitativa auxiliar na avaliação sobre autonomia do banco central."""
    # Ilustração de inconsistência temporal na Curva de Phillips (cap03):
    # Se expectativas sobem de pi^e = 3,0% para pi^e = 6,0% sem ganho permanente de emprego (u = u*),
    # a inflação de equilíbrio salta +3,0 p.p. e exige taxa nominal mais alta só para manter o mesmo r*.
    r_star = 4.0
    i_anchored = ((1.0 + r_star / 100.0) * 1.03 - 1.0) * 100.0
    i_unanchored = ((1.0 + r_star / 100.0) * 1.06 - 1.0) * 100.0
    assert abs(round(i_anchored, 2) - 7.12) < 1e-12
    assert abs(round(i_unanchored, 2) - 10.24) < 1e-12
    assert abs(round(i_unanchored - i_anchored, 2) - 3.12) < 1e-12


def verify_ex_09() -> None:
    """Ex. 9: Construção de programa anti-inercial (n=3, pi=20%, w_pico=900) + Taylor pós-estabilização."""
    w_peak, pi_m, n_months = 900.0, 20.0, 3
    steps = [w_peak / ((1.0 + pi_m / 100.0) ** k) for k in range(n_months)]
    assert abs(steps[0] - 900.0) < 1e-12
    assert abs(steps[1] - 750.0) < 1e-12
    assert abs(steps[2] - 625.0) < 1e-12
    assert abs(sum(steps) - 2275.0) < 1e-12

    w_bar = urv_average_wage(w_peak, pi_m, n_months)
    assert abs(round(w_bar, 2) - 758.33) < 1e-12
    peak_shock = ((w_peak / w_bar) - 1.0) * 100.0
    assert abs(round(peak_shock, 2) - 18.68) < 1e-12

    # Inflação anualizada equivalente a 20%/mês
    pi_annual_20 = annualized_inflation_pct(20.0, 12)
    assert abs(round(pi_annual_20, 2) - 791.61) < 1e-12

    # (c) Pós-estabilização: r* = 4,0%, pi* = 3,0%, pi = 4,5%, y_gap = 0,0%
    r_star, pi_star, pi_post = 4.0, 3.0, 4.5
    i_15 = taylor_rule(r_star, pi_star, pi_post, 0.0, phi_pi=1.5, phi_y=0.5)
    r_15 = fisher_exact_pct(i_15, pi_post)
    assert abs(i_15 - 9.25) < 1e-12
    assert abs(round(r_15, 2) - 4.55) < 1e-12
    assert r_15 > r_star

    # Contraste com violação do Princípio de Taylor (phi_pi = 0,8)
    i_08 = taylor_rule(r_star, pi_star, pi_post, 0.0, phi_pi=0.8, phi_y=0.5)
    r_08 = fisher_exact_pct(i_08, pi_post)
    assert abs(i_08 - 8.20) < 1e-12
    assert abs(round(r_08, 2) - 3.54) < 1e-12
    assert r_08 < r_star


def verify_ex_10() -> None:
    """Ex. 10: Auditoria das 4 passagens do parecer sobre Meridiana."""
    # Passagem (1): i = 10,0%, pi^e = 8,0%, r* = 3,5%
    r_0 = fisher_exact_pct(10.0, 8.0)
    assert abs(round(r_0, 2) - 1.85) < 1e-12
    assert abs(round(r_0 - 3.5, 2) - (-1.65)) < 1e-12  # 1,65 p.p. abaixo do neutro

    # Passagem (2): pi sobe para 10,0% (+2,0 p.p.) e i sobe para 11,5% (+1,5 p.p.)
    r_1 = fisher_exact_pct(11.5, 10.0)
    delta_r = r_1 - r_0
    phi_implied = (11.5 - 10.0) / (10.0 - 8.0)
    assert abs(round(r_1, 2) - 1.36) < 1e-12
    assert abs(round(delta_r, 2) - (-0.49)) < 1e-12  # juro real CAIU 0,49 p.p.
    assert abs(phi_implied - 0.75) < 1e-12  # phi_pi implícito < 1!

    # Passagem (3): ZLB (i = 0,0%) com deflação (-2,0%) e QE de R$ 80 bi
    r_zlb = fisher_exact_pct(0.0, -2.0)
    assert abs(round(r_zlb, 2) - 2.04) < 1e-12
    # Título de 10 anos passando de 4,0% para 3,0% valoriza +10,14%
    p_4 = zero_coupon_price(100.0, 4.0, 10)
    p_3 = zero_coupon_price(100.0, 3.0, 10)
    assert abs(round((p_3 / p_4 - 1.0) * 100.0, 2) - 10.14) < 1e-12

    # Passagem (4): 30%/mês anualizado = 2230%
    pi_30_ann = annualized_inflation_pct(30.0, 12)
    assert abs(round(pi_30_ann) - 2230) < 1e-12


def verify_ex_11() -> None:
    """Ex. 11: Contas-T de QE vs. transferência fiscal (R$ 80 bi), título de 10 anos e saída por Taylor."""
    res_0, bonds_0, loans_0 = 30.0, 220.0, 550.0
    dep_0, eq_0 = 720.0, 80.0
    assets_0 = res_0 + bonds_0 + loans_0
    assert abs(assets_0 - 800.0) < 1e-12
    assert abs(assets_0 - (dep_0 + eq_0)) < 1e-12
    assert abs(assets_0 / eq_0 - 10.0) < 1e-12

    shock = 80.0

    # (a)(i) QE de R$ 80 bi comprados diretamente do banco comercial
    res_qe = res_0 + shock
    bonds_qe = bonds_0 - shock
    assets_qe = res_qe + bonds_qe + loans_0
    dep_qe = dep_0
    lev_qe = assets_qe / eq_0
    assert abs(res_qe - 110.0) < 1e-12
    assert abs(bonds_qe - 140.0) < 1e-12
    assert abs(assets_qe - 800.0) < 1e-12
    assert abs(dep_qe - 720.0) < 1e-12
    assert abs(lev_qe - 10.0) < 1e-12

    # (a)(ii) Transferência fiscal direta de R$ 80 bi depositados nas contas das famílias
    res_fisc = res_0 + shock
    assets_fisc = res_fisc + bonds_0 + loans_0
    dep_fisc = dep_0 + shock
    lev_fisc = assets_fisc / eq_0
    assert abs(res_fisc - 110.0) < 1e-12
    assert abs(assets_fisc - 880.0) < 1e-12
    assert abs(dep_fisc - 800.0) < 1e-12
    assert abs(assets_fisc - (dep_fisc + eq_0)) < 1e-12
    assert abs(lev_fisc - 11.0) < 1e-12

    # (b) Título zero-cupom de 10 anos (face 100): juro cai de 5,0% para 4,0%
    p_before = zero_coupon_price(100.0, 5.0, 10)
    p_after = zero_coupon_price(100.0, 4.0, 10)
    gain_pct = ((p_after / p_before) - 1.0) * 100.0
    assert abs(round(p_before, 2) - 61.39) < 1e-12
    assert abs(round(p_after, 2) - 67.56) < 1e-12
    assert abs(round(gain_pct, 2) - 10.04) < 1e-12

    # (c) Saída sob choque híbrido: r* = 1,5%, pi* = 2,0%, pi = 7,0%, y_gap = +1,0%, phi_pi = 1,5, phi_y = 0,5
    i_exit = taylor_rule(1.5, 2.0, 7.0, 1.0, phi_pi=1.5, phi_y=0.5)
    r_exit = fisher_exact_pct(i_exit, 7.0)
    r_if_zero = fisher_exact_pct(0.0, 7.0)
    assert abs(i_exit - 11.50) < 1e-12
    assert abs(round(r_exit, 2) - 4.21) < 1e-12
    assert abs(round(r_if_zero, 2) - (-6.54)) < 1e-12


def verify_ex_12() -> None:
    """Ex. 12 (Desafio integrador): 3 episódios monetários ligando cap07, cap08 e cap09."""
    # Episódio 1 (1992): pi_m = 40%/mês, atraso tributário = 2 meses, n = 3, w_pico = 1470 URV
    pi_m = 40.0
    pi_ann = annualized_inflation_pct(pi_m, 12)
    assert abs(round(pi_ann) - 5569) < 1e-12

    preserved = olivera_tanzi_preserved_pct(pi_m, 2)
    tax_loss = 100.0 - preserved
    assert abs((1.40 ** 2) - 1.96) < 1e-12
    assert abs(round(preserved, 2) - 51.02) < 1e-12
    assert abs(round(tax_loss, 2) - 48.98) < 1e-12

    w_peak = 1470.0
    steps = [w_peak / (1.40 ** k) for k in range(3)]
    assert abs(steps[0] - 1470.0) < 1e-12
    assert abs(steps[1] - 1050.0) < 1e-12
    assert abs(steps[2] - 750.0) < 1e-12
    w_bar = urv_average_wage(w_peak, pi_m, 3)
    assert abs(w_bar - 1090.0) < 1e-12
    peak_shock = ((w_peak / w_bar) - 1.0) * 100.0
    assert abs(round(peak_shock, 2) - 34.86) < 1e-12

    # Episódio 2 (2010): ZLB com r* = 1,5%, pi* = 2,0%, pi^e = -1,5%, y_gap = -5,0%
    i_taylor_2010 = taylor_rule(1.5, 2.0, -1.5, -5.0, phi_pi=1.5, phi_y=0.5)
    r_zlb_2010 = fisher_exact_pct(0.0, -1.5)
    assert abs(i_taylor_2010 - (-4.25)) < 1e-12
    assert abs(round(r_zlb_2010, 2) - 1.52) < 1e-12
    assert r_zlb_2010 > 1.50  # acima de r* em plena recessão

    # Episódio 3 (2022-2024): 2022 (i = 2,50%, pi = 8,5%); 2024 (r* = 2,5%, pi* = 3,0%, pi = 4,5%, y_gap = 0)
    r_2022 = fisher_exact_pct(2.50, 8.5)
    i_2024 = taylor_rule(2.5, 3.0, 4.5, 0.0, phi_pi=1.5, phi_y=0.5)
    r_2024 = fisher_exact_pct(i_2024, 4.5)
    delta_r = r_2024 - r_2022
    delta_i = i_2024 - 2.50
    delta_pi = 4.5 - 8.5

    assert abs(round(r_2022, 2) - (-5.53)) < 1e-12
    assert abs(i_2024 - 7.75) < 1e-12
    assert abs(round(r_2024, 2) - 3.11) < 1e-12
    assert abs(round(delta_r, 2) - 8.64) < 1e-12
    assert abs(delta_i - 5.25) < 1e-12
    assert abs(delta_pi - (-4.0)) < 1e-12

    # Via alternativa linear no Episódio 3: Delta r_aprox = Delta i - Delta pi = 9,25 p.p.
    delta_r_lin = delta_i - delta_pi
    assert abs(delta_r_lin - 9.25) < 1e-12
    assert abs(round(delta_r_lin - delta_r, 2) - 0.61) < 1e-12
    disinflation_share_pct = ((-delta_pi) / delta_r_lin) * 100.0
    assert abs(round(disinflation_share_pct, 2) - 43.24) < 1e-12


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida numeric_check de pratica-parte-03.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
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
    ex01_ra = verify_ex_01()
    ex02_pi12 = verify_ex_02()
    ex03_rzlb = verify_ex_03()
    ex04_wbar = verify_ex_04()
    ex05_diffr = verify_ex_05()
    verify_ex_06()
    verify_ex_07()
    verify_ex_08()
    verify_ex_09()
    verify_ex_10()
    verify_ex_11()
    verify_ex_12()

    validate_env_numeric_checks({
        "pratica-parte-03-ex-01": ex01_ra,
        "pratica-parte-03-ex-02": ex02_pi12,
        "pratica-parte-03-ex-03": ex03_rzlb,
        "pratica-parte-03-ex-04": ex04_wbar,
        "pratica-parte-03-ex-05": ex05_diffr,
    })
    print("pratica_parte_03_verify.py: todas as 12 verificacoes passaram com sucesso.")


if __name__ == "__main__":
    main()
