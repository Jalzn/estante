#!/usr/bin/env python3
"""Verificação computacional dos exemplos e exercícios do Capítulo 17 (china-moderna)."""

from __future__ import annotations

import math


def wright_unit_cost(c0: float, q_ratio: float, learning_rate: float) -> float:
    """Calcula c(Q) = c0 * (Q / Q0)^(-beta), com beta = -ln(1 - l) / ln(2)."""
    beta = -math.log(1.0 - learning_rate) / math.log(2.0)
    return c0 * (q_ratio ** (-beta))


def ex_curva_aprendizagem_sobrecapacidade() -> None:
    """Valida o Exemplo 17.1 (sintético/ilustrativo): Lei de Wright e sobrecapacidade."""
    c0 = 160.0        # US$/kWh em Q0 = 50 GWh
    q0 = 50.0         # GWh acumulados
    q1 = 200.0        # GWh acumulados (4x Q0 = duas duplicações)
    l_rate = 0.20     # taxa de aprendizagem de 20% por duplicação
    f_unit_full = 24.0  # custo fixo anualizado por kWh a u = 100%

    beta = -math.log(1.0 - l_rate) / math.log(2.0)
    assert abs(round(beta, 4) - 0.3219) < 1e-9

    # Passo 1: Custo variável após duas duplicações (Q1/Q0 = 4)
    q_ratio = q1 / q0
    assert abs(q_ratio - 4.0) < 1e-12
    c_var_1 = wright_unit_cost(c0, q_ratio, l_rate)
    assert abs(c_var_1 - 102.40) < 1e-9
    var_drop_pct = (1.0 - c_var_1 / c0) * 100.0
    assert abs(var_drop_pct - 36.0) < 1e-9

    # Passo 2: Regime A (expansão equilibrada: D = 160 GWh/ano, K_inst = 200 GWh/ano)
    u_a = 160.0 / 200.0
    assert abs(u_a - 0.80) < 1e-12
    c_fix_a = f_unit_full / u_a
    c_tot_a = c_var_1 + c_fix_a
    p_a = 148.00
    margin_a = p_a - c_tot_a
    margin_a_pct = (margin_a / p_a) * 100.0

    assert abs(c_fix_a - 30.00) < 1e-9
    assert abs(c_tot_a - 132.40) < 1e-9
    assert abs(margin_a - 15.60) < 1e-9
    assert abs(round(margin_a_pct, 1) - 10.5) < 1e-9

    # Passo 3 & 4 (faded): Regime B (sobrecapacidade/neijuan: D = 200 GWh/ano, K_inst = 400 GWh/ano)
    u_b = 200.0 / 400.0
    assert abs(u_b - 0.50) < 1e-12
    c_fix_b = f_unit_full / u_b
    c_tot_b = c_var_1 + c_fix_b
    p_b = 136.00
    margin_b = p_b - c_tot_b
    margin_b_pct = (margin_b / p_b) * 100.0

    assert abs(c_fix_b - 48.00) < 1e-9
    assert abs(c_tot_b - 150.40) < 1e-9
    assert abs(margin_b - (-14.40)) < 1e-9
    assert abs(round(margin_b_pct, 1) - (-10.6)) < 1e-9

    # Margem de contribuição de curto prazo em B (p_b - c_var_1 > 0)
    contrib_b = p_b - c_var_1
    assert abs(contrib_b - 33.60) < 1e-9
    assert contrib_b > 0.0


def ex_17_01() -> None:
    """Valida o Exercício 1 (warmup): três duplicações na curva de aprendizagem solar."""
    c0 = 0.40       # US$/W
    q_ratio = 8.0   # 2^3 = três duplicações
    l_rate = 0.20

    c_new = wright_unit_cost(c0, q_ratio, l_rate)
    assert abs(c_new - 0.2048) < 1e-12
    assert abs(round(c_new, 4) - 0.2048) < 1e-12
    drop_pct = (1.0 - c_new / c0) * 100.0
    assert abs(drop_pct - 48.8) < 1e-9


def ex_17_02() -> None:
    """Valida o Exercício 2 (fading): taxa mínima de utilização (break-even)."""
    c_var = 102.40
    f_full = 24.00
    p1 = 148.00
    p2 = 136.00

    # u* = f / (p - c_var)
    u_star_1 = f_full / (p1 - c_var)
    u_star_2 = f_full / (p2 - c_var)

    assert abs((p1 - c_var) - 45.60) < 1e-9
    assert abs((p2 - c_var) - 33.60) < 1e-9
    assert abs(round(u_star_1 * 100.0, 1) - 52.6) < 1e-9
    assert abs(round(u_star_2 * 100.0, 1) - 71.4) < 1e-9

    price_drop_pct = ((p1 - p2) / p1) * 100.0
    u_jump_pp = (u_star_2 - u_star_1) * 100.0
    assert abs(round(price_drop_pct, 1) - 8.1) < 1e-9
    assert abs(round(u_jump_pp, 1) - 18.8) < 1e-9

    # Verificação inversa: c_tot(u*) == p
    assert abs((c_var + f_full / u_star_1) - p1) < 1e-9
    assert abs((c_var + f_full / u_star_2) - p2) < 1e-9


def ex_17_04() -> None:
    """Valida o Exercício 4 (proof): elasticidade da Lei de Wright e condição de elevação de custo."""
    # Parte (i): verificação numérica da derivada logarítmica (elasticidade = -beta)
    c0 = 100.0
    l_rate = 0.20
    beta = -math.log(1.0 - l_rate) / math.log(2.0)
    q_ratio = 2.0
    eps = 1e-6
    dc_dq = (
        wright_unit_cost(c0, q_ratio + eps, l_rate)
        - wright_unit_cost(c0, q_ratio - eps, l_rate)
    ) / (2.0 * eps)
    elasticity = dc_dq * (q_ratio / wright_unit_cost(c0, q_ratio, l_rate))
    assert abs(elasticity - (-beta)) < 1e-7

    # Parte (ii): exemplo numérico verificando a desigualdade de sobrecapacidade
    f_full = 25.0
    u0 = 0.80
    u1 = 0.45

    c_var_0 = c0
    c_var_1 = wright_unit_cost(c0, q_ratio, l_rate)
    assert abs(c_var_1 - 80.0) < 1e-9

    var_gain = c_var_0 - c_var_1
    fix_loss = f_full * (1.0 / u1 - 1.0 / u0)

    c_tot_0 = c_var_0 + f_full / u0
    c_tot_1 = c_var_1 + f_full / u1
    delta_c_tot = c_tot_1 - c_tot_0

    assert abs(var_gain - 20.00) < 1e-9
    assert abs(round(fix_loss, 2) - 24.31) < 1e-9
    assert abs(c_tot_0 - 131.25) < 1e-9
    assert abs(round(c_tot_1, 2) - 135.56) < 1e-9
    assert abs(delta_c_tot - (fix_loss - var_gain)) < 1e-9
    assert delta_c_tot > 0.0
    assert abs(round(delta_c_tot, 2) - 4.31) < 1e-9


def main() -> None:
    ex_curva_aprendizagem_sobrecapacidade()
    ex_17_01()
    ex_17_02()
    ex_17_04()
    print("cap17_verify.py: todas as asserções passaram com sucesso.")


if __name__ == "__main__":
    main()
