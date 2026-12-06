"""Verificação computacional dos exemplos e exercícios do Capítulo 22.

Execução:
    python3 books/macroeconomia-bancos-centrais/verification/cap22_verify.py
"""

import numpy as np


def ex_22_1():
    """Exemplo 22.1: Armadilha deflacionária sob a Regra de Taylor truncada no ELB."""
    r_star = 1.0
    pi_star = 2.0
    phi_pi = 1.5
    phi_x = 1.0
    sigma = 1.0
    kappa = 0.25
    i_elb = 0.0
    eps_d = -7.0  # choque negativo severo de demanda (em p.p.)

    pi_e = 2.0
    trajetoria = []

    for t in range(1, 5):
        coef = phi_pi * kappa + phi_x
        rhs = r_star + pi_star + phi_pi * (pi_e - pi_star) + coef * (sigma * (pi_e + r_star) + eps_d)
        i_irrestrita = rhs / (1.0 + sigma * coef)
        assert i_irrestrita < i_elb, "Restrição ELB deve estar ativa em t=%d" % t

        i_t = max(i_elb, i_irrestrita)
        r_t = i_t - pi_e
        x_t = -sigma * (r_t - r_star) + eps_d
        pi_t = pi_e + kappa * x_t

        # Prescrição direta da Regra de Taylor avaliada no equilíbrio restrito (x_t, pi_t)
        i_taylor_eval = r_star + pi_star + phi_pi * (pi_t - pi_star) + phi_x * x_t
        assert i_taylor_eval < i_elb, "Taylor avaliada deve ser negativa em t=%d" % t

        trajetoria.append((t, pi_e, i_irrestrita, i_taylor_eval, i_t, r_t, x_t, pi_t))
        pi_e = pi_t

    # Verificações numéricas exatas para t = 1..4
    # t = 1: pi_e = 2.0, i = 0.0, r = -2.0, x = -4.0, pi = 1.0, i_taylor_eval = -2.5
    assert np.isclose(trajetoria[0][3], -2.5, atol=1e-12)
    assert np.isclose(trajetoria[0][4], 0.0, atol=1e-12)
    assert np.isclose(trajetoria[0][5], -2.0, atol=1e-12)
    assert np.isclose(trajetoria[0][6], -4.0, atol=1e-12)
    assert np.isclose(trajetoria[0][7], 1.0, atol=1e-12)

    # t = 2: pi_e = 1.0, i = 0.0, r = -1.0, x = -5.0, pi = -0.25
    assert np.isclose(trajetoria[1][5], -1.0, atol=1e-12)
    assert np.isclose(trajetoria[1][6], -5.0, atol=1e-12)
    assert np.isclose(trajetoria[1][7], -0.25, atol=1e-12)

    # t = 3: pi_e = -0.25, i = 0.0, r = +0.25, x = -6.25, pi = -1.8125
    assert np.isclose(trajetoria[2][5], 0.25, atol=1e-12)
    assert np.isclose(trajetoria[2][6], -6.25, atol=1e-12)
    assert np.isclose(trajetoria[2][7], -1.8125, atol=1e-12)

    # t = 4: pi_e = -1.8125, i = 0.0, r = +1.8125, x = -7.8125, pi = -3.765625
    assert np.isclose(trajetoria[3][5], 1.8125, atol=1e-12)
    assert np.isclose(trajetoria[3][6], -7.8125, atol=1e-12)
    assert np.isclose(trajetoria[3][7], -3.765625, atol=1e-12)

    return trajetoria


def ex_22_2():
    """Exemplo 22.2: Diagnóstico de capital CET1, output floor, alavancagem e LCR sob Basileia III."""
    hqla = 40.0
    corp = 100.0
    mortgages = 60.0
    total_exposure = hqla + corp + mortgages
    assert np.isclose(total_exposure, 200.0)

    rwa_std = 0.0 * hqla + 1.0 * corp + 0.5 * mortgages
    assert np.isclose(rwa_std, 130.0)

    output_floor = 0.725 * rwa_std
    assert np.isclose(output_floor, 94.25)

    rwa_irb = 84.0
    rwa_eff = max(rwa_irb, output_floor)
    assert np.isclose(rwa_eff, 94.25)

    cet1 = 9.5
    cet1_ratio_irb = cet1 / rwa_irb
    cet1_ratio_eff = cet1 / rwa_eff
    leverage_ratio = cet1 / total_exposure

    assert np.isclose(cet1_ratio_irb, 9.5 / 84.0)
    assert np.isclose(cet1_ratio_eff, 9.5 / 94.25)
    assert np.isclose(leverage_ratio, 0.0475)

    min_cet1_req = 0.045 + 0.025 + 0.010  # 8.0%
    assert cet1_ratio_eff >= min_cet1_req
    assert leverage_ratio >= 0.03

    # LCR cenário base
    gross_outflows = 52.0
    inflows = 16.0
    capped_inflows = min(inflows, 0.75 * gross_outflows)
    assert np.isclose(capped_inflows, 16.0)
    net_outflows = gross_outflows - capped_inflows
    assert np.isclose(net_outflows, 36.0)
    lcr_base = hqla / net_outflows
    assert np.isclose(lcr_base, 40.0 / 36.0)
    assert lcr_base >= 1.0

    # Passo faded: retirada adicional de R$ 6,0 bi em captação de atacado
    net_outflows_stress = net_outflows + 6.0
    assert np.isclose(net_outflows_stress, 42.0)
    lcr_stress = hqla / net_outflows_stress
    assert np.isclose(lcr_stress, 40.0 / 42.0)
    assert lcr_stress < 1.0


def ex_22_ex1():
    """Exercício 22.1: Taxa real ex ante no ELB (aproximação linear vs. Fisher exata)."""
    i_elb = -0.005
    pi_e_0 = 0.020
    pi_e_1 = -0.005

    r_lin_0 = i_elb - pi_e_0
    r_lin_1 = i_elb - pi_e_1
    r_exact_0 = (1.0 + i_elb) / (1.0 + pi_e_0) - 1.0
    r_exact_1 = (1.0 + i_elb) / (1.0 + pi_e_1) - 1.0

    assert np.isclose(r_lin_0, -0.025)
    assert np.isclose(r_lin_1, 0.0)
    assert np.isclose(r_exact_0, 0.995 / 1.020 - 1.0)
    assert np.isclose(r_exact_1, 0.0)
    assert r_lin_1 > r_lin_0


def ex_22_ex2():
    """Exercício 22.2: Resultado contábil do banco central na transição QE -> QT."""
    assets_long = 4000.0
    coupon_long = 0.022
    reserves = 3200.0
    currency = 800.0
    assert np.isclose(reserves + currency, assets_long)

    rev = assets_long * coupon_long
    assert np.isclose(rev, 88.0)

    profit_a = rev - reserves * 0.0025
    assert np.isclose(profit_a, 80.0)

    profit_b = rev - reserves * 0.050
    assert np.isclose(profit_b, -72.0)

    i_be = rev / reserves
    assert np.isclose(i_be, 0.0275)


def ex_22_ex3():
    """Exercício 22.3: Basileia III sob choque de crédito e estresse de liquidez."""
    total_exp = 150.0
    rwa_std = 110.0
    rwa_irb = 75.0
    cet1 = 6.8
    hqla = 28.0
    outflows = 34.0
    inflows = 8.0

    floor = 0.725 * rwa_std
    assert np.isclose(floor, 79.75)
    rwa_eff = max(rwa_irb, floor)
    assert np.isclose(rwa_eff, 79.75)

    cet1_ratio_irb = cet1 / rwa_irb
    cet1_ratio_eff = cet1 / rwa_eff
    lev_ratio = cet1 / total_exp
    net_out = outflows - min(inflows, 0.75 * outflows)
    assert np.isclose(net_out, 26.0)
    lcr = hqla / net_out

    assert cet1_ratio_irb > 0.09
    assert cet1_ratio_eff < 0.09
    assert np.isclose(cet1_ratio_irb, 6.8 / 75.0)
    assert np.isclose(cet1_ratio_eff, 6.8 / 79.75)
    assert np.isclose(lev_ratio, 6.8 / 150.0)
    assert lev_ratio >= 0.03
    assert np.isclose(lcr, 28.0 / 26.0)
    assert lcr >= 1.0

    # (b) Aporte mínimo para atingir CET1 efetivo = 9.0%
    cet1_req = 0.09 * rwa_eff
    assert np.isclose(cet1_req, 7.1775)
    aporte = cet1_req - cet1
    assert np.isclose(aporte, 0.3775)

    # (c) Estresse: saídas brutas = 38 bi -> net_out = 30 bi -> LCR = 28/30 = 93.33%
    net_out_stress = 38.0 - 8.0
    lcr_stress = hqla / net_out_stress
    hqla_needed = net_out_stress - hqla
    assert np.isclose(lcr_stress, 28.0 / 30.0)
    assert np.isclose(hqla_needed, 2.0)


def ex_22_ex5():
    """Exercício 22.5 (Interleaved): Estrutura a termo, forward guidance e QE no ELB."""
    path_0 = np.array([0.0, 0.5, 1.5, 2.5, 3.0])
    tp_0 = 0.80
    i5_0 = float(np.mean(path_0) + tp_0)
    assert np.isclose(np.mean(path_0), 1.50)
    assert np.isclose(i5_0, 2.30)

    path_1 = np.array([0.0, 0.0, 0.5, 1.5, 2.0])
    tp_1 = 0.30
    i5_1 = float(np.mean(path_1) + tp_1)
    assert np.isclose(np.mean(path_1), 0.80)
    assert np.isclose(i5_1, 1.10)

    delta_total = i5_1 - i5_0
    delta_fg = float(np.mean(path_1) - np.mean(path_0))
    delta_qe = tp_1 - tp_0

    assert np.isclose(delta_total, -1.20)
    assert np.isclose(delta_fg, -0.70)
    assert np.isclose(delta_qe, -0.50)
    assert np.isclose(delta_fg + delta_qe, delta_total)

    p_0 = 100.0 / ((1.0 + i5_0 / 100.0) ** 5)
    p_1 = 100.0 / ((1.0 + i5_1 / 100.0) ** 5)
    pct_gain = (p_1 / p_0 - 1.0) * 100.0
    assert np.isclose(p_0, 89.2528, atol=1e-3)
    assert np.isclose(p_1, 94.6769, atol=1e-3)
    assert np.isclose(pct_gain, 6.0773, atol=1e-3)


if __name__ == "__main__":
    ex_22_1()
    ex_22_2()
    ex_22_ex1()
    ex_22_ex2()
    ex_22_ex3()
    ex_22_ex5()
    print("OK: todas as verificações do Capítulo 22 passaram com sucesso.")
