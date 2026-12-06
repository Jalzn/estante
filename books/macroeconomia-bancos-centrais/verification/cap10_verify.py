"""Verificação computacional dos exemplos, proposições e exercícios do Capítulo 10.

Cobre os cinco canais de transmissão monetária (acelerador financeiro e q de Tobin),
a decomposição estrutural da taxa real neutra r* (estilo Holston-Laubach-Williams),
a proposição de viés de inflação por erro de medição de r* na Regra de Taylor e os
cinco exercícios graduados.
"""

import math


def exact_fisher_real(i_nom, pi_exp):
    """Calcula taxa real exata pela equação de Fisher (taxas em fração decimal)."""
    return (1.0 + i_nom) / (1.0 + pi_exp) - 1.0


def financial_accelerator_firm(cf, r_base, risk_prem_equity, repl_cost, debt, eta):
    """Calcula valor de mercado V, q de Tobin, patrimônio líquido NW, prêmio Omega e custo total."""
    v_mkt = cf / (r_base + risk_prem_equity)
    q_tobin = v_mkt / repl_cost
    nw = v_mkt - debt
    leverage_ratio = max(0.0, 1.0 - nw / v_mkt)
    omega = eta * leverage_ratio
    r_borrow = r_base + omega
    return {
        "V": v_mkt,
        "q": q_tobin,
        "NW": nw,
        "leverage": leverage_ratio,
        "omega": omega,
        "r_borrow": r_borrow,
    }


def taylor_r_star_error_long_run(pi_star, phi_pi, delta_r):
    """Retorna pi_LP - pi* = -delta_r / (phi_pi - 1) quando r_hat* = r* + delta_r."""
    dev = -delta_r / (phi_pi - 1.0)
    return pi_star + dev, dev


def ex_10_1():
    """Exemplo 10.1: Aperto de +100 pb sobre q de Tobin, patrimônio líquido e acelerador financeiro."""
    # Firma ilustrativa: CF perpétuo = 12 mi, prêmio de risco acionário = 4%,
    # custo de reposição K = 150 mi, dívida fixa D = 90 mi, sensibilidade eta = 0.05 (5% p.p. máx).
    # Inicial: r0 = 4% -> taxa de desconto = 8% -> V0 = 12/0.08 = 150 mi, q0 = 1.00, NW0 = 60 mi
    # Alavancagem D/V = 90/150 = 0.60 -> Omega0 = 0.05 * 0.60 = 3.00% -> r_borrow0 = 7.00%
    f0 = financial_accelerator_firm(12.0, 0.04, 0.04, 150.0, 90.0, 0.05)
    assert math.isclose(f0["V"], 150.0, rel_tol=1e-12)
    assert math.isclose(f0["q"], 1.0, rel_tol=1e-12)
    assert math.isclose(f0["NW"], 60.0, rel_tol=1e-12)
    assert math.isclose(f0["omega"], 0.03, rel_tol=1e-12)
    assert math.isclose(f0["r_borrow"], 0.07, rel_tol=1e-12)

    # Após aperto monetário de +100 pb: r1 = 5% -> taxa de desconto = 9%
    # V1 = 12/0.09 = 133.3333 mi, q1 = 0.8889, NW1 = 43.3333 mi (-27.78%)
    # Alavancagem D/V1 = 90 / (400/3) = 0.675 -> Omega1 = 0.05 * 0.675 = 3.375%
    # r_borrow1 = 5% + 3.375% = 8.375% -> alta total = +137.5 pb (+37.5 pb de amplificação!)
    f1 = financial_accelerator_firm(12.0, 0.05, 0.04, 150.0, 90.0, 0.05)
    assert math.isclose(f1["V"], 400.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(f1["q"], 8.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(f1["NW"], 130.0 / 3.0, rel_tol=1e-12)
    assert math.isclose((f1["NW"] - f0["NW"]) / f0["NW"], -5.0 / 18.0, rel_tol=1e-12)
    assert math.isclose(f1["leverage"], 0.675, rel_tol=1e-12)
    assert math.isclose(f1["omega"], 0.03375, rel_tol=1e-12)
    assert math.isclose(f1["r_borrow"], 0.08375, rel_tol=1e-12)
    assert math.isclose((f1["r_borrow"] - f0["r_borrow"]) * 10000.0, 137.5, rel_tol=1e-12)


def ex_10_2():
    """Exemplo 10.2 (fading): Erro de medição de r* na Regra de Taylor."""
    # pi* = 3.0%, r*_true = 2.0%, r*_hat = 3.5% (delta_r = +1.5 p.p.), phi_pi = 1.5, sigma_IS = 0.8
    pi_star = 3.0
    r_true = 2.0
    r_hat = 3.5
    delta_r = r_hat - r_true  # +1.5 p.p.
    phi_pi = 1.5
    sigma_is = 0.8

    # No impacto (quando pi = 3.0%, x = 0): i = r_hat + pi = 6.5%, r = 3.5%, r - r_true = +1.5 p.p.
    i_impact = r_hat + pi_star
    r_impact = i_impact - pi_star
    x_impact = -sigma_is * (r_impact - r_true)
    assert math.isclose(i_impact, 6.5, rel_tol=1e-12)
    assert math.isclose(x_impact, -1.2, rel_tol=1e-12)

    # No equilíbrio estacionário de longo prazo (x = 0, r = r_true = 2.0%):
    # i = r_hat + pi + phi_pi*(pi - pi*) e r = i - pi = r_true
    # => r_hat + phi_pi*(pi - pi*) = r_true => (phi_pi - 1)? CUIDADO!
    # VERIFICAÇÃO ALGÉBRICA RIGOROSA:
    # A Regra de Taylor canônica é:
    #   i = r_hat + pi* + phi_pi * (pi - pi*) + phi_x * x
    # Então o juro real r = i - pi é:
    #   r = r_hat + (phi_pi - 1) * (pi - pi*) + phi_x * x
    # No equilíbrio de longo prazo (x = 0, r = r_true):
    #   r_true = r_hat + (phi_pi - 1) * (pi - pi*)
    #   => pi - pi* = -(r_hat - r_true) / (phi_pi - 1) = -delta_r / (phi_pi - 1) !
    pi_lp_15, dev_15 = taylor_r_star_error_long_run(pi_star, 1.5, delta_r)
    assert math.isclose(dev_15, -3.0, rel_tol=1e-12)
    assert math.isclose(pi_lp_15, 0.0, abs_tol=1e-12)
    # Conferir consistência na Regra de Taylor com pi = 0.0%, x = 0:
    i_lp_15 = r_hat + pi_star + 1.5 * (pi_lp_15 - pi_star)
    r_lp_15 = i_lp_15 - pi_lp_15
    assert math.isclose(i_lp_15, 2.0, rel_tol=1e-12)
    assert math.isclose(r_lp_15, r_true, rel_tol=1e-12)

    # Passo faded: elevar phi_pi de 1.5 para 2.5
    pi_lp_25, dev_25 = taylor_r_star_error_long_run(pi_star, 2.5, delta_r)
    assert math.isclose(dev_25, -1.0, rel_tol=1e-12)
    assert math.isclose(pi_lp_25, 2.0, rel_tol=1e-12)
    i_lp_25 = r_hat + pi_star + 2.5 * (pi_lp_25 - pi_star)
    assert math.isclose(i_lp_25 - pi_lp_25, r_true, rel_tol=1e-12)


def ex_10_3_exercises():
    """Valida todos os 5 exercícios do Capítulo 10."""
    # Exercício 1 (warmup): postura monetária (Fisher linear vs exato) com r* = 4.5%
    # Cenário A: i = 10.5%, pi^e = 4.0% -> linear r = 6.5%, exato r = 6.25% -> contracionista
    # Cenário B: i = 8.5%, pi^e = 4.0% -> linear r = 4.5%, exato r = 4.3269% -> quase neutro / leve estímulo
    # Cenário C: i = 7.0%, pi^e = 5.0% -> linear r = 2.0%, exato r = 1.9048% -> expansionista
    r_a_ex = exact_fisher_real(0.105, 0.04) * 100.0
    r_b_ex = exact_fisher_real(0.085, 0.04) * 100.0
    r_c_ex = exact_fisher_real(0.070, 0.05) * 100.0
    assert math.isclose(r_a_ex, 6.25, rel_tol=1e-12)
    assert math.isclose(r_b_ex, (1.085 / 1.04 - 1.0) * 100.0, rel_tol=1e-12)  # 4.326923%
    assert math.isclose(r_c_ex, (1.070 / 1.05 - 1.0) * 100.0, rel_tol=1e-12)  # 1.904762%

    # Exercício 2 (fading): corte de -150 pb (r0 = 6% -> r1 = 4.5%)
    # Firma: CF = 15 mi, prêmio risco = 4%, K = 150 mi, D = 105 mi, eta = 0.06
    # r0 = 6%: desconto = 10%, V0 = 150 mi, q0 = 1.0, NW0 = 45 mi, lev = 0.70, Omega0 = 4.20%, r_b0 = 10.20%
    # r1 = 4.5%: desconto = 8.5%, V1 = 15/0.085 = 176.4706 mi, q1 = 1.1765, NW1 = 71.4706 mi
    # lev1 = 105 / (15/0.085) = 0.595 -> Omega1 = 0.06 * 0.595 = 3.57% -> r_b1 = 8.07%
    # Queda total do custo de empréstimo: 8.07% - 10.20% = -2.13 p.p. (-213 pb, amplificação de 63 pb!)
    e2_0 = financial_accelerator_firm(15.0, 0.06, 0.04, 150.0, 105.0, 0.06)
    e2_1 = financial_accelerator_firm(15.0, 0.045, 0.04, 150.0, 105.0, 0.06)
    assert math.isclose(e2_0["V"], 150.0, rel_tol=1e-12)
    assert math.isclose(e2_0["omega"], 0.042, rel_tol=1e-12)
    assert math.isclose(e2_0["r_borrow"], 0.102, rel_tol=1e-12)
    assert math.isclose(e2_1["V"], 15.0 / 0.085, rel_tol=1e-12)
    assert math.isclose(e2_1["q"], 1.0 / 0.85, rel_tol=1e-12)
    assert math.isclose(e2_1["NW"], 15.0 / 0.085 - 105.0, rel_tol=1e-12)
    assert math.isclose(e2_1["leverage"], 0.595, rel_tol=1e-12)
    assert math.isclose(e2_1["omega"], 0.0357, rel_tol=1e-12)
    assert math.isclose(e2_1["r_borrow"], 0.0807, rel_tol=1e-12)
    assert math.isclose((e2_1["r_borrow"] - e2_0["r_borrow"]) * 10000.0, -213.0, rel_tol=1e-12)

    # Exercício 3 (application): HLW r* = c*g + z, com c = 1.0, g0 = 2.5%, z0 = 0.5% -> r0* = 3.0%
    # Desaceleração estrutural da PTF/demografia: g1 = 1.7% (-0.8 p.p.), queda adicional de z em -0.4 p.p. (z1 = 0.1%)
    # Novo r1* = 1.8%. Com meta pi* = 3.0%, juro nominal neutro cai de 6.0% para 4.8% (linear).
    r0_star = 1.0 * 2.5 + 0.5
    r1_star = 1.0 * 1.7 + 0.1
    assert math.isclose(r0_star, 3.0, rel_tol=1e-12)
    assert math.isclose(r1_star, 1.8, rel_tol=1e-12)
    assert math.isclose(r0_star + 3.0, 6.0, rel_tol=1e-12)
    assert math.isclose(r1_star + 3.0, 4.8, rel_tol=1e-12)

    # Exercício 4 (diagnosis): BC mantém r = 4.0% crendo em r_hat* = 3.0%, mas hiato é x = +0.6%
    # com curva IS x = -0.6 * (r - r*_true) -> r - r*_true = -0.6 / 0.6 = -1.0 p.p. -> r*_true = 5.0%!
    # Logo delta_r = 3.0 - 5.0 = -2.0 p.p. (BC subestimou r* em 2.0 p.p.!).
    # Sob phi_pi = 1.5, pi* = 3.0%, viés de longo prazo = -(-2.0)/(1.5 - 1) = +4.0 p.p. -> pi_LP = 7.0%!
    r_true_4 = 4.0 - (-0.6 / 0.6)
    delta_r_4 = 3.0 - r_true_4
    pi_lp_4, dev_4 = taylor_r_star_error_long_run(3.0, 1.5, delta_r_4)
    assert math.isclose(r_true_4, 5.0, rel_tol=1e-12)
    assert math.isclose(delta_r_4, -2.0, rel_tol=1e-12)
    assert math.isclose(dev_4, 4.0, rel_tol=1e-12)
    assert math.isclose(pi_lp_4, 7.0, rel_tol=1e-12)

    # Exercício 5 (interleaved cap02/cap08/cap10):
    # Curva IS com canal de crédito: x = -sigma*(r + Omega - r_bar), onde r_bar = r*_0 + Omega_0
    # Se choque bancário eleva prêmio de financiamento externo em Delta_Omega = +1.8 p.p.
    # (e com peso de transmissão beta_c = 0.75 sobre a demanda agregada: x = -sigma*(r - r*_0 + beta_c * Delta_Omega)):
    # Para manter x = 0, o juro real de equilíbrio cai de r*_0 = 3.0% para r*_ef = 3.0 - 0.75*1.8 = 1.65%.
    # Com pi^e = pi* = 3.0%, o BC precisa cortar i de 6.0% para 4.65% (-135 pb).
    # Se o BC NÃO cortar (mantiver r = 3.0%) com sigma = 0.8, o hiato cai para x = -0.8 * 1.35 = -1.08%.
    delta_omega = 1.8
    beta_c = 0.75
    r_star_0 = 3.0
    r_star_ef = r_star_0 - beta_c * delta_omega
    i_cut = r_star_ef + 3.0
    x_no_cut = -0.8 * (beta_c * delta_omega)
    assert math.isclose(r_star_ef, 1.65, rel_tol=1e-12)
    assert math.isclose(i_cut, 4.65, rel_tol=1e-12)
    assert math.isclose(x_no_cut, -1.08, rel_tol=1e-12)


if __name__ == "__main__":
    ex_10_1()
    ex_10_2()
    ex_10_3_exercises()
    print("cap10_verify.py: todos os testes passaram com sucesso!")
