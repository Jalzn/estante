"""Verificação computacional do Capítulo 16:
Balanço de pagamentos, taxa de câmbio real, PPC e Paridade Descoberta de Juros (UIP).

Compatível com Python 3.9.6+ e NumPy 2.0.2+.
"""

import math
import numpy as np


def ex_16_1_cambio_real():
    """Worked Example 16.1: Câmbio nominal, câmbio real e competitividade."""
    e0 = 5.00
    P0 = 100.0
    P0_star = 100.0
    eps0 = e0 * P0_star / P0
    assert math.isclose(eps0, 5.00, rel_tol=1e-12)

    pi = 0.08
    pi_star = 0.02
    e1 = 5.20
    P1 = P0 * (1.0 + pi)
    P1_star = P0_star * (1.0 + pi_star)

    eps1 = e1 * P1_star / P1
    pct_e = (e1 - e0) / e0
    pct_eps_exact = (eps1 - eps0) / eps0
    pct_eps_approx = pct_e + pi_star - pi
    pct_eps_log = math.log(eps1 / eps0)

    assert math.isclose(pct_e, 0.04, rel_tol=1e-12)
    assert math.isclose(eps1, 4.911111111111111, rel_tol=1e-10)
    assert math.isclose(pct_eps_exact, -0.01777777777777778, rel_tol=1e-10)
    assert math.isclose(pct_eps_approx, -0.02, rel_tol=1e-12)
    assert math.isclose(pct_eps_log, -0.017937700686667432, rel_tol=1e-10)
    return {
        "eps0": eps0,
        "eps1": eps1,
        "pct_eps_exact": pct_eps_exact,
        "pct_eps_approx": pct_eps_approx,
    }


def chk_16_1_cambio_fixo_inflacao():
    """Checkpoint 16.1: Inflação doméstica de 12%, externa de 2%, câmbio nominal fixo."""
    pi = 0.12
    pi_star = 0.02
    eps_ratio = (1.0 + pi_star) / (1.0 + pi)
    pct_exact = eps_ratio - 1.0
    pct_approx = 0.0 + pi_star - pi
    assert math.isclose(pct_exact, -0.0892857142857143, rel_tol=1e-10)
    assert math.isclose(pct_approx, -0.10, rel_tol=1e-12)
    return pct_exact, pct_approx


def pitfall_16_cotacao_assimetria():
    """Pitfall 16: Assimetria percentual entre cotação direta e indireta."""
    e0, e1 = 5.00, 5.50
    E0, E1 = 1.0 / e0, 1.0 / e1
    pct_direta = (e1 - e0) / e0
    pct_indireta = (E1 - E0) / E0
    assert math.isclose(pct_direta, 0.10, rel_tol=1e-12)
    assert math.isclose(pct_indireta, -1.0 / 11.0, rel_tol=1e-12)
    assert math.isclose(pct_indireta, -0.09090909090909091, rel_tol=1e-10)
    return pct_direta, pct_indireta


def chart_16_uip_trajetoria():
    """Chart 16: Trajetória sintética de e_t sob aperto monetário temporário (UIP exata)."""
    e_bar = 5.00
    i_star_q = 0.01  # 1% ao trimestre (~4% a.a.)
    i_high_q = 0.02  # 2% ao trimestre (~8% a.a.) nos trimestres t = 1..4

    # t = 0 (pré-choque), 1..4 (aperto), 5..8 (retorno ao equilíbrio)
    e_shock = np.zeros(9)
    e_shock[0] = e_bar
    e_shock[5:] = e_bar
    for t in range(4, 0, -1):
        e_shock[t] = ((1.0 + i_star_q) / (1.0 + i_high_q)) * e_shock[t + 1]

    expected_rounded = [5.000, 4.807, 4.854, 4.902, 4.951, 5.000, 5.000, 5.000, 5.000]
    for val, exp in zip(e_shock, expected_rounded):
        assert math.isclose(round(float(val), 3), exp, abs_tol=1e-12)

    # Apreciação instantânea no impacto t=1
    impact_pct = (e_shock[1] - e_shock[0]) / e_shock[0]
    assert math.isclose(impact_pct, -0.038642745056650794, rel_tol=1e-10)

    # Depreciação esperada por trimestre entre t=1 e t=5 deve igualar (1.02/1.01 - 1)
    for t in range(1, 5):
        dep_q = (e_shock[t + 1] - e_shock[t]) / e_shock[t]
        assert math.isclose(dep_q, (1.0 + i_high_q) / (1.0 + i_star_q) - 1.0, rel_tol=1e-12)

    return e_shock


def ex_16_2_uip_carry():
    """Worked Example 16.2: CIP, UIP com prêmio de risco-país e resultado de carry trade."""
    e0 = 5.00
    i_dom = 0.11
    i_star = 0.05
    rho = 0.02

    # Passo 1: CIP exata
    f0 = e0 * (1.0 + i_dom) / (1.0 + i_star)
    assert math.isclose(f0, 5.285714285714286, rel_tol=1e-12)

    # Passo 2: UIP exata com prêmio de risco-país multiplicativo (1+i) = (1+i*)(1+rho)*(E[e1]/e0)
    E_e1_exact = e0 * (1.0 + i_dom) / ((1.0 + i_star) * (1.0 + rho))
    dep_exp_exact = (E_e1_exact - e0) / e0
    dep_exp_linear = i_dom - i_star - rho
    assert math.isclose(E_e1_exact, 5.182072829131653, rel_tol=1e-10)
    assert math.isclose(dep_exp_exact, 0.03641456582633059, rel_tol=1e-10)
    assert math.isclose(dep_exp_linear, 0.04, rel_tol=1e-12)

    # Passo 3 (faded): Carry trade de US$ 1.000.000 sem cobertura com e1 realizado = 5.05
    principal_usd = 1_000_000.0
    e1_real = 5.05
    brl_invested = principal_usd * e0
    brl_end = brl_invested * (1.0 + i_dom)
    usd_end = brl_end / e1_real
    usd_debt = principal_usd * (1.0 + i_star)
    profit_usd = usd_end - usd_debt
    usd_return = (usd_end / principal_usd) - 1.0
    excess_return = usd_return - i_star

    assert math.isclose(brl_end, 5_550_000.0, rel_tol=1e-12)
    assert math.isclose(usd_end, 1_099_009.900990099, rel_tol=1e-10)
    assert math.isclose(profit_usd, 49_009.90099009901, rel_tol=1e-10)
    assert math.isclose(usd_return, 0.099009900990099, rel_tol=1e-10)
    assert math.isclose(excess_return, 0.049009900990099004, rel_tol=1e-10)

    # Checkpoint 16.2: Câmbio de empate e choque adverso e1 = 5.80
    e1_breakeven = brl_end / usd_debt
    assert math.isclose(e1_breakeven, f0, rel_tol=1e-12)

    e1_crash = 5.80
    usd_end_crash = brl_end / e1_crash
    loss_crash = usd_end_crash - usd_debt
    ret_crash = (usd_end_crash / principal_usd) - 1.0
    assert math.isclose(usd_end_crash, 956_896.5517241379, rel_tol=1e-10)
    assert math.isclose(loss_crash, -93_103.44827586207, rel_tol=1e-10)
    assert math.isclose(ret_crash, -0.0431034482758621, rel_tol=1e-10)

    return {
        "f0": f0,
        "E_e1_exact": E_e1_exact,
        "profit_usd": profit_usd,
        "loss_crash": loss_crash,
    }


def ex_16_01_bp_contabilidade():
    """Exercício 16.1 (warmup): Contabilidade do Balanço de Pagamentos e S - I."""
    X = 320.0
    M = 355.0
    NFP = -25.0  # Renda primária líquida
    NUT = 10.0   # Transferências unilaterais correntes líquidas
    CA = (X - M) + NFP + NUT
    assert math.isclose(CA, -50.0, rel_tol=1e-12)

    # Fluxos financeiros (entradas líquidas): IED = +45, Portfólio = +20, Outros = -3
    CF = 45.0 + 20.0 - 3.0
    assert math.isclose(CF, 62.0, rel_tol=1e-12)

    # Identidade CA + CF - Delta_R = 0 => Delta_R = CA + CF
    delta_R = CA + CF
    assert math.isclose(delta_R, 12.0, rel_tol=1e-12)

    # Identidade S - I = CA: dado I = 410, qual é S?
    I = 410.0
    S = I + CA
    assert math.isclose(S, 360.0, rel_tol=1e-12)
    return CA, CF, delta_R, S


def ex_16_02_balassa_samuelson():
    """Exercício 16.2 (fading): Efeito Balassa-Samuelson com gamma = 0,50."""
    gamma = 0.50
    # Crescimento acumulado em 10 anos de produtividade:
    # Doméstico: A_T sobe 50% (1.50), A_N sobe 10% (1.10)
    # Exterior: A_T* sobe 20% (1.20), A_N* sobe 10% (1.10)
    g_AT = 1.50
    g_AN = 1.10
    g_AT_star = 1.20
    g_AN_star = 1.10

    # eps_1 / eps_0 = [(g_AT_star / g_AN_star) / (g_AT / g_AN)]^gamma
    ratio_eps = ((g_AT_star / g_AN_star) / (g_AT / g_AN)) ** gamma
    pct_eps = ratio_eps - 1.0
    # Nota: como g_AN == g_AN_star, simplifica para (1.20/1.50)^0.5 = (0.8)^0.5
    assert math.isclose(ratio_eps, math.sqrt(0.8), rel_tol=1e-12)
    assert math.isclose(pct_eps, -0.10557280900008414, rel_tol=1e-10)

    # Aproximação logarítmica: gamma * [ (ln 1.20 - ln 1.10) - (ln 1.50 - ln 1.10) ]
    log_approx = gamma * (math.log(1.20) - math.log(1.50))
    assert math.isclose(log_approx, -0.11157177565710485, rel_tol=1e-10)

    # Se câmbio nominal for mantido fixo e inflação externa for 20% acumulada (P1*/P0* = 1.20),
    # inflação doméstica acumulada implícita: P1/P0 = (P1*/P0*) / ratio_eps
    P_ratio_dom = 1.20 / ratio_eps
    pi_dom_cum = P_ratio_dom - 1.0
    assert math.isclose(pi_dom_cum, 0.3416407864998738, rel_tol=1e-10)
    return ratio_eps, pct_eps, pi_dom_cum


def ex_16_03_choque_risco_pais():
    """Exercício 16.3 (application): Solução para frente da UIP sob choque de risco-país."""
    # Horizonte H = 3 anos, e_bar = 5.00 em t = 4, i = i* = 4% a.a.,
    # choque de risco-país rho = +3% a.a. em t=1,2,3 (retornando a 0 em t>=4).
    e_bar = 5.00
    rho_vals = [0.03, 0.03, 0.03]  # t = 1, 2, 3

    # Log-linear: ln(e1) = ln(e_bar) + sum(rho_k) pois i - i* = 0
    ln_e1_lin = math.log(e_bar) + sum(rho_vals)
    e1_lin = math.exp(ln_e1_lin)

    # Exata: (1+i) = (1+i*)(1+rho)*(e_{t+1}/e_t) => e_t = (1+rho)*e_{t+1} quando i = i*
    e_exact = [0.0] * 5
    e_exact[4] = e_bar
    for t in range(3, 0, -1):
        e_exact[t] = (1.0 + rho_vals[t - 1]) * e_exact[t + 1]

    assert math.isclose(e_exact[3], 5.15, rel_tol=1e-12)
    assert math.isclose(e_exact[2], 5.3045, rel_tol=1e-12)
    assert math.isclose(e_exact[1], 5.463635, rel_tol=1e-12)
    assert math.isclose(e1_lin, 5.470871418526052, rel_tol=1e-10)

    # Quanto o BC precisaria elevar i acima de i* (=4%) nos 3 anos para impedir
    # qualquer depreciação (manter e1 = 5.00)?
    # Exata: 1 + i = (1 + i*)(1 + rho) = 1.04 * 1.03 = 1.0712 => i = 7.12% (+3.12 p.p.)
    i_req_exact = (1.04) * (1.03) - 1.0
    assert math.isclose(i_req_exact, 0.0712, rel_tol=1e-12)
    return e_exact, e1_lin, i_req_exact


def ex_16_04_proof_uip_loglinear():
    """Exercício 16.4 (proof): Verificação numérica do erro de 2.ª ordem e Jensen na UIP."""
    i_dom = 0.10
    i_star = 0.04
    rho = 0.02
    e0 = 5.00

    # Caso determinístico: e1 / e0 = (1+i)/((1+i*)(1+rho))
    ratio_exact = (1.0 + i_dom) / ((1.0 + i_star) * (1.0 + rho))
    dep_exact = ratio_exact - 1.0
    dep_log = math.log(ratio_exact)
    dep_lin = i_dom - i_star - rho
    assert math.isclose(dep_exact, 0.03695324283559575, rel_tol=1e-10)
    assert math.isclose(dep_log, 0.03628683935486394, rel_tol=1e-10)
    assert math.isclose(dep_lin, 0.04, rel_tol=1e-12)

    # Desigualdade de Jensen: e1 assume 4.50 ou 5.50 com prob 0.5 cada
    e_low, e_high = 4.50, 5.50
    E_e = 0.5 * e_low + 0.5 * e_high
    ln_E_e = math.log(E_e)
    E_ln_e = 0.5 * math.log(e_low) + 0.5 * math.log(e_high)
    jensen_gap = ln_E_e - E_ln_e
    assert jensen_gap > 0.0
    assert math.isclose(jensen_gap, 0.005025167926750718, rel_tol=1e-10)
    return dep_exact, dep_lin, jensen_gap


def ex_16_05_interleaved_uip_real():
    """Exercício 16.5 (interleaved cap01+cap10+cap16): UIP real e conta corrente."""
    # Dados: r* = 2% a.a., rho = 1% a.a., inflação esperada pi^e = 5%, pi^{*e} = 2%.
    # BC eleva taxa nominal i de 8% para 10% (com pi^e ancorada em 5%).
    pi_e = 0.05
    pi_star_e = 0.02
    i_star = 0.0404  # (1+0.02)*(1+0.02)-1 = 4.04% para r* exato = 2%
    r_star_exact = (1.0 + i_star) / (1.0 + pi_star_e) - 1.0
    assert math.isclose(r_star_exact, 0.02, rel_tol=1e-12)

    rho = 0.01
    # Situação inicial: i0 = 8.15% (~ 3% real + 5% inflação); vamos usar números limpos na aproximação e exatos!
    # Seja i_0 = 8%, pi^e = 5% => r0_approx = 3%, r0_exact = 1.08/1.05 - 1 = 2.857%
    # Melhor: usar aproximação de Fisher canônica + verificação exata:
    # Vamos usar i* = 4%, pi*^e = 2% => r* = 2% (aprox), rho = 1%, pi^e = 5%.
    # Equilíbrio inicial com câmbio real estacionário (E[hat_eps]=0): r0 = r* + rho = 3%, logo i0 = 8%.
    # Aperto monetário: BC sobe i para 10% por 1 ano (espera-se retorno ao equilíbrio eps_bar = 1.00 em t=2).
    # Logo r1 = 5% (aprox). Diferencial real: r1 - r* - rho = 5% - 2% - 1% = +2%.
    # Pela UIP real aproximada: E[hat_eps_2] = r1 - r* - rho = +2% => eps1 cai ~2% (de 1.00 para 0.9804 exato na log, ou 0.980 na linear).
    r0_lin = 0.08 - 0.05
    r1_lin = 0.10 - 0.05
    r_star_lin = 0.04 - 0.02
    diff_real = r1_lin - r_star_lin - rho
    assert math.isclose(r0_lin, 0.03, rel_tol=1e-12)
    assert math.isclose(r1_lin, 0.05, rel_tol=1e-12)
    assert math.isclose(diff_real, 0.02, rel_tol=1e-12)

    # Versão exata: (1+r1) = (1+r*)(1+rho)*(E[eps2]/eps1)
    r1_ex = 1.10 / 1.05 - 1.0
    r_star_ex = 1.04 / 1.02 - 1.0
    eps_bar = 1.00
    eps1_ex = eps_bar * (1.0 + r_star_ex) * (1.0 + rho) / (1.0 + r1_ex)
    eps1_log = eps_bar * math.exp(-diff_real)
    assert math.isclose(r1_ex, 0.04761904761904767, rel_tol=1e-10)
    assert math.isclose(r_star_ex, 0.019607843137254832, rel_tol=1e-10)
    assert math.isclose(eps1_ex, 0.982994652406417, rel_tol=1e-10)
    assert math.isclose(eps1_log, 0.9801986733067553, rel_tol=1e-10)
    return diff_real, eps1_log, eps1_ex


if __name__ == "__main__":
    r1 = ex_16_1_cambio_real()
    r_chk1 = chk_16_1_cambio_fixo_inflacao()
    r_pit = pitfall_16_cotacao_assimetria()
    r_chart = chart_16_uip_trajetoria()
    r2 = ex_16_2_uip_carry()
    e1 = ex_16_01_bp_contabilidade()
    e2 = ex_16_02_balassa_samuelson()
    e3 = ex_16_03_choque_risco_pais()
    e4 = ex_16_04_proof_uip_loglinear()
    e5 = ex_16_05_interleaved_uip_real()
    print("cap16_verify.py: todos os asserts passaram com sucesso.")
    print("  Chart e_t:", [round(float(x), 3) for x in r_chart])
    print("  Ex 16.1 eps1:", round(r1["eps1"], 4), "var exata:", round(r1["pct_eps_exact"] * 100, 2), "%")
    print("  Ex 16.2 f0:", round(r2["f0"], 4), "E[e1]:", round(r2["E_e1_exact"], 4), "Lucro USD:", round(r2["profit_usd"], 2))
