"""Verificacao computacional do Apendice B: Formulario de equacoes estruturais,
identidades e condicoes de estabilidade.

Compativel com Python 3.9.6 e NumPy 2.0.2 (sem sintaxe X | Y e sem pytest).
"""

import math
import numpy as np


def verificar_contas_nacionais_e_precos():
    """Verifica identidades do PIB, poupanca-investimento, deflator, IPC e Fisher."""
    # Economia sintetica de referencia (valores em bilhoes de R$)
    c_val, i_val, g_val, x_val, m_val, t_val = 620.0, 180.0, 200.0, 150.0, 150.0, 190.0
    nx_val = x_val - m_val
    pib = c_val + i_val + g_val + nx_val
    assert math.isclose(pib, 1000.0, rel_tol=1e-12)

    s_priv = pib - t_val - c_val
    s_pub = t_val - g_val
    assert math.isclose(s_priv + s_pub, i_val + nx_val, rel_tol=1e-12)

    # Indices de precos (cesta de 2 bens: ano base 0 e ano corrente 1)
    p0 = np.array([10.0, 20.0])
    q0 = np.array([50.0, 25.0])
    p1 = np.array([11.0, 21.0])
    q1 = np.array([55.0, 24.0])

    pib_nom_1 = float(np.dot(p1, q1))
    pib_real_1 = float(np.dot(p0, q1))
    deflator_1 = pib_nom_1 / pib_real_1  # 1109 / 1030 = 1.076699...
    ipc_1 = float(np.dot(p1, q0)) / float(np.dot(p0, q0))  # 1075 / 1000 = 1.075
    assert math.isclose(pib_nom_1, 1109.0, rel_tol=1e-12)
    assert math.isclose(pib_real_1, 1030.0, rel_tol=1e-12)
    assert math.isclose(deflator_1, 1109.0 / 1030.0, rel_tol=1e-12)
    assert math.isclose(ipc_1, 1.075, rel_tol=1e-12)

    # Equacao de Fisher exata vs aproximada
    i_nom = 0.105
    pi_e = 0.045
    r_exato = (1.0 + i_nom) / (1.0 + pi_e) - 1.0
    r_aprox = i_nom - pi_e
    assert math.isclose(r_exato, 0.05741626794258374, rel_tol=1e-12)
    assert math.isclose(r_aprox, 0.06, rel_tol=1e-12)
    return {
        "deflator": deflator_1,
        "ipc": ipc_1,
        "r_exato": r_exato,
    }


def verificar_solow_swan():
    """Verifica k*, y*, k_ouro, c_ouro, taxa de convergencia e meia-vida."""
    s_poup = 0.24
    alpha = 1.0 / 3.0
    delta = 0.05
    n = 0.01
    g_a = 0.02
    diluicao = delta + n + g_a  # 0.08

    k_star = (s_poup / diluicao) ** (1.0 / (1.0 - alpha))  # 3.0 ** 1.5 = 5.1961524227...
    y_star = k_star ** alpha  # 3.0 ** 0.5 = 1.7320508075...
    c_star = (1.0 - s_poup) * y_star

    k_ouro = (alpha / diluicao) ** (1.0 / (1.0 - alpha))
    y_ouro = k_ouro ** alpha
    c_ouro = (1.0 - alpha) * y_ouro

    lam = (1.0 - alpha) * diluicao
    meia_vida = math.log(2.0) / lam

    assert math.isclose(k_star, 3.0 ** 1.5, rel_tol=1e-12)
    assert math.isclose(y_star, math.sqrt(3.0), rel_tol=1e-12)
    assert c_ouro > c_star  # pois s_poup = 0.24 < alpha = 0.333...
    assert math.isclose(lam, (2.0 / 3.0) * 0.08, rel_tol=1e-12)
    assert math.isclose(meia_vida, math.log(2.0) / ((2.0 / 3.0) * 0.08), rel_tol=1e-12)
    return {
        "k_star": k_star,
        "y_star": y_star,
        "c_star": c_star,
        "k_ouro": k_ouro,
        "c_ouro": c_ouro,
        "lambda": lam,
        "meia_vida": meia_vida,
    }


def verificar_multiplicador_e_euler():
    """Verifica multiplicadores fiscais e equacao de Euler CRRA."""
    c1 = 0.75
    t_aliq = 0.20
    m_imp = 0.15

    k_g_fechada_ls = 1.0 / (1.0 - c1)  # 4.0
    k_g_fechada_prop = 1.0 / (1.0 - c1 * (1.0 - t_aliq))  # 1 / 0.4 = 2.5
    k_t_fechada_prop = -c1 / (1.0 - c1 * (1.0 - t_aliq))  # -1.875
    k_g_aberta = 1.0 / (1.0 - c1 * (1.0 - t_aliq) + m_imp)  # 1 / 0.55 = 1.81818...

    assert math.isclose(k_g_fechada_ls, 4.0, rel_tol=1e-12)
    assert math.isclose(k_g_fechada_prop, 2.5, rel_tol=1e-12)
    assert math.isclose(k_t_fechada_prop, -1.875, rel_tol=1e-12)
    assert math.isclose(k_g_aberta, 1.0 / 0.55, rel_tol=1e-12)

    # Euler CRRA deterministica: C_{t+1}/C_t = (beta * (1 + r))^(1/sigma)
    beta = 0.98
    sigma = 2.0
    r_val = 0.04
    cresc_exato = (beta * (1.0 + r_val)) ** (1.0 / sigma) - 1.0
    rho_desc = -math.log(beta)
    cresc_log_aprox = (math.log(1.0 + r_val) - rho_desc) / sigma
    assert math.isclose(math.log(1.0 + cresc_exato), cresc_log_aprox, rel_tol=1e-12)
    return {
        "k_g_prop": k_g_fechada_prop,
        "k_g_aberta": k_g_aberta,
        "cresc_consumo": cresc_exato,
    }


def verificar_nk_blanchard_kahn():
    """Verifica condicao de determinancia de Blanchard-Kahn no modelo NK de 3 equacoes."""
    beta = 0.99
    sigma = 1.0
    kappa = 0.1275

    def avaliar_bk(phi_pi, phi_x):
        a0 = np.array([[1.0 + phi_x / sigma, phi_pi / sigma], [-kappa, 1.0]], dtype=float)
        a1 = np.array([[1.0, 1.0 / sigma], [0.0, beta]], dtype=float)
        m_mat = np.linalg.solve(a1, a0)
        modulos = np.sort(np.abs(np.linalg.eigvals(m_mat)))
        indicador = phi_pi + ((1.0 - beta) / kappa) * phi_x
        return indicador, modulos

    ind_est, mod_est = avaliar_bk(1.5, 0.125)
    assert ind_est > 1.0 and np.all(mod_est > 1.0)

    ind_inst, mod_inst = avaliar_bk(0.8, 0.125)
    assert ind_inst < 1.0 and mod_inst[0] < 1.0 and mod_inst[1] > 1.0

    # Caso limite: phi_pi < 1, mas phi_x suficientemente alto restaura determinancia
    ind_comp, mod_comp = avaliar_bk(0.95, 1.0)
    assert ind_comp > 1.0 and np.all(mod_comp > 1.0)

    return {
        "ind_est": ind_est,
        "mod_est": mod_est.tolist(),
        "ind_inst": ind_inst,
        "mod_inst": mod_inst.tolist(),
        "ind_comp": ind_comp,
        "mod_comp": mod_comp.tolist(),
    }


def verificar_barro_gordon_e_estrutura_termo():
    """Verifica vies inflacionario de Barro-Gordon e estrutura a termo."""
    pi_star = 0.03
    lam = 1.0
    alpha = 0.5
    x_bar = 0.02
    pi_disc = pi_star + lam * alpha * x_bar  # 0.04 (4,0%)
    assert math.isclose(pi_disc, 0.04, rel_tol=1e-12)

    # Estrutura a termo de 4 periodos
    taxas_esperadas = np.array([0.04, 0.045, 0.05, 0.055])
    premio_termo = 0.005
    i_longo = float(np.mean(taxas_esperadas)) + premio_termo  # 0.0475 + 0.005 = 0.0525
    assert math.isclose(i_longo, 0.0525, rel_tol=1e-12)
    return {
        "pi_disc": pi_disc,
        "i_longo": i_longo,
    }


def verificar_divida_e_senhoriagem():
    """Verifica dinamica da divida publica, s* e maximo de Laffer da senhoriagem."""
    b_prev = 0.80
    r_val = 0.05
    g_val = 0.02
    s_star = ((r_val - g_val) / (1.0 + g_val)) * b_prev
    delta_b_estab = ((r_val - g_val) / (1.0 + g_val)) * b_prev - s_star
    assert math.isclose(s_star, (0.03 / 1.02) * 0.80, rel_tol=1e-12)
    assert math.isclose(delta_b_estab, 0.0, abs_tol=1e-15)

    # Curva de Laffer da senhoriagem (Cagan): S(pi) = pi * m0 * exp(-eta * pi)
    m0 = 0.10  # 10% do PIB
    eta = 2.0
    pi_max = 1.0 / eta  # 0.50 (50% em taxa continua)
    s_max = (m0 / (eta * math.e))
    # Verifica numericamente que S(pi_max) supera vizinhos
    for eps in (-0.05, -0.01, 0.01, 0.05):
        pi_viz = pi_max + eps
        s_viz = pi_viz * m0 * math.exp(-eta * pi_viz)
        assert s_max > s_viz
    return {
        "s_star": s_star,
        "pi_max": pi_max,
        "s_max": s_max,
    }


def verificar_economia_aberta_e_krugman():
    """Verifica cambio real, UIP e tempo de colapso cambial de Krugman."""
    e_nom = 5.0
    p_ext = 100.0
    p_dom = 250.0
    eps_real = e_nom * p_ext / p_dom  # 2.0
    assert math.isclose(eps_real, 2.0, rel_tol=1e-12)

    # UIP multiplicativa exata (cap16) e aproximada
    i_ext = 0.04
    rho = 0.02
    e_exp = 5.20
    deprec_exp = (e_exp - e_nom) / e_nom  # 0.04
    i_dom_exato = (1.0 + i_ext) * (1.0 + rho) * (e_exp / e_nom) - 1.0
    i_dom_aprox = i_ext + rho + deprec_exp
    assert math.isclose(i_dom_exato, 1.04 * 1.02 * 1.04 - 1.0, rel_tol=1e-12)
    assert math.isclose(i_dom_exato, 0.103232, rel_tol=1e-12)
    assert math.isclose(i_dom_aprox, 0.10, rel_tol=1e-12)

    # Tempo de colapso de Krugman (versao log-linear do cap18):
    # t* = (1/mu) * ln(M_bar / D_0) - alpha, R_{t*-} = M_bar * (1 - exp(-alpha * mu))
    m_bar = 100.0
    d0 = 60.0
    mu = 0.10
    alpha = 2.0
    t_ingenuo = math.log(m_bar / d0) / mu
    t_colapso = max(0.0, t_ingenuo - alpha)
    r_ataque = m_bar * (1.0 - math.exp(-alpha * mu))
    assert math.isclose(t_ingenuo, 5.108256237659907, rel_tol=1e-12)
    assert math.isclose(t_colapso, 3.108256237659907, rel_tol=1e-12)
    assert math.isclose(r_ataque, 18.126924692201815, rel_tol=1e-12)
    assert math.isclose(m_bar - d0 * math.exp(mu * t_colapso), r_ataque, rel_tol=1e-12)
    return {
        "eps_real": eps_real,
        "i_dom_exato": i_dom_exato,
        "t_ingenuo": t_ingenuo,
        "t_colapso": t_colapso,
        "r_ataque": r_ataque,
    }


def verificar_diamond_dybvig_e_basileia():
    """Verifica limiar critico de Diamond-Dybvig e razoes prudenciais de Basileia III."""
    r_ret = 1.50
    c1 = 1.10
    liq = 0.80

    f_crit = (liq * (r_ret - c1)) / (c1 * (r_ret - liq))
    f_insolv = liq / c1

    def c2_fn(f_val):
        if f_val >= f_insolv:
            return 0.0
        return r_ret * (1.0 - f_val * c1 / liq) / (1.0 - f_val)

    assert math.isclose(c2_fn(f_crit), c1, rel_tol=1e-12)
    assert c2_fn(f_crit - 0.05) > c1
    assert c2_fn(f_crit + 0.05) < c1
    assert math.isclose(c2_fn(f_insolv), 0.0, abs_tol=1e-15)

    # Basileia III: banco exemplo
    cet1 = 10.5
    rwa = 100.0
    hqla = 120.0
    saidas_30d = 100.0
    asf = 840.0
    rsf = 800.0
    tier1 = 12.0
    exposicao_total = 300.0

    assert cet1 / rwa >= 0.07  # 4.5% minimo + 2.5% colchao de conservacao
    assert hqla / saidas_30d >= 1.00  # LCR >= 100%
    assert asf / rsf >= 1.00  # NSFR >= 100%
    assert tier1 / exposicao_total >= 0.03  # Alavancagem >= 3.0%

    return {
        "f_crit": f_crit,
        "f_insolv": f_insolv,
    }


if __name__ == "__main__":
    res = {
        "contas_precos": verificar_contas_nacionais_e_precos(),
        "solow": verificar_solow_swan(),
        "mult_euler": verificar_multiplicador_e_euler(),
        "nk_bk": verificar_nk_blanchard_kahn(),
        "bg_termo": verificar_barro_gordon_e_estrutura_termo(),
        "divida_senh": verificar_divida_e_senhoriagem(),
        "aberta_krugman": verificar_economia_aberta_e_krugman(),
        "dd_basileia": verificar_diamond_dybvig_e_basileia(),
    }
    print("apendice_b_verify.py: todas as verificacoes passaram com sucesso!")
    for chave, valores in res.items():
        print(f"  [{chave}] {valores}")
