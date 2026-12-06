"""Verificação computacional do Capítulo 13:
Equivalência Ricardiana, multiplicadores dependentes do estado e regras fiscais.

Compatível com Python 3.9.6 e NumPy 2.0.2 (sem sintaxe 3.10+ e sem pytest).
"""

import math
import numpy as np


def ex_13_1():
    """Exemplo 13.1: Corte tributário financiado por dívida sob Equivalência Ricardiana."""
    y1, y2 = 100.0, 105.0
    g1, g2 = 20.0, 21.0
    r = 0.05
    # Preferência logarítmica com beta = 1/(1+r) => C1 = C2
    t1_base, t2_base = 20.0, 21.0
    pv_disp_base = (y1 - t1_base) + (y2 - t2_base) / (1.0 + r)
    assert math.isclose(pv_disp_base, 160.0, rel_tol=1e-12)

    c1_base = pv_disp_base / (1.0 + 1.0 / (1.0 + r))
    c2_base = c1_base
    assert math.isclose(c1_base, 168.0 / 2.05, rel_tol=1e-12)
    assert math.isclose(c1_base, 81.95121951219512, rel_tol=1e-12)

    s_priv_base = (y1 - t1_base) - c1_base
    s_pub_base = t1_base - g1
    s_nac_base = s_priv_base + s_pub_base
    assert math.isclose(s_priv_base, -1.95121951219512, rel_tol=1e-12)
    assert math.isclose(s_pub_base, 0.0, abs_tol=1e-12)

    # Corte tributário de 10 em t=1 financiado por dívida B1 = 10
    delta_t1 = -10.0
    t1_new = t1_base + delta_t1
    b1 = g1 - t1_new
    t2_new = g2 + (1.0 + r) * b1
    assert math.isclose(b1, 10.0, rel_tol=1e-12)
    assert math.isclose(t2_new, 31.50, rel_tol=1e-12)

    pv_disp_new = (y1 - t1_new) + (y2 - t2_new) / (1.0 + r)
    assert math.isclose(pv_disp_new, pv_disp_base, rel_tol=1e-12)

    c1_new = pv_disp_new / (1.0 + 1.0 / (1.0 + r))
    c2_new = c1_new
    assert math.isclose(c1_new, c1_base, rel_tol=1e-12)
    assert math.isclose(c2_new, c2_base, rel_tol=1e-12)

    s_priv_new = (y1 - t1_new) - c1_new
    s_pub_new = t1_new - g1
    s_nac_new = s_priv_new + s_pub_new
    assert math.isclose(s_priv_new - s_priv_base, 10.0, rel_tol=1e-12)
    assert math.isclose(s_pub_new, -10.0, rel_tol=1e-12)
    assert math.isclose(s_nac_new, s_nac_base, rel_tol=1e-12)


def chk_ricardiano_liquidez():
    """Checkpoint 13.1: Economia com 40% de famílias restritas a liquidez."""
    frac_ht = 0.40
    frac_ric = 0.60
    corte_t = 10.0  # bilhões
    delta_c = frac_ht * 1.0 * corte_t + frac_ric * 0.0 * corte_t
    delta_s_priv = corte_t - delta_c
    assert math.isclose(delta_c, 4.0, rel_tol=1e-12)
    assert math.isclose(delta_s_priv, 6.0, rel_tol=1e-12)


def chart_multiplicadores_estado():
    """Gráfico ilustrativo do Capítulo 13: resposta acumulada do PIB a choque de +1% do PIB."""
    # Modelo estilizado ilustrativo de resposta acumulada m_H ao longo de H = 0..7 trimestres
    # Recessão / ELB: impacto inicial 1,25 convergindo para 1,85 em H=7
    # Expansão / Política monetária ativa: impacto inicial 0,60 cedendo por crowding out para 0,35
    h = np.arange(0, 8, dtype=float)
    rec_raw = 1.85 - 0.60 * np.exp(-0.45 * h)
    exp_raw = 0.32 + 0.28 * np.exp(-0.35 * h)

    rec = np.round(rec_raw, 2)
    exp = np.round(exp_raw, 2)

    expected_rec = np.array([1.25, 1.47, 1.61, 1.69, 1.75, 1.79, 1.81, 1.82])
    expected_exp = np.array([0.60, 0.52, 0.46, 0.42, 0.39, 0.37, 0.35, 0.34])

    assert np.allclose(rec, expected_rec, atol=1e-12), f"Recessão: {rec}"
    assert np.allclose(exp, expected_exp, atol=1e-12), f"Expansão: {exp}"
    # Verificar monotonicidade coerente com a teoria
    assert np.all(np.diff(rec) > 0), "Multiplicador em recessão/ELB deve crescer no acumulado."
    assert np.all(np.diff(exp) < 0), "Multiplicador em expansão deve ceder por crowding out."


def ex_13_2():
    """Exemplo 13.2: Multiplicador fiscal no IS-MP em recessão/ELB vs. expansão ativa."""
    c = 0.75
    tau = 0.20
    d = 2.0  # sensibilidade do produto (p.p.) a 1 p.p. na taxa real r
    denom_base = 1.0 - c * (1.0 - tau)
    assert math.isclose(denom_base, 0.40, rel_tol=1e-12)

    delta_g = 1.0  # +1,0% do PIB

    # Regime 1: ELB (gamma = 0)
    m_elb = 1.0 / denom_base
    dy_elb = m_elb * delta_g
    dr_elb = 0.0
    def_elb = delta_g - tau * dy_elb
    assert math.isclose(m_elb, 2.50, rel_tol=1e-12)
    assert math.isclose(dy_elb, 2.50, rel_tol=1e-12)
    assert math.isclose(def_elb, 0.50, rel_tol=1e-12)

    # Regime 2: Expansão moderada (gamma = 0,30 p.p. em r por 1 p.p. em Y)
    gamma_mod = 0.30
    m_mod = 1.0 / (denom_base + d * gamma_mod)
    dy_mod = m_mod * delta_g
    dr_mod = gamma_mod * dy_mod
    def_mod = delta_g - tau * dy_mod
    assert math.isclose(m_mod, 1.00, rel_tol=1e-12)
    assert math.isclose(dy_mod, 1.00, rel_tol=1e-12)
    assert math.isclose(dr_mod, 0.30, rel_tol=1e-12)
    assert math.isclose(def_mod, 0.80, rel_tol=1e-12)

    # Regime 3: Pleno emprego com reação monetária agressiva (gamma = 0,80)
    gamma_agg = 0.80
    m_agg = 1.0 / (denom_base + d * gamma_agg)
    dy_agg = m_agg * delta_g
    dr_agg = gamma_agg * dy_agg
    def_agg = delta_g - tau * dy_agg
    assert math.isclose(m_agg, 0.50, rel_tol=1e-12)
    assert math.isclose(dy_agg, 0.50, rel_tol=1e-12)
    assert math.isclose(dr_agg, 0.40, rel_tol=1e-12)
    assert math.isclose(def_agg, 0.90, rel_tol=1e-12)


def chk_saldo_estrutural():
    """Checkpoint 13.2: Cálculo do resultado primário estrutural."""
    s_obs = -1.2  # % do PIB
    eps_s = 0.45
    x_t = -4.0  # % do produto potencial
    s_est = s_obs - eps_s * x_t
    assert math.isclose(s_est, 0.60, rel_tol=1e-12)


def ex_13_ex_01():
    """Exercício 13.1 (warmup): Equivalência Ricardiana com r = 8%."""
    y1, y2 = 200.0, 216.0
    g1, g2 = 40.0, 43.2
    r = 0.08
    t1_0, t2_0 = 40.0, 43.2
    # beta = 1/(1+r) => C1 = C2
    w0 = (y1 - t1_0) + (y2 - t2_0) / (1.0 + r)
    assert math.isclose(w0, 320.0, rel_tol=1e-12)
    c1_0 = w0 / (1.0 + 1.0 / (1.0 + r))
    assert math.isclose(c1_0, 320.0 * 1.08 / 2.08, rel_tol=1e-12)
    assert math.isclose(c1_0, 166.15384615384616, rel_tol=1e-12)

    # Corte tributário de 15 em t=1
    t1_1 = 25.0
    b1 = g1 - t1_1
    t2_1 = g2 + (1.0 + r) * b1
    assert math.isclose(b1, 15.0, rel_tol=1e-12)
    assert math.isclose(t2_1, 59.40, rel_tol=1e-12)

    w1 = (y1 - t1_1) + (y2 - t2_1) / (1.0 + r)
    assert math.isclose(w1, w0, rel_tol=1e-12)
    s_priv_0 = (y1 - t1_0) - c1_0
    s_priv_1 = (y1 - t1_1) - c1_0
    assert math.isclose(s_priv_1 - s_priv_0, 15.0, rel_tol=1e-12)


def ex_13_ex_02():
    """Exercício 13.2 (fading): Economia heterogênea (35% restritas a liquidez, 65% ricardianas)."""
    lam = 0.35
    corte_t = 20.0  # bilhões
    delta_c = lam * corte_t + (1.0 - lam) * 0.0
    delta_s_priv = corte_t - delta_c
    delta_s_pub = -corte_t
    delta_s_nac = delta_s_priv + delta_s_pub
    assert math.isclose(delta_c, 7.0, rel_tol=1e-12)
    assert math.isclose(delta_s_priv, 13.0, rel_tol=1e-12)
    assert math.isclose(delta_s_nac, -7.0, rel_tol=1e-12)


def ex_13_ex_03():
    """Exercício 13.3 (application): Saldo primário estrutural e teto de gastos."""
    # Ano 1: x = +2,0%, s_obs = +0,5%, eps_s = 0,50
    s_obs_1, x_1, eps_s = 0.50, 2.0, 0.50
    s_est_1 = s_obs_1 - eps_s * x_1
    assert math.isclose(s_est_1, -0.50, rel_tol=1e-12)

    # Ano 2 (recessão): x = -3,0%, s_obs = -1,5%
    s_obs_2, x_2 = -1.50, -3.0
    s_est_2 = s_obs_2 - eps_s * x_2
    assert math.isclose(s_est_2, 0.0, abs_tol=1e-12)

    # Variação estrutural (impulso fiscal = -Delta s_est):
    # s_est melhorou de -0,50% para 0,00% => política fiscal discricionária foi contracionista em 0,50 p.p.!
    delta_s_est = s_est_2 - s_est_1
    assert math.isclose(delta_s_est, 0.50, rel_tol=1e-12)


def ex_13_ex_04():
    """Exercício 13.4 (proof): Verificação numérica da quebra com r_h > r."""
    y1, y2 = 100.0, 100.0
    g1, g2 = 20.0, 20.0
    r_gov = 0.04
    r_fam = 0.12
    # Família tomadora líquida enfrenta taxa r_fam > r_gov
    # Caso A: T1 = 20, T2 = 20
    w_a = (y1 - 20.0) + (y2 - 20.0) / (1.0 + r_fam)
    # Caso B: T1 = 10, B1 = 10, T2 = 20 + 10*(1 + r_gov) = 30.40
    t2_b = 20.0 + 10.0 * (1.0 + r_gov)
    w_b = (y1 - 10.0) + (y2 - t2_b) / (1.0 + r_fam)
    ganho_vp = w_b - w_a
    # Ganho exato = Delta B1 * (r_fam - r_gov) / (1 + r_fam)
    ganho_teorico = 10.0 * (r_fam - r_gov) / (1.0 + r_fam)
    assert math.isclose(ganho_vp, ganho_teorico, rel_tol=1e-12)
    assert math.isclose(ganho_vp, 0.80 / 1.12, rel_tol=1e-12)
    assert ganho_vp > 0.0


def ex_13_ex_05():
    """Exercício 13.5 (interleaved cap04 + cap12 + cap13): Estímulo fiscal e dinâmica da dívida."""
    b0 = 0.80  # 80% do PIB
    r_base = 0.04
    g_base = 0.02
    s_base = 0.00  # equilíbrio primário inicial
    delta_g_fisc = 0.015  # +1,5% do PIB de gasto
    tau = 0.25

    # Cenário A: Recessão (m = 1,8; r permanece 4%; crescimento real passa para g_base + dy)
    m_rec = 1.80
    dy_rec = m_rec * delta_g_fisc  # +2,70% do PIB
    g_rec = g_base + dy_rec  # 4,70%
    r_rec = r_base  # 4,00%
    s_rec = s_base - delta_g_fisc + tau * dy_rec  # -1,5% + 0,675% = -0,825%
    db_rec = ((r_rec - g_rec) / (1.0 + g_rec)) * b0 - s_rec
    b1_rec = b0 + db_rec

    assert math.isclose(dy_rec, 0.027, rel_tol=1e-12)
    assert math.isclose(s_rec, -0.00825, rel_tol=1e-12)
    assert math.isclose(db_rec, -0.005348615090735435 + 0.00825, rel_tol=1e-12)
    assert math.isclose(db_rec, 0.002901384909264565, rel_tol=1e-12)  # +0,29 p.p. do PIB
    assert math.isclose(b1_rec, 0.8029013849092646, rel_tol=1e-12)

    # Cenário B: Expansão (m = 0,4; BC eleva juros em +1,0 p.p. => r = 5%)
    m_exp = 0.40
    dy_exp = m_exp * delta_g_fisc  # +0,60% do PIB
    g_exp = g_base + dy_exp  # 2,60%
    r_exp = r_base + 0.01  # 5,00%
    s_exp = s_base - delta_g_fisc + tau * dy_exp  # -1,5% + 0,15% = -1,35%
    db_exp = ((r_exp - g_exp) / (1.0 + g_exp)) * b0 - s_exp
    b1_exp = b0 + db_exp

    assert math.isclose(dy_exp, 0.006, rel_tol=1e-12)
    assert math.isclose(s_exp, -0.0135, rel_tol=1e-12)
    assert math.isclose(db_exp, 0.01871345029239766 + 0.0135, rel_tol=1e-12)
    assert math.isclose(db_exp, 0.03221345029239766, rel_tol=1e-12)  # +3,22 p.p. do PIB
    assert math.isclose(b1_exp, 0.8322134502923977, rel_tol=1e-12)
    assert db_exp > 10.0 * db_rec


if __name__ == "__main__":
    ex_13_1()
    chk_ricardiano_liquidez()
    chart_multiplicadores_estado()
    ex_13_2()
    chk_saldo_estrutural()
    ex_13_ex_01()
    ex_13_ex_02()
    ex_13_ex_03()
    ex_13_ex_04()
    ex_13_ex_05()
    print("cap13_verify.py: TODAS AS VERIFICAÇÕES PASSARAM.")
