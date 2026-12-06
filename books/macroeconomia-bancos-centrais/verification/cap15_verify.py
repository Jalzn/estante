"""Verificação computacional do Capítulo 15:
Inflação crônica, hiperinflações clássicas e estabilizações críveis.

Compatível com Python 3.9.6 e NumPy 2.0.2 (sem sintaxe 3.10+ e sem pytest).
"""

import math
import numpy as np


def ex_15_1():
    """Exemplo 15.1: Erosão da receita tributária pelo efeito Oliveira-Tanzi."""
    t0 = 20.0  # % do PIB
    g = 20.0   # % do PIB
    tau = 3.0  # meses de defasagem

    # Caso 1: inflação mensal = 5%
    pi_1 = 0.05
    t_real_1 = t0 / ((1.0 + pi_1) ** tau)
    def_1 = g - t_real_1
    pi_1_anual = (1.0 + pi_1) ** 12 - 1.0
    assert math.isclose(t_real_1, 17.27675197062952, rel_tol=1e-12)
    assert math.isclose(def_1, 2.723248029370479, rel_tol=1e-12)
    assert math.isclose(pi_1_anual, 0.7958563260221294, rel_tol=1e-12)  # 79,59%

    # Caso 2: inflação mensal = 20%
    pi_2 = 0.20
    t_real_2 = t0 / ((1.0 + pi_2) ** tau)
    def_2 = g - t_real_2
    assert math.isclose(t_real_2, 11.574074074074074, rel_tol=1e-12)
    assert math.isclose(def_2, 8.425925925925926, rel_tol=1e-12)

    # Passo 3 (faded): indexação reduz defasagem efetiva para tau' = 0,5 mês sob pi_m = 20%
    tau_new = 0.5
    t_real_new = t0 / ((1.0 + pi_2) ** tau_new)
    def_new = g - t_real_new
    recuperacao = t_real_new - t_real_2
    assert math.isclose(t_real_new, 18.257418583505537, rel_tol=1e-12)
    assert math.isclose(def_new, 1.7425814164944628, rel_tol=1e-12)
    assert math.isclose(recuperacao, 6.683344509431463, rel_tol=1e-12)


def ex_15_2():
    """Exemplo 15.2: Critério de Cagan, duplicação de preços e demanda de moeda."""
    m_bar = 12.0  # % do PIB
    eta_m = 4.0   # meses

    # Limiar de Cagan: pi_m = 50% ao mês
    pi_m = 0.50
    pi_anual = (1.0 + pi_m) ** 12 - 1.0
    t_dup = math.log(2.0) / math.log(1.0 + pi_m)
    pi_cont_50 = math.log(1.0 + pi_m)

    assert math.isclose(pi_anual, 128.746337890625, rel_tol=1e-12)  # 12.874,6% ao ano
    assert math.isclose(t_dup, 1.7095112913514547, rel_tol=1e-12)   # ~1,71 meses
    assert math.isclose(pi_cont_50, 0.4054651081081644, rel_tol=1e-12)

    # Demanda real por moeda m = m_bar * exp(-eta_m * pi_cont) = m_bar * (1 + pi_m)^(-eta_m)
    m_10 = m_bar * math.exp(-eta_m * math.log(1.10))
    m_50 = m_bar * math.exp(-eta_m * pi_cont_50)
    queda_pct_50 = 1.0 - m_50 / m_bar

    assert math.isclose(m_10, 8.196161464380848, rel_tol=1e-12)  # ~8,20% do PIB
    assert math.isclose(m_50, 2.3703703703703702, rel_tol=1e-12)  # ~2,37% do PIB
    assert math.isclose(queda_pct_50, 0.8024691358024691, rel_tol=1e-12)  # -80,25%

    # Senhoriagem mensal contínua se_m = pi_cont * m(pi_cont)
    pi_cont_max = 1.0 / eta_m  # 0,25 (equivalente a exp(0,25)-1 = 28,40% ao mês)
    se_m_max = m_bar / (eta_m * math.e)
    se_m_50 = pi_cont_50 * m_50

    assert math.isclose(pi_cont_max, 0.25, rel_tol=1e-12)
    assert math.isclose(math.exp(pi_cont_max) - 1.0, 0.2840254166877414, rel_tol=1e-12)
    assert math.isclose(se_m_max, 1.103638323514327, rel_tol=1e-12)  # ~1,10% do PIB/mês
    assert math.isclose(se_m_50, 0.9611024784786118, rel_tol=1e-12)  # ~0,96% do PIB/mês
    assert se_m_50 < se_m_max


def chk_cagan_tempo():
    """Checkpoint 15.1: Inflação mensal de 100% em 12 meses."""
    fator_12m = (1.0 + 1.0) ** 12
    pi_anual_pct = (fator_12m - 1.0) * 100.0
    assert fator_12m == 4096.0
    assert math.isclose(pi_anual_pct, 409500.0, rel_tol=1e-12)


def ex_15_ex_01():
    """Exercício 15.1 (warmup): Conversão mensal/anual e tempo de duplicação (30% e 60%)."""
    pi_a = 0.30
    anual_a = (1.0 + pi_a) ** 12 - 1.0
    dup_a = math.log(2.0) / math.log(1.0 + pi_a)
    assert math.isclose(anual_a, 22.29808512248101, rel_tol=1e-12)  # 2.229,8%
    assert math.isclose(dup_a, 2.6419267958111403, rel_tol=1e-12)   # 2,64 meses

    pi_b = 0.60
    anual_b = (1.0 + pi_b) ** 12 - 1.0
    dup_b = math.log(2.0) / math.log(1.0 + pi_b)
    assert math.isclose(anual_b, 280.47497671065616, rel_tol=1e-12)  # 28.047,5%
    assert math.isclose(dup_b, 1.4747698473569484, rel_tol=1e-12)    # 1,47 meses


def ex_15_ex_02():
    """Exercício 15.2 (fading): Oliveira-Tanzi com tau = 2 meses, T0 = 24% do PIB."""
    t0 = 24.0
    tau = 2.0
    t_8 = t0 / (1.08 ** tau)
    t_25 = t0 / (1.25 ** tau)
    perda_8 = t0 - t_8
    perda_25 = t0 - t_25
    assert math.isclose(t_8, 20.576131687242796, rel_tol=1e-12)
    assert math.isclose(perda_8, 3.423868312757204, rel_tol=1e-12)
    assert math.isclose(t_25, 15.36, rel_tol=1e-12)
    assert math.isclose(perda_25, 8.64, rel_tol=1e-12)


def ex_15_ex_03():
    """Exercício 15.3 (application): Remonetização pós-estabilização no modelo de Cagan."""
    eta_m = 4.0
    pi_antes = 0.50
    pi_depois = 0.00
    # Razão m_depois / m_antes = exp(eta_m * ln(1 + pi_antes)) = (1 + pi_antes)^eta_m
    fator_remon = ((1.0 + pi_antes) ** eta_m) / ((1.0 + pi_depois) ** eta_m)
    cresc_m_pct = (fator_remon - 1.0) * 100.0
    assert math.isclose(fator_remon, 5.0625, rel_tol=1e-12)
    assert math.isclose(cresc_m_pct, 406.25, rel_tol=1e-12)


def ex_15_ex_05():
    """Exercício 15.5 (interleaved cap06 + cap14 + cap15): Custo de sacrifício e credibilidade."""
    kappa = 0.50
    pi_0 = 24.0
    pi_1 = 14.0
    pi_2 = 4.0
    delta_pi_total = pi_0 - pi_2  # 20 p.p. de desinflação

    # Cenário A: expectativas adaptativas (pi_t^e = pi_{t-1})
    x_1_adapt = (pi_1 - pi_0) / kappa
    x_2_adapt = (pi_2 - pi_1) / kappa
    perda_adapt = -(x_1_adapt + x_2_adapt)
    sr_adapt = perda_adapt / delta_pi_total

    assert math.isclose(x_1_adapt, -20.0, rel_tol=1e-12)
    assert math.isclose(x_2_adapt, -20.0, rel_tol=1e-12)
    assert math.isclose(perda_adapt, 40.0, rel_tol=1e-12)
    assert math.isclose(sr_adapt, 2.0, rel_tol=1e-12)

    # Cenário B: estabilização totalmente crível (pi_1^e = 14%, pi_2^e = 4%)
    x_1_cred = (pi_1 - 14.0) / kappa
    x_2_cred = (pi_2 - 4.0) / kappa
    perda_cred = -(x_1_cred + x_2_cred)
    sr_cred = perda_cred / delta_pi_total

    assert math.isclose(perda_cred, 0.0, abs_tol=1e-12)
    assert math.isclose(sr_cred, 0.0, abs_tol=1e-12)

    # Cenário C (parcialmente crível: metade inércia, metade credibilidade)
    pi_1_e_parc = 0.5 * pi_0 + 0.5 * pi_1  # 19%
    pi_2_e_parc = 0.5 * pi_1 + 0.5 * pi_2  # 9%
    x_1_parc = (pi_1 - pi_1_e_parc) / kappa
    x_2_parc = (pi_2 - pi_2_e_parc) / kappa
    perda_parc = -(x_1_parc + x_2_parc)
    sr_parc = perda_parc / delta_pi_total
    assert math.isclose(perda_parc, 20.0, rel_tol=1e-12)
    assert math.isclose(sr_parc, 1.0, rel_tol=1e-12)

    # Verificar estabilidade via vetor numpy
    arr = np.array([sr_adapt, sr_parc, sr_cred])
    assert np.allclose(arr, np.array([2.0, 1.0, 0.0]))


if __name__ == "__main__":
    ex_15_1()
    ex_15_2()
    chk_cagan_tempo()
    ex_15_ex_01()
    ex_15_ex_02()
    ex_15_ex_03()
    ex_15_ex_05()
    print("cap15_verify.py: TODAS AS VERIFICAÇÕES PASSARAM.")
