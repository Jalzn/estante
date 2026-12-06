"""Verificação computacional dos exemplos e exercícios do Capítulo 23.

Execução:
    python3 books/macroeconomia-bancos-centrais/verification/cap23_verify.py
"""

import numpy as np


def ex_23_1():
    """Exemplo 23.1: Simulação de desintermediação bancária por CBDC de varejo."""
    reserves_0 = 150.0
    loans = 850.0
    assets = reserves_0 + loans
    assert np.isclose(assets, 1000.0)

    retail_dep_0 = 800.0
    wholesale_0 = 120.0
    equity = 80.0
    assert np.isclose(retail_dep_0 + wholesale_0 + equity, assets)

    r_loans = 0.085
    r_reserves = 0.040
    r_retail = 0.020
    r_wholesale = 0.060

    # Margem financeira líquida inicial
    rev_0 = loans * r_loans + reserves_0 * r_reserves
    cost_0 = retail_dep_0 * r_retail + wholesale_0 * r_wholesale
    nii_0 = rev_0 - cost_0
    assert np.isclose(rev_0, 78.25)
    assert np.isclose(cost_0, 23.20)
    assert np.isclose(nii_0, 55.05)

    # Migração de 25% dos depósitos de varejo para CBDC de varejo
    mig_share = 0.25
    delta_d = mig_share * retail_dep_0
    assert np.isclose(delta_d, 200.0)

    # Déficit imediato de reservas antes de recomposição
    reserve_gap = reserves_0 - delta_d
    assert np.isclose(reserve_gap, -50.0)

    # Recomposição integral com captação de atacado para manter reservas em 150 bi
    retail_dep_1 = retail_dep_0 - delta_d
    wholesale_1 = wholesale_0 + delta_d
    assert np.isclose(retail_dep_1, 600.0)
    assert np.isclose(wholesale_1, 320.0)

    cost_1 = retail_dep_1 * r_retail + wholesale_1 * r_wholesale
    delta_cost = cost_1 - cost_0
    assert np.isclose(cost_1, 31.20)
    assert np.isclose(delta_cost, 8.0)

    nii_1_sem_repasse = rev_0 - cost_1
    assert np.isclose(nii_1_sem_repasse, 47.05)
    roe_drop_pp = (delta_cost / equity) * 100.0
    assert np.isclose(roe_drop_pp, 10.0)

    # Repasse necessário na taxa de empréstimos para manter NII constante
    delta_r_loans = delta_cost / loans
    r_loans_1 = r_loans + delta_r_loans
    assert np.isclose(delta_r_loans, 8.0 / 850.0)
    assert np.isclose(loans * r_loans_1 + reserves_0 * r_reserves - cost_1, nii_0)

    print("ex_23_1: dD=%.1f, dCost=%.2f, NII0=%.2f -> NII1=%.2f, d_r_loans=%.4f%% (%.1f bps), dROE=-%.1f p.p." % (
        delta_d, delta_cost, nii_0, nii_1_sem_repasse, delta_r_loans * 100, delta_r_loans * 10000, roe_drop_pp))


def ex_23_2():
    """Exemplo 23.2: Choque de PTF induzido por IA sobre Y*, g* e taxa neutra r*."""
    alpha = 1.0 / 3.0
    mult_solow = 1.0 / (1.0 - alpha)  # 1.5
    assert np.isclose(mult_solow, 1.5)

    rho = 0.5
    sigma = 1.5
    z_0 = -1.0
    n = 0.5
    g_a0 = 1.0

    # Estado base
    g_y0 = mult_solow * g_a0  # 1.5%
    g_pot0 = g_y0 + n         # 2.0%
    r_star0 = rho + sigma * g_y0 + z_0  # 1.75%
    assert np.isclose(g_y0, 1.5)
    assert np.isclose(g_pot0, 2.0)
    assert np.isclose(r_star0, 1.75)

    # Cenário 1: IA eleva g_A em +0.6 p.p. (z constante)
    g_a1 = 1.6
    g_y1 = mult_solow * g_a1  # 2.4%
    g_pot1 = g_y1 + n         # 2.9%
    r_star1 = rho + sigma * g_y1 + z_0  # 3.10%
    delta_r1 = r_star1 - r_star0        # +1.35 p.p.

    assert np.isclose(g_y1, 2.4)
    assert np.isclose(g_pot1, 2.9)
    assert np.isclose(r_star1, 3.10)
    assert np.isclose(delta_r1, 1.35)

    # Ganho acumulado em 10 anos sobre Y* em relação à tendência base
    y_rel_10y = ((1.0 + g_pot1 / 100.0) / (1.0 + g_pot0 / 100.0)) ** 10 - 1.0
    assert np.isclose(y_rel_10y, (1.029 / 1.020) ** 10 - 1.0)

    # Cenário 2 (passo faded): maior poupança reduz z de -1.0% para -1.6%
    z_2 = -1.6
    r_star2 = rho + sigma * g_y1 + z_2  # 2.50%
    delta_r2 = r_star2 - r_star0        # +0.75 p.p.
    policy_gap = r_star0 - r_star2      # -0.75 p.p. (juro real abaixo do neutro)

    assert np.isclose(r_star2, 2.50)
    assert np.isclose(delta_r2, 0.75)
    assert np.isclose(policy_gap, -0.75)

    print("ex_23_2: r0*=%.2f%%, r1*=%.2f%% (+%.2f), y_rel_10y=+%.2f%%, r2*=%.2f%%, gap=%.2f p.p." % (
        r_star0, r_star1, delta_r1, y_rel_10y * 100, r_star2, policy_gap))


def ex_23_ex1():
    """Exercício 23.1: Teto de saldo individual (holding cap) em CBDC de varejo."""
    adults = 50e6
    cap_per_adult = 2500.0
    total_retail_dep = 2500e9

    max_migration = adults * cap_per_adult  # 125e9 = R$ 125 bi
    share_pct = (max_migration / total_retail_dep) * 100.0

    assert np.isclose(max_migration, 125e9)
    assert np.isclose(share_pct, 5.0)
    print("ex_23_ex1: max_migration=R$ %.1f bi (%.2f%% dos depósitos)" % (max_migration / 1e9, share_pct))


def ex_23_ex2():
    """Exercício 23.2: Desintermediação bancária com repasse ao spread de crédito."""
    retail_dep = 500.0
    r_retail = 0.015
    r_wholesale = 0.055
    loans = 480.0
    mig_share = 0.15

    migrated = mig_share * retail_dep
    assert np.isclose(migrated, 75.0)

    delta_cost = migrated * (r_wholesale - r_retail)
    assert np.isclose(delta_cost, 3.0)

    delta_r_loans_bps = (delta_cost / loans) * 10000.0
    assert np.isclose(delta_r_loans_bps, 62.5)
    print("ex_23_ex2: migrated=%.1f bi, delta_cost=%.2f bi, repasse=%.1f bps" % (
        migrated, delta_cost, delta_r_loans_bps))


def ex_23_ex3():
    """Exercício 23.3: Choque climático de oferta na Curva de Phillips."""
    kappa = 0.3
    pi_star = 3.0
    nu_1 = 2.4

    # (a) Manter pi_1 = 3.0% com pi_1^e = 3.0%
    x_1a = -nu_1 / kappa
    assert np.isclose(x_1a, -8.0)

    # (b) Tolerar x_1 = -2.0%
    x_1b = -2.0
    pi_1b = pi_star + kappa * x_1b + nu_1
    assert np.isclose(pi_1b, 4.8)

    # (c) Expectativas parcialmente adaptativas em t=2 (nu_2 = 0)
    pi_e2 = 0.5 * pi_star + 0.5 * pi_1b
    assert np.isclose(pi_e2, 3.9)
    # Para trazer pi_2 = 3.0% com nu_2 = 0: 3.0 = 3.9 + 0.3 * x_2
    x_2 = (pi_star - pi_e2) / kappa
    assert np.isclose(x_2, -3.0)
    print("ex_23_ex3: x_1a=%.2f%%, pi_1b=%.2f%%, pi_e2=%.2f%%, x_2=%.2f%%" % (
        x_1a, pi_1b, pi_e2, x_2))


def ex_23_ex5():
    """Exercício 23.5 (Interleaved): Choque de IA, r*, i* e folga até o ELB."""
    alpha = 1.0 / 3.0
    mult = 1.0 / (1.0 - alpha)
    rho = 0.5
    sigma = 1.5
    z = -1.0
    pi_star = 2.0

    # Base
    g_a0 = 1.0
    r_star0 = rho + sigma * (mult * g_a0) + z
    i_star0 = r_star0 + pi_star
    assert np.isclose(r_star0, 1.75)
    assert np.isclose(i_star0, 3.75)

    # Pós-IA: g_A = 1.8%
    g_a1 = 1.8
    g_y1 = mult * g_a1  # 2.7%
    r_star1 = rho + sigma * g_y1 + z  # 0.5 + 4.05 - 1.0 = 3.55%
    i_star1 = r_star1 + pi_star       # 5.55%
    delta_r = r_star1 - r_star0       # +1.80 p.p.

    assert np.isclose(g_y1, 2.70)
    assert np.isclose(r_star1, 3.55)
    assert np.isclose(i_star1, 5.55)
    assert np.isclose(delta_r, 1.80)

    # Impacto aproximado sobre preço de um título zero-cupom de 10 anos se yield sobe +1.80 p.p.
    p_before = 100.0 / ((1.0 + i_star0 / 100.0) ** 10)
    p_after = 100.0 / ((1.0 + i_star1 / 100.0) ** 10)
    loss_pct = (p_after / p_before - 1.0) * 100.0
    assert np.isclose(p_before, 69.2020, atol=1e-3)
    assert np.isclose(p_after, 58.2663, atol=1e-3)
    assert np.isclose(loss_pct, -15.8026, atol=1e-3)
    print("ex_23_ex5: g_y1=%.2f%%, r1*=%.2f%%, i1*=%.2f%% (+%.2f p.p.), perda_titulo_10a=%.2f%%" % (
        g_y1, r_star1, i_star1, delta_r, loss_pct))


if __name__ == "__main__":
    ex_23_1()
    ex_23_2()
    ex_23_ex1()
    ex_23_ex2()
    ex_23_ex3()
    ex_23_ex5()
    print("OK: todas as verificações do Capítulo 23 passaram com sucesso.")
