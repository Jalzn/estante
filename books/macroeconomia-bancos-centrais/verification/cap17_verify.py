"""Verificação computacional dos cálculos do Capítulo 17 (cap17).

Compatível com Python 3.9.6 + NumPy 2.0.2 (sem sintaxe X | Y e sem pytest).
Valida:
- Exemplo 17.1 (expansão fiscal sob câmbio fixo vs. flutuante na IS-MP-UIP e caso limite).
- Exemplo 17.2 e laboratório open-economy-trilemma-lab (choque de +2,0 p.p. do Fed nos 3 regimes).
- Exercícios 17.1 a 17.5 (UIP exata vs. linear, canal cambial, curva J, prova, interleaved cap05/cap16).
"""

import numpy as np


def ex_17_1() -> None:
    """Exemplo 17.1: Expansão fiscal (Delta G = 30) sob câmbio fixo vs. flutuante."""
    c = 0.60
    m = 0.20
    b = 400.0   # sensibilidade do investimento à taxa de juros (em decimal)
    eta = 150.0 # sensibilidade de NX à variação proporcional do câmbio (de/e)
    gamma = 4.0 # sensibilidade de de/e ao diferencial (i* - i) em decimal
    psi = 0.0005  # regra MP: BC eleva i em 0,05 p.p. (0,0005) por unidade de produto (+1 p.p. por +20 de Y)
    dG = 30.0

    # 1) Câmbio fixo (i = i* constante, de/e = 0):
    # dY = (1 / (1 - c + m)) * dG
    denom_open = 1.0 - c + m
    mult_fixed = 1.0 / denom_open
    dY_fixed = mult_fixed * dG
    assert np.isclose(denom_open, 0.60, atol=1e-12)
    assert np.isclose(mult_fixed, 5.0 / 3.0, atol=1e-12)
    assert np.isclose(dY_fixed, 50.0, atol=1e-10)

    # 2) Câmbio flutuante com reação do BC (di = psi * dY, de/e = -gamma * di):
    # (1 - c + m) dY = dG - b * di + eta * (-gamma * di) = dG - (b + eta * gamma) * psi * dY
    # dY = dG / (1 - c + m + (b + eta * gamma) * psi)
    effective_slope = b + eta * gamma  # 400 + 600 = 1000
    denom_float = denom_open + effective_slope * psi  # 0.60 + 0.50 = 1.10
    dY_float = dG / denom_float
    di_float = psi * dY_float  # em decimal
    de_over_e = -gamma * di_float  # apreciação (negativo)
    dI_float = -b * di_float
    dNX_fx = eta * de_over_e
    dNX_income = -m * dY_float
    dNX_total = dNX_income + dNX_fx

    # Checar fechamento contábil da IS: dY = c*dY + dI + dG + dNX_total
    rhs_is = c * dY_float + dI_float + dG + dNX_total
    assert np.isclose(dY_float, rhs_is, atol=1e-10)
    assert np.isclose(effective_slope, 1000.0, atol=1e-10)
    assert np.isclose(denom_float, 1.10, atol=1e-10)
    assert np.isclose(dY_float, 27.2727272727, atol=1e-6)
    assert np.isclose(di_float * 100.0, 1.3636363636, atol=1e-6)  # +1,36 p.p.
    assert np.isclose(de_over_e * 100.0, -5.4545454545, atol=1e-6)  # -5,45% (apreciação)
    assert np.isclose(dI_float, -5.4545454545, atol=1e-6)
    assert np.isclose(dNX_fx, -8.1818181818, atol=1e-6)
    assert np.isclose(dNX_income, -5.4545454545, atol=1e-6)
    assert np.isclose(dNX_total, -13.6363636364, atol=1e-6)

    # Crowding out total comparado ao câmbio fixo
    co_total = dY_fixed - dY_float
    assert np.isclose(co_total, 22.7272727273, atol=1e-6)

    # 3) Caso limite clássico (psi -> infinito, ou LM vertical/fixa com i = i*):
    # Sob M/P fixo e i = i*, Y fica fixado pela LM (dY = 0), logo dNX = -dG = -30
    de_classic = -dG / eta  # -30 / 150 = -0.20 (-20%)
    assert np.isclose(de_classic * 100.0, -20.0, atol=1e-10)

    print(
        "[ex_17_1] OK | Fixo dY={:.2f} | Flut dY={:.2f}, di=+{:.2f} p.p., "
        "de/e={:.2f}%, dI={:.2f}, dNX_fx={:.2f} | Limite clássico de/e={:.1f}%".format(
            dY_fixed, dY_float, di_float * 100.0, de_over_e * 100.0,
            dI_float, dNX_fx, de_classic * 100.0
        )
    )


def ex_17_2() -> None:
    """Exemplo 17.2 e laboratório open-economy-trilemma-lab: choque do Fed +2,0 p.p."""
    base_rate = 4.0
    fed_shock = 2.0
    i_star_new = base_rate + fed_shock
    assert np.isclose(i_star_new, 6.0, atol=1e-12)

    # 1) Câmbio flutuante (equações exatas do widget open-economy-trilemma-lab)
    i_dom_flut = base_rate
    spread_flut = i_dom_flut - i_star_new
    de_flut = 4.0 * fed_shock   # +8,0% (depreciação)
    dR_flut = 0.0               # 0,0% do PIB
    dY_flut = 0.45 * fed_shock  # +0,90%
    assert np.isclose(spread_flut, -2.0, atol=1e-12)
    assert np.isclose(de_flut, 8.0, atol=1e-12)
    assert np.isclose(dY_flut, 0.90, atol=1e-12)

    # Conferência da UIP multiperíodo exata composta por 4 anos com i=4%, i*=6%
    e_ratio_exact_4y = ((1.0 + 0.06) / (1.0 + 0.04)) ** 4 - 1.0
    assert np.isclose(e_ratio_exact_4y * 100.0, 7.9170596, atol=1e-4)

    # 2) Câmbio fixo + livre mobilidade
    i_dom_fixo = i_star_new
    spread_fixo = i_dom_fixo - i_star_new
    de_fixo = 0.0
    dR_fixo = -1.8 * fed_shock  # -3,6% do PIB
    dY_fixo = -0.8 * fed_shock  # -1,60%
    assert np.isclose(i_dom_fixo, 6.0, atol=1e-12)
    assert np.isclose(spread_fixo, 0.0, atol=1e-12)
    assert np.isclose(dR_fixo, -3.6, atol=1e-12)
    assert np.isclose(dY_fixo, -1.60, atol=1e-12)

    # 3) Controles de capital (cunha tau = i - i* = -2,0 p.p.)
    i_dom_ctrl = base_rate
    tau_ctrl = i_dom_ctrl - i_star_new
    de_ctrl = 0.0
    dR_ctrl = -0.5 * fed_shock  # -1,0% do PIB
    dY_ctrl = -0.2 * fed_shock  # -0,40%
    assert np.isclose(tau_ctrl, -2.0, atol=1e-12)
    assert np.isclose(dR_ctrl, -1.0, atol=1e-12)
    assert np.isclose(dY_ctrl, -0.40, atol=1e-12)

    print(
        "[ex_17_2] OK | Flut: de=+{:.1f}% (UIP 4a exata +{:.2f}%), dY=+{:.2f}% | "
        "Fixo: i={:.1f}%, dR={:.1f}%, dY={:.2f}% | Ctrl: tau={:.1f} p.p., dR={:.1f}%, dY={:.2f}%".format(
            de_flut, e_ratio_exact_4y * 100.0, dY_flut,
            i_dom_fixo, dR_fixo, dY_fixo,
            tau_ctrl, dR_ctrl, dY_ctrl
        )
    )


def ex_17_ex1() -> None:
    """Exercício 1 (warmup): UIP exata vs. aproximação linear sob choque externo de 1 ano."""
    e_exp = 5.00
    i_dom = 0.05
    i_star_new = 0.07

    # Forma exata multiplicativa: (1 + i) = (1 + i*) * (e^e / e) => e = e^e * (1 + i*) / (1 + i)
    e_mult = e_exp * (1.0 + i_star_new) / (1.0 + i_dom)
    dep_mult = (e_mult / e_exp - 1.0) * 100.0

    # Forma linearizada padrão: i = i* + (e^e - e)/e => e = e^e / (1 + i - i*)
    e_uip_std = e_exp / (1.0 + i_dom - i_star_new)
    dep_std = (e_uip_std / e_exp - 1.0) * 100.0

    # Aproximação de primeira ordem: de/e ≈ i* - i = +2,0%
    e_approx = e_exp * (1.0 + (i_star_new - i_dom))
    dep_approx = (i_star_new - i_dom) * 100.0

    assert np.isclose(e_mult, 5.0952380952, atol=1e-6)
    assert np.isclose(dep_mult, 1.9047619048, atol=1e-6)
    assert np.isclose(e_uip_std, 5.1020408163, atol=1e-6)
    assert np.isclose(dep_std, 2.0408163265, atol=1e-6)
    assert np.isclose(e_approx, 5.10, atol=1e-10)
    assert np.isclose(dep_approx, 2.0, atol=1e-10)

    print(
        "[ex_17_ex1] OK | Exata mult: e={:.4f} (+{:.2f}%) | Padrão e^e/(1+i-i*): e={:.4f} (+{:.2f}%) | "
        "Linear: e={:.2f} (+{:.2f}%)".format(
            e_mult, dep_mult, e_uip_std, dep_std, e_approx, dep_approx
        )
    )


def ex_17_ex2() -> None:
    """Exercício 2 (fading): Multiplicador aberto e decomposição da política monetária."""
    c = 0.65
    m = 0.15
    b = 500.0
    eta = 120.0
    gamma = 3.0
    di = -0.01  # corte de 1,0 p.p.

    denom = 1.0 - c + m  # 0.50
    mult = 1.0 / denom   # 2.0
    assert np.isclose(denom, 0.50, atol=1e-12)
    assert np.isclose(mult, 2.0, atol=1e-12)

    # Impacto autônomo do corte de juros:
    # Canal do investimento: -b * di = +5,0
    dI_aut = -b * di
    # Canal cambial: de/e = -gamma * di = +0,03 (+3,0%); dNX_aut = eta * (+0,03) = +3,6
    de_over_e = -gamma * di
    dNX_aut = eta * de_over_e

    dY_inv_channel = mult * dI_aut      # 2 * 5,0 = +10,0
    dY_fx_channel = mult * dNX_aut      # 2 * 3,6 = +7,2
    dY_total = dY_inv_channel + dY_fx_channel  # +17,2

    assert np.isclose(dI_aut, 5.0, atol=1e-10)
    assert np.isclose(de_over_e * 100.0, 3.0, atol=1e-10)
    assert np.isclose(dNX_aut, 3.6, atol=1e-10)
    assert np.isclose(dY_inv_channel, 10.0, atol=1e-10)
    assert np.isclose(dY_fx_channel, 7.2, atol=1e-10)
    assert np.isclose(dY_total, 17.2, atol=1e-10)
    share_fx = (dY_fx_channel / dY_total) * 100.0
    assert np.isclose(share_fx, 41.860465116, atol=1e-5)

    print(
        "[ex_17_ex2] OK | mult={:.2f} | dY_inv=+{:.2f} | dY_fx=+{:.2f} ({:.2f}% do total) | "
        "dY_total=+{:.2f}".format(mult, dY_inv_channel, dY_fx_channel, share_fx, dY_total)
    )


def ex_17_ex3() -> None:
    """Exercício 3 (application): Curva J e condição de Marshall-Lerner."""
    e0 = 4.00
    e1 = 4.60  # +15% de depreciação
    P = 1.00
    P_star = 1.00
    QX0 = 100.0
    QM0 = 25.0

    # Balança comercial real em termos de bens domésticos: NX = QX - (e P* / P) * QM
    eps0 = e0 * P_star / P
    eps1 = e1 * P_star / P
    assert np.isclose((eps1 / eps0 - 1.0) * 100.0, 15.0, atol=1e-10)

    NX0 = QX0 - eps0 * QM0
    assert np.isclose(NX0, 0.0, atol=1e-10)

    # (a) Curto prazo imediato (volumes rígidos: QX = 100, QM = 25)
    NX_impact = QX0 - eps1 * QM0
    assert np.isclose(NX_impact, -15.0, atol=1e-10)

    # (b) Após 1 ano: QX sobe 18% (118), QM cai 12% (22)
    QX1 = QX0 * 1.18
    QM1 = QM0 * 0.88
    NX_1y = QX1 - eps1 * QM1
    assert np.isclose(QX1, 118.0, atol=1e-10)
    assert np.isclose(QM1, 22.0, atol=1e-10)
    assert np.isclose(eps1 * QM1, 101.2, atol=1e-10)
    assert np.isclose(NX_1y, 16.8, atol=1e-10)

    # Elasticidades implícitas: |eta_X| = 18/15 = 1,2; |eta_M| = 12/15 = 0,8; soma = 2,0 > 1 (Marshall-Lerner!)
    eta_X = 0.18 / 0.15
    eta_M = 0.12 / 0.15
    assert np.isclose(eta_X, 1.2, atol=1e-10)
    assert np.isclose(eta_M, 0.8, atol=1e-10)
    assert eta_X + eta_M > 1.0

    print(
        "[ex_17_ex3] OK | NX0={:.1f} | Impacto (curva J) NX={:.1f} | "
        "Após 1 ano NX=+{:.1f} (eta_X+eta_M={:.1f} > 1)".format(
            NX0, NX_impact, NX_1y, eta_X + eta_M
        )
    )


def ex_17_ex4() -> None:
    """Exercício 4 (proof): Verificação numérica da prova do Trilema e do crowding out clássico."""
    # (i) UIP com cunha: i = i* + (e^e - e)/e + tau
    i_star = 0.06
    e_bar = 5.0
    e_exp = e_bar
    tau = 0.0
    i_implied = i_star + (e_exp - e_bar) / e_bar + tau
    assert np.isclose(i_implied, i_star, atol=1e-12)

    # (ii) Caso clássico IS-LM-BP com mobilidade perfeita e câmbio flutuante:
    # LM: M/P = k*Y - h*i; com i = i* e M/P fixos => Y = (M/P + h*i*)/k independe de G.
    M_over_P, k, h = 400.0, 0.5, 1000.0
    Y_lm = (M_over_P + h * i_star) / k
    assert np.isclose(Y_lm, 920.0, atol=1e-10)
    # Se G sobe em dG = 25, o equilíbrio na IS requer dNX = -dG = -25 (crowding out 100%)
    dG = 25.0
    dNX_req = -dG
    assert np.isclose(dG + dNX_req, 0.0, atol=1e-12)

    print("[ex_17_ex4] OK | Prova UIP i=i*={:.2f}% | Caso clássico Y_LM={:.1f} invariante a G".format(
        i_implied * 100.0, Y_lm
    ))


def ex_17_ex5() -> None:
    """Exercício 5 (interleaved com cap05 e cap16): Fechada vs. aberta com repasse (pass-through) de 30%."""
    c = 0.60
    m = 0.20
    b = 400.0
    eta = 150.0
    gamma = 4.0
    di = -0.015  # corte de 1,5 p.p.
    pass_through = 0.30

    # 1) Economia fechada (cap05): m = 0, sem canal cambial
    mult_closed = 1.0 / (1.0 - c)  # 2,5
    dY_closed = mult_closed * (-b * di)  # 2,5 * 6,0 = +15,0
    assert np.isclose(mult_closed, 2.5, atol=1e-10)
    assert np.isclose(dY_closed, 15.0, atol=1e-10)

    # 2) Economia aberta (cap17) com câmbio flutuante e preços rígidos (pass-through = 0%):
    mult_open = 1.0 / (1.0 - c + m)  # 1/0,6 = 5/3
    de_over_e = -gamma * di          # +0,06 (+6,0% depreciação nominal)
    deps_rigid = de_over_e           # +6,0% depreciação real
    dY_open_rigid = mult_open * (-b * di + eta * deps_rigid)  # (5/3) * (6,0 + 9,0) = +25,0
    assert np.isclose(de_over_e * 100.0, 6.0, atol=1e-10)
    assert np.isclose(dY_open_rigid, 25.0, atol=1e-10)

    # 3) Com repasse inflacionário (pass-through) de 30% (cap16: eps = e*P*/P):
    # dP/P = 0,30 * (de/e) = +1,8%
    # Forma exata: (1 + de/e)/(1 + dP/P) - 1 = 1,06 / 1,018 - 1 = +4,1257%
    # Aproximação linear: de/e - dP/P = 6,0% - 1,8% = +4,20%
    dP_over_P = pass_through * de_over_e
    deps_approx = de_over_e - dP_over_P
    deps_exact = (1.0 + de_over_e) / (1.0 + dP_over_P) - 1.0
    dY_open_pt_approx = mult_open * (-b * di + eta * deps_approx)
    dY_open_pt_exact = mult_open * (-b * di + eta * deps_exact)

    assert np.isclose(dP_over_P * 100.0, 1.80, atol=1e-10)
    assert np.isclose(deps_approx * 100.0, 4.20, atol=1e-10)
    assert np.isclose(deps_exact * 100.0, 4.1257367387, atol=1e-5)
    assert np.isclose(dY_open_pt_approx, 20.50, atol=1e-10)
    assert np.isclose(dY_open_pt_exact, 20.3143418468, atol=1e-5)

    # Saldo comercial após pass-through (aprox): dNX = -m * dY + eta * deps
    dNX_pt = -m * dY_open_pt_approx + eta * deps_approx  # -4,1 + 6,3 = +2,2
    assert np.isclose(dNX_pt, 2.20, atol=1e-10)

    print(
        "[ex_17_ex5] OK | Fechada dY=+{:.2f} | Aberta rígida dY=+{:.2f} | "
        "Com pass-through 30%: dP/P=+{:.2f}%, deps={:.2f}% (exata {:.2f}%), "
        "dY=+{:.2f} (exata +{:.2f}), dNX=+{:.2f}".format(
            dY_closed, dY_open_rigid, dP_over_P * 100.0,
            deps_approx * 100.0, deps_exact * 100.0,
            dY_open_pt_approx, dY_open_pt_exact, dNX_pt
        )
    )


if __name__ == "__main__":
    ex_17_1()
    ex_17_2()
    ex_17_ex1()
    ex_17_ex2()
    ex_17_ex3()
    ex_17_ex4()
    ex_17_ex5()
    print("Todas as verificações do Capítulo 17 passaram com sucesso.")
