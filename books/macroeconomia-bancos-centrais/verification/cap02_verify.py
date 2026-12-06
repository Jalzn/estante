"""Verificação computacional do Capítulo 02:
Moeda, reservas bancárias, criação endógena pelo crédito e balanço do Banco Central.
Compatível com Python 3.9.6 e NumPy 2.0.2.
"""

import math
import numpy as np


def ex_2_1():
    """Exemplo 2.1: Partidas dobradas na criação endógena de depósitos e liquidação interbancária."""
    # Estado inicial (em R$ milhões)
    Cp = 100.0
    A_res, A_tit, A_emp, A_dep, A_inter_p, A_pl = 200.0, 300.0, 0.0, 400.0, 0.0, 100.0
    B_res, B_tit, B_inter_a, B_dep, B_pl = 200.0, 300.0, 0.0, 400.0, 100.0

    # Balanços fecham no estado inicial
    assert math.isclose(A_res + A_tit + A_emp, A_dep + A_inter_p + A_pl)
    assert math.isclose(B_res + B_tit + B_inter_a, B_dep + B_pl)

    M0_0 = Cp + A_res + B_res
    M1_0 = Cp + A_dep + B_dep
    assert math.isclose(M0_0, 500.0)
    assert math.isclose(M1_0, 900.0)

    # Etapa 1: Banco A concede empréstimo de 500 à firma (criação simultânea de ativo e depósito)
    A_emp += 500.0
    A_dep += 500.0
    assert math.isclose(A_res + A_tit + A_emp, A_dep + A_inter_p + A_pl)
    M0_1 = Cp + A_res + B_res
    M1_1 = Cp + A_dep + B_dep
    assert math.isclose(M0_1, 500.0)
    assert math.isclose(M1_1, 1400.0)

    # Etapa 2 e 3: Firma transfere 250 para fornecedor no Banco B.
    # Para liquidar 250 e manter 50 de reservas, Banco A toma 100 emprestado no interbancário do Banco B.
    A_dep -= 250.0
    B_dep += 250.0
    # Liquidação líquida de reservas: A transfere 250 e recebe 100 de empréstimo interbancário => delta_res_A = -150
    A_res -= 150.0
    B_res += 150.0
    A_inter_p += 100.0
    B_inter_a += 100.0

    assert math.isclose(A_res, 50.0)
    assert math.isclose(B_res, 350.0)
    assert math.isclose(A_dep, 650.0)
    assert math.isclose(B_dep, 650.0)
    assert math.isclose(A_res + A_tit + A_emp, 850.0)
    assert math.isclose(A_dep + A_inter_p + A_pl, 850.0)
    assert math.isclose(B_res + B_tit + B_inter_a, 750.0)
    assert math.isclose(B_dep + B_pl, 750.0)

    M0_2 = Cp + A_res + B_res
    M1_2 = Cp + A_dep + B_dep
    assert math.isclose(M0_2, 500.0)
    assert math.isclose(M1_2, 1400.0)
    return {"M0": M0_2, "M1": M1_2, "A_total": 850.0, "B_total": 750.0}


def chk_amortizacao():
    """Checkpoint 2.1: Amortização de R$ 200 milhões de empréstimos com depósitos à vista."""
    delta_emp = -200.0
    delta_dep = -200.0
    delta_M1 = delta_dep
    delta_R = 0.0
    delta_PL = delta_emp - delta_dep
    assert math.isclose(delta_M1, -200.0)
    assert math.isclose(delta_R, 0.0)
    assert math.isclose(delta_PL, 0.0)


def ex_2_2():
    """Exemplo 2.2: OMA com banco comercial vs. fundo não bancário e ajuste no sistema de piso."""
    # Caso A: BC compra 100 bi de títulos de banco comercial
    dM0_A, dM1_A = 100.0, 0.0
    # Caso B: BC compra 100 bi de títulos de fundo de pensão (não bancário)
    dM0_B, dM1_B = 100.0, 100.0
    assert math.isclose(dM0_A, 100.0) and math.isclose(dM1_A, 0.0)
    assert math.isclose(dM0_B, 100.0) and math.isclose(dM1_B, 100.0)

    # Passo faded: Sistema de piso (reservas abundantes)
    R_atual = 900.0
    R_saciedade = 300.0
    excesso_R = R_atual - R_saciedade
    i_piso_0 = 4.25
    i_teto_0 = 6.00
    delta_i = 0.75
    i_piso_1 = i_piso_0 + delta_i
    i_teto_1 = i_teto_0 + delta_i
    i_inter_1 = i_piso_1  # Em reservas abundantes, taxa interbancária ancora no piso
    delta_R_necessario = 0.0

    assert math.isclose(excesso_R, 600.0)
    assert math.isclose(i_piso_1, 5.00)
    assert math.isclose(i_teto_1, 6.75)
    assert math.isclose(i_inter_1, 5.00)
    assert math.isclose(delta_R_necessario, 0.0)
    return {"i_inter_1": i_inter_1, "excesso_R": excesso_R}


def chk_velocidade_qe():
    """Checkpoint 2.2: Queda da velocidade da base monetária sob expansão de M0."""
    g_M0 = 1.50   # +150%
    g_PY = 0.03   # +3%
    g_V0 = (1.0 + g_PY) / (1.0 + g_M0) - 1.0
    assert math.isclose(g_V0, -0.588, rel_tol=1e-12)
    return g_V0


def ex_2_ex1():
    """Exercício 1 (warmup): Agregados monetários e razões ex post."""
    Cp = 240.0
    R = 160.0
    D = 960.0
    dep_prazo = 1400.0

    M0 = Cp + R
    M1 = Cp + D
    M2 = M1 + dep_prazo

    c = Cp / D
    theta = R / D
    m_ex_post = (1.0 + c) / (c + theta)

    assert math.isclose(M0, 400.0)
    assert math.isclose(M1, 1200.0)
    assert math.isclose(M2, 2600.0)
    assert math.isclose(c, 0.25)
    assert math.isclose(theta, 1.0 / 6.0)
    assert math.isclose(m_ex_post, 3.0)
    assert math.isclose(M1 / M0, m_ex_post)


def ex_2_ex2():
    """Exercício 2 (fading): Cadeia crédito + saque em espécie + venda de títulos pelo BC."""
    # Estado inicial (R$ mil): Cp = 100, Reservas = 200, Títulos banco = 300, Depósitos = 400, PL = 100
    Cp = 100.0
    R = 200.0
    Tit = 300.0
    Emp = 0.0
    Dep = 400.0
    PL = 100.0

    M0_0 = Cp + R
    M1_0 = Cp + Dep
    assert math.isclose(M0_0, 300.0)
    assert math.isclose(M1_0, 500.0)

    # Passo 1: Crédito imobiliário de 400 mil
    Emp += 400.0
    Dep += 400.0

    # Passo 2: Saque de 40 mil em cédulas (banco converte 40 de reservas em papel-moeda para o cliente)
    Dep -= 40.0
    R -= 40.0
    Cp += 40.0

    # Passo 3: BC vende 60 mil em títulos ao banco comercial
    Tit += 60.0
    R -= 60.0

    assert math.isclose(R, 100.0)
    assert math.isclose(Tit, 360.0)
    assert math.isclose(Emp, 400.0)
    assert math.isclose(Dep, 760.0)
    assert math.isclose(Cp, 140.0)
    assert math.isclose(R + Tit + Emp, Dep + PL)  # 860 == 860

    M0_f = Cp + R
    M1_f = Cp + Dep
    assert math.isclose(M0_f, 240.0)  # -60 (apenas a venda de títulos pelo BC reduziu M0; saque trocou R por Cp!)
    assert math.isclose(M1_f, 900.0)  # +400 (apenas o crédito alterou M1; saque trocou D por Cp e venda ao banco só trocou R por Tit!)
    assert math.isclose(M0_f - M0_0, -60.0)
    assert math.isclose(M1_f - M1_0, 400.0)


def ex_2_ex3():
    """Exercício 3 (application): Corredor vs. Piso com curva explícita de demanda por reservas."""
    # Curva de demanda por reservas (em R$ bilhões):
    # Para i em [i_piso, i_teto]: R^d(i) = 400 - 50 * (i - i_piso) para i > i_piso,
    # e perfeitamente elástica (horizontal) em i = i_piso para R >= 400.
    i_piso = 3.0
    i_teto = 5.0

    def R_demand(i, piso):
        return 400.0 - 50.0 * (i - piso)

    # Regime de corredor: meta inicial i* = 4,0% -> R0 = 350 bi
    i0 = 4.0
    R0 = R_demand(i0, i_piso)
    assert math.isclose(R0, 350.0)

    # BC deseja elevar a taxa para i1 = 4,5% mantendo o corredor (i_piso=3%, i_teto=5%)
    i1 = 4.5
    R1 = R_demand(i1, i_piso)
    oma_venda = R0 - R1
    assert math.isclose(R1, 325.0)
    assert math.isclose(oma_venda, 25.0)

    # Regime de piso: oferta abundante R_piso = 650 bi (> 400 bi).
    # Meta inicial i* = i_piso = 3,0%. Para elevar a taxa a 4,5%, BC eleva i_piso para 4,5% (e i_teto para 6,5%).
    R_piso = 650.0
    excesso = R_piso - 400.0
    assert math.isclose(excesso, 250.0)
    # Volume de venda de títulos necessário para chegar a 4,5% no piso = 0!
    # Já se o BC quisesse voltar ao corredor em 4,5% com i_piso=3,0%, teria que drenar 650 - 325 = 325 bi.
    drenagem_para_corredor = R_piso - R1
    assert math.isclose(drenagem_para_corredor, 325.0)


def ex_2_ex4():
    """Exercício 4 (diagnosis): Contraexemplos quantitativos para três mitos monetários."""
    # Mito 3: M0 sobe 100%, mas V0 cai 48% e Y real sobe 2% -> inflação apenas ~1,96%!
    g_M0 = 1.00
    g_V0 = -0.48
    g_Y = 0.02
    pi = ((1.0 + g_M0) * (1.0 + g_V0)) / (1.0 + g_Y) - 1.0
    assert math.isclose(pi, 1.04 / 1.02 - 1.0, rel_tol=1e-12)
    assert math.isclose(pi * 100.0, 1.9607843137254832, rel_tol=1e-9)


def ex_2_ex5():
    """Exercício 5 (interleaved com cap01): PIB real, Deflator e Equação Quantitativa exata vs. aproximada."""
    # Economia de 2 bens (cap01) + agregados monetários (cap02)
    p0 = np.array([8.0, 4.0])
    q0 = np.array([50.0, 150.0])   # PY0 = 400 + 600 = 1000
    p1 = np.array([9.2, 4.4])      # +15% e +10%
    q1 = np.array([52.0, 160.0])

    py0 = float(np.dot(p0, q0))
    py1 = float(np.dot(p1, q1))
    y1_real = float(np.dot(p0, q1))

    g_Y = y1_real / py0 - 1.0
    deflator_1 = py1 / y1_real
    pi = deflator_1 - 1.0
    g_PY = py1 / py0 - 1.0

    # Agregados monetários
    M1_0, M1_1 = 500.0, 620.0   # +24%
    M0_0, M0_1 = 200.0, 300.0   # +50%

    g_M1 = M1_1 / M1_0 - 1.0
    g_M0 = M0_1 / M0_0 - 1.0

    V1_0 = py0 / M1_0
    V1_1 = py1 / M1_1
    g_V1 = V1_1 / V1_0 - 1.0

    V0_0 = py0 / M0_0
    V0_1 = py1 / M0_1
    g_V0 = V0_1 / V0_0 - 1.0

    # Checar equação quantitativa exata: (1+g_M)(1+g_V) == (1+pi)(1+g_Y)
    assert math.isclose((1.0 + g_M1) * (1.0 + g_V1), (1.0 + pi) * (1.0 + g_Y), rel_tol=1e-12)
    assert math.isclose((1.0 + g_M0) * (1.0 + g_V0), (1.0 + pi) * (1.0 + g_Y), rel_tol=1e-12)

    # Valores exatos
    assert math.isclose(py0, 1000.0)
    assert math.isclose(py1, 1182.4)
    assert math.isclose(y1_real, 1056.0)
    assert math.isclose(g_Y, 0.056)
    assert math.isclose(g_PY, 0.1824)
    assert math.isclose(pi, 1182.4 / 1056.0 - 1.0, rel_tol=1e-12)
    assert math.isclose(pi * 100.0, 11.96969696969697, rel_tol=1e-9)
    assert math.isclose(g_M1, 0.24)
    assert math.isclose(g_M0, 0.50)
    assert math.isclose(V1_0, 2.0)
    assert math.isclose(V1_1, 1182.4 / 620.0)
    assert math.isclose(g_V1, (1182.4 / 620.0) / 2.0 - 1.0, rel_tol=1e-12)
    assert math.isclose(g_V1 * 100.0, -4.64516129032258, rel_tol=1e-9)
    assert math.isclose(V0_0, 5.0)
    assert math.isclose(V0_1, 1182.4 / 300.0)
    assert math.isclose(g_V0 * 100.0, -21.173333333333332, rel_tol=1e-9)

    # Erro da aproximação linear: pi_aprox = g_M1 + g_V1 - g_Y
    pi_aprox_M1 = g_M1 + g_V1 - g_Y
    erro_M1_pp = (pi_aprox_M1 - pi) * 100.0
    pi_aprox_M0 = g_M0 + g_V0 - g_Y
    erro_M0_pp = (pi_aprox_M0 - pi) * 100.0

    assert math.isclose(pi_aprox_M1 * 100.0, 13.75483870967742, rel_tol=1e-9)
    assert math.isclose(erro_M1_pp, 1.78514173998045, rel_tol=1e-9)
    assert math.isclose(pi_aprox_M0 * 100.0, 23.226666666666667, rel_tol=1e-9)
    assert math.isclose(erro_M0_pp, 11.256969696969697, rel_tol=1e-9)


if __name__ == "__main__":
    r1 = ex_2_1()
    chk_amortizacao()
    r2 = ex_2_2()
    v0 = chk_velocidade_qe()
    ex_2_ex1()
    ex_2_ex2()
    ex_2_ex3()
    ex_2_ex4()
    ex_2_ex5()
    print("cap02_verify.py: TODAS AS ASSERÇÕES PASSARAM!")
    print("  ex_2_1:", r1)
    print("  ex_2_2:", r2)
    print("  chk_velocidade_qe:", round(v0 * 100.0, 2), "%")
