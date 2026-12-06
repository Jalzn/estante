"""Verificação computacional do Capítulo 01:
PIB, contas nacionais, índices de preços e identidades macroeconômicas.
Compatível com Python 3.9.6 e NumPy 2.0.2.
"""

import math
import numpy as np


def ex_1_1():
    """Exemplo 1.1: Equivalência das três óticas do PIB em economia de três estágios."""
    # Fazenda (trigo)
    trigo_vendas_interm = 200.0
    trigo_insumos = 0.0
    trigo_va = trigo_vendas_interm - trigo_insumos
    trigo_salarios, trigo_impostos, trigo_lucro = 120.0, 20.0, 60.0
    assert math.isclose(trigo_va, trigo_salarios + trigo_impostos + trigo_lucro)

    # Moinho (farinha)
    farinha_vendas_interm = 450.0
    farinha_exportacoes = 70.0
    farinha_receita = farinha_vendas_interm + farinha_exportacoes
    farinha_insumos = trigo_vendas_interm
    farinha_va = farinha_receita - farinha_insumos
    farinha_salarios, farinha_impostos, farinha_lucro = 190.0, 30.0, 100.0
    assert math.isclose(farinha_va, farinha_salarios + farinha_impostos + farinha_lucro)

    # Padaria (pão)
    pao_consumo = 720.0
    pao_governo = 80.0
    pao_estoques = 100.0
    pao_producao = pao_consumo + pao_governo + pao_estoques
    fermento_importado = 50.0
    pao_insumos = farinha_vendas_interm + fermento_importado
    pao_va = pao_producao - pao_insumos
    pao_salarios, pao_impostos, pao_lucro = 260.0, 40.0, 100.0
    assert math.isclose(pao_va, pao_salarios + pao_impostos + pao_lucro)

    # Três óticas
    pib_producao = trigo_va + farinha_va + pao_va
    valor_bruto = trigo_vendas_interm + farinha_receita + pao_producao
    dupla_contagem = valor_bruto - pib_producao

    C = pao_consumo
    I = pao_estoques
    G = pao_governo
    X = farinha_exportacoes
    M = fermento_importado
    NX = X - M
    pib_despesa = C + I + G + NX

    salarios_tot = trigo_salarios + farinha_salarios + pao_salarios
    lucros_tot = trigo_lucro + farinha_lucro + pao_lucro
    impostos_tot = trigo_impostos + farinha_impostos + pao_impostos
    pib_renda = salarios_tot + lucros_tot + impostos_tot

    assert math.isclose(pib_producao, 920.0)
    assert math.isclose(pib_despesa, 920.0)
    assert math.isclose(pib_renda, 920.0)
    assert math.isclose(valor_bruto, 1620.0)
    assert math.isclose(dupla_contagem, 700.0)
    assert math.isclose(NX, 20.0)
    assert math.isclose(salarios_tot, 570.0)
    assert math.isclose(lucros_tot, 260.0)
    assert math.isclose(impostos_tot, 90.0)
    return {
        "pib": pib_producao,
        "valor_bruto": valor_bruto,
        "dupla_contagem": dupla_contagem,
    }


def ex_1_2():
    """Exemplo 1.2: Índices de Laspeyres, Paasche, Fisher e viés de substituição."""
    p0 = np.array([10.0, 5.0])
    q0 = np.array([40.0, 120.0])
    p1 = np.array([15.0, 5.5])
    q1 = np.array([30.0, 160.0])

    py0 = float(np.dot(p0, q0))
    py1 = float(np.dot(p1, q1))
    y1_real = float(np.dot(p0, q1))

    g_nom = py1 / py0 - 1.0
    g_real = y1_real / py0 - 1.0

    P_L = float(np.dot(p1, q0) / py0)
    P_P = float(py1 / y1_real)
    P_F = math.sqrt(P_L * P_P)

    pi_L = P_L - 1.0
    pi_P = P_P - 1.0
    pi_F = P_F - 1.0
    vies_pp = (pi_L - pi_P) * 100.0

    # Identidade exata da covariância ponderada (Proposição 1.1)
    w0 = (p0 * q0) / py0
    rel_p = p1 / p0
    rel_q = q1 / q0
    mean_p = float(np.dot(w0, rel_p))  # == P_L
    mean_q = float(np.dot(w0, rel_q))  # == Q_L = y1_real / py0
    cov_pq = float(np.dot(w0, (rel_p - mean_p) * (rel_q - mean_q)))
    # Identidade: P_P - P_L = cov_w0(p1/p0, q1/q0) / Q_L
    diff_via_cov = cov_pq / mean_q

    assert math.isclose(py0, 1000.0)
    assert math.isclose(py1, 1330.0)
    assert math.isclose(y1_real, 1100.0)
    assert math.isclose(g_nom, 0.33)
    assert math.isclose(g_real, 0.10)
    assert math.isclose(P_L, 1.26)
    assert math.isclose(P_P, 1330.0 / 1100.0)
    assert math.isclose(P_F, math.sqrt(1.26 * 1330.0 / 1100.0))
    assert math.isclose(pi_P, 0.209090909090909, rel_tol=1e-9)
    assert math.isclose(pi_F, 0.23428300865504315, rel_tol=1e-9)
    assert math.isclose(vies_pp, 5.090909090909091, rel_tol=1e-9)
    assert math.isclose(mean_p, P_L)
    assert math.isclose(mean_q, 1.10)
    assert math.isclose(cov_pq, -0.056, rel_tol=1e-12)
    assert math.isclose(P_P - P_L, diff_via_cov, rel_tol=1e-12)
    assert P_L > P_F > P_P
    return {
        "P_L": P_L,
        "P_P": P_P,
        "P_F": P_F,
        "cov_pq": cov_pq,
    }


def chart_decomposicao():
    """Gráfico 1.1: Série sintética de 5 anos para PIB nominal, PIB real, Laspeyres e Deflator."""
    # Dois setores: Energia e Serviços
    p = np.array([
        [10.0, 5.0],    # Ano 1 (base)
        [10.5, 5.2],    # Ano 2
        [16.0, 5.5],    # Ano 3 (choque relativo de energia)
        [16.8, 5.8],    # Ano 4
        [17.5, 6.1],    # Ano 5
    ])
    q = np.array([
        [40.0, 120.0],  # Ano 1: PY = 1000
        [41.0, 124.0],  # Ano 2
        [32.0, 146.0],  # Ano 3 (substituição para serviços)
        [33.0, 152.0],  # Ano 4
        [34.0, 160.0],  # Ano 5
    ])

    p0 = p[0]
    q0 = q[0]
    py0 = float(np.dot(p0, q0))

    pib_nom_idx = [round(float(np.dot(p[t], q[t]) / py0 * 100.0), 1) for t in range(5)]
    pib_real_idx = [round(float(np.dot(p0, q[t]) / py0 * 100.0), 1) for t in range(5)]
    laspeyres_idx = [round(float(np.dot(p[t], q0) / py0 * 100.0), 1) for t in range(5)]
    deflator_idx = [
        round(float(np.dot(p[t], q[t]) / np.dot(p0, q[t]) * 100.0), 1)
        for t in range(5)
    ]

    assert pib_nom_idx == [100.0, 107.5, 131.5, 143.6, 157.1]
    assert pib_real_idx == [100.0, 103.0, 105.0, 109.0, 114.0]
    assert laspeyres_idx == [100.0, 104.4, 130.0, 136.8, 143.2]
    assert deflator_idx == [100.0, 104.4, 125.2, 131.7, 137.8]
    # Coerência exata entre os valores exibidos no gráfico (Nominal / Real * 100 == Deflator arredondado)
    for t in range(5):
        assert round(pib_nom_idx[t] / pib_real_idx[t] * 100.0, 1) == deflator_idx[t]
    # Após choque no Ano 3, Laspeyres supera persistentemente o Deflator
    for t in range(2, 5):
        assert laspeyres_idx[t] > deflator_idx[t]
    return {
        "pib_nom_idx": pib_nom_idx,
        "pib_real_idx": pib_real_idx,
        "laspeyres_idx": laspeyres_idx,
        "deflator_idx": deflator_idx,
    }


def chk_deficits_gemeos():
    """Checkpoint 1.2: Variação compensatória do balanço privado."""
    delta_fiscal = -3.0  # (T - G)/Y cai 3,0 p.p.
    delta_ca = 0.0
    delta_priv = delta_ca - delta_fiscal
    assert math.isclose(delta_priv, 3.0)
    return delta_priv


def ex_1_ex1():
    """Exercício 1 (warmup): Cadeia minério -> aço -> automóveis."""
    # Mineradora
    va_min = 300.0 - 0.0
    # Siderúrgica (compra 300 de minério, vende 700 de aço à montadora e exporta 100)
    va_sid = (700.0 + 100.0) - 300.0
    # Montadora (compra 700 de aço e importa 150 de eletrônicos; vende 1200 às famílias e 250 de frota a empresas)
    va_mont = (1200.0 + 250.0) - (700.0 + 150.0)

    pib_va = va_min + va_sid + va_mont
    valor_bruto = 300.0 + 800.0 + 1450.0

    C = 1200.0
    I = 250.0
    G = 0.0
    X = 100.0
    M = 150.0
    NX = X - M
    pib_desp = C + I + G + NX

    # Rendas
    salarios = 180.0 + 300.0 + 360.0
    lucros = 90.0 + 150.0 + 180.0
    impostos = 30.0 + 50.0 + 60.0
    pib_renda = salarios + lucros + impostos

    assert math.isclose(va_min, 300.0)
    assert math.isclose(va_sid, 500.0)
    assert math.isclose(va_mont, 600.0)
    assert math.isclose(pib_va, 1400.0)
    assert math.isclose(pib_desp, 1400.0)
    assert math.isclose(pib_renda, 1400.0)
    assert math.isclose(valor_bruto, 2550.0)
    assert math.isclose(NX, -50.0)
    assert math.isclose(salarios, 840.0)
    assert math.isclose(lucros, 420.0)
    assert math.isclose(impostos, 140.0)


def ex_1_ex2():
    """Exercício 2 (fading): Três bens — Laspeyres, Paasche, Fisher e PIB real encadeado."""
    p0 = np.array([20.0, 10.0, 5.0])
    q0 = np.array([20.0, 40.0, 40.0])  # PY0 = 400 + 400 + 200 = 1000
    p1 = np.array([26.0, 10.5, 5.0])   # Bem 1 sobe 30%, Bem 2 sobe 5%, Bem 3 fica estável
    q1 = np.array([15.0, 48.0, 52.0])

    py0 = float(np.dot(p0, q0))
    py1 = float(np.dot(p1, q1))
    y1_real_0 = float(np.dot(p0, q1))

    P_L = float(np.dot(p1, q0) / py0)
    P_P = float(py1 / y1_real_0)
    P_F = math.sqrt(P_L * P_P)

    # Índice de quantidade de Fisher: Q_F = (PY1 / PY0) / P_F = sqrt(Q_L * Q_P)
    Q_L = y1_real_0 / py0
    Q_P = py1 / float(np.dot(p1, q0))
    Q_F = math.sqrt(Q_L * Q_P)
    pib_real_fisher = py0 * Q_F

    assert math.isclose(py0, 1000.0)
    assert math.isclose(py1, 1154.0)
    assert math.isclose(y1_real_0, 1040.0)
    assert math.isclose(float(np.dot(p1, q0)), 1140.0)
    assert math.isclose(P_L, 1.14)
    assert math.isclose(P_P, 1154.0 / 1040.0)
    assert math.isclose(P_F, math.sqrt(1.14 * 1154.0 / 1040.0))
    assert math.isclose(Q_L, 1.04)
    assert math.isclose(Q_P, 1154.0 / 1140.0)
    assert math.isclose(Q_F, (py1 / py0) / P_F, rel_tol=1e-12)
    assert math.isclose(pib_real_fisher, 1026.0467483621599, rel_tol=1e-9)
    assert math.isclose((P_L - P_P) * 100.0, 3.0384615384615232, rel_tol=1e-9)


def ex_1_ex3():
    """Exercício 3 (application): Balanços setoriais e dois cenários de expansão fiscal."""
    # Dados sintéticos em bilhões de R$
    Y = 2000.0
    C = 1280.0
    I = 400.0
    G = 380.0
    T = 340.0
    X = 320.0
    M = 380.0
    RLE = -40.0  # Renda líquida de fatores enviada ao exterior

    NX = X - M
    assert math.isclose(Y, C + I + G + NX)

    # Com RLE: Renda Nacional Disponível = Y + RLE
    Y_nac = Y + RLE
    S_priv = Y_nac - T - C
    S_pub = T - G
    S_nac = S_priv + S_pub
    CA = NX + RLE

    assert math.isclose(NX, -60.0)
    assert math.isclose(Y_nac, 1960.0)
    assert math.isclose(S_priv, 340.0)
    assert math.isclose(S_pub, -40.0)
    assert math.isclose(S_nac, 300.0)
    assert math.isclose(CA, -100.0)
    assert math.isclose((S_priv - I) + (T - G), CA)
    assert math.isclose(S_nac - I, CA)

    # Em % do PIB
    bal_priv_pct = (S_priv - I) / Y * 100.0
    bal_pub_pct = (T - G) / Y * 100.0
    ca_pct = CA / Y * 100.0
    assert math.isclose(bal_priv_pct, -3.0)
    assert math.isclose(bal_pub_pct, -2.0)
    assert math.isclose(ca_pct, -5.0)

    # Cenário A: G sobe +60 (3% do PIB), S_priv e I inalterados -> CA cai 60 (vai a -160, -8% do PIB)
    ca_A = CA - 60.0
    assert math.isclose(ca_A, -160.0)
    assert math.isclose(ca_A / Y * 100.0, -8.0)

    # Cenário B: G sobe +60 em recessão, mas I cai -50 e S_priv sobe +30 -> balanço privado sobe +80
    delta_bal_priv_B = 30.0 - (-50.0)
    ca_B = CA - 60.0 + delta_bal_priv_B
    assert math.isclose(delta_bal_priv_B, 80.0)
    assert math.isclose(ca_B, -80.0)
    assert math.isclose(ca_B / Y * 100.0, -4.0)


def ex_1_ex4():
    """Exercício 4 (diagnosis): Correção de relatório contábil (imóvel usado + corretagem + transferências)."""
    # Imóvel usado vendido por 800 mil com comissão de corretagem de 5% (40 mil)
    comissao = 0.05 * 800.0
    assert math.isclose(comissao, 40.0)
    # PIB reportado indevidamente somou 800 (usado) + 40 (comissão) + 120 (transferências) = 960 a mais,
    # quando apenas 40 (serviço corrente de corretagem) entra no PIB.
    excesso = 800.0 + 120.0
    assert math.isclose(excesso, 920.0)


def ex_1_ex5():
    """Exercício 5 (proof): Verificação simbólico-numérica da identidade exata de covariância P_P - P_L."""
    rng = np.random.default_rng(42)
    for _ in range(20):
        p0 = rng.uniform(1.0, 20.0, size=5)
        q0 = rng.uniform(5.0, 100.0, size=5)
        # Choque negativo de demanda (substituição): onde preço sobe mais, quantidade cai mais
        shock_p = rng.uniform(-0.1, 0.5, size=5)
        p1 = p0 * (1.0 + shock_p)
        q1 = q0 * (1.0 - 0.6 * shock_p + rng.uniform(-0.02, 0.02, size=5))

        py0 = float(np.dot(p0, q0))
        P_L = float(np.dot(p1, q0) / py0)
        Q_L = float(np.dot(p0, q1) / py0)
        P_P = float(np.dot(p1, q1) / np.dot(p0, q1))

        w0 = (p0 * q0) / py0
        rp = p1 / p0
        rq = q1 / q0
        cov_w = float(np.dot(w0, (rp - P_L) * (rq - Q_L)))

        assert math.isclose(P_P - P_L, cov_w / Q_L, rel_tol=1e-12)
        if cov_w < 0.0:
            assert P_L > P_P


if __name__ == "__main__":
    r1 = ex_1_1()
    r2 = ex_1_2()
    rc = chart_decomposicao()
    chk_deficits_gemeos()
    ex_1_ex1()
    ex_1_ex2()
    ex_1_ex3()
    ex_1_ex4()
    ex_1_ex5()
    print("cap01_verify.py: TODAS AS ASSERÇÕES PASSARAM!")
    print("  ex_1_1:", r1)
    print("  ex_1_2:", {k: round(v, 5) for k, v in r2.items()})
    print("  chart:", rc)
