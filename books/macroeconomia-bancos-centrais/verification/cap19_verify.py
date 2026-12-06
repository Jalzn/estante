"""Verificação computacional do Capítulo 19:
Arquitetura monetária internacional: de Bretton Woods ao padrão-dólar e intervenções cambiais.

Compatível com Python 3.9.6+ e NumPy 2.0.2+.
"""

import math
import numpy as np


def ex_19_1_dcp_vs_pcp():
    """Worked Example 19.1: Repasse cambial e ajuste comercial sob PCP vs. DCP."""
    e0 = 5.00
    e1 = 5.50  # depreciação nominal de +10% contra o dólar (e parceiros)
    eta_X = 1.2
    eta_M = 0.8
    Q_X0 = 100.0
    Q_M0 = 100.0

    # Preços iniciais normalizados: P_X0_dom = 5.00 (P_X0_usd = 1.00), P_M0_usd = 1.00 (P_M0_dom = 5.00)
    # 1) Sob PCP (Producer Currency Pricing):
    # Preço doméstico das exportações é rígido (5.00) -> preço em dólar cai para 5.00/5.50 = 0.9091
    P_X1_usd_pcp = 5.00 / e1
    Q_X1_pcp = Q_X0 * (P_X1_usd_pcp / 1.00) ** (-eta_X)
    val_X1_usd_pcp = P_X1_usd_pcp * Q_X1_pcp

    # Preço em dólar das importações é rígido (1.00) -> preço em moeda doméstica sobe para 5.50 (+10%)
    P_M1_dom_pcp = 1.00 * e1
    Q_M1_pcp = Q_M0 * (P_M1_dom_pcp / 5.00) ** (-eta_M)
    val_M1_usd_pcp = 1.00 * Q_M1_pcp
    tb1_usd_pcp = val_X1_usd_pcp - val_M1_usd_pcp

    assert math.isclose(P_X1_usd_pcp, 0.9090909090909091, rel_tol=1e-10)
    assert math.isclose(Q_X1_pcp, 112.11693641406025, rel_tol=1e-10)
    assert math.isclose(val_X1_usd_pcp, 101.92448764914568, rel_tol=1e-10)
    assert math.isclose(Q_M1_pcp, 92.65862513558696, rel_tol=1e-10)
    assert math.isclose(tb1_usd_pcp, 9.265862513558716, rel_tol=1e-10)

    # 2) Sob DCP (Dominant Currency Paradigm):
    # Tanto exportações quanto importações são faturadas em dólar (preço em dólar rígido em 1.00)
    P_X1_usd_dcp = 1.00
    Q_X1_dcp = Q_X0 * (P_X1_usd_dcp / 1.00) ** (-eta_X)
    val_X1_usd_dcp = P_X1_usd_dcp * Q_X1_dcp

    P_M1_dom_dcp = 1.00 * e1
    Q_M1_dcp = Q_M0 * (P_M1_dom_dcp / 5.00) ** (-eta_M)
    val_M1_usd_dcp = 1.00 * Q_M1_dcp
    tb1_usd_dcp = val_X1_usd_dcp - val_M1_usd_dcp

    assert math.isclose(Q_X1_dcp, 100.0, rel_tol=1e-12)
    assert math.isclose(val_X1_usd_dcp, 100.0, rel_tol=1e-12)
    assert math.isclose(Q_M1_dcp, 92.65862513558696, rel_tol=1e-10)
    assert math.isclose(tb1_usd_dcp, 7.341374864413041, rel_tol=1e-10)

    # Diferença no volume total de exportações e no saldo em dólar
    assert math.isclose(Q_X1_pcp - Q_X1_dcp, 12.11693641406025, rel_tol=1e-10)
    return {
        "Q_X1_pcp": Q_X1_pcp,
        "Q_M1_pcp": Q_M1_pcp,
        "tb1_usd_pcp": tb1_usd_pcp,
        "Q_X1_dcp": Q_X1_dcp,
        "tb1_usd_dcp": tb1_usd_dcp,
    }


def ex_19_2_balanco_intervencao():
    """Worked Example 19.2: Balanço do BC em intervenção não esterilizada, esterilizada e swap."""
    e0 = 5.00
    # Balanço inicial do BC (em R$ bilhões)
    res_int_0 = 300.0     # US$ 60 bi * 5.00
    tit_dom_0 = 200.0
    base_mon_0 = 150.0
    comp_0 = 300.0        # Operações compromissadas
    pl_0 = 50.0
    assert math.isclose(res_int_0 + tit_dom_0, base_mon_0 + comp_0 + pl_0, rel_tol=1e-12)

    # Venda à vista de US$ 4 bilhões (= R$ 20 bilhões)
    venda_usd = 4.0
    venda_brl = venda_usd * e0
    assert math.isclose(venda_brl, 20.0, rel_tol=1e-12)

    # Passo 1: Não esterilizada
    res_int_1 = res_int_0 - venda_brl
    base_mon_1 = base_mon_0 - venda_brl
    assert math.isclose(res_int_1, 280.0, rel_tol=1e-12)
    assert math.isclose(base_mon_1, 130.0, rel_tol=1e-12)
    assert math.isclose(res_int_1 + tit_dom_0, base_mon_1 + comp_0 + pl_0, rel_tol=1e-12)

    # Passo 2: Esterilizada (BC reduz compromissadas em R$ 20 bi para devolver R$ 20 bi à base)
    comp_2 = comp_0 - venda_brl
    base_mon_2 = base_mon_1 + venda_brl
    assert math.isclose(comp_2, 280.0, rel_tol=1e-12)
    assert math.isclose(base_mon_2, 150.0, rel_tol=1e-12)
    assert math.isclose(res_int_1 + tit_dom_0, base_mon_2 + comp_2 + pl_0, rel_tol=1e-12)

    # Passo 3 (faded): Swap cambial tradicional de US$ 4 bi com alta do dólar de 5.00 para 5.25
    e1 = 5.25
    ajuste_swap_brl = venda_usd * (e1 - e0)
    ganho_reservas_brl = (res_int_0 / e0) * (e1 - e0)
    assert math.isclose(ajuste_swap_brl, 1.0, rel_tol=1e-12)
    assert math.isclose(ganho_reservas_brl, 15.0, rel_tol=1e-12)
    return {
        "res_int_1": res_int_1,
        "base_mon_1": base_mon_1,
        "comp_2": comp_2,
        "ajuste_swap_brl": ajuste_swap_brl,
        "ganho_reservas_brl": ganho_reservas_brl,
    }


def ex_19_01_warmup_triffin():
    """Exercício 19.1 (warmup): Aritmética do Dilema de Triffin em Bretton Woods."""
    preco_ouro = 35.0      # US$ 35 por onça troy
    ouro_oncas = 300e6     # 300 milhões de onças troy
    valor_ouro_usd = ouro_oncas * preco_ouro / 1e9  # em US$ bilhões
    assert math.isclose(valor_ouro_usd, 10.5, rel_tol=1e-12)

    passivos_1955 = 10.0   # US$ 10 bilhões
    passivos_1971 = 35.0   # US$ 35 bilhões
    cobertura_1955 = valor_ouro_usd / passivos_1955
    cobertura_1971 = valor_ouro_usd / passivos_1971
    preco_ouro_sombra = (passivos_1971 * 1e9) / ouro_oncas

    assert math.isclose(cobertura_1955, 1.05, rel_tol=1e-12)
    assert math.isclose(cobertura_1971, 0.30, rel_tol=1e-12)
    assert math.isclose(preco_ouro_sombra, 116.66666666666667, rel_tol=1e-10)
    return valor_ouro_usd, cobertura_1955, cobertura_1971, preco_ouro_sombra


def ex_19_02_fading_dcp_15pct():
    """Exercício 19.2 (fading): Depreciação de 15% sob PCP vs. DCP (eta_X = 1.0, eta_M = 0.6)."""
    e_ratio = 1.15  # +15%
    eta_X = 1.0
    eta_M = 0.6
    Q_X0 = 100.0
    Q_M0 = 100.0

    # PCP
    P_X1_usd_pcp = 1.0 / e_ratio
    Q_X1_pcp = Q_X0 * (e_ratio ** eta_X)
    val_X1_usd_pcp = P_X1_usd_pcp * Q_X1_pcp  # Com eta_X = 1, valor em dólar é exatamente 100!
    Q_M1_pcp = Q_M0 * (e_ratio ** (-eta_M))
    tb_pcp = val_X1_usd_pcp - Q_M1_pcp

    assert math.isclose(Q_X1_pcp, 115.0, rel_tol=1e-12)
    assert math.isclose(val_X1_usd_pcp, 100.0, rel_tol=1e-12)
    assert math.isclose(Q_M1_pcp, 91.95625920471774, rel_tol=1e-10)
    assert math.isclose(tb_pcp, 8.043740795282261, rel_tol=1e-10)

    # DCP
    Q_X1_dcp = 100.0
    val_X1_usd_dcp = 100.0
    Q_M1_dcp = Q_M1_pcp
    tb_dcp = val_X1_usd_dcp - Q_M1_dcp
    assert math.isclose(tb_dcp, tb_pcp, rel_tol=1e-12)
    # Notável: com eta_X = 1,0, o saldo comercial EM DÓLARES é idêntico nos dois regimes (+8,04 bi),
    # mas o PIB real / volume exportado sobe +15% sob PCP e 0% sob DCP!
    return Q_X1_pcp, Q_M1_pcp, tb_pcp, Q_X1_dcp, tb_dcp


def ex_19_05_interleaved_esterilizacao_custo():
    """Exercício 19.5 (interleaved cap02+cap16+cap18+cap19): Compra esterilizada e resultado financeiro."""
    compra_usd = 10.0  # US$ 10 bi
    e0 = 5.00
    compra_brl = compra_usd * e0  # R$ 50 bi
    i_dom = 0.10
    i_star = 0.04

    # Balanço: Reservas Internacionais +R$ 50 bi; para esterilizar, Compromissadas +R$ 50 bi; Base Monetária = 0.
    # Custo de juros em 1 ano (cenário câmbio estável e1 = 5.00):
    custo_passivo_brl = compra_brl * i_dom  # R$ 5,0 bi
    receita_ativo_usd = compra_usd * i_star  # US$ 0,4 bi
    receita_ativo_brl_estavel = receita_ativo_usd * e0  # R$ 2,0 bi
    resultado_estavel_brl = receita_ativo_brl_estavel - custo_passivo_brl  # -R$ 3,0 bi

    assert math.isclose(custo_passivo_brl, 5.0, rel_tol=1e-12)
    assert math.isclose(receita_ativo_brl_estavel, 2.0, rel_tol=1e-12)
    assert math.isclose(resultado_estavel_brl, -3.0, rel_tol=1e-12)

    # Qual depreciação cambial anual (e1) zera exatamente o resultado patrimonial total do BC?
    # Valor final do ativo em reais: compra_usd * (1 + i_star) * e1
    # Valor final do passivo em reais: compra_brl * (1 + i_dom)
    # Igualando: e1_empate = e0 * (1 + i_dom) / (1 + i_star)  (exatamente a paridade UIP/CIP sem prêmio de risco!)
    e1_empate = e0 * (1.0 + i_dom) / (1.0 + i_star)
    dep_empate = (e1_empate - e0) / e0
    assert math.isclose(e1_empate, 5.288461538461538, rel_tol=1e-10)
    assert math.isclose(dep_empate, 0.05769230769230771, rel_tol=1e-10)

    # Conferência direta em e1_empate:
    ativo_final = compra_usd * (1.0 + i_star) * e1_empate
    passivo_final = compra_brl * (1.0 + i_dom)
    assert math.isclose(ativo_final, passivo_final, rel_tol=1e-12)
    return resultado_estavel_brl, e1_empate, dep_empate


if __name__ == "__main__":
    r1 = ex_19_1_dcp_vs_pcp()
    r2 = ex_19_2_balanco_intervencao()
    e1 = ex_19_01_warmup_triffin()
    e2 = ex_19_02_fading_dcp_15pct()
    e5 = ex_19_05_interleaved_esterilizacao_custo()
    print("cap19_verify.py: todos os asserts passaram com sucesso.")
    print("  Ex 19.1: PCP TB =", round(r1["tb1_usd_pcp"], 2), "Q_X =", round(r1["Q_X1_pcp"], 2), "| DCP TB =", round(r1["tb1_usd_dcp"], 2), "Q_X =", r1["Q_X1_dcp"])
    print("  Ex 19.2: Res1 =", r2["res_int_1"], "Swap ajuste =", r2["ajuste_swap_brl"], "Ganho reservas =", r2["ganho_reservas_brl"])
    print("  Ex 19.01: Ouro =", e1[0], "bi; Cobertura 1971 =", round(e1[2] * 100, 1), "%; Preço sombra =", round(e1[3], 2))
    print("  Ex 19.05: Resultado estável =", e5[0], "bi; e1_empate =", round(e5[1], 4), "(+", round(e5[2] * 100, 2), "%)")
