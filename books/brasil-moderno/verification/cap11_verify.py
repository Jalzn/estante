"""Verificação computacional dos cálculos do Capítulo 11 (cap11.yaml).

Compatível com Python 3.9+ e NumPy 2.0+.
Valida os cenários estilizados do Choque de Volcker (LIBOR flutuante),
da estatização da dívida externa, do problema da transferência fiscal-cambial
e da interação entre II PND e choque externo (1979-1984).
"""

from typing import Dict
import numpy as np


def ex_11_1() -> Dict[str, float]:
    """Exemplo trabalhado 11.1: Choque da LIBOR e problema da transferência interna."""
    # Parâmetros estilizados calibrados às ordens de grandeza de 1979-1984
    pib_usd_bi = 240.0
    divida_ext_usd_bi = 80.0
    frac_flutuante = 0.75
    frac_fixa = 1.0 - frac_flutuante

    taxa_fixa = 0.08          # 8,0% a.a.
    taxa_flut_antes = 0.09    # 9,0% a.a. (pré-Volcker: LIBOR + spread)
    taxa_flut_depois = 0.17   # 17,0% a.a. (choque de Volcker: LIBOR + spread)

    div_flut = divida_ext_usd_bi * frac_flutuante  # US$ 60 bi
    div_fixa = divida_ext_usd_bi * frac_fixa       # US$ 20 bi

    juros_antes = div_fixa * taxa_fixa + div_flut * taxa_flut_antes
    juros_depois = div_fixa * taxa_fixa + div_flut * taxa_flut_depois
    aumento_juros = juros_depois - juros_antes
    juros_depois_pct_pib = 100.0 * juros_depois / pib_usd_bi

    assert np.isclose(div_flut, 60.0)
    assert np.isclose(div_fixa, 20.0)
    assert np.isclose(juros_antes, 7.0)
    assert np.isclose(juros_depois, 11.8)
    assert np.isclose(aumento_juros, 4.8)
    assert np.isclose(juros_depois_pct_pib, 4.9166666667, rtol=1e-6)

    # Problema da transferência interna (pós-parada súbita, rolagem líquida = 1,0 bi)
    frac_divida_publica = 0.80
    rolagem_liq_publica = 1.0  # US$ bi (parada súbita comprime crédito novo)
    juros_publicos = juros_depois * frac_divida_publica  # US$ 9,44 bi
    transferencia_ext_pub_bi = juros_publicos - rolagem_liq_publica  # US$ 8,44 bi
    transferencia_ext_pub_pib = 100.0 * transferencia_ext_pub_bi / pib_usd_bi

    # Passo faded: necessidade de financiamento interno do setor público (% do PIB)
    # Considere superávit comercial privado suficiente (4,5% do PIB = US$ 10,8 bi),
    # resultado primário doméstico (T - G) = +0,5% do PIB e juros internos = 2,0% do PIB.
    superavit_comercial_pib = 4.5
    superavit_primario_dom_pib = 0.5
    juros_internos_pib = 2.0
    # NFSP financiada por dívida interna + base monetária:
    # (G - T) + juros_internos + transferencia_ext_pub
    nfsp_pib = -superavit_primario_dom_pib + juros_internos_pib + transferencia_ext_pub_pib

    assert np.isclose(juros_publicos, 9.44)
    assert np.isclose(transferencia_ext_pub_bi, 8.44)
    assert np.isclose(transferencia_ext_pub_pib, 3.5166666667, rtol=1e-6)
    assert np.isclose(nfsp_pib, 5.0166666667, rtol=1e-6)
    assert np.isclose(superavit_comercial_pib * pib_usd_bi / 100.0, 10.8)

    return {
        "juros_antes": juros_antes,
        "juros_depois": juros_depois,
        "aumento_juros": aumento_juros,
        "juros_depois_pct_pib": juros_depois_pct_pib,
        "juros_publicos": juros_publicos,
        "transferencia_ext_pub_bi": transferencia_ext_pub_bi,
        "transferencia_ext_pub_pib": transferencia_ext_pub_pib,
        "nfsp_pib": nfsp_pib,
    }


def ex_11_2() -> Dict[str, float]:
    """Exercício 1 (warmup): Sensibilidade da conta de juros à parcela flutuante."""
    divida = 60.0  # US$ bi
    exportacoes = 20.0  # US$ bi
    taxa_fixa = 0.08
    taxa_flut_0 = 0.085
    taxa_flut_1 = 0.165  # alta de 8 pontos percentuais

    # Cenário A: 20% flutuante; Cenário B: 70% flutuante
    def calc_juros(frac_flut: float, t_flut: float) -> float:
        return divida * ((1.0 - frac_flut) * taxa_fixa + frac_flut * t_flut)

    j_a0 = calc_juros(0.20, taxa_flut_0)
    j_a1 = calc_juros(0.20, taxa_flut_1)
    delta_a = j_a1 - j_a0

    j_b0 = calc_juros(0.70, taxa_flut_0)
    j_b1 = calc_juros(0.70, taxa_flut_1)
    delta_b = j_b1 - j_b0

    juros_exp_b0 = 100.0 * j_b0 / exportacoes
    juros_exp_b1 = 100.0 * j_b1 / exportacoes

    assert np.isclose(j_a0, 4.86)
    assert np.isclose(j_a1, 5.82)
    assert np.isclose(delta_a, 0.96)
    assert np.isclose(j_b0, 5.01)
    assert np.isclose(j_b1, 8.37)
    assert np.isclose(delta_b, 3.36)
    assert np.isclose(juros_exp_b0, 25.05)
    assert np.isclose(juros_exp_b1, 41.85)

    return {
        "j_a0": j_a0,
        "j_a1": j_a1,
        "delta_a": delta_a,
        "j_b0": j_b0,
        "j_b1": j_b1,
        "delta_b": delta_b,
        "juros_exp_b0": juros_exp_b0,
        "juros_exp_b1": juros_exp_b1,
    }


def ex_11_3() -> Dict[str, float]:
    """Exercício 2 (fading): Custo fiscal da estatização da dívida sob maxidesvalorização."""
    # Dívida externa privada depositada no BCB (Res. 432 / Circ. 230): US$ 15 bilhões
    div_depositada_usd = 15.0  # US$ bi
    # Antes da maxidesvalorização de 30% real (câmbio real indexado e0 = 1,00 -> e1 = 1,30)
    # Em unidades de PIB real (PIB = 250 US$ bi equivalentes ao câmbio inicial)
    pib_real = 250.0
    e0 = 1.00
    e1 = 1.30

    passivo_antes_pib = 100.0 * (div_depositada_usd * e0) / pib_real
    passivo_depois_pib = 100.0 * (div_depositada_usd * e1) / pib_real
    perda_patrimonial_pib = passivo_depois_pib - passivo_antes_pib

    # Efeito sobre juros anuais em % do PIB a uma taxa externa de 14% a.a.
    r_ext = 0.14
    juros_antes_pib = passivo_antes_pib * r_ext
    juros_depois_pib = passivo_depois_pib * r_ext
    aumento_juros_pib = juros_depois_pib - juros_antes_pib

    assert np.isclose(passivo_antes_pib, 6.00)
    assert np.isclose(passivo_depois_pib, 7.80)
    assert np.isclose(perda_patrimonial_pib, 1.80)
    assert np.isclose(juros_antes_pib, 0.84)
    assert np.isclose(juros_depois_pib, 1.092)
    assert np.isclose(aumento_juros_pib, 0.252)

    return {
        "passivo_antes_pib": passivo_antes_pib,
        "passivo_depois_pib": passivo_depois_pib,
        "perda_patrimonial_pib": perda_patrimonial_pib,
        "juros_antes_pib": juros_antes_pib,
        "juros_depois_pib": juros_depois_pib,
        "aumento_juros_pib": aumento_juros_pib,
    }


def ex_11_4() -> Dict[str, float]:
    """Exercício 3 (application): Transferência líquida de recursos ao exterior (1983-1984)."""
    # Cenário estilizado próximo ao balanço de pagamentos brasileiro de 1984
    pib = 210.0          # US$ bi
    exportacoes = 27.0   # US$ bi
    importacoes = 13.9   # US$ bi
    servicos_nao_fat = -1.7  # US$ bi (fretes, seguros, viagens)
    juros_liq = -10.2    # US$ bi
    lucros_rem = -0.8    # US$ bi

    saldo_comercial = exportacoes - importacoes
    transf_liq_bens_serv = saldo_comercial + servicos_nao_fat  # envio real de recursos ao exterior
    conta_corrente = transf_liq_bens_serv + juros_liq + lucros_rem

    saldo_com_pib = 100.0 * saldo_comercial / pib
    transf_real_pib = 100.0 * transf_liq_bens_serv / pib
    cc_pib = 100.0 * conta_corrente / pib

    assert np.isclose(saldo_comercial, 13.1)
    assert np.isclose(transf_liq_bens_serv, 11.4)
    assert np.isclose(conta_corrente, 0.4)
    assert np.isclose(saldo_com_pib, 6.2380952381, rtol=1e-6)
    assert np.isclose(transf_real_pib, 5.4285714286, rtol=1e-6)
    assert np.isclose(cc_pib, 0.1904761905, rtol=1e-6)

    return {
        "saldo_comercial": saldo_comercial,
        "transf_liq_bens_serv": transf_liq_bens_serv,
        "conta_corrente": conta_corrente,
        "saldo_com_pib": saldo_com_pib,
        "transf_real_pib": transf_real_pib,
        "cc_pib": cc_pib,
    }


def ex_11_5() -> Dict[str, float]:
    """Exercício 5 (interleaved cap10 + cap11): Balanço estilizado do II PND sob o choque de Volcker."""
    # Dívida adicional atribuída ao ciclo de investimentos externos: US$ 35 bi (80% flutuante)
    div_adicional = 35.0
    frac_flut = 0.80
    delta_juros = 0.08  # +8 p.p. na LIBOR (choque Volcker)

    # Ganho comercial anual atribuído à maturação dos projetos de insumos básicos/energia
    ganho_comercial_anual = 4.5  # US$ bi/ano
    # Custo de juros esperado originalmente (a 8,5% a.a.) vs. custo pós-Volcker (16,5% na parcela flutuante)
    juros_esperado = div_adicional * 0.085
    sobrepeso_volcker = div_adicional * frac_flut * delta_juros
    juros_efetivo = juros_esperado + sobrepeso_volcker

    saldo_liq_sem_choque = ganho_comercial_anual - juros_esperado
    saldo_liq_com_choque = ganho_comercial_anual - juros_efetivo

    assert np.isclose(juros_esperado, 2.975)
    assert np.isclose(sobrepeso_volcker, 2.24)
    assert np.isclose(juros_efetivo, 5.215)
    assert np.isclose(saldo_liq_sem_choque, 1.525)
    assert np.isclose(saldo_liq_com_choque, -0.715)

    return {
        "juros_esperado": juros_esperado,
        "sobrepeso_volcker": sobrepeso_volcker,
        "juros_efetivo": juros_efetivo,
        "saldo_liq_sem_choque": saldo_liq_sem_choque,
        "saldo_liq_com_choque": saldo_liq_com_choque,
    }


def main() -> None:
    r1 = ex_11_1()
    r2 = ex_11_2()
    r3 = ex_11_3()
    r4 = ex_11_4()
    r5 = ex_11_5()
    print("[cap11_verify] OK - ex_11_1:", {k: round(v, 4) for k, v in r1.items()})
    print("[cap11_verify] OK - ex_11_2:", {k: round(v, 4) for k, v in r2.items()})
    print("[cap11_verify] OK - ex_11_3:", {k: round(v, 4) for k, v in r3.items()})
    print("[cap11_verify] OK - ex_11_4:", {k: round(v, 4) for k, v in r4.items()})
    print("[cap11_verify] OK - ex_11_5:", {k: round(v, 4) for k, v in r5.items()})


if __name__ == "__main__":
    main()
