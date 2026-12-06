"""Verificação computacional dos cálculos do Capítulo 05 (cap05.yaml).

Compatível com Python 3.9+ e NumPy 2.0+.
Valida os cenários estilizados de cobertura efetiva da cidadania regulada
(CLT / 1940-1943) e de economia líquida de divisas da siderurgia de base
estatal (CSN — Volta Redonda).
"""

from typing import Dict
import numpy as np


def ex_5_1() -> Dict[str, float]:
    """Exemplo trabalhado 5.1: cobertura da cidadania regulada e divisas do aço."""
    # Parte A: Cobertura estilizada da cidadania regulada (referência Censo 1940)
    forca_trabalho = 14.0  # milhões de trabalhadores
    frac_rural = 0.68
    frac_urbana = 0.32
    cobertura_rural = 0.00
    cobertura_urbana = 0.55

    trab_rural = forca_trabalho * frac_rural
    trab_urbano = forca_trabalho * frac_urbana
    cobertos = trab_rural * cobertura_rural + trab_urbano * cobertura_urbana
    nao_cobertos = forca_trabalho - cobertos
    taxa_cobertura_total = 100.0 * cobertos / forca_trabalho
    taxa_exclusao_total = 100.0 * nao_cobertos / forca_trabalho

    assert np.isclose(trab_rural, 9.52)
    assert np.isclose(trab_urbano, 4.48)
    assert np.isclose(cobertos, 2.464)
    assert np.isclose(nao_cobertos, 11.536)
    assert np.isclose(taxa_cobertura_total, 17.60)
    assert np.isclose(taxa_exclusao_total, 82.40)

    # Parte B: Encadeamento siderúrgico e economia líquida de divisas (estilizado)
    demanda_aco_ton = 300_000.0
    preco_aco_imp = 80.0          # US$ por tonelada
    gasto_divisas_sem_usina = demanda_aco_ton * preco_aco_imp / 1e6  # US$ milhões

    prod_nacional_ton = 210_000.0  # 70% da demanda
    custo_insumos_imp_por_ton = 24.0  # carvão metalúrgico + peças importadas (US$/ton)

    economia_bruta_usd_m = prod_nacional_ton * preco_aco_imp / 1e6
    custo_insumos_usd_m = prod_nacional_ton * custo_insumos_imp_por_ton / 1e6

    # Passo faded: economia líquida de divisas e redução percentual na conta do aço
    economia_liquida_usd_m = economia_bruta_usd_m - custo_insumos_usd_m
    conta_divisas_pos_usd_m = gasto_divisas_sem_usina - economia_liquida_usd_m
    reducao_pct_conta = 100.0 * economia_liquida_usd_m / gasto_divisas_sem_usina
    conteudo_importado_pct = 100.0 * custo_insumos_imp_por_ton / preco_aco_imp

    assert np.isclose(gasto_divisas_sem_usina, 24.00)
    assert np.isclose(economia_bruta_usd_m, 16.80)
    assert np.isclose(custo_insumos_usd_m, 5.04)
    assert np.isclose(economia_liquida_usd_m, 11.76)
    assert np.isclose(conta_divisas_pos_usd_m, 12.24)
    assert np.isclose(reducao_pct_conta, 49.00)
    assert np.isclose(conteudo_importado_pct, 30.00)

    return {
        "trab_rural": trab_rural,
        "trab_urbano": trab_urbano,
        "cobertos": cobertos,
        "taxa_cobertura_total": taxa_cobertura_total,
        "gasto_divisas_sem_usina": gasto_divisas_sem_usina,
        "economia_bruta_usd_m": economia_bruta_usd_m,
        "custo_insumos_usd_m": custo_insumos_usd_m,
        "economia_liquida_usd_m": economia_liquida_usd_m,
        "conta_divisas_pos_usd_m": conta_divisas_pos_usd_m,
        "reducao_pct_conta": reducao_pct_conta,
    }


def ex_5_2() -> Dict[str, float]:
    """Exercício 1 (warmup): cobertura da cidadania regulada com avanço da urbanização."""
    cobertura_urbana = 0.55
    cobertura_rural = 0.00

    u0 = 0.32
    u1 = 0.45
    cob_0 = 100.0 * (u0 * cobertura_urbana + (1.0 - u0) * cobertura_rural)
    cob_1 = 100.0 * (u1 * cobertura_urbana + (1.0 - u1) * cobertura_rural)
    ganho_pp = cob_1 - cob_0

    # Cenário contrafactual: mantendo u0 = 0.32, mas estendendo 30% de formalização ao campo
    cob_rural_ext = 100.0 * (u0 * cobertura_urbana + (1.0 - u0) * 0.30)

    assert np.isclose(cob_0, 17.60)
    assert np.isclose(cob_1, 24.75)
    assert np.isclose(ganho_pp, 7.15)
    assert np.isclose(cob_rural_ext, 38.00)

    return {
        "cob_0": cob_0,
        "cob_1": cob_1,
        "ganho_pp": ganho_pp,
        "cob_rural_ext": cob_rural_ext,
    }


def ex_5_3() -> Dict[str, float]:
    """Exercício 2 (fading): sensibilidade da economia de divisas ao custo de insumos importados."""
    demanda_ton = 300_000.0
    prod_ton = 210_000.0
    preco_aco = 80.0
    gasto_base = demanda_ton * preco_aco / 1e6  # 24,00 US$ milhões

    # Caso de choque no custo do carvão metalúrgico importado: de US$ 24 para US$ 36/ton
    custo_insumo_novo = 36.0
    econ_bruta = prod_ton * preco_aco / 1e6         # 16,80
    custo_insumos_novo = prod_ton * custo_insumo_novo / 1e6  # 7,56
    econ_liquida_nova = econ_bruta - custo_insumos_novo      # 9,24
    reducao_pct_nova = 100.0 * econ_liquida_nova / gasto_base  # 38,50%
    perda_economia = 11.76 - econ_liquida_nova               # 2,52 US$ milhões

    # Limiar crítico de custo importado por tonelada para economia líquida nula
    custo_critico = preco_aco  # US$ 80/ton

    assert np.isclose(econ_bruta, 16.80)
    assert np.isclose(custo_insumos_novo, 7.56)
    assert np.isclose(econ_liquida_nova, 9.24)
    assert np.isclose(reducao_pct_nova, 38.50)
    assert np.isclose(perda_economia, 2.52)
    assert np.isclose(custo_critico, 80.0)

    return {
        "custo_insumos_novo": custo_insumos_novo,
        "econ_liquida_nova": econ_liquida_nova,
        "reducao_pct_nova": reducao_pct_nova,
        "perda_economia": perda_economia,
        "custo_critico": custo_critico,
    }


def main() -> None:
    r1 = ex_5_1()
    r2 = ex_5_2()
    r3 = ex_5_3()
    print("cap05_verify.py: todos os testes passaram com sucesso.")
    print("ex_5_1:", r1)
    print("ex_5_2:", r2)
    print("ex_5_3:", r3)


if __name__ == "__main__":
    main()
