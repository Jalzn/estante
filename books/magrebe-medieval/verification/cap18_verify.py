#!/usr/bin/env python3
"""Verificacao computacional do Capitulo 18 (magrebe-medieval).

Valida o modelo analitico estilizado da alfandega portuaria (diwan al-bahr)
de Bugia (Bejaia) e Tunis sob tratados comerciais (Pisa, Genova, Aragao),
tarifa canonica 'ushr (10%) e intensidade do corso, alem dos calculos do
Exemplo Trabalhado 18.1 e dos exercicios do cap18.yaml.

Compatibilidade: Python 3.9+ (sem union types X | Y).
"""

import math
from typing import Dict, List, Tuple

MITHQAL_GRAMS = 4.25  # Peso classico do dinar/mithqal de ouro (gramas)


def port_customs_revenue(
    tariff_pct: float,
    corsair_intensity: float,
    base_volume: float = 200.0,
    alpha: float = 0.03,
    beta: float = 0.005,
) -> Dict[str, float]:
    """Modelo estilizado de receita alfandegaria portuaria R_alf = (tau/100) * V(tau, c).

    Parametros:
        tariff_pct: aliquota efetiva tau em % (padrao canonico 'ushr = 10%).
        corsair_intensity: indice estilizado de corso / inseguranca maritima c em [0, 100].
        base_volume: volume tributavel potencial V_0 (milhares de dinares/ano).
        alpha: sensibilidade do trafico mercantil a aliquota (por ponto percentual).
        beta: sensibilidade do trafico mercantil ao risco de corso (por ponto de c).
    """
    demand_factor = max(0.0, 1.0 - alpha * tariff_pct - beta * corsair_intensity)
    volume_k_dinars = base_volume * demand_factor
    revenue_k_dinars = (tariff_pct / 100.0) * volume_k_dinars
    gold_equiv_kg = (revenue_k_dinars * 1000.0 * MITHQAL_GRAMS) / 1000.0
    optimal_tariff_pct = max(0.0, (1.0 - beta * corsair_intensity) / (2.0 * alpha))
    max_volume_k_dinars = base_volume * max(
        0.0, 1.0 - alpha * optimal_tariff_pct - beta * corsair_intensity
    )
    max_revenue_k_dinars = (optimal_tariff_pct / 100.0) * max_volume_k_dinars
    return {
        "demand_factor": demand_factor,
        "volume_k_dinars": volume_k_dinars,
        "revenue_k_dinars": revenue_k_dinars,
        "gold_equiv_kg": gold_equiv_kg,
        "optimal_tariff_pct": optimal_tariff_pct,
        "max_revenue_k_dinars": max_revenue_k_dinars,
    }


def ex_18_1_bejaia_customs() -> Dict[str, Dict[str, float]]:
    """Valida o Exemplo Trabalhado 18.1: cenarios fiscais e de corso em Bugia."""
    # Cenario A (baseline, props default do lab): Bugia, tau=10%, c=20
    cenario_a = port_customs_revenue(tariff_pct=10.0, corsair_intensity=20.0)
    assert math.isclose(cenario_a["demand_factor"], 0.60, abs_tol=1e-9)
    assert math.isclose(cenario_a["volume_k_dinars"], 120.0, abs_tol=1e-9)
    assert math.isclose(cenario_a["revenue_k_dinars"], 12.0, abs_tol=1e-9)
    assert math.isclose(cenario_a["gold_equiv_kg"], 51.0, abs_tol=1e-9)
    assert math.isclose(cenario_a["optimal_tariff_pct"], 15.0, abs_tol=1e-9)
    assert math.isclose(cenario_a["max_revenue_k_dinars"], 13.5, abs_tol=1e-9)

    # Cenario B (tratado preferencial pacificado): tau=8%, c=10
    cenario_b = port_customs_revenue(tariff_pct=8.0, corsair_intensity=10.0)
    assert math.isclose(cenario_b["demand_factor"], 0.71, abs_tol=1e-9)
    assert math.isclose(cenario_b["volume_k_dinars"], 142.0, abs_tol=1e-9)
    assert math.isclose(cenario_b["revenue_k_dinars"], 11.36, abs_tol=1e-9)
    assert math.isclose(cenario_b["gold_equiv_kg"], 48.28, abs_tol=1e-9)
    # Volume cresce 18,33% em relacao ao cenario A
    vol_gain_pct = ((cenario_b["volume_k_dinars"] / cenario_a["volume_k_dinars"]) - 1.0) * 100.0
    assert round(vol_gain_pct, 2) == 18.33

    # Cenario C (escalada do corso no seculo XV mantendo tau=10%): tau=10%, c=70
    cenario_c = port_customs_revenue(tariff_pct=10.0, corsair_intensity=70.0)
    assert math.isclose(cenario_c["demand_factor"], 0.35, abs_tol=1e-9)
    assert math.isclose(cenario_c["volume_k_dinars"], 70.0, abs_tol=1e-9)
    assert math.isclose(cenario_c["revenue_k_dinars"], 7.0, abs_tol=1e-9)
    assert math.isclose(cenario_c["gold_equiv_kg"], 29.75, abs_tol=1e-9)
    # Queda de 41,67% na receita em relacao ao cenario A
    rev_drop_pct = (1.0 - (cenario_c["revenue_k_dinars"] / cenario_a["revenue_k_dinars"])) * 100.0
    assert round(rev_drop_pct, 2) == 41.67

    return {"A": cenario_a, "B": cenario_b, "C": cenario_c}


def ex_18_exercise_1_warmup() -> None:
    """Valida Exercicio 1 (warmup): carga mista pisana em Bugia com isencao de metais preciosos."""
    # Navio pisano traz 4.000 dinares em panos de la (tributados a 10% 'ushr)
    # e 1.500 dinares em prata/ouro em barra (isentos para incentivar liquidez e cunhagem)
    cloth_value = 4000.0
    bullion_value = 1500.0
    customs_cloth = 0.10 * cloth_value
    customs_bullion = 0.0 * bullion_value
    total_customs = customs_cloth + customs_bullion
    effective_rate_pct = (total_customs / (cloth_value + bullion_value)) * 100.0

    assert math.isclose(customs_cloth, 400.0, abs_tol=1e-9)
    assert math.isclose(total_customs, 400.0, abs_tol=1e-9)
    assert round(effective_rate_pct, 2) == 7.27


def ex_18_exercise_2_fading() -> None:
    """Valida Exercicio 2 (fading): choque de corso (c=50) e calculo da aliquota otima."""
    # Em Bugia (V0=200, alpha=0.03, beta=0.005) sob corso moderado-alto c=50:
    # 1) Receita com tau = 10%
    res_10 = port_customs_revenue(tariff_pct=10.0, corsair_intensity=50.0)
    assert math.isclose(res_10["demand_factor"], 0.45, abs_tol=1e-9)
    assert math.isclose(res_10["volume_k_dinars"], 90.0, abs_tol=1e-9)
    assert math.isclose(res_10["revenue_k_dinars"], 9.0, abs_tol=1e-9)

    # 2) Aliquota otima tau*(50) = (1 - 0.25) / 0.06 = 12.5%
    assert math.isclose(res_10["optimal_tariff_pct"], 12.5, abs_tol=1e-9)
    res_opt = port_customs_revenue(tariff_pct=12.5, corsair_intensity=50.0)
    assert math.isclose(res_opt["demand_factor"], 0.375, abs_tol=1e-9)
    assert math.isclose(res_opt["volume_k_dinars"], 75.0, abs_tol=1e-9)
    assert math.isclose(res_opt["revenue_k_dinars"], 9.375, abs_tol=1e-9)

    # 3) Tentativa de compensar perdas elevando tarifa para tau = 15%
    res_15 = port_customs_revenue(tariff_pct=15.0, corsair_intensity=50.0)
    assert math.isclose(res_15["demand_factor"], 0.30, abs_tol=1e-9)
    assert math.isclose(res_15["volume_k_dinars"], 60.0, abs_tol=1e-9)
    assert math.isclose(res_15["revenue_k_dinars"], 9.0, abs_tol=1e-9)
    # tau=15% arrecada exatamente o mesmo (9,0 mil dinares) que tau=10%, mas encolhe o volume em 33,33%!
    vol_loss_pct = (1.0 - res_15["volume_k_dinars"] / res_10["volume_k_dinars"]) * 100.0
    assert round(vol_loss_pct, 2) == 33.33


def ex_18_exercise_5_interleaved() -> None:
    """Valida Exercicio 5 (interleaved): comparacao Geniza (cap08) vs. funduq/tratado (cap18)."""
    # Em Bugia com c=20 (paz contratual) vs. c=60 (represalias sem tratado):
    # Verifica-se que reduzir c de 60 para 20 eleva receita em +50% a tau=10%
    r_high_c = port_customs_revenue(tariff_pct=10.0, corsair_intensity=60.0)
    r_low_c = port_customs_revenue(tariff_pct=10.0, corsair_intensity=20.0)
    assert math.isclose(r_high_c["volume_k_dinars"], 80.0, abs_tol=1e-9)
    assert math.isclose(r_high_c["revenue_k_dinars"], 8.0, abs_tol=1e-9)
    assert math.isclose(r_low_c["revenue_k_dinars"], 12.0, abs_tol=1e-9)
    gain_pct = ((r_low_c["revenue_k_dinars"] / r_high_c["revenue_k_dinars"]) - 1.0) * 100.0
    assert math.isclose(gain_pct, 50.0, abs_tol=1e-9)


def verify_all() -> List[Tuple[str, str]]:
    """Executa todas as verificacoes do Capitulo 18."""
    ex_18_1_bejaia_customs()
    ex_18_exercise_1_warmup()
    ex_18_exercise_2_fading()
    ex_18_exercise_5_interleaved()
    return [
        ("ex_18_1_bejaia_customs", "OK (A=12,0k, B=11,36k, C=7,0k dinares)"),
        ("ex_18_exercise_1_warmup", "OK (400 dinares; taxa efetiva 7,27%)"),
        ("ex_18_exercise_2_fading", "OK (tau*=12,5%, Rmax=9,375k; tau=15% perde 33,33% vol)"),
        ("ex_18_exercise_5_interleaved", "OK (pacificacao c: 60->20 eleva receita em +50%)"),
    ]


if __name__ == "__main__":
    results = verify_all()
    for name, status in results:
        print(f"[cap18_verify] {name}: {status}")
    print("cap18_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")
