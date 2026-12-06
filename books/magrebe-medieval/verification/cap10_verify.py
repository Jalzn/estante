#!/usr/bin/env python3
"""Verificacao computacional do Capitulo 10 (magrebe-medieval).

Valida integralmente as duracoes de itinerarios transaarianos do grafico
cap10-chart-itinerarios-saara, o modelo logistico-fiscal de caravanas
(200 dromedarios, sal de Taghaza, ouro aluvial, equivalencia em mithqals/dinares
de 4,25 g e alfandega 'ushr de 10%) e os calculos dos exercicios do cap10.yaml.

Compatibilidade: Python 3.9+ (sem union types X | Y).
"""

import math
from typing import Dict, List, Tuple

MITHQAL_GRAMS = 4.25  # Padrao classico do dinar/mithqal de ouro (gramas)
SALT_SLAB_KG = 45.0   # Peso tipico de uma placa de sal-gema de Taghaza (45-50 kg)


def caravan_simulation(
    num_camels: int,
    gross_load_per_camel_kg: float = 180.0,
    logistics_reserve_share: float = 0.20,
    salt_share: float = 0.55,
    survival_rate: float = 0.95,
    gold_per_100kg_salt_kg: float = 0.40,
    gold_per_100kg_goods_kg: float = 0.60,
    customs_rate: float = 0.10,
) -> Dict[str, float]:
    """Modelo analitico estilizado de uma caravana transaariana (Sijilmasa-Sahel).

    Distingue parametros historicamente atestados (carga util ~150-200 kg,
    mithqal ~4,25 g, tarifa 'ushr ~10%, placas de sal ~45-50 kg) de taxas
    estilizadas de troca usadas para fins didaticos.
    """
    gross_total_kg = num_camels * gross_load_per_camel_kg
    reserve_kg = gross_total_kg * logistics_reserve_share
    merch_kg = gross_total_kg - reserve_kg

    salt_loaded_kg = merch_kg * salt_share
    goods_loaded_kg = merch_kg * (1.0 - salt_share)
    salt_slabs = salt_loaded_kg / SALT_SLAB_KG

    salt_delivered_kg = salt_loaded_kg * survival_rate
    goods_delivered_kg = goods_loaded_kg * survival_rate

    gold_from_salt_kg = (salt_delivered_kg / 100.0) * gold_per_100kg_salt_kg
    gold_from_goods_kg = (goods_delivered_kg / 100.0) * gold_per_100kg_goods_kg
    total_gold_kg = gold_from_salt_kg + gold_from_goods_kg
    total_gold_g = total_gold_kg * 1000.0

    total_dinars = total_gold_g / MITHQAL_GRAMS
    customs_gold_kg = total_gold_kg * customs_rate
    customs_dinars = total_dinars * customs_rate
    net_merchant_gold_kg = total_gold_kg - customs_gold_kg
    net_merchant_dinars = total_dinars - customs_dinars
    return_camels_needed = total_gold_kg / gross_load_per_camel_kg

    return {
        "gross_total_kg": gross_total_kg,
        "reserve_kg": reserve_kg,
        "merch_kg": merch_kg,
        "salt_loaded_kg": salt_loaded_kg,
        "goods_loaded_kg": goods_loaded_kg,
        "salt_slabs": salt_slabs,
        "salt_delivered_kg": salt_delivered_kg,
        "goods_delivered_kg": goods_delivered_kg,
        "gold_from_salt_kg": gold_from_salt_kg,
        "gold_from_goods_kg": gold_from_goods_kg,
        "total_gold_kg": total_gold_kg,
        "total_gold_g": total_gold_g,
        "total_dinars": total_dinars,
        "customs_gold_kg": customs_gold_kg,
        "customs_dinars": customs_dinars,
        "net_merchant_gold_kg": net_merchant_gold_kg,
        "net_merchant_dinars": net_merchant_dinars,
        "return_camels_needed": return_camels_needed,
    }


def verify_itineraries_chart() -> List[Tuple[str, int]]:
    """Valida os segmentos e consistencia do grafico cap10-chart-itinerarios-saara."""
    segments = [
        ("Fez–Sijilmasa", 10),
        ("Sijil.–Taghaza", 25),
        ("Taghaza–Sahel", 30),
        ("Kairouan–Sijil.", 45),
        ("Total (Sij.–Sahel)", 55),
    ]
    by_name = dict(segments)

    # Soma exata dos dois trechos saarianos centrais: 25 + 30 = 55 dias
    assert by_name["Sijil.–Taghaza"] + by_name["Taghaza–Sahel"] == (
        by_name["Total (Sij.–Sahel)"]
    )
    # Percurso completo Fez -> Sijilmasa -> Awdaghust = 65 dias
    assert by_name["Fez–Sijilmasa"] + by_name["Total (Sij.–Sahel)"] == 65
    # Percurso completo Kairouan -> Sijilmasa -> Awdaghust = 100 dias
    assert by_name["Kairouan–Sijil."] + by_name["Total (Sij.–Sahel)"] == 100
    # Distancia aproximada Sijilmasa-Awdaghust (~1.800 km) em 55 dias -> ~32,7 km/dia
    avg_km_per_day = 1800.0 / by_name["Total (Sij.–Sahel)"]
    assert math.isclose(avg_km_per_day, 32.727272727, rel_tol=1e-6)
    return segments


def ex_10_1() -> Dict[str, float]:
    """Valida o Exemplo Trabalhado 10.1 (caravana padrao de 200 dromedarios)."""
    sim = caravan_simulation(
        num_camels=200,
        gross_load_per_camel_kg=180.0,
        logistics_reserve_share=0.20,
        salt_share=0.55,
        survival_rate=0.95,
        gold_per_100kg_salt_kg=0.40,
        gold_per_100kg_goods_kg=0.60,
        customs_rate=0.10,
    )
    assert math.isclose(sim["gross_total_kg"], 36000.0, abs_tol=1e-9)
    assert math.isclose(sim["reserve_kg"], 7200.0, abs_tol=1e-9)
    assert math.isclose(sim["merch_kg"], 28800.0, abs_tol=1e-9)
    assert math.isclose(sim["salt_loaded_kg"], 15840.0, abs_tol=1e-9)
    assert math.isclose(sim["goods_loaded_kg"], 12960.0, abs_tol=1e-9)
    assert math.isclose(sim["salt_slabs"], 352.0, abs_tol=1e-9)
    assert math.isclose(sim["salt_delivered_kg"], 15048.0, abs_tol=1e-9)
    assert math.isclose(sim["goods_delivered_kg"], 12312.0, abs_tol=1e-9)
    assert math.isclose(sim["gold_from_salt_kg"], 60.192, abs_tol=1e-9)
    assert math.isclose(sim["gold_from_goods_kg"], 73.872, abs_tol=1e-9)
    assert math.isclose(sim["total_gold_kg"], 134.064, abs_tol=1e-9)
    assert round(sim["total_dinars"], 2) == 31544.47
    assert math.isclose(sim["customs_gold_kg"], 13.4064, abs_tol=1e-9)
    assert round(sim["customs_dinars"], 2) == 3154.45
    assert math.isclose(sim["net_merchant_gold_kg"], 120.6576, abs_tol=1e-9)
    assert round(sim["net_merchant_dinars"], 2) == 28390.02
    # Assimetria peso/valor: ouro total < capacidade de 1 unico dromedario (180 kg)
    assert sim["return_camels_needed"] < 1.0
    assert math.isclose(sim["return_camels_needed"], 134.064 / 180.0, rel_tol=1e-9)
    assert round(sim["return_camels_needed"], 3) == 0.745
    return sim


def ex_10_exercise_1_warmup() -> None:
    """Valida Exercicio 1 (warmup): conversao de ouro em mithqals e tributo de al-Bakri."""
    # 1 kg de ouro em mithqals de 4,25 g: 1000 / 4.25 = 235.2941...
    dinars_per_kg = 1000.0 / MITHQAL_GRAMS
    assert round(dinars_per_kg, 2) == 235.29

    # Tributo descrito por al-Bakri em Gana: 1 dinar na entrada + 2 na saida por carga de sal
    loads = 120
    ghana_tax_dinars = loads * (1 + 2)
    ghana_tax_grams = ghana_tax_dinars * MITHQAL_GRAMS
    assert ghana_tax_dinars == 360
    assert math.isclose(ghana_tax_grams, 1530.0, abs_tol=1e-9)


def ex_10_exercise_2_fading() -> None:
    """Valida Exercicio 2 (fading): caravana de 500 dromedarios e sensibilidade tarifaria."""
    sim_10 = caravan_simulation(num_camels=500, customs_rate=0.10)
    sim_06 = caravan_simulation(num_camels=500, customs_rate=0.06)

    # Escala linear 2.5x em relacao a 200 dromedarios
    assert math.isclose(sim_10["merch_kg"], 72000.0, abs_tol=1e-9)
    assert math.isclose(sim_10["salt_slabs"], 880.0, abs_tol=1e-9)
    assert math.isclose(sim_10["total_gold_kg"], 335.16, abs_tol=1e-9)
    assert round(sim_10["total_dinars"], 2) == 78861.18
    assert math.isclose(sim_10["customs_gold_kg"], 33.516, abs_tol=1e-9)
    assert round(sim_10["customs_dinars"], 2) == 7886.12

    # Comparacao com tarifa competitiva de 6% em rota alternativa
    assert math.isclose(sim_06["customs_gold_kg"], 20.1096, abs_tol=1e-9)
    assert round(sim_06["customs_dinars"], 2) == 4731.67
    diff_dinars = sim_10["customs_dinars"] - sim_06["customs_dinars"]
    assert round(diff_dinars, 2) == 3154.45


def main() -> None:
    segments = verify_itineraries_chart()
    sim = ex_10_1()
    ex_10_exercise_1_warmup()
    ex_10_exercise_2_fading()

    print("cap10_verify.py: TODAS AS ASSERCOES PASSARAM COM SUCESSO.")
    print("Itinerarios do grafico (dias):")
    for name, days in segments:
        print("  {name}: {days} dias".format(name=name, days=days))
    print(
        "Exemplo 10.1 (200 dromedarios): carga mercantil={merch:.0f} kg, "
        "ouro={gold:.3f} kg ({din:.2f} dinares), alfandega 10%={cust:.2f} dinares.".format(
            merch=sim["merch_kg"],
            gold=sim["total_gold_kg"],
            din=sim["total_dinars"],
            cust=sim["customs_dinars"],
        )
    )


if __name__ == "__main__":
    main()
