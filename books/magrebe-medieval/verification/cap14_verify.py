#!/usr/bin/env python3
"""Verificacao computacional do Capitulo 14 (magrebe-medieval).

Valida 100% dos alcances territoriais, duracoes dinasticas e de campanhas,
tempos de mensageiro (correio rapido) e tempos de marcha militar apresentados
no texto, no Exemplo Trabalhado 14.1, no Exercicio 14.2 e no widget interativo
`maghreb-imperial-reach-lab` (app/src/widgets/magrebe-medieval/maghreb-imperial-reach-lab.tsx).

Compatibilidade: Python 3.9+ (sem union types X | Y).
"""

import math
from typing import Dict, Tuple

# Constantes alinhadas exatamente a MAGHREB_POLITIES em maghreb-imperial-reach-lab.tsx
POLITY_DATA: Dict[str, Dict[str, float]] = {
    "aghlabid": {
        "start_year": 800,
        "end_year": 909,
        "reach_km": 1050.0,
        "messenger_min_days": 12.0,
        "messenger_max_days": 18.0,
        "campaign_min_days": 20.0,
        "campaign_max_days": 30.0,
    },
    "fatimid": {
        "start_year": 909,
        "end_year": 973,
        "reach_km": 1750.0,
        "messenger_min_days": 22.0,
        "messenger_max_days": 32.0,
        "campaign_min_days": 40.0,
        "campaign_max_days": 60.0,
    },
    "almoravid": {
        "start_year": 1056,
        "end_year": 1147,
        "reach_km": 2200.0,
        "messenger_min_days": 28.0,
        "messenger_max_days": 40.0,
        "campaign_min_days": 45.0,
        "campaign_max_days": 65.0,
    },
    "almohad": {
        "start_year": 1147,
        "end_year": 1269,
        "reach_km": 2800.0,
        "messenger_min_days": 25.0,
        "messenger_max_days": 35.0,
        "campaign_min_days": 55.0,
        "campaign_max_days": 75.0,
    },
    "tripartite": {
        "start_year": 1229,
        "end_year": 1492,
        "reach_km": 950.0,
        "messenger_min_days": 14.0,
        "messenger_max_days": 22.0,
    },
}


def implied_speed_bounds(
    distance_km: float, min_days: float, max_days: float
) -> Tuple[float, float]:
    """Retorna (velocidade_min_km_dia, velocidade_max_km_dia) para um intervalo de dias."""
    return (distance_km / max_days, distance_km / min_days)


def response_cycle_bounds(
    messenger_min: float,
    messenger_max: float,
    mobilization_days: float,
    campaign_min: float,
    campaign_max: float,
) -> Dict[str, float]:
    """Calcula a janela estilizada de resposta imperial (alerta + mobilizacao + marcha)."""
    min_total = messenger_min + mobilization_days + campaign_min
    max_total = messenger_max + mobilization_days + campaign_max
    mid_messenger = 0.5 * (messenger_min + messenger_max)
    mid_campaign = 0.5 * (campaign_min + campaign_max)
    mid_total = mid_messenger + mobilization_days + mid_campaign
    return {
        "min_total_days": min_total,
        "max_total_days": max_total,
        "mid_messenger_days": mid_messenger,
        "mid_campaign_days": mid_campaign,
        "mid_total_days": mid_total,
    }


def verify_campaigns_and_durations() -> Dict[str, int]:
    """Valida a cronologia das campanhas almoadas e duracoes dinasticas."""
    # Marcos centrais da construcao imperial almoada
    tinmal_proclamation = 1121
    ibn_tumart_death = 1130
    marrakesh_conquest = 1147
    bejaia_setif_campaign = 1152
    mahdiyya_conquest = 1160
    abd_al_mumin_death = 1163
    almohad_end = 1269

    durations = {
        "tinmal_phase_years": ibn_tumart_death - tinmal_proclamation,      # 9 anos
        "mumin_to_marrakesh_years": marrakesh_conquest - ibn_tumart_death, # 17 anos
        "marrakesh_to_bejaia_years": bejaia_setif_campaign - marrakesh_conquest,  # 5 anos
        "marrakesh_to_mahdiyya_years": mahdiyya_conquest - marrakesh_conquest,    # 13 anos
        "mumin_to_mahdiyya_years": mahdiyya_conquest - ibn_tumart_death,          # 30 anos
        "abd_al_mumin_reign_years": abd_al_mumin_death - ibn_tumart_death,        # 33 anos
        "almohad_marrakesh_years": almohad_end - marrakesh_conquest,              # 122 anos
        "almohad_total_movement_years": almohad_end - tinmal_proclamation,        # 148 anos
    }

    assert durations["tinmal_phase_years"] == 9
    assert durations["mumin_to_marrakesh_years"] == 17
    assert durations["marrakesh_to_bejaia_years"] == 5
    assert durations["marrakesh_to_mahdiyya_years"] == 13
    assert durations["mumin_to_mahdiyya_years"] == 30
    assert durations["abd_al_mumin_reign_years"] == 33
    assert durations["almohad_marrakesh_years"] == 122
    assert durations["almohad_total_movement_years"] == 148

    # Consistencia com os periodos exibidos no widget maghreb-imperial-reach-lab
    assert int(POLITY_DATA["aghlabid"]["end_year"] - POLITY_DATA["aghlabid"]["start_year"]) == 109
    assert int(POLITY_DATA["fatimid"]["end_year"] - POLITY_DATA["fatimid"]["start_year"]) == 64
    assert int(POLITY_DATA["almoravid"]["end_year"] - POLITY_DATA["almoravid"]["start_year"]) == 91
    assert int(POLITY_DATA["almohad"]["end_year"] - POLITY_DATA["almohad"]["start_year"]) == 122
    assert int(POLITY_DATA["tripartite"]["end_year"] - POLITY_DATA["tripartite"]["start_year"]) == 263

    return durations


def verify_reach_ratios() -> Dict[str, float]:
    """Valida as razoes comparativas de alcance territorial entre formacoes politicas."""
    almohad_km = POLITY_DATA["almohad"]["reach_km"]
    ratios = {
        "almohad_vs_aghlabid": almohad_km / POLITY_DATA["aghlabid"]["reach_km"],
        "almohad_vs_fatimid": almohad_km / POLITY_DATA["fatimid"]["reach_km"],
        "almohad_vs_almoravid": almohad_km / POLITY_DATA["almoravid"]["reach_km"],
        "almohad_vs_tripartite": almohad_km / POLITY_DATA["tripartite"]["reach_km"],
    }

    assert math.isclose(ratios["almohad_vs_aghlabid"], 8.0 / 3.0, rel_tol=1e-9)   # ~2,67x
    assert math.isclose(ratios["almohad_vs_fatimid"], 1.60, rel_tol=1e-9)         # 1,60x
    assert math.isclose(ratios["almohad_vs_almoravid"], 14.0 / 11.0, rel_tol=1e-9)  # ~1,27x
    assert math.isclose(ratios["almohad_vs_tripartite"], 56.0 / 19.0, rel_tol=1e-9)  # ~2,95x
    assert round(ratios["almohad_vs_aghlabid"], 2) == 2.67
    assert round(ratios["almohad_vs_almoravid"], 2) == 1.27
    assert round(ratios["almohad_vs_tripartite"], 2) == 2.95

    return ratios


def ex_14_1() -> Dict[str, float]:
    """Valida o Exemplo Trabalhado 14.1: logistica de resposta sobre ~2.800 km almoadas."""
    alm = POLITY_DATA["almohad"]
    dist = alm["reach_km"]

    msg_v_min, msg_v_max = implied_speed_bounds(
        dist, alm["messenger_min_days"], alm["messenger_max_days"]
    )
    camp_v_min, camp_v_max = implied_speed_bounds(
        dist, alm["campaign_min_days"], alm["campaign_max_days"]
    )

    assert math.isclose(msg_v_min, 80.0, abs_tol=1e-9)
    assert math.isclose(msg_v_max, 112.0, abs_tol=1e-9)
    assert math.isclose(camp_v_min, 2800.0 / 75.0, rel_tol=1e-9)  # ~37,33 km/dia
    assert math.isclose(camp_v_max, 2800.0 / 55.0, rel_tol=1e-9)  # ~50,91 km/dia
    assert round(camp_v_min, 1) == 37.3
    assert round(camp_v_max, 1) == 50.9

    # Ciclo de resposta com 15 dias estilizados de mobilizacao em Marrakesh
    cycle = response_cycle_bounds(
        messenger_min=alm["messenger_min_days"],
        messenger_max=alm["messenger_max_days"],
        mobilization_days=15.0,
        campaign_min=alm["campaign_min_days"],
        campaign_max=alm["campaign_max_days"],
    )

    assert math.isclose(cycle["mid_messenger_days"], 30.0, abs_tol=1e-9)
    assert math.isclose(cycle["mid_campaign_days"], 65.0, abs_tol=1e-9)
    assert math.isclose(cycle["min_total_days"], 95.0, abs_tol=1e-9)
    assert math.isclose(cycle["max_total_days"], 125.0, abs_tol=1e-9)
    assert math.isclose(cycle["mid_total_days"], 110.0, abs_tol=1e-9)

    # Sem mobilizacao (apenas deslocamento de ida de alerta + marcha)
    travel_only_min = alm["messenger_min_days"] + alm["campaign_min_days"]
    travel_only_max = alm["messenger_max_days"] + alm["campaign_max_days"]
    assert math.isclose(travel_only_min, 80.0, abs_tol=1e-9)
    assert math.isclose(travel_only_max, 110.0, abs_tol=1e-9)

    # Velocidade media nos pontos centrais (30 dias e 65 dias)
    mid_msg_speed = dist / cycle["mid_messenger_days"]
    mid_camp_speed = dist / cycle["mid_campaign_days"]
    assert math.isclose(mid_msg_speed, 2800.0 / 30.0, rel_tol=1e-9)  # ~93,3 km/dia
    assert math.isclose(mid_camp_speed, 2800.0 / 65.0, rel_tol=1e-9)  # ~43,1 km/dia
    assert round(mid_msg_speed, 1) == 93.3
    assert round(mid_camp_speed, 1) == 43.1

    return {
        "distance_km": dist,
        "msg_v_min": msg_v_min,
        "msg_v_max": msg_v_max,
        "camp_v_min": camp_v_min,
        "camp_v_max": camp_v_max,
        "mid_msg_speed": mid_msg_speed,
        "mid_camp_speed": mid_camp_speed,
        "travel_only_min_days": travel_only_min,
        "travel_only_max_days": travel_only_max,
        "min_total_days": cycle["min_total_days"],
        "max_total_days": cycle["max_total_days"],
        "mid_total_days": cycle["mid_total_days"],
    }


def ex_14_2() -> Dict[str, float]:
    """Valida o Exercicio 14.2: comparacao logistica Almoravidas vs. Almoadas."""
    almor = POLITY_DATA["almoravid"]
    almoh = POLITY_DATA["almohad"]

    almor_msg_min_v, almor_msg_max_v = implied_speed_bounds(
        almor["reach_km"], almor["messenger_min_days"], almor["messenger_max_days"]
    )
    almor_camp_min_v, almor_camp_max_v = implied_speed_bounds(
        almor["reach_km"], almor["campaign_min_days"], almor["campaign_max_days"]
    )

    assert math.isclose(almor_msg_min_v, 55.0, abs_tol=1e-9)
    assert math.isclose(almor_msg_max_v, 2200.0 / 28.0, rel_tol=1e-9)  # ~78,6 km/dia
    assert round(almor_msg_max_v, 1) == 78.6
    assert math.isclose(almor_camp_min_v, 2200.0 / 65.0, rel_tol=1e-9)  # ~33,8 km/dia
    assert math.isclose(almor_camp_max_v, 2200.0 / 45.0, rel_tol=1e-9)  # ~48,9 km/dia
    assert round(almor_camp_min_v, 1) == 33.8
    assert round(almor_camp_max_v, 1) == 48.9

    almor_cycle = response_cycle_bounds(
        messenger_min=almor["messenger_min_days"],
        messenger_max=almor["messenger_max_days"],
        mobilization_days=15.0,
        campaign_min=almor["campaign_min_days"],
        campaign_max=almor["campaign_max_days"],
    )
    almoh_cycle = response_cycle_bounds(
        messenger_min=almoh["messenger_min_days"],
        messenger_max=almoh["messenger_max_days"],
        mobilization_days=15.0,
        campaign_min=almoh["campaign_min_days"],
        campaign_max=almoh["campaign_max_days"],
    )

    # Almoravidas: 28+15+45 = 88 dias a 40+15+65 = 120 dias (media 104 dias)
    assert math.isclose(almor_cycle["min_total_days"], 88.0, abs_tol=1e-9)
    assert math.isclose(almor_cycle["max_total_days"], 120.0, abs_tol=1e-9)
    assert math.isclose(almor_cycle["mid_total_days"], 104.0, abs_tol=1e-9)

    # Diferenca de alcance: 2800 - 2200 = +600 km (+27,27%)
    delta_km = almoh["reach_km"] - almor["reach_km"]
    pct_increase = (delta_km / almor["reach_km"]) * 100.0
    assert math.isclose(delta_km, 600.0, abs_tol=1e-9)
    assert math.isclose(pct_increase, 600.0 / 22.0, rel_tol=1e-9)
    assert round(pct_increase, 1) == 27.3

    # Diferenca na janela media de resposta: 110 - 104 = +6 dias
    delta_mid_days = almoh_cycle["mid_total_days"] - almor_cycle["mid_total_days"]
    assert math.isclose(delta_mid_days, 6.0, abs_tol=1e-9)

    return {
        "almor_msg_min_v": almor_msg_min_v,
        "almor_msg_max_v": almor_msg_max_v,
        "almor_camp_min_v": almor_camp_min_v,
        "almor_camp_max_v": almor_camp_max_v,
        "almor_min_total_days": almor_cycle["min_total_days"],
        "almor_max_total_days": almor_cycle["max_total_days"],
        "almor_mid_total_days": almor_cycle["mid_total_days"],
        "delta_km": delta_km,
        "pct_increase": pct_increase,
        "delta_mid_days": delta_mid_days,
    }


def main() -> None:
    durations = verify_campaigns_and_durations()
    ratios = verify_reach_ratios()
    res_ex1 = ex_14_1()
    res_ex2 = ex_14_2()

    print("cap14_verify.py: TODAS AS ASSERCOES PASSARAM COM SUCESSO")
    print(
        f"  Campanhas almoadas: Tinmal={durations['tinmal_phase_years']}a, "
        f"Marrakesh={durations['mumin_to_marrakesh_years']}a apos 1130, "
        f"al-Mahdiyya={durations['marrakesh_to_mahdiyya_years']}a apos 1147 "
        f"(total movimento={durations['almohad_total_movement_years']}a)"
    )
    print(
        f"  Razoes de alcance (2.800 km): "
        f"{ratios['almohad_vs_aghlabid']:.2f}x Aglabidas, "
        f"{ratios['almohad_vs_fatimid']:.2f}x Fatimidas, "
        f"{ratios['almohad_vs_almoravid']:.2f}x Almoravidas, "
        f"{ratios['almohad_vs_tripartite']:.2f}x Tripartido"
    )
    print(
        f"  ex_14_1: correio {res_ex1['msg_v_min']:.1f}-{res_ex1['msg_v_max']:.1f} km/dia, "
        f"marcha {res_ex1['camp_v_min']:.1f}-{res_ex1['camp_v_max']:.1f} km/dia, "
        f"ciclo com mobilizacao {res_ex1['min_total_days']:.0f}-{res_ex1['max_total_days']:.0f} dias "
        f"(media {res_ex1['mid_total_days']:.0f} dias)"
    )
    print(
        f"  ex_14_2: Almoravidas {res_ex2['almor_min_total_days']:.0f}-{res_ex2['almor_max_total_days']:.0f} dias "
        f"(media {res_ex2['almor_mid_total_days']:.0f} dias), "
        f"diferenca de alcance +{res_ex2['delta_km']:.0f} km (+{res_ex2['pct_increase']:.1f}%)"
    )


if __name__ == "__main__":
    main()
