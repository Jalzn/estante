from __future__ import annotations

import json
import os


def verify_value_added_chain() -> None:
    """Seção 1: cadeia do café (valor adicionado vs. faturamento bruto)."""
    farm_sales = 20.0
    roaster_sales = 55.0
    cafe_sales = 100.0

    va_farm = farm_sales - 0.0
    va_roaster = roaster_sales - farm_sales
    va_cafe = cafe_sales - roaster_sales

    assert abs(va_farm - 20.0) < 1e-12
    assert abs(va_roaster - 35.0) < 1e-12
    assert abs(va_cafe - 45.0) < 1e-12

    total_va = va_farm + va_roaster + va_cafe
    gross_sales = farm_sales + roaster_sales + cafe_sales
    assert abs(total_va - cafe_sales) < 1e-12
    assert abs(gross_sales - 175.0) < 1e-12


def verify_worked_pib_real() -> None:
    """Exemplo 1.1 (cap01-ex-pib-real): economia de dois bens, PIB real e deflator."""
    q_rice_1, p_rice_1 = 100.0, 20.0
    q_med_1, p_med_1 = 50.0, 80.0

    q_rice_2, p_rice_2 = 110.0, 24.0
    q_med_2, p_med_2 = 60.0, 88.0

    y_nom_1 = q_rice_1 * p_rice_1 + q_med_1 * p_med_1
    y_real_1 = y_nom_1
    deflator_1 = (y_nom_1 / y_real_1) * 100.0

    y_nom_2 = q_rice_2 * p_rice_2 + q_med_2 * p_med_2
    y_real_2 = q_rice_2 * p_rice_1 + q_med_2 * p_med_1
    deflator_2 = (y_nom_2 / y_real_2) * 100.0

    g_nom = (y_nom_2 - y_nom_1) / y_nom_1
    g_real = (y_real_2 - y_real_1) / y_real_1
    pi_def = (deflator_2 - deflator_1) / deflator_1

    assert abs(y_nom_1 - 6000.0) < 1e-12
    assert abs(deflator_1 - 100.0) < 1e-12
    assert abs(y_nom_2 - 7920.0) < 1e-12
    assert abs(y_real_2 - 7000.0) < 1e-12
    assert abs(g_nom - 0.32) < 1e-12
    assert abs(g_real - (1.0 / 6.0)) < 1e-12
    assert abs(round(g_real * 100.0, 2) - 16.67) < 1e-12
    assert abs(round(deflator_2, 2) - 113.14) < 1e-12
    assert abs(round(pi_def * 100.0, 2) - 13.14) < 1e-12

    # Identidade multiplicativa exata: (1 + g_real)(1 + pi_def) - 1 == g_nom
    recomposed = (1.0 + g_real) * (1.0 + pi_def) - 1.0
    assert abs(recomposed - g_nom) < 1e-12


def verify_ppc_and_chart_ratios() -> None:
    """Seção 3: razões WDI 2023 (mercado vs. PPC), série 1980–2023 e choque cambial."""
    # Dados oficiais World Bank WDI 2023 (correntes)
    bra_mkt_2023 = 10378.0
    usa_mkt_2023 = 82587.0
    bra_ppp_2023 = 21193.0
    usa_ppp_2023 = 82587.0

    share_mkt = (bra_mkt_2023 / usa_mkt_2023) * 100.0
    share_ppp = (bra_ppp_2023 / usa_ppp_2023) * 100.0
    assert abs(round(share_mkt, 1) - 12.6) < 1e-12
    assert abs(round(share_ppp, 1) - 25.7) < 1e-12
    assert share_ppp / share_mkt > 2.0

    # Série do gráfico cap01-chart-pib-comparado (milhares de US$ internacionais constantes de 2021)
    series = {
        "USA": [35.2, 44.4, 55.0, 59.8, 69.1, 74.4],
        "KOR": [6.2, 14.4, 26.4, 39.6, 49.8, 54.0],
        "CHN": [0.8, 1.7, 4.1, 10.5, 18.8, 22.7],
        "BRA": [13.3, 12.6, 14.0, 18.1, 18.0, 19.1],
    }
    bra_growth_pct = ((series["BRA"][-1] - series["BRA"][0]) / series["BRA"][0]) * 100.0
    kor_multiple = series["KOR"][-1] / series["KOR"][0]
    chn_multiple = series["CHN"][-1] / series["CHN"][0]
    kor_to_bra_2023 = series["KOR"][-1] / series["BRA"][-1]

    assert abs(round(bra_growth_pct, 1) - 43.6) < 1e-12
    assert abs(round(kor_multiple, 1) - 8.7) < 1e-12
    assert abs(round(chn_multiple, 1) - 28.4) < 1e-12
    assert abs(round(kor_to_bra_2023, 1) - 2.8) < 1e-12
    # Cruzamentos anotados no gráfico
    assert series["KOR"][0] < series["BRA"][0] and series["KOR"][1] > series["BRA"][1]
    assert series["CHN"][3] < series["BRA"][3] and series["CHN"][4] > series["BRA"][4]

    # Checkpoint 2 (cap01-chk-ppc-cambio): dólar sobe de R$ 4,00 para R$ 5,00 (+25%)
    e0, e1 = 4.0, 5.0
    assert abs((e1 - e0) / e0 - 0.25) < 1e-12
    usd_ratio = (1.0 / e1) / (1.0 / e0)
    usd_drop_pct = (1.0 - usd_ratio) * 100.0
    assert abs(usd_drop_pct - 20.0) < 1e-12


def verify_ex_01() -> float:
    """Ex. 1 (cap01-ex-01): cadeia do pão (valor adicionado e traps)."""
    farm = 120.0
    mill = 290.0
    bakery = 540.0

    va_farm = farm
    va_mill = mill - farm
    va_bakery = bakery - mill
    assert abs(va_farm - 120.0) < 1e-12
    assert abs(va_mill - 170.0) < 1e-12
    assert abs(va_bakery - 250.0) < 1e-12

    gdp_contribution = va_farm + va_mill + va_bakery
    assert abs(gdp_contribution - 540.0) < 1e-12

    # Traps:
    trap_gross_sum = farm + mill + bakery
    trap_missing_farm = va_mill + va_bakery
    trap_bakery_only = va_bakery
    assert abs(trap_gross_sum - 950.0) < 1e-12
    assert abs(trap_missing_farm - 420.0) < 1e-12
    assert abs(trap_bakery_only - 250.0) < 1e-12

    return gdp_contribution


def verify_ex_02() -> float:
    """Ex. 2 (cap01-ex-02): PIB real e crescimento real via deflator."""
    y_nom_2022 = 1000.0
    y_nom_2023 = 1155.0
    def_2022 = 100.0
    def_2023 = 110.0

    y_real_2022 = (y_nom_2022 / def_2022) * 100.0
    y_real_2023 = (y_nom_2023 / def_2023) * 100.0
    assert abs(y_real_2022 - 1000.0) < 1e-12
    assert abs(y_real_2023 - 1050.0) < 1e-12

    g_real_pct = ((y_real_2023 - y_real_2022) / y_real_2022) * 100.0
    g_nom_pct = ((y_nom_2023 - y_nom_2022) / y_nom_2022) * 100.0
    pi_pct = ((def_2023 - def_2022) / def_2022) * 100.0

    assert abs(g_real_pct - 5.0) < 1e-12
    assert abs(g_nom_pct - 15.5) < 1e-12
    assert abs(pi_pct - 10.0) < 1e-12

    # Termo cruzado exato: g_real * pi = 0.05 * 0.10 = 0.005 (0.5 p.p.)
    cross_term_pp = (g_real_pct / 100.0) * (pi_pct / 100.0) * 100.0
    assert abs(cross_term_pp - 0.5) < 1e-12
    assert abs((1.0 + g_real_pct / 100.0) * (1.0 + pi_pct / 100.0) - (1.0 + g_nom_pct / 100.0)) < 1e-12

    # Traps:
    trap_linear_diff = g_nom_pct - pi_pct
    assert abs(trap_linear_diff - 5.5) < 1e-12
    assert abs(g_nom_pct - 15.5) < 1e-12
    assert abs(y_real_2023 - 1050.0) < 1e-12

    return g_real_pct


def verify_ex_03() -> None:
    """Ex. 3 (cap01-ex-03): estática comparativa em Y = C + I + G + X - M."""
    def delta_y(dc: float = 0.0, di: float = 0.0, dg: float = 0.0, dx: float = 0.0, dm: float = 0.0) -> float:
        return dc + di + dg + dx - dm

    # (a) Máquina nacional de R$ 2 mi
    assert abs(delta_y(di=2.0) - 2.0) < 1e-12
    # (b) Máquina importada de R$ 2 mi
    assert abs(delta_y(di=2.0, dm=2.0) - 0.0) < 1e-12
    # (c) Aposentadoria mantida em conta corrente (transferência fora de G)
    assert abs(delta_y(dc=0.0, dg=0.0) - 0.0) < 1e-12
    # (d) Prédio concluído no ano 1 (entra como estoque em I) e vendido no ano 2 (saída de estoque compensada)
    v_building = 50.0
    assert abs(delta_y(di=v_building) - v_building) < 1e-12
    assert abs(delta_y(dc=v_building, di=-v_building) - 0.0) < 1e-12


def verify_ex_04() -> None:
    """Ex. 4 (cap01-ex-04): confere razões empíricas Brasil/EUA em 2023 (mercado vs. PPC)."""
    bra_mkt, usa_mkt = 10378.0, 82587.0
    bra_ppp, usa_ppp = 21193.0, 82587.0
    assert abs(round(bra_mkt / usa_mkt * 100.0, 1) - 12.6) < 1e-12
    assert abs(round(bra_ppp / usa_ppp * 100.0, 1) - 25.7) < 1e-12
    assert (bra_ppp / usa_ppp) > 2.0 * (bra_mkt / usa_mkt)


def validate_env_numeric_checks(computed_by_block_id: dict[str, float]) -> None:
    """Valida todos os numeric_check de cap01.yaml contra ESTANTE_NUMERIC_CHECKS_JSON."""
    raw = os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON")
    if not raw:
        return
    parsed = json.loads(raw)
    checked = 0
    if isinstance(parsed, dict):
        for bid, entry in parsed.items():
            if bid in computed_by_block_id:
                expected = float(entry["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    elif isinstance(parsed, list):
        for item in parsed:
            bid = item.get("blockId") or item.get("id")
            if bid in computed_by_block_id:
                expected = float(item["expected"])
                got = computed_by_block_id[bid]
                assert abs(got - expected) <= 1e-9, f"{bid}: expected {expected}, got {got}"
                checked += 1
    assert checked == len(computed_by_block_id), (
        f"Esperava conferir {len(computed_by_block_id)} numeric_checks, conferiu {checked}"
    )


def main() -> None:
    verify_value_added_chain()
    verify_worked_pib_real()
    verify_ppc_and_chart_ratios()
    ex01_gdp = verify_ex_01()
    ex02_growth = verify_ex_02()
    verify_ex_03()
    verify_ex_04()

    validate_env_numeric_checks({
        "cap01-ex-01": ex01_gdp,
        "cap01-ex-02": ex02_growth,
    })
    print("cap01_verify.py: todas as verificacoes de cap01 passaram com sucesso.")


if __name__ == "__main__":
    main()
