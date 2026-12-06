#!/usr/bin/env python3
"""Verificacao computacional dos modelos, exemplos e exercicios do Capitulo 22.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - series_2020_2024: Consistencia das series oficiais IBGE/BCB (PIB, DBGG, IPCA, Gini)
  - ex_22_1: Exemplo 22.1 — Regra da banda do Novo Arcabouco (LC 200/2023) + dinamica da divida (b0=76,1%)
  - ex_22_2: Exercicio 1 (warmup) — Banda da despesa real (70% e gatilho de 50%)
  - ex_22_3: Exercicio 2 (fading) — Tributacao cumulativa vs. IVA dual (CBS/IBS) + cashback focalizado
  - ex_22_4: Exercicio 3 (application) — Decomposicao de r* e simulacao de 5 anos da DBGG
  - ex_22_5: Exercicio 5 (interleaved) — Espaco fiscal, pisos constitucionais e superavit estabilizador
"""

from typing import Dict, List
import numpy as np


def arcabouco_spending_growth(
    delta_r_real: float,
    ratio: float = 0.70,
    floor: float = 0.006,
    ceiling: float = 0.025,
) -> float:
    """Calcula o limite de crescimento real da despesa pela LC n.o 200/2023.

    Parametros (em decimal, ex.: 0.025 = 2,5%):
      delta_r_real: variacao real da receita primaria liquida
      ratio: 0.70 (meta cumprida) ou 0.50 (gatilho de descumprimento da meta)
      floor: piso minimo de crescimento real (0.006 = 0,6%)
      ceiling: teto maximo de crescimento real (0.025 = 2,5%)
    """
    return float(np.clip(ratio * delta_r_real, floor, ceiling))


def simulate_debt_path(
    b0: float,
    r: float,
    g: float,
    s: float,
    years: int,
) -> List[float]:
    """Simula b_t = ((1 + r) / (1 + g)) * b_{t-1} - s (em % do PIB)."""
    path = [float(b0)]
    factor = (1.0 + r) / (1.0 + g)
    for _ in range(years):
        path.append(float(factor * path[-1] - s))
    return path


def stabilizing_primary_balance(b: float, r: float, g: float) -> float:
    """Retorna s* = ((r - g) / (1 + g)) * b (em % do PIB)."""
    return float(((r - g) / (1.0 + g)) * b)


def series_2020_2024() -> Dict[str, float]:
    """Valida variacoes acumuladas das series oficiais IBGE/BCB (2020-2024)."""
    gdp_growth = np.array([-0.033, 0.046, 0.030, 0.032, 0.034], dtype=float)
    cum_gdp_2020_2024 = float(np.prod(1.0 + gdp_growth) - 1.0)
    cum_gdp_2021_2024 = float(np.prod(1.0 + gdp_growth[1:]) - 1.0)

    dbgg = {
        2019: 75.8,
        2020: 87.6,
        2021: 80.3,
        2022: 73.5,
        2023: 74.3,
        2024: 76.1,
    }
    jump_2019_2020 = dbgg[2020] - dbgg[2019]
    drop_2020_2022 = dbgg[2022] - dbgg[2020]
    rise_2022_2024 = dbgg[2024] - dbgg[2022]

    gini = {2019: 0.544, 2020: 0.524, 2021: 0.544, 2024: 0.504}
    gini_drop_2019_2020 = gini[2020] - gini[2019]
    gini_drop_2019_2024 = gini[2024] - gini[2019]

    assert np.isclose(cum_gdp_2020_2024, 0.11172051354848)
    assert np.isclose(cum_gdp_2021_2024, 0.14965926944000008)
    assert np.isclose(jump_2019_2020, 11.8)
    assert np.isclose(drop_2020_2022, -14.1)
    assert np.isclose(rise_2022_2024, 2.6)
    assert np.isclose(gini_drop_2019_2020, -0.020)
    assert np.isclose(gini_drop_2019_2024, -0.040)

    return {
        "cum_gdp_2020_2024_pct": cum_gdp_2020_2024 * 100.0,
        "cum_gdp_2021_2024_pct": cum_gdp_2021_2024 * 100.0,
        "jump_2019_2020_pp": jump_2019_2020,
        "drop_2020_2022_pp": drop_2020_2022,
        "rise_2022_2024_pp": rise_2022_2024,
        "gini_drop_2019_2020": gini_drop_2019_2020,
        "gini_drop_2019_2024": gini_drop_2019_2024,
    }


def ex_22_1() -> Dict[str, float]:
    """Exemplo 22.1: Banda da LC 200/2023 + efeito de r sobre b_t (b0 = 76,1%)."""
    # Passo 1: Tres regimes da banda do Novo Arcabouco Fiscal
    g_low = arcabouco_spending_growth(0.005)   # 0,70 * 0,5% = 0,35% -> piso 0,6%
    g_mid = arcabouco_spending_growth(0.025)   # 0,70 * 2,5% = 1,75% (faixa linear)
    g_high = arcabouco_spending_growth(0.050)  # 0,70 * 5,0% = 3,50% -> teto 2,5%

    assert np.isclose(g_low, 0.006)
    assert np.isclose(g_mid, 0.0175)
    assert np.isclose(g_high, 0.025)

    # Passo 2: Dinamica da divida partindo da DBGG de 2024 (76,1% do PIB)
    # Cenario de juros reais elevados: r = 6,5%, g = 2,2%, s = 0,0%
    b0 = 76.1
    g = 0.022
    r_high = 0.065
    s_zero = 0.0

    s_star_high = stabilizing_primary_balance(b0, r_high, g)
    path_high = simulate_debt_path(b0, r_high, g, s_zero, years=5)
    delta_b1_high = path_high[1] - b0

    assert np.isclose(s_star_high, 3.2018590998043054)
    assert np.isclose(delta_b1_high, 3.2018590998043054)
    assert np.isclose(path_high[1], 79.3018590998043)
    assert np.isclose(path_high[5], 93.51434077132872)

    # Passo 3 (faded): Se credibilidade fiscal reduzisse r de 6,5% para 4,5% (mantendo g=2,2%)
    r_mod = 0.045
    s_star_mod = stabilizing_primary_balance(b0, r_mod, g)
    savings_s_star = s_star_high - s_star_mod
    # Com s = 1,5% do PIB sob r = 4,5%, delta_b1:
    s_target = 1.5
    path_mod_target = simulate_debt_path(b0, r_mod, g, s_target, years=5)

    assert np.isclose(s_star_mod, 1.7126223091976517)
    assert np.isclose(savings_s_star, 1.4892367906066537)
    assert np.isclose(path_mod_target[1], 76.31262230919765)
    assert np.isclose(path_mod_target[5], 77.2120510083625)

    return {
        "g_low_pct": g_low * 100.0,
        "g_mid_pct": g_mid * 100.0,
        "g_high_pct": g_high * 100.0,
        "s_star_high": s_star_high,
        "b1_high": path_high[1],
        "b5_high": path_high[5],
        "s_star_mod": s_star_mod,
        "savings_s_star": savings_s_star,
        "b1_mod_target": path_mod_target[1],
        "b5_mod_target": path_mod_target[5],
    }


def ex_22_2() -> Dict[str, float]:
    """Exercicio 1 (warmup): Aplicacao direta da banda de 70% e do gatilho de 50%."""
    g_neg = arcabouco_spending_growth(-0.010, ratio=0.70)     # -0,7% -> piso 0,6%
    g_lin = arcabouco_spending_growth(0.020, ratio=0.70)      # 1,4%
    g_cap = arcabouco_spending_growth(0.045, ratio=0.70)      # 3,15% -> teto 2,5%
    g_trigger = arcabouco_spending_growth(0.030, ratio=0.50)  # 1,5% (vs. 2,1% com 70%)
    g_normal_3 = arcabouco_spending_growth(0.030, ratio=0.70) # 2,1%

    assert np.isclose(g_neg, 0.006)
    assert np.isclose(g_lin, 0.014)
    assert np.isclose(g_cap, 0.025)
    assert np.isclose(g_trigger, 0.015)
    assert np.isclose(g_normal_3, 0.021)

    return {
        "g_neg_pct": g_neg * 100.0,
        "g_lin_pct": g_lin * 100.0,
        "g_cap_pct": g_cap * 100.0,
        "g_trigger_pct": g_trigger * 100.0,
        "g_normal_3_pct": g_normal_3 * 100.0,
        "diff_trigger_pp": (g_normal_3 - g_trigger) * 100.0,
    }


def ex_22_3() -> Dict[str, float]:
    """Exercicio 2 (fading): Cadeia de 3 elos — tributacao cumulativa vs. IVA dual + cashback."""
    # Valores adicionados por elo (sem imposto): Elo 1 = 100, Elo 2 = +100, Elo 3 = +100 -> base final = 300
    va1, va2, va3 = 100.0, 100.0, 100.0
    base_total = va1 + va2 + va3  # 300.0

    # Regime A: tributo cumulativo de 10% sobre o faturamento bruto de cada elo (por fora para clareza didatica)
    tau_cum = 0.10
    p1_cum = va1 * (1.0 + tau_cum)               # 110.0 (imposto 10.0)
    t1_cum = va1 * tau_cum
    p2_cum = (p1_cum + va2) * (1.0 + tau_cum)    # (110+100)*1.10 = 231.0 (imposto 21.0)
    t2_cum = (p1_cum + va2) * tau_cum
    p3_cum = (p2_cum + va3) * (1.0 + tau_cum)    # (231+100)*1.10 = 364.1 (imposto 33.1)
    t3_cum = (p2_cum + va3) * tau_cum
    total_tax_cum = t1_cum + t2_cum + t3_cum     # 64.1
    eff_rate_cum = total_tax_cum / base_total    # 21,3667%

    assert np.isclose(p1_cum, 110.0)
    assert np.isclose(p2_cum, 231.0)
    assert np.isclose(p3_cum, 364.1)
    assert np.isclose(total_tax_cum, 64.1)
    assert np.isclose(eff_rate_cum, 64.1 / 300.0)

    # Regime B: IVA dual nao cumulativo pleno com aliquota nominal de 20% (por fora)
    # Cada elo debita 20% na venda e credita 100% do imposto pago na etapa anterior
    tau_iva = 0.20
    t1_iva = va1 * tau_iva                       # 20.0
    t2_iva = (va1 + va2) * tau_iva - t1_iva      # 40.0 - 20.0 = 20.0
    t3_iva = base_total * tau_iva - (t1_iva + t2_iva)  # 60.0 - 40.0 = 20.0
    total_tax_iva = t1_iva + t2_iva + t3_iva     # 60.0
    p3_iva = base_total + total_tax_iva          # 360.0
    eff_rate_iva = total_tax_iva / base_total    # 20.0%

    assert np.isclose(total_tax_iva, 60.0)
    assert np.isclose(p3_iva, 360.0)
    assert np.isclose(eff_rate_iva, 0.20)

    # Cashback focalizado de 20% do IVA para familia de baixa renda que consome R$ 1.800 (base 1.500 + IVA 300)
    # Alternativamente, sobre o mesmo bem de base R$ 300 (IVA R$ 60): devolucao de 20% = R$ 12 -> imposto liquido R$ 48 (16,0% efetivo)
    cashback_pct = 0.20
    cashback_val = total_tax_iva * cashback_pct  # 12.0
    net_tax_low_income = total_tax_iva - cashback_val  # 48.0
    eff_rate_low_income = net_tax_low_income / base_total  # 16.0%

    assert np.isclose(cashback_val, 12.0)
    assert np.isclose(net_tax_low_income, 48.0)
    assert np.isclose(eff_rate_low_income, 0.16)

    return {
        "p3_cum": p3_cum,
        "total_tax_cum": total_tax_cum,
        "eff_rate_cum_pct": eff_rate_cum * 100.0,
        "p3_iva": p3_iva,
        "total_tax_iva": total_tax_iva,
        "eff_rate_iva_pct": eff_rate_iva * 100.0,
        "cashback_val": cashback_val,
        "net_tax_low_income": net_tax_low_income,
        "eff_rate_low_income_pct": eff_rate_low_income * 100.0,
    }


def ex_22_4() -> Dict[str, float]:
    """Exercicio 3 (application): Decomposicao de r* e trajetoria da DBGG em 5 anos."""
    b0 = 76.1
    g = 0.025
    s = 0.8  # superavit primario de 0,8% do PIB

    # Pacote A (reformas + ancoragem): r_global=1,5%, rho_risco=1,5%, delta_inst=1,5% -> r*=4,5%
    r_a = 0.015 + 0.015 + 0.015
    # Pacote B (incerteza fiscal + friccoes): r_global=1,5%, rho_risco=3,5%, delta_inst=2,5% -> r*=7,5%
    r_b = 0.015 + 0.035 + 0.025

    path_a = simulate_debt_path(b0, r_a, g, s, years=5)
    path_b = simulate_debt_path(b0, r_b, g, s, years=5)
    s_star_a = stabilizing_primary_balance(b0, r_a, g)
    s_star_b = stabilizing_primary_balance(b0, r_b, g)

    assert np.isclose(r_a, 0.045)
    assert np.isclose(r_b, 0.075)
    assert np.isclose(s_star_a, 1.484878048780488)
    assert np.isclose(s_star_b, 3.7121951219512195)
    assert np.isclose(path_a[5], 79.66065803064241)
    assert np.isclose(path_b[5], 92.15256198069194)

    return {
        "r_a_pct": r_a * 100.0,
        "r_b_pct": r_b * 100.0,
        "s_star_a": s_star_a,
        "s_star_b": s_star_b,
        "b5_a": path_a[5],
        "b5_b": path_b[5],
        "gap_b5_pp": path_b[5] - path_a[5],
    }


def ex_22_5() -> Dict[str, float]:
    """Exercicio 5 (interleaved): Compressao das despesas discricionarias sob rigidez + banda."""
    # Orcamento primario total inicial = 100 unidades (90 obrigatorias/vinculadas + 10 discricionarias)
    # Suponha receita real crescendo 4,0% a.a. por 4 anos:
    # - Limite da despesa total pelo Novo Arcabouco: clip(0,70 * 4,0%, 0,6%, 2,5%) = 2,5% a.a.
    # - Despesas obrigatorias (incluindo pisos vinculados a receita e previdencia) crescem 3,2% a.a.
    g_total_cap = arcabouco_spending_growth(0.040)
    assert np.isclose(g_total_cap, 0.025)

    total_0 = 100.0
    mand_0 = 90.0
    disc_0 = 10.0

    years = 4
    total_4 = total_0 * ((1.0 + g_total_cap) ** years)
    mand_4 = mand_0 * ((1.0 + 0.032) ** years)
    disc_4 = total_4 - mand_4
    disc_share_4 = (disc_4 / total_4) * 100.0
    disc_drop_pct = ((disc_4 / disc_0) - 1.0) * 100.0

    assert np.isclose(total_4, 110.3812890625)
    assert np.isclose(mand_4, 102.08485085184002)
    assert np.isclose(disc_4, 8.296438210659978)
    assert np.isclose(disc_share_4, 7.51616354736687)
    assert np.isclose(disc_drop_pct, -17.03561789340022)

    return {
        "g_total_cap_pct": g_total_cap * 100.0,
        "total_4": total_4,
        "mand_4": mand_4,
        "disc_4": disc_4,
        "disc_share_4_pct": disc_share_4,
        "disc_drop_pct": disc_drop_pct,
    }


def main() -> None:
    s = series_2020_2024()
    e1 = ex_22_1()
    e2 = ex_22_2()
    e3 = ex_22_3()
    e4 = ex_22_4()
    e5 = ex_22_5()

    print("=== VERIFICACAO CAPITULO 22: OK ===")
    print(f"[Series 2020-2024] PIB acum 2020-24={s['cum_gdp_2020_2024_pct']:.2f}%, 2021-24={s['cum_gdp_2021_2024_pct']:.2f}%, "
          f"DBGG 19->20={s['jump_2019_2020_pp']:+.1f}pp, 20->22={s['drop_2020_2022_pp']:+.1f}pp, 22->24={s['rise_2022_2024_pp']:+.1f}pp")
    print(f"[ex_22_1] Banda: {e1['g_low_pct']:.2f}% / {e1['g_mid_pct']:.2f}% / {e1['g_high_pct']:.2f}% | "
          f"r=6,5%: s*={e1['s_star_high']:.2f}%, b1={e1['b1_high']:.2f}%, b5={e1['b5_high']:.2f}% | "
          f"r=4,5%: s*={e1['s_star_mod']:.2f}% (alivio {e1['savings_s_star']:.2f}pp), b5(s=1,5%)={e1['b5_mod_target']:.2f}%")
    print(f"[ex_22_2] Warmup banda: neg={e2['g_neg_pct']:.2f}%, lin={e2['g_lin_pct']:.2f}%, cap={e2['g_cap_pct']:.2f}%, "
          f"gatilho50%={e2['g_trigger_pct']:.2f}% (vs {e2['g_normal_3_pct']:.2f}%, diff={e2['diff_trigger_pp']:.2f}pp)")
    print(f"[ex_22_3] Cumulativo: P3={e3['p3_cum']:.2f}, imp={e3['total_tax_cum']:.2f} ({e3['eff_rate_cum_pct']:.2f}%) | "
          f"IVA: P3={e3['p3_iva']:.2f}, imp={e3['total_tax_iva']:.2f} ({e3['eff_rate_iva_pct']:.2f}%) | "
          f"Cashback 20%: dev={e3['cashback_val']:.2f}, liq={e3['net_tax_low_income']:.2f} ({e3['eff_rate_low_income_pct']:.2f}%)")
    print(f"[ex_22_4] r*={e4['r_a_pct']:.1f}% (s*={e4['s_star_a']:.2f}%, b5={e4['b5_a']:.2f}%) vs "
          f"r*={e4['r_b_pct']:.1f}% (s*={e4['s_star_b']:.2f}%, b5={e4['b5_b']:.2f}%, gap={e4['gap_b5_pp']:.2f}pp)")
    print(f"[ex_22_5] Rigidez 4 anos: total={e5['total_4']:.2f}, obrig={e5['mand_4']:.2f}, "
          f"disc={e5['disc_4']:.2f} (fatia={e5['disc_share_4_pct']:.2f}%, queda={e5['disc_drop_pct']:.2f}%)")


if __name__ == "__main__":
    main()
