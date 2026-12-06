#!/usr/bin/env python3
"""Verificacao computacional dos modelos, exemplos e exercicios do Capitulo 14.

Compatibilidade: Python 3.9+ e NumPy 2.0+.
Valida:
  - ex_14_1: Exemplo 14.1 — Conversao salarial pela media real em URV vs. congelamento (N=4 e N=6, pi=40%)
  - ex_14_2: Exercicio 1 (warmup) — Ciclo trimestral (N=3) com inflacao mensal de 30%
  - ex_14_3: Exercicio 2 (fading) — Fator acumulado das 9 moedas brasileiras (1942-1994)
  - ex_14_4: Exercicio 5 (interleaved cap13+cap14) — Dispersao salarial Cruzado (16%, N=6) vs. Real (45%, N=4)
  - ipca_real_series: Conferencia de ordens de grandeza e reducao relativa do IPCA (1993-1996)
"""

from typing import Dict, List, Tuple
import numpy as np


def sawtooth_stats(pi: float, n_months: int, peak: float = 100.0) -> Tuple[List[float], float, float, float, float]:
    """Calcula a trajetoria real mes a mes do dente-de-serra salarial.

    Parametros:
      pi: taxa de inflacao mensal em decimal (ex.: 0.40 para 40% ao mes)
      n_months: duracao do ciclo de reajuste em meses
      peak: poder de compra real no mes de reajuste (k=0)

    Retorna:
      (valores_mensais, media_real, vale_real, amplitude_pico_vale, razao_pico_vale)
    """
    ks = np.arange(n_months, dtype=float)
    wages = peak / np.power(1.0 + pi, ks)
    mean_wage = float(np.mean(wages))
    trough_wage = float(wages[-1])
    spread = peak - trough_wage
    ratio = peak / trough_wage
    return [float(w) for w in wages], mean_wage, trough_wage, spread, ratio


def ex_14_1() -> Dict[str, float]:
    """Exemplo 14.1: Conversao salarial pela media em URV (N=4) e passo faded (N=6), pi=40%."""
    pi = 0.40

    # Caso principal: ciclo quadrimestral (N=4), alinhado a regra de conversao da URV (4 meses)
    wages_4, mean_4, trough_4, spread_4, ratio_4 = sawtooth_stats(pi=pi, n_months=4)

    # Verifica formula fechada da progressao geometrica: (100/N) * (1 - (1+pi)^(-N)) / (1 - (1+pi)^(-1))
    q = 1.0 / (1.0 + pi)
    mean_4_closed = (100.0 / 4.0) * (1.0 - q ** 4) / (1.0 - q)
    assert np.isclose(mean_4, mean_4_closed)

    # Conferencia numerica dos 4 meses
    assert np.isclose(wages_4[0], 100.0)
    assert np.isclose(wages_4[1], 100.0 / 1.4)
    assert np.isclose(wages_4[2], 100.0 / (1.4 ** 2))
    assert np.isclose(wages_4[3], 100.0 / (1.4 ** 3))
    assert np.isclose(trough_4, 36.44314868804665)
    assert np.isclose(mean_4, 64.72303206997085)
    assert np.isclose(spread_4, 63.55685131195335)
    assert np.isclose(ratio_4, 2.744)

    # Ganho relativo de quem estava no vale ao migrar para a media em URV
    gain_trough_4_pct = (mean_4 / trough_4 - 1.0) * 100.0
    loss_peak_4_pct = (mean_4 / 100.0 - 1.0) * 100.0

    # Passo faded: ciclo semestral (N=6), mantendo pi=40% (default do lab interativo)
    wages_6, mean_6, trough_6, spread_6, ratio_6 = sawtooth_stats(pi=pi, n_months=6)
    mean_6_closed = (100.0 / 6.0) * (1.0 - q ** 6) / (1.0 - q)
    assert np.isclose(mean_6, mean_6_closed)
    assert np.isclose(trough_6, 18.593443208187067)
    assert np.isclose(mean_6, 50.586065329922064)
    assert np.isclose(spread_6, 81.40655679181294)
    assert np.isclose(ratio_6, 1.4 ** 5)

    gain_trough_6_pct = (mean_6 / trough_6 - 1.0) * 100.0
    assert gain_trough_6_pct > gain_trough_4_pct

    return {
        "w4_m0": wages_4[0],
        "w4_m1": wages_4[1],
        "w4_m2": wages_4[2],
        "w4_m3": wages_4[3],
        "mean_4": mean_4,
        "trough_4": trough_4,
        "spread_4": spread_4,
        "ratio_4": ratio_4,
        "gain_trough_4_pct": gain_trough_4_pct,
        "loss_peak_4_pct": loss_peak_4_pct,
        "mean_6": mean_6,
        "trough_6": trough_6,
        "spread_6": spread_6,
        "ratio_6": ratio_6,
        "gain_trough_6_pct": gain_trough_6_pct,
    }


def ex_14_2() -> Dict[str, float]:
    """Exercicio 1 (warmup): Ciclo trimestral (N=3) com inflacao mensal de 30%."""
    pi = 0.30
    wages_3, mean_3, trough_3, spread_3, ratio_3 = sawtooth_stats(pi=pi, n_months=3)

    assert np.isclose(wages_3[0], 100.0)
    assert np.isclose(wages_3[1], 100.0 / 1.3)
    assert np.isclose(wages_3[2], 100.0 / 1.69)
    assert np.isclose(trough_3, 59.171597633136095)
    assert np.isclose(mean_3, 78.69822485207101)
    assert np.isclose(spread_3, 40.828402366863905)
    assert np.isclose(ratio_3, 1.69)

    erosion_trough_pct = (1.0 - trough_3 / 100.0) * 100.0
    assert np.isclose(erosion_trough_pct, 40.828402366863905)

    return {
        "w3_m0": wages_3[0],
        "w3_m1": wages_3[1],
        "w3_m2": wages_3[2],
        "mean_3": mean_3,
        "trough_3": trough_3,
        "spread_3": spread_3,
        "ratio_3": ratio_3,
        "erosion_trough_pct": erosion_trough_pct,
    }


def ex_14_3() -> Dict[str, float]:
    """Exercicio 2 (fading): Fator acumulado das 9 moedas brasileiras (1942-1994)."""
    # Fatores de conversao oficiais (BCB / Franco, 2017):
    # 1942: 1 Cr$ = 1.000 reis
    # 1967: 1 NCr$ = 1.000 Cr$
    # 1970: 1 Cr$ = 1 NCr$ (apenas mudanca de nome)
    # 1986: 1 Cz$ = 1.000 Cr$
    # 1989: 1 NCz$ = 1.000 Cz$
    # 1990: 1 Cr$ = 1 NCz$ (apenas mudanca de nome)
    # 1993: 1 CR$ = 1.000 Cr$
    # 1994: 1 R$ = 2.750 CR$
    factors = [1000, 1000, 1, 1000, 1000, 1, 1000, 2750]
    total_reis_per_real = 1
    for f in factors:
        total_reis_per_real *= f

    total_cruzeiros_1942_per_real = total_reis_per_real // 1000
    zeros_cut_1942_1993 = 15  # cinco cortes de 3 zeros (1942, 1967, 1986, 1989, 1993)
    zeros_cut_cruzeiro_to_cr = 12  # quatro cortes de 3 zeros desde o Cruzeiro de 1942

    assert total_reis_per_real == 2_750_000_000_000_000_000  # 2,75 x 10^18 reis
    assert total_cruzeiros_1942_per_real == 2_750_000_000_000_000  # 2,75 x 10^15 Cr$(1942)
    assert np.isclose(float(total_reis_per_real), 2.75e18)
    assert np.isclose(float(total_cruzeiros_1942_per_real), 2.75e15)

    return {
        "total_reis_per_real": float(total_reis_per_real),
        "total_cruzeiros_1942_per_real": float(total_cruzeiros_1942_per_real),
        "zeros_cut_1942_1993": float(zeros_cut_1942_1993),
        "zeros_cut_cruzeiro_to_cr": float(zeros_cut_cruzeiro_to_cr),
    }


def ex_14_4() -> Dict[str, float]:
    """Exercicio 5 (interleaved cap13+cap14): Dispersao salarial Cruzado (16%, N=6) vs. Real (45%, N=4)."""
    # Preset Cruzado 1986: pi = 16% ao mes, ciclo semestral N=6
    _, mean_cruz, trough_cruz, spread_cruz, ratio_cruz = sawtooth_stats(pi=0.16, n_months=6)
    rel_dist_cruz = spread_cruz / mean_cruz  # dispersao relativa a media

    # Preset Real 1994: pi = 45% ao mes, ciclo quadrimestral N=4
    _, mean_real, trough_real, spread_real, ratio_real = sawtooth_stats(pi=0.45, n_months=4)
    rel_dist_real = spread_real / mean_real

    assert np.isclose(trough_cruz, 100.0 / (1.16 ** 5))
    assert np.isclose(mean_cruz, 71.2382275610206)
    assert np.isclose(spread_cruz, 52.38869845857975)
    assert np.isclose(rel_dist_cruz, 52.38869845857975 / 71.2382275610206)

    assert np.isclose(trough_real, 100.0 / (1.45 ** 3))
    assert np.isclose(mean_real, 62.33240395260158)
    assert np.isclose(spread_real, 67.19832711468285)
    assert np.isclose(rel_dist_real, 67.19832711468285 / 62.33240395260158)
    # Em 1994 a distorcao relativa era ainda maior que em 1986, tornando um congelamento ainda mais explosivo
    assert rel_dist_real > rel_dist_cruz

    return {
        "mean_cruz": mean_cruz,
        "trough_cruz": trough_cruz,
        "spread_cruz": spread_cruz,
        "ratio_cruz": ratio_cruz,
        "rel_dist_cruz_pct": rel_dist_cruz * 100.0,
        "mean_real": mean_real,
        "trough_real": trough_real,
        "spread_real": spread_real,
        "ratio_real": ratio_real,
        "rel_dist_real_pct": rel_dist_real * 100.0,
    }


def ipca_real_series() -> Dict[str, float]:
    """Confere metricas de queda do IPCA oficial (IBGE) entre 1993 e 1996."""
    ipca_1993 = 2477.15
    ipca_1994 = 916.43
    ipca_1995 = 22.41
    ipca_1996 = 9.56

    # Razao entre a taxa anual de 1993 e a de 1995/1996
    ratio_93_95 = ipca_1993 / ipca_1995
    ratio_93_96 = ipca_1993 / ipca_1996
    # Inflacao mensal equivalente de 2477,15% ao ano: (1 + 24.7715)^(1/12) - 1
    monthly_eq_1993 = ((1.0 + ipca_1993 / 100.0) ** (1.0 / 12.0) - 1.0) * 100.0
    monthly_eq_1996 = ((1.0 + ipca_1996 / 100.0) ** (1.0 / 12.0) - 1.0) * 100.0

    assert np.isclose(monthly_eq_1993, 31.097670513637254)
    assert np.isclose(monthly_eq_1996, 0.7637531485776172)
    assert ratio_93_95 > 110.0
    assert ratio_93_96 > 259.0

    return {
        "ratio_93_95": ratio_93_95,
        "ratio_93_96": ratio_93_96,
        "monthly_eq_1993": monthly_eq_1993,
        "monthly_eq_1996": monthly_eq_1996,
    }


def main() -> None:
    results = {
        "ex_14_1": ex_14_1(),
        "ex_14_2": ex_14_2(),
        "ex_14_3": ex_14_3(),
        "ex_14_4": ex_14_4(),
        "ipca_real_series": ipca_real_series(),
    }
    for name, payload in results.items():
        print(f"[OK] {name}:")
        for key, val in payload.items():
            print(f"     {key} = {val:.6f}")


if __name__ == "__main__":
    main()
