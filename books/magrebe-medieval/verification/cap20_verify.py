#!/usr/bin/env python3
"""Verificacao computacional do Capitulo 20 (magrebe-medieval).

Valida:
1. As duracoes historicas exatas das 9 grandes dinastias magrebinas congeladas
   no grafico `cap20-chart-dinastias-duracao` (SPEC.md sec. 6.3).
2. As estatisticas descritivas (media, mediana, amplitude, desvio-padrao,
   proporcoes acima de 120 e 160 anos) e o contraste entre dinastias
   pre-tripartidas (6 dinastias) e da Era Tripartida (3 dinastias) do
   Exemplo Trabalhado 20.1 (`ex_20_1_teste_ciclo_khalduniano`).
3. Os calculos numericos e razoes utilizados nos exercicios do `cap20.yaml`
   (`ex_20_exercises`) e no itinerario saariano de Ibn Battuta (1352-1353).

Compatibilidade: Python 3.9+ (sem union types X | Y).
"""

import math
import statistics
from typing import Dict, List, Tuple


# (nome_no_grafico, inicio_ec, fim_ec, duracao_esperada, grupo)
DYNASTIES: List[Tuple[str, int, int, int, str]] = [
    ("Fatímidas (Magrebe)", 909, 973, 64, "pre_tripartida"),
    ("Almorávidas", 1040, 1147, 107, "pre_tripartida"),
    ("Aglábidas", 800, 909, 109, "pre_tripartida"),
    ("Rustâmidas", 777, 909, 132, "pre_tripartida"),
    ("Almóadas", 1121, 1269, 148, "pre_tripartida"),
    ("Zíridas", 973, 1148, 175, "pre_tripartida"),
    ("Merínidas", 1244, 1465, 221, "tripartida"),
    ("Zianidas", 1235, 1556, 321, "tripartida"),
    ("Háfsidas", 1229, 1574, 345, "tripartida"),
]

KHALDUN_BENCHMARK_YEARS = 120
KHALDUN_FOUR_GEN_YEARS = 160


def verify_chart_dynasties() -> Dict[str, object]:
    """Valida todas as 9 barras e intervalos cronologicos de cap20-chart-dinastias-duracao."""
    labels: List[str] = []
    durations: List[int] = []

    for name, start_yr, end_yr, expected_dur, _ in DYNASTIES:
        computed = end_yr - start_yr
        assert computed == expected_dur, (
            f"Duracao incorreta para {name}: {end_yr} - {start_yr} = {computed} != {expected_dur}"
        )
        labels.append(name)
        durations.append(computed)

    # Verifica ordenacao estritamente crescente conforme contrato do grafico
    assert durations == sorted(durations), "As barras devem estar em ordem crescente de duracao."
    assert len(durations) == 9
    assert durations == [64, 107, 109, 132, 148, 175, 221, 321, 345]

    return {"labels": labels, "durations": durations}


def ex_20_1_teste_ciclo_khalduniano() -> Dict[str, float]:
    """Valida o Exemplo Trabalhado 20.1: estatisticas das 9 dinastias e teste de subgrupos."""
    durations = [d[3] for d in DYNASTIES]
    pre_tri = [d[3] for d in DYNASTIES if d[4] == "pre_tripartida"]
    tri = [d[3] for d in DYNASTIES if d[4] == "tripartida"]

    # Estatisticas globais (N = 9)
    total_years = sum(durations)
    mean_all = statistics.mean(durations)
    median_all = statistics.median(durations)
    min_all = min(durations)
    max_all = max(durations)
    span_all = max_all - min_all
    pstdev_all = statistics.pstdev(durations)
    stdev_all = statistics.stdev(durations)

    assert total_years == 1622
    assert math.isclose(mean_all, 1622.0 / 9.0, abs_tol=1e-12)
    assert round(mean_all, 2) == 180.22
    assert median_all == 148
    assert min_all == 64 and max_all == 345
    assert span_all == 281
    assert round(max_all / min_all, 2) == 5.39
    assert round(pstdev_all, 2) == 91.87
    assert round(stdev_all, 2) == 97.45

    # Razoes frente ao marco khalduniano de 120 anos
    mean_ratio_120 = mean_all / KHALDUN_BENCHMARK_YEARS
    median_ratio_120 = median_all / KHALDUN_BENCHMARK_YEARS
    assert round(mean_ratio_120, 2) == 1.50
    assert round((mean_ratio_120 - 1.0) * 100.0, 2) == 50.19
    assert round(median_ratio_120, 2) == 1.23
    assert round((median_ratio_120 - 1.0) * 100.0, 2) == 23.33

    # Contagem frente a 120 anos, faixa 90-150 e teto de 4 geracoes (160 anos)
    above_120 = [x for x in durations if x > KHALDUN_BENCHMARK_YEARS]
    within_90_150 = [x for x in durations if 90 <= x <= 150]
    above_160 = [x for x in durations if x > KHALDUN_FOUR_GEN_YEARS]
    assert len(above_120) == 6  # 66,67%
    assert len(within_90_150) == 4  # 44,44%
    assert len(above_160) == 4  # 44,44%

    # Subgrupo A: Pre-tripartido (N = 6)
    mean_pre = statistics.mean(pre_tri)
    median_pre = statistics.median(pre_tri)
    assert sum(pre_tri) == 735
    assert math.isclose(mean_pre, 122.50, abs_tol=1e-12)
    assert math.isclose(median_pre, 120.50, abs_tol=1e-12)

    # Subgrupo B: Era Tripartida (N = 3)
    mean_tri = statistics.mean(tri)
    median_tri = statistics.median(tri)
    assert sum(tri) == 887
    assert math.isclose(mean_tri, 887.0 / 3.0, abs_tol=1e-12)
    assert round(mean_tri, 2) == 295.67
    assert median_tri == 321

    # Contraste entre subgrupos
    diff_means = mean_tri - mean_pre
    ratio_means = mean_tri / mean_pre
    assert round(diff_means, 2) == 173.17
    assert round(ratio_means, 2) == 2.41
    assert round(mean_tri / KHALDUN_BENCHMARK_YEARS, 2) == 2.46

    return {
        "mean_all": mean_all,
        "median_all": float(median_all),
        "pstdev_all": pstdev_all,
        "stdev_all": stdev_all,
        "mean_pre": mean_pre,
        "median_pre": median_pre,
        "mean_tri": mean_tri,
        "median_tri": float(median_tri),
        "ratio_means": ratio_means,
    }


def ex_20_exercises() -> None:
    """Valida todos os calculos dos exercicios e da travessia de Ibn Battuta no cap20."""
    durations = [d[3] for d in DYNASTIES]

    # Exercicio 1 (warmup): desvios individuais das 3 dinastias tripartidas frente a 120 anos
    merinid_ratio = 221.0 / 120.0
    ziyanid_ratio = 321.0 / 120.0
    hafsid_ratio = 345.0 / 120.0
    assert round(merinid_ratio, 3) == 1.842
    assert math.isclose(ziyanid_ratio, 2.675, abs_tol=1e-12)
    assert math.isclose(hafsid_ratio, 2.875, abs_tol=1e-12)
    assert round((merinid_ratio - 1.0) * 100.0, 2) == 84.17
    assert math.isclose((ziyanid_ratio - 1.0) * 100.0, 167.5, abs_tol=1e-12)
    assert math.isclose((hafsid_ratio - 1.0) * 100.0, 187.5, abs_tol=1e-12)

    # Exercicio 2 (fading): erro absoluto medio (MAE) frente ao marco de 120 anos
    # (A) todas as 9 dinastias vs (B) 6 dinastias pre-tripartidas
    abs_err_all = [abs(x - 120) for x in durations]
    # [56, 13, 11, 12, 28, 55, 101, 201, 225] -> soma = 702; MAE = 702 / 9 = 78,00 anos!
    assert abs_err_all == [56, 13, 11, 12, 28, 55, 101, 201, 225]
    assert sum(abs_err_all) == 702
    mae_all = sum(abs_err_all) / len(abs_err_all)
    assert math.isclose(mae_all, 78.0, abs_tol=1e-12)

    abs_err_pre = abs_err_all[:6]
    # [56, 13, 11, 12, 28, 55] -> soma = 175; MAE_pre = 175 / 6 = 29,17 anos!
    assert sum(abs_err_pre) == 175
    mae_pre = sum(abs_err_pre) / len(abs_err_pre)
    assert round(mae_pre, 2) == 29.17

    abs_err_tri = abs_err_all[6:]
    # [101, 201, 225] -> soma = 527; MAE_tri = 527 / 3 = 175,67 anos!
    assert sum(abs_err_tri) == 527
    mae_tri = sum(abs_err_tri) / len(abs_err_tri)
    assert round(mae_tri, 2) == 175.67
    assert round(mae_tri / mae_pre, 2) == 6.02

    # Exercicio 3 / Rihla de Ibn Battuta: etapas documentadas em 1352 (Sijilmasa -> Mali)
    # 25 dias (Sijilmasa -> Taghaza) + 10 dias (estadia em Taghaza) + ~25 dias (Taghaza -> Walata,
    # incluindo 10 dias sem agua apos Tasarahla) = ~60 dias (~2 meses); Walata -> capital do Mali = 24 dias.
    sijilmasa_to_taghaza = 25
    stay_taghaza = 10
    taghaza_to_walata = 25
    total_sijilmasa_walata = sijilmasa_to_taghaza + stay_taghaza + taghaza_to_walata
    walata_to_mali = 24
    assert total_sijilmasa_walata == 60
    assert total_sijilmasa_walata + walata_to_mali == 84
    # Duracao total da Rihla de Ibn Battuta (1325-1354): 29 anos
    assert 1354 - 1325 == 29

    # Exercicio 5 (interleaved): verificacao combinada com o modelo fiscal do cap19
    # Se a Peste Negra (1348-1350) reduz a base produtiva B0 em 35% (de 100 para 65),
    # mantendo tau_max = 70% e aliquota constante tau = 20%, a receita cai proporcionalmente (-35%).
    # Se a corte tenta compensar elevando tau de 20% para 45% sob baixa coesao (B0=65, tau_max=50%):
    r_pre_plague = (20.0 / 100.0) * 100.0 * (1.0 - 20.0 / 70.0)
    r_post_plague_same_tau = (20.0 / 100.0) * 65.0 * (1.0 - 20.0 / 70.0)
    r_post_plague_high_tau_low_coh = (45.0 / 100.0) * 65.0 * (1.0 - 45.0 / 50.0)
    assert round(r_pre_plague, 3) == 14.286
    assert round(r_post_plague_same_tau, 3) == 9.286
    assert round((1.0 - r_post_plague_same_tau / r_pre_plague) * 100.0, 2) == 35.0
    assert round(r_post_plague_high_tau_low_coh, 3) == 2.925
    assert round((1.0 - r_post_plague_high_tau_low_coh / r_pre_plague) * 100.0, 2) == 79.53


def verify_all() -> List[Tuple[str, str]]:
    """Executa todas as verificacoes do Capitulo 20."""
    verify_chart_dynasties()
    stats = ex_20_1_teste_ciclo_khalduniano()
    ex_20_exercises()
    return [
        (
            "verify_chart_dynasties",
            "OK (9 dinastias ordenadas: 64, 107, 109, 132, 148, 175, 221, 321, 345)",
        ),
        (
            "ex_20_1_teste_ciclo_khalduniano",
            (
                f"OK (global media={stats['mean_all']:.2f}, mediana={stats['median_all']:.0f}; "
                f"pre-tripartida media={stats['mean_pre']:.2f}, mediana={stats['median_pre']:.1f}; "
                f"tripartida media={stats['mean_tri']:.2f}, razao={stats['ratio_means']:.2f}x)"
            ),
        ),
        (
            "ex_20_exercises",
            "OK (razoes 1,842x/2,675x/2,875x; MAE global=78,00 vs pre=29,17 vs tri=175,67; choque peste -35%/-79,53%)",
        ),
    ]


if __name__ == "__main__":
    results = verify_all()
    for name, status in results:
        print(f"[cap20_verify] {name}: {status}")
    print("cap20_verify.py: TODAS AS VERIFICACOES PASSARAM COM SUCESSO.")
